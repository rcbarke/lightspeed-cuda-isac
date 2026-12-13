"""The campaign of protocol W: its lists, its record, the rehearsal and the freeze (workshop step I-15, selector ws_protocol).

A lean pass of the freeze of Sprint 9.1 and of the runner of Sprint 9.4. The plan is
docs/dev/DEVELOPMENT_INFOCOM_WS.md, and scripts/run_workshop.py is the tool that starts
processes: this module holds everything that is decided without one.

  ws-campaign-lists/v1  the two lists of the protocol, experiments/infocom_ws/campaign/lists.json:
                        the units of the dataset, which replay and decide and are not timed, and
                        the timed units. A unit is one or more steps of tools that earlier steps
                        accepted, with the cells of the cell list that it realizes. A cell is
                        realized by one unit, by the cell whose run it shares, or it is blocked
                        with its reason: a planned cell without a unit that is built stops the
                        freeze.
  campaign/v1           one line per attempt of a unit, as Sprint 9.4 defines it: its place in the
                        order, its outcome (executed, failed, blocked, interrupted or refused),
                        its inputs by hash and where its evidence lies. An executed attempt is
                        never run again and never overwritten, and a failed one stays.
  ws-rehearsal/v1       what one host showed of the lists on validation entries: the outcome and
                        the duration of every unit, the ties, and the commit it ran at.
  ws-levels/v1          a second file of that schema under the status derived: for each host and
                        cell what a nearest-rank quantile and a margin give on the validation runs
                        of the rehearsal. The rule is written before the rehearsal starts. A
                        derived level is reported and ranks nothing.
  ws-freeze/v1          what the freeze wrote: the hash of every record, the seal, the count of
                        the comparisons and the commands that tag the tree.
  ws-dataset/v1         one line for every record file of the collection, with its keys and its hash.
  ws-session-files/v1   every file of what a host collected, by hash: what is copied from the
                        station to the reference host is verified against it there.

Where the data lies. The runs of the build steps I-01 to I-14 are under results/runs. What the
rehearsal and the campaign collect lies apart from them, under results/infocom_ws: the
rehearsal on validation entries in rehearsal/, and the collection of the frozen protocol in
w<version>/, each with the files of a host under hosts/<hostname>/.

Entries. With the entries validation a run is the rehearsal: it reads the open groups, grades
nothing and writes into a record that no graded run reads. With the entries held_out it is the
campaign: it names the frozen protocol by its seal, and its units replay every group but
reserve, the held-out entries for the first time.

Nothing here starts a process or reads a clock. Standard library only. ASCII only.

    python -m ocudu_cuda_isac.evaluation.campaign check [experiments/infocom_ws]
"""

import argparse
import fnmatch
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from . import workshop as ws

INDEX = "I-15"
SELECTOR = "ws_protocol"
LISTS_SCHEMA = "ws-campaign-lists/v1"
CAMPAIGN_SCHEMA = "campaign/v1"
SESSION_SCHEMA = "ws-session/v1"
UNIT_SCHEMA = "ws-unit-run/v1"
FILES_SCHEMA = "ws-session-files/v1"
REHEARSAL_SCHEMA = "ws-rehearsal/v1"
FREEZE_SCHEMA = "ws-freeze/v1"
DATASET_SCHEMA = "ws-dataset/v1"
SCORES_SCHEMA = "ws-scores/v1"
LISTS_FILE = "campaign/lists.json"
FREEZE_FILE = "campaign/freeze.json"
REHEARSAL_DIR = "campaign/rehearsal"
DERIVED_FILE = "levels_derived.json"
DATASET_FILE = "dataset_index.jsonl"
CAMPAIGN_FILE = "campaign.jsonl"
FILES_FILE = "files.json"
RESULTS_ROOT = "results/infocom_ws"
QUICK_STAGE = "quick"
TAG = "ws-protocol-{version}"

# What a run reads, by the entries it names. The roles are the groups that a unit of the dataset replays.
ENTRIES = {
    "validation": {"stage": "rehearsal", "roles": ("training", "validation"), "graded": False},
    "held_out": {"stage": "campaign", "roles": ("training", "validation", "held_out"), "graded": True},
}
LISTS = ("dataset", "timed")
OUTCOMES = ("executed", "failed", "blocked", "interrupted", "refused")
STEP_KINDS = ("stage", "decide", "process")
RETRIES = 2                              # further attempts of a failed attempt in the session that met it
FAILED_LINES = 6                         # the lines of a step log that a failed attempt carries in its reason
LOCKS = ("runner", "self", "none")
# The arms whose records a replay forms again bit for bit: the reference, the grid at ingress and the least squares.
# Every other arm reads the estimate that the receiver executed, which does not repeat from one replay to the next
# (the first rehearsal of the Spark, 2026-12-13): its scores are held against the spread of their row.
REPEATED_ARMS = ("o0", "o1", "o2")
SHARE_OF_SPREAD = "parity_share_of_spread"
DERIVED_STATE = "derived"
LEVEL_NAMES = ("radio_allowance", "sensing_deadline")
FULL_DEVICE = "full_device"
NAME = ws.NAME
UTC = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")

UNIT_REQUIRED = ("id", "list", "host", "states", "built", "title", "covers", "needs", "repetitions", "lock", "steps",
                 "inputs", "timeout_s", "owed")
UNIT_OPTIONAL = ("records", "levels", "note", "built_in")
LINE_FIELDS = ("schema", "protocol", "stage", "entries", "graded", "sample", "host", "protocol_host", "state", "session",
               "list", "unit", "cells", "repetition", "attempt", "order", "outcome", "reason", "began_utc", "ended_utc",
               "seconds", "commit", "committed", "directory", "inputs_sha256", "steps")


class CampaignError(ValueError):
    """A record of the campaign is refused, or a run may not do what it asks. The message says why."""


# ---------------------------------------------------------------- small things
def canonical(value):
    return ws.canonical(value)


def sha256_of(value):
    return ws.sha256_of(value)


def file_sha256(path):
    return ws.file_sha256(path)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _count(value, low=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= low


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _some(items, most=6):
    items = [str(item) for item in items]
    return ", ".join(items[:most]) + (f" and {len(items) - most} more" if len(items) > most else "")


def _fields(record, required, optional, where):
    if not isinstance(record, dict):
        raise CampaignError(f"{where} is no object")
    missing = [name for name in required if name not in record]
    if missing:
        raise CampaignError(f"{where} lacks the field {missing[0]}" + (f" and {len(missing) - 1} more" if missing[1:] else ""))
    unknown = sorted(set(record) - set(required) - set(optional))
    if unknown:
        raise CampaignError(f"{where} holds the field {unknown[0]}, which its record does not define")


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise CampaignError(f"cannot read {path}: {error}") from None


def printable(text, limit=600):
    """One line of printable ASCII: what a tool printed is made a line of text before it is a line of a record."""
    made = "".join(letter if 32 <= ord(letter) < 127 else " " for letter in str(text))
    made = " ".join(made.split())
    return made if len(made) <= limit else made[:limit - 4] + " ..."


# ---------------------------------------------------------------- what a failed step said, and an adverse result
def failed_lines(text, limit=FAILED_LINES):
    """The lines of a step log in which a driver says FAIL: (each once, in order, at most limit; how many more).

    An accepted driver prints one line per check, PASS or FAIL, and ends with the line that
    says where its artifacts lie, which is no reason. A tool of the study and a fault of a tool
    end with their reason as the last line, and print no line FAIL: the runner then keeps that
    last line, as before.
    """
    made = []
    for line in str(text).splitlines():
        line = printable(line, 400)
        if re.match(r"FAIL(\s|:)", line) and line not in made:
            made.append(line)
    return made[:limit], max(0, len(made) - limit)


def check_adverse(step, where):
    """The adverse results that a process declares: the problems of a failed check that are a result of its launch."""
    declared = step["adverse"]
    if step["kind"] != "process" or not _text(step.get("expects")) or not isinstance(declared, list) or not declared:
        raise CampaignError(f"a step of {where} that declares adverse results is a process that names the grade record "
                            "it expects, and declares one or more")
    for item in declared:
        _fields(item, ("problem", "what"), (), f"an adverse result of {where}")
        try:
            re.compile(item["problem"])
        except (re.error, TypeError) as error:
            raise CampaignError(f"an adverse result of {where} names its problem as a pattern: {error}") from None
        if not _text(item["what"]):
            raise CampaignError(f"an adverse result of {where} says what it is a result of")
    return declared


def adverse_results(grade, declared):
    """The failed checks of a grade record, apart: (adverse results, failures), each [{"case", "check", "detail"}].

    An accepted driver holds a launch to bars that said, when its step was built, that the
    launch measured what it was built to measure. In a campaign a launch that ran to its end
    and missed such a bar is a result: it is kept with what it showed, and it is not repeated
    until it passes, which would select the launches that are kept. A failed check is an
    adverse result where every problem that its detail names is one that the step declares. A
    check with any other problem, and a grade record that holds no result, is a failure.
    """
    patterns = [re.compile(item["problem"]) for item in declared or []]
    results = grade.get("results") if isinstance(grade, dict) else None
    if not isinstance(results, list) or not results:
        return [], [{"case": None, "check": None, "detail": "the grade record holds no result of a check"}]
    adverse, failures = [], []
    for item in results:
        if not isinstance(item, dict) or item.get("passed") is True:
            continue
        found = {"case": item.get("case"), "check": item.get("check"), "detail": printable(item.get("detail"), 400)}
        problems = [part.strip() for part in str(item.get("detail") or "").split(";") if part.strip()]
        if problems and all(any(pattern.fullmatch(problem) for pattern in patterns) for problem in problems):
            adverse.append(found)
        else:
            failures.append(found)
    return adverse, failures


# ---------------------------------------------------------------- entries, stages and where the data lies
def entries_of(name):
    if name not in ENTRIES:
        raise CampaignError(f"{name!r} are no entries of a run: " + " or ".join(ENTRIES))
    return ENTRIES[name]


def check_entries(entries, protocol, named_sha256=None):
    """May a run of these entries start under this protocol? Returns what it reads. Raises CampaignError.

    The rehearsal reads the open groups under a draft, and under no frozen protocol: once the
    study is frozen, a run on validation entries is a build step again and writes no line of
    this record. The campaign reads held_out only where it names the frozen protocol by its
    seal, and nothing reads the group reserve under version 1 (rule 1).
    """
    found = dict(entries_of(entries), entries=entries)
    try:
        for group in found["roles"]:
            ws.check_read(group, protocol, named_sha256)
    except ws.WorkshopError as error:
        raise CampaignError(f"a run on {entries} entries is refused: {error}") from None
    if entries == "validation" and protocol.get("status") != "draft":
        raise CampaignError("a rehearsal is run before the freeze: the protocol is frozen, and a cell that does not "
                            "function is repaired before the freeze and never after it")
    found["protocol"] = {"protocol": protocol.get("protocol"), "version": protocol.get("version"),
                         "status": protocol.get("status"),
                         "sha256": ws.frozen_sha256(protocol) or ws.protocol_sha256(protocol)}
    return found


def stage_name(entries, protocol):
    """The directory of a stage under the results root: rehearsal, or w<version> for the frozen protocol."""
    return "rehearsal" if entries_of(entries)["stage"] == "rehearsal" else f"w{protocol['version']}"


def host_directory(root, entries, protocol, host, quick=False):
    """Where a host keeps what it collected of a stage. A quick run is kept apart and is no rehearsal."""
    if not _text(host) or "/" in host or host.startswith("."):
        raise CampaignError(f"{host!r} is no name of a host")
    if quick and entries_of(entries)["stage"] != "rehearsal":
        raise CampaignError("a quick run reads the open groups alone: it is the smallest size of every step, to see that "
                            "it launches, and it runs on validation entries")
    return Path(root) / (QUICK_STAGE if quick else stage_name(entries, protocol)) / "hosts" / host


# ---------------------------------------------------------------- the lists
def _selector(found, where):
    _fields(found, (), ("family", "axes", "ids", "labels_any", "labels_none", "factors", "not_axes"), where)
    if not found:
        raise CampaignError(f"{where} selects every cell: a selector names a family, an axis, a label or a cell")
    for name in ("family", "ids", "labels_any", "labels_none"):
        if name in found and (not isinstance(found[name], list) or not found[name]
                              or any(not _text(item) for item in found[name])):
            raise CampaignError(f"{where}: {name} is a list of names")
    for name in ("axes", "not_axes"):
        if name in found:
            if not isinstance(found[name], dict) or not found[name]:
                raise CampaignError(f"{where}: {name} is an object of an axis and its entry or entries")
            for axis, entry in found[name].items():
                listed = entry if isinstance(entry, list) else [entry]
                if axis not in ws.AXES or not listed or any(item not in ws.AXES[axis] for item in listed):
                    raise CampaignError(f"{where} names {entry!r} on the axis {axis!r}, which the registry does not hold")
    if "factors" in found and (not isinstance(found["factors"], dict) or not found["factors"]):
        raise CampaignError(f"{where}: factors is an object of a factor and its value or values")


def selects(selector, cell):
    """Does a selector of a unit select this cell? Every key that it names must hold."""
    axes = cell["run"]["axes"]
    if "family" in selector and cell["family"] not in selector["family"]:
        return False
    if "ids" in selector and cell["id"] not in selector["ids"]:
        return False
    for axis, entry in (selector.get("axes") or {}).items():
        if axes.get(axis) not in (entry if isinstance(entry, list) else [entry]):
            return False
    for axis, entry in (selector.get("not_axes") or {}).items():
        if axes.get(axis) in (entry if isinstance(entry, list) else [entry]):
            return False
    labels = set(cell.get("labels") or [])
    if "labels_any" in selector and not labels & set(selector["labels_any"]):
        return False
    if "labels_none" in selector and labels & set(selector["labels_none"]):
        return False
    for name, value in (selector.get("factors") or {}).items():
        if (cell.get("factors") or {}).get(name) not in (value if isinstance(value, list) else [value]):
            return False
    return True


def check_lists(lists):
    """The two lists of the campaign. Returns the counts. Raises CampaignError with the unit and the rule."""
    required = ("schema", "index", "protocol", "decided", "results_root", "hosts", "preflight", "kept", "units",
                "blocked", "levels", "tolerances", "comparisons")
    _fields(lists, required, ("note", "readings", "withdrawn"), "the lists")
    if lists["schema"] != LISTS_SCHEMA or lists["index"] != INDEX or lists["protocol"] != ws.PROTOCOL_NAME:
        raise CampaignError(f"the lists are a {LISTS_SCHEMA} object of {INDEX} for protocol {ws.PROTOCOL_NAME}")
    if lists["results_root"] != RESULTS_ROOT:
        raise CampaignError(f"the data of the campaign lies under {RESULTS_ROOT}, apart from the runs of the build steps")
    hosts = lists["hosts"]
    if not isinstance(hosts, dict) or not hosts:
        raise CampaignError("the lists name the hosts of the protocol with the states of each")
    for name, host in hosts.items():
        if not isinstance(host, dict) or not isinstance(host.get("states"), list) or not host["states"] \
                or any(not NAME.match(str(state)) for state in host["states"]):
            raise CampaignError(f"the host {name} names its states: {FULL_DEVICE}, or mig_off and mig_on")
    for check in lists["preflight"]:
        _fields(check, ("id", "hosts", "command", "timeout_s", "what"), ("lists", "note"), "a check of the preflight")
        if not NAME.match(str(check["id"])) or not isinstance(check["command"], list) or not check["command"] \
                or any(not isinstance(word, str) for word in check["command"]) or not _count(check["timeout_s"], 1) \
                or any(host not in hosts for host in check["hosts"]) or not _text(check["what"]):
            raise CampaignError(f"the check {check.get('id')!r} of the preflight names its hosts, its command as a list of "
                                "words, its timeout and what it holds")
    kept = lists["kept"]
    if not isinstance(kept, dict):
        raise CampaignError("kept names the jobs of the build steps that the campaign reads")
    for name, job in kept.items():
        _fields(job, ("index", "directory", "record", "host"), ("plan_sha256_16", "registry", "note"), f"the kept job {name}")
        if not ws.STEP.match(str(job["index"])) or not _text(job["directory"]) or not _text(job["record"]) \
                or job["host"] not in hosts:
            raise CampaignError(f"the kept job {name} names its step, its directory, the record that proves it and its host")
    seen, counts = {}, {name: {"units": 0, "built": 0} for name in LISTS}
    for unit in lists["units"]:
        where = f"the unit {unit.get('id')!r}" if isinstance(unit, dict) else "a unit"
        _fields(unit, UNIT_REQUIRED, UNIT_OPTIONAL, where)
        if not isinstance(unit["id"], str) or not NAME.match(unit["id"]) or unit["id"] in seen:
            raise CampaignError(f"{where} has a name of its own")
        if unit["list"] not in LISTS or unit["host"] not in hosts or not isinstance(unit["built"], bool):
            raise CampaignError(f"{where} is of the list " + " or ".join(LISTS) + ", on a host of the lists, built or not")
        states = unit["states"]
        if not isinstance(states, list) or not states or any(state not in hosts[unit["host"]]["states"] for state in states):
            raise CampaignError(f"{where} names the states of its host in which it runs: "
                                + ", ".join(hosts[unit["host"]]["states"]))
        if not isinstance(unit["covers"], list):
            raise CampaignError(f"{where} names the cells that it realizes as a list of selectors")
        for selector in unit["covers"]:
            _selector(selector, f"a selector of {where}")
        if not isinstance(unit["needs"], list) or any(name not in seen for name in unit["needs"]):
            raise CampaignError(f"{where} needs a unit that the list does not hold before it: a unit runs behind those "
                                "it reads")
        if any(seen[name]["host"] != unit["host"] for name in unit["needs"]):
            raise CampaignError(f"{where} needs a unit of another host: what a unit reads lies on its own host")
        if not _count(unit["repetitions"], 1) or (unit["list"] == "dataset" and unit["repetitions"] != 1):
            raise CampaignError(f"{where} declares its repetitions: one for a unit of the dataset, which is replayed once")
        if unit["lock"] not in LOCKS or not _count(unit["timeout_s"], 1) or not _text(unit["title"]):
            raise CampaignError(f"{where} says who holds the host, " + ", ".join(LOCKS) + ", its timeout and what it is")
        steps = unit["steps"]
        if not isinstance(steps, list) or (unit["built"] and not steps):
            raise CampaignError(f"{where} is built and names no step")
        for step in steps:
            if not isinstance(step, dict) or step.get("kind") not in STEP_KINDS or not _text(step.get("what")):
                raise CampaignError(f"a step of {where} is a " + ", ".join(STEP_KINDS) + " and says what it does")
            if step["kind"] == "process" and (not isinstance(step.get("command"), list) or not step["command"]
                                              or any(not isinstance(word, str) for word in step["command"])):
                raise CampaignError(f"a process of {where} names its command as a list of words")
            if "adverse" in step:
                check_adverse(step, where)
            if step["kind"] != "process" and not _text(step.get("adapter")):
                raise CampaignError(f"a {step['kind']} of {where} names its adapter")
        if unit["built"] == _text(unit["owed"]):
            raise CampaignError(f"{where}: a unit that is not built says what is owed for it, and a built unit owes nothing")
        inputs = unit["inputs"]
        _fields(inputs, (), ("sets", "kept", "files"), f"the inputs of {where}")
        if any(name not in kept for name in inputs.get("kept") or []):
            raise CampaignError(f"{where} reads a kept job that the lists do not name")
        seen[unit["id"]] = unit
        counts[unit["list"]]["units"] += 1
        counts[unit["list"]]["built"] += unit["built"]
    needed = {name for unit in lists["units"] for name in unit["needs"]}
    idle = [unit["id"] for unit in lists["units"] if not unit["covers"] and unit["id"] not in needed]
    if idle:
        raise CampaignError(f"the unit {idle[0]} realizes no cell and no unit needs it: a unit realizes cells by one "
                            "selector or more, or it leaves what a later unit reads")
    for rule in lists["blocked"]:
        _fields(rule, ("select", "reason", "shown_by", "written_by"), ("note",), "a rule of the blocked cells")
        _selector(rule["select"], "the selector of a rule of the blocked cells")
        if not _text(rule["reason"]) or not _text(rule["shown_by"]) or not ws.STEP.match(str(rule["written_by"])):
            raise CampaignError("a blocked cell carries the reason that a run showed, the run or the page that showed it "
                                "and the step that wrote it (rule 9)")
    for rule in lists.get("withdrawn") or []:
        _fields(rule, ("select", "reason", "decided", "written_by"), ("note", "reported_as"),
                "a rule of the withdrawn cells")
        _selector(rule["select"], "the selector of a rule of the withdrawn cells")
        if not _text(rule["reason"]) or not re.match(r"^\d{4}-\d\d-\d\d$", str(rule["decided"])) \
                or not ws.STEP.match(str(rule["written_by"])):
            raise CampaignError("a withdrawn cell carries the decision that withdrew it from this version, the day it was "
                                "decided and the step that wrote it: it is no blocked cell, which a run showed (rule 9)")
    for reader in lists["levels"]:
        check_reader(reader)
    tolerances = lists["tolerances"]
    if not isinstance(tolerances, dict) or any(not _number(value) or value < 0 for value in tolerances.values()):
        raise CampaignError("the tolerances of the lists are numbers that are not negative")
    return {"units": len(lists["units"]), "by_list": counts,
            "not_built": [unit["id"] for unit in lists["units"] if not unit["built"]],
            "hosts": {name: list(host["states"]) for name, host in hosts.items()}}


def coverage(lists, cells):
    """Which unit realizes which cell: {cell id: {"unit", "via", "status", "built"}}.

    A cell is realized by the one unit that selects it. A cell that shares the run of another is
    realized by the unit of that cell and is selected by none of its own, or by the same one. A
    blocked cell is realized by none. Two units that select one cell are refused, with both names.
    """
    units = {unit["id"]: unit for unit in lists["units"]}
    direct = {}
    for cell in cells:
        found = [unit["id"] for unit in lists["units"] if any(selects(selector, cell) for selector in unit["covers"])]
        if len(found) > 1:
            raise CampaignError(f"the cell {cell['id']} is selected by the units {' and '.join(found)}: a cell is realized "
                                "by one unit")
        direct[cell["id"]] = found[0] if found else None
    by_id = {cell["id"]: cell for cell in cells}
    made = {}
    for cell in cells:
        name, via = direct[cell["id"]], None
        shared = cell.get("shares_run_with")
        if shared is not None:
            if shared not in by_id:
                raise CampaignError(f"the cell {cell['id']} shares the run of {shared}, which is no cell of the list")
            if name is not None and direct[shared] not in (None, name):
                raise CampaignError(f"the cell {cell['id']} shares the run of {shared} and is selected by the unit {name}, "
                                    f"where {shared} is realized by {direct[shared]}")
            name, via = direct[shared] if direct[shared] is not None else name, shared
        blocked = cell["status"] != "planned"
        made[cell["id"]] = {"unit": None if blocked else name, "via": via, "status": cell["status"],
                            "built": bool(not blocked and name is not None and units[name]["built"]),
                            "family": cell["family"]}
    return made


def uncovered(found):
    """The planned cells that no built unit realizes: (without a unit, with a unit that is not built)."""
    none = sorted(name for name, item in found.items() if item["status"] == "planned" and item["unit"] is None)
    owed = sorted(name for name, item in found.items()
                  if item["status"] == "planned" and item["unit"] is not None and not item["built"])
    return none, owed


def cells_of_units(found):
    made = {}
    for name, item in sorted(found.items()):
        if item["unit"] is not None:
            made.setdefault(item["unit"], []).append(name)
    return made


def states_by_rules(lists, cells):
    """The planned cells that a rule of the lists writes as blocked or as withdrawn: {cell id: (status, reason)}."""
    rules = [("blocked", rule, f"{rule['reason']} ({rule['shown_by']})") for rule in lists["blocked"]]
    rules += [("withdrawn", rule, f"{rule['reason']} (decided {rule['decided']}, written by {rule['written_by']})")
              for rule in lists.get("withdrawn") or []]
    made = {}
    for cell in cells:
        if cell["status"] != "planned":
            continue
        mine = [(status, reason) for status, rule, reason in rules if selects(rule["select"], cell)]
        if len(mine) > 1:
            raise CampaignError(f"two rules of the blocked or withdrawn cells select the cell {cell['id']}")
        if mine:
            made[cell["id"]] = mine[0]
    return made


def blocked_by_rules(lists, cells):
    """The planned cells that a rule of the lists writes as blocked or as withdrawn: [(cell id, reason)]."""
    return [(name, reason) for name, (_, reason) in states_by_rules(lists, cells).items()]


def apply_blocked(lists, cells):
    """The cell list with the cells of every rule written in the state of the rule. Returns (cells, the ids that changed)."""
    found = states_by_rules(lists, cells)
    made = [dict(cell, status=found[cell["id"]][0], reason=found[cell["id"]][1]) if cell["id"] in found else cell
            for cell in cells]
    return made, sorted(found)


def cells_text(cells):
    """The bytes of a cell list: one object per line, in the key order it holds."""
    return "".join(json.dumps(cell, ensure_ascii=True) + "\n" for cell in cells)


# ---------------------------------------------------------------- the order of a session
def session_units(lists, protocol_host, state, which=None, only=None):
    """The built units of one host in one state, in the order of the list. which is a list name or None for both."""
    if protocol_host not in lists["hosts"]:
        raise CampaignError(f"the lists name no host {protocol_host!r}: " + ", ".join(lists["hosts"]))
    if state not in lists["hosts"][protocol_host]["states"]:
        raise CampaignError(f"the host {protocol_host} has no state {state!r}: " + ", ".join(
            lists["hosts"][protocol_host]["states"]))
    made = [unit for unit in lists["units"]
            if unit["host"] == protocol_host and state in unit["states"] and unit["built"]
            and which in (None, unit["list"]) and (only is None or unit["id"] in only)]
    if only is not None:
        missing = sorted(set(only) - {unit["id"] for unit in made})
        if missing:
            raise CampaignError(f"the unit {missing[0]} is no built unit of the host {protocol_host} in the state {state}")
    return made


def order_key(seed, unit, repetition):
    return hashlib.sha256(f"{seed}/{unit}/{repetition}".encode("ascii")).hexdigest()


def attempts_of(units, seed, rehearsal=False):
    """The attempts of a session, in their order: [{"unit", "list", "repetition", "order", "sample"}].

    The units of the dataset come first, in the order of the list, each once: a unit reads what
    the units before it left. The timed attempts follow in the seeded order of the protocol,
    which depends on the seed, the unit and the repetition alone, so two hosts give one order
    for one seed. A rehearsal runs every unit once. The first timed attempt of a session is run
    once before the order as its warm-up, which is no sample.
    """
    if not _count(seed):
        raise CampaignError("the order of a session takes the seed of the protocol")
    dataset = [{"unit": unit["id"], "list": "dataset", "repetition": 1, "sample": True}
               for unit in units if unit["list"] == "dataset"]
    timed = [{"unit": unit["id"], "list": "timed", "repetition": repetition, "sample": True}
             for unit in units if unit["list"] == "timed"
             for repetition in range(1, (1 if rehearsal else unit["repetitions"]) + 1)]
    timed.sort(key=lambda item: order_key(seed, item["unit"], item["repetition"]))
    warmup = [dict(timed[0], repetition=0, sample=False)] if timed else []
    made = dataset + warmup + timed
    for number, item in enumerate(made, 1):
        item["order"] = number
    return made


# ---------------------------------------------------------------- the record
def read_lines(path):
    """The lines of a campaign record. A file that does not exist holds none."""
    path = Path(path)
    if not path.is_file():
        return []
    made = []
    for number, text in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
        try:
            line = json.loads(text)
        except ValueError as error:
            raise CampaignError(f"{path}, line {number}: no JSON object: {error}") from None
        check_line(line, f"{path}, line {number}")
        made.append(line)
    return made


def check_line(line, where="a line of the campaign"):
    _fields(line, LINE_FIELDS, ("note", "counts"), where)
    if line["schema"] != CAMPAIGN_SCHEMA or line["outcome"] not in OUTCOMES or line["entries"] not in ENTRIES \
            or line["list"] not in LISTS or not _count(line["repetition"]) or not _count(line["attempt"], 1):
        raise CampaignError(f"{where} is no {CAMPAIGN_SCHEMA} line: it names its entries, its list, its repetition, its "
                            "attempt and one outcome of " + ", ".join(OUTCOMES))
    if (line["outcome"] == "executed") == _text(line["reason"]) and line["outcome"] != "executed":
        raise CampaignError(f"{where}: an attempt that was not executed says why")
    if line["graded"] and (line["entries"] != "held_out" or line["stage"] != "campaign"
                           or (line["protocol"] or {}).get("status") != "frozen"):
        raise CampaignError(f"{where} says that it is graded and is no line of the frozen protocol on held-out entries")
    return line


def line_of(found, session, item, unit, cells, attempt, outcome, reason, began, ended, seconds, directory, inputs, steps):
    """One campaign/v1 line. found is what check_entries returned, session what the runner read of its host."""
    line = {"schema": CAMPAIGN_SCHEMA, "protocol": dict(found["protocol"]), "stage": found["stage"],
            "entries": found["entries"], "graded": bool(found["graded"] and item["sample"]), "sample": bool(item["sample"]),
            "host": session["host"], "protocol_host": session["protocol_host"], "state": session["state"],
            "session": session["session"], "list": unit["list"], "unit": unit["id"], "cells": list(cells),
            "repetition": item["repetition"], "attempt": attempt, "order": item["order"], "outcome": outcome,
            "reason": None if reason is None else printable(reason), "began_utc": began, "ended_utc": ended,
            "seconds": seconds, "commit": session.get("commit"), "committed": session.get("committed"),
            "directory": directory, "inputs_sha256": dict(inputs or {}), "steps": list(steps or [])}
    return check_line(line)


def append_line(path, line):
    """One line more in a record. A record grows and is never written again."""
    check_line(line)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="ascii") as stream:
        stream.write(json.dumps(line, sort_keys=True, ensure_ascii=True) + "\n")
    return line


def executed(lines):
    """The attempts of a record that were executed: {(unit, repetition)}."""
    return {(line["unit"], line["repetition"]) for line in lines if line["outcome"] == "executed"}


def remaining(order, lines):
    """What a session still runs: the attempts of the order that no line of the record executed."""
    done = executed(lines)
    return [item for item in order if (item["unit"], item["repetition"]) not in done]


def with_warmup(left, order):
    """What a session runs, with its warm-up: a session that times an attempt warms the host up first.

    The warm-up of the order is in a record once it was executed, and a later session that
    resumes the timed list starts on a host that is cold again. It runs the warm-up as a new
    attempt, which is no sample, before its first timed attempt.
    """
    timed = [item for item in left if item["list"] == "timed"]
    if not timed or any(not item["sample"] for item in timed):
        return list(left)
    warmup = [item for item in order if item["list"] == "timed" and not item["sample"]]
    first = left.index(timed[0])
    return list(left[:first]) + warmup[:1] + list(left[first:])


def next_attempt(lines, unit, repetition):
    return 1 + sum(1 for line in lines if line["unit"] == unit and line["repetition"] == repetition)


def graded_lines(lines, seal):
    """The lines that a reduction reads: executed samples of the frozen protocol of this seal, on held-out entries."""
    return [line for line in lines if line["graded"] and line["sample"] and line["outcome"] == "executed"
            and line["entries"] == "held_out" and line["protocol"].get("sha256") == seal]


def summary_of(lines, order=None):
    """What a record holds, by unit: its attempts, its outcomes and the seconds of its executed attempts."""
    made = {}
    for line in lines:
        item = made.setdefault(line["unit"], {"attempts": 0, "executed": 0, "samples": 0, "seconds": [],
                                              "outcomes": {name: 0 for name in OUTCOMES}, "last_reason": None})
        item["attempts"] += 1
        item["outcomes"][line["outcome"]] += 1
        if line["outcome"] == "executed":
            item["executed"] += 1
            item["samples"] += bool(line["sample"])
            item["seconds"].append(line["seconds"])
        else:
            item["last_reason"] = line["reason"]
    left = None if order is None else [f"{item['unit']} r{item['repetition']}" for item in remaining(order, lines)]
    return {"lines": len(lines), "units": made, "remaining": left}


def merged(host_files):
    """The lines of several hosts as one record, in the order they began. A line that two files hold is kept once."""
    seen, made = set(), []
    for path in host_files:
        for line in read_lines(path):
            name = sha256_of(line)
            if name not in seen:
                seen.add(name)
                made.append(line)
    return sorted(made, key=lambda line: (line["began_utc"] or "", line["host"], line["order"], line["attempt"]))


# ---------------------------------------------------------------- inputs by hash
def check_set(set_dir, expected_sha256, name, row_hash=file_sha256):
    """A traced set against the hash that the protocol holds of its manifest. Returns the hash.

    Where the manifest of the set has another hash, the set changed after the protocol recorded
    it. Where the manifest holds, every entry is held to the hash that the manifest names for it,
    and the first one that differs is named: a cell whose episode changed is refused by name.
    """
    set_dir = Path(set_dir)
    path = set_dir / "manifest.json"
    if not path.is_file():
        raise CampaignError(f"the set {name} is not traced on this host ({set_dir})")
    found = file_sha256(path)
    if expected_sha256 is None:
        raise CampaignError(f"the protocol holds no hash of the set {name}: a set is replayed by its hash")
    if found != expected_sha256:
        raise CampaignError(f"the set {name} has the manifest {found[:16]} and the protocol holds {expected_sha256[:16]}: "
                            "a changed set is a new version of the protocol")
    manifest = load_json(path)
    for row in manifest.get("episodes") or []:
        entry = set_dir / row["directory"] / "manifest.json"
        if not entry.is_file() or row_hash(entry) != row["manifest_sha256"]:
            raise CampaignError(f"the entry {row['episode_id']} of the set {name} no longer has the hash that its set "
                                f"holds of it ({entry}): the unit is refused")
    return found


def inputs_of(unit, lists, protocol, root, data_root="data/episodes", row_hash=file_sha256):
    """Every input of a unit by hash, read now: {name: sha256}. Raises CampaignError where one left its hash."""
    root, made = Path(root), {}
    inputs = unit["inputs"]
    for name in inputs.get("sets") or []:
        if name not in protocol["sets"]:
            raise CampaignError(f"the unit {unit['id']} replays the set {name}, which the protocol does not hold")
        made[f"set:{name}"] = check_set(root / data_root / name, protocol["sets"][name]["sha256"], name, row_hash)
    for name in inputs.get("kept") or []:
        job = lists["kept"][name]
        record = root / job["directory"] / job["record"]
        if not record.is_file():
            raise CampaignError(f"the unit {unit['id']} reads the kept job of {job['index']}, and {record} is not on this "
                                "host: the job directories that the freeze names are kept and copied, never made again")
        made[f"kept:{name}"] = file_sha256(record)
    for name in inputs.get("files") or []:
        if not (root / name).is_file():
            raise CampaignError(f"the unit {unit['id']} reads {name}, which this tree does not hold")
        made[f"file:{name}"] = file_sha256(root / name)
    return made


def changed_inputs(now, before):
    """The inputs of a unit that have another hash than an earlier attempt of it recorded, by name."""
    return sorted(name for name, value in before.items() if name in now and now[name] != value)


# ---------------------------------------------------------------- levels that the rehearsal derives
def check_reader(reader):
    """How the samples of one level are read from the raw records of a unit: a field of the lines of some files."""
    _fields(reader, ("level", "receiver", "units", "glob", "value", "scale_to_us", "boundary"),
            ("minus", "where", "path_has", "note"), "a reader of the levels")
    if reader["level"] not in LEVEL_NAMES or not isinstance(reader["units"], list) or not reader["units"] \
            or not _text(reader["glob"]) or not _text(reader["value"]) or not _number(reader["scale_to_us"]) \
            or reader["scale_to_us"] <= 0 or not _text(reader["boundary"]) or not NAME.match(str(reader["receiver"])):
        raise CampaignError("a reader of the levels names its level, " + " or ".join(LEVEL_NAMES) + ", its receiver, its "
                            "units, the files it reads, the field it takes, the factor to microseconds and the boundary "
                            "it measures")
    if "path_has" in reader and (not isinstance(reader["path_has"], list) or not reader["path_has"]
                                 or any(not _text(mark) for mark in reader["path_has"])):
        raise CampaignError("a reader of the levels names the marks of the paths it reads as a list of texts")
    if "where" in reader and not isinstance(reader["where"], dict):
        raise CampaignError("a reader of the levels filters by an object of a field and its value")
    return reader


def _at(line, name):
    for key in name.split("."):
        if not isinstance(line, dict) or key not in line:
            return None
        line = line[key]
    return line


def samples_of(reader, texts):
    """The samples of one reader from the texts of its files, in microseconds: (samples, lines read, lines left out)."""
    samples, read, left = [], 0, 0
    for text in texts:
        for raw in text.splitlines():
            if not raw.strip():
                continue
            read += 1
            try:
                line = json.loads(raw)
            except ValueError:
                left += 1
                continue
            value, minus = _at(line, reader["value"]), _at(line, reader["minus"]) if reader.get("minus") else 0
            kept = all(_at(line, name) == wanted for name, wanted in (reader.get("where") or {}).items())
            if not kept or not _number(value) or not _number(minus):
                left += 1
                continue
            samples.append((value - minus) * reader["scale_to_us"])
    return samples, read, left


def check_derivation(rule):
    """The rule of a derived level, written into the protocol before the rehearsal starts (rule 3)."""
    _fields(rule, ("quantile", "rank", "margin", "least_count", "written_utc", "basis"), ("note",), "the rule of a derived level")
    quantile = rule["quantile"]
    if not _number(quantile) or not 0 < quantile < 1 or rule["rank"] != "nearest":
        raise CampaignError("a derived level takes a quantile between 0 and 1 by nearest rank")
    if not _number(rule["margin"]) or rule["margin"] < 1:
        raise CampaignError("the margin of a derived level is a factor of one or more")
    needed = least_count(quantile)
    if not _count(rule["least_count"]) or rule["least_count"] < needed:
        raise CampaignError(f"the quantile {quantile:g} needs {needed} samples by nearest rank, and the rule declares "
                            f"{rule['least_count']!r}")
    if not UTC.match(str(rule["written_utc"])) or not _text(rule["basis"]):
        raise CampaignError("the rule of a derived level carries the time it was written at, in UTC, and its basis")
    return rule


def least_count(quantile):
    """The fewest samples at which the nearest rank of a quantile is not the largest sample by construction."""
    return int(math.ceil(1.0 / (1.0 - quantile) - 1e-9))


def nearest_rank(samples, quantile, least=None):
    """The quantile of some samples by nearest rank. Too few samples are refused with the count the quantile needs."""
    needed = max(least_count(quantile), least or 0)
    if len(samples) < needed:
        raise CampaignError(f"{len(samples)} samples are refused for the quantile {quantile:g}: it needs {needed}")
    ordered = sorted(samples)
    return ordered[max(1, int(math.ceil(quantile * len(ordered) - 1e-9))) - 1]


def derive(samples, rule):
    """One derived level from its samples, in microseconds, with what it was derived from."""
    check_derivation(rule)
    at = nearest_rank(samples, rule["quantile"], rule["least_count"])
    return {"us": at * rule["margin"], "quantile_us": at, "quantile": rule["quantile"], "margin": rule["margin"],
            "samples": len(samples), "median_us": nearest_rank(samples, 0.5), "max_us": max(samples)}


def check_derived_inputs(rule, rehearsal_began_utc, entries, groups):
    """May these runs derive a level? A rule written after the rehearsal began and a held-out input are refused."""
    check_derivation(rule)
    if not UTC.match(str(rehearsal_began_utc)) or rule["written_utc"] > rehearsal_began_utc:
        raise CampaignError(f"the rule of a derived level was written at {rule['written_utc']}, and the rehearsal began at "
                            f"{rehearsal_began_utc}: the quantile, the margin and the least count are written before "
                            "the rehearsal starts")
    wrong = [group for group in groups if group not in ws.OPEN_GROUPS]
    if entries != "validation" or wrong:
        raise CampaignError(f"a derived level reads the validation runs of the rehearsal, and this input names "
                            f"{(wrong or [entries])[0]!r}: a held-out entry is no input of a level")


def derived_levels(declared, rule, hosts, written_utc):
    """The second levels file: the declared numerology, the rule, and what each host and cell gave. It grades nothing."""
    record = {"schema": ws.LEVELS_SCHEMA, "protocol": ws.PROTOCOL_NAME, "status": DERIVED_STATE, "written_utc": written_utc,
              "numerology": dict(declared["numerology"]), "rule": dict(rule), "hosts": hosts,
              "declared": {"radio_allowance_us": declared["radio_allowance"]["us"],
                           "d_slot_us": declared["sensing_deadlines"]["d_slot"]["us"],
                           "d_period_us": declared["sensing_deadlines"]["d_period"]["us"]},
              "note": "Derived from the validation runs of the rehearsal by the rule above. A derived level is "
                      "reported beside the declared ones and grades and ranks nothing."}
    return check_derived(record)


def check_derived(record):
    _fields(record, ("schema", "protocol", "status", "written_utc", "numerology", "rule", "hosts", "declared", "note"), (),
            "the derived levels")
    if record["schema"] != ws.LEVELS_SCHEMA or record["status"] != DERIVED_STATE or ws.grades(record):
        raise CampaignError(f"the derived levels are a {ws.LEVELS_SCHEMA} object under the status {DERIVED_STATE}, which "
                            "grades nothing")
    check_derivation(record["rule"])
    for host, cells in record["hosts"].items():
        for cell, levels in cells.items():
            if cell not in ws.AXES["cell"]:
                raise CampaignError(f"the derived levels of {host} name the cell {cell!r}")
            for name, level in levels.items():
                if name not in LEVEL_NAMES or not isinstance(level, dict) or "state" not in level:
                    raise CampaignError(f"the derived level {name} of {host} at {cell} is no level of " + ", ".join(LEVEL_NAMES))
    return record


# ---------------------------------------------------------------- ties and the spread of a fit
def ties_of(scores, threshold):
    """How a frozen threshold reads the scores of a row: its alerts under both readings of a tie.

    A threshold is frozen at the score of a validation window, and a decision is a strict
    comparison: a score equal to its threshold is no alert. depends says by how many windows
    the count of decisions would move under the other reading.
    """
    ties = sum(1 for value in scores if value == threshold)
    above = sum(1 for value in scores if value > threshold)
    return {"windows": len(scores), "ties": ties, "strict": above, "inclusive": above + ties, "depends": ties}


def reported_by(found, allowed=1):
    """Is a row reported by its count of decisions, or by its area under the curve (the reading of a tie, I-12)?"""
    return "count" if found["depends"] <= allowed else "area_under_curve"


def decisions_of(scores, labels, threshold, allowed=1):
    """The decisions of one row at one frozen threshold, with its ties: a score above its threshold is an alert.

    A window without a score, None, is no alert and is counted apart: it stays in the
    denominator of its class.
    """
    if len(scores) != len(labels):
        raise CampaignError("there is one label for every score of a row")
    if not _number(threshold):
        raise CampaignError("a row is decided at a threshold that is a number")
    known = [(value, label) for value, label in zip(scores, labels) if value is not None]
    found = ties_of([value for value, _ in known], threshold)
    found.update(windows=len(scores), without_a_score=len(scores) - len(known),
                 target_present=sum(1 for label in labels if label == 1),
                 target_absent=sum(1 for label in labels if label == 0),
                 detected=sum(1 for value, label in known if label == 1 and value > threshold),
                 false_alarms=sum(1 for value, label in known if label == 0 and value > threshold))
    found["reported_by"] = reported_by(found, allowed)
    return found


def spread_of(scores):
    """The standard deviation of the scores of a row, against which a difference of an executed arm is read."""
    values = [float(value) for value in scores if value is not None]
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def parity_of(identifier, arm, windows, scores, kept_windows, kept_scores, tolerance, threshold=None):
    """How far the scores of a run lie from those that a kept job wrote for the same windows.

    The windows are joined by their names. A window that one side holds and the other does not
    is counted, and a row is within the tolerance where every window is joined and no score
    differs by more than it. The row also says the spread of its scores, on how many windows a
    score is not the kept one, and, where the frozen threshold is given, how many decisions at
    it are not those of the kept scores.
    """
    kept = dict(zip(kept_windows, kept_scores))
    joined = [(value, kept[name]) for name, value in zip(windows, scores)
              if name in kept and value is not None and kept[name] is not None]
    largest = max((abs(mine - theirs) for mine, theirs in joined), default=None)
    alone = len(windows) + len(kept) - 2 * sum(1 for name in windows if name in kept)
    within = bool(joined) and alone == 0 and largest <= tolerance
    said = (f"by {largest:.3g}" if largest is not None else "on no window that both hold") \
        + (f", and {alone} window(s) are held by one side alone" if alone else "")
    return {"id": identifier, "arm": arm, "windows": len(windows), "of_the_kept_job": len(kept), "joined": len(joined),
            "held_by_one_side": alone, "largest_difference": largest, "within": within, "said": said,
            "spread": spread_of(scores), "differ": sum(1 for mine, theirs in joined if mine != theirs),
            "decisions_that_change": None if threshold is None else
            sum(1 for mine, theirs in joined if (mine > threshold) != (theirs > threshold))}


def tolerance_of(lists, adapter):
    """How far the validation scores of a decider may lie from those of its kept job: its own entry, or the common one."""
    tolerances = lists["tolerances"]
    return float(tolerances.get(f"parity_logit_{adapter}", tolerances["parity_logit"]))


def parity_entry(unit, summary, spreads=None):
    """What one decide step of a rehearsal says of its parity with the kept job, from its summary: one entry of a record.

    It holds the counts, the largest difference of a score over the step and for each arm, the
    windows that one side holds alone and, for each arm, the largest difference against the
    spread of the scores of its row. spreads gives that spread for each row of the summary, in
    their order, where a row was written before it held one. The freeze holds each entry to
    the tolerances of the lists, which are set once, from what the whole rehearsal showed.
    """
    rows = summary["parity"]["rows"]
    by_arm, over, changed, known = {}, {}, {}, 0
    for number, row in enumerate(rows):
        if row["largest_difference"] is None:
            continue
        by_arm[row["arm"]] = max(by_arm.get(row["arm"], 0.0), row["largest_difference"])
        spread = row.get("spread") if row.get("spread") is not None else (spreads[number] if spreads else None)
        if spread is not None:
            known += 1
            share = row["largest_difference"] / spread if spread > 0 else (0.0 if row["largest_difference"] == 0 else None)
            if share is None:
                over[row["arm"]] = None
            elif over.get(row["arm"], 0.0) is not None:
                over[row["arm"]] = max(over.get(row["arm"], 0.0), share)
        if row.get("decisions_that_change") is not None:
            changed[row["arm"]] = changed.get(row["arm"], 0) + row["decisions_that_change"]
    worst = max((row for row in rows if row["largest_difference"] is not None),
                key=lambda row: row["largest_difference"], default=None)
    return {"unit": unit, "cell": summary.get("cell"), "adapter": summary.get("adapter"), "compared": len(rows),
            "joined": sum(row["joined"] for row in rows), "held_by_one_side": sum(row["held_by_one_side"] for row in rows),
            "largest_difference": None if worst is None else worst["largest_difference"],
            "worst": None if worst is None else {"id": worst["id"], "arm": worst["arm"]},
            "by_arm": dict(sorted(by_arm.items())), "over_spread_by_arm": dict(sorted(over.items())),
            "rows_with_a_spread": known, "decisions_that_change_by_arm": dict(sorted(changed.items()))}


def parity_problem(entry, lists):
    """Why the parity of one decide step of a rehearsal stops a freeze, or None where it holds.

    An arm that a replay forms again bit for bit is held to the tolerance of a score. An arm
    of the executed estimate is held against the spread of the scores of its row: the largest
    difference of a score is at most the share of that spread which the lists declare.
    """
    where = f"the unit {entry['unit']} ({entry['adapter']} at {entry['cell']})"
    if entry["compared"] and (entry["held_by_one_side"] or not entry["joined"]):
        return (f"{where} formed windows that its kept job does not hold, or the reverse, {entry['held_by_one_side']} in "
                "all: the windows of the rehearsal are not those the artifacts were frozen on")
    allowed, share = tolerance_of(lists, entry["adapter"]), lists["tolerances"].get(SHARE_OF_SPREAD)
    over = entry.get("over_spread_by_arm") or {}
    for arm, largest in sorted(entry["by_arm"].items()):
        if largest <= allowed:
            continue
        if arm in REPEATED_ARMS or share is None:
            return (f"{where}: the validation scores of the rehearsal lie up to {largest:.3g} from those of the kept job on "
                    f"the arm {arm}, and the lists allow {allowed:g}"
                    + (": a replay forms the records of this arm again bit for bit, and a score that differs is a fault "
                       "to find" if arm in REPEATED_ARMS else
                       f". The tolerance is set in the lists before the freeze, from what the rehearsal showed and with its "
                       f"reason: tolerances.parity_logit_{entry['adapter']}, or tolerances.{SHARE_OF_SPREAD} for the arms "
                       "of the executed estimate"))
        if arm not in over:
            return (f"{where}: the scores of the arm {arm} lie up to {largest:.3g} from those of the kept job, and the "
                    "record of the rehearsal holds no spread of their rows to read that against: write the record again, "
                    "python scripts/run_workshop.py record")
        if over[arm] is None or over[arm] > share:
            return (f"{where}: on the arm {arm} of the executed estimate a score lies "
                    + ("from its kept one in a row whose scores have no spread" if over[arm] is None else
                       f"{over[arm]:.3g} of the spread of its row from its kept one")
                    + f", and the lists allow {share:g} of it (tolerances.{SHARE_OF_SPREAD}): a difference of that size is "
                      "no repeat of the receiver's estimate, and is found before the freeze")
    return None


def reads(reader, relative):
    """Does a reader of the levels read the file at this path, relative to the output of an attempt?"""
    marks = reader.get("path_has")
    text = "/" + Path(relative).as_posix()
    return marks is None or any(mark in text for mark in marks)


def claims_difference(differences, intervals, spread):
    """Is a difference between two rows of a fitted chain claimed (rules 5 and 15)?

    It is claimed where it is larger than the spread of a fit in every seed and its interval
    excludes zero in every seed. A spread of zero supports no claim: it says that two fits did
    not differ on this row, and nothing about a third.
    """
    if len(differences) != len(intervals) or not differences:
        raise CampaignError("a difference is stated for every seed, each with its interval")
    excludes = [low > 0 or high < 0 for low, high in intervals]
    exceeds = [abs(value) > spread for value in differences] if spread and spread > 0 else [False] * len(differences)
    signs = {value > 0 for value in differences}
    return {"claimed": bool(spread and spread > 0 and all(excludes) and all(exceeds) and len(signs) == 1),
            "interval_excludes_zero": excludes, "exceeds_spread": exceeds, "spread": spread,
            "one_sign": len(signs) == 1,
            "why_not": None if spread and spread > 0 else "the spread of a fit is zero on this row, which supports no claim"}


# ---------------------------------------------------------------- the comparisons that the freeze declares
def comparisons_of(protocol, cells, scopes=None):
    """Every comparison of the cell list, as the freeze declares it, with its count.

    A pair of the list is one comparison in each scope that its family declares, and where its
    cells report a latency it is stated at both deadlines of the levels: neither is the primary
    one. A family that varies the arms of a cell compares each arm with the first. A blocked
    or a withdrawn cell enters no comparison.
    """
    families = ws.families_of(protocol)
    by_id = {cell["id"]: cell for cell in cells}
    scopes = scopes or {}
    made = []
    for cell in cells:
        if cell["status"] != "planned":
            continue
        family = families[cell["family"]]
        timed = "latency" in cell["reports"]
        deadlines = list(ws.BOTH_DEADLINES) if timed else []
        if family["vary"] == ["arm"]:
            for arm in cell["arms"][1:]:
                made.append({"id": f"{cell['id']}:{arm}-vs-{cell['arms'][0]}", "family": cell["family"],
                             "claim": cell["claim"], "row": cell["id"], "control": cell["id"], "varies": "arm",
                             "arms": [arm, cell["arms"][0]], "scopes": ["set"], "deadlines": deadlines})
            continue
        other = cell["paired_with"]
        if other is None or by_id[other]["status"] != "planned":
            continue
        key = ws.check_pair(cell, by_id[other], family["vary"])
        wanted = scopes.get(cell["family"], {})
        factor = (cell.get("factors") or {}).get(wanted.get("factor")) if wanted else None
        made.append({"id": f"{cell['id']}-vs-{other}", "family": cell["family"], "claim": cell["claim"], "row": cell["id"],
                     "control": other, "varies": key, "arms": None,
                     "scopes": list(wanted["values"][factor]) if factor in (wanted.get("values") or {}) else ["set"],
                     "deadlines": deadlines})
    return made


def count_comparisons(found):
    """The count of the comparisons: by family, and with every scope and deadline of each."""
    by_family = {}
    for item in found:
        entry = by_family.setdefault(item["family"], {"comparisons": 0, "stated": 0})
        entry["comparisons"] += 1
        entry["stated"] += len(item["scopes"]) * max(1, len(item["deadlines"]))
    return {"comparisons": len(found), "stated": sum(entry["stated"] for entry in by_family.values()),
            "by_family": dict(sorted(by_family.items(), key=lambda pair: int(pair[0][1:])))}


# ---------------------------------------------------------------- what a rehearsal showed
def rehearsal_record(found, session, order, lines, ties, utc, parity=None):
    """The ws-rehearsal/v1 record of one host and state: what every unit of its order did on validation entries."""
    if found["entries"] != "validation":
        raise CampaignError("the record of a rehearsal is written from a run on validation entries")
    mine = [line for line in lines if line["host"] == session["host"] and line["state"] == session["state"]]
    units = {}
    for item in order:
        if not item["sample"]:
            continue
        done = [line for line in mine if line["unit"] == item["unit"] and line["outcome"] == "executed" and line["sample"]]
        last = [line for line in mine if line["unit"] == item["unit"]][-1:] or [None]
        units[item["unit"]] = {"list": item["list"], "executed": bool(done),
                               "seconds": done[-1]["seconds"] if done else None,
                               "attempts": sum(1 for line in mine if line["unit"] == item["unit"]),
                               "cells": done[-1]["cells"] if done else [],
                               "outcome": last[0]["outcome"] if last[0] else None,
                               "reason": last[0]["reason"] if last[0] else "the unit was not started",
                               "commit": done[-1]["commit"] if done else None,
                               "committed": done[-1]["committed"] if done else None}
    began = min((line["began_utc"] for line in mine if line["began_utc"]), default=None)
    record = {"schema": REHEARSAL_SCHEMA, "index": INDEX, "protocol": dict(found["protocol"]), "host": session["host"],
              "protocol_host": session["protocol_host"], "state": session["state"], "began_utc": began, "written_utc": utc,
              "units": units, "whole": all(unit["executed"] for unit in units.values()) and bool(units),
              "seconds": {name: sum(unit["seconds"] or 0 for unit in units.values() if unit["list"] == name) for name in LISTS},
              "ties": ties, "parity": list(parity or []), "lines": len(mine), "graded": False}
    return record


def rehearsed_units(records):
    """The units that some rehearsal record holds as executed: {unit: its entry with the host and the state}."""
    made = {}
    for record in records:
        if not isinstance(record, dict) or record.get("schema") != REHEARSAL_SCHEMA:
            raise CampaignError(f"a record of a rehearsal is a {REHEARSAL_SCHEMA} object")
        for name, unit in record["units"].items():
            if unit["executed"]:
                made[name] = dict(unit, host=record["host"], state=record["state"])
    return made


# ---------------------------------------------------------------- the freeze
def check_campaign_field(protocol):
    """What I-15 wrote into the protocol for the campaign: the lists, the rule of a derived level and three rules."""
    found = protocol.get(ws.CAMPAIGN_FIELD)
    _fields(found, ("lists", "results_root", "derivation", "tie", "spread", "collection"),
            ("rehearsal", "comparisons", "frozen_utc", "cut", "note", "registries", "derived_levels"),
            f"the field {ws.CAMPAIGN_FIELD} of the protocol")
    if found["results_root"] != RESULTS_ROOT or (found["lists"] or {}).get("path") != f"experiments/infocom_ws/{LISTS_FILE}":
        raise CampaignError(f"the protocol names the lists experiments/infocom_ws/{LISTS_FILE} and the root {RESULTS_ROOT}")
    check_derivation(found["derivation"])
    for name in ("tie", "spread", "collection"):
        if not isinstance(found[name], dict) or not _text(found[name].get("rule")):
            raise CampaignError(f"the protocol states the rule of its {name} before it is hashed")
    return found


def bound_levels(rehearsals, derived):
    """The derived levels as the freeze binds them. derived is {"sha256", "record"} of levels_derived.json, or None.

    A rehearsal that executed a timed unit has its levels in that record, for its host and
    state, before the freeze: a level that is derived behind the freeze was derived from no
    rehearsal of the protocol that was frozen.
    """
    timed = [record for record in rehearsals
             if any(unit["executed"] and unit["list"] == "timed" for unit in record["units"].values())]
    if not timed:
        return None
    if derived is None:
        raise CampaignError(f"{DERIVED_FILE} is not in the tree, and {len(timed)} rehearsal(s) executed timed units: derive "
                            "the levels on each host first, python scripts/run_workshop.py derive --write, and commit them")
    hosts = sorted(check_derived(derived["record"])["hosts"])
    for record in timed:
        mine = f"{record['host']}:{record['state']}:"
        if not any(name.startswith(mine) for name in hosts):
            raise CampaignError(f"{DERIVED_FILE} holds no level of the host {record['host']} in the state {record['state']}, "
                                "whose rehearsal executed timed units: python scripts/run_workshop.py derive --write there")
    return {"path": f"experiments/infocom_ws/{DERIVED_FILE}", "sha256": derived["sha256"], "status": DERIVED_STATE,
            "hosts": hosts, "written_utc": derived["record"]["written_utc"],
            "said": "reported beside the declared levels for its host and cell: it grades and ranks nothing"}


def freeze(records, lists, rehearsals, registries, runner_files, lists_sha256, by, utc, commit=None, cut=None, scopes=None,
           derived=None):
    """The frozen records of protocol W from its draft. Returns (protocol, cells, the ws-freeze/v1 record).

    records is ws.Records of the draft. rehearsals are the ws-rehearsal/v1 records of the hosts,
    registries {step: [artifact entries]} what the kept jobs registered and the draft does not
    hold yet, runner_files {path: sha256} the files of the runner. Nothing is written here.

    Refused, each with its reason: a protocol that is no draft; a planned cell that no built
    unit realizes, or whose unit no rehearsal executed; a cell of a rule that is not written as
    blocked; an artifact that a registry and the draft hold under two hashes; a rule of a derived
    level that was written after a rehearsal began; and a decide step of a rehearsal whose
    validation scores lie further from those of its kept job than the lists allow.
    """
    protocol, cells = json.loads(json.dumps(records.protocol)), [dict(cell) for cell in records.cells]
    if protocol.get("status") != "draft":
        raise CampaignError(f"protocol {protocol.get('protocol')} version {protocol.get('version')} is "
                            f"{protocol.get('status')!r}: it is frozen once, and a change after that is a new version")
    ws.check_records(records)
    check_lists(lists)
    field = check_campaign_field(protocol)
    open_rules = blocked_by_rules(lists, cells)
    if open_rules:
        raise CampaignError(f"the cell {open_rules[0][0]} is planned, and a rule of the lists says that it is blocked or "
                            "withdrawn: write those cells first, python scripts/run_workshop.py block --write")
    found = coverage(lists, cells)
    none, owed = uncovered(found)
    if none:
        raise CampaignError(f"{len(none)} planned cell(s) are realized by no unit, {_some(none, 4)}: a cell is executed, "
                            "or blocked with the reason that a run showed, before the freeze")
    if owed:
        raise CampaignError(f"{len(owed)} planned cell(s) are of a unit that is not built, {_some(owed, 4)} "
                            f"({_some(sorted({found[name]['unit'] for name in owed}), 6)}): a cell that does not function "
                            "is repaired before the freeze and never after it")
    done = rehearsed_units(rehearsals)
    used = sorted({item["unit"] for item in found.values() if item["unit"] is not None})
    missing = [name for name in used if name not in done]
    if missing:
        raise CampaignError(f"no rehearsal executed the unit(s) {_some(missing)}: both lists run once on validation "
                            "entries, on each host, before the freeze")
    for record in rehearsals:
        if record["began_utc"] is not None:
            check_derived_inputs(field["derivation"], record["began_utc"], "validation", ws.OPEN_GROUPS)
        for entry in record.get("parity") or []:
            problem = parity_problem(entry, lists)
            if problem:
                raise CampaignError(f"the rehearsal of {record['host']}: {problem}")
    levels = bound_levels(rehearsals, derived)
    # The seconds that a repetition took in the rehearsal, for every cell of a unit.
    by_unit = cells_of_units(found)
    for cell in cells:
        unit = found[cell["id"]]["unit"]
        if unit is not None and done[unit]["seconds"] is not None and done[unit]["seconds"] > 0:
            cell["duration"] = dict(cell["duration"], seconds=round(float(done[unit]["seconds"]), 3))
    # Every artifact that a kept job registered, by hash.
    held = {item["id"]: item for item in protocol["artifacts"]}
    for step, entries in sorted((registries or {}).items()):
        for entry in entries:
            if not _text(entry.get("id")) or not ws.SHA256.match(str(entry.get("sha256"))):
                raise CampaignError(f"an artifact of the registry of {step} names no identifier or no hash")
            if entry["id"] in held:
                if held[entry["id"]]["sha256"] != entry["sha256"]:
                    raise CampaignError(f"the artifact {entry['id']} has the hash {entry['sha256'][:16]} in the registry of "
                                        f"{step} and {held[entry['id']]['sha256'][:16]} in the draft")
                continue
            held[entry["id"]] = entry
            protocol["artifacts"].append(entry)
    comparisons = comparisons_of(protocol, cells, scopes)
    protocol["comparisons"] = comparisons
    protocol["runner"] = dict(protocol["runner"], sha256=sha256_of(dict(sorted(runner_files.items()))),
                              files=dict(sorted(runner_files.items())))
    protocol["reduction"] = dict(protocol["reduction"],
                                 open_until="I-17 builds the reduction behind the collection and fills this slot before "
                                            "a number is reduced: the comparisons and their decision rules are frozen "
                                            "here, and filling the slot is no new version")
    protocol["primary_endpoint"] = {
        "deadline": None, "stated_at": list(ws.BOTH_DEADLINES),
        "reason": "neither deadline is the primary one (answer 4 of 2026-12-09): every endpoint that names a deadline is "
                  "stated at d_slot and at d_period from the same records, and beside them at the derived level of its "
                  "host and cell, which ranks nothing",
        "fixed": "at the freeze"}
    field.update(lists=dict(field["lists"], sha256=lists_sha256), frozen_utc=utc,
                 comparisons=count_comparisons(comparisons), cut=list(cut or []),
                 rehearsal={f"{record['host']}:{record['state']}": {
                     "sha256": sha256_of(record), "units": sorted(record["units"]), "whole": record["whole"],
                     "seconds": record["seconds"]} for record in rehearsals})
    if levels is not None:
        field["derived_levels"] = levels
    text = cells_text(cells)
    protocol["records"]["cells"]["sha256"] = hashlib.sha256(text.encode("ascii")).hexdigest()
    protocol["records"]["levels"]["sha256"] = file_sha256(records.directory / ws.LEVELS_FILE)
    protocol["records"]["claims"] = dict(protocol["records"]["claims"], sha256=None,
                                         open_until="I-17 binds every entry of the claim map to its runs: the map "
                                                    "changes behind the freeze by design, and its claims and families "
                                                    "are held by the families of this record")
    protocol["status"] = "frozen"
    protocol["note"] = (f"Frozen by implementation index {INDEX}. Every hash is filled but the two slots that say until "
                        "when they stay open. A changed threshold, split or rule is a new version, graded on the group "
                        "reserve.")
    tag = TAG.format(version=protocol["version"])
    protocol["seal"] = None
    seal = ws.protocol_sha256(protocol)
    protocol["seal"] = {"sha256": seal, "utc": utc, "by": by, "tag": tag, "commit_before": commit}
    blocked = [{"id": cell["id"], "reason": cell["reason"]} for cell in cells if cell["status"] == "blocked"]
    withdrawn = [{"id": cell["id"], "reason": cell["reason"]} for cell in cells if cell["status"] == "withdrawn"]
    record = {"schema": FREEZE_SCHEMA, "index": INDEX, "protocol": protocol["protocol"], "version": protocol["version"],
              "seal": seal, "tag": tag, "utc": utc, "by": by, "commit_before": commit,
              "records": {ws.CELLS_FILE: protocol["records"]["cells"]["sha256"],
                          ws.LEVELS_FILE: protocol["records"]["levels"]["sha256"]},
              "lists_sha256": lists_sha256, "runner": protocol["runner"],
              "cells": {"cells": len(cells), "planned": sum(cell["status"] == "planned" for cell in cells),
                        "blocked": len(blocked), "withdrawn": len(withdrawn)},
              "blocked": blocked, "withdrawn": withdrawn, "artifacts": len(protocol["artifacts"]),
              "comparisons": field["comparisons"],
              "units": {name: by_unit.get(name, []) for name in used},
              "rehearsal": field["rehearsal"], "cut": field["cut"], "derived_levels": levels}
    return protocol, cells, record


def check_frozen(protocol, cells_bytes):
    """A frozen protocol against the cell list beside it. Returns its seal. Raises CampaignError where one fails."""
    seal = ws.frozen_sha256(protocol)
    if seal is None:
        raise CampaignError("the protocol is not frozen, or its seal does not hold")
    held = protocol["records"]["cells"]["sha256"]
    found = hashlib.sha256(cells_bytes).hexdigest()
    if held != found:
        raise CampaignError(f"the cell list has the hash {found[:16]} and the frozen protocol holds {held[:16]} for it")
    return seal


# ---------------------------------------------------------------- the files of a host, by hash
def files_record(directory, host, utc, skip=(FILES_FILE,)):
    """Every file under a directory with its size and its hash: what a copy of it is verified against."""
    directory = Path(directory)
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.name not in skip:
            files[path.relative_to(directory).as_posix()] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
    record = {"schema": FILES_SCHEMA, "host": host, "written_utc": utc, "files": files,
              "bytes": sum(item["bytes"] for item in files.values())}
    record["sha256"] = sha256_of(record["files"])
    return record


def verify_files(directory, record):
    """A copied directory against the record of its files. Returns the counts. Raises CampaignError by name."""
    directory = Path(directory)
    if not isinstance(record, dict) or record.get("schema") != FILES_SCHEMA \
            or record.get("sha256") != sha256_of(record.get("files")):
        raise CampaignError(f"the record of the files is no {FILES_SCHEMA} object with the hash it names")
    for name, item in record["files"].items():
        path = directory / name
        if not path.is_file():
            raise CampaignError(f"{name} is in the record of {record['host']} and not in the copy ({directory})")
        if path.stat().st_size != item["bytes"] or file_sha256(path) != item["sha256"]:
            raise CampaignError(f"{name} of the copy differs from the size or the hash that {record['host']} recorded")
    extra = sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*")
                   if path.is_file() and path.name != FILES_FILE
                   and path.relative_to(directory).as_posix() not in record["files"])
    return {"files": len(record["files"]), "bytes": record["bytes"], "not_in_the_record": extra}


# ---------------------------------------------------------------- the index of the dataset
def dataset_lines(unit, directory, base, commit, group_of=None):
    """The ws-dataset/v1 lines of what one unit of the dataset left: one for every record file that it declares.

    A unit declares its record files as patterns below its job directory, each with the keys
    that every file of the pattern shares. The group of a file is read from its path: the name
    of a role stands in it as a directory or at the head of one.
    """
    directory, made = Path(directory), []
    roles = ENTRIES["held_out"]["roles"]

    def group(path):
        for part in path.parts:
            for role in roles:
                if part == role or part.startswith(role + "-") or part.startswith(role + "."):
                    return role
        return None

    for declared in unit.get("records") or []:
        for path in sorted(directory.rglob("*")):
            relative = path.relative_to(directory).as_posix()
            if not path.is_file() or not fnmatch.fnmatch(relative, declared["glob"]):
                continue
            keys = dict(declared["keys"])
            line = {"schema": DATASET_SCHEMA, "unit": unit["id"], "file": (Path(base) / relative).as_posix(),
                    "set": keys.get("set"), "group": (group_of or group)(Path(relative)), "cell": keys.get("cell"),
                    "source": keys.get("source"), "stage": keys.get("stage"), "receiver": keys.get("receiver"),
                    "pattern": keys.get("pattern"), "kind": keys.get("kind"), "commit": commit,
                    "bytes": path.stat().st_size, "sha256": file_sha256(path)}
            made.append(line)
    return made


# ---------------------------------------------------------------- the records of a directory
def check_all(directory):
    """The lists against the protocol and the cell list beside them. Returns what each check counted."""
    directory = Path(directory)
    records = ws.Records(directory)
    made = {"records": ws.check_records(records)}
    lists = load_json(directory / LISTS_FILE)
    made["lists"] = check_lists(lists)
    made["field"] = check_campaign_field(records.protocol)
    found = coverage(lists, records.cells)
    none, owed = uncovered(found)
    made["coverage"] = {"cells": len(found), "realized": sum(item["built"] for item in found.values()),
                        "blocked": sum(item["status"] == "blocked" for item in found.values()),
                        "withdrawn": sum(item["status"] == "withdrawn" for item in found.values()),
                        "without_a_unit": none, "unit_not_built": owed,
                        "to_block": [name for name, _ in blocked_by_rules(lists, records.cells)]}
    for unit in lists["units"]:
        for name in unit["inputs"].get("sets") or []:
            if name not in records.protocol["sets"]:
                raise CampaignError(f"the unit {unit['id']} replays the set {name}, which the protocol does not hold")
    made["comparisons"] = count_comparisons(comparisons_of(records.protocol, records.cells,
                                                           lists["comparisons"].get("scopes")))
    return made


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check",))
    parser.add_argument("directory", nargs="?", default="experiments/infocom_ws", type=Path)
    args = parser.parse_args(argv)
    try:
        made = check_all(args.directory)
    except (CampaignError, ws.WorkshopError) as error:
        print(f"FAIL  {error}")
        return 1
    lists, cover = made["lists"], made["coverage"]
    print(f"PASS  {lists['units']} units: " + ", ".join(
        f"{item['built']} of {item['units']} of the {name} list built" for name, item in lists["by_list"].items()))
    print(f"PASS  {cover['cells']} cells: {cover['realized']} realized by a built unit, {cover['blocked']} blocked, "
          f"{cover['withdrawn']} withdrawn, {len(cover['unit_not_built'])} of a unit that is not built, "
          f"{len(cover['without_a_unit'])} without a unit")
    print(f"PASS  {made['comparisons']['comparisons']} comparisons, stated {made['comparisons']['stated']} times over "
          "their scopes and deadlines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
