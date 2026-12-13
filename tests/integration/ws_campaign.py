#!/usr/bin/env python3
"""Implementation index I-15 integration driver (selector ws_protocol). A command of the gate, not part of unit discovery.

It reads what the rehearsal and the freeze left, and launches nothing: no unit of the lists, no
receiver, no sensor and no GPU client. The rehearsal and the collection are sessions of
scripts/run_workshop.py, outside every gate, as the jobs of the build steps are. It has two
modes, each with its configuration.

The quick check (configs/integration/ws_campaign_check.json, make check-i15), before the freeze:

  records     the lists of the campaign against the protocol and the cell list beside them: every
              planned cell has one unit or is blocked with its reason, the data of the campaign
              lies apart from the runs of the build steps, and the tools that the steps name are
              in the tree
  refusals    the rules of the step on the records themselves, each with one seeded fault: a
              held-out entry under the draft, the group reserve, a level derived from too few
              samples, a rule of a derived level that was written behind a rehearsal, a set whose
              entry changed, and a freeze with a unit that is not built or was not rehearsed.
              A fault that is not refused fails the case
  plan        the units of this host in the state it is in, and the order of a session
  state       what stands between this tree and the freeze, as NOTE lines: the units that are
              not built, and the rehearsal records that the tree holds. It grades nothing

The gate (configs/integration/ws_campaign.json, make accept-i15), behind the freeze:

  records     the frozen records: the validator of the study, the seal, the cell list and the
              lists by the hashes that the protocol holds of them
  refusals    as above, on the frozen records: a run on held-out entries without the seal, a
              rehearsal behind the freeze, and a record that changed behind the seal
  rehearsal   the records of the rehearsal in the tree: every unit of a planned cell was
              executed on validation entries, on the host of its list, and each record has the
              hash that the protocol holds of it
  freeze      what the freeze declared: every comparison that names a deadline at both, neither
              as the primary one, with its count; the duration of every planned cell; the reason
              of every blocked one; and the tag of the tree
  archive     protocol.json and cells.jsonl with the records beside them, archived by hash
              under results/infocom_ws before a held-out entry was read

    python tests/integration/ws_campaign.py --config configs/integration/ws_campaign_check.json --plan
    python tests/integration/ws_campaign.py --config configs/integration/ws_campaign.json \\
        --output-dir results/runs/i15-spark-001/ws_campaign

The output directory must be new. --plan resolves the configuration and the records, launches
nothing and writes nothing. The exit status is 0 only when every check of every case passed.
"""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import run_workshop as runner  # noqa: E402

CONFIG_SCHEMA = "integration-config/ws_campaign/v1"
GRADE_SCHEMA = "integration-grade/v1"
RECORD_SCHEMA = "ws-campaign-gate/v1"
SELECTOR, INDEX = "ws_protocol", "I-15"
MODES = {"check": ("records", "refusals", "plan", "state"),
         "freeze": ("records", "refusals", "rehearsal", "freeze", "archive")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "records", "expect"}
EXPECT_FIELDS = {"status", "families", "hosts", "results_root", "tag"}
RULE = {"quantile": 0.99, "rank": "nearest", "margin": 1.25, "least_count": 100, "written_utc": "2026-12-13T06:00:00Z",
        "basis": "the vector of the step"}


class DriverError(ValueError):
    """The configuration of the driver cannot be used. The message says why."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {cp.printable(detail, 900)}")
        return bool(passed)

    def note(self, case, detail):
        self.lines.append(f"NOTE  {INDEX} {case} {cp.printable(detail, 900)}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]


def load_config(path):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise DriverError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX or config["mode"] not in MODES \
            or not isinstance(config["expect"], dict) or set(config["expect"]) != EXPECT_FIELDS:
        raise DriverError(f"{path} is no {CONFIG_SCHEMA} object of the selector {SELECTOR} in a mode of " + ", ".join(MODES))
    if not (ROOT / config["records"] / cp.LISTS_FILE).is_file():
        raise DriverError(f"the configuration names {config['records']}, which holds no {cp.LISTS_FILE}")
    return config


def refused(action):
    """The message with which an action was refused, or None where it was not."""
    try:
        action()
    except (cp.CampaignError, ws.WorkshopError) as error:
        return str(error)
    return None


def git(*words):
    if not (ROOT / ".git").exists():
        return None
    try:
        found = subprocess.run(["git", "-C", str(ROOT), *words], capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return found.stdout if found.returncode == 0 else None


# ---------------------------------------------------------------- records
def run_records(setup, grader):
    case, config = "records", setup["config"]
    directory, expect = ROOT / config["records"], config["expect"]
    made = cp.check_all(directory)
    records = ws.Records(directory)
    lists = cp.load_json(directory / cp.LISTS_FILE)
    setup.update(records=records, lists=lists, made=made)
    protocol, cover = records.protocol, made["coverage"]
    grader.check(case, "validator", protocol["status"] == expect["status"]
                 and made["records"]["protocol"]["families"] == expect["families"],
                 f"protocol {protocol['protocol']} version {protocol['version']} is {protocol['status']} with "
                 f"{made['records']['protocol']['families']} families, {cover['cells']} cells and "
                 f"{made['records']['cells']['pairs']} pairs, by the validator of the study"
                 + ("" if protocol["status"] == expect["status"] else f": this mode reads a protocol that is {expect['status']}"))
    grader.check(case, "lists", made["lists"]["hosts"] == expect["hosts"],
                 f"{made['lists']['units']} units, " + ", ".join(
                     f"{item['built']} of {item['units']} of the {name} list built"
                     for name, item in made["lists"]["by_list"].items())
                 + "; the hosts and their states: " + "; ".join(f"{name} {', '.join(states)}"
                                                               for name, states in made["lists"]["hosts"].items()))
    grader.check(case, "coverage", not cover["without_a_unit"] and not cover["to_block"],
                 f"{cover['realized']} cells are realized by a built unit, {cover['withdrawn']} are withdrawn from this "
                 f"version by a dated decision, {cover['blocked']} are blocked with the reason "
                 f"that a run showed and {len(cover['unit_not_built'])} are of a unit that is not built; none is without "
                 "a unit, and no rule of the lists is left to write" if not cover["without_a_unit"] and not cover["to_block"]
                 else f"planned cells without a unit: {cover['without_a_unit'][:4]}; cells that a rule blocks and that are "
                      f"still planned: {cover['to_block'][:4]}")
    root = lists["results_root"]
    ignored = git("check-ignore", "-q", f"{root}/probe") is not None if (ROOT / ".git").exists() else \
        any(line.strip().rstrip("/") in ("/" + root, root, "/results", "results") for line in
            (ROOT / ".gitignore").read_text().splitlines())
    grader.check(case, "apart", root == expect["results_root"] and not root.startswith("results/runs") and ignored,
                 f"what the rehearsal and the campaign collect lies under {root}, apart from the runs of the build steps "
                 "under results/runs, and Git does not track it" if ignored else
                 f"{root} is not ignored by Git: the data of the campaign would be committed with the tree")
    absent = [step["command"][1] for unit in lists["units"] for step in unit["steps"]
              if step["kind"] == "process" and not (ROOT / step["command"][1]).is_file()]
    absent += [name for unit in lists["units"] for name in unit["inputs"].get("files") or [] if not (ROOT / name).is_file()]
    absent += [name for name in runner.RUNNER_FILES if not (ROOT / name).is_file()]
    grader.check(case, "tools", not absent,
                 "every driver that a timed unit starts, every file that a unit reads and the files of the runner are in "
                 "this tree" if not absent else f"not in this tree: {', '.join(absent[:4])}")
    if protocol["status"] == "frozen":
        seal = cp.check_frozen(protocol, (directory / ws.CELLS_FILE).read_bytes())
        held = protocol[ws.CAMPAIGN_FIELD]["lists"]["sha256"]
        same = held == digest(directory / cp.LISTS_FILE)
        setup["seal"] = seal
        grader.check(case, "seal", same, f"the seal {seal[:16]} reads back from the protocol, the cell list has the hash "
                     "that the protocol holds of it, and so have the lists" if same else
                     f"the lists have the hash {digest(directory / cp.LISTS_FILE)[:16]} and the protocol holds {str(held)[:16]}")
    return made


# ---------------------------------------------------------------- refusals
def run_refusals(setup, grader):
    case, records, lists = "refusals", setup["records"], setup["lists"]
    protocol = records.protocol
    frozen = protocol["status"] == "frozen"

    def seeded(name, action, wanted, what):
        said = refused(action)
        grader.check(case, name, said is not None and wanted in said,
                     f"{what}: refused ({said})" if said is not None else f"{what}: NOT refused")

    seeded("held out", lambda: cp.check_entries("held_out", protocol), "refused",
           "a run on held-out entries that names no seal")
    seeded("another seal", lambda: cp.check_entries("held_out", protocol, "0" * 64), "refused",
           "a run on held-out entries that names another seal than that of the tree")
    seeded("reserve", lambda: ws.check_read("reserve", protocol, setup.get("seal")), "reserve",
           "a read of the group reserve under version 1")
    seeded("five samples", lambda: cp.nearest_rank([1.0, 2.0, 3.0, 4.0, 5.0], 0.99), "it needs 100",
           "five samples for the 99th percentile")
    at = cp.nearest_rank([float(value) for value in range(1, 1001)], 0.99)
    grader.check(case, "quantile", at == 990.0, f"1,000 samples of 1 to 1,000 us give {at:g} us at the 99th percentile "
                 "by nearest rank")
    seeded("late rule", lambda: cp.check_derived_inputs(dict(RULE, written_utc="2026-12-31T00:00:00Z"),
                                                        "2026-12-14T00:00:00Z", "validation", ws.OPEN_GROUPS),
           "written before the rehearsal starts", "a rule of a derived level that was written behind a rehearsal")
    seeded("held-out level", lambda: cp.check_derived_inputs(RULE, "2026-12-14T00:00:00Z", "held_out", ws.OPEN_GROUPS),
           "no input of a level", "a derived level whose input names a held-out entry")
    with tempfile.TemporaryDirectory(prefix="i15-set-") as scratch:
        directory = Path(scratch) / "set"
        (directory / "episodes" / "ep-000").mkdir(parents=True)
        entry = directory / "episodes" / "ep-000" / "manifest.json"
        entry.write_text("{}\n", encoding="ascii")
        (directory / "manifest.json").write_text(json.dumps({"set_id": "s", "episodes": [
            {"episode_id": "ep-000", "directory": "episodes/ep-000", "manifest_sha256": digest(entry)}]}), encoding="ascii")
        held = digest(directory / "manifest.json")
        entry.write_text("{ }\n", encoding="ascii")
        seeded("changed entry", lambda: cp.check_set(directory, held, "s"), "the entry ep-000",
               "a set whose entry changed behind the hash of its set")
    line = {"schema": cp.CAMPAIGN_SCHEMA, "protocol": {"status": "draft"}, "stage": "rehearsal", "entries": "validation",
            "graded": True, "sample": True, "host": "h", "protocol_host": "spark", "state": "full_device", "session": "s",
            "list": "timed", "unit": "u", "cells": [], "repetition": 1, "attempt": 1, "order": 1, "outcome": "executed",
            "reason": None, "began_utc": None, "ended_utc": None, "seconds": 1.0, "commit": None, "committed": None,
            "directory": "d", "inputs_sha256": {}, "steps": []}
    seeded("graded rehearsal", lambda: cp.check_line(line), "is no line of the frozen protocol",
           "a line of a rehearsal that says it is graded")
    if frozen:
        seeded("rehearsal", lambda: cp.check_entries("validation", protocol), "before the freeze",
               "a rehearsal behind the freeze")
        seeded("second freeze", lambda: cp.freeze(records, lists, [], {}, {}, "0" * 64, "gate", "2026-12-31T00:00:00Z"),
               "frozen once", "a second freeze of version 1")
        changed = copy.deepcopy(protocol)
        changed["decision_rule"] = dict(changed["decision_rule"], changed="behind the seal")
        seeded("changed rule", lambda: cp.check_frozen(changed, (ROOT / setup["config"]["records"] / ws.CELLS_FILE).read_bytes()),
               "seal does not hold", "a decision rule that changed behind the seal")
        seeded("changed cells", lambda: cp.check_frozen(protocol, b"{}\n"), "the cell list has the hash",
               "a cell list that changed behind the seal")
    else:
        owing = setup["made"]["lists"]["not_built"]
        said = refused(lambda: cp.freeze(records, lists, [], {}, {}, "0" * 64, "gate", "2026-12-31T00:00:00Z"))
        wanted = "of a unit that is not built" if owing else "no rehearsal executed"
        grader.check(case, "early freeze", said is not None and wanted in said,
                     f"a freeze of this draft without a rehearsal: refused ({said})" if said else
                     "a freeze of this draft without a rehearsal: NOT refused")


# ---------------------------------------------------------------- the quick check: plan and state
def run_plan(setup, grader):
    case = "plan"
    site = runner.Site()
    try:
        ctx = runner.Context(ROOT, site, say=lambda text: None)
    except cp.CampaignError as error:
        grader.check(case, "host", False, str(error))
        return
    state = site.state(ctx.protocol_host, ctx.lists)
    units = cp.session_units(ctx.lists, ctx.protocol_host, state)
    seed = ctx.protocol["resampling"]["seed"]
    rehearsal, campaign = cp.attempts_of(units, seed, True), cp.attempts_of(units, seed)
    grader.check(case, "host", bool(units), f"this host, {ctx.host}, is the host {ctx.protocol_host} of the protocol in the "
                 f"state {state}: {len(units)} built unit(s) of the lists run here, "
                 + ", ".join(unit["id"] for unit in units))
    timed = [item for item in campaign if item["list"] == "timed"]
    again = cp.attempts_of(list(reversed(units)), seed)
    grader.check(case, "order", [(i["unit"], i["repetition"]) for i in campaign if i["list"] == "timed"]
                 == [(i["unit"], i["repetition"]) for i in again if i["list"] == "timed"]
                 and (not timed or (timed[0]["repetition"], timed[0]["sample"]) == (0, False)),
                 f"a rehearsal is {len(rehearsal)} attempt(s) and a session of the campaign {len(campaign)}: the units of "
                 f"the dataset first, in the order of the list, then one warm-up that is no sample and "
                 f"{sum(1 for item in timed if item['sample'])} timed attempt(s) in the order of the seed {seed}, which "
                 "depends on the seed, the unit and the repetition alone")
    grader.note(case, f"the rehearsal of this host: python scripts/run_workshop.py run --entries validation; its evidence "
                      f"goes to {ctx.shown(ctx.host_dir('validation'))}")


def run_state(setup, grader):
    case, records, lists, made = "state", setup["records"], setup["lists"], setup["made"]
    directory = ROOT / setup["config"]["records"] / cp.REHEARSAL_DIR
    found = [cp.load_json(path) for path in sorted(directory.glob("*.json"))] if directory.is_dir() else []
    done = cp.rehearsed_units(found)
    for unit in lists["units"]:
        if not unit["built"]:
            grader.note(case, f"the unit {unit['id']} is not built, and its cells stop the freeze: {unit['owed']}")
    for record in found:
        grader.note(case, f"the rehearsal of {record['host']} in the state {record['state']}: "
                          f"{sum(unit['executed'] for unit in record['units'].values())} of {len(record['units'])} "
                          "unit(s) executed" + ("" if record["whole"] else ", NOT whole"))
    built = [unit["id"] for unit in lists["units"] if unit["built"]]
    waiting = [name for name in built if name not in done]
    cover = made["coverage"]
    grader.check(case, "read", True,
                 f"the tree holds {len(found)} record(s) of a rehearsal; {len(built) - len(waiting)} of {len(built)} built "
                 f"units were executed by one; {len(cover['unit_not_built'])} planned cells are of a unit that is not "
                 f"built. The protocol is {records.protocol['status']}. This case states what stands before the freeze "
                 "and grades none of it")


# ---------------------------------------------------------------- the gate: rehearsal, freeze, archive
def run_rehearsal(setup, grader):
    case, records, lists = "rehearsal", setup["records"], setup["lists"]
    directory = ROOT / setup["config"]["records"] / cp.REHEARSAL_DIR
    found = [cp.load_json(path) for path in sorted(directory.glob("*.json"))] if directory.is_dir() else []
    done = cp.rehearsed_units(found)
    cover = cp.coverage(lists, records.cells)
    used = sorted({item["unit"] for item in cover.values() if item["unit"] is not None})
    missing = [name for name in used if name not in done]
    grader.check(case, "units", bool(found) and not missing,
                 f"{len(found)} record(s) of a rehearsal: every one of the {len(used)} units that realize a planned cell "
                 "was executed on validation entries" if found and not missing else
                 f"no rehearsal executed the unit(s) {', '.join(missing[:6]) or 'of any record'}")
    by_id = {unit["id"]: unit for unit in lists["units"]}
    hosts = {(record["protocol_host"], record["state"]) for record in found}
    wrong = [f"{name} on {done[name]['host']}" for name in used if name in done
             and (by_id[name]["host"], done[name]["state"]) not in
             {(by_id[name]["host"], state) for state in by_id[name]["states"]}]
    needed = {(by_id[name]["host"], state) for name in used for state in by_id[name]["states"]}
    grader.check(case, "hosts", needed <= hosts and not wrong,
                 "the lists were rehearsed on " + "; ".join(f"{record['host']} ({record['protocol_host']}, {record['state']}"
                                                            f", {record['seconds']['dataset']:.0f} s of the dataset list "
                                                            f"and {record['seconds']['timed']:.0f} s of the timed list)"
                                                            for record in found)
                 if needed <= hosts and not wrong else
                 f"no record of a rehearsal for {sorted(needed - hosts)}" + (f"; {wrong[0]}" if wrong else ""))
    held = records.protocol[ws.CAMPAIGN_FIELD].get("rehearsal") or {}
    other = [f"{record['host']}:{record['state']}" for record in found
             if (held.get(f"{record['host']}:{record['state']}") or {}).get("sha256") != cp.sha256_of(record)]
    grader.check(case, "bound", bool(held) and not other,
                 f"the protocol holds the hash of each of the {len(held)} record(s) it was frozen with, and each record "
                 "of the tree has it" if held and not other else
                 f"the record of {other[0] if other else 'no rehearsal'} is not the one the protocol was frozen with")
    began = [record["began_utc"] for record in found if record["began_utc"]]
    rule = records.protocol[ws.CAMPAIGN_FIELD]["derivation"]
    grader.check(case, "rule first", bool(began) and rule["written_utc"] <= min(began),
                 f"the rule of a derived level was written at {rule['written_utc']}, before the first rehearsal began at "
                 f"{min(began)}" if began else "no rehearsal names when it began")
    ties = [item for record in found for item in record["ties"]]
    depends = [item for item in ties if item["reported_by"] != "count"]
    grader.note(case, f"{len(ties)} frozen thresholds were read against the scores of their rows; {len(depends)} row(s) "
                      "depend on the reading of a tie by more than the windows the lists allow and are reported by "
                      "their area under the curve")
    derived = ROOT / setup["config"]["records"] / cp.DERIVED_FILE
    if derived.is_file():
        record = cp.check_derived(cp.load_json(derived))
        grader.note(case, f"{cp.DERIVED_FILE} holds the derived levels of {len(record['hosts'])} host, state and receiver: "
                          "reported beside the declared ones, and no input of a rank")
    else:
        grader.note(case, f"{cp.DERIVED_FILE} is not in the tree: no level was derived from the timed units of a rehearsal")


def run_freeze(setup, grader):
    case, records, lists = "freeze", setup["records"], setup["lists"]
    directory, expect = ROOT / setup["config"]["records"], setup["config"]["expect"]
    protocol, cells = records.protocol, records.cells
    record = cp.load_json(directory / cp.FREEZE_FILE)
    planned = [cell for cell in cells if cell["status"] == "planned"]
    blocked = [cell for cell in cells if cell["status"] == "blocked"]
    withdrawn = [cell for cell in cells if cell["status"] == "withdrawn"]
    grader.check(case, "record", record.get("schema") == cp.FREEZE_SCHEMA and record["seal"] == setup["seal"]
                 and record["cells"] == {"cells": len(cells), "planned": len(planned), "blocked": len(blocked),
                                         "withdrawn": len(withdrawn)}
                 and record["tag"] == expect["tag"],
                 f"{cp.FREEZE_FILE}: frozen by {record['by']} at {record['utc']} as {record['seal'][:16]}, with "
                 f"{len(planned)} planned, {len(blocked)} blocked and {len(withdrawn)} withdrawn cells and "
                 f"{record['artifacts']} artifacts by hash")
    found = cp.comparisons_of(protocol, cells, lists["comparisons"].get("scopes"))
    counted = cp.count_comparisons(found)
    endpoint = protocol["primary_endpoint"]
    timed = [item for item in protocol["comparisons"] if item["deadlines"]]
    grader.check(case, "comparisons", protocol["comparisons"] == found and counted == protocol[ws.CAMPAIGN_FIELD]["comparisons"]
                 and endpoint["deadline"] is None and endpoint["stated_at"] == ws.BOTH_DEADLINES
                 and all(item["deadlines"] == ws.BOTH_DEADLINES for item in timed),
                 f"{counted['comparisons']} comparisons are declared, stated {counted['stated']} times over their scopes "
                 f"and deadlines; the {len(timed)} that name a deadline are stated at d_slot and at d_period, and neither "
                 "is the primary one")
    without = [cell["id"] for cell in planned if not cell["duration"]["seconds"]]
    grader.check(case, "durations", not without, "every planned cell carries the seconds that a repetition of its unit took "
                 "in the rehearsal" if not without else f"planned cells without a duration: {', '.join(without[:4])}")
    unreasoned = [cell["id"] for cell in blocked if not str(cell.get("reason") or "").strip()
                  or "lack of time" in cell["reason"]]
    grader.check(case, "blocked", not unreasoned, f"each of the {len(blocked)} blocked cells carries the reason that a run "
                 "showed, and none is blocked for lack of time" if not unreasoned else
                 f"blocked without a reason that a run showed: {', '.join(unreasoned[:4])}")
    undated = [cell["id"] for cell in withdrawn if "decided 20" not in str(cell.get("reason") or "")]
    grader.check(case, "withdrawn", not undated, f"each of the {len(withdrawn)} withdrawn cells carries the decision that "
                 "withdrew it from this version and its day: none of them is in a comparison, and none is a blocked cell"
                 if not undated else f"withdrawn without a dated decision: {', '.join(undated[:4])}")
    levels, bound = directory / cp.DERIVED_FILE, protocol[ws.CAMPAIGN_FIELD].get("derived_levels")
    grader.check(case, "levels", bound is None or (levels.is_file() and cp.file_sha256(levels) == bound["sha256"]),
                 "no rehearsal executed a timed unit, and the freeze binds no derived level" if bound is None else
                 f"{cp.DERIVED_FILE} is the record that the freeze binds by the hash {bound['sha256'][:16]}, with the levels "
                 f"of {len(bound['hosts'])} host, state and receiver: they are reported and rank nothing")
    slots = made_slots(protocol)
    grader.check(case, "hashes", not slots["empty"],
                 "every hash of the protocol record is filled but the two slots that say until when they stay open: "
                 + "; ".join(slots["open"]) if not slots["empty"] else f"empty: {', '.join(slots['empty'])}")
    tag = expect["tag"]
    at = git("rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}")
    tagged = git("show", f"{tag}:{setup['config']['records']}/{ws.PROTOCOL_FILE}") if at else None
    sealed = None
    if tagged is not None:
        try:
            sealed = ws.frozen_sha256(json.loads(tagged.decode("ascii")))
        except (ValueError, KeyError, TypeError):
            sealed = None
    grader.check(case, "tag", sealed == setup["seal"],
                 f"the tag {tag} names the commit {at.decode().strip()[:12]}, whose protocol record carries the seal "
                 f"{setup['seal'][:16]}" if sealed == setup["seal"] else
                 f"the tag {tag} is not in this checkout, or its protocol record does not carry the seal of the tree: "
                 f"commit the frozen records and run git tag {tag}")


def made_slots(protocol):
    """The slots of a frozen protocol that hold no hash: those that say until when they stay open, and the others."""
    empty, said = [], []
    for name, slot in (("runner", protocol["runner"]), ("reduction", protocol["reduction"]),
                       ("lists", protocol[ws.CAMPAIGN_FIELD]["lists"]),
                       *((f"records.{key}", value) for key, value in protocol["records"].items())):
        if slot.get("sha256"):
            continue
        if slot.get("open_until"):
            said.append(f"{name} (open: {slot['open_until'][:60]})")
        else:
            empty.append(name)
    empty += [f"set {name}" for name, item in protocol["sets"].items() if not item.get("sha256")]
    empty += [f"artifact {item['id']}" for item in protocol["artifacts"] if not item.get("sha256")]
    return {"empty": empty, "open": said}


def run_archive(setup, grader):
    case, records, lists = "archive", setup["records"], setup["lists"]
    directory = ROOT / setup["config"]["records"]
    seal, protocol = setup["seal"], records.protocol
    stage = ROOT / lists["results_root"] / cp.stage_name("held_out", protocol)
    archive = stage / "protocol" / seal[:16]
    names = (ws.PROTOCOL_FILE, ws.CELLS_FILE, ws.LEVELS_FILE, cp.LISTS_FILE, cp.FREEZE_FILE)
    other = [name for name in names if not (archive / Path(name).name).is_file()
             or digest(archive / Path(name).name) != digest(directory / name)]
    grader.check(case, "by hash", not other,
                 f"{archive.relative_to(ROOT)} holds protocol.json and cells.jsonl with the levels, the lists and the "
                 "record of the freeze, each with the bytes of the tree" if not other else
                 f"the archive does not hold {other[0]} with the bytes of the tree ({archive.relative_to(ROOT)})")
    if (archive / ws.CLAIMS_FILE).is_file() and digest(archive / ws.CLAIMS_FILE) != digest(directory / ws.CLAIMS_FILE):
        grader.note(case, "the claim map of the tree differs from the one archived at the freeze: its slot is open, and "
                          "I-17 binds its entries")
    lines = cp.merged(sorted(stage.glob("hosts/*/" + cp.CAMPAIGN_FILE)))
    early = [line for line in lines if (line["began_utc"] or "") < protocol["seal"]["utc"]]
    alien = [line for line in lines if line["protocol"].get("sha256") != seal]
    grader.check(case, "before a held-out entry", not early and not alien,
                 f"the collection under {stage.relative_to(ROOT)} holds {len(lines)} line(s), each of the seal "
                 f"{seal[:16]} and none that began before the freeze at {protocol['seal']['utc']}"
                 if not early and not alien else
                 f"{len(early)} line(s) of the collection began before the freeze, and {len(alien)} name another protocol")
    rehearsal = [line for line in lines if not line["graded"] and line["sample"]]
    grader.check(case, "no rehearsal line", not rehearsal,
                 "no line of the collection is a line of a rehearsal: the rehearsal lies in a record of its own, which no "
                 "graded run reads" if not rehearsal else f"{len(rehearsal)} sample line(s) of the collection are not graded")


CASES = {"records": run_records, "refusals": run_refusals, "plan": run_plan, "state": run_state,
         "rehearsal": run_rehearsal, "freeze": run_freeze, "archive": run_archive}


def plan(config):
    directory = ROOT / config["records"]
    try:
        made = cp.check_all(directory)
    except (cp.CampaignError, ws.WorkshopError) as error:
        print(f"FAIL  records: {error}")
        return 1
    protocol = ws.Records(directory).protocol
    print(f"PLAN  mode {config['mode']}: the cases " + ", ".join(MODES[config["mode"]]))
    print(f"PLAN  protocol {protocol['protocol']} version {protocol['version']}, {protocol['status']}; this mode reads a "
          f"protocol that is {config['expect']['status']}")
    print(f"PLAN  {made['lists']['units']} units, {made['coverage']['realized']} cells realized by a built unit, "
          f"{made['coverage']['blocked']} blocked, {len(made['coverage']['unit_not_built'])} of a unit that is not built")
    for name in (cp.LISTS_FILE, ws.PROTOCOL_FILE, ws.CELLS_FILE, ws.LEVELS_FILE):
        print(f"PLAN  input {config['records']}/{name}: {digest(directory / name)}")
    rehearsals = sorted((directory / cp.REHEARSAL_DIR).glob("*.json")) if (directory / cp.REHEARSAL_DIR).is_dir() else []
    print(f"PLAN  {len(rehearsals)} record(s) of a rehearsal in the tree"
          + ("" if not rehearsals else ": " + ", ".join(path.stem for path in rehearsals)))
    print("ws_campaign: the plan resolves; nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the records of this run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the records, launch nothing")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except DriverError as error:
        parser.exit(2, f"ws_campaign: {error}\n")
    if args.plan:
        return plan(config)
    if args.output_dir is None:
        parser.exit(2, "ws_campaign: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"ws_campaign: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, cases = Grader(), MODES[config["mode"]]
    setup = {"config": config, "out": out, "records": None}

    def guarded(case):
        before = len(grader.results)
        try:
            CASES[case](setup, grader)
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
        finally:
            if len(grader.results) == before:
                grader.check(case, "driver", False, "the case produced no check")

    guarded("records")
    for case in cases[1:]:
        if setup["records"] is None or (config["mode"] == "freeze" and "seal" not in setup):
            grader.check(case, "records", False, "the records did not validate as this mode reads them: the case reads "
                                                 "nothing")
        else:
            guarded(case)
    failed = grader.failed()
    passed = [case for case in cases if not grader.failed(case)]
    complete = not failed
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name, "mode": config["mode"],
        "cases": len(cases), "cases_passed": len(passed), "cases_failed": len(cases) - len(passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: a check of the records of the campaign failed",
        "acceptance": "the quick check: it accepts nothing" if config["mode"] == "check" else
                      "accepted: protocol W is frozen, archived by hash and tagged, with the record of its rehearsal",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(passed)} of {len(cases)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    if setup["records"] is not None:
        protocol = setup["records"].protocol
        write_json(out / "ws_campaign.json", {
            "schema": RECORD_SCHEMA, "index": INDEX, "mode": config["mode"], "protocol": protocol["protocol"],
            "version": protocol["version"], "status": protocol["status"], "seal": setup.get("seal"),
            "records": {name: digest(ROOT / config["records"] / name)
                        for name in (ws.PROTOCOL_FILE, ws.CELLS_FILE, ws.LEVELS_FILE, ws.CLAIMS_FILE, cp.LISTS_FILE)},
            "lists": setup["made"]["lists"], "coverage": {key: (value if not isinstance(value, list) else len(value))
                                                          for key, value in setup["made"]["coverage"].items()},
            "comparisons": setup["made"]["comparisons"], "results_root": setup["lists"]["results_root"]})
    commit = (git("rev-parse", "HEAD") or b"").decode().strip() or None
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name,
        "host": platform.node(), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": digest(args.config)},
        "launched": "nothing: no unit of the lists, no receiver, no sensor and no GPU client",
        "files": {path.name: digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"ws_campaign: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
