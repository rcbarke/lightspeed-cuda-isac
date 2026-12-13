#!/usr/bin/env python3
"""Implementation index I-16 integration driver (selector study_campaign). A command of the gate, not part of unit discovery.

The collection of protocol W is sessions of scripts/run_workshop.py under the seal, outside every
gate, as the rehearsal was. This driver launches nothing: no unit of the lists, no receiver, no
sensor and no GPU client, and it takes no lock. It reads the frozen records, the host it runs
on and what the sessions left. It has two modes, each with its configuration.

The quick check (configs/integration/study_campaign_check.json, make check-i16), on each host
before its first session:

  records     the frozen records as a session holds them before a unit starts: the seal, the cell
              list, the lists and the derived levels by the hashes of the protocol, and the four
              files of the runner by the hashes of the freeze, which no session compares
  tree        the tag of the freeze in this checkout, with the seal in its protocol record, and
              this commit behind it. A session starts on a committed tree: what is not
              committed is said
  inputs      every input of every unit of this host by hash, read now as an attempt reads it:
              the sets with every entry, the kept jobs and the files; the engines of this host;
              the space for what the units of the dataset write
  readers     every reader of the summary on the rehearsal that this host holds: a record that a
              reader cannot read is found here, on records of a host, and not behind the collection
  plan        the units of this host in the state it is in, what the record of the collection
              holds of them, whether the host is quiet, and the sessions that remain, as NOTE lines

The gate (configs/integration/study_campaign.json, make accept-i16), on the Spark, behind the
sessions of both hosts, the copy of the station, the index and the summary:

  records     as above
  tree        as above, on the committed tree of the gate
  campaign    campaign.jsonl with the lines of every host: each of the seal, none from before the
              freeze; every planned cell with its declared repetitions executed, every blocked and
              withdrawn cell with its reason, the coverage of each family with its denominator;
              the evidence of every attempt where its line says; the files of the runner at the
              commit of every attempt; the inputs of every attempt against the tree
  sessions    every session that executed a timed sample on a quiet host, with the state of its
              host and its temperatures at its start and at its end; the directory of the station
              against its record of hashes; the time marks of every timed repetition
  dataset     dataset_index.jsonl in the tree with the bytes of the one on the host, every file of
              it with its size and a seeded sample by hash; every unit with the group held_out;
              every decide step under the seal with its rows of held_out; the parity of the open
              groups with the kept jobs within the tolerances of the lists; the allocation
              patterns of F12
  summary     campaign_summary.json in the tree, as this run forms it again from the records

    python tests/integration/study_campaign.py --config configs/integration/study_campaign_check.json --plan
    python tests/integration/study_campaign.py --config configs/integration/study_campaign.json \\
        --output-dir results/runs/i16-spark-001/study_campaign

The output directory must be new. --plan resolves the configuration and the records, launches
nothing and writes nothing. --hash-all computes the hash of every file of the index again, where
the gate takes a seeded sample. The exit status is 0 only when every check of every case passed.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import collection as col  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import host_state as hs  # noqa: E402
import run_workshop as runner  # noqa: E402
import ws_collection as tool  # noqa: E402

CONFIG_SCHEMA = "integration-config/study_campaign/v1"
GRADE_SCHEMA = "integration-grade/v1"
RECORD_SCHEMA = "ws-collection-gate/v1"
SELECTOR, INDEX = col.SELECTOR, col.INDEX
MODES = {"ready": ("records", "tree", "inputs", "readers", "plan"),
         "collected": ("records", "tree", "campaign", "sessions", "dataset", "summary")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "records", "expect"}
EXPECT_FIELDS = {"status", "families", "hosts", "results_root", "tag", "cells", "units", "held_out_entries", "hash_sample"}
ERRORS = (cp.CampaignError, col.CollectionError, ws.WorkshopError)


class DriverError(ValueError):
    """The configuration of the driver cannot be used. The message says why."""


def digest(path):
    return cp.file_sha256(path)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="ascii")


def some(items, most=4):
    items = [str(item) for item in items]
    return "; ".join(items[:most]) + (f"; and {len(items) - most} more" if len(items) > most else "")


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


class Tree:
    """What the driver asks of Git about the checkout. A unit case answers through a double of it."""

    def __init__(self, root):
        self.root = Path(root)

    def git(self, *words):
        if not (self.root / ".git").exists():
            return None
        try:
            found = subprocess.run(["git", "-C", str(self.root), *words], capture_output=True, check=False, timeout=120)
        except (OSError, subprocess.SubprocessError):
            return None
        return found.stdout if found.returncode == 0 else None

    def metadata(self):
        return (self.root / ".git").exists()

    def changed(self):
        found = self.git("status", "--short")
        return None if found is None else [line for line in found.decode(errors="replace").splitlines() if line.strip()]

    def head(self):
        found = self.git("rev-parse", "HEAD")
        return None if found is None else found.decode().strip() or None

    def tag_commit(self, tag):
        found = self.git("rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}")
        return None if found is None else found.decode().strip() or None

    def show(self, commit, path):
        """The bytes of a file at a commit, or None where the checkout does not hold them."""
        return self.git("show", f"{commit}:{path}")

    def descends(self, ancestor):
        """Is HEAD at or behind a commit? None where Git does not say."""
        if not self.metadata():
            return None
        try:
            found = subprocess.run(["git", "-C", str(self.root), "merge-base", "--is-ancestor", ancestor, "HEAD"],
                                   capture_output=True, check=False, timeout=120)
        except (OSError, subprocess.SubprocessError):
            return None
        return found.returncode == 0 if found.returncode in (0, 1) else None


def load_config(path, root=ROOT):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise DriverError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX or config["mode"] not in MODES \
            or not isinstance(config["expect"], dict) or set(config["expect"]) != EXPECT_FIELDS:
        raise DriverError(f"{path} is no {CONFIG_SCHEMA} object of the selector {SELECTOR} in a mode of " + ", ".join(MODES))
    sample = config["expect"]["hash_sample"]
    if not isinstance(sample, dict) or set(sample) != {"files", "bytes"} \
            or any(not isinstance(value, int) or value < 1 for value in sample.values()):
        raise DriverError(f"{path}: hash_sample names how many files and how many bytes of the index are hashed again")
    if not (Path(root) / config["records"] / cp.LISTS_FILE).is_file():
        raise DriverError(f"the configuration names {config['records']}, which holds no {cp.LISTS_FILE}")
    return config


def decisions_of(directory):
    """The files that a recorded decision of the owner names, where the tree holds such a record: {path: {sha256}}."""
    path = Path(directory) / col.DECISIONS_FILE
    return col.check_decisions(cp.load_json(path)) if path.is_file() else {}


# ---------------------------------------------------------------- records
def run_records(setup, grader):
    case, config, root = "records", setup["config"], setup["root"]
    directory, expect = root / config["records"], config["expect"]
    made = cp.check_all(directory)
    records = ws.Records(directory)
    lists = cp.load_json(directory / cp.LISTS_FILE)
    protocol, cover = records.protocol, made["coverage"]
    grader.check(case, "validator", protocol["status"] == expect["status"]
                 and made["records"]["protocol"]["families"] == expect["families"] and made["lists"]["hosts"] == expect["hosts"],
                 f"protocol {protocol['protocol']} version {protocol['version']} is {protocol['status']} with "
                 f"{made['records']['protocol']['families']} families and {made['lists']['units']} units, by the validator "
                 "of the study" + ("" if protocol["status"] == expect["status"] else
                                   f": the collection runs under a protocol that is {expect['status']}"))
    counted = {"cells": cover["cells"], "planned": cover["realized"] + len(cover["unit_not_built"]) + len(cover["without_a_unit"]),
               "blocked": cover["blocked"], "withdrawn": cover["withdrawn"]}
    grader.check(case, "cells", counted == expect["cells"] and made["lists"]["units"] == expect["units"]
                 and not cover["without_a_unit"] and not cover["unit_not_built"] and not cover["to_block"],
                 f"{counted['cells']} cells: {counted['planned']} planned, each realized by one built unit of "
                 f"{made['lists']['units']}, {counted['blocked']} blocked and {counted['withdrawn']} withdrawn"
                 + ("" if counted == expect["cells"] else f"; the collection of version 1 expects {expect['cells']}"))
    if protocol["status"] != "frozen":
        return
    seal = cp.check_frozen(protocol, (directory / ws.CELLS_FILE).read_bytes())
    field = cp.check_campaign_field(protocol)
    freeze = cp.load_json(directory / cp.FREEZE_FILE)
    same = field["lists"].get("sha256") == digest(directory / cp.LISTS_FILE) and freeze.get("seal") == seal
    grader.check(case, "seal", same,
                 f"the seal {seal[:16]} reads back from the protocol; the cell list and the lists have the hashes that it "
                 f"holds of them, and {cp.FREEZE_FILE} names the same seal, frozen at {protocol['seal']['utc']} by "
                 f"{protocol['seal']['by']}" if same else
                 f"the lists have the hash {digest(directory / cp.LISTS_FILE)[:16]} where the protocol holds "
                 f"{str(field['lists'].get('sha256'))[:16]}, or {cp.FREEZE_FILE} names another seal than {seal[:16]}")
    bound, levels = field.get("derived_levels"), directory / cp.DERIVED_FILE
    grader.check(case, "levels", bound is None or (levels.is_file() and digest(levels) == bound["sha256"]),
                 "the freeze binds no derived level" if bound is None else
                 f"{cp.DERIVED_FILE} is the record that the freeze binds by {bound['sha256'][:16]}, with the levels of "
                 f"{len(bound['hosts'])} host, state and receiver: a session of the collection starts on no other"
                 if bound is None or (levels.is_file() and digest(levels) == bound["sha256"]) else
                 f"{cp.DERIVED_FILE} is not the record that the freeze binds by {bound['sha256'][:16]}: no session starts")
    frozen = dict((protocol.get("runner") or {}).get("files") or {})
    found = {name: digest(root / name) if (root / name).is_file() else None for name in frozen}
    decided = decisions_of(directory)
    moved = col.runner_problems(found, frozen, decided)
    grader.check(case, "runner", bool(frozen) and not moved,
                 f"the {len(frozen)} files of the runner have the hashes that the freeze holds of them"
                 + (f", or those of a recorded decision of the owner ({col.DECISIONS_FILE})" if decided else "")
                 + ": no session compares them, and this check does" if frozen and not moved else
                 f"{moved[0][0] if moved else 'no file'} has the hash {str(moved[0][1])[:16] if moved else None} and the "
                 f"freeze holds {moved[0][2][:16] if moved else None}: a file of the runner that changed behind the freeze "
                 f"is a decision of the owner, recorded in {config['records']}/{col.DECISIONS_FILE} with its day, its "
                 "reason and the new hash")
    setup.update(records=records, lists=lists, made=made, seal=seal, frozen=frozen, decided=decided)


# ---------------------------------------------------------------- tree
def run_tree(setup, grader):
    case, config, tree = "tree", setup["config"], setup["tree"]
    tag, seal = config["expect"]["tag"], setup["seal"]
    changed = tree.changed()
    if changed:
        grader.note(case, f"the tree holds {len(changed)} changed or untracked file(s), {changed[0].strip()} among them: a "
                          "session of the collection starts on a committed tree with nothing beside it in the checkout "
                          "(rules 27 and 34)")
    at = tree.tag_commit(tag)
    tagged = tree.show(at, f"{config['records']}/{ws.PROTOCOL_FILE}") if at else None
    sealed = None
    if tagged is not None:
        try:
            sealed = ws.frozen_sha256(json.loads(tagged.decode("ascii")))
        except (ValueError, KeyError, TypeError):
            sealed = None
    grader.check(case, "tag", sealed == seal,
                 f"the tag {tag} names the commit {str(at)[:12]}, whose protocol record carries the seal {seal[:16]}"
                 if sealed == seal else
                 f"the tag {tag} is not in this checkout, or its protocol record does not carry the seal of the tree: "
                 "git pull && git fetch --tags")
    behind = tree.descends(at) if at else None
    grader.check(case, "behind the freeze", behind is True,
                 f"this commit, {str(tree.head())[:12]}, is the tag or lies behind it: the collection runs from the tree "
                 "at the tag or at a later commit that leaves the frozen records as they are, which the case records holds"
                 if behind is True else
                 f"this commit, {str(tree.head())[:12]}, does not lie behind the tag {tag}: the collection runs from the "
                 "tree of the freeze")


# ---------------------------------------------------------------- the quick check: inputs, readers, plan
def context_of(setup):
    return runner.Context(setup["root"], setup["site"], say=lambda text: None)


def run_inputs(setup, grader):
    case, expect = "inputs", setup["config"]["expect"]
    ctx = context_of(setup)
    setup["ctx"] = ctx
    units = [unit for unit in ctx.lists["units"] if unit["host"] == ctx.protocol_host and unit["built"]]
    grader.check(case, "host", bool(units),
                 f"this host, {ctx.host}, is the host {ctx.protocol_host} of the protocol: {len(units)} unit(s) of the "
                 "lists run here, " + ", ".join(unit["id"] for unit in units))
    hashes = {}

    def row_hash(path):
        path = str(path)
        if path not in hashes:
            hashes[path] = cp.file_sha256(path)
        return hashes[path]

    refused, counted = [], {"set": set(), "kept": set(), "file": set()}
    for unit in units:
        try:
            for name in cp.inputs_of(unit, ctx.lists, ctx.protocol, ctx.root, runner.DATA_ROOT, row_hash):
                counted[name.split(":", 1)[0]].add(name)
        except cp.CampaignError as error:
            refused.append(f"{unit['id']}: {error}")
    grader.check(case, "by hash", not refused,
                 f"every input of the {len(units)} unit(s) is on this host with the hash of the protocol: "
                 f"{len(counted['set'])} set(s) with every entry of each, {len(counted['kept'])} kept job(s) and "
                 f"{len(counted['file'])} file(s)" if not refused else
                 f"{len(refused)} unit(s) would be refused before they start: {some(refused, 3)}")
    engines = (ctx.protocol.get("engines") or {}).get(ctx.protocol_host) or []
    device = (ctx.profile.get("gpu") or {}).get("name")
    wrong = [engine["artifact"] for engine in engines if engine.get("device") != device]
    grader.check(case, "engines", bool(engines) and not wrong,
                 f"the protocol holds {len(engines)} engine(s) of the host {ctx.protocol_host}, each built on {device}, the "
                 "GPU of this host by its profile" if engines and not wrong else
                 f"the protocol holds no engine of this host, or one of another device than {device}: "
                 f"{', '.join(wrong[:3]) or 'none held'}")
    space = runner.space_of(ctx, None, "held_out")
    if space["free_bytes"] is None:
        grader.note(case, "the free space for the results cannot be read on this host")
    else:
        enough = space["free_bytes"] >= max(space["estimate_bytes"], runner.SPACE_FLOOR)
        grader.check(case, "space", enough,
                     f"{space['free_bytes'] / 1e9:.0f} GB are free for {ctx.shown(ctx.results)}; the {len(space['units'])} "
                     "unit(s) of the dataset that have no job directory of the collection yet are taken to write about "
                     f"{space['estimate_bytes'] / 1e9:.0f} GB, {space['factor']:g} times what the kept jobs of their build "
                     "steps hold" + ("" if enough else ": a session would not start, or would run out of space after hours"))
    for name, wanted in sorted(expect["held_out_entries"].items()):
        manifest = tool.load(ctx.root / runner.DATA_ROOT / name / "manifest.json")
        if any(name in (unit["inputs"].get("sets") or []) for unit in units) and isinstance(manifest, dict):
            groups = (manifest.get("counts") or {}).get("by_group") or {}
            grader.note(case, f"the set {name}: " + ", ".join(f"{count} of {group}" for group, count in groups.items())
                        + f" by the counts of its manifest; the collection reads {groups.get('held_out')} held-out entries "
                          f"for the first time, and the plan states {wanted}"
                        + ("" if groups.get("held_out") == wanted else ": THE TWO DIFFER, and the plan is corrected"))


def reader_problems(ctx, content, units=None):
    """What the readers of the summary could not read of a stage that a host holds: (problems, notes)."""
    return col.unit_problems(content["units"] if units is None else units, ctx.lists, content["entries"],
                             content["protocol"]["seal"], content["patterns"])


def bound_parity(ctx, units):
    """How the parity that the readers form of a rehearsal stands beside the entries that the freeze bound, in words.

    The record of a rehearsal in the tree holds the parity of every decide step as the command
    record of the runner read it, and the freeze held each entry to the lists. A reader of this
    step that forms another entry of the same step reads it otherwise than the freeze did.
    """
    held = {}
    for path in sorted((ctx.records_dir / cp.REHEARSAL_DIR).glob(f"{ctx.host}-*.json")):
        for entry in (tool.load(path) or {}).get("parity") or []:
            if isinstance(entry, dict) and entry.get("compared"):
                held[(entry.get("unit"), entry.get("adapter"), entry.get("cell"))] = entry
    mine = {}
    for name, item in units.items():
        for facts in (item.get("decided") or {}).values():
            entry = facts.get("parity") if isinstance(facts, dict) else None
            if isinstance(entry, dict) and entry.get("compared") and not facts.get("label"):
                mine[(name, entry.get("adapter"), entry.get("cell"))] = entry
    both = sorted(set(held) & set(mine))
    if not both:
        return None
    apart = [key for key in both if cp.sha256_of(held[key]) != cp.sha256_of(mine[key])]
    return (f"the parity of {len(both)} decide step(s) of this host is formed here as the record of its rehearsal holds it "
            f"in the tree, entry for entry ({cp.REHEARSAL_DIR})" if not apart else
            f"the parity of {len(apart)} of {len(both)} decide step(s) of this host is formed here otherwise than the record "
            f"of its rehearsal holds it in the tree ({cp.REHEARSAL_DIR}): " + ", ".join(
                f"{unit} {adapter} at {cell}" for unit, adapter, cell in apart[:4]))


def run_readers(setup, grader):
    case, ctx = "readers", setup.get("ctx") or context_of(setup)
    stage = tool.stage_dir(ctx, "validation")
    if not (stage / "hosts" / ctx.host / cp.CAMPAIGN_FILE).is_file():
        grader.check(case, "rehearsal", True,
                     f"this host holds no record of a rehearsal under {ctx.shown(stage)}: the readers of the summary are "
                     "first run on the collection itself. This check grades nothing here")
        return
    content, lines = tool.collect(ctx, "validation")
    write_json(setup["out"] / "rehearsal_inventory.json", content)
    # What this host ran is what it holds whole. The record of another host may lie here without its directories,
    # since a rehearsal was taken by its record: such a unit is said and graded by the host that ran it.
    executed = {name: held for name, held in content["units"].items() if held["repetitions"]["executed"]}
    mine = {name: held for name, held in executed.items() if ctx.host in held["hosts"]}
    problems, notes = reader_problems(ctx, content, mine)
    stages = sum(len(held["records"]) for held in mine.values())
    steps = sum(len(held["decided"]) for held in mine.values())
    rows = sum(row["rows"] for held in mine.values() for facts in held["decided"].values() for row in facts.get("rows", []))
    marks = sum(len(held["time_marks"]) for held in mine.values())
    grader.check(case, "rehearsal", bool(mine) and not problems,
                 f"every reader read what the rehearsal of {ctx.host} left under "
                 f"{ctx.shown(stage)}: {len(mine)} executed unit(s), {stages} record(s) of a stage, {steps} decide step(s) "
                 f"with {rows} row(s), and the time marks of {marks} timed attempt(s) (rehearsal_inventory.json)"
                 if mine and not problems else
                 f"{len(problems)} thing(s) of the rehearsal of this host were not read as the summary reads them: "
                 f"{some(problems, 3)}. This stops no session: the readers are of the gate, behind the collection, and are "
                 "corrected on what a host holds (rule 46)" if mine else
                 f"the record of the rehearsal under {ctx.shown(stage)} holds no unit that {ctx.host} executed")
    for text in notes[:8]:
        grader.note(case, text)
    said = bound_parity(ctx, mine)
    if said:
        grader.note(case, said)
    others = sorted(set(executed) - set(mine))
    if others:
        grader.note(case, f"{len(others)} unit(s) of the record were executed on another host, {', '.join(others[:6])}: "
                          "the readers are run on them by the quick check of that host")


def run_plan(setup, grader):
    case, ctx = "plan", setup.get("ctx") or context_of(setup)
    site, seal = setup["site"], setup["seal"]
    state = site.state(ctx.protocol_host, ctx.lists)
    units = cp.session_units(ctx.lists, ctx.protocol_host, state)
    order = cp.attempts_of(units, ctx.protocol["resampling"]["seed"])
    timed = [item for item in order if item["list"] == "timed"]
    grader.check(case, "order", bool(units),
                 f"{ctx.host} is in the state {state}: a session of the collection is {len(order)} attempt(s) here, "
                 f"{sum(1 for item in order if item['list'] == 'dataset')} unit(s) of the dataset in the order of the list, "
                 f"then one warm-up that is no sample and {sum(1 for item in timed if item['sample'])} timed attempt(s) in "
                 f"the order of the seed {ctx.protocol['resampling']['seed']}")
    content, lines = tool.collect(ctx, "held_out")
    record = content["record"]
    clean = not record["of_another_protocol"] and not record["began_before_the_freeze"]
    grader.check(case, "record", clean,
                 f"the collection under {content['results']} holds {record['lines']} line(s) so far, each of the seal "
                 f"{seal[:16]} and none from before the freeze" if clean else
                 f"{record['of_another_protocol']} line(s) under {content['results']} name another protocol, and "
                 f"{record['began_before_the_freeze']} began before the freeze")
    left = [unit["id"] for unit in units if not content["units"][unit["id"]]["complete"]]
    done = [unit["id"] for unit in units if content["units"][unit["id"]]["complete"]]
    if done:
        grader.note(case, f"collected already on this host and state: {', '.join(done)}")
    try:
        quiet = hs.quiet_host(site.read_host())
    except (hs.HostStateError, AttributeError, OSError) as error:
        quiet = {"quiet": None, "causes": [{"cause": "unread", "detail": str(error)}]}
    said = "; ".join(f"{item['cause']}: {item['detail']}" for item in quiet["causes"])
    lists = sorted({content["units"][name]["list"] for name in left}, key=cp.LISTS.index)
    if "timed" in lists and quiet["quiet"] is not True:
        grader.note(case, f"this is no quiet host now ({said}). A session that holds a timed unit does not start on it: "
                          "make quiet-plan, then make quiet from a login over SSH. The dataset list is not timed and "
                          "is asked for by name. make collect makes that effort itself and, where the host cannot be made "
                          "quiet, runs the timed list on it as it is, recorded")
    elif "timed" in lists:
        grader.note(case, "this is a quiet host now: a session that holds a timed unit may start")
    for which in lists:
        grader.note(case, f"owed on this host, the {which} list ({', '.join(name for name in left if content['units'][name]['list'] == which)}): "
                          f"python scripts/run_workshop.py run --entries held_out --protocol {seal[:16]} --list {which}; "
                          "python scripts/ws_collection.py end")
    if left:
        grader.note(case, "one command runs every session of this host from where its record stands, and is left to run: "
                          "make collect-plan says what it would do and changes nothing, and make collect does it")
    if not left:
        grader.note(case, f"every unit of {ctx.host} in the state {state} is collected"
                    + ("" if len(ctx.lists["hosts"][ctx.protocol_host]["states"]) == 1 else
                       ": the other state of this host has units of its own"))


# ---------------------------------------------------------------- the gate: campaign, sessions, dataset, summary
def collected(setup):
    if "content" not in setup:
        ctx = context_of(setup)
        content, lines = tool.collect(ctx, "held_out")
        setup.update(ctx=ctx, content=content, lines=lines)
    return setup["ctx"], setup["content"], setup["lines"]


def run_campaign(setup, grader):
    case, tree = "campaign", setup["tree"]
    ctx, content, lines = collected(setup)
    seal, record, cells = setup["seal"], content["record"], content["cells"]
    hosts = record["hosts"]
    wanted = {name for name, item in ctx.lists["hosts"].items()
              if any(unit["host"] == name and ctx.cells_of.get(unit["id"]) for unit in ctx.lists["units"])}
    held = {name for item in hosts.values() for name in item["protocol_host"]}
    grader.check(case, "record", record["merged"]["same"] and wanted <= held,
                 f"{record['merged']['path']} holds the {record['lines']} line(s) of "
                 + ", ".join(f"{name} ({item['lines']}, {'/'.join(item['states'])})" for name, item in hosts.items())
                 + ", as its hosts hold them now" if record["merged"]["same"] and wanted <= held else
                 f"{record['merged']['path']} " + ("is not written" if not record["merged"]["present"] else
                                                    "does not hold the lines of every host as they are now")
                 + f"; the record holds lines of the host(s) {', '.join(sorted(held)) or 'none'} of {', '.join(sorted(wanted))}: "
                   "copy the directory of the station, then python scripts/run_workshop.py take --host NAME")
    clean = not record["of_another_protocol"] and not record["began_before_the_freeze"] \
        and not record["samples_that_are_not_graded"]
    grader.check(case, "under the seal", clean and record["lines"] > 0,
                 f"each of the {record['lines']} line(s) names the seal {seal[:16]}, none began before the freeze at "
                 f"{content['protocol']['frozen_utc']}, and every sample is a graded line of held-out entries" if clean else
                 f"{record['of_another_protocol']} line(s) name another protocol, {record['began_before_the_freeze']} began "
                 f"before the freeze and {record['samples_that_are_not_graded']} sample(s) are not graded")
    remaining = [f"{name}: {len(content['units'][name]['repetitions']['executed'])} of "
                 f"{content['units'][name]['repetitions']['declared']}"
                 + (f" ({content['units'][name]['last_reason']})" if content['units'][name].get("last_reason") else "")
                 for name in content["units_that_remain"] if name in content["units"]]
    grader.check(case, "complete", content["complete"],
                 f"{cells['complete']} of {cells['planned']} planned cells have their declared repetitions executed, "
                 f"{cells['blocked']} are blocked with the reason that a run showed and {cells['withdrawn']} are withdrawn "
                 f"by a dated decision: {cells['cells']} cells" if content["complete"] else
                 f"{len(cells['incomplete'])} of {cells['planned']} planned cells are not complete; the units that remain: "
                 f"{some(remaining, 4)}. A later session runs what the record does not hold as executed")
    grader.check(case, "families", all(item["complete"] == item["planned"] for item in content["families"].values()),
                 "the coverage of each family, complete of planned: " + col.said_of_families(content["families"]))
    gone = [f"{name} r{number}" for name, item in sorted(content["units"].items())
            for number, there in sorted(item["evidence"].items()) if not there]
    executed = sum(len(item["repetitions"]["executed"]) for item in content["units"].values())
    grader.check(case, "evidence", executed > 0 and not gone,
                 f"the directory that each of the {executed} executed repetition(s) names holds the record of its attempt, "
                 "with its line: no run outside the record is cited" if executed and not gone else
                 f"the evidence of {some(gone, 6) or 'no attempt'} is not where its line says")
    commits = sorted({commit for item in content["units"].values() for commit in item["commits"] if item["repetitions"]["executed"]})
    moved, unread = [], []
    for commit in commits:
        found = {}
        for name in setup["frozen"]:
            data = tree.show(commit, name)
            found[name] = None if data is None else hashlib.sha256(data).hexdigest()
        if all(value is None for value in found.values()):
            unread.append(commit)
            continue
        moved += [f"{path} at {commit[:12]}" for path, _, _ in col.runner_problems(found, setup["frozen"], setup["decided"])]
    uncommitted = [name for name, item in content["units"].items() if item["repetitions"]["executed"] and not item["committed"]]
    grader.check(case, "runner", bool(commits) and not moved and not unread and not uncommitted,
                 f"the executed attempts ran at {len(commits)} commit(s), {', '.join(commit[:12] for commit in commits)}, "
                 "each a committed tree whose files of the runner have the hashes of the freeze"
                 + (" or of a recorded decision of the owner" if setup["decided"] else "")
                 if commits and not moved and not unread and not uncommitted else
                 (f"the commit(s) {', '.join(commit[:12] for commit in unread)} of executed attempts are not in this "
                  "checkout: git fetch. " if unread else "")
                 + (f"another runner than the frozen one: {some(moved, 4)}. " if moved else "")
                 + (f"on a tree with uncommitted changes: {', '.join(uncommitted[:4])}" if uncommitted else ""))
    changed = []
    for line in lines:
        if line["outcome"] != "executed" or not line["sample"]:
            continue
        for name, value in sorted(line["inputs_sha256"].items()):
            if name.startswith("file:") and (ctx.root / name[5:]).is_file() and digest(ctx.root / name[5:]) != value:
                changed.append(f"{name[5:]} since {line['unit']} r{line['repetition']}")
    grader.check(case, "inputs", not changed,
                 "every file that an executed attempt read as an input has, in this tree, the hash that its line recorded"
                 if not changed else f"{len(changed)} input(s) changed behind the attempt that read them: {some(changed, 3)}")
    for name, item in sorted(content["units"].items()):
        if item["adverse"]:
            grader.note(case, f"{name}: {len(item['adverse'])} check(s) of its driver are adverse results that its step "
                              f"declares, in r{', r'.join(str(found['repetition']) for found in item['adverse'][:6])}: the "
                              "launch is kept with what it showed, and its cells are complete (a session, in the page of "
                              f"the campaign). First: {item['adverse'][0]['case']} {item['adverse'][0]['check']}: "
                              f"{item['adverse'][0]['detail'][:240]}")
        spent = item["attempts"] - len(item["repetitions"]["executed"]) - item["warmups"]
        if spent and item["repetitions"]["executed"]:
            grader.note(case, f"{name}: {spent} attempt(s) beside its executed ones stay in the record: "
                        + ", ".join(f"{count} {word}" for word, count in item["outcomes"].items()
                                    if count and word != "executed"))


def run_sessions(setup, grader):
    case = "sessions"
    ctx, content, lines = collected(setup)
    timed = [entry for entry in content["sessions"] if entry["timed_samples"]]
    problems, notes = col.session_problems(content["sessions"])
    relaxed = [entry for entry in timed if isinstance(entry.get("quiet_relaxed"), dict)
               and "problem" not in entry["quiet_relaxed"] and (entry["host_state"]["start"] or {}).get("quiet") is not True]
    grader.check(case, "quiet, start and end", bool(timed) and not problems,
                 f"each of the {len(timed)} session(s) that executed a timed sample ran "
                 + ("on a quiet host" if not relaxed else
                    f"on a quiet host or, {len(relaxed)} of them, on the host as it was by a recorded decision of the owner")
                 + ", with the state of the host and its temperatures recorded at its start and at its end: "
                 + "; ".join(f"{entry['host']} {entry['number']} ({entry['state']}, {entry['timed_samples']} sample(s), GPU "
                             f"{entry['host_state']['start']['gpu_temperature']} to "
                             f"{entry['host_state']['end']['gpu_temperature']}"
                             + (", NOT QUIET" if entry in relaxed else "") + ")" for entry in timed)
                 if timed and not problems else
                 f"{some(problems, 3)}" if problems else "no session of the record executed a timed sample")
    for text in notes:
        grader.note(case, text)
    for name, changes in sorted((content.get("host_changes") or {}).items()):
        grader.note(case, f"{name}: {len(changes)} change(s) of the state of MIG were made by the collection between its "
                          "sessions, each recorded with its commands (rule G7): "
                    + ", ".join(f"{item.get('from')} to {item.get('to')}" + ("" if item.get("reached") else ", NOT REACHED")
                                for item in changes))
    stage = tool.stage_dir(ctx, "held_out")
    others = sorted(name for name in content["record"]["hosts"] if name != ctx.host)
    for name in others:
        directory = stage / "hosts" / name
        try:
            found = cp.verify_files(directory, cp.load_json(directory / cp.FILES_FILE))
            grader.check(case, f"copy of {name}", True,
                         f"the directory of {name} verifies against its record of hashes: {found['files']} files, "
                         f"{found['bytes'] / 1e9:.2f} GB")
            beside = found["not_in_the_record"]
            if beside:
                grader.note(case, f"{len(beside)} file(s) of {name} lie beside its record of hashes, {beside[0]} among "
                                  "them: written or copied behind the command files, and held by no hash of that host")
        except cp.CampaignError as error:
            grader.check(case, f"copy of {name}", False,
                         f"{error}: the host records its files with python scripts/run_workshop.py files, behind its last "
                         "session and its last state at an end, and the directory is copied whole")
    if not others:
        grader.note(case, "the record holds the lines of this host alone: no directory of another host is verified")
    marks = {f"{name} r{number}": sum(item["samples"] for item in found.values())
             for name, held in sorted(content["units"].items()) for number, found in sorted(held["time_marks"].items())}
    without = col.mark_problems(content["units"], ctx.lists)
    grader.check(case, "time marks", bool(marks) and not without,
                 "the readers of the levels find the time marks of every timed repetition below its attempt: "
                 + ", ".join(f"{name} {count}" for name, count in marks.items()) if marks and not without else
                 some(without, 3) if without else "no timed repetition of a unit that reports a level is executed")
    kept = sum(entry["attempts"] for entry in content["sessions"])
    grader.note(case, f"{len(content['sessions'])} session(s) in all, {kept} attempt(s); "
                + ", ".join(f"{entry['host']} {entry['number']}: {entry['list'] or 'both lists'}, {entry['executed']} executed"
                            + (", refused before a unit" if entry["refused"] else "") for entry in content["sessions"]))


def hashed_sample(lines, limit):
    """A seeded sample of the lines of an index: in the order of their recorded hashes, within a count and a size."""
    taken, size = [], 0
    for line in sorted(lines, key=lambda line: (line["sha256"], line["file"])):
        if len(taken) >= limit["files"]:
            break
        if size + line["bytes"] > limit["bytes"] and taken:
            continue
        taken.append(line)
        size += line["bytes"]
    return taken


def run_dataset(setup, grader):
    case, expect = "dataset", setup["config"]["expect"]
    ctx, content, lines = collected(setup)
    index, units = content["dataset"], content["units"]
    tree = index.get("in_the_tree") or {}
    grader.check(case, "index", bool(index.get("present")) and tree.get("same") is True,
                 f"{tree.get('path')} holds {index.get('lines')} record file(s) of {len(index.get('units') or {})} unit(s), "
                 f"{(index.get('bytes') or 0) / 1e9:.2f} GB, with the bytes of {index.get('path')}: record ws-dataset/v1, "
                 f"{str(index.get('sha256'))[:16]}" if index.get("present") and tree.get("same") else
                 f"{index.get('path')} is not written, or the tree does not hold its bytes: python "
                 "scripts/run_workshop.py index, behind the last session of the dataset list, and commit what it writes")
    problems = col.index_problems(index, units, ctx.lists, "held_out")
    grader.check(case, "units and groups", not problems,
                 "the index holds files of every executed unit of the dataset that declares records, and of the group "
                 "held_out wherever the path of a file names a group: "
                 + ", ".join(f"{name} {item['files']}" for name, item in (index.get("units") or {}).items())
                 if not problems else some(problems, 3))
    if index.get("present"):
        entries = tool.index_lines(tool.stage_dir(ctx, "held_out") / cp.DATASET_FILE)
        missing = [line["file"] for line in entries if not (ctx.root / line["file"]).is_file()
                   or (ctx.root / line["file"]).stat().st_size != line["bytes"]]
        sample = entries if setup["hash_all"] else hashed_sample(entries, expect["hash_sample"])
        moved = [line["file"] for line in sample if line["file"] not in missing
                 and digest(ctx.root / line["file"]) != line["sha256"]]
        grader.check(case, "files", bool(entries) and not missing and not moved,
                     f"every one of the {len(entries)} file(s) of the index is on this host with its size, and "
                     + ("each" if setup["hash_all"] else f"a seeded sample of {len(sample)}, "
                        f"{sum(line['bytes'] for line in sample) / 1e9:.2f} GB,")
                     + " has the hash that the index holds of it" if entries and not missing and not moved else
                     f"{len(missing)} file(s) of the index are not on this host with their size, {some(missing, 2)}; "
                     f"{len(moved)} of the {len(sample)} that were hashed again differ, {some(moved, 2)}")
    found, notes = reader_problems(ctx, content)
    stages = sum(len(held["records"]) for held in units.values())
    steps = sum(len(held["decided"]) for held in units.values())
    grader.check(case, "what the units left", not found and steps > 0,
                 f"{stages} record(s) of a stage hold every group of the run, the group held_out among them; {steps} decide "
                 f"step(s) decided under the seal on rows of validation and of held_out; the validation scores lie within "
                 "the tolerances of the lists of those of the kept jobs, by the kind of each arm; and the entries of "
                 "held_out were replayed and decided under every allocation pattern of F12" if not found and steps else
                 f"{len(found)} thing(s): {some(found, 3)}")
    for text in notes:
        grader.note(case, text)
    for group, item in sorted((content["ties"] or {}).items()):
        grader.note(case, f"{item['rows']} row(s) of {group} were decided at their frozen thresholds; "
                          f"{item['by_area_under_curve']} depend on the reading of a tie by more than the windows that "
                          "the lists allow and are reported by their area under the curve"
                    + (f": {some(item['where'], 4)}" if item["where"] else ""))
    changes = {}
    for held in units.values():
        for facts in held["decided"].values():
            for arm, count in ((facts.get("parity") or {}).get("decisions_that_change_by_arm") or {}).items():
                changes[arm] = changes.get(arm, 0) + count
    if changes:
        moved = {arm: count for arm, count in sorted(changes.items()) if count}
        grader.note(case, "decisions on validation entries that are not those of the kept scores: "
                    + (", ".join(f"{count} on {arm}" for arm, count in moved.items()) if moved else "none, on any arm")
                    + ". An arm of the executed estimate does not repeat from one replay to the next, and the collection "
                      "is one replay: the reduction states a count on such an arm with that")


def run_summary(setup, grader):
    case = "summary"
    ctx, content, lines = collected(setup)
    path = ctx.records_dir / col.SUMMARY_FILE
    kept = tool.stage_dir(ctx, "held_out") / col.SUMMARY_FILE
    try:
        held = col.check_summary(cp.load_json(path))
        same = cp.sha256_of(held) == cp.sha256_of(content)
        said = None
    except ERRORS as error:
        same, said = False, str(error)
    grader.check(case, "record", same,
                 f"{ctx.shown(path)}, record {col.SUMMARY_SCHEMA}, is what this run forms again from the records: "
                 f"{cp.sha256_of(content)[:16]}. It states denominators, ties and parity, and no count of decisions on a "
                 "held-out entry" if same else
                 f"{ctx.shown(path)} is not the summary that the records give now ({said or 'its content has another hash'}): "
                 "python scripts/ws_collection.py summary --write, behind take and index, and commit it")
    grader.check(case, "on the host", kept.is_file() and path.is_file() and digest(kept) == digest(path),
                 f"{ctx.shown(kept)} has the bytes of the record in the tree" if kept.is_file() and path.is_file()
                 and digest(kept) == digest(path) else f"{ctx.shown(kept)} does not have the bytes of the record in the tree")
    grader.check(case, "complete", bool(content["complete"]),
                 "the summary says that the collection is complete: every planned cell with its declared repetitions, and "
                 "every other cell with its reason" if content["complete"] else
                 "the summary says that the collection is not complete")
    write_json(setup["out"] / col.SUMMARY_FILE, col.summary_record(content, setup["utc"], ctx.host, setup["tree"].head()))


CASES = {"records": run_records, "tree": run_tree, "inputs": run_inputs, "readers": run_readers, "plan": run_plan,
         "campaign": run_campaign, "sessions": run_sessions, "dataset": run_dataset, "summary": run_summary}


class Host(runner.Site):
    """The host as the driver reads it: the site of the runner, and the state of the host read without a file."""

    def read_host(self):
        return hs.collect()


def plan(config, root=ROOT):
    directory = Path(root) / config["records"]
    try:
        made = cp.check_all(directory)
    except ERRORS as error:
        print(f"FAIL  records: {error}")
        return 1
    protocol = ws.Records(directory).protocol
    print(f"PLAN  mode {config['mode']}: the cases " + ", ".join(MODES[config["mode"]]))
    print(f"PLAN  protocol {protocol['protocol']} version {protocol['version']}, {protocol['status']}; this mode reads a "
          f"protocol that is {config['expect']['status']}")
    print(f"PLAN  {made['lists']['units']} units, {made['coverage']['realized']} cells realized by a built unit, "
          f"{made['coverage']['blocked']} blocked, {made['coverage']['withdrawn']} withdrawn")
    for name in (cp.LISTS_FILE, ws.PROTOCOL_FILE, ws.CELLS_FILE, ws.LEVELS_FILE, cp.DERIVED_FILE, cp.FREEZE_FILE):
        path = directory / name
        print(f"PLAN  input {config['records']}/{name}: " + (digest(path) if path.is_file() else "NOT IN THIS TREE"))
    for name, sha256 in sorted(((protocol.get("runner") or {}).get("files") or {}).items()):
        print(f"PLAN  runner {name}: frozen as {sha256[:16]}")
    results = Path(root) / made_root(directory) / cp.stage_name("held_out", protocol)
    files = sorted(results.glob("hosts/*/" + cp.CAMPAIGN_FILE))
    print(f"PLAN  {len(files)} record(s) of a host under {results.relative_to(root) if results.is_relative_to(root) else results}"
          + ("" if not files else ": " + ", ".join(path.parent.name for path in files)))
    print("study_campaign: the plan resolves; nothing was launched or written")
    return 0


def made_root(directory):
    return cp.load_json(Path(directory) / cp.LISTS_FILE)["results_root"]


def main(argv=None, root=ROOT, site=None, tree=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the records of this run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the records, launch nothing")
    parser.add_argument("--hash-all", action="store_true",
                        help="the gate: compute the hash of every file of the index again, and not of a seeded sample")
    args = parser.parse_args(argv)
    root = Path(root)
    try:
        config = load_config(args.config, root)
    except DriverError as error:
        parser.exit(2, f"study_campaign: {error}\n")
    if args.plan:
        return plan(config, root)
    if args.output_dir is None:
        parser.exit(2, "study_campaign: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"study_campaign: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, cases = Grader(), MODES[config["mode"]]
    setup = {"config": config, "out": out, "root": root, "site": site or Host(), "tree": tree or Tree(root),
             "hash_all": bool(args.hash_all), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}

    def guarded(case):
        before = len(grader.results)
        try:
            CASES[case](setup, grader)
        except ERRORS as error:
            grader.check(case, "driver", False, str(error))
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
        finally:
            if len(grader.results) == before:
                grader.check(case, "driver", False, "the case produced no check")

    guarded("records")
    for case in cases[1:]:
        if "seal" not in setup:
            grader.check(case, "records", False, "the records did not validate as a frozen protocol with its seal: the "
                                                 "case reads nothing")
        else:
            guarded(case)
    failed = grader.failed()
    passed = [case for case in cases if not grader.failed(case)]
    complete = not failed
    ready = config["mode"] == "ready"
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name, "mode": config["mode"],
        "cases": len(cases), "cases_passed": len(passed), "cases_failed": len(cases) - len(passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: a check of the collection failed",
        "acceptance": "the quick check: it accepts nothing, and says what a session of the collection would find" if ready
                      else "accepted: the collection of protocol W is complete, with its index and its summary in the tree",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(passed)} of {len(cases)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    if "records" in setup:
        protocol = setup["records"].protocol
        write_json(out / "study_campaign.json", {
            "schema": RECORD_SCHEMA, "index": INDEX, "mode": config["mode"], "protocol": protocol["protocol"],
            "version": protocol["version"], "status": protocol["status"], "seal": setup.get("seal"),
            "records": {name: digest(root / config["records"] / name)
                        for name in (ws.PROTOCOL_FILE, ws.CELLS_FILE, ws.LEVELS_FILE, cp.LISTS_FILE)},
            "runner": setup.get("frozen"), "results_root": setup["lists"]["results_root"],
            "cells": (setup.get("content") or {}).get("cells"), "families": (setup.get("content") or {}).get("families"),
            "complete": (setup.get("content") or {}).get("complete")})
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name,
        "host": platform.node(), "utc": setup["utc"], "commit": setup["tree"].head(),
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": digest(args.config)},
        "launched": "nothing: no unit of the lists, no receiver, no sensor and no GPU client",
        "files": {path.name: digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"study_campaign: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
