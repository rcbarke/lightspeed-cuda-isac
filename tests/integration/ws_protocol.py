#!/usr/bin/env python3
"""Implementation index I-01 integration driver (selector ws_protocol). A command of the gate, not part of unit discovery.

It closes the scaffold of the workshop paper on the host that holds the runs of record of the
demonstration. It launches no receiver, takes no GPU and grades no latency and no detection
rate. Five cases, each graded on its own:

  records     the draft of protocol W in experiments/infocom_ws: the protocol with its families,
              the planned cells with every pair, the declared levels and the claim map, by the
              validator of the study, and the axes of that validator against the registry page
  refusals    the validator on the records themselves, each with one seeded fault: a pair that
              differs in two keys, a cell without a path over the air, truth with a path that
              leaves the twin, a held-out read under a draft, a read of the reserve, a level
              that is proposed, too few validation negatives and a table number without a run.
              A fault that is not refused fails the case
  tables      the tables of the accepted environment from the runs of record, each number with
              its run and the hash of its file: tables.json, tables.md, and claim_map.json, in
              which the entries of the claim E are bound to those runs
  preflight   the read-only preflight on this host, host_preflight.json, and the rule of its
              comparison on that record: another TensorRT marks every engine for a rebuild and
              no artifact for a refit. A report of the station, where --station-preflight
              names one, is kept beside it with its differences: it is no condition
  scaffold    ws_scaffold.json: the hash of each draft record, the tables with their source
              runs and the lines of this driver

    python tests/integration/ws_protocol.py --config configs/integration/ws_protocol.json \\
        --output-dir results/runs/i01-spark-001/ws_protocol
    python tests/integration/ws_protocol.py --config configs/integration/ws_protocol.json --plan

The output directory must be new. --plan resolves the configuration, the records with their
registry entries and every input by its hash, launches nothing and writes nothing: the unit gate
of the step runs it, and no driver of this document is rehearsed on doubles. The exit status is
0 only when every check of every case passed. The hardware gate is closed where every table
was made from its run of record and this host answered its GPU.
"""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import host_preflight  # noqa: E402
import ws_tables  # noqa: E402

CONFIG_SCHEMA = "integration-config/ws_protocol/v1"
GRADE_SCHEMA = "integration-grade/v1"
SCAFFOLD_SCHEMA = "ws-scaffold/v1"
SELECTOR, INDEX = "ws_protocol", "I-01"
CASES = ("records", "refusals", "tables", "preflight", "scaffold")
CONFIG_FIELDS = {"schema", "selector", "index", "records", "tables", "runs", "registry", "expect"}
ROW = re.compile(r"^\| `([a-z_]+)` \| (.+?) \| [^|]* \| [^|]* \|$")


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
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self.lines.append(f"NOTE  {INDEX} {case} {detail}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]


def load_config(path):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise DriverError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX:
        raise DriverError(f"{path} is no {CONFIG_SCHEMA} object of the selector {SELECTOR}")
    for name in ("records", "tables", "registry"):
        if not (ROOT / config[name]).exists():
            raise DriverError(f"the configuration names {config[name]}, which this tree does not hold")
    return config


# ---------------------------------------------------------------- the registry page
def registry_of(page):
    """Axis -> the entries that the table "Axes and entries" of the registry page names in code type."""
    found, inside = {}, False
    for line in Path(page).read_text(encoding="utf-8").split("\n"):
        if line.startswith("## "):
            inside = line.strip() == "## Axes and entries"
            continue
        made = ROW.match(line) if inside else None
        if made:
            found[made.group(1)] = re.findall(r"`([a-z0-9_]+)`", made.group(2))
    return found


def registry_problems(page):
    """What the validator names that the registry page does not register. An empty list where the page holds it all.

    The page is the registry, and a patch of the plan may add to it before a step follows: an axis
    or an entry that the page lists and the validator does not name is no problem of a draft.
    registry_ahead() names such an axis, and the step that varies it adds it to the axis list of
    the protocol and names it in every cell.
    """
    listed, problems = registry_of(page), []
    absent = [axis for axis in ws.AXES if axis not in listed]
    if absent:
        problems.append(f"the page does not list the axis {', '.join(absent)}, which the validator names")
    for axis, entries in ws.AXES.items():
        if axis in absent:
            continue
        missing = [entry for entry in entries if entry not in listed[axis]]
        if missing:
            problems.append(f"the page does not name {', '.join(missing)} on the axis {axis}")
        elif listed[axis][:1] != list(entries[:1]):
            problems.append(f"the first entry of the axis {axis} is {listed[axis][0]} on the page and {entries[0]} in the "
                            "validator: the first is the one the demonstration uses")
    return problems


def registry_ahead(page):
    """The axes that the registry page lists and the validator does not name yet, in the order of the page."""
    return [axis for axis in registry_of(page) if axis not in ws.AXES]


def ahead_note(ahead, page):
    return (f"{page} lists {len(ahead)} axis(es) that the draft of protocol W does not name yet: {', '.join(ahead)}. "
            "No cell of the draft varies it. The step that varies it adds it to the axis list of the protocol and names "
            "it in every cell")


# ---------------------------------------------------------------- records
def run_records(setup, grader):
    name = "records"
    try:
        records = setup["records"] = ws.Records(ROOT / setup["config"]["records"])
    except ws.WorkshopError as error:
        grader.check(name, "read", False, str(error))
        return None
    expect, made = setup["config"]["expect"], {}
    for part, check in (("protocol", lambda: ws.check_protocol(records.protocol, records.directory)),
                        ("cells", lambda: ws.check_cells(records.cells, records.protocol)),
                        ("levels", lambda: ws.check_levels(records.levels)),
                        ("claims", lambda: ws.check_claims(records.claims, records.protocol))):
        try:
            made[part] = check()
        except ws.WorkshopError as error:
            grader.check(name, part, False, str(error))
            return None
        except (KeyError, TypeError, AttributeError) as error:
            grader.check(name, part, False, f"the record has another shape than its schema: {type(error).__name__}: {error}")
            return None
        found = made[part]
        if part == "protocol":
            grader.check(name, part, found["status"] == "draft" and found["families"] == expect["families"],
                         f"protocol {found['protocol']} version {found['version']} is a {found['status']} of "
                         f"{found['families']} families, {found['required_families']} of them required, on {found['sets']} "
                         f"sets at {found['cell_profiles']} cell profiles; {found['empty_slots']} slots are empty and are "
                         f"filled by the steps that build what they name; its hash without a seal is {found['sha256'][:16]}")
        elif part == "cells":
            by_family = ", ".join(f"{family} {count['cells']}" for family, count in found["by_family"].items())
            grader.check(name, part, found["cells"] >= expect["families"] and not found["blocked"],
                         f"{found['cells']} cells, {found['planned']} planned and {found['blocked']} blocked, each with one "
                         f"entry per axis, its cell profile, its set and its path over the air: {by_family}; "
                         f"{found['by_path'][ws.TWIN_ONLY]} of {found['cells']} name {ws.TWIN_ONLY} with its reason, "
                         f"{found['shared_runs']} share the run of another cell")
            varied = ", ".join(f"{key} {count}" for key, count in found["varied"].items())
            grader.check(name, "pairs", found["pairs"] >= 1,
                         f"{found['pairs']} pairs, each differing in exactly one key that its family varies: {varied}")
        elif part == "levels":
            grader.check(name, part, found["status"] == "declared" and found["grades"],
                         f"the levels are {found['status']} and grade in protocol W: allowance {found['radio_allowance_us']} "
                         f"us from the release, d_slot {found['d_slot_us']} us and d_period {found['d_period_us']} us after "
                         f"the last sample, as the numerology fixes them; {found['false_alarm_target']} alerts per eligible "
                         f"target-absent opportunity on {found['needs_validation_negatives']} validation negatives; the "
                         f"primary deadline is {found['primary_deadline'] or 'fixed at the freeze'}")
        else:
            claims = "; ".join(f"{claim} on {', '.join(families) or 'the tables of this step'}"
                               for claim, families in found["families_by_claim"].items())
            grader.check(name, part, found["claims"] == expect["claims"],
                         f"{found['claims']} claims, every family under one: {claims}; {found['entries']} entries declared, "
                         f"{found['bound']} bound")
    problems = registry_problems(ROOT / setup["config"]["registry"])
    grader.check(name, "registry", not problems,
                 f"the {len(ws.AXES)} axes and {sum(len(entries) for entries in ws.AXES.values())} entries that the validator "
                 f"names are registered on {setup['config']['registry']}, each axis with the entry of the demonstration first"
                 if not problems else "; ".join(problems[:3]))
    ahead = [] if problems else registry_ahead(ROOT / setup["config"]["registry"])
    if ahead:
        grader.note(name, "registry: " + ahead_note(ahead, setup["config"]["registry"]))
    return made


# ---------------------------------------------------------------- refusals
def refused(action):
    """The words of the refusal of an action, or None where it was not refused."""
    try:
        action()
    except ws.WorkshopError as error:
        return str(error)
    return None


def run_refusals(setup, grader):
    name, records = "refusals", setup["records"]
    cells = {cell["id"]: cell for cell in records.cells}
    families = ws.families_of(records.protocol)
    # A pair of the family that varies the stage, with the cell profile of one member changed as well.
    first = next(cell for cell in records.cells if cell["paired_with"] and families[cell["family"]]["vary"] == ["stage"])
    control, moved = cells[first["paired_with"]], copy.deepcopy(first)
    other = next(profile for profile in ws.AXES["cell"] if profile != first["cell_profile"])
    moved["run"]["axes"]["cell"] = other
    said = refused(lambda: ws.check_pair(moved, control, families[first["family"]]["vary"]))
    grader.check(name, "one factor", said is not None and "cell and stage" in said,
                 f"the pair {first['id']} and {control['id']} with a second cell profile is refused, and both keys are "
                 f"named: {said}" if said else "a pair that differs in stage and in cell was not refused")
    bare = {key: value for key, value in first.items() if key != "ota_path"}
    said = refused(lambda: ws.check_cell(bare, families))
    truth = copy.deepcopy(next(cell for cell in records.cells if cell["run"]["axes"].get("stage") == ws.TRUTH_STAGE))
    truth["ota_path"], truth["ota_reason"] = ["acar_replay"], None
    truth.pop("ota_reason")
    told = refused(lambda: ws.check_cell(truth, families))
    grader.check(name, "path over the air", said is not None and told is not None and ws.TWIN_ONLY in told,
                 f"a cell without a path is refused ({said}), and so is {truth['id']} with the path acar_replay ({told})"
                 if said and told else "a cell without a path, or truth on a path that leaves the twin, was not refused")
    held = refused(lambda: ws.check_read("held_out", records.protocol, "0" * 64))
    reserve = refused(lambda: ws.check_read("reserve", records.protocol, ws.protocol_sha256(records.protocol)))
    open_groups = refused(lambda: [ws.check_read(group, records.protocol) for group in ws.OPEN_GROUPS])
    grader.check(name, "entries", held is not None and reserve is not None and open_groups is None,
                 f"training and validation entries are read by this step; held_out is refused ({held}); reserve is "
                 f"refused ({reserve})" if held and reserve and open_groups is None else
                 "a read of held_out or of reserve was not refused under this draft, or an open group was")
    proposed = dict(records.levels, status="proposed")
    grader.check(name, "levels", ws.grades(records.levels) and not ws.grades(proposed)
                 and ws.check_levels(proposed)["grades"] is False,
                 "the levels of the study grade under the status declared, and the same levels under the status proposed "
                 "grade nothing")
    said = refused(lambda: ws.require_target(499))
    coarse = ws.operating_point(100)
    grader.check(name, "operating point", said is not None and "500" in said and coarse["resolved_target"] == 0.05
                 and not coarse["ranked_at_target"] and ws.require_target(500)["meets"],
                 f"500 validation negatives resolve the target {ws.FALSE_ALARM_TARGET}; 499 are refused for it with the "
                 f"count the rule needs ({said}); 100 resolve {coarse['resolved_target']} and are not ranked at the target"
                 if said else "499 validation negatives were not refused for the target")
    number = {"name": "a number", "value": 1.0, "unit": "us", "run": "", "file": "a.json", "sha256": "0" * 64,
              "pointer": "/a"}
    said = refused(lambda: ws.check_number(number, "the table of a seeded fault"))
    grader.check(name, "table number", said is not None and "names no run" in said,
                 f"a number of a table without its run is refused: {said}" if said else
                 "a number without a run was not refused")


# ---------------------------------------------------------------- tables
def run_tables(setup, grader):
    name, out = "tables", setup["out"]
    try:
        config = ws_tables.load_config(ROOT / setup["config"]["tables"])
    except ws_tables.TableError as error:
        grader.check(name, "configuration", False, str(error))
        return None
    record = ws_tables.build(config, setup["runs"], ROOT)
    record["config_sha256"] = digest(ROOT / setup["config"]["tables"])
    for table in record["tables"]:
        if table["status"] == "made":
            grader.check(name, table["id"], True,
                         f"{table['title']}: {len(table['numbers'])} numbers in {len(table['rows'])} rows, read from "
                         f"{', '.join(table['runs'])} ({table['ticket']}); label: {table['label']}")
        else:
            grader.check(name, table["id"], False, f"blocked: {table['reason']}. It is not made from another run")
    write_json(out / ws_tables.TABLES_FILE, record)
    try:
        counts = ws.check_tables(record)
    except ws.WorkshopError as error:
        grader.check(name, "numbers", False, f"{error} ({ws_tables.TABLES_FILE} holds the record as it was read)")
        return record
    (out / ws_tables.PAGE_FILE).write_bytes(ws_tables.page(record).encode("ascii", "backslashreplace"))
    grader.check(name, "numbers", counts["made"] == setup["config"]["expect"]["tables"] and counts["blocked"] == 0,
                 f"{counts['made']} of {counts['tables']} tables are made and {counts['blocked']} blocked: {counts['numbers']} "
                 f"numbers, each with its run, its file and the SHA-256 of that file ({ws_tables.TABLES_FILE}, "
                 f"{ws_tables.PAGE_FILE}); they validate the environment and grade nothing")
    # The entries of the claim E, bound to the runs and the files their tables were read from.
    claims = copy.deepcopy(setup["records"].claims)
    made = {table["id"]: table for table in record["tables"] if table["status"] == "made"}
    bound = 0
    for entry in claims["entries"]:
        table = made.get(entry["id"].rsplit(".", 1)[-1]) if entry["kind"] == "table" and entry["claim"] == "E" else None
        if table is None:
            continue
        declared = sorted(entry["runs"])
        entry.update(state="bound", runs=sorted(table["runs"]),
                     inputs_sha256={f"{number['run']}/{number['file']}": number["sha256"] for number in table["numbers"]})
        entry["note"] = f"bound by {setup['out'].parent.name}" + ("" if declared == entry["runs"] else
                                                                   f"; declared on {', '.join(declared)}")
        bound += 1
    try:
        found = ws.check_claims(claims, setup["records"].protocol)
        write_json(out / "claim_map.json", claims)
        wanted = sum(entry["kind"] == "table" and entry["claim"] == "E" for entry in claims["entries"])
        grader.check(name, "claim map", bound == wanted == setup["config"]["expect"]["tables"],
                     f"{bound} of {wanted} entries of the claim E are bound to their runs and to the hashes of their inputs "
                     f"(claim_map.json, {found['entries']} entries, {found['bound']} bound); the draft in the tree keeps "
                     "them declared, and I-17 binds every number of the paper")
    except ws.WorkshopError as error:
        grader.check(name, "claim map", False, str(error))
    return record


# ---------------------------------------------------------------- preflight
def run_preflight(setup, grader):
    name, out = "preflight", setup["out"]
    report = host_preflight.collect(paths=[str(ROOT)])
    write_json(out / host_preflight.DEFAULT_OUTPUT, report)
    answered = bool(report["gpus"]) and report["driver"]["version"] is not None
    failed = [item["command"] for item in report["commands"] if item["status"] != 0]
    grader.check(name, "record", answered,
                 "; ".join(" ".join(line.split()) for line in host_preflight.summary(report)[:7]) + f"; {len(report['commands'])} "
                 f"queries, nothing changed ({host_preflight.DEFAULT_OUTPUT})" if answered else
                 "this host answered no GPU or no driver: the tables are read on the reference host of the study, and its "
                 f"preflight names its GPU ({host_preflight.DEFAULT_OUTPUT})")
    if failed:
        grader.note(name, f"{len(failed)} of {len(report['commands'])} queries had no answer on this host and are null in "
                          f"the record: {', '.join(failed[:4])}")
    if report["tensorrt"]["version"] is None:
        grader.note(name, "no TensorRT was found by its headers, its packages or a wheel of this interpreter: the record "
                          "holds null, and a comparison then marks every engine for a rebuild")
    # The rule of a comparison, on this record: another TensorRT rebuilds every engine and refits no artifact.
    same = host_preflight.compare(report, report)
    other = copy.deepcopy(report)
    other["tensorrt"]["version"] = "0.0.0.0"
    moved = host_preflight.compare(other, report)
    equal = not same["differences"] and (same["engines"]["rebuild"] == "none" or not answered
                                         or report["tensorrt"]["version"] is None)
    grader.check(name, "comparison", equal and moved["engines"]["rebuild"] == "all" and moved["artifacts"]["refit"] == "none"
                 and [item["fact"] for item in moved["differences"]] == ["tensorrt"],
                 f"this record beside itself has {len(same['differences'])} differences and rebuilds "
                 f"{same['engines']['rebuild']} engines; with another TensorRT it marks every engine for a rebuild and no "
                 "artifact for a refit")
    station = setup["station"]
    if station is None:
        grader.note(name, "no report of the station was given: run scripts/host_preflight.py there, by hand, and lay it "
                          "beside this one with its command compare. It is no condition of this acceptance")
        return report, None
    try:
        theirs = host_preflight.load(station)
        found = host_preflight.compare(theirs, report)
    except host_preflight.PreflightError as error:
        grader.note(name, f"the report of the station cannot be read and is not kept: {error}")
        return report, None
    write_json(out / "station_preflight.json", theirs)
    write_json(out / "station_compare.json", found)
    grader.note(name, f"the station {found['host']} beside this host, not graded: {len(found['differences'])} "
                      f"difference(s) ({', '.join(item['fact'] for item in found['differences']) or 'none'}); engines: "
                      f"rebuild {found['engines']['rebuild']}; artifacts: refit {found['artifacts']['refit']}; MIG capable "
                      f"{found['mig']['capable_here']}, enabled {found['mig']['enabled_here']} (station_compare.json)")
    return report, found


# ---------------------------------------------------------------- scaffold
def run_scaffold(setup, grader, facts, tables, preflight):
    name, out, records = "scaffold", setup["out"], setup["records"]
    hashes = records.hashes()
    scaffold = {
        "schema": SCAFFOLD_SCHEMA, "index": INDEX, "selector": SELECTOR, "run_id": out.parent.name,
        "host": platform.node(), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "records": {key: {"path": f"{setup['config']['records']}/{key}", "sha256": value} for key, value in hashes.items()},
        "protocol": None if facts is None else facts.get("protocol"),
        "cells": None if facts is None else {key: facts["cells"][key] for key in (
            "cells", "planned", "blocked", "pairs", "shared_runs", "varied", "by_family", "by_path", "by_profile",
            "blocked_cells")},
        "levels": None if facts is None else facts.get("levels"),
        "claims": None if facts is None else facts.get("claims"),
        "gate_files": {path.name: digest(path) for path in sorted((ROOT / setup["config"]["records"] / "gates").glob("*.json"))},
        "tables_config": {"path": setup["config"]["tables"], "sha256": digest(ROOT / setup["config"]["tables"])},
        "tables": None if tables is None else [
            {"id": table["id"], "ticket": table["ticket"], "status": table["status"], "reason": table["reason"],
             "label": table["label"], "runs": table["runs"], "numbers": len(table["numbers"]),
             "files": sorted({f"{number['run']}/{number['file']}: {number['sha256']}" for number in table["numbers"]})}
            for table in tables["tables"]],
        "preflight": None if preflight is None else {"file": host_preflight.DEFAULT_OUTPUT,
                                                     "facts": preflight["facts"], "facts_sha256": preflight["facts_sha256"]},
        "graded": False,
        "grades": "nothing: the records are a draft, and the tables validate the environment",
        "lines": list(grader.lines),
        "gate": "the lines of the whole gate are in summary.txt, gate.txt and gate.json of the run, beside this directory"}
    write_json(out / "ws_scaffold.json", scaffold)
    whole = facts is not None and tables is not None and preflight is not None and len(hashes) == 4
    grader.check(name, "record", whole,
                 "ws_scaffold.json holds the hash of each of the four draft records ("
                 + ", ".join(f"{key} {value[:12]}" for key, value in hashes.items()) + "), the tables with their source "
                 "runs and the lines of this driver" if whole else
                 "ws_scaffold.json is incomplete: a case before this one left nothing to record")


def plan(config, runs):
    """Resolve the configuration, the records and every input, and launch nothing. Returns the exit status."""
    print(f"PLAN  configuration: records {config['records']}, tables {config['tables']}, runs of record under {runs}")
    try:
        records = ws.Records(ROOT / config["records"])
        made = ws.check_records(records)
    except ws.WorkshopError as error:
        print(f"FAIL  records: {error}")
        return 1
    problems = registry_problems(ROOT / config["registry"])
    if problems:
        print(f"FAIL  registry: {problems[0]}")
        return 1
    ahead = registry_ahead(ROOT / config["registry"])
    if ahead:
        print(f"NOTE  registry: {ahead_note(ahead, config['registry'])}")
    for key, value in records.hashes().items():
        print(f"PLAN  record {config['records']}/{key}: {value}")
    print(f"PLAN  protocol {made['protocol']['protocol']} version {made['protocol']['version']}, "
          f"{made['protocol']['status']}: {made['cells']['cells']} cells and {made['cells']['pairs']} pairs resolve against "
          f"the {len(ws.AXES)} axes of {config['registry']}")
    try:
        tables = ws_tables.load_config(ROOT / config["tables"])
    except ws_tables.TableError as error:
        print(f"FAIL  tables: {error}")
        return 1
    absent = 0
    for item in ws_tables.inputs(tables, runs):
        absent += item["state"] not in ("ACCEPTED", "a directory") and not ws.SHA256.match(item["state"])
        print(f"PLAN  input of {item['table']}: {item['run']}/{item['file']}: {item['state']}")
    print("PLAN  preflight: scripts/host_preflight.py reads this host when the driver runs; nothing is read now")
    print(f"ws_protocol: the plan resolves; {absent} input(s) are not on this host; nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the records of this run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--runs", type=Path, help="the directory of the runs of record (default: the configuration's)")
    parser.add_argument("--station-preflight", type=Path, help="host_preflight.json of the station, kept beside this run")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except DriverError as error:
        parser.exit(2, f"ws_protocol: {error}\n")
    runs = args.runs or ROOT / config["runs"]
    if args.plan:
        return plan(config, runs)
    if args.output_dir is None:
        parser.exit(2, "ws_protocol: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"ws_protocol: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader = Grader()
    setup = {"config": config, "out": out, "runs": Path(runs), "station": args.station_preflight, "records": None}

    def guarded(case, action, default=None):
        before = len(grader.results)
        try:
            return action()
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
            return default
        finally:
            if len(grader.results) == before:
                grader.check(case, "driver", False, "the case produced no check")

    facts = guarded("records", lambda: run_records(setup, grader))
    tables, preflight = None, None
    if setup["records"] is not None and facts is not None:
        guarded("refusals", lambda: run_refusals(setup, grader))
        tables = guarded("tables", lambda: run_tables(setup, grader))
    else:
        grader.check("refusals", "records", False, "the records did not validate: no fault is seeded in them")
        grader.check("tables", "records", False, "the records did not validate: no entry of the claim map is bound")
    found = guarded("preflight", lambda: run_preflight(setup, grader), (None, None))
    preflight = found[0] if found else None
    if setup["records"] is not None:
        guarded("scaffold", lambda: run_scaffold(setup, grader, facts, tables, preflight))
    else:
        grader.check("scaffold", "records", False, "the records could not be read")
    failed = grader.failed()
    cases_passed = [case for case in CASES if not grader.failed(case)]
    made = tables is not None and all(table["status"] == "made" for table in tables["tables"])
    answered = preflight is not None and bool(preflight["gpus"])
    complete = not failed
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name, "cases": len(CASES),
        "cases_passed": len(cases_passed), "cases_failed": len(CASES) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete and made and answered else
                         "open: a table was not made from its run of record, or this host answered no GPU",
        "acceptance": "accepted: the scaffold validates the environment and grades nothing",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(CASES)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    commit = None
    if (ROOT / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=False, timeout=20).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name,
        "host": platform.node(), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": digest(args.config)},
        "runs_of_record": str(runs), "launched": "nothing: no receiver, no sensor and no GPU client",
        "files": {path.name: digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"ws_protocol: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
