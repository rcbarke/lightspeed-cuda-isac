#!/usr/bin/env python3
"""Implementation index I-20 integration driver (selector study_metrics). A command of the gate, not part of unit discovery.

The addendum to protocol W version 1 is frozen by one command, collected by one command and
reduced by a tool that launches nothing (scripts/ws_addendum.py, scripts/ws_addendum_reduce.py),
all outside every gate, as the collection of version 1 was sessions of its runner. This driver
launches nothing: no unit, no receiver, no SDK and no GPU client, and it takes no lock. It has
two modes, each with its configuration.

The quick check (configs/integration/study_addendum_check.json, make check-i20), on the host
that holds both kept jobs and the dataset of version 1, before the freeze:

  tree       the seal of version 1, formed again from the records of the tree; every file that
             version 1 holds by hash as it holds it; the declared study, the lists and the cells
             of both steps under their checkers; every unit resolved against the stage tool, the
             tool of the addendum and the kept jobs
  ready      what a freeze would hold on this host, formed and not written: both steps of R1
             accepted, the entries of I-18 with their points, the points of the three filters of
             version 1 from their validation scores, the frozen points of I-19, the comparisons,
             and whether the probe of the map ran. It reads validation rows and no held-out entry

The gate (configs/integration/study_addendum.json, make accept-i20), behind the freeze, the
run, the reduction, the notes and the indexes:

  tree        as above, on the committed tree of the gate
  record      the record of the addendum with its seal, behind the seal of version 1, with every
              file that it holds by hash as it holds it
  collection  campaign.jsonl of the addendum with both units executed once or blocked with
              their reason; the summary of each unit with its denominators; the pass of every
              entry of the trained filter of record
  reduction   metrics.json and findings.json of the tree as a reduction of this host forms them
              again, byte for byte; every frozen comparison stated, and every expectation with a
              verdict
  notes       the notes for the manuscript by the hashes that the tree holds of them
  archives    the two indexes, each held against the files on this host

    python tests/integration/study_addendum.py --config configs/integration/study_addendum_check.json --plan
    python tests/integration/study_addendum.py --config configs/integration/study_addendum.json \\
        --output-dir results/runs/i20-spark-001/study_addendum

The output directory must be new. --plan resolves the configuration and the records of the
tree, launches nothing and writes nothing. Stated and no condition: every number of a row. The
exit status is 0 only when every check of every case passed.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import addendum as ad  # noqa: E402
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import ws_addendum as tool  # noqa: E402
import ws_addendum_reduce as reduce_tool  # noqa: E402
import ws_records as rec  # noqa: E402

INDEX = ad.INDEX
SELECTOR = ad.SELECTOR
OUTPUT = "study_addendum"
CONFIG_SCHEMA = "integration-config/study_addendum/v1"
GRADE_SCHEMA = "integration-grade/v1"
MODES = {"ready": ("tree", "ready"),
         "addendum": ("tree", "record", "collection", "reduction", "notes", "archives")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "records", "expect"}
EXPECT_FIELDS = {"seal_16", "units", "cells", "expectations", "entries_at_most", "comparisons_of_the_suppressor"}
ERRORS = (tool.AddendumError, ad.AddendumRecordError, reduce_tool.ReduceError, cp.CampaignError, ws.WorkshopError,
          sp.SuppressorError, rec.RecordError)


class DriverError(ValueError):
    """The configuration of the driver cannot be used. The message says why."""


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


def interval_text(found):
    if not found or found.get("difference") is None:
        return "none"
    interval = found.get("interval")
    return f"{found['difference']:+.3f}" + ("" if not interval else f" [{interval[0]:+.3f}, {interval[1]:+.3f}]")


def load_config(path, root=ROOT):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise DriverError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX or config["mode"] not in MODES:
        raise DriverError(f"{path} is no {CONFIG_SCHEMA} object of {INDEX} with the mode " + " or ".join(MODES))
    if not isinstance(config["expect"], dict) or set(config["expect"]) != EXPECT_FIELDS:
        raise DriverError(f"{path}: expect names " + ", ".join(sorted(EXPECT_FIELDS)))
    if config["records"] != tool.RECORDS or not (Path(root) / config["records"] / ws.PROTOCOL_FILE).is_file():
        raise DriverError(f"{path}: {config['records']} holds no protocol record")
    return config


def places_of(setup):
    return reduce_tool.Places(setup["root"], setup.get("results"), setup.get("runs"), setup.get("data"))


# ---------------------------------------------------------------- the tree
def run_tree(setup, grader):
    root, expect = setup["root"], setup["config"]["expect"]
    seal = tool.seal_of(root)
    grader.check("tree", "seal_of_version_1", seal.startswith(expect["seal_16"]),
                 f"the seal of the protocol, formed again from the records of the tree, is {seal[:16]}; that of version 1 "
                 f"is {expect['seal_16']}")
    protocol = ws.Records(root / tool.RECORDS).protocol
    held = dict(protocol["runner"]["files"])
    held[f"{tool.RECORDS}/{cp.LISTS_FILE}"] = protocol["campaign"]["lists"]["sha256"]
    moved = [name for name, sha256 in sorted(held.items())
             if not (root / name).is_file() or cp.file_sha256(root / name) != sha256]
    # Two slots of the protocol are filled behind its seal, by I-17: the reduction by the hash of its files, and the
    # claim map. Where a tree holds them filled, the files that they name are held as well.
    slots = {"the reduction of I-17 (" + ", ".join(reduce_tool.red.CODE) + ")":
             (protocol["reduction"].get("sha256"), lambda: reduce_tool.red.code_sha256(root)),
             f"{tool.RECORDS}/claims.json": (protocol["records"]["claims"].get("sha256"),
                                             lambda: cp.file_sha256(root / tool.RECORDS / "claims.json"))}
    for name, (sha256, formed) in slots.items():
        if sha256 is not None:
            held[name] = sha256
            if formed() != sha256:
                moved.append(name)
    grader.check("tree", "files_of_version_1", not moved,
                 f"{len(held) - len(moved)} of {len(held)} files that version 1 holds by hash are as it holds them: "
                 + ", ".join(sorted(held)) + ("" if not moved else "; changed: " + some(moved)))
    study = tool.load_study(root)
    said = []
    found = tool.plan(root, said.append, setup.get("host"))
    grader.check("tree", "study", found["expectations"] == expect["expectations"],
                 f"the declared study passes its checker with {found['expectations']} expectations, each with its "
                 f"criterion, where {expect['expectations']} are expected; it hands on the question on the axes "
                 + " and ".join(study["question"]["axes"]))
    grader.check("tree", "units", (found["units"], found["cells"]) == (expect["units"], expect["cells"]),
                 f"{found['units']} unit(s) on {found['cells']} cells resolve against the stage tool, the tool of the "
                 f"addendum and the kept jobs, where {expect['units']} on {expect['cells']} are expected")
    setup.update(seal=seal, study=study, frozen=found["frozen"])


def run_ready(setup, grader):
    """What a freeze would hold on this host, formed and not written."""
    root, expect = setup["root"], setup["config"]["expect"]
    places = {key: setup.get(key) for key in ("results", "runs", "data")}
    if setup["frozen"]:
        record = tool.frozen_record(root)
        grader.check("ready", "frozen", True, f"the addendum is frozen already, with the seal "
                                              f"{record['seal']['sha256'][:16]}: the quick check forms no second record")
        return
    path, probe = tool.find_probe(root, None, setup.get("runs"))
    if probe is None:
        grader.note("ready", "the probe of the map behind the network was not run on this host: python "
                             "scripts/ws_addendum.py probe. The freeze asks for it, or for the word that leaves it out")
    record = tool.freeze(root, "the quick check", lambda text: None, None, probe is None, places, setup["utc"], None,
                         dry=True)
    entries = record["filter"]["entries"]
    grader.check("ready", "steps_accepted", sorted(record["accepted"]) == sorted(ad.STEPS),
                 "; ".join(f"{index}: {item['verdict']} in {item['gate']}, the job {item['job']}"
                           for index, item in sorted(record["accepted"].items())))
    grader.check("ready", "entries", 1 <= len(entries) <= expect["entries_at_most"],
                 f"{len(entries)} entries of the trained filter passed their proof and have a point of their own on "
                 "validation negatives: " + ", ".join(sorted(entries)) + f"; the timed pair is "
                 f"{record['filter']['timed_pair'].get('status')}")
    filters = record["filter"]["points_of_version_1"]
    grader.check("ready", "points_of_version_1", sorted(filters) == sorted(setup["study"]["filter"]["version_1"]["filters"]),
                 "the point of each filter of version 1 is formed from its validation scores in the dataset of version 1: "
                 + "; ".join(f"{name} on {len(points)} seeds" for name, points in sorted(filters.items())))
    of_chain = [item for item in record["comparisons"] if item["family"] == sp.FAMILY]
    grader.check("ready", "comparisons", len(of_chain) == expect["comparisons_of_the_suppressor"],
                 f"{len(record['comparisons'])} comparisons would be frozen, {len(of_chain)} of the released chain, "
                 f"{sum(item['state'] == 'blocked' for item in record['comparisons'])} blocked with what a run showed: "
                 + some([f"{item['id']}: {item['reason']}" for item in record["comparisons"] if item["state"] == "blocked"], 2))
    grader.check("ready", "probe", True, "the probe of the map " + (
        f"ran ({tool.shown(path, root)}): " + "; ".join(
            f"{name}: " + (", ".join(f"{count} {reading}" for reading, count in sorted(run["readings"].items()) if count)
                           if run["state"] == "ran" else "blocked")
            for name, run in sorted(record["probe"]["runs"].items()))
        if record["probe"] else "would not be in the addendum: the cause of the null would stay not established"))
    for name, held in sorted(((record["probe"] or {}).get("separation_with_intervals") or {}).items()):
        grader.note("ready", f"the probe, {name}, with no detector, on validation entries: " + "; ".join(
            f"{condition}: the area under the curve is {part['before_the_network']['area_under_curve']:.3f} before the "
            f"network and {part['behind_the_network']['area_under_curve']:.3f} behind it, a difference of "
            + interval_text(part["behind_minus_before"]) + f" over {part['behind_minus_before']['entries']} entries"
            for condition, part in sorted(held["separation"].items())))
    grader.note("ready", "nothing was written: python scripts/ws_addendum.py freeze --by NAME writes the record, once")


# ---------------------------------------------------------------- behind the freeze
def run_record(setup, grader):
    root = setup["root"]
    record = tool.frozen_record(root)
    grader.check("record", "seal", record["protocol_seal"] == setup["seal"],
                 f"{tool.RECORD_FILE} holds the seal {record['seal']['sha256'][:16]} over every other field, stands "
                 f"behind the seal {record['protocol_seal'][:16]} of version 1, and was frozen by {record['frozen_by']} "
                 f"at {record['frozen_utc']}; the study, the lists and the cells of both steps have the hashes that it "
                 "holds")
    grader.check("record", "content", len(record["comparisons"]) >= 4 and sorted(record["accepted"]) == sorted(ad.STEPS),
                 f"{len(record['filter']['entries'])} entries of the trained filter, the frozen points of "
                 f"{sp.INDEX} ({record['suppressor']['points']['sha256'][:16]}), {len(record['comparisons'])} comparisons, "
                 f"{len(record['blocked'])} blocked cells and {len(record['tools'])} tools by hash; the probe of the map is "
                 + ("bound" if record["probe"] else "not in the addendum"))
    changed = tool.bound_tools(root, record)
    if changed:
        grader.note("record", "changed since the freeze, which holds them by hash: " + ", ".join(changed)
                    + ". A fault that a run showed is repaired where the freeze stands; no study, list or cell changed")
    setup["record"] = record


def run_collection(setup, grader):
    root, record, places = setup["root"], setup["record"], places_of(setup)
    lists = rec.load(root / record["lists"]["path"])
    lines = [line for path in sorted(places.stage.glob(f"hosts/*/{cp.CAMPAIGN_FILE}")) for line in cp.read_lines(path)]
    for unit in lists["units"]:
        mine = [line for line in lines if line["unit"] == unit["id"]]
        done = [line for line in mine if line["outcome"] in ("executed", "blocked")]
        executed = [line for line in mine if line["outcome"] == "executed"]
        grader.check("collection", unit["id"], len(done) == 1 and len(executed) <= 1,
                     f"{len(executed)} executed and {len(done) - len(executed)} blocked of {len(mine)} attempt(s)"
                     + ("" if not done else f": {done[-1]['outcome']} in {done[-1]['directory']}"
                        + (f", {done[-1]['reason']}" if done[-1]["reason"] else "")))
        if not executed:
            continue
        directory = root / executed[0]["directory"]
        summary = rec.load_or_none(directory.parents[1] / tool.SUMMARY_FILE)
        said = None
        if summary and "rows" in summary:
            said = (f"{summary['entries']} entries; " + some(
                [f"{name}: {row['detection']['target_present']['detected']} of {row['detection']['target_present']['of']} "
                 f"detected, {row['detection']['target_absent']['alerts']} of {row['detection']['target_absent']['of']} "
                 "alerts" for name, row in sorted(summary["rows"].items()) if row["state"] == "decided"], 3))
        elif summary:
            cell = next(value for key, value in summary.items() if isinstance(value, dict) and "decided" in value)
            said = (f"{len(cell['filters'])} entries on the captures " + ", ".join(
                f"{item['name']} ({item['opportunities']} opportunities)" for item in cell["captures"]) + "; "
                + some([f"{name}: {found.get('held_out', {}).get('target_present')} target-present and "
                        f"{found.get('held_out', {}).get('target_absent')} target-absent windows on held-out entries"
                        for name, found in sorted(cell["decided"].items()) if name.startswith("cnn-")], 2))
        grader.check("collection", f"{unit['id']}_summary", summary is not None,
                     said or f"the unit left no {tool.SUMMARY_FILE}")
        if summary and "rows" in summary:
            held = summary.get("map") or {}
            grader.check("collection", f"{unit['id']}_map", bool(held) and all(run["state"] == "ran" for run in held.values()),
                         "the unit left no record of the map behind the network on held-out entries" if not held else
                         "the map behind the network was read on the held-out traces of the unit: " + "; ".join(
                             f"{name}: " + (", ".join(f"{count} {reading}" for reading, count in sorted(run["readings"].items())
                                                      if count) + f" of {run['intervals']} decided intervals"
                                            if run["state"] == "ran" else "blocked")
                             for name, run in sorted(held.items())))
        parity = rec.load_or_none(directory.parents[1] / tool.PARITY_FILE)
        if any(step.get("adapter") == "framework_replay" for step in unit["steps"]):
            apart = {} if parity is None else {name: item["problem"] for name, item in parity["entries"].items()
                                               if item["problem"]}
            grader.check("collection", "parity", parity is not None and not apart,
                         "no record of the parity" if parity is None else
                         f"the validation scores of {len(parity['entries']) - len(apart)} of {len(parity['entries'])} "
                         "entries are those of the job of I-18 on the windows that both hold, by the parity rule of the "
                         "lists" + ("" if not apart else ": " + some(f"{name}: {text}" for name, text in apart.items())))


def run_reduction(setup, grader):
    root, places, out = setup["root"], places_of(setup), setup["out"]
    again = reduce_tool.Places(root, places.results, places.runs, places.data, out / "again")
    metrics, findings = reduce_tool.reduce(reduce_tool.Context(again))
    same = []
    for name, value in ((reduce_tool.METRICS_FILE, metrics), (reduce_tool.FINDINGS_FILE, findings)):
        reduce_tool.write_text(again.tree_out(name), reduce_tool.dump(value))
        held = places.tree_out(name)
        same.append(held.is_file() and held.read_bytes() == again.tree_out(name).read_bytes())
    grader.check("reduction", "same_bytes", all(same),
                 f"{reduce_tool.REDUCTION_DIR}/{reduce_tool.METRICS_FILE} and {reduce_tool.FINDINGS_FILE} of the tree are "
                 "those that a reduction of this host forms again, byte for byte" if all(same) else
                 "the reduction of the tree is not the one that this host forms: python scripts/ws_addendum_reduce.py "
                 "reduce, and commit it")
    frozen = [item["id"] for item in setup["record"]["comparisons"]]
    stated = [item["id"] for item in findings["comparisons"]]
    grader.check("reduction", "comparisons", stated == frozen,
                 f"{len(stated)} of {len(frozen)} frozen comparisons are stated, each exactly as frozen: "
                 + ", ".join(f"{count} {name}" for name, count in findings["decisions"].items()))
    grader.check("reduction", "expectations", len(findings["expectations"]) == setup["config"]["expect"]["expectations"],
                 "; ".join(f"{item['id']} {item['verdict']}" for item in findings["expectations"]))
    grader.check("reduction", "held_to_the_reduction_of_record",
                 metrics["filter"]["held_to_the_reduction_of_record"]["differ"] == 0,
                 f"{metrics['filter']['held_to_the_reduction_of_record']['with_a_row_of_record']} rows of version 1 that this "
                 "step formed for a comparison have the value that the reduction of record states (rule 56)")
    for name, run in sorted(((metrics["suppressor"].get("map") or {}).get("runs") or {}).items()):
        if run["state"] == "ran":
            grader.note("reduction", f"the map behind the network, {name}, with no detector, on held-out entries: " + "; ".join(
                f"{condition}: the area under the curve is {part['before_the_network']['area_under_curve']:.3f} before "
                f"the network and {part['behind_the_network']['area_under_curve']:.3f} behind it, a difference of "
                + interval_text(part["behind_minus_before"]) + f", decision {part['decision']}"
                for condition, part in sorted(run["separation"].items())))
    for text in metrics["problems"]:
        grader.note("reduction", text)
    for item in metrics["filter"]["refused"]:
        grader.note("reduction", f"no row of {item['entry']} at {' or '.join(item['points'])}: {item['reason']}")
    setup.update(metrics=metrics, findings=findings)


def run_notes(setup, grader):
    places = places_of(setup)
    record = rec.load(places.tree_out(reduce_tool.NOTES_RECORD))
    out = places.notes_out()
    apart = [name for name, sha256 in record["files"].items()
             if not (out / name).is_file() or rec.file_sha256(out / name) != sha256]
    grader.check("notes", "files", not apart and record["addendum_seal"] == setup["record"]["seal"]["sha256"],
                 f"{len(record['files'])} files of the notes below {tool.shown(out, setup['root'])} have the hashes that "
                 f"the tree holds, with {record['numbers']} numbers, each with its file, its field, its denominator and "
                 "its label" if not apart else "not the notes of this reduction: " + some(apart))


def run_archives(setup, grader):
    places = places_of(setup)
    ctx = reduce_tool.Context(places, rows=False)
    for kind, item in reduce_tool.check_indexes(ctx).items():
        grader.check("archives", kind, not item["problems"],
                     f"the index of the {kind} holds {item['lines']} files, {item['bytes'] / 1e9:.2f} GB, in "
                     f"{item['archives']} archive(s), each held against the files on this host"
                     + ("" if not item["problems"] else ": " + some(item["problems"])))
    grader.note("archives", "nothing was packed or uploaded: the commands that pack the archives are "
                            f"{tool.shown(places.pack_out(), setup['root'])}/pack.sh, and what is published is the owner's "
                            "to decide")


CASES = {"tree": run_tree, "ready": run_ready, "record": run_record, "collection": run_collection,
         "reduction": run_reduction, "notes": run_notes, "archives": run_archives}


def plan(config, root=ROOT, say=print):
    """What a run would read: the records of the tree, resolved. Nothing of a host is read and nothing is written."""
    found = tool.plan(root, say)
    say(f"{OUTPUT}: the plan resolves in the mode {config['mode']}: {found['units']} unit(s) on {found['cells']} cells, "
        f"the cases {', '.join(MODES[config['mode']])}; nothing was launched or written")
    return 0


def main(argv=None, root=ROOT, say=None, places=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the records of this run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the records, launch nothing")
    args = parser.parse_args(argv)
    root = Path(root)
    try:
        config = load_config(args.config, root)
    except DriverError as error:
        parser.exit(2, f"{OUTPUT}: {error}\n")
    if args.plan:
        try:
            return plan(config, root, say or print)
        except ERRORS as error:
            parser.exit(2, f"{OUTPUT}: {error}\n")
    if args.output_dir is None:
        parser.exit(2, f"{OUTPUT}: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"{OUTPUT}: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, cases = Grader(), MODES[config["mode"]]
    setup = dict(places or {}, config=config, out=out, root=root,
                 utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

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

    guarded("tree")
    for case in cases[1:]:
        if "seal" not in setup or (case not in ("ready", "record") and "record" not in setup):
            grader.check(case, "tree", False, "the records of the tree or the record of the addendum did not validate: the "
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
        "hardware_gate": "closed" if complete else "open: a check of the addendum failed",
        "acceptance": "the quick check: it accepts nothing, and says what a freeze would hold on this host" if ready
                      else "accepted: the addendum frozen, collected, reduced and indexed",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "stated_and_no_condition": "every number of a row", "results": grader.results}
    grader.lines.append(f"{OUTPUT}: {len(passed)} of {len(cases)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name,
        "host": platform.node(), "utc": setup["utc"], "commit": tool.tree_commit(root),
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": rec.file_sha256(args.config)},
        "launched": "nothing: no unit of the lists, no receiver, no SDK and no GPU client",
        "files": {path.name: rec.file_sha256(path) for path in files}})
    (say or print)("\n".join(grader.lines))
    (say or print)(f"{OUTPUT}: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
