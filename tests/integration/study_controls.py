#!/usr/bin/env python3
"""The driver of the gate of implementation index I-21 (selector srs_sdk_baseline): the two controls of the
learned suppressor. It launches nothing: it reads the records of the tree and of the host against each other.

Two modes, each a configuration:

  ready     tree, ready
  controls  tree, record, collection, reduction

  tree        the seal of version 1, formed again; the declared study of the controls under its
              checker with every tool that it names; and, where the addendum of I-20 is frozen
              in this tree, the files that it holds by hash as it holds them: this step edits
              none of them
  ready       what the step needs on this host before its freeze: the frozen addendum, the kept
              job of I-19 and the job of the unit neuralmti-100, and which of its own records
              the host holds already. The quick check; it accepts nothing
  record      the frozen record of the controls with its seal, behind the seal of the addendum,
              and the study by the hash that it holds
  collection  the record of the control of a mover, which holds, and the records of the matched
              detector on validation and on held-out traces, each under its checker and by the
              hash that the freeze holds or behind its seal
  reduction   metrics.json, findings.json and notes.md of the tree as a reduction of this host
              forms them again, byte for byte

    python tests/integration/study_controls.py --config configs/integration/study_controls_check.json --plan
    python tests/integration/study_controls.py --config configs/integration/study_controls.json \\
        --output-dir results/runs/i21-spark-001/study_controls

The output directory must be new. Stated and no condition: every number of a control. The exit
status is 0 only when every check of every case passed.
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
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import controls as ct  # noqa: E402
import ws_addendum as base  # noqa: E402
import ws_controls as tool  # noqa: E402

INDEX = ct.INDEX
SELECTOR = ct.SELECTOR
OUTPUT = "study_controls"
CONFIG_SCHEMA = "integration-config/study_controls/v1"
GRADE_SCHEMA = "integration-grade/v1"
MODES = {"ready": ("tree", "ready"), "controls": ("tree", "record", "collection", "reduction")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "records", "expect"}
EXPECT_FIELDS = {"seal_16", "members", "regions", "thresholds"}
ERRORS = (tool.ControlsToolError,) + tool.ERRORS


class DriverError(ValueError):
    """The configuration of the driver cannot be used. The message says why."""


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="ascii")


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
    if config["records"] != ct.RECORDS or not (Path(root) / config["records"]).is_dir():
        raise DriverError(f"{path}: {config['records']} holds no records")
    return config


def places_of(setup):
    return setup.get("places") or tool.Places(setup["root"])


def run_tree(setup, grader):
    root, expect = setup["root"], setup["config"]["expect"]
    seal = base.seal_of(root)
    grader.check("tree", "seal_of_version_1", seal.startswith(expect["seal_16"]),
                 f"the seal of the protocol, formed again from the records of the tree, is {seal[:16]}; that of version 1 "
                 f"is {expect['seal_16']}")
    study = tool.load_study(root)
    missing = [name for name in study["tools"] if not (root / name).is_file()]
    grader.check("tree", "study", (len(study["mover"]["members"]), len(ct.REGIONS)) == (expect["members"], expect["regions"])
                 and not missing,
                 f"the declared study of the controls passes its checker: {len(study['mover']['members'])} members of the "
                 f"control of a mover and the matched detector in {len(ct.REGIONS)} regions, with "
                 f"{len(study['tools']) - len(missing)} of {len(study['tools'])} tools in this tree")
    if (root / base.RECORD_FILE).is_file():
        addendum = base.frozen_record(root)
        grader.check("tree", "addendum_untouched", True,
                     f"the frozen addendum of {base.ad.INDEX} validates with the seal {addendum['seal']['sha256'][:16]}: its "
                     "study, its lists and its cells have the hashes that it holds, so this step edited none of them")
        changed = base.bound_tools(root, addendum)
        if changed:
            grader.note("tree", "tools that the addendum holds by hash changed since its freeze: " + ", ".join(changed))
        setup["addendum"] = addendum
    else:
        grader.note("tree", f"{base.RECORD_FILE} is absent: the addendum of {base.ad.INDEX} is not frozen in this tree, and "
                            "the controls are frozen behind it")
    setup.update(seal=seal, study=study)


def run_ready(setup, grader):
    """What the step needs on this host before its freeze, and what it holds already. Nothing is launched."""
    root, places = setup["root"], places_of(setup)
    grader.check("ready", "addendum_frozen", "addendum" in setup,
                 f"the addendum of {base.ad.INDEX} is frozen in this tree" if "addendum" in setup else
                 f"the addendum of {base.ad.INDEX} is not frozen in this tree: python scripts/ws_addendum.py freeze, of "
                 f"{base.ad.INDEX}, comes first")
    if "addendum" not in setup:
        return
    if (root / ct.RECORD_FILE).is_file():
        record = tool.frozen(root)
        grader.check("ready", "frozen", True, f"the controls are frozen already, with the seal "
                                              f"{record['seal']['sha256'][:16]}: the quick check forms no second record")
        return
    work, plan_, _ = places.validation(lambda text: None)
    grader.check("ready", "kept_job", True, f"the kept job of I-19, {base.shown(work.directory, root)}, holds its traces "
                                            f"and the plan {plan_['sha256'][:16]} of the study of this tree")
    held, _ = places.held_out(lambda text: None, setup["addendum"])
    grader.check("ready", "unit_job", True, f"the job of the unit {tool.UNIT} of the addendum, "
                                            f"{base.shown(held.directory, root)}, holds its held-out traces behind the "
                                            "seal of the addendum: the controls read them where they are")
    out = places.run_dir(plan_["sha256"])
    for name, command in ((tool.MOVER_FILE, "mover"), (tool.VALIDATION_FILE, "validate")):
        if (out / name).is_file():
            found = cp.load_json(out / name)
            grader.note("ready", f"{base.shown(out / name, root)} is on this host ({found['sha256'][:16]})"
                        + (f": the control of a mover {found['reading']['verdict']}" if name == tool.MOVER_FILE else ""))
        else:
            grader.note("ready", f"{base.shown(out / name, root)} is not on this host yet: python scripts/ws_controls.py "
                                 f"{command}")
    grader.note("ready", "nothing was launched or written: mover, validate, freeze --by NAME, run and reduce are the "
                         "commands of the step, in that order")


def run_record(setup, grader):
    root = setup["root"]
    record = tool.frozen(root)
    if record is None:
        grader.check("record", "frozen", False, f"{ct.RECORD_FILE} is absent: python scripts/ws_controls.py freeze")
        return
    addendum = setup.get("addendum")
    grader.check("record", "seal", addendum is not None and record["addendum_seal"] == addendum["seal"]["sha256"]
                 and record["protocol_seal"] == setup["seal"],
                 f"{ct.RECORD_FILE} holds the seal {record['seal']['sha256'][:16]} over every other field, stands behind "
                 f"the seal {record['addendum_seal'][:16]} of the addendum and {record['protocol_seal'][:16]} of version 1, "
                 f"and was frozen by {record['frozen_by']} at {record['frozen_utc']}; the study has the hash that it holds")
    count = sum(1 for region in record["thresholds"].values() for condition in region.values() for _ in condition)
    grader.check("record", "content", count == setup["config"]["expect"]["thresholds"]
                 and record["mover"]["verdict"] == ct.VERDICTS[0],
                 f"the control of a mover {record['mover']['verdict']}; {count} thresholds of the matched detector, each "
                 f"of a map under a condition in a region, from {record['validation']['intervals']} validation lines; "
                 f"{len(record['tools'])} tools by hash")
    changed = [name for name, sha256 in sorted(record["tools"].items())
               if not (root / name).is_file() or cp.file_sha256(root / name) != sha256]
    if changed:
        grader.note("record", "changed since the freeze, which holds them by hash: " + ", ".join(changed))
    setup["record"] = record


def run_collection(setup, grader):
    record, found = tool.collected(places_of(setup))
    reading = found[tool.MOVER_FILE]["reading"]
    grader.check("collection", "mover", reading["verdict"] == ct.VERDICTS[0],
                 f"the control of a mover {reading['verdict']}: " + "; ".join(
                     f"{name}: " + ", ".join(f"{arm} {reading['members'][name][arm]['reported']} of "
                                             f"{reading['members'][name][arm]['intervals']}" for arm in ct.ARMS)
                     for name in ct.MEMBERS) + " decided intervals reported")
    for group, name in zip(ct.GROUPS, (tool.VALIDATION_FILE, tool.HELD_OUT_FILE)):
        lines = found[name]["lines"]
        grader.check("collection", group, bool(lines),
                     f"{len(lines)} decided {group} intervals read by the matched detector, every cell of every map "
                     "evaluated, " + ("by the hash that the freeze holds" if group == ct.GROUPS[0] else
                                      "behind the seal of the controls, once"))
    setup["found"] = found


def run_reduction(setup, grader):
    root, places = setup["root"], places_of(setup)
    metrics, findings = tool.reduce(places)
    texts = {tool.METRICS_FILE: tool.dump(metrics), tool.FINDINGS_FILE: tool.dump(findings),
             tool.NOTES_FILE: tool.notes_text(metrics, findings)}
    apart = [name for name, text in texts.items() if not (root / ct.REDUCTION_DIR / name).is_file()
             or (root / ct.REDUCTION_DIR / name).read_bytes() != text.encode("ascii")]
    grader.check("reduction", "same_bytes", not apart,
                 f"{ct.REDUCTION_DIR}/{tool.METRICS_FILE}, {tool.FINDINGS_FILE} and {tool.NOTES_FILE} of the tree are those "
                 "that a reduction of this host forms again, byte for byte" if not apart else
                 "the reduction of the tree is not the one that this host forms (" + ", ".join(apart) + "): python "
                 "scripts/ws_controls.py reduce, and commit it")
    for item in findings["comparisons"]:
        if item["primary"]:
            grader.note("reduction", f"{item['region']}, {item['condition']}, {item['quantity']}, {item['of']}: "
                        + tool.interval_text(item) + f" over {item['episodes']} entries, decision {item['decision']}")


CASES = {"tree": run_tree, "ready": run_ready, "record": run_record, "collection": run_collection,
         "reduction": run_reduction}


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
            tool.plan(root, say or print)
            (say or print)(f"{OUTPUT}: the plan resolves in the mode {config['mode']}: the cases "
                           f"{', '.join(MODES[config['mode']])}; nothing was launched or written")
            return 0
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
    setup = {"config": config, "out": out, "root": root, "places": places,
             "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}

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
        if "seal" not in setup or (case in ("collection", "reduction") and "record" not in setup):
            grader.check(case, "tree", False, "the records of the tree or the record of the controls did not validate: "
                                              "the case reads nothing")
        else:
            guarded(case)
    failed = grader.failed()
    passed = [case for case in cases if not grader.failed(case)]
    complete, ready = not failed, config["mode"] == "ready"
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name, "mode": config["mode"],
        "cases": len(cases), "cases_passed": len(passed), "cases_failed": len(cases) - len(passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: a check of the controls failed",
        "acceptance": "the quick check: it accepts nothing, and says what the step finds on this host" if ready
                      else "accepted: the controls frozen, collected and reduced",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "stated_and_no_condition": "every number of a control", "results": grader.results}
    grader.lines.append(f"{OUTPUT}: {len(passed)} of {len(cases)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name,
        "host": platform.node(), "utc": setup["utc"], "commit": base.tree_commit(root),
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": cp.file_sha256(args.config)},
        "launched": "nothing: no command of the SDK and no GPU client",
        "files": {path.name: cp.file_sha256(path) for path in files}})
    (say or print)("\n".join(grader.lines))
    (say or print)(f"{OUTPUT}: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
