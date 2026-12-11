#!/usr/bin/env python3
"""Implementation index I-08 integration driver: the released SRS chain as the baseline (selector srs_sdk_baseline).

A lean pass of Sprints 6.15 and 6.7 at both cells. The job of the step is run by
scripts/run_srs_baseline.py, outside the gate, and this driver has two modes:

  probe      (make check-i08) the smallest instance of the job, inside the run directory: a few
             training and validation entries of each cell from the kept job of I-07, through
             the SDK's own writer and command in isac-sdk, with runs of two sizes. Its records
             are checked as those of the job are, and the cost of the job is written from what
             it measured
  baseline   (make accept-i08) reads the directory that the job left: the proof of the
             environment, held against the environment as it is now; every record of each
             cell; the decisions of the frozen arm formed again from the results that the SDK
             wrote; the rows, the floors and the pairs against their checker; and the record of
             the step copied into the run

Cases: study (the declared study, the pin, the kept job it reads, the planned cells and rule 1),
job (the quick job, or the state of the job), environment (verify), records (each cell),
refusals (the seeded faults of the card, on the records of this run) and, in the mode probe,
cost.

Nothing is graded. The entries are validation entries, and a detection count of them describes
a build. What is a condition is what the code must do: an environment that is the pin, file for
file; a trace that the SDK reads back as it was written; an arm at_point that changed what it
lists and nothing else, frozen before any positive was read and before this project's chain
was fitted; decisions that are those of the results; rows that add up; a chain that holds its
floor or is blocked; and pairs that vary the chain alone. How many members an arm detected is
stated in NOTE lines and is no condition.

    python tests/integration/srs_sdk_baseline.py --config configs/integration/srs_sdk_baseline_check.json --plan
    python tests/integration/srs_sdk_baseline.py --config configs/integration/srs_sdk_baseline.json \\
        --output-dir results/runs/RUN/srs_sdk_baseline [--job results/runs/i08-baseline-HASH]

The driver starts no demonstration and reads no held-out entry.
"""

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import run_srs_baseline as tool  # noqa: E402

SELECTOR, INDEX = sb.SELECTOR, sb.INDEX
CONFIG_SCHEMA = "integration-config/srs_sdk_baseline/v1"
GRADE_SCHEMA = "integration-grade/v1"
MODES = ("probe", "baseline")
CASES = {"probe": ("study", "job", "environment", "records", "refusals", "cost"),
         "baseline": ("study", "job", "environment", "records", "refusals")}
NEEDS = {"job": ("study",), "environment": ("study", "job"), "records": ("study", "job"), "refusals": ("study", "job"),
         "cost": ("study", "job")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "study", "records", "expect"}
EXPECT_FIELDS = {"cells", "stated_cell", "sdk_commit", "interval_occasions", "interval_ms", "delay_bins",
                 "interval_negatives", "alerts_allowed", "window_negatives", "planned_cells"}


class ConfigError(ValueError):
    """The configuration of the driver is no configuration of this step."""


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def load_config(path):
    """The configuration of the step. A file with a base names another file and the fields it replaces."""
    path = Path(path)
    try:
        config = json.loads(path.read_text(encoding="ascii"))
        if isinstance(config, dict) and "base" in config:
            merged = json.loads((path.parent / config["base"]).read_text(encoding="ascii"))
            merged.update({key: value for key, value in config.items() if key != "base"})
            config = merged
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX or config["mode"] not in MODES:
        raise ConfigError(f"{path} is no {CONFIG_SCHEMA} object of the selector {SELECTOR}")
    expect = config["expect"]
    if not isinstance(expect, dict) or set(expect) != EXPECT_FIELDS or list(expect["cells"]) != list(sb.CELL_SHORT) \
            or set(expect["delay_bins"]) != set(sb.CELL_SHORT):
        raise ConfigError("expect names both cells, the pin of the SDK, the interval, the delay bins of the search "
                          "region at each cell, the validation negatives of an interval and of a window, the alerts "
                          "that the interval allows and the planned cells")
    return config


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        detail = tool.printable(detail, 1200)
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self.lines.append(f"NOTE  {INDEX} {case} {tool.printable(detail, 1200)}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]


def refused(action):
    """The message of the refusal that an action raises, or None where it raises none."""
    try:
        action()
    except (sb.BaselineError, dm.DomainError, ws.WorkshopError, tool.JobError, ValueError, KeyError) as error:
        return str(error)
    return None


def planned_cells(records):
    """The planned cells of the cell list that this step builds: {id: cell}."""
    lines = [json.loads(text) for text in (ROOT / records / ws.CELLS_FILE).read_text(encoding="ascii").splitlines()
             if text.strip()]
    return sb.planned_cells(lines)


# ---------------------------------------------------------------- study
def run_study(setup, grader):
    name, config = "study", setup["config"]
    probe = config["mode"] == "probe"
    plan, study, protocol = tool.resolve(ROOT / config["study"], probe=probe)
    setup.update(plan=plan, study=study, protocol=protocol)
    expect = config["expect"]
    grader.check(name, "declared", True,
                 f"the study {config['study']} {plan['study']['sha256'][:16]} declares the arms "
                 f"{', '.join(sb.ARMS)}, the changes {', '.join(study['arms']['at_point']['changes'])} of at_point and no "
                 f"other, {len(study['controls'])} controls that are arms of no pair, the time of arrival from "
                 f"{study['trace']['time_of_arrival']}, a floor of {study['floor']['value']} for this project's chain "
                 f"and {len(study['readings'])} readings of the card for the owner to confirm; plan {plan['sha256'][:16]}")
    got = {cell: (item["interval"]["occasions"], item["interval"]["duration_ms"], item["search_region"]["delay_bins"])
           for cell, item in plan["cells"].items()}
    wanted = {cell: (expect["interval_occasions"], expect["interval_ms"], expect["delay_bins"][cell])
              for cell in expect["cells"]}
    grader.check(name, "interval and search region", got == wanted and study["stated_cell"] == expect["stated_cell"],
                 "; ".join(f"{cell}: an interval of {item['interval']['occasions']} occasions, "
                           f"{item['interval']['duration_ms']:g} ms, and a search region of "
                           f"{item['search_region']['delay_bins']} delay bins of "
                           f"{item['search_region']['delay_resolution_ns']:.2f} ns, "
                           f"{item['search_region']['delay_ns'][0]:.1f} to {item['search_region']['delay_ns'][1]:.1f} ns, "
                           f"and {item['search_region']['doppler_hz'][0]:g} to {item['search_region']['doppler_hz'][1]:g} "
                           "Hz" for cell, item in plan["cells"].items())
                 + f": computed from the two profiles, the same for both arms of a pair; the pair that the paper states "
                   f"is that of {study['stated_cell']}" if got == wanted else
                 f"the plan resolves {got} and the configuration expects {wanted}")
    grader.check(name, "pin", plan["sdk"]["commit"] == expect["sdk_commit"],
                 f"ext/lock.json names {sb.SDK_NAME} at {plan['sdk']['commit']}, the commit that the step was built "
                 "against" if plan["sdk"]["commit"] == expect["sdk_commit"] else
                 f"ext/lock.json names {sb.SDK_NAME} at {plan['sdk']['commit'][:12]}, and the step was built against "
                 f"{expect['sdk_commit'][:12]}: a changed pin is read again before it is run")
    kept, directory, present = tool.source_of(study, setup.get("source_arg"))
    setup.update(source=directory, kept=kept)
    grader.check(name, "kept job", present,
                 f"{tool.shown(directory)} holds the complete job of {sb.SOURCE_INDEX} of the plan "
                 f"{study['job_of']['plan_sha256_16']}, run on the study {study['job_of']['study_sha256'][:16]}, which the "
                 f"tree still holds: this step reads what that job kept and replays nothing" if present else
                 f"the job of {sb.SOURCE_INDEX} of the plan {study['job_of']['plan_sha256_16']} is not in "
                 f"{tool.shown(directory)}")
    cells = planned_cells(config["records"])
    sets = {cell["cell_profile"]: cell["set"] for cell in cells.values()}
    chains = sorted({cell["run"]["axes"].get("chain") for cell in cells.values()})
    grader.check(name, "cell list", len(cells) == expect["planned_cells"]
                 and sets == {cell: item["set"] for cell, item in plan["cells"].items()}
                 and chains == sorted((sb.CHAIN_SDK, sb.CHAIN_PROJECT)),
                 f"the {len(cells)} planned cells of {sb.FAMILY} name {INDEX} on the sets of the study, an arm of "
                 f"{sb.CHAIN_SDK} or the chain of this project: {', '.join(sorted(cells))}. They are held-out cells; "
                 "this build forms their rows on validation entries" if len(cells) == expect["planned_cells"] else
                 f"the cell list names {INDEX} in {sorted(cells)}, and the step builds {expect['planned_cells']} cells")
    reason = refused(lambda: ws.check_read("held_out", protocol))
    reserve = refused(lambda: ws.check_read("reserve", protocol))
    grader.check(name, "rule 1", protocol["status"] != "draft" or (reason is not None and reserve is not None),
                 f"the protocol is a {protocol['status']}: the step reads training and validation entries, held_out is "
                 f"refused ({reason}) and reserve is refused" if reason and reserve else
                 "the protocol is frozen: this build still reads training and validation entries only")
    return not grader.failed(name)


# ---------------------------------------------------------------- job
def run_job(setup, grader):
    name, config, plan = "job", setup["config"], setup["plan"]
    if config["mode"] == "probe":
        job = setup["out"] / "job"
        lines = []
        try:
            status = tool.run(plan, setup["study"], job, setup.get("source_arg"), host_held=setup["host_held"],
                              say=lines.append)
            problem = None
        except tool.JobError as error:
            status, problem = 2, str(error)
        (setup["out"] / "job.log").write_text("\n".join(lines + ([f"JobError: {problem}"] if problem else [])) + "\n",
                                              encoding="ascii", errors="backslashreplace")
        setup["job"] = job
        return grader.check(name, "quick job", status == 0 and tool.complete(plan, job),
                            f"the quick job proved the environment and ran its {len(tool.STAGES)} stages at both cells on "
                            f"{plan['take']['training']} training and {plan['take']['validation']} validation entries of "
                            f"the kept job, with runs of {plan['sizes']} members, and wrote its record (job.log)"
                            if status == 0 else f"the quick job did not finish: {problem or 'stages remain'} (job.log)")
    job = Path(setup["job_arg"]) if setup["job_arg"] else tool.default_job(plan)
    setup["job"] = job
    if not tool.complete(plan, job):
        found = tool.state(plan, job)
        open_ = [f"{cell} {stage}" for cell, stages in found.items() for stage, record in stages.items() if not record]
        return grader.check(name, "job", False,
                            f"the job of the plan {plan['sha256'][:16]} is not complete in {tool.shown(job)}"
                            + (f": open are {', '.join(open_) or 'the record of the step'}" if job.is_dir()
                               else ": the directory does not exist")
                            + ". Run it, outside the gate, with the cost that the quick check wrote: python "
                              "scripts/run_srs_baseline.py run --cost results/runs/<i08-check run>/srs_sdk_baseline/cost.json")
    known = tool.read_json(job / "job.json")
    same = known["plan"]["sha256"] == plan["sha256"]
    return grader.check(name, "job", same,
                        f"{tool.shown(job)} holds the complete job of the plan {plan['sha256'][:16]}, created "
                        f"{known['created_utc']} on {known['host']} at commit {str(known.get('commit'))[:12]}: the proof of "
                        f"the environment, {len(tool.STAGES)} stages for each cell and the record of the step" if same else
                        f"{tool.shown(job)} holds the job of another plan than the tree resolves")


# ---------------------------------------------------------------- environment
def run_environment(setup, grader):
    name, job, study, plan = "environment", setup["job"], setup["study"], setup["plan"]
    record = tool.read_json(job / tool.VERIFY_FILE)
    setup["verify"] = record
    problem = refused(lambda: sb.check_verify(record, plan["sdk"]["commit"]))
    files, export, tests = record["files"], record["export"], record["tests"]
    grader.check(name, "verify", problem is None,
                 f"the pin verified ({record['pins']['line']}); {files['compared']} files that the environment imports as "
                 f"aerial_isac and {export['compared']} files of the export were compared with the pin "
                 f"{record['sdk']['commit'][:12]} by SHA-256 and {len(files['differing']) + len(export['differing'])} "
                 f"differ, {len(files['missing']) + len(export['missing'])} are missing and "
                 f"{len(files['extra']) + len(export['extra'])} are extra; the SDK's own tests: {tests['passed']} passed, "
                 f"{tests['failed']} failed, {tests['skipped']} skipped, of which {len(tests['declared_to_fail'])} were "
                 "declared to fail" if problem is None else problem)
    pinned = record["requirements"]
    grader.check(name, "versions", not pinned["differing"] and not record["environment"]["imports_this_project"],
                 "the environment holds the versions that the SDK's requirements file pins: "
                 + ", ".join(f"{key} {value}" for key, value in sorted(pinned["installed"].items()))
                 + "; it is an environment of its own and does not import the package of this project"
                 if not pinned["differing"] else f"{pinned['differing'][0]}")
    now = tool.probe(tool.Sdk(study), setup["out"] / "probe.log")
    same = sb.sha256_of(tool.installed_files(now)) == files["sha256"]
    grader.check(name, "unchanged", same,
                 "the files that the environment imports now are those that the job verified: one digest over "
                 f"{files['compared']} files, {files['sha256'][:16]}" if same else
                 "the environment imports other files now than the job verified")
    torch = record["environment"]["torch"]
    grader.note(name, f"the runtime of the baseline: {sb.SDK_NAME} {record['sdk']['version']}, torch {torch.get('version')}, "
                      f"CUDA {torch.get('cuda')} "
                      + (f"on {torch.get('device')}" if torch.get("cuda_available") else "with no device visible")
                      + f", Python {record['environment']['python']}; the study runs the SDK on "
                        f"{study['run']['device']}")
    return not grader.failed(name)


# ---------------------------------------------------------------- records
def recount(cell, arm):
    """The decisions of an arm formed again from the results that the SDK wrote: (lines compared, lines that differ)."""
    again = []
    for case in tool.CASES:
        run = tool.read_json(tool.located(arm["runs"][case]["results"]["file"]).parents[1] / "run.json")
        if tool.digest(tool.located(run["results"]["file"])) != arm["runs"][case]["results"]["sha256"]:
            raise tool.JobError(f"{run['results']['file']} is not the file that the record of the arm binds")
        again += tool.decisions_of(cell, run, case)
    kept = [json.loads(text) for text in (cell.directory / arm["decisions"]["file"]).read_text(encoding="ascii").splitlines()]
    return len(kept), sum(first != second for first, second in zip(kept, again)) + abs(len(kept) - len(again)), again


def run_records(setup, grader):
    plan, study, job, config = setup["plan"], setup["study"], setup["job"], setup["config"]
    expect, probe = config["expect"], config["mode"] == "probe"
    search = study["arms"]["at_point"]["search"]
    for name in plan["cells"]:
        case = "records"
        out = job / name
        export, trace, shipped, point, found, timing, chain, rows = (tool.read_json(out / tool.RECORDS[stage])
                                                                     for stage in tool.STAGES)
        cell = tool.Cell(plan, study, name, job, setup["source"], lambda text: None)
        control = export["control"]
        grader.check(case, f"{name} read as written", control["o2_differ"] == 0 and control["occasions"] > 0,
                     f"the least squares formed again from the stored grid of {control['occasions']} occasions differs "
                     f"from the one that the job of {sb.SOURCE_INDEX} kept on {control['o2_differ']} of "
                     f"{control['o2_elements']} elements; {len(export['parts'])} parts of that job were read with every "
                     "hash computed again")
        traces = trace["traces"]
        whole = all(traces[key]["records"] == export["cases"][key]["records"]
                    and traces[key]["round_trip"]["largest_error_over_the_rounding_of_half_precision"] <= 1.0
                    for key in tool.CASES)
        grader.check(case, f"{name} trace", whole,
                     "; ".join(f"{key}: {traces[key]['records']} records of {traces[key]['members']} members written by "
                               f"the SDK's writer, {traces[key]['round_trip']['records']} read back by its reader within "
                               f"{traces[key]['round_trip']['largest_error_over_the_rounding_of_half_precision']:.3f} of "
                               f"the rounding of half precision, root mean square {traces[key]['rms_on_the_comb']:.3f}"
                               for key in tool.CASES)
                     + f"; the time of arrival of a record is that of {export['time_of_arrival']['source']}")
        spans = {key: export["cases"][key].get("toa_span_within_an_interval_ns") for key in tool.CASES}
        if all(spans.values()):
            cell_ns = plan["cells"][name]["search_region"]["delay_resolution_ns"]
            grader.note(case, f"{name}: within one interval the time of arrival of a record moves by "
                        + " and ".join(f"{spans[key]['median']:.3g} ns in the median and {spans[key]['max']:.3g} ns at "
                                       f"most ({key})" for key in tool.CASES)
                        + f", against a delay cell of {cell_ns:.2f} ns: what the SDK's correction per record removes "
                          "from each record, and so puts into slow time where the channel itself did not move. The "
                          "controls with another correction stand beside the arm")
        grader.check(case, f"{name} as_shipped", shipped["state"] in sb.STATES
                     and (shipped["state"] == "decided" or bool(shipped["reason"])),
                     f"the command of the SDK's walkthrough was run as it is, {' '.join(shipped['flags'])}: "
                     + ("it decided on the members" if shipped["state"] == "decided" else
                        f"a blocked cell with the reason that the run showed: {shipped['reason']}"))
        hashed = point["sha256"] == sb.sha256_of({key: value for key, value in point.items() if key != "sha256"})
        listed = refused(lambda: sb.check_changed(sb.changed_settings(shipped["flags"], point["flags"]), point["listed"]))
        config_ok = refused(lambda: sb.config_changes(shipped["configuration"], point["configuration"], point["listed"]))
        same_file = point["detection_file"]["sha256"] == shipped["detection_file"]["sha256"] \
            == tool.read_json(job / tool.VERIFY_FILE)["environment"]["detection_file"]["sha256"]
        rule = point["operating_point"]
        grader.check(case, f"{name} at_point", hashed and listed is None and config_ok is None and same_file
                     and point["read_before_the_freeze"]["target_present"] is False
                     and point["search"]["runs"] <= 2 + point["search"]["declared"]["bisections"]
                     and point["search"]["declared"]["bisections"] == (study["probe"]["bisections"] if probe
                                                                       else search["bisections"])
                     and (point["state"] == "blocked" or rule["alerts"] <= rule["allowed"]),
                     f"frozen {point['frozen_utc']} as {point['sha256'][:16]}; it changes "
                     + ", ".join(f"{item['setting']} from {item['as_shipped']} to {item['at_point']}"
                                 for item in point["changed"])
                     + f" and no other setting, in the command line and in the configuration that the SDK prints, with "
                       f"the shipped detection file {point['detection_file']['sha256'][:16]}; the search ran "
                       f"{point['search']['runs']} times on {rule['negatives']} validation negatives and on no positive; "
                     + (f"at cfar.pfa {rule['pfa']} {rule['alerts']} alert where {rule['allowed']} are allowed"
                        if point["state"] == "decided" else f"blocked: {point['reason']}")
                     if hashed and listed is None and config_ok is None and same_file else
                     (listed or config_ok or ("the record does not have the hash it names" if not hashed else
                                              "the detection file is not the shipped one")))
        heads = chain["heads"]
        if not probe:
            windows = [head["threshold"]["negatives"] for head in heads if head["role"] != sb.FAMILY]
            grader.check(case, f"{name} operating point", (rule["negatives"], rule["allowed"]) ==
                         (expect["interval_negatives"], expect["alerts_allowed"])
                         and all(count == expect["window_negatives"] for count in windows),
                         f"the interval has {rule['negatives']} validation negatives, which allow {rule['allowed']} alerts: "
                         f"the target they resolve, and no row beside one at {ws.FALSE_ALARM_TARGET}; the window of the "
                         f"cell srs of F3 has {', '.join(str(count) for count in windows)}, of which the gate expects "
                         f"{expect['window_negatives']}")
        ordered = chain["baseline_record_sha256"] == point["sha256"] and all(
            head["frozen_utc"] >= point["frozen_utc"] and point["sha256"][:16] in head["id"] for head in heads)
        grader.check(case, f"{name} order", ordered and found["baseline_record_sha256"] == point["sha256"],
                     f"the {len(heads)} artifacts of this project's chain were frozen at or after {point['frozen_utc']}, "
                     f"the freeze of at_point, and each names its record {point['sha256'][:16]}: "
                     + ", ".join(f"{head['id']} at {head['frozen_utc']}" for head in heads) if ordered else
                     "an artifact of this project's chain was frozen before the arm at_point, or names another record")
        if "at_point" in found["arms"]:
            arm = found["arms"]["at_point"]
            try:
                lines, differ, again = recount(cell, arm)
                counted = sb.counts_of(again) == arm["detection"]
                grader.check(case, f"{name} decisions", differ == 0 and counted,
                             f"the {lines} decisions of at_point were formed again from the results documents that the SDK "
                             f"wrote, held by their hashes: {differ} differ, and their counts are "
                             + ("those of the record" if counted else "NOT those of the record"))
            except (tool.JobError, OSError, ValueError, KeyError) as error:
                grader.check(case, f"{name} decisions", False, f"the decisions of at_point were not formed again: {error}")
        problems = [text for text in (refused(lambda row=row: sb.check_row(row)) for row in rows["rows"]) if text]
        by_id = {row["id"]: row for row in rows["rows"]}
        for head in heads:
            row = by_id[sb.row_id(name, sb.CHAIN_PROJECT, role=head["role"])]
            scores = tool.read_json(out / head["scores"]["file"])
            if row["state"] == "decided" and tool.tally_of(scores["logits"], scores["labels"], head["threshold"]["logit"],
                                                           head["expected"]) != row["detection"]:
                problems.append(f"the row {row['id']} does not hold the counts of its scores")
        pairs = [refused(lambda pair=pair: sb.check_pair(by_id[pair["first"]], by_id[pair["second"]])) for pair in rows["pairs"]]
        problems += [text for text in pairs if text]
        blocked = [row for row in rows["rows"] if row["state"] == "blocked"]
        grader.check(case, f"{name} rows", not problems,
                     f"{len(rows['rows'])} rows hold their fields and add up to their denominators, the rows of this "
                     f"project's chain hold the counts of their scores at the frozen threshold, {len(rows['pairs'])} "
                     f"pair(s) of {sb.FAMILY} vary the chain alone, and {len(blocked)} row(s) are blocked with a reason"
                     if not problems else problems[0])
        under = [tag for tag, floor in rows["floors"].items() if not floor["holds"]
                 and by_id[sb.row_id(name, sb.CHAIN_PROJECT, role=next(h["role"] for h in heads if h["window"] == tag))]
                 ["state"] != "blocked"]
        grader.check(case, f"{name} floor", not under,
                     "; ".join(f"{tag}: the area under the curve of this project's chain on the validation entries is "
                               f"{'none' if floor['value'] is None else format(floor['value'], '.3f')}, "
                               + ("at or above" if floor["holds"] else "UNDER") + f" the floor {floor['floor']}"
                               + ("" if floor["holds"] else ": its row is blocked and forms no pair")
                               for tag, floor in rows["floors"].items()) if not under else
                     f"the window {under[0]} is under its floor and its row is not blocked")
        per = timing["time_per_interval"]
        grader.check(case, f"{name} time of an interval", per["seconds"] > 0 and bool(per["runtime"]),
                     f"{1e3 * per['seconds']:.2f} ms per interval, "
                     + ("the median that the SDK's own real-time replay states" if per["source"] == "sdk_reported" else
                        "from the wall time of its runs, since the real-time replay gave no line")
                     + f"; runtime: {per['runtime']}. Recorded beside no latency of this project")
        for row in rows["rows"]:
            if row["state"] == "decided":
                present, absent = row["detection"]["target_present"], row["detection"]["target_absent"]
                grader.note(case, f"{name} {row['id']} ({row['role']}): {present['detected']} of {present['eligible']} "
                                  f"target-present members or windows detected and {absent['alerts']} of "
                                  f"{absent['eligible']} target-absent ones alert, {present['skipped'] + absent['skipped']} "
                                  "skipped; counts of validation entries, which grade nothing")
            else:
                grader.note(case, f"{name} {row['id']} ({row['role']}) is blocked: {row['reason']}")
        for pair in rows["pairs"]:
            grader.note(case, f"{name} pair {pair['first']} and {pair['second']}: on the target-present members both "
                              f"detect {pair['table']['target_present']['both']}, the first alone "
                              f"{pair['table']['target_present']['first_only']}, the second alone "
                              f"{pair['table']['target_present']['second_only']}, neither "
                              f"{pair['table']['target_present']['neither']}; no statistic, and nothing is ranked")
        cell.close()
    record = tool.read_json(job / tool.RECORD_FILE)
    problem = refused(lambda: sb.check_record(record))
    stated = record["stated_comparison"]
    grader.check("records", "record", problem is None and record["plan_sha256"] == plan["sha256"],
                 f"{tool.RECORD_FILE} holds the commit {record['sdk']['commit'][:12]} with the result of verify, both arms at "
                 f"both cells with their denominators and skipped intervals, the frozen configuration of at_point with "
                 f"every setting that differs from the shipped one, and the time of an interval with its runtime; the "
                 f"pair that the paper states is that of {stated['cell']}, {stated['pairs']}, and "
                 f"{', '.join(stated['beside_it_and_never_pooled'])} is collected beside it and never pooled"
                 if problem is None else problem)
    for name in (tool.RECORD_FILE, tool.REGISTRY_FILE, tool.VERIFY_FILE):
        shutil.copyfile(job / name, setup["out"] / name)
    return not grader.failed("records")


# ---------------------------------------------------------------- refusals
def run_refusals(setup, grader):
    name, job = "refusals", setup["job"]
    verify = tool.read_json(job / tool.VERIFY_FILE)
    cell_name = setup["study"]["stated_cell"]
    rows, point = (tool.read_json(job / cell_name / tool.RECORDS[stage]) for stage in ("rows", "point"))
    by_id = {row["id"]: row for row in rows["rows"]}
    project = by_id[sb.row_id(cell_name, sb.CHAIN_PROJECT)]
    seeded = []
    changed = copy.deepcopy(verify)
    changed["files"]["differing"] = ["src/aerial_isac/pipeline/detection.py"]
    seeded.append(("an installed file that differs from the pin by one byte",
                   refused(lambda: sb.check_verify(changed, verify["sdk"]["commit"]))))
    seeded.append(("a changed setting that at_point does not list",
                   refused(lambda: sb.check_changed(sb.changed_settings(
                       setup["study"]["arms"]["as_shipped"]["flags"], point["flags"] + ["--guard-width", "4", "3"]),
                       point["listed"]))))
    base = copy.deepcopy(by_id.get(sb.row_id(cell_name, sb.CHAIN_SDK, "at_point")))
    if base is not None and base["state"] == "decided" and project["state"] == "decided":
        for what, change in (("a pairing whose arms differ in interval",
                              lambda row: row["interval"].update(occasions=4 * row["interval"]["occasions"])),
                             ("a pairing whose arms differ in search region",
                              lambda row: row["search_region"].update(delay_ns=[0.0, 1.0])),
                             ("a chain that names another record of the baseline",
                              lambda row: row.update(baseline_record_sha256="0" * 64))):
            other = copy.deepcopy(base)
            change(other)
            seeded.append((what, refused(lambda other=other: sb.check_pair(other, project))))
    else:
        grader.note(name, f"{cell_name}: an arm of the pair is blocked, so the faults of a pair were not seeded on its "
                          "rows; the unit module of the step seeds them on fixtures")
    for what, reason in seeded:
        grader.check(name, what, reason is not None, f"refused: {reason}" if reason else "NOT refused")
    return not grader.failed(name)


# ---------------------------------------------------------------- cost
def run_cost(setup, grader):
    name, out = "cost", setup["out"]
    whole, study, _ = tool.resolve(ROOT / setup["config"]["study"], probe=False)
    cost = tool.cost_of(setup["plan"], setup["job"], whole, study, setup["source"])
    write_json(out / "cost.json", cost)
    grader.check(name, "written", cost["hours"] > 0 and cost["bytes"] > 0,
                 f"cost.json: the job of the plan {whole['sha256'][:16]} is estimated at {60 * cost['hours']:.1f} min and "
                 f"{cost['bytes'] / 1e9:.2f} GB on {cost['host']}, as one process: " + "; ".join(
                     f"{cell}: at most {item['runs_of_the_sdk_at_most']} runs of the SDK on "
                     f"{item['entries'][whole['group']]} members, {item['measured']['seconds_per_run']:.1f} s for a run "
                     f"and {1e3 * item['measured']['seconds_per_interval']:.1f} ms for an interval "
                     f"({item['measured']['fit']}), {60 * item['hours']:.1f} min" for cell, item in cost["cells"].items())
                 + f"; the SDK's own tests once, {cost['tests_seconds']:.0f} s. An estimate, measured by the quick job of "
                   "this run, and no expectation of the gate")
    grader.note(name, ("the cost lies above the bound of the study: review it and start the job with --approved-by NAME; "
                       if cost["needs_approval"] else "the cost lies below the bound of the study and needs no approval; ")
                + "commit the step and run the job outside the gate: python scripts/run_srs_baseline.py run --cost "
                  "<this run>/srs_sdk_baseline/cost.json; then make accept-i08")
    return not grader.failed(name)


def plan_only(config, args):
    probe = config["mode"] == "probe"
    plan, study, _ = tool.resolve(ROOT / config["study"], probe=probe)
    job = Path(args.job) if args.job else tool.default_job(plan)
    missing = tool.describe(plan, study, job if not probe else Path("<the run directory>/job"), args.source)
    cells = planned_cells(config["records"])
    print(f"  cell list: {len(cells)} planned cells of {sb.FAMILY} name {INDEX}: {', '.join(sorted(cells))}")
    if not probe:
        print("  job: " + ("complete" if tool.complete(plan, job) else "not complete on this host"))
    if len(cells) != config["expect"]["planned_cells"]:
        raise ConfigError(f"the cell list does not name {INDEX} in {config['expect']['planned_cells']} cells of {sb.FAMILY}")
    print(f"srs_sdk_baseline: the plan resolves in the mode {config['mode']}; "
          + ("this host lacks " + " and ".join(missing) if missing else "this host holds what the job reads")
          + "; nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--job", type=Path, help="mode baseline: the directory of the job (default: that of its plan)")
    parser.add_argument("--source", type=Path, help="the directory of the job of I-07 (default: the one its plan names)")
    parser.add_argument("--host-free", action="store_true",
                        help="mode probe outside a gate: take the host by rule G5 here instead of expecting it held")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan_only(config, args)
    except (ConfigError, tool.JobError, sb.BaselineError, dm.DomainError, ws.WorkshopError, ValueError, OSError) as error:
        parser.exit(2, f"srs_sdk_baseline: {error}\n")
    if args.output_dir is None:
        parser.exit(2, "srs_sdk_baseline: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"srs_sdk_baseline: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, mode = Grader(), config["mode"]
    names = CASES[mode]
    setup = {"config": config, "out": out, "job_arg": args.job, "source_arg": args.source, "host_held": not args.host_free}
    runners = {"study": run_study, "job": run_job, "environment": run_environment, "records": run_records,
               "refusals": run_refusals, "cost": run_cost}
    ran = {}
    for case in names:
        before = len(grader.results)
        lacking = [other for other in NEEDS.get(case, ()) if not ran.get(other)]
        if lacking:
            grader.check(case, "blocked", False, f"the case {lacking[0]} did not pass: the case was not run")
            ran[case] = False
            continue
        try:
            passed = runners[case](setup, grader)
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
            passed = False
        if len(grader.results) == before:
            grader.check(case, "driver", False, "the case produced no check")
        ran[case] = bool(passed)
    failed = grader.failed()
    cases_passed = [case for case in names if not grader.failed(case)]
    complete = not failed
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "mode": mode, "run_id": out.parent.name,
        "cases": len(names), "cases_passed": len(cases_passed), "cases_failed": len(names) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: the job of this host is not complete or a record is refused",
        "acceptance": f"build accepted: the rows of {sb.FAMILY} are formed at both cells on validation entries; nothing "
                      "is graded" if mode == "baseline" else
                      "no acceptance: the quick job closes the step's check, and the job itself runs outside the gate",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "job": tool.shown(setup["job"]) if setup.get("job") else None,
        "plan_sha256": setup["plan"]["sha256"] if setup.get("plan") else None, "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(names)} cases passed, "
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
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "mode": mode,
        "run_id": out.parent.name, "host": platform.node(),
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": tool.digest(args.config)},
        "launched": "the quick job: the SDK's own tests, writer and command in isac-sdk" if mode == "probe"
                    else "one process of isac-sdk that names the files it imports; the records of the job were read",
        "files": {path.name: tool.digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"srs_sdk_baseline: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
