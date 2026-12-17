#!/usr/bin/env python3
"""Implementation index I-19 integration driver: the learned suppressor of the released SRS chain (selector srs_suppressor).

A step of the review addendum of the workshop paper (docs/dev/DEVELOPMENT_PEER_REVIEW.md), family
F15. The job of the step is run by scripts/run_srs_suppressor.py, outside the gate, and this
driver has two modes:

  probe        (make check-i19) the smallest instance of the job, inside the run directory: a
               probe of the set, traced here, its occasions by the stage of I-07, and the SDK's
               own writer and command in isac-sdk on runs of two sizes. Its records are checked
               as those of the job are, and the budget of the set and the cost of the job are
               written from what it measured
  suppressor   (make accept-i19) reads the directory that the job left: the set by its manifest
               with the approval of its plan; the proof of the environment, held against the
               environment as it is now; every record of the job; the settings of every run
               held to what the study lists, again; the decisions of every arm, condition and
               point formed again from the results that the SDK wrote; the rows, the pairs and
               the floor against their checker; and the record of the step copied into the run

Cases: study (the declared study, the cell, the set, the cadence, the planned cells and rule 1),
preflight (the record released-checkpoint/v1 and the cell held to it), job (the quick job, or the
state of the job), environment (verify), records, refusals (the seeded faults of the card, on
the records of this run) and, in the mode probe, cost.

Nothing is graded. The entries are validation entries, and a detection count of them describes
a build. What is a condition is what the code must do: an environment that is the pin, file for
file; a checkpoint with the hash that the pinned source names; a trace in which no link holds
two members; arms that differ in the suppressor and in nothing that the study does not list;
points that were frozen on the negatives before a positive was read; decisions that are those
of the results; rows that add up; and pairs that vary the suppressor alone. How many intervals
an arm detected, the values of cfar.pfa and the times are stated in NOTE lines and are no
condition.

    python tests/integration/srs_suppressor.py --config configs/integration/srs_suppressor_check.json --plan
    python tests/integration/srs_suppressor.py --config configs/integration/srs_suppressor.json \\
        --output-dir results/runs/RUN/srs_suppressor [--job results/runs/i19-suppressor-HASH]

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
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import research_sets  # noqa: E402
import run_srs_suppressor as tool  # noqa: E402

SELECTOR, INDEX = sp.SELECTOR, sp.INDEX
CONFIG_SCHEMA = "integration-config/srs_suppressor/v1"
GRADE_SCHEMA = "integration-grade/v1"
MODES = ("probe", "suppressor")
CASES = {"probe": ("study", "preflight", "job", "environment", "records", "refusals", "cost"),
         "suppressor": ("study", "preflight", "job", "environment", "records", "refusals")}
NEEDS = {"preflight": ("study",), "job": ("study", "preflight"), "environment": ("study", "job"),
         "records": ("study", "job"), "refusals": ("study", "job"), "cost": ("study", "job")}
CONFIG_FIELDS = {"schema", "selector", "index", "mode", "study", "records", "expect"}
EXPECT_FIELDS = {"cell", "sdk_commit", "weights_sha256", "carrier_hz", "slot_rate_hz", "set", "entry_occasions",
                 "interval_occasions", "step_occasions", "intervals", "decided", "delay_bins", "doppler_bound_hz",
                 "validation_negatives", "alerts_allowed", "planned_cells"}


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
    if not isinstance(expect, dict) or set(expect) != EXPECT_FIELDS or expect["cell"] in ws.AXES["cell"]:
        raise ConfigError("expect names the cell of the addendum, the pin of the SDK, the hash of the weights, the carrier, "
                          "the slot rate, the set, the cadence, the search region, the rule and the planned cells")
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
    except (sp.SuppressorError, sb.BaselineError, dm.DomainError, ws.WorkshopError, tool.JobError,
            research_sets.ResearchError, ValueError, KeyError) as error:
        return str(error)
    return None


def gate_commit():
    """The commit that this run of the driver stands at, or None where the tree is no checkout."""
    if not (ROOT / ".git").exists():
        return None
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False,
                              timeout=20).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def note_commit(grader, name, what, known):
    """Say where a job did not run at the commit of the gate, or on a tree that was not committed (rule 27)."""
    commit = gate_commit()
    if commit is not None and known.get("commit") != commit:
        grader.note(name, f"{what} was created at the commit {str(known.get('commit'))[:7]} and the gate runs at "
                          f"{commit[:7]}: what the gate forms again is formed at its own commit, and whether the two "
                          "differ by the delivered patch alone is one comparison outside the gate (rule 27)")
    if known.get("tree_committed") is False:
        changes = known.get("tree_changes") or []
        grader.note(name, f"{what} started on a tree that held changes or files that are in no commit"
                    + (": " + "; ".join(changes[:6]) + (f" and {len(changes) - 6} more" if len(changes) > 6 else "")
                       if changes else "")
                    + f". What ran is the tree of the commit {str(known.get('commit'))[:7]} with them (rule 27)")


def said_counts(detection):
    present, absent = detection["target_present"], detection["target_absent"]
    return (f"{present['detected']} of {present['eligible']} decided target-present intervals detected "
            f"({present['skipped']} skipped), {absent['alerts']} of {absent['eligible']} target-absent ones alert "
            f"({absent['skipped']} skipped)")


# ---------------------------------------------------------------- study
def run_study(setup, grader):
    from ocudu_cuda_isac.episodes import cell as cells

    name, config, expect = "study", setup["config"], setup["config"]["expect"]
    probe = config["mode"] == "probe"
    plan, study, protocol = tool.resolve(ROOT / config["study"], probe=probe)
    whole = plan if not probe else tool.resolve(ROOT / config["study"], probe=False)[0]
    setup.update(plan=plan, study=study, protocol=protocol, whole=whole)
    grader.check(name, "declared", plan["protocol"] == {"protocol": "W", "version": 1} and "status" not in plan["protocol"],
                 f"the study {config['study']} {plan['study']['sha256'][:16]} declares the arms {', '.join(study['arms'])}, "
                 f"the conditions {', '.join(study['conditions'])} with the pair of record under {study['pair_of_record']}, "
                 f"the points {', '.join(study['points'])}, {len(study['controls'])} control(s) that are arms of no pair and "
                 f"{len(study['readings'])} readings of its card; it stands behind protocol {plan['protocol']['protocol']} "
                 f"version {plan['protocol']['version']} and holds no status of it; plan {plan['sha256'][:16]}, binding "
                 f"{tool.binding_of(plan)[:16]}")
    facts = plan["cell"]["facts"]
    same = facts["cell"] == expect["cell"] and facts["carrier_hz"] == expect["carrier_hz"] \
        and facts["slot_rate_hz"] == expect["slot_rate_hz"] and plan["sdk"]["commit"] == expect["sdk_commit"]
    grader.check(name, "cell", same and tuple(cells.CELLS) == tuple(ws.AXES["cell"])
                 and expect["cell"] in cells.ADDENDUM_CELLS and expect["cell"] not in cells.CELLS,
                 f"{facts['cell']} {plan['cell']['profile_sha256'][:16]}: {facts['carrier_hz'] / 1e9:.5f} GHz, "
                 f"{facts['scs_hz'] / 1e3:g} kHz, {facts['slot_rate_hz']:g} occasions a second, SRS configuration "
                 f"{facts['configuration_index']} on comb {facts['comb_size']}, {facts['antennas']} antennas, at the pin "
                 f"{plan['sdk']['commit'][:12]}; it is a cell of the addendum, registered beside the axis, and the axis "
                 f"cell holds {', '.join(cells.CELLS)} as the sealed module does")
    cadence, region = whole["cadence"], whole["search_region"]
    got = (cadence["occasions"], cadence["interval_occasions"], cadence["step_occasions"], cadence["intervals"],
           cadence["decided"], region["delay_bins"], region["doppler_hz"][1])
    wanted = (expect["entry_occasions"], expect["interval_occasions"], expect["step_occasions"], expect["intervals"],
              expect["decided"], expect["delay_bins"], expect["doppler_bound_hz"])
    grader.check(name, "cadence and search region", got == wanted,
                 f"an entry of {cadence['occasions']} occasions holds {cadence['intervals']} intervals of "
                 f"{cadence['interval_occasions']}, one every {cadence['step_occasions']}, of which the last "
                 f"{cadence['decided']} are decided on; the search region is {region['delay_bins']} delay bins of "
                 f"{region['delay_resolution_ns']:.2f} ns and {region['doppler_hz'][0]:g} to {region['doppler_hz'][1]:g} Hz, "
                 f"computed from the profile; expected {wanted}")
    set_config = tool.tool_config(study)
    sets = research_sets.load_sets(set_config)
    budget = research_sets.make_budget(set_config, sets)
    row = budget["sets"][0]
    wanted = expect["set"]
    same = (row["set_id"], budget["total"]["episodes"], row["opportunities"], row["episodes"]["validation"],
            row["episodes"]["held_out"]) == (wanted["id"], wanted["pairs"], wanted["opportunities"],
                                              wanted["validation_entries"], wanted["held_out_entries"]) \
        and budget["total"]["within_bytes"]
    setup.update(set_config=set_config, sets=sets)
    grader.check(name, "set", same,
                 f"{row['set_id']}: {budget['total']['episodes']} pairs, {row['opportunities']} opportunities, "
                 f"{budget['total']['bytes'] / 1e9:.2f} GB within the bound of {budget['bound']['bytes'] / 1e9:g} GB; "
                 f"{row['episodes']['validation']} validation and {row['episodes']['held_out']} held-out entries; plan of "
                 f"the set {budget['plan_sha256'][:16]}, by the tool of I-03 on {study['set']['tool_config']}")
    lines = sp.cell_lines(study)
    problems = [refused(lambda line=line: sp.check_cell_line(line, study)) for line in lines]
    sealed = [refused(lambda line=line: ws.check_cell(line, ws.families_of(protocol))) for line in lines]
    grader.check(name, "planned cells", len(lines) == expect["planned_cells"] and not any(problems) and all(sealed),
                 f"{len(lines)} planned cells of {sp.FAMILY}, one for each arm, condition and point, pass the checker of "
                 f"this step under the label {sp.LABEL}; the sealed checker of a cell refuses each, since the axis cell "
                 "holds two entries and the protocol fourteen families, so they are lines of the addendum and are set "
                 f"into its lists by I-20: {', '.join(line['id'] for line in lines)}"
                 if not any(problems) else f"{next(item for item in problems if item)}")
    reason = refused(lambda: sp.check_group("held_out", tool.addendum_record()))
    grader.check(name, "rule 1", plan["group"] == sp.BUILD_GROUP and (reason is not None or tool.addendum_record() is not None),
                 f"the job reads the {plan['group']} entries; the group held_out is refused: {reason}" if reason else
                 "the job reads the validation entries; the record of the addendum is frozen on this tree")
    return not grader.failed(name)


# ---------------------------------------------------------------- preflight
def run_preflight(setup, grader):
    from ocudu_cuda_isac.episodes import cell as cells

    name, study, plan, expect = "preflight", setup["study"], setup["plan"], setup["config"]["expect"]
    try:
        record, weights = tool.read_checkpoint(study, plan["sdk"]["commit"])
    except (tool.JobError, sp.SuppressorError) as error:
        return grader.check(name, "record", False, f"{error}")
    setup["checkpoint"] = record
    held = record["weights"]
    grader.check(name, "record", held["sha256"] == expect["weights_sha256"],
                 f"{study['checkpoint']['record']} {record['sha256'][:16]}: {held['repository']} at {held['revision']}, "
                 f"{held['file']}, {held['bytes']} bytes; the file {tool.shown(weights)} has the SHA-256 "
                 f"{held['sha256'][:16]}, which is the one that the pinned source names and the one that this "
                 "configuration expects; in early access" if held["sha256"] == expect["weights_sha256"] else
                 f"the weights have the SHA-256 {held['sha256'][:16]}, and the configuration expects "
                 f"{expect['weights_sha256'][:16]}")
    profile = cells.load(plan["cell"]["name"])
    refusals = sp.cell_refusals(profile, record)
    trained = record["trained_chain"]
    grader.check(name, "cell", not refusals,
                 f"the cell {plan['cell']['name']} is the one that the checkpoint states of its trained chain: "
                 f"{float(trained['carrier_freq_hz']) / 1e9:.5f} GHz, {float(trained['slot_rate_hz']):g} occasions a second, "
                 f"intervals of {trained['window_size']}, SRS configuration {trained['srs_config_idx']} on comb "
                 f"{trained['srs_comb_size']}, {trained['n_ant']} antennas" if not refusals else "; ".join(refusals))
    answers = record["answer"]
    ran = all(answers[key]["status"] == 0 and answers[key]["stage"] == "ran" for key in ("as_written", "rx_drift"))
    grader.check(name, "answer", ran,
                 "; ".join(f"{key}: stage {item.get('stage')}, {item.get('intervals')} intervals, "
                           f"{item.get('observations')} observations" for key, item in answers.items())
                 + ": the stage of the checkpoint ran on a synthetic trace of the cell by the writer of this step, as "
                   "written and under the impairments of the file of the pin")
    others = {cell: sp.cell_refusals(cells.load(cell), record) for cell in ws.AXES["cell"]}
    stated = record["refusals"]
    grader.check(name, "cells of protocol W", all(others.values()) and all(
        (stated.get(cell) or {}).get("status") not in (0, None) for cell in ws.AXES["cell"]),
                 "the checkpoint refuses both cells of protocol W, which is why no row of version 1 can hold the "
                 "suppressor: " + "; ".join(f"{cell}: {(stated.get(cell) or {}).get('message')}" for cell in ws.AXES["cell"]))
    simulation = record["simulation_file"]
    grader.note(name, f"the file of the pin {simulation['path']} {simulation['sha256'][:16]} places an interval every "
                      f"{simulation['snapshot_interval_s']:g} s and holds the impairments "
                      f"{json.dumps(simulation['impairments'], sort_keys=True)}; the stage holds a bin within "
                      f"{100 * record['tolerance']['bin_relative']:g} percent")
    return not grader.failed(name)


# ---------------------------------------------------------------- job
def run_job(setup, grader):
    name, config, plan = "job", setup["config"], setup["plan"]
    if config["mode"] == "probe":
        job = setup["out"] / "job"
        lines = []
        try:
            status = tool.run(plan, setup["study"], setup["protocol"], job, host_held=setup["host_held"], say=lines.append)
            problem = None
        except (tool.JobError, sp.SuppressorError, sb.BaselineError, research_sets.ResearchError, dm.DomainError) as error:
            status, problem = 2, str(error)
        (setup["out"] / "job.log").write_text("\n".join(lines + ([f"JobError: {problem}"] if problem else [])) + "\n",
                                              encoding="ascii", errors="backslashreplace")
        setup["job"] = job
        return grader.check(name, "quick job", status == 0 and tool.complete(plan, job),
                            f"the quick job traced the probe of the set, proved the environment and ran its "
                            f"{len(tool.STAGES)} stages on entries of {plan['cadence']['occasions']} occasions, with runs "
                            f"of the SDK on {plan['sizes']} members, and wrote its record (job.log)"
                            if status == 0 else f"the quick job did not finish: {problem or 'stages remain'} (job.log)")
    job = Path(setup["job_arg"]) if setup["job_arg"] else tool.default_job(plan)
    setup["job"] = job
    if not tool.complete(plan, job):
        open_ = [stage for stage, done in tool.state(plan, job).items() if not done]
        return grader.check(name, "job", False,
                            f"the job of the plan {plan['sha256'][:16]} is not complete in {tool.shown(job)}"
                            + (f": open are {', '.join(open_) or 'the record of the step'}" if job.is_dir()
                               else ": the directory does not exist")
                            + ". Run it, outside the gate, with the cost that the quick check wrote: python "
                              "scripts/run_srs_suppressor.py run --cost results/runs/<i19-check run>/srs_suppressor/cost.json")
    known = tool.read_json(job / "job.json")
    same = known["plan"]["sha256"] == plan["sha256"]
    note_commit(grader, name, f"the job of {INDEX}", known)
    return grader.check(name, "job", same,
                        f"{tool.shown(job)} holds the complete job of the plan {plan['sha256'][:16]}, created "
                        f"{known['created_utc']} on {known['host']} at commit {str(known.get('commit'))[:12]}: the proof of "
                        f"the environment, {len(tool.STAGES)} stages and the record of the step" if same else
                        f"{tool.shown(job)} holds the job of another plan than the tree resolves")


# ---------------------------------------------------------------- environment
def run_environment(setup, grader):
    name, job, study, plan = "environment", setup["job"], setup["study"], setup["plan"]
    base = tool.baseline_tool
    record = tool.read_json(job / tool.VERIFY_FILE)
    problem = refused(lambda: sb.check_verify(record, plan["sdk"]["commit"]))
    files, export, tests = record["files"], record["export"], record["tests"]
    grader.check(name, "verify", problem is None,
                 f"the pin verified ({record['pins']['line']}); {files['compared']} files that the environment imports as "
                 f"aerial_isac and {export['compared']} files of the export were compared with the pin "
                 f"{record['sdk']['commit'][:12]} by SHA-256 and {len(files['differing']) + len(export['differing'])} "
                 f"differ; the SDK's own tests: {tests['passed']} passed, {tests['failed']} failed, {tests['skipped']} "
                 "skipped" if problem is None else problem)
    now = base.probe(base.Sdk(study), setup["out"] / "probe.log")
    same = sb.sha256_of(base.installed_files(now)) == files["sha256"] and not now["imports_this_project"]
    grader.check(name, "unchanged", same,
                 "the files that the environment imports now are those that the job verified, one digest over "
                 f"{files['compared']} files, {files['sha256'][:16]}, and it does not import the package of this project"
                 if same else "the environment imports other files now than the job verified")
    torch = record["environment"]["torch"]
    grader.note(name, f"the runtime of the released chain: {sp.SDK_NAME} {record['sdk']['version']}, torch "
                      f"{torch.get('version')}, CUDA {torch.get('cuda')} "
                      + (f"on {torch.get('device')}" if torch.get("cuda_available") else "with no device visible")
                      + f", Python {record['environment']['python']}; the study runs the SDK on {study['run']['device']}")
    return not grader.failed(name)


# ---------------------------------------------------------------- records
def run_records(setup, grader):
    from ocudu_cuda_isac.episodes import research_set as research

    name, job, study, plan = "records", setup["job"], setup["study"], setup["plan"]
    expect, probe = setup["config"]["expect"], setup["config"]["mode"] == "probe"
    work = tool.Job(plan, study, setup["protocol"], job, lambda text: None)
    held = {stage: tool.read_json(job / tool.RECORDS[stage]) for stage in tool.STAGES}
    record = tool.read_json(job / tool.RECORD_FILE)
    cadence = plan["cadence"]
    # The set, by its manifest, with the approval of its plan.
    placed = held["set"]
    directory = tool.located(placed["directory"])
    same = tool.digest(directory / "manifest.json") == placed["manifest_sha256"]
    approved = None
    if not probe:
        approved = refused(lambda: research_sets.approved(setup["set_config"], setup["sets"]))
        same = same and approved is None and placed["approval"] is not None \
            and placed["counts"]["episodes"] == expect["set"]["pairs"] \
            and placed["counts"]["opportunities"] == expect["set"]["opportunities"] \
            and placed["entries"][plan["group"]] == expect["set"]["validation_entries"] and placed["probe_of"] is None
    grader.check(name, "set", same,
                 f"{placed['set_id']} {placed['manifest_sha256'][:16]} in {placed['directory']}: "
                 f"{placed['counts']['episodes']} pairs, {placed['counts']['opportunities']} opportunities, "
                 f"{placed['counts']['bytes'] / 1e9:.2f} GB, every hash computed again by the job; "
                 f"{placed['entries'][plan['group']]} entries of {plan['group']}; "
                 + ("a probe, traced by the quick job" if probe else
                    f"the approval of its plan {placed['approval']['plan_sha256'][:16]} by "
                    f"{placed['approval']['approved_by']} binds the plan that the tree holds") if approved is None else approved)
    manifest = research.load_manifest(directory)
    entries = sum(row["group"] == plan["group"] for row in manifest["episodes"])
    # The occasions, by the stage of I-07.
    found = held["occasions"]
    replayed = found["occasions"][plan["group"]]
    done = found["backends"][found["executing_backend"]]
    grader.check(name, "occasions", replayed["replayed"] == replayed["of"] == 2 * entries * cadence["occasions"]
                 and not found["not_replayed"] and found["groups_read"] == [plan["group"]]
                 and not found["control"]["o1"]["differ"] and not found["control"]["o2"]["differ"],
                 f"{found['entries']} entries of {plan['group']} and no entry of another group: {replayed['replayed']} of "
                 f"{replayed['of']} occasions replayed by the stage of {found['stage_of']['index']}; the offline control "
                 f"differs on {found['control']['o1']['differ']} of {found['control']['o1']['elements']} elements of the "
                 f"grid and {found['control']['o2']['differ']} of {found['control']['o2']['elements']} of the least squares")
    aside = (found.get("launches") or {}).get("set_aside") or []
    grader.note(name, f"the executing backend {found['executing_backend']} estimated {done['estimated']} occasions and "
                      f"dropped {done['dropped']}; {len(aside)} launch(es) in which a device made no estimator were set "
                      "aside, made again and counted")
    export = held["export"]
    other = export["time_of_arrival"]["from_the_other_backend"] or {"occasions": 0}
    grader.check(name, "export", export["control"]["o2_differ"] == 0
                 and export["occasions"]["records"] == 2 * entries * cadence["occasions"],
                 f"{export['occasions']['records']} occasions of {export['occasions']['members']} members, "
                 f"{export['occasions']['sha256'][:16]}; the least squares formed again from every grid differs on "
                 f"{export['control']['o2_differ']} of {export['control']['o2_elements']} elements of the kept one; a member "
                 f"holds the {cadence['occasions']} occasions of its entry; {other['occasions']} occasions take their time "
                 "of arrival from the other backend of the replay")
    # The traces: one member a link, the condition named, and both arms on the same bytes.
    problems, said = [], []
    for condition in sp.CONDITIONS:
        for case in tool.CASES:
            item = held["traces"]["traces"][condition][case]
            where = job / item["directory"]
            report = tool.read_json(where / "trace.json")
            problem = refused(lambda report=report, condition=condition, case=case: sp.check_trace(
                report, condition, study, export["cases"][case]["export_sha256"]))
            if problem is None and (tool.digest(where / "srs_iq.trace") != item["sha256"] or item["links"] != entries
                                    or item["members"] != entries):
                problem = f"the trace {condition}/{case} is not the file of its record, or does not hold one link a member"
            if problem:
                problems.append(problem)
            said.append(f"{condition} {case}: {item['members']} members on {item['links']} links, {item['records']} records, "
                        f"{item['sha256'][:12]}")
    drift = held["traces"]["traces"]["rx_drift"]["negatives"]["impairments"]
    grader.check(name, "traces", not problems,
                 "; ".join(said) + f". No link holds two members. rx_drift is {drift['function']} of the pin with "
                 f"{json.dumps(drift['values'], sort_keys=True)} under the seed {drift['seed']}, on the occasions of each "
                 "interval apart; as_estimated holds the estimates as they are" if not problems else problems[0])
    # The settings of every run, held to what the study lists, again in the gate.
    points = held["points"]
    problems, said = [], []
    detection_sha = tool.digest(work.sdk.detection_file)
    for condition in sp.CONDITIONS:
        shipped = held["shipped"]["conditions"][condition]
        problems.append(refused(lambda shipped=shipped: sp.check_changed(sp.changed_settings(
            shipped[sp.ARMS[1]]["flags"], shipped[sp.BASE_ARM]["flags"]), sp.ARM_FLAGS, "the arms as shipped")))
        problems.append(refused(lambda shipped=shipped: sp.config_changes(
            shipped[sp.ARMS[1]]["configuration"], shipped[sp.BASE_ARM]["configuration"], sp.ARM_FLAGS)))
        for arm in sp.ARMS:
            frozen = points["conditions"][condition][arm]
            if str(work.sdk.detection_file) not in shipped[arm]["command"]:
                problems.append(f"the run of {arm} as shipped under {condition} does not name the detection file of the pin")
            if frozen["state"] != "decided":
                said.append(f"{condition} {arm}: blocked")
                continue
            problems.append(refused(lambda frozen=frozen, base=shipped[arm]: sp.check_changed(sp.changed_settings(
                base["flags"], frozen["flags"]), frozen["listed"], "the points of an arm")))
            problems.append(refused(lambda frozen=frozen, base=shipped[arm]: sp.config_changes(
                base["configuration"], frozen["configuration"], frozen["listed"])))
            said.append(f"{condition} {arm}: cfar.pfa {frozen['pfa']} in {frozen['search']['runs']} runs")
    problems = [item for item in problems if item]
    grader.check(name, "settings", not problems and points["detection_file"]["sha256"] == detection_sha
                 == setup["checkpoint"]["detection_file"]["sha256"],
                 f"every run names the detection file of the pin, {study['sdk']['detection_file']} {detection_sha[:16]}; "
                 "the two arms differ in the suppressor and in no other setting, as shipped, and a point changes "
                 f"{', '.join(study['points']['at_point']['changes'])} and nothing else, in the flags and in the effective "
                 "configuration that the SDK prints" if not problems else problems[0])
    grader.note(name, "the frozen points: " + "; ".join(said))
    # The freeze: the points by hash, and no positive before them.
    problem = refused(lambda: sp.check_points(points, setup["checkpoint"]["weights"]["sha256"]))
    late = []
    for path in sorted((job / "runs").glob("*/*/*/run.json")):
        run = tool.read_json(path)
        if "positives" in run["name"] and run["utc"] < points["frozen_utc"]:
            late.append(tool.shown(path))
    grader.check(name, "freeze", problem is None and not late
                 and held["detect"]["points_record_sha256"] == points["sha256"],
                 f"the points of both arms under both conditions were frozen as {points['sha256'][:16]} at "
                 f"{points['frozen_utc']} on the target-absent members alone; every run that read a target-present "
                 "member began behind that record" if problem is None and not late else problem or f"{late[0]} began "
                 "before the freeze")
    # The decisions, formed again from the results that the SDK wrote.
    differing, compared = [], 0
    for condition in sp.CONDITIONS:
        for arm in sp.ARMS:
            entry = held["detect"]["conditions"][condition][arm]
            for label, made in [("as_shipped", entry["as_shipped"]), ("at_point", entry["at_point"])] \
                    + list(entry["controls"].items()):
                if made is None:
                    continue
                kept = tool.read_lines(job / made["decisions"]["file"])
                again = []
                for case in tool.CASES:
                    run = tool.read_json(tool.located(made["runs"][case]["log"]).parent / "run.json")
                    again += tool.decisions_of(work, run, arm, case)
                compared += len(again)
                if again != kept or sp.counts_of(again) != made["detection"] \
                        or tool.digest(job / made["decisions"]["file"]) != made["decisions"]["sha256"]:
                    differing.append(f"{condition} {arm} {label}")
    grader.check(name, "decisions again", not differing and compared > 0,
                 f"{compared} decisions of every arm, condition, point and control, formed again from the results "
                 "documents of the SDK, are the kept ones, and their counts on the decided intervals are those of the "
                 "record" if not differing else f"the decisions of {differing[0]} formed again differ from the kept ones")
    # The record of the step, every row and every pair.
    problem = refused(lambda: sp.check_record(record))
    rows = {row["id"]: row for row in record["rows"]}
    grader.check(name, "record", problem is None and record["plan_sha256"] == plan["sha256"] and record["graded"] is False,
                 f"{tool.RECORD_FILE}: {len(rows)} rows of {sp.FAMILY} with the fields of baseline-row/v1 under the label "
                 f"{sp.LABEL}, {sum(row['state'] == 'blocked' for row in rows.values())} blocked; {len(record['pairs'])} "
                 f"pair(s) pass the pair checker and {len(record['not_paired'])} are refused with their reason; the "
                 "checkpoint, the points and the result of verify are those of this job; nothing is graded"
                 if problem is None else problem)
    if not probe:
        rules = sorted({(row["operating_point"]["negatives"], row["operating_point"]["allowed"])
                        for row in record["rows"] if row["role"] != "oracle" and row["operating_point"]})
        grader.check(name, "rule", rules == [(expect["validation_negatives"], expect["alerts_allowed"])],
                     "the rule of the operating point of every decided row of the released chain, as [decided validation "
                     f"negatives, alerts allowed]: {rules}; the study declares {expect['alerts_allowed']} of "
                     f"{expect['validation_negatives']}")
    for row in record["rows"]:
        if row["state"] == "blocked":
            grader.note(name, f"{row['id']}: blocked: {row['reason']}")
        else:
            point = row["operating_point"]
            grader.note(name, f"{row['id']}: {said_counts(row['detection'])}"
                        + ("" if row["role"] == "oracle" else f"; cfar.pfa {point.get('pfa')}, the rule "
                           + ("met" if point["met"] else "NOT met") + f" with {point['alerts']} alerts where "
                           f"{point['allowed']} are allowed"))
    for pair in record["pairs"]:
        grader.note(name, f"pair {pair['first']} and {pair['second']}" + (" (the pair of record)" if pair["of_record"]
                                                                          and pair["point"] == "at_point" else "")
                    + f": {json.dumps(pair['table'], sort_keys=True)}")
    for item in record["not_paired"]:
        grader.note(name, f"no pair of {item['first']} and {item['second']}: {item['reason']}")
    truth = record["floor"]["truth"]
    grader.note(name, f"where the truth lies: the path length of the target changes inside the first Doppler cell of "
                      f"{truth['doppler_cell_mps']:.3f} m/s in {truth['inside_the_first_cell']} of {truth['intervals']} "
                      f"decided intervals; by whole cells {json.dumps(truth['by_whole_cells'], sort_keys=True)}")
    example = record["example"]
    grader.note(name, "the release on its own example: " + (f"a blocked cell: {example['reason']}"
                                                            if example["state"] == "blocked" else "; ".join(
                                                                f"{key}: {run['stated']}" for key, run in example["runs"].items())))
    for arm, entry in record["time_per_interval"].items():
        grader.note(name, f"the time of an interval of {arm}: {1e3 * entry['seconds']:.2f} ms ({entry['source']}), "
                          f"{entry['runtime']}; beside no latency of this project")
    cells_file = job / record["planned_cells"]["file"]
    lines = tool.read_lines(cells_file)
    problems = [refused(lambda line=line: sp.check_cell_line(line, study)) for line in lines]
    grader.check(name, "planned cells", len(lines) == expect["planned_cells"] and not any(problems)
                 and tool.digest(cells_file) == record["planned_cells"]["sha256"],
                 f"{record['planned_cells']['file']} of the job holds the {len(lines)} planned cells of {sp.FAMILY}, each "
                 "checked by the module of this step. The step edits neither the lists nor the tool of the addendum")
    shutil.copyfile(job / tool.RECORD_FILE, setup["out"] / tool.RECORD_FILE)
    shutil.copyfile(cells_file, setup["out"] / tool.CELLS_FILE)
    return not grader.failed(name)


# ---------------------------------------------------------------- refusals
def run_refusals(setup, grader):
    from ocudu_cuda_isac.episodes import cell as cells

    name, job, study, plan = "refusals", setup["job"], setup["study"], setup["plan"]
    record = tool.read_json(job / tool.RECORD_FILE)
    verify, checkpoint = record["sdk"]["verify"], record["checkpoint"]
    rows = {row["id"]: row for row in record["rows"]}
    seeded = []
    changed = copy.deepcopy(verify)
    changed["files"]["differing"] = ["src/aerial_isac/pipeline/detection.py"]
    seeded.append(("an installed file that differs from the pin by one byte",
                   refused(lambda: sb.check_verify(changed, verify["sdk"]["commit"]))))
    other = copy.deepcopy(checkpoint)
    other["weights"]["sha256"] = "0" * 64
    other["sha256"] = sp.sha256_of({key: value for key, value in other.items() if key != "sha256"})
    seeded.append(("a checkpoint with another hash than the pinned source names",
                   refused(lambda: sp.check_checkpoint(other, plan["sdk"]["commit"]))))
    for cell in ws.AXES["cell"]:
        seeded.append((f"the cell {cell}, outside what the checkpoint holds",
                       refused(lambda cell=cell: sp.check_cell(cells.load(cell), checkpoint))))
    seeded.append(("an entry of fewer occasions than its intervals need",
                   refused(lambda: sp.check_entry_occasions(plan["cadence"]["needed_occasions"] - 1, study,
                                                            plan["cadence"]["slot_rate_hz"]))))
    seeded.append(("the group held_out without the frozen record of the addendum",
                   refused(lambda: sp.check_group("held_out"))))
    links = [{"member": 0, "imsi": "001010000000001", "rnti": 17921},
             {"member": 1, "imsi": "001010000000001", "rnti": 17922}]
    seeded.append(("a trace in which two members share a link", refused(lambda: sp.check_links(links))))
    for condition in sp.CONDITIONS:
        base = rows[sp.row_id(plan["cell"]["short"], sp.BASE_ARM, condition, "as_shipped")]
        first = rows[sp.row_id(plan["cell"]["short"], sp.ARMS[1], condition, "as_shipped")]
        if base["state"] == first["state"] == "decided":
            break
    else:
        base = first = None
    if base is not None:
        seeded.append(("a setting that differs between two arms and that the study does not list",
                       refused(lambda: sp.check_changed(sp.changed_settings(
                           first["made_of"]["flags"] + ["--guard-width", "4", "3"], base["made_of"]["flags"]),
                           sp.ARM_FLAGS, "the arms"))))
        for what, change in (
                ("a pair whose arms differ in the detection file",
                 lambda row: row["made_of"].update(detection_file_sha256="0" * 64)),
                ("a pair whose arms differ in the interval",
                 lambda row: row["interval"].update(occasions=2 * row["interval"]["occasions"],
                                                    step_occasions=4 * row["interval"]["step_occasions"])),
                ("a pair whose arms differ in the cadence",
                 lambda row: row["interval"].update(step_occasions=2 * row["interval"]["step_occasions"])),
                ("a pair whose arms differ in the condition", lambda row: row["made_of"].update(
                    condition="as_estimated" if row["made_of"]["condition"] == "rx_drift" else "rx_drift",
                    impairments=None if row["made_of"]["condition"] == "rx_drift" else {
                        "function": sp.IMPAIR_FUNCTION, "seed": 1, "values": dict.fromkeys(sp.IMPAIRMENT_KEYS, 0.0)})),
                ("a pair whose arms differ in the search region",
                 lambda row: row["search_region"].update(delay_ns=[0.0, 1.0])),
                ("a pair whose arms differ in the rule of the operating point",
                 lambda row: row["operating_point"].update(allowed=row["operating_point"]["allowed"] + 1)),
                ("a pair of as_shipped with at_point", lambda row: row["made_of"].update(point="at_point"))):
            again = copy.deepcopy(first)
            change(again)
            seeded.append((what, refused(lambda again=again: sp.check_pair(again, base))))
        counted = copy.deepcopy(first)
        counted["detection"]["target_absent"]["of"] += 1
        counted["detection"]["target_absent"]["eligible"] += 1
        counted["detection"]["target_absent"]["quiet"] += 1
        seeded.append(("a decision on an interval that fills the history, in the count of a row",
                       refused(lambda: sp.check_row(counted))))
    else:
        grader.note(name, "an arm as shipped is blocked under both conditions, so the faults of a pair were not seeded on "
                          "the rows of this run; the unit module of the step seeds them on fixtures")
    for what, reason in seeded:
        grader.check(name, what, reason is not None, f"refused: {reason}" if reason else "NOT refused")
    return not grader.failed(name)


# ---------------------------------------------------------------- cost
def run_cost(setup, grader):
    name, out, study = "cost", setup["out"], setup["study"]
    whole = setup["whole"]
    placed = tool.read_json(setup["job"] / tool.RECORDS["set"])
    rate = placed["trace"]["seconds_per_opportunity"]
    timing = {setup["sets"][0].set_id: rate} if rate is not None else None
    budget = research_sets.make_budget(setup["set_config"], setup["sets"], timing)
    write_json(out / "set_budget.json", budget)
    cost = tool.cost_of(setup["plan"], setup["job"], whole, study, budget)
    write_json(out / "cost.json", cost)
    (out / "set_budget.txt").write_text("\n".join(research_sets.budget_lines(budget)) + "\n", encoding="ascii")
    total, after = budget["total"], cost["job_after_the_trace"]
    grader.check(name, "budget of the set", total["within_bytes"] and total["hours_one_process"] is not None,
                 f"set_budget.json: {total['episodes']} pairs, {total['opportunities']} opportunities, "
                 f"{total['bytes'] / 1e9:.2f} GB within the bound of {budget['bound']['bytes'] / 1e9:g} GB; at the "
                 f"{rate if rate is None else round(rate, 3)} s an opportunity that the probe measured on this host, "
                 f"{total['hours_one_process'] if total['hours_one_process'] is None else round(total['hours_one_process'], 2)} "
                 f"h as one process on the CPU; plan {budget['plan_sha256'][:16]}")
    grader.check(name, "written", cost["hours"] > 0 and cost["bytes"] > 0,
                 f"cost.json: the job of the plan {whole['sha256'][:16]} is estimated at {cost['hours']:.1f} h and "
                 f"{cost['bytes'] / 1e9:.0f} GB on {cost['host']}: the trace {cost['set']['hours']:.1f} h, without a lock; "
                 f"then {after['hours']:.2f} h that hold the host, {after['bytes'] / 1e9:.1f} GB: "
                 f"{after['occasions']} occasions by the native tool, {after['occasions_stage']['hours']:.2f} h; "
                 + "; ".join(f"{arm}: at most {item['runs_at_most']} runs of the SDK on {item['intervals_of_a_run']} "
                             f"intervals, {item['seconds_per_run']:.1f} s for a run and "
                             f"{1e3 * item['seconds_per_interval']:.1f} ms for an interval ({item['fit']}), "
                             f"{item['hours']:.2f} h" for arm, item in after["sdk"].items())
                 + ". An estimate, measured by the quick job of this run, and no expectation of the gate")
    disk = cost["disk"]
    grader.check(name, "disk", cost["fits_free_disk"],
                 f"{disk['data_root']} has {disk['free_bytes'] / 1e9:.0f} GB free, and the set and the job need "
                 f"{disk['needed_bytes'] / 1e9:.0f} GB" + ("" if cost["fits_free_disk"] else
                                                           ": a plan that the disk does not hold is refused here, before an "
                                                           "approval"))
    kept = tool.default_job(whole)
    if tool.complete(whole, kept):
        grader.note(name, f"the job of this plan is complete on this host, in {tool.shown(kept)}: it is kept and is not "
                          "run again")
    else:
        grader.note(name, "review set_budget.json and cost.json, then record both approvals: python "
                          "scripts/run_srs_suppressor.py approve --cost <this run>/srs_suppressor/cost.json --set-budget "
                          "<this run>/srs_suppressor/set_budget.json --by NAME; commit them with the record of the "
                          "preflight, and run the job outside the gate: python scripts/run_srs_suppressor.py run --cost "
                          "<this run>/srs_suppressor/cost.json; then make accept-i19")
    return not grader.failed(name)


def plan_only(config, args):
    probe = config["mode"] == "probe"
    plan, study, _ = tool.resolve(ROOT / config["study"], probe=probe)
    job = Path(args.job) if args.job else tool.default_job(plan)
    missing = tool.describe(plan, study, job if not probe else Path("<the run directory>/job"))
    lines = sp.cell_lines(study)
    for line in lines:
        sp.check_cell_line(line, study)
    print(f"  planned cells: {len(lines)} cells of {sp.FAMILY} under the label {sp.LABEL}: "
          + ", ".join(line["id"] for line in lines))
    if len(lines) != config["expect"]["planned_cells"]:
        raise ConfigError(f"the study does not form {config['expect']['planned_cells']} planned cells of {sp.FAMILY}")
    if plan["sdk"]["commit"] != config["expect"]["sdk_commit"]:
        raise ConfigError(f"the lock names the commit {plan['sdk']['commit'][:12]} of the SDK, and the configuration "
                          f"expects {config['expect']['sdk_commit'][:12]}")
    if not probe:
        print("  job: " + ("complete" if tool.complete(plan, job) else "not complete on this host"))
    print(f"srs_suppressor: the plan resolves in the mode {config['mode']}; "
          + ("this host lacks " + " and ".join(missing) if missing else "this host holds what the job reads")
          + "; nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--job", type=Path, help="mode suppressor: the directory of the job (default: that of its plan)")
    parser.add_argument("--host-free", action="store_true",
                        help="mode probe outside a gate: take the host by rule G5 here instead of expecting it held")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan_only(config, args)
    except (ConfigError, tool.JobError, sp.SuppressorError, sb.BaselineError, dm.DomainError, ws.WorkshopError,
            research_sets.ResearchError, ValueError, OSError) as error:
        parser.exit(2, f"srs_suppressor: {error}\n")
    if args.output_dir is None:
        parser.exit(2, "srs_suppressor: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"srs_suppressor: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, mode = Grader(), config["mode"]
    names = CASES[mode]
    setup = {"config": config, "out": out, "job_arg": args.job, "host_held": not args.host_free}
    runners = {"study": run_study, "preflight": run_preflight, "job": run_job, "environment": run_environment,
               "records": run_records, "refusals": run_refusals, "cost": run_cost}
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
        "acceptance": f"build accepted: the rows of {sp.FAMILY} are formed at the cell of the addendum on validation "
                      f"entries, under the label {sp.LABEL}; nothing is graded" if mode == "suppressor" else
                      "no acceptance: the quick job closes the step's check, and the job itself runs outside the gate",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "job": tool.shown(setup["job"]) if setup.get("job") else None,
        "plan_sha256": setup["plan"]["sha256"] if setup.get("plan") else None, "label": sp.LABEL,
        "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(names)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "mode": mode,
        "run_id": out.parent.name, "host": platform.node(),
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": gate_commit(),
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": tool.digest(args.config)},
        "launched": "the quick job: the tracer on a probe of the set, the native tool of I-07, and the SDK's own tests, "
                    "writer and command in isac-sdk" if mode == "probe" else
                    "one process of isac-sdk that names the files it imports; the records of the job were read",
        "files": {path.name: tool.digest(path) for path in files}})
    print("\n".join(grader.lines))
    print(f"srs_suppressor: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
