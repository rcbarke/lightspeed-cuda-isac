#!/usr/bin/env python3
"""One step of one unit of the campaign of protocol W, in a process of its own (workshop step I-15, selector ws_protocol).

scripts/run_workshop.py starts this tool once for every step of a unit of the dataset, and for
the sessions of the station. A step is of one of two kinds:

  stage    a stage of a tool that a build step accepted, called in this process as it is: the
           function of the stage is that of the tool, and nothing of it is copied. The tool is
           told two things that it took from its own command before: the groups that it replays,
           and the directory of its job, which lies under results/infocom_ws.
  decide   the frozen artifacts of a kept job on the windows that a stage of this run formed.
           Nothing is fitted and no threshold is computed: an artifact is opened by the hash
           that its job recorded, and a threshold is read from the record that froze it.

The groups. The tools of the build steps replay the open groups, training and validation, which
each holds as the constant ROLES of its module. With the entries validation this tool leaves
them as they are. With the entries held_out it names the frozen protocol for this process by
its seal, which the validator holds against the records of the tree, and sets ROLES to
training, validation and held_out on the modules of the table SEAMS, and on no other module.
A module of the table that no longer holds the constant stops the step before a file is read.

The patterns. The tool of I-14 replays an entry under allocation patterns, and holds those of a
group in its constant PATTERNS_OF. The adapter context_matrix names them there: the four seen
patterns for training and validation, and all eight for held_out. The four held-out patterns
are in no entry of an open group, which the evaluator of I-14 refuses with the name of the pattern.

What a decider writes, below the job directory of its unit, for one cell:

    decide/<adapter>/<...>.json    ws-scores/v1: every score of one artifact on one group, with
                                   the threshold, where it was read and the decisions at it
    decide/<adapter>/summary.json  ws-decide/v1: one line per artifact, arm and group, with the
                                   ties of its threshold and how the row is reported, and how
                                   far the validation scores lie from those of the kept job

A score equal to its threshold is no alert (the tie rule of the protocol). On the group
training nothing is decided: an artifact was fitted there. A decide step stops where the
validation windows of this run are not those of the kept job. How far its scores lie from the
kept ones is recorded for every row, and the freeze holds it to the tolerance of the lists.

    python scripts/ws_stage.py --unit pusch-20 --step 1 --job DIR --units DIR --entries validation [--quick]

This is a tool of the study and no shared tool of the demonstration. A stage needs the
environment of its tool. ASCII only.
"""

import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

RECORDS = "experiments/infocom_ws"
DECIDE_SCHEMA = "ws-decide/v1"
JOB_FILE = "job.json"
SUMMARY_FILE = "summary.json"
# The modules whose constant ROLES names the groups that the stages of one adapter replay.
SEAMS = {
    "stage_matrix": ("stage_matrix", "ocudu_cuda_isac.episodes.domain_matrix"),
    "stage_controls": ("stage_controls", "stage_matrix", "ocudu_cuda_isac.episodes.domain_matrix"),
    "source_stage": ("source_stage", "ocudu_cuda_isac.episodes.channel_sources"),
    "further_stage": ("further_stage", "source_stage", "ocudu_cuda_isac.episodes.channel_sources"),
    "context_matrix": ("context_matrix", "ocudu_cuda_isac.episodes.context_matrix",
                       "ocudu_cuda_isac.episodes.domain_matrix"),
    "framework_replay": (),
    "runtime": (),
    "baseline": (),
    "m3_session": (),
}
BASELINE_SCHEMA, BASELINE_RECORD = "ws-baseline-unit/v1", "baseline.json"
# The share of the occasions of a group whose time of arrival may come from the other backend of the pin, where the
# forced device path produced no estimate. Beyond it the SRS record of the run is not one to fill.
TOA_FALLBACK_SHARE = 0.01
# The launches that a unit of the campaign allows one part of the SRS replay at one start. A launch in which a backend
# dropped an estimate is set aside and made again (rule 33 of the testing page): the job of I-07 itself launches once.
SRS_LAUNCHES = 3
RUNTIME_SCHEMA, RUNTIME_RECORD, RUNTIME_TIMEOUT_S = "ws-runtime-pair/v1", "runtime.json", 3600
# The record of the stage export of scripts/stage_matrix.py in a kept job of I-06: its deployed artifact and engine.
KEPT_EXPORT = "runtime_parity.json"
# The arms that the estimates of a second receiver hold: its least squares and its filtered estimate, on the pilots.
FRAMEWORK_ARMS = ("o2", "o3")
FRAMEWORK_SCHEMA, FRAMEWORK_RECORD, FRAMEWORK_DIR = "ws-framework-unit/v1", "framework.json", "framework"
QUICK_OPPORTUNITIES = 96
# On these groups a decider decides. An artifact was fitted on the group training.
FITTED_ON = "training"


class StageError(RuntimeError):
    """A step of a unit cannot run, or did not end as its record needs. The message says why."""


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise StageError(f"cannot read {path}: {error}") from None


def write_once(path, value):
    path = Path(path)
    if path.exists():
        raise StageError(f"{path} already exists. Evidence is never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="ascii")
    return path


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def set_roles(adapter, roles, load=importlib.import_module):
    """Name the groups that the tools of one adapter replay. Returns the names of the modules that were set."""
    if adapter not in SEAMS:
        raise StageError(f"{adapter!r} is no adapter of a stage: " + ", ".join(sorted(SEAMS)))
    roles, made = tuple(roles), []
    for name in SEAMS[adapter]:
        module = load(name)
        held = getattr(module, "ROLES", None)
        if held is None or tuple(held) not in (tuple(ws.OPEN_GROUPS), roles):
            raise StageError(f"the module {name} holds no constant ROLES of the open groups: the place where this step "
                             "names the groups of a job moved, and the step is repaired before a unit runs")
        module.ROLES = roles
        made.append(name)
    return made


# ---------------------------------------------------------------- what a step works with
class Run:
    """One step of one unit: the lists, the protocol, the groups of the run and its directories."""

    def __init__(self, args, say, root=ROOT):
        self.say, self.quick, root = say, bool(args.quick), Path(root)
        self.lists = cp.load_json(args.lists or root / RECORDS / cp.LISTS_FILE)
        cp.check_lists(self.lists)
        units = {unit["id"]: unit for unit in self.lists["units"]}
        if args.unit not in units or not units[args.unit]["built"]:
            raise StageError(f"{args.unit!r} is no built unit of the lists")
        self.unit = units[args.unit]
        if not 1 <= args.step <= len(self.unit["steps"]):
            raise StageError(f"the unit {args.unit} has no step {args.step}")
        self.number, self.step = args.step, self.unit["steps"][args.step - 1]
        if self.step["kind"] not in ("stage", "decide"):
            raise StageError(f"step {args.step} of the unit {args.unit} is a {self.step['kind']}, which the runner starts "
                             "itself")
        self.records = ws.Records(root / RECORDS)
        self.protocol = self.records.protocol
        seal = None
        if args.entries == "held_out":
            if self.quick:
                raise StageError("a quick step reads the open groups alone")
            seal = cp.check_frozen(self.protocol, (root / RECORDS / ws.CELLS_FILE).read_bytes())
            if not args.protocol or len(args.protocol) < 16 or not seal.startswith(args.protocol.lower()):
                raise StageError("a step on held-out entries names the frozen protocol by its seal: --protocol")
            ws.name_protocol(seal)
        self.found = cp.check_entries(args.entries, self.protocol, seal)
        self.entries, self.roles, self.seal = args.entries, tuple(self.found["roles"]), seal
        self.decided = tuple(role for role in self.roles if role != FITTED_ON)
        self.job, self.units = Path(args.job), Path(args.units)
        self.cell = self.step.get("cell")

    def kept(self, name=None):
        """The directory of a kept job of a build step, which is read and never written."""
        job = self.lists["kept"][name or self.step["kept"]]
        directory = ROOT / job["directory"]
        if not (directory / job["record"]).is_file():
            raise StageError(f"the kept job of {job['index']} is not on this host ({directory})")
        return directory

    def left_by(self, name=None):
        """The job directory of a unit of this run, by the name that the step gives."""
        return self.units / (name or self.step["samples_of"]) / "job"

    def held(self, identifier, sha256):
        """An artifact of a kept job against the hash that the protocol holds of it, where it holds one."""
        for item in self.protocol["artifacts"]:
            if item["id"] == identifier and item["sha256"] != sha256:
                raise StageError(f"the artifact {identifier} has the hash {str(sha256)[:16]} in its kept job and "
                                 f"{item['sha256'][:16]} in the protocol: a unit decides with the artifacts of the protocol")
        return sha256

    def facts(self):
        return {"index": cp.INDEX, "unit": self.unit["id"], "entries": self.entries, "groups": list(self.roles),
                "protocol_seal": self.seal, "quick": self.quick}


def place_of(run):
    """Where the sample sets that a decide step reads lie: the cell of the unit that left them, or a part below it."""
    here = run.left_by() / run.cell
    below = (getattr(run, "step", None) or {}).get("below")
    return here / below if below else here


def arms_of(run, arms):
    """The arms of a decider that its step reads: all of them, or those that the step names."""
    wanted = (getattr(run, "step", None) or {}).get("arms")
    return [arm for arm in arms if wanted is None or arm in wanted]


def of_the_kept_job(run):
    """Did the receiver of the kept job form the samples of this step? Its scores then stand beside the kept ones."""
    return not (getattr(run, "step", None) or {}).get("tags")


def campaign_plan(plan, run, hasher):
    """The plan of a tool for a job of this run: its own plan, with the groups of the run and a hash of its own.

    A quick plan takes as many entries of a group that the tool does not name as of validation.
    """
    made = {key: value for key, value in plan.items() if key != "sha256"}
    made["campaign"] = run.facts()
    if made.get("take") is not None:
        made["take"] = dict(made["take"], **{role: made["take"]["validation"] for role in run.roles
                                             if role not in made["take"]})
    made["sha256"] = hasher(made)
    return made


def open_job(run, plan, schema):
    """The record of a job of this run. A directory that holds the job of another plan is refused."""
    path = run.job / JOB_FILE
    if path.is_file():
        known = read_json(path).get("plan") or {}
        if known.get("sha256") != plan["sha256"]:
            raise StageError(f"{run.job} holds the job of the plan {str(known.get('sha256'))[:16]}, and this plan is "
                             f"{plan['sha256'][:16]}: a changed study, set or protocol runs in a directory of its own, and "
                             "what a unit collected is never written again")
        return
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=False).stdout.strip() or None
    write_once(path, {"schema": schema, "plan": plan, "created_utc": utc_now(), "host": platform.node(), "commit": commit,
                      "python": platform.python_version(), "campaign": run.facts()})


def run_stages(run, tool, cell, stages, record_of, runner_of):
    """The stages of one cell that have no record yet, in their order."""
    for stage in stages:
        if record_of(stage).is_file():
            run.say(f"ws_stage: {cell.name} {stage}: done ({record_of(stage)})")
            continue
        run.say(f"ws_stage: {cell.name} {stage}: started {utc_now()}")
        begun = time.monotonic()
        runner_of(stage)
        if not record_of(stage).is_file():
            raise StageError(f"{cell.name}: the stage {stage} of {tool.__name__} left no record {record_of(stage)}")
        run.say(f"ws_stage: {cell.name} {stage}: finished in {time.monotonic() - begun:.0f} s")


# ---------------------------------------------------------------- the stages of the accepted tools
def adapt_stage_matrix(run):
    """The stage replay of scripts/stage_matrix.py (I-06) for one cell: the rings, the outcomes, the sample sets."""
    import stage_matrix as tool
    from ocudu_cuda_isac.evaluation import domain_matrix as dm

    plan, study, protocol = tool.resolve(None, run.quick)
    plan = campaign_plan(plan, run, dm.sha256_of)
    open_job(run, plan, tool.JOB_SCHEMA)
    cell = tool.Cell(plan, study, protocol, run.cell, run.job, {}, run.say)
    run_stages(run, tool, cell, run.step["stages"], cell.record, lambda stage: tool.RUNNERS[stage](cell))


def adapt_stage_controls(run):
    """The stage scan of scripts/stage_controls.py (I-06.5) on the captures that the PUSCH unit of this run left."""
    import stage_controls as tool
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.evaluation import domain_matrix as dm
    from ocudu_cuda_isac.evaluation import stage_controls as sc

    study_path = ROOT / tool.STUDY
    study = sc.check_study(read_json(study_path))
    source = run.units / run.step["source_of"] / "job"
    kept = read_json(source / JOB_FILE)["plan"]
    if kept.get("sha256") != dm.sha256_of({key: value for key, value in kept.items() if key != "sha256"}):
        raise StageError(f"{source} holds a plan that does not have the hash it names")
    symbols = {name: cells.load(name)["pusch"]["dmrs"]["symbols"] for name in kept["cells"]}
    record = run.protocol
    protocol = {"protocol": record["protocol"], "version": record["version"],
                "resampling": {"seed": record["resampling"]["seed"], "count": record["resampling"]["count"]}}
    plan = tool.plan_of(study, {"path": tool.shown(study_path), "sha256": tool.digest(study_path)}, kept, protocol,
                        symbols)
    plan = campaign_plan(plan, run, dm.sha256_of)
    open_job(run, plan, tool.JOB_SCHEMA)
    cell = tool.Cell(plan, study, run.cell, run.job, source, run.say)
    run_stages(run, tool, cell, run.step["stages"], cell.record, lambda stage: tool.RUNNERS[stage](cell))


def adapt_source_stage(run):
    """The stages fixture and replay of scripts/source_stage.py (I-07) for one cell: the SRS occasions of its set."""
    import source_stage as tool
    from ocudu_cuda_isac.evaluation import channel_sources as cs

    plan, study, protocol = tool.resolve(None, run.quick)
    plan = campaign_plan(plan, run, cs.sha256_of)
    open_job(run, plan, tool.JOB_SCHEMA)
    # The first rehearsal of the Spark kept two parts of srs-100 in which the estimator of the device was never made:
    # 3,072 of 8,192 validation occasions without an estimate of it, in a unit that the record held as executed.
    tool.LAUNCHES = SRS_LAUNCHES
    cell = tool.Cell(plan, study, protocol, run.cell, run.job, run.say)
    cell.directory.mkdir(parents=True, exist_ok=True)
    held = cell.record("replay")
    if held.is_file():
        short = [part["name"] for part in read_json(held)["parts"] if part["tool_status"] != 0]
        if short:
            moved = set_aside(held, "replaced")
            run.say(f"ws_stage: {cell.name} replay: its record names {len(short)} part(s) of which the launch dropped an "
                    f"estimate, {', '.join(short[:6])}: it was set aside as {moved.name}, and those parts are replayed "
                    "again")
    run_stages(run, tool, cell, run.step["stages"], cell.record, lambda stage: tool.RUNNERS[stage](cell))


def adapt_further_stage(run):
    """The fixture and the replay of scripts/further_stage.py (I-09) for one cell, and the windows of each source.

    The stage chain of that tool forms the windows and fits a head on them. Here nothing is
    fitted: the windows of every group are formed by the function of its evaluator, with the
    specification of the plan, and the frozen head of the kept job decides on them in the next step.
    """
    import further_stage as tool
    from ocudu_cuda_isac.episodes import further_sources as evaluator
    from ocudu_cuda_isac.evaluation import further_sources as fs
    from ocudu_cuda_isac.sensing import presence

    plan, study, protocol = tool.resolve(None, run.quick)
    plan = campaign_plan(plan, run, fs.sha256_of)
    open_job(run, plan, tool.JOB_SCHEMA)
    cell = tool.Cell(plan, study, protocol, run.cell, run.job, run.say)
    cell.directory.mkdir(parents=True, exist_ok=True)
    stages = run.step["stages"]
    if "fixture" in stages:
        run_stages(run, tool, cell, ["fixture"], lambda stage: cell.directory / tool.FIXTURE_FILE,
                   lambda stage: tool.stage_fixture(cell))
    for source in plan["sources"]:
        if "replay" in stages:
            run_stages(run, tool, cell, [f"{source} replay"], lambda stage: cell.record(source, "replay"),
                       lambda stage: tool.stage_replay(cell, source))
        if "windows" not in stages:
            continue
        where = cell.directory / source / "campaign"
        if (where / "windows.json").is_file():
            run.say(f"ws_stage: {cell.name} {source} windows: done")
            continue
        replay = read_json(cell.record(source, "replay"))
        if replay["state"] != "replayed":
            write_once(where / "windows.json", {"schema": "ws-source-windows/v1", "cell": cell.name, "source": source,
                                                "state": "blocked", "reason": replay["reason"], "utc": utc_now()})
            run.say(f"ws_stage: {cell.name} {source} windows: blocked: {replay['reason']}")
            continue
        moved = tool.set_aside(where)
        if moved:
            run.say(f"ws_stage: {cell.name} {source}: an interrupted attempt was set aside as {moved.name}")
        item, rows = cell.item["sources"][source], cell.rows()
        by_episode = {row["episode_id"]: row for row in rows}
        reference, begun, accounts, files = tool.reference_of(cell, source), time.monotonic(), {}, {}
        for role in run.roles:
            parts = tool.open_parts(cell, source, replay, role)
            try:
                samples, accounts[role], _ = evaluator.windows(parts, by_episode, item["specs"][fs.READ_STAGE], reference,
                                                               item["view"], item["planes"], cell.profile,
                                                               cell.item["set"], fs.READ_STAGE)
                path = where / "samples" / f"{role}.jsonl"
                presence.write_samples(path, samples)
                files[role] = {"file": str(path.relative_to(cell.directory)), "sha256": tool.digest(path),
                               "windows": len(samples)}
            finally:
                for part in parts:
                    part.close()
        write_once(where / "windows.json", {
            "schema": "ws-source-windows/v1", "cell": cell.name, "source": source, "state": "formed", "reason": None,
            "spec_sha256": item["spec_sha256"][fs.READ_STAGE], "groups": list(run.roles), "samples": files,
            "account": accounts, "seconds": time.monotonic() - begun, "utc": utc_now(), "graded": False})
        run.say(f"ws_stage: {cell.name} {source} windows: " + ", ".join(
            f"{files[role]['windows']} of {role}" for role in run.roles))


def patterns_by_group(roles, seen, every):
    """The allocation patterns that the entries of each group of a run are replayed under: {group: [pattern]}.

    A training and a validation entry hold the seen patterns, as the job of I-14 replayed them.
    An entry of any other group holds all of them: the held-out patterns are in no entry that a
    model was fitted or thresholded on.
    """
    return {role: list(seen if role in ws.OPEN_GROUPS else every) for role in roles}


def adapt_context_matrix(run):
    """The stages grants and replay of scripts/context_matrix.py (I-14) for one cell, under the patterns of each group.

    The tool holds the patterns of a group in its constant PATTERNS_OF, and this step names them
    there: the four seen patterns for training and validation, and all eight for held_out, which
    is replayed under the frozen protocol alone. The evaluator of I-14 refuses a held-out
    pattern for an entry of another group with its name, here as in its own job. Nothing is
    fitted: the stages function, fit, export and score of the tool are no part of a unit.
    """
    import context_matrix as tool
    from ocudu_cuda_isac.evaluation import context_matrix as cm
    from ocudu_cuda_isac.evaluation import domain_matrix as dm

    plan, study, protocol = tool.resolve(None, run.quick)
    held = patterns_by_group(run.roles, cm.SEEN, cm.PATTERNS)
    plan = campaign_plan(dict(plan, patterns_by_group=held), run, dm.sha256_of)
    open_job(run, plan, tool.JOB_SCHEMA)
    tool.PATTERNS_OF = {role: tuple(names) for role, names in held.items()}
    run.say(f"ws_stage: {run.cell}: the patterns " + "; ".join(f"{role}: {', '.join(names)}" for role, names in held.items()))
    cell = tool.Cell(plan, study, protocol, run.cell, run.job, {}, run.say)
    cell.directory.mkdir(parents=True, exist_ok=True)
    run_stages(run, tool, cell, run.step["stages"], cell.record, lambda stage: tool.RUNNERS[stage](cell))


def framework_tools():
    """What the stage of the second receiver works with: its tool, the tool of I-06.5, and the evaluators of both chains."""
    import framework_replay as fr
    import stage_controls as controls
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.episodes import framework_pusch as importer
    from ocudu_cuda_isac.episodes import presence_head
    from ocudu_cuda_isac.episodes import stage_controls as scan
    from ocudu_cuda_isac.sensing import cusense, presence

    return fr, controls, cells, dmx, importer, presence_head, scan, cusense, presence


def framework_captures(captures, decided, quick):
    """The captures of the PUSCH unit that the second receiver replays: those of the groups a decider decides on.

    Nothing is fitted on the estimates of the second receiver, so no training entry is replayed
    through it. A quick step takes the first capture.
    """
    made = [capture for capture in captures if capture["role"] in decided]
    return made[:1] if quick else made


def adapt_framework_replay(run, tools=framework_tools):
    """The captures of the PUSCH unit of this run through the receiver of the pinned Aerial Framework.

    Each capture of a group that is decided on is replayed as the command research of
    scripts/framework_replay.py replays one: its grids as one stimulus, through the engine of
    each channel filter, imported as observation records and compared with the estimates of
    DeepSig-OCUDU. The windows of both chains are then formed on the estimates of the Framework
    by the functions that form them on those of DeepSig-OCUDU, capture_windows of I-06 and
    scan_capture of I-06.5, on the two arms that those estimates hold: the least squares as the
    stage o2, and the filtered estimate as the stage o3 on the pilot support. The sample sets
    lie below the cell under framework/<filter>, named as those of the PUSCH unit are, and the
    deciders of that unit decide on them with the same frozen artifacts and thresholds.
    """
    fr, controls, cells, dmx, importer, presence_head, scan, cusense, presence = tools()
    from ocudu_cuda_isac.evaluation import domain_matrix as dm
    from ocudu_cuda_isac.evaluation import stage_controls as sc

    plan = fr.resolve(None)
    study = plan["study"]
    if run.cell != study["cell"]:
        raise StageError(f"the study of the Framework is declared at {study['cell']}, and the step names {run.cell}")
    source = run.units / run.step["source_of"] / "job"
    source_cell, out = source / run.cell, run.job / run.cell
    kept = read_json(source / JOB_FILE)["plan"]
    if kept.get("sha256") != dm.sha256_of({key: value for key, value in kept.items() if key != "sha256"}):
        raise StageError(f"{source} holds a plan that does not have the hash it names")
    item = kept["cells"][run.cell]
    tolerance = read_json(ROOT / "experiments/infocom_ws/matrix/matrix.json")["tolerance"]["o1_o2"]
    study_path = ROOT / controls.STUDY
    symbols = {name: cells.load(name)["pusch"]["dmrs"]["symbols"] for name in kept["cells"]}
    protocol = {"protocol": run.protocol["protocol"], "version": run.protocol["version"],
                "resampling": {"seed": run.protocol["resampling"]["seed"], "count": run.protocol["resampling"]["count"]}}
    specs = controls.plan_of(sc.check_study(read_json(study_path)),
                             {"path": controls.shown(study_path), "sha256": controls.digest(study_path)}, kept, protocol,
                             symbols)["cells"][run.cell]["specs"]
    as_built = {arm: read_json(source_cell / "specs" / f"delay_doppler-{arm}.json") for arm in scan.ARMS}
    replayed, table = read_json(source_cell / "replay.json"), read_json(source_cell / "split.json")
    filters, limit = list(run.step.get("filters") or study["filters"]), int(run.step.get("limit") or 0)
    if run.quick:
        filters, limit = [study["default_filter"]], QUICK_OPPORTUNITIES
    captures = framework_captures(replayed["captures"], run.decided, run.quick)
    if not captures:
        raise StageError(f"{source_cell} holds no capture of the groups " + ", ".join(run.decided))
    job = {"schema": FRAMEWORK_SCHEMA, "mode": "quick" if run.quick else "framework", "cell": run.cell,
           "study": {"path": fr.shown(fr.STUDY), "sha256": fr.digest(fr.STUDY)},
           "source": {"unit": run.step["source_of"], "plan_sha256": kept["sha256"]}, "filters": filters, "limit": limit,
           "arms": list(FRAMEWORK_ARMS), "groups": list(run.decided), "campaign": run.facts()}
    job["sha256"] = dm.sha256_of(job)
    open_job(run, job, FRAMEWORK_SCHEMA)
    if (out / FRAMEWORK_RECORD).is_file():
        run.say(f"ws_stage: {run.cell} replay: done ({out / FRAMEWORK_RECORD})")
        return
    began, parts = time.monotonic(), []
    for capture in captures:
        name, role = capture["name"], capture["role"]
        where, scratch = out / "records" / name, out / "parts" / name
        if (where / "capture.json").is_file():
            parts.append(read_json(where / "capture.json"))
            continue
        for stale in (where, scratch):
            if stale.exists():
                run.say(f"ws_stage: {run.cell} {name}: an interrupted attempt was set aside as {set_aside(stale).name}")
        begun, directory = time.monotonic(), source_cell / "records" / name
        held = importer.Capture(directory / presence_head.PLAN, directory / "consumer-o2", directory / "consumer-o3",
                                directory / presence_head.CHANNEL_PLAN)
        imports, pairs, _, _ = fr.replay_capture(plan, held, f"{run.unit['id']}-{name}", where, filters, limit)
        replayed_s, found = time.monotonic() - begun, {}
        context, keys = dmx.Replay(held.channel, held.plan), presence_head.keys_of(held.channel)
        try:
            for chosen in filters:
                archives, target = imports[chosen], scratch / chosen
                windows = dmx.capture_windows(context, archives, item["specs"], table, role, keys, tolerance,
                                              target / "windows", arms=FRAMEWORK_ARMS)
                state = scan.new_state()
                scanned = scan.scan_capture(context, archives, keys, role, table, as_built, specs, state)
                counts = {}
                for tag in sc.ENTRIES:
                    for arm in FRAMEWORK_ARMS:
                        rows = scanned["rows"][tag][arm]
                        counts.setdefault(tag, {})[arm] = len(rows)
                        if rows:
                            presence.write_samples(target / "scan" / f"{tag}-{arm}.jsonl", rows)
                found[chosen] = {"records": {stream: len(archive.records) for stream, archive in archives.items()},
                                 "windows": len(windows["windows"]), "same_windows": windows["same_windows"],
                                 "control": windows["control"], "accounts": windows["accounts"], "scan": counts,
                                 "fidelity": scan.fidelity_record(state)}
        finally:
            context.close()
        part = {"schema": "ws-framework-capture/v1", "name": name, "role": role, "episodes": capture["episodes"],
                "opportunities": capture["opportunities"], "limit": limit, "filters": found, "pairs": pairs,
                "seconds": {"replay": replayed_s, "windows": time.monotonic() - begun - replayed_s}}
        write_once(where / "capture.json", part)
        if not run.step.get("keep_intermediate"):
            # The grids of the stimulus and the estimates as the Framework wrote them are in the import now, by hash.
            for spent in [where / "stimulus" / "grids"] + [where / "replay" / chosen / "est" for chosen in filters]:
                shutil.rmtree(spent, ignore_errors=True)
        parts.append(part)
        run.say(f"ws_stage: {run.cell} {name}: {len(filters)} filter(s), "
                + ", ".join(f"{chosen} {found[chosen]['windows']} windows" for chosen in filters)
                + f", {replayed_s:.0f} s of replay and {part['seconds']['windows']:.0f} s of windows")
    samples = {}
    for chosen in filters:
        base, samples[chosen] = out / FRAMEWORK_DIR / chosen, {"cusense_like": {}, "delay_doppler": {}}
        if base.exists():
            run.say(f"ws_stage: {run.cell}: interrupted sample sets were set aside as {set_aside(base).name}")
        for arm in FRAMEWORK_ARMS:
            for role in run.decided:
                mine = [out / "parts" / part["name"] / chosen for part in parts if part["role"] == role]
                rows, means, counts = dmx.merge_parts([directory / "windows" for directory in mine], "cusense_like", arm)
                path = base / "samples" / "cusense_like" / arm / f"{role}.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                cusense.write_samples(path, rows, means, counts)
                samples[chosen]["cusense_like"].setdefault(arm, {})[role] = {
                    "file": str(path.relative_to(out)), "windows": len(rows),
                    "files": {name.name: cp.file_sha256(name) for name in cusense.sample_files(path)}}
                del rows, means, counts
                for tag in sc.ENTRIES:
                    rows = [row for directory in mine if (directory / "scan" / f"{tag}-{arm}.jsonl").is_file()
                            for row in presence.read_samples(directory / "scan" / f"{tag}-{arm}.jsonl")]
                    entry = {"file": None, "sha256": None, "windows": len(rows)}
                    if rows:
                        path = presence.write_samples(base / "samples" / "delay_doppler" / tag / arm / f"{role}.jsonl",
                                                      rows)
                        entry.update(file=str(Path(path).relative_to(out)), sha256=cp.file_sha256(path))
                    samples[chosen]["delay_doppler"].setdefault(tag, {}).setdefault(arm, {})[role] = entry
    write_once(out / FRAMEWORK_RECORD, {
        "schema": FRAMEWORK_SCHEMA, "index": cp.INDEX, "cell": run.cell, "mode": job["mode"], "plan_sha256": job["sha256"],
        "receiver": "aerial_framework", "filters": filters, "limit": limit, "arms": list(FRAMEWORK_ARMS),
        "groups": list(run.decided), "set": replayed["set"],
        "captures": [{key: part[key] for key in ("name", "role", "episodes", "opportunities", "limit", "seconds")}
                     for part in parts],
        "by_capture": {part["name"]: {"filters": part["filters"], "pairs": part["pairs"]} for part in parts},
        "samples": samples, "seconds": time.monotonic() - began, "host": platform.node(), "utc": utc_now(),
        "label": study.get("labels"), "graded": False,
        "note": "the estimates of the Framework are read by the frozen artifacts of DeepSig-OCUDU at their frozen "
                "thresholds: the least squares as the stage o2, the filtered estimate as the stage o3 on the pilot "
                "support. Nothing is fitted or thresholded on them, and nothing of this replay is a latency"})
    shutil.rmtree(out / "parts", ignore_errors=True)


def baseline_tools():
    """What the unit of the released SRS chain works with: the tools of I-08 and I-08.5 and their evaluators."""
    import run_srs_baseline as tool
    import run_srs_sweep as sweep
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.episodes import srs_baseline as evaluator
    from ocudu_cuda_isac.evaluation import srs_baseline as sb
    from ocudu_cuda_isac.evaluation import srs_sweep as sw
    from ocudu_cuda_isac.sensing import presence

    return tool, sweep, evaluator, sb, sw, presence, dmx


class SweepRuns:
    """What the functions of scripts/run_srs_sweep.py read of a cell, on the export and the traces of this run.

    The cell of that tool reads the kept job of I-08, whose traces hold validation entries. The
    functions that run the SDK's command at an entry and import its windows take the same
    names from this object, which gives them the export and the traces that the stages of
    I-08 wrote for one group of this run.
    """

    def __init__(self, cell, item, study, parent):
        self.cell, self.name, self.directory, self.say = cell, cell.name, cell.directory, cell.say
        self.study, self.parent, self.sdk = study, parent, cell.sdk
        self.resource, self.region = cell.resource, cell.region
        self.member, self.carrier_hz = item["member"]["occasions"], cell.resource["carrier"]["carrier_hz"]
        self.entries, self.kept = item["entries"], self

    def capture(self, case):
        return self.directory / "trace" / case / "srs_iq.trace"

    def members(self, case):
        return self.cell.exported(case)[0]["members"]

    def toa(self, case):
        return self.cell.exported(case)[1]


def frozen_record(path, hasher, what):
    """A record that a kept job froze, held to the hash that it names of itself."""
    record = read_json(path)
    if record.get("sha256") != hasher({key: value for key, value in record.items() if key != "sha256"}):
        raise StageError(f"{path}, {what}, does not have the hash it names: a unit decides at the records that were frozen")
    return record


def without_estimate(source, cell, role):
    """Of the occasions that the SRS unit of this run replayed for one group, those of which its executing backend
    produced no estimate: (the backend, how many, of how many, the parts that hold them)."""
    backend = read_json(Path(source) / JOB_FILE)["plan"]["executing_backend"]
    parts = [part for part in read_json(Path(source) / cell / "replay.json")["parts"] if part["role"] == role]
    return (backend, sum(part["backends"][backend]["dropped"] for part in parts),
            sum(part["occasions"] for part in parts),
            [part["name"] for part in parts if part["backends"][backend]["dropped"]])


def same_counts(mine, kept):
    """Do the decisions of this run on validation entries count as those of the kept job did? None where it kept none."""
    if kept is None:
        return None
    return {"same": mine == kept, "this_run": mine, "kept": kept}


def adapt_baseline(run, tools=baseline_tools):
    """The released SRS chain and the windows of this project's chain on the SRS occasions of this run, for one cell.

    For each group that a decider decides on, the stages export, trace and shipped of
    scripts/run_srs_baseline.py (I-08) run as they are on the occasions that the SRS unit of
    this run left: the SDK's own writer and the SDK's own command, in its own environment.
    Nothing is searched. The arm at_point runs at the value of cfar.pfa that the kept job of
    I-08 froze on its validation negatives, and each further interval of the sweep at the two
    values that the kept job of I-08.5 froze for it, by the functions of those tools. An entry
    that the kept job holds as blocked, or a target that its search did not meet, stays so.
    The shipped detection file at the interval of at_point and the two controls of the SDK's
    timing correction, which the kept job of I-08 describes beside its arms, run at the values
    that job holds for them, and each interval of the sweep states its counts by noise level
    and clutter state. The windows of this project's chain are formed for the same group by
    the function of the evaluator, with the specifications of both plans, and the frozen heads
    decide on them in the next step. On validation entries the counts of the SDK are laid
    beside the kept ones.
    """
    tool, sweep, evaluator, sb, sw, presence, dmx = tools()
    plan, study, _ = tool.resolve(None, run.quick)
    plan = campaign_plan(plan, run, sb.sha256_of)
    open_job(run, plan, tool.JOB_SCHEMA)
    kept, swept = run.kept() / run.cell, run.kept(run.step["sweep"]) / run.cell
    sweep_plan, sweep_study, parent, _, present = sweep.resolve(None, run.kept(), False)
    if not present:
        raise StageError(f"the kept job of I-08 in {run.kept()} is not the job that the study of I-08.5 names")
    if not tool.Sdk(study).python.is_file():
        raise StageError(f"the environment {study['sdk']['environment']} is not made: make baseline-env")
    source = run.units / run.step["source_of"] / "job"
    # A replay of this run may hold an occasion of which the forced device path produced no estimate. The pin's other
    # backend estimated the same grid: its time of arrival stands in, counted, up to a declared share of a group.
    tool.TOA_FALLBACK = True
    # A run of the SDK that failed on its device is no record of a unit: a new start makes it again (rule 33).
    tool.RUN_AGAIN = True
    share = float(run.step.get("toa_fallback_share", TOA_FALLBACK_SHARE))
    tool.ensure_verified(study, run.job, run.say)
    point = frozen_record(kept / tool.RECORDS["point"], sb.sha256_of, "the record of at_point of I-08")
    kept_detect, swept_detect = read_json(kept / tool.RECORDS["detect"]), read_json(swept / sweep.RECORDS["detect"])
    swept_point = read_json(swept / sweep.RECORDS["point"])
    item = sweep_plan["cells"][run.cell]
    specs = dict(plan["cells"][run.cell]["specs"][sb.STAGE])
    specs.update({entry["tag"]: entry["spec"] for entry in item["entries"].values() if not entry["kept"]})
    for role in run.decided:
        cell = tool.Cell(dict(plan, group=role), study, run.cell, run.job / role, source, run.say)
        out = cell.directory
        if (out / BASELINE_RECORD).is_file():
            run.say(f"ws_stage: {run.cell} {role}: done ({out / BASELINE_RECORD})")
            continue
        out.mkdir(parents=True, exist_ok=True)
        began, of_kept = time.monotonic(), role == "validation" and not run.quick
        try:
            # What the SRS unit holds is read before anything is exported from it: beyond the share nothing is written.
            backend, dropped, total, names = without_estimate(source, run.cell, role)
            if dropped > share * total:
                raise StageError(f"{run.cell} {role}: the unit {run.step['source_of']} holds no estimate of the backend "
                                 f"{backend} for {dropped} of {total} occasions of this group, in the part(s) "
                                 f"{', '.join(names[:6])}: more than the share {share:g} that the time of arrival of the "
                                 "other backend may fill, so nothing is exported from it. In a rehearsal the launches of "
                                 "that unit that dropped are made again by: python scripts/run_workshop.py run --entries "
                                 f"validation --again {run.step['source_of']}")
            held = cell.record("export")
            if held.is_file():
                before = (read_json(held).get("time_of_arrival") or {}).get("from_the_other_backend") or {}
                if before.get("occasions", 0) > share * before.get("of", 0):
                    # An earlier start exported an SRS record that was not one to fill, and stopped behind it.
                    moved = set_aside(held, "replaced")
                    run.say(f"ws_stage: {run.cell} {role}: the export of an earlier start filled {before['occasions']} of "
                            f"{before['of']} occasions from the other backend: its record was set aside as {moved.name}, "
                            "and the occasions are exported again from what the SRS unit holds now")
            run_stages(run, tool, cell, ["export"], cell.record, lambda stage: tool.RUNNERS[stage](cell))
            arrival = read_json(cell.record("export")).get("time_of_arrival") or {}
            filled = arrival.get("from_the_other_backend") or {}
            if filled.get("occasions"):
                run.say(f"ws_stage: {run.cell} {role}: the backend {arrival.get('backend')} produced no estimate of "
                        f"{filled['occasions']} of {filled['of']} occasions, {', '.join(filled['first'][:4])} among them: "
                        f"their time of arrival is that of the backend {filled['backend']} of the pin on the same grid")
                if filled["occasions"] > share * filled["of"]:
                    raise StageError(f"{run.cell} {role}: the device path produced no estimate of {filled['occasions']} of "
                                     f"{filled['of']} occasions of the SRS unit of this run, more than the share "
                                     f"{share:g} that the time of arrival of the other backend may fill: the SRS record of "
                                     f"the unit {run.step['source_of']} is replayed again before it is read")
            run_stages(run, tool, cell, ["trace", "shipped"], cell.record, lambda stage: tool.RUNNERS[stage](cell))
            shipped = read_json(cell.record("shipped"))
            arms = {"as_shipped": {"state": shipped["state"], "reason": shipped["reason"], "detection": shipped["detection"],
                                   "interval": shipped["interval"]}}
            if point["state"] == "decided":
                found = tool.both_cases(cell, "at_point", "at_point", point["search"]["pfa"])
                arms["at_point"] = dict(found, state="decided", baseline_record_sha256=point["sha256"],
                                        kept_counts=same_counts(found["detection"], (kept_detect["arms"].get("at_point")
                                                                                     or {}).get("detection"))
                                        if of_kept else None)
            else:
                arms["at_point"] = {"state": "blocked", "reason": point["reason"], "baseline_record_sha256": point["sha256"]}
            # What the kept job describes beside the arms, at the values it holds for them: the shipped detection file at
            # the interval of at_point, and the controls of the SDK's timing correction. None is an arm of a pair.
            beside = dict(tool.both_cases(cell, "at_point", "shipped_file", point["search"]["steps"][0]["pfa"]),
                          what=study["points"]["shipped_file"])
            beside["kept_counts"] = same_counts(beside["detection"], ((kept_detect.get("points") or {}).get("shipped_file")
                                                                      or {}).get("detection")) if of_kept else None
            controls = {}
            for control in study["controls"]:
                held = (kept_detect.get("controls") or {}).get(control["id"]) or {}
                value = (held.get("operating_point") or {}).get("pfa")
                if not (held.get("operating_point") or {}).get("met") or value is None:
                    controls[control["id"]] = {"state": "blocked", "added_flags": control["flags"], "arm_of_a_pair": False,
                                               "reason": "the kept job met the rule of the operating point at no value of "
                                                         "cfar.pfa for this control, and nothing is searched here"}
                    continue
                found = tool.both_cases(cell, control["id"], control["id"], value, control["flags"])
                controls[control["id"]] = dict(found, state="decided", what=control["what"], added_flags=control["flags"],
                                               arm_of_a_pair=False,
                                               kept_counts=same_counts(found["detection"], held.get("detection"))
                                               if of_kept else None)
            runs, entries = SweepRuns(cell, item, sweep_study, parent), {}
            for tag, entry in item["entries"].items():
                if entry["kept"]:
                    continue
                state = swept_point["entries"][tag]
                entries[tag] = {"state": state["state"], "occasions": entry["occasions"], "targets": {},
                                "baseline_record_sha256": state["record"]["sha256"]}
                if state["state"] != "decided":
                    entries[tag]["reason"] = state.get("reason")
                    continue
                record = frozen_record(swept / "entries" / tag / sweep.ENTRY_FILE, sb.sha256_of,
                                       f"the record of the entry {tag} of I-08.5")
                for name in sw.TARGETS:
                    if not record["operating_points"][name]["met"]:
                        entries[tag]["targets"][name] = None
                        continue
                    decisions, flags, made = sweep.decided_at(runs, entry, record, name)
                    path = sweep.write_lines(out / "decisions" / f"{tag}-{name}.jsonl", decisions)
                    counts = sw.counts_of(decisions)
                    kept_target = ((swept_detect["entries"].get(tag) or {}).get("targets") or {}).get(name) or {}
                    entries[tag]["targets"][name] = {
                        "pfa": record["pfa"][name], "flags": flags, "detection": counts,
                        "by_condition": sweep.condition_counts(runs, decisions),
                        "decisions": {"file": f"decisions/{tag}-{name}.jsonl", "sha256": cp.file_sha256(path),
                                      "lines": len(decisions)},
                        "runs": {case: {key: made[case][key] for key in ("status", "seconds", "log", "results")}
                                 for case in made},
                        "kept_counts": same_counts(counts, kept_target.get("detection")) if of_kept else None}
            where = out / "chain"
            if where.exists():
                run.say(f"ws_stage: {run.cell} {role}: interrupted windows were set aside as {set_aside(where).name}")
            windows, account, _ = evaluator.windows(cell.source(), cell.rows(role), specs, cell.resource,
                                                    cell.item["set"], sb.STAGE)
            chain = {}
            for tag, samples in windows.items():
                path = presence.write_samples(where / "samples" / tag / f"{role}.jsonl", samples)
                chain[tag] = {"file": str(Path(path).relative_to(out)), "sha256": cp.file_sha256(path),
                              "windows": len(samples), "account": account[tag]}
        finally:
            cell.close()
        differ = [name for name, arm in list(arms.items()) + [("shipped_file", beside)] + list(controls.items())
                  + [(f"{tag} {name}", target) for tag, entry in entries.items()
                     for name, target in entry["targets"].items() if target]
                  if (arm.get("kept_counts") or {}).get("same") is False]
        write_once(out / BASELINE_RECORD, {
            "schema": BASELINE_SCHEMA, "index": cp.INDEX, "unit": run.unit["id"], "cell": run.cell, "group": role,
            "entries": run.entries, "protocol_seal": run.seal, "quick": run.quick, "plan_sha256": plan["sha256"],
            "set": cell.item["set"], "source": {"unit": run.step["source_of"]}, "sdk": dict(plan["sdk"]),
            "kept": {"baseline": str(kept.relative_to(ROOT)), "sweep": str(swept.relative_to(ROOT))},
            "time_of_arrival": arrival,
            "arms": arms, "points": {"shipped_file": beside}, "controls": controls, "intervals": entries, "chain": chain,
            "counts_that_differ_from_the_kept_job": differ,
            "searched": False, "seconds": time.monotonic() - began, "host": platform.node(), "utc": utc_now(),
            "graded": bool(run.found["graded"] and role == "held_out"),
            "note": "nothing is searched or fitted: the SDK's command runs at the values of cfar.pfa that the kept jobs "
                    "froze on their validation negatives, and the windows of this project's chain wait for its frozen heads"})
        present_, absent = (arms["at_point"].get("detection") or {}).get("target_present"), \
            (arms["at_point"].get("detection") or {}).get("target_absent")
        run.say(f"ws_stage: {run.cell} {role}: at_point "
                + (f"{present_['detected']} of {present_['eligible']} detected and {absent['alerts']} of "
                   f"{absent['eligible']} alerts" if present_ else "blocked")
                + f"; {sum(1 for entry in entries.values() for target in entry['targets'].values() if target)} runs of the "
                  f"further intervals; windows of {', '.join(sorted(chain))}"
                + (f"; THE COUNTS OF {', '.join(differ)} DIFFER FROM THOSE OF THE KEPT JOB" if differ else ""))


def runtime_tools():
    """What the runtime pair of F5 works with: the receipt of the sensing core, its evaluator and the two sensors."""
    import native_core
    from ocudu_cuda_isac.episodes import sense_core as evaluator
    from ocudu_cuda_isac.sensing import cusense, obs

    return native_core, evaluator, cusense, obs


def fed_live(sensor, feed, ready, log, feed_log, timeout_ms, env=None):
    """One sensor on a ring that sense_feed fills at the pace of the slots. Returns (status of the sensor, of the feed).

    The sensor is started first and says when it is warm; the producer starts behind that, as
    the live cases of Sprint 3.6 and of I-06 start it. A sensor that is not warm in its time is
    stopped, and the feed is not started.
    """
    with open(log, "wb") as stream:
        process = subprocess.Popen([str(word) for word in sensor], stdout=stream, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + timeout_ms / 1000.0
            while not Path(ready).exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            if not Path(ready).exists():
                process.kill()
                process.wait()
                return 125, None
            fed = subprocess.run([str(word) for word in feed], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 timeout=RUNTIME_TIMEOUT_S, check=False)
            Path(feed_log).write_bytes(fed.stdout)
            try:
                return process.wait(timeout=RUNTIME_TIMEOUT_S), fed.returncode
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                return 124, fed.returncode
        except BaseException:
            process.kill()
            process.wait()
            raise


def last_report(path):
    """The report that a tool printed as the last line of its log, or what the log holds in place of one."""
    try:
        return json.loads(Path(path).read_text(encoding="ascii", errors="replace").strip().splitlines()[-1])
    except (OSError, ValueError, IndexError):
        return {"problem": "the tool printed no report"}


def adapt_runtime(run, tools=runtime_tools, live=fed_live):
    """The deployed sensor of I-06 alone on the device through both of its runtimes, on the captures of this run.

    The native core and the reference sensor read the same records of the stage o3 from a ring
    that sense_feed fills at the pace of the slots of the cell, one behind the other: the live
    case of Sprint 3.6, which stated the two runtimes on the demonstration at demo_20mhz, on
    every capture of the PUSCH unit of this run at the cell of the step, for the groups that a
    decider decides on. The artifact is the deployed entry of the kept job of I-06 and the
    engine the one that its stage export built on this host. No receiver runs beside the
    sensor. A record that a runtime could not take in time is a counted drop of its producer,
    and is kept with the line. A runtime that does not run at a cell is written with what it
    said, and the step fails: a cell that cannot run is blocked by what a run showed.
    """
    native_core, evaluator, cusense, obs = tools()
    settings = read_json(ROOT / "experiments/infocom_ws/matrix/matrix.json")["export"]
    kept = run.kept() / run.cell
    exported = read_json(kept / KEPT_EXPORT)
    artifact_dir = kept / exported["artifact"]["directory"] / "artifact"
    engine_dir = kept / exported["engine"]["directory"]
    sha256 = run.held(exported["artifact"]["id"], exported["artifact"]["sha256"])
    cusense.open_artifact(artifact_dir, sha256)
    receipt = native_core.verified_receipt(ROOT / settings["core_build"])
    missing = [name for name in ("sense_host", "sense_feed") if name not in receipt["executables"]]
    if missing or not receipt.get("tensorrt"):
        raise StageError("the build of the sensing core holds no TensorRT backend or no " + (missing or ["engine"])[0]
                         + ". Build it: python scripts/native_core.py build --tensorrt on")
    host, feeder = (Path(receipt["executables"][name]["path"]) for name in ("sense_host", "sense_feed"))
    source = run.units / run.step["source_of"] / "job"
    slot_us = int(read_json(source / JOB_FILE)["plan"]["cells"][run.cell]["slot_us"])
    captures = [capture for capture in read_json(source / run.cell / "replay.json")["captures"]
                if capture["role"] in run.decided]
    captures = captures[:1] if run.quick else captures
    if not captures:
        raise StageError(f"{source / run.cell} holds no capture of the groups " + ", ".join(run.decided))
    out, timing = run.job / run.cell, settings["live"]
    if (out / RUNTIME_RECORD).is_file():
        run.say(f"ws_stage: {run.cell} runtime: done ({out / RUNTIME_RECORD})")
        return
    if out.exists():
        run.say(f"ws_stage: {run.cell}: an interrupted attempt was set aside as {set_aside(out).name}")
    made, problems = [], []
    for capture in captures:
        name, role = capture["name"], capture["role"]
        archive, where = source / run.cell / "records" / name / "consumer-o3", out / name
        where.mkdir(parents=True)
        offered = len(obs.open_archive(archive).records) * timing["repeat"]
        socket = where / "obs.sock"
        feed = [feeder, "--archive", archive, "--socket", socket, "--slots", timing["ring_slots"], "--slot-us", slot_us,
                "--repeat", timing["repeat"], "--pace", "slots"]
        sensors = {
            "native": ([host, "--artifact", artifact_dir, "--device", "cuda", "--engine", "tensorrt", "--engine-dir",
                        engine_dir, "--expect-sha256", sha256, "--socket", socket, "--output-dir", where / "native",
                        "--evidence", "timed", "--wait", timing["wait"], "--ready-file", where / "native-ready.json",
                        "--budget-us", ",".join(str(value) for value in timing["budget_us"]), "--capacity", offered + 64,
                        "--lines", 2 * offered + 1024, "--windows", offered + 64], None),
            "reference": ([sys.executable, "-m", "ocudu_cuda_isac.sensing.cusense", "follow", "--socket", socket,
                           "--artifact", artifact_dir, "--output-dir", where / "reference", "--wait", timing["wait"],
                           "--ready-file", where / "reference-ready.json", "--device", "cuda"],
                          dict(os.environ, PYTHONPATH=str(ROOT / "src")))}
        found = {}
        for runtime, (command, env) in sensors.items():
            (where / runtime).mkdir()
            status, fed = live(command, feed, where / f"{runtime}-ready.json", where / f"{runtime}.log",
                               where / f"{runtime}-feed.log", timing["ready_timeout_ms"], env)
            if status != 0 or fed != 0:
                found[runtime] = {"problem": f"the sensor ended with status {status} and sense_feed with {fed} "
                                             f"({where / (runtime + '.log')})"}
                problems.append(f"{name} {runtime}: {found[runtime]['problem']}")
                continue
            try:
                output = cusense.open_output(where / runtime)
                rows = None if runtime == "native" else \
                    obs.open_archive(where / "reference" / "windows" / "records").report["records"]
                found[runtime] = dict(evaluator.latency(output, rows, "ready_is_last_sample"),
                                      windows=len(output.scored), feed=last_report(where / f"{runtime}-feed.log"))
            except (cusense.CuSenseError, obs.ObsError, evaluator.SenseCoreError, OSError, KeyError, ValueError) as error:
                found[runtime] = {"problem": f"{type(error).__name__}: {error}"}
                problems.append(f"{name} {runtime}: {found[runtime]['problem']}")
        whole = all("problem" not in found[runtime] for runtime in sensors)
        made.append({"capture": name, "role": role, "offered": offered, "native": found["native"],
                     "reference": found["reference"],
                     "comparison": evaluator.speedup(found["native"], found["reference"]) if whole else None})
        said = [f"{runtime} {found[runtime]['cusense_boundary']['p50_us']:.0f} us in the median over "
                f"{found[runtime]['windows']} windows" if "problem" not in found[runtime] else f"{runtime} did not run"
                for runtime in sensors]
        run.say(f"ws_stage: {run.cell} {name}: by the cuSense boundary, " + ", ".join(said) + f", {offered} offered records")
    write_once(out / RUNTIME_RECORD, {
        "schema": RUNTIME_SCHEMA, "index": cp.INDEX, "unit": run.unit["id"], "cell": run.cell, "entries": run.entries,
        "groups": list(run.decided), "artifact": exported["artifact"], "engine": exported["engine"],
        "definitions": evaluator.DEFINITIONS, "offered": dict(timing, slot_us=slot_us, pace="slots"),
        "captures": made, "problems": problems,
        "arm": "the sensor alone on the device: no receiver runs, and the records of each capture are published on a ring "
               "at the pace of their slots, for each runtime in turn",
        "pooled_by": "the reduction of I-17, from the decisions of every capture: this record states each capture alone",
        "host": platform.node(), "utc": utc_now(), "graded": False})
    if problems:
        raise StageError(f"{run.cell}: " + "; ".join(problems[:4]))


def adapt_m3_session(run):
    """One session of scripts/run_m3.py (I-13) in the state the station is in, kept below the attempt of this run."""
    import run_m3 as tool

    ctx = tool.context_of(argparse.Namespace(), "quick" if run.quick else "session")
    ctx.home = run.job
    record, call = tool.run_session(ctx)
    done, missing = tool.whole(record, ctx.study)
    if not done or call["refusal"] is not None:
        raise StageError(f"the session {record['session']} is not whole: "
                         + "; ".join(missing + ([str(call["refusal"])] if call["refusal"] is not None else [])))
    write_once(run.job / "session.json", {"schema": "ws-station-session/v1", "session": record["session"],
                                          "state": ctx.state, "kind": ctx.kind,
                                          "directory": str(ctx.directory.relative_to(run.job)), "utc": utc_now()})


STAGES = {"stage_matrix": adapt_stage_matrix, "stage_controls": adapt_stage_controls,
          "source_stage": adapt_source_stage, "further_stage": adapt_further_stage,
          "context_matrix": adapt_context_matrix, "framework_replay": adapt_framework_replay,
          "runtime": adapt_runtime, "baseline": adapt_baseline, "m3_session": adapt_m3_session}


# ---------------------------------------------------------------- the frozen artifacts decide
class Decision:
    """What one decide step writes for one cell: a file of scores per artifact and group, and the summary."""

    def __init__(self, run, adapter):
        self.run, self.adapter = run, adapter
        step = getattr(run, "step", None) or {}
        # A step that reads the estimates of a second receiver names itself, and marks every file of scores.
        self.label, self.tags = step.get("label"), dict(step.get("tags") or {})
        self.directory = run.job / run.cell / "decide" / (adapter + (f"-{self.label}" if self.label else ""))
        self.allowed = int(run.lists["tolerances"]["tie_windows"])
        self.tolerance = cp.tolerance_of(run.lists, adapter)
        self.lines, self.parity, self.began = [], [], time.monotonic()

    def done(self):
        """Was this step decided by an earlier start? Its windows are held again to those of the kept job."""
        path = self.directory / SUMMARY_FILE
        if path.is_file():
            apart = [row for row in read_json(path)["parity"]["rows"] if not self.joined(row)]
            if apart and not self.run.quick:
                raise StageError(self.left(apart[0], path))
            self.run.say(f"ws_stage: {self.run.cell} decide {self.adapter}: done")
            return True
        if self.directory.exists():
            moved = set_aside(self.directory)
            self.run.say(f"ws_stage: {self.run.cell} decide {self.adapter}: an interrupted attempt was set aside as "
                         f"{moved.name}")
        return False

    @staticmethod
    def joined(row):
        """Are the validation windows of a row those of the kept job, every one and no other?"""
        return bool(row["joined"]) and row["held_by_one_side"] == 0

    def left(self, row, path):
        return (f"{self.run.cell}: the validation windows of {row['id']} on {row['arm']} are not those of its kept job: "
                f"{row['joined']} are held by both and {row['held_by_one_side']} by one side alone. The windows that "
                f"this run formed are not those the artifact was frozen on ({path})")

    def add(self, name, artifact, arm, role, windows, labels, pairs, scores, threshold, threshold_from, kept=None,
            extra=None):
        """The scores of one artifact on one arm and group at one frozen threshold, as a file and a line."""
        found = cp.decisions_of(scores, labels, threshold, self.allowed)
        record = {"schema": cp.SCORES_SCHEMA, "index": cp.INDEX, "unit": self.run.unit["id"], "cell": self.run.cell,
                  "adapter": self.adapter, "artifact": artifact, "arm": arm, "group": role, "entries": self.run.entries,
                  "graded": bool(self.run.found["graded"] and role == "held_out"), "protocol_seal": self.run.seal,
                  "threshold": threshold, "threshold_from": threshold_from, "tie": "a score equal to its threshold is no alert",
                  "windows": list(windows), "labels": list(labels), "pairs": list(pairs), "scores": list(scores),
                  "decisions": found}
        record.update(extra or {})
        record.update(self.tags)
        path = write_once(self.directory / f"{name}-{arm}-{role}.json", record)
        line = {"id": artifact["id"], "sha256": artifact["sha256"], "arm": arm, "role": role, "threshold": threshold,
                "file": str(path.relative_to(self.run.job)), "sha256_of_file": cp.file_sha256(path)}
        line.update({key: found[key] for key in ("windows", "ties", "strict", "inclusive", "depends", "reported_by",
                                                 "target_present", "target_absent", "detected", "false_alarms",
                                                 "without_a_score")})
        self.lines.append(line)
        if kept is not None and role == "validation" and not self.tags:
            self.parity.append(cp.parity_of(artifact["id"], arm, windows, scores, kept["windows"], kept["scores"],
                                            self.tolerance, threshold))

    def close(self, facts=None):
        beyond = [item for item in self.parity if not item["within"]]
        apart = [item for item in self.parity if not self.joined(item)]
        summary = {"schema": DECIDE_SCHEMA, "index": cp.INDEX, "unit": self.run.unit["id"], "cell": self.run.cell,
                   "adapter": self.adapter, "entries": self.run.entries, "groups": list(self.run.decided),
                   "protocol_seal": self.run.seal, "quick": self.run.quick, "artifacts": self.lines,
                   "parity": {"tolerance": self.tolerance, "compared": len(self.parity), "beyond": len(beyond),
                              "largest_difference": max((item["largest_difference"] for item in self.parity
                                                         if item["largest_difference"] is not None), default=None),
                              "what": "the validation scores of this run against those that the kept job wrote for the "
                                      "same windows", "rows": self.parity},
                   "seconds": time.monotonic() - self.began, "host": platform.node(), "utc": utc_now(), "graded": False}
        summary.update(facts or {})
        summary.update(label=self.label, tags=self.tags)
        write_once(self.directory / SUMMARY_FILE, summary)
        depends = sum(line["reported_by"] != "count" for line in self.lines)
        self.run.say(f"ws_stage: {self.run.cell} decide {self.adapter}: {len(self.lines)} rows of scores; {depends} depend "
                     f"on the reading of a tie by more than {self.allowed} window(s); {len(beyond)} of {len(self.parity)} "
                     f"validation rows lie beyond {self.tolerance:g} of the kept scores")
        # A score that differs is recorded with its row and held at the freeze, where the tolerance of the lists is set
        # from what the whole rehearsal showed. Windows that are not those of the kept job stop the step here.
        if apart and not self.run.quick:
            raise StageError(self.left(apart[0], self.directory / SUMMARY_FILE))


def set_aside(path, word="interrupted"):
    """Rename what an interrupted attempt left, with the suffix .interrupted-N, or a record that a new start of its
    stage replaces, with the word that is given. It stays."""
    path = Path(path)
    number = 1
    while path.with_name(f"{path.name}.{word}-{number}").exists():
        number += 1
    moved = path.with_name(f"{path.name}.{word}-{number}")
    path.rename(moved)
    return moved


def decide_cnn(run):
    """Every frozen artifact of the cuSense-like chain of I-06 on every arm of its support, at its frozen threshold."""
    from ocudu_cuda_isac.episodes import domain_matrix as evaluator
    from ocudu_cuda_isac.sensing import cusense

    made = Decision(run, "cnn")
    if made.done():
        return
    kept, here = run.kept() / run.cell, place_of(run)
    device = read_json(ROOT / "experiments/infocom_ws/matrix/matrix.json")["export"]["score_device"]
    fits = [fit for fit in read_json(kept / "fits.json")["fits"] if fit["chain"] == "cusense_like"]
    if run.quick:
        fits = fits[:1]
    models = {}
    for fit in fits:
        tested = read_json(kept / "scores" / "cusense_like" / fit["arm"] / f"seed-{fit['seed']}.json")["tested"]
        run.held(fit["id"], fit["artifact_sha256"])
        model = cusense.Model(cusense.open_artifact(kept / fit["directory"] / "artifact", fit["artifact_sha256"]), device)
        models[fit["id"]] = (fit, model, tested)
    for arm in arms_of(run, sorted({arm for _, _, tested in models.values() for arm in tested})):
        for role in run.decided:
            samples = cusense.read_samples(here / "samples" / "cusense_like" / arm / f"{role}.jsonl")
            rows = samples.rows
            for name, (fit, model, tested) in models.items():
                if arm not in tested:
                    continue
                logits, errors = evaluator.score_cnn(model, samples)
                frozen = arm == fit["arm"]
                threshold = fit["threshold"]["logit"] if frozen else tested[arm]["threshold"]
                artifact = {"id": fit["id"], "sha256": fit["artifact_sha256"], "chain": "cusense_like",
                            "trained_on": fit["trained_on"], "support": fit["support"], "seed": fit["seed"]}
                made.add(name, artifact, arm, role, [row["window"] for row in rows], [row["label"] for row in rows],
                         [row["pair"] for row in rows], logits, float(threshold),
                         "the threshold that the fit froze on this arm" if frozen else
                         "the threshold of this pairing in the scores of the kept job, computed there on the validation "
                         "negatives of the arm read",
                         {"windows": tested[arm]["windows"], "scores": tested[arm]["logits"]},
                         {"errors_m": errors})
            del samples
    made.close({"device": device, "kept": str(kept.relative_to(ROOT))})


def decide_linear(run):
    """Every frozen linear head of I-06.5 on the windows that the scan of this run formed, at its two thresholds."""
    import stage_controls as tool
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.evaluation import domain_matrix as dm
    from ocudu_cuda_isac.evaluation import stage_controls as sc
    from ocudu_cuda_isac.sensing import presence

    made = Decision(run, "linear")
    if made.done():
        return
    kept, here = run.kept() / run.cell, place_of(run)
    heads = read_json(kept / tool.RECORDS["fit"])["fits"]
    rows_of = {row["id"]: row for row in read_json(kept / tool.RECORDS["rows"])["rows"]}
    short = dm.CELL_SHORT[run.cell]

    def stages_of(fit):
        return [stage for stage in (sc.FITTED if fit["window"] == sc.RECORD_ENTRY else (fit["trained_on"],))
                if arms_of(run, [dm.SHORT[stage]])]
    heads = [fit for fit in heads if stages_of(fit)]
    if run.quick:
        heads = heads[:1]
    for fit in heads:
        tag, trained = fit["window"], fit["trained_on"]
        run.held(fit["id"], fit["artifact_sha256"])
        head = presence.open_artifact(kept / fit["directory"] / "artifact", fit["artifact_sha256"])
        scores_kept = read_json(kept / "scores" / "delay_doppler" / tag / f"{fit['arm']}.json")["tested"]
        for stage in stages_of(fit):
            arm = dm.SHORT[stage]
            identifier = sc.row_id(short, "delay_doppler", tag, trained, stage)
            if identifier not in rows_of:
                raise StageError(f"{run.cell}: the kept job of I-06.5 holds no row {identifier}, whose threshold this "
                                 "head decides at")
            seed = rows_of[identifier]["seeds"][0]
            for role in run.decided:
                samples = presence.read_samples(here / "samples" / "delay_doppler" / tag / arm / f"{role}.jsonl")
                logits = dmx.score_dd(head, samples)
                artifact = {"id": fit["id"], "sha256": fit["artifact_sha256"], "chain": "delay_doppler",
                            "trained_on": trained, "window": tag, "row": identifier}
                made.add(f"{tag}-{fit['arm']}", artifact, arm, role, [row["window"] for row in samples],
                         [row["label"] for row in samples], [row["pair"] for row in samples], logits,
                         float(seed["threshold"]["logit"]),
                         f"the threshold of the row {identifier} of the kept job at the target of rule 2",
                         {"windows": scores_kept[arm]["windows"], "scores": scores_kept[arm]["logits"]},
                         {"threshold_common": float(seed["common"]["threshold"]["logit"]),
                          "decisions_common": cp.decisions_of(logits, [row["label"] for row in samples],
                                                              float(seed["common"]["threshold"]["logit"]), made.allowed)})
    made.close({"kept": str(kept.relative_to(ROOT))})


def decide_statistics(run):
    """The three statistics of the frozen templates of I-06.5 on the windows of every arm of the control."""
    import stage_controls as tool
    from ocudu_cuda_isac.evaluation import domain_matrix as dm
    from ocudu_cuda_isac.evaluation import stage_controls as sc
    from ocudu_cuda_isac.sensing import cusense
    from ocudu_cuda_isac.sensing import template_control as control

    made = Decision(run, "statistics")
    if made.done():
        return
    kept, here = run.kept() / run.cell, place_of(run)
    arms = read_json(kept / tool.RECORDS["control"])["arms"]
    rows_of = {row["id"]: row for row in read_json(kept / tool.RECORDS["rows"])["rows"]}
    short = dm.CELL_SHORT[run.cell]
    for arm in (arms_of(run, sc.CONTROL_ARMS)[:1] if run.quick else arms_of(run, sc.CONTROL_ARMS)):
        found, stage = arms[arm], sc.ARM_STAGE[arm]
        support = dm.DEPLOYED_SUPPORT if arm.endswith("-deployed") else dm.PAIRED_SUPPORT
        run.held(f"ws-{short}-templates-{arm}", found["templates_sha256"])
        _, templates = control.open_templates(kept / found["directory"], found["templates_sha256"])
        scores_kept = read_json(kept / found["scores"]["file"])
        for role in run.decided:
            samples = cusense.read_samples(here / "samples" / "cusense_like" / arm / f"{role}.jsonl")
            scores, nearest = control.score(samples.means, samples.counts, templates, found["delay"]["bin"])
            rows = samples.rows
            for statistic in sc.STATISTICS:
                identifier = sc.row_id(short, sc.CONTROL_CHAIN, sc.ONE_PERIOD, stage, stage, support, statistic)
                if identifier not in rows_of:
                    raise StageError(f"{run.cell}: the kept job of I-06.5 holds no row {identifier}, whose threshold "
                                     "this statistic decides at")
                seed = rows_of[identifier]["seeds"][0]
                artifact = {"id": f"ws-{short}-templates-{arm}", "sha256": found["templates_sha256"],
                            "chain": sc.CONTROL_CHAIN, "statistic": statistic, "trained_on": stage, "row": identifier}
                made.add(statistic, artifact, arm, role, [row["window"] for row in rows], [row["label"] for row in rows],
                         [row["pair"] for row in rows], [float(value) for value in scores[statistic]],
                         float(seed["threshold"]["logit"]),
                         f"the threshold of the row {identifier} of the kept job at the target of rule 2",
                         {"windows": scores_kept["windows"], "scores": scores_kept["statistics"][statistic]},
                         {"threshold_common": float(seed["common"]["threshold"]["logit"]),
                          "nearest": list(nearest) if statistic != "template_energy" else None})
            del samples
    made.close({"kept": str(kept.relative_to(ROOT))})


def decide_linear_sources(run):
    """The frozen head of each further source of I-09 on the windows that this run formed for it."""
    import further_stage as tool
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.evaluation import further_sources as fs
    from ocudu_cuda_isac.sensing import presence

    made = Decision(run, "linear_sources")
    if made.done():
        return
    kept, here = run.kept() / run.cell, run.left_by() / run.cell
    blocked = {}
    for source in fs.SOURCES:
        chain = read_json(kept / source / tool.RECORDS["chain"])
        windows = read_json(here / source / "campaign" / "windows.json")
        if chain["state"] != "fitted" or windows["state"] != "formed":
            blocked[source] = chain.get("reason") or windows.get("reason")
            continue
        head_of = chain["head"]
        run.held(head_of["id"], head_of["artifact_sha256"])
        head = presence.open_artifact(kept / source / head_of["directory"] / "artifact", head_of["artifact_sha256"])
        scores_kept = read_json(kept / source / chain["scores"]["file"])
        for role in run.decided:
            samples = presence.read_samples(here / source / "campaign" / "samples" / f"{role}.jsonl")
            logits = dmx.score_dd(head, samples)
            artifact = {"id": head_of["id"], "sha256": head_of["artifact_sha256"], "chain": fs.CHAIN, "source": source,
                        "trained_on": fs.READ_STAGE}
            made.add(source, artifact, "o2", role, [row["window"] for row in samples], [row["label"] for row in samples],
                     [row["pair"] for row in samples], logits, float(head_of["threshold"]["logit"]),
                     "the threshold that the fit of the kept job froze on its validation windows",
                     {"windows": scores_kept["windows"], "scores": scores_kept["logits"]})
        if run.quick:
            break
    made.close({"kept": str(kept.relative_to(ROOT)), "blocked": blocked})


def decide_linear_srs(run, tools=baseline_tools):
    """The frozen heads of this project's chain on SRS, those of I-08 and of the sweep of I-08.5, on the windows of this run.

    A head of I-08 decides at the threshold that its fit froze. A head of the sweep decides at
    both of its thresholds, that of the target its entry resolves and that of the common
    target, as two rows. The head of 32 occasions is that of I-08, which the sweep read and
    did not fit again.
    """
    tool, sweep, evaluator, sb, sw, presence, dmx = tools()
    made = Decision(run, "linear_srs")
    if made.done():
        return
    kept, swept, here = run.kept() / run.cell, run.kept(run.step["sweep"]) / run.cell, run.left_by()
    heads = [(kept, head, {"entry": head["threshold"]}) for head in read_json(kept / tool.RECORDS["chain"])["heads"]]
    heads += [(swept, head, head["thresholds"]) for head in read_json(swept / sweep.RECORDS["chain"])["heads"]
              if not head["kept"]]
    for root, head_of, thresholds in heads:
        tag = head_of["window"]
        run.held(head_of["id"], head_of["artifact_sha256"])
        head = presence.open_artifact(root / head_of["directory"] / "artifact", head_of["artifact_sha256"])
        scores_kept = read_json(root / head_of["scores"]["file"])
        artifact = {"id": head_of["id"], "sha256": head_of["artifact_sha256"], "chain": sb.CHAIN_PROJECT, "source": "srs",
                    "window": tag, "trained_on": head_of["trained_on"]}
        for role in run.decided:
            samples = presence.read_samples(here / role / run.cell / "chain" / "samples" / tag / f"{role}.jsonl")
            logits = dmx.score_dd(head, samples)
            for number, (name, threshold) in enumerate(thresholds.items()):
                if threshold is None:
                    continue
                made.add(f"{tag}-{name}", artifact, "o2", role, [row["window"] for row in samples],
                         [row["label"] for row in samples], [row["pair"] for row in samples], logits,
                         float(threshold["logit"]),
                         f"the threshold that the kept job froze on its validation windows at the {name} target",
                         {"windows": scores_kept["windows"], "scores": scores_kept["logits"]} if number == 0 else None,
                         {"window": tag, "target": name, "occasions": head_of["occasions"]})
        if run.quick:
            break
    made.close({"kept": str(kept.relative_to(ROOT)), "sweep": str(swept.relative_to(ROOT))})


def context_models(fits, reference, quick=False):
    """The frozen fits that decide in family F12, in their order: [(name, the fit, is it the reference row)].

    Both arms on every seed and the second fit of one seed, which states the spread of a fit, and
    then the reference row: the CNN of I-06 on each of its seeds. A quick step takes the first
    of each.
    """
    arms = [(f"{fit['conditioning']}-{fit['label']}", fit, False) for fit in fits]
    rows = [(f"reference-seed-{fit['seed']}", fit, True) for fit in sorted(reference, key=lambda fit: fit["seed"])]
    names = [name for name, _, _ in arms + rows]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise StageError(f"two frozen fits of the kept jobs would write one file of scores: {twice[0]}")
    return (arms[:1] + rows[:1]) if quick else (arms + rows)


def context_tools():
    """What the decider of F12 works with: the tool of I-14, its evaluator, the causal encoder and the cuSense-like chain."""
    import context_matrix as tool
    from ocudu_cuda_isac.episodes import context_matrix as evaluator
    from ocudu_cuda_isac.sensing import causal, cusense

    return tool, evaluator, causal, cusense


def shown(path):
    """A path below the tree by its place in it, and any other path whole."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def decide_context(run, tools=context_tools):
    """The frozen fits of I-14 and the reference row of I-06 on the histories of every pattern that this run replayed.

    Each arm of F12 decides at the threshold that its fit froze on the validation negatives of
    the seen patterns together, and the reference row at the threshold that the fit of I-06
    froze on the allocation of the sets. A history of validation is read under the four seen
    patterns, where its score stands beside that of the kept job. A history of held_out is read
    under all eight, each pattern in a file of its own, with the windows that the pattern makes
    eligible beside it: a period without a grant holds no history and decides nothing.
    """
    from ocudu_cuda_isac.evaluation import context_matrix as cm

    made = Decision(run, "context")
    if made.done():
        return
    tool, evaluator, causal, cusense = tools()
    kept, here = run.kept() / run.cell, run.left_by() / run.cell
    source = run.kept(run.step["reference"]) / run.cell
    study = cm.check_study(read_json(ROOT / tool.STUDY))
    device, patterns = study["score"]["device"], tool.patterns_of(study)
    replayed, table = read_json(here / tool.RECORDS["replay"]), read_json(here / "split.json")
    reference = [fit for fit in read_json(source / "fits.json")["fits"]
                 if fit["chain"] == cm.REFERENCE_CHAIN and fit["arm"] == cm.REFERENCE_ARM]
    if not reference:
        raise StageError(f"{run.cell}: the kept job of {cm.SOURCE_INDEX} holds no deployed entry, which is the reference row")
    models = []
    for name, fit, is_reference in context_models(read_json(kept / tool.RECORDS["fit"])["fits"], reference, run.quick):
        run.held(fit["id"], fit["artifact_sha256"])
        if is_reference:
            model = cusense.Model(cusense.open_artifact(source / fit["directory"] / "artifact", fit["artifact_sha256"]),
                                  device)
            known = kept / "scores" / cm.REFERENCE_LABEL / f"seed-{fit['seed']}.json"
            artifact = {"id": fit["id"], "sha256": fit["artifact_sha256"], "chain": cm.REFERENCE_CHAIN,
                        "model": cm.REFERENCE_MODEL, "conditioning": None, "role": cm.REFERENCE_LABEL,
                        "seed": fit["seed"], "trained_on": fit["trained_on"]}
        else:
            model = causal.Model(causal.open_artifact(kept / fit["directory"] / "artifact", fit["artifact_sha256"]), device)
            known = kept / "scores" / fit["conditioning"] / f"{fit['label']}.json"
            artifact = {"id": fit["id"], "sha256": fit["artifact_sha256"], "chain": cm.CHAIN, "model": cm.MODEL,
                        "conditioning": fit["conditioning"], "role": fit["role"], "seed": fit["seed"],
                        "trained_on": fit["trained_on"]}
        models.append((name, fit, is_reference, model, artifact, read_json(known)))
    expected, read = {}, {}
    for role in run.decided:
        expected[role], read[role] = {}, [name for name in cm.PATTERNS if name in replayed["samples"][role]]
        for chosen in read[role]:
            samples = causal.read_samples(here / replayed["samples"][role][chosen]["file"])
            rows = samples.rows
            windows, labels = [row["window"] for row in rows], [row["label"] for row in rows]
            expected[role][chosen] = {"eligible_windows": len(evaluator.expected_windows(table, role, patterns[chosen])),
                                      "histories": len(rows)}
            facts = {"pattern": chosen, "pattern_held_out": chosen in cm.HELD_OUT,
                     "eligible_windows": expected[role][chosen]["eligible_windows"],
                     "records": [row["records"] for row in rows], "accepted": [row["accepted"] for row in rows],
                     "periods": [row["period"] for row in rows]}
            for name, fit, is_reference, model, artifact, known in models:
                before = (known.get("patterns") or {}).get(chosen)
                if is_reference:
                    logits = evaluator.score_reference(model, samples)
                    extra, said = facts, ("the threshold that the fit of the kept job of I-06 froze on the validation "
                                          "negatives of the allocation of the sets")
                else:
                    logits = evaluator.score_arm(model, samples)
                    scored = float(known["threshold"]["logit"])
                    extra = dict(facts, threshold_scored=scored,
                                 decisions_scored=cp.decisions_of(logits, labels, scored, made.allowed))
                    said = ("the threshold that the fit froze on the validation negatives of the seen patterns together; "
                            "threshold_scored is the one that the stage score of the kept job formed again on them")
                made.add(name, artifact, chosen, role, windows, labels, [row["pair"] for row in rows], logits,
                         float(fit["threshold"]["logit"]), said,
                         None if before is None else {"windows": before["windows"], "scores": before["logits"]}, extra)
            del samples
    made.close({"device": device, "kept": shown(kept), "reference": shown(source), "patterns": read, "expected": expected,
                "arm_is": "the allocation pattern that the histories of a file were replayed under"})


DECIDERS = {"cnn": decide_cnn, "linear": decide_linear, "statistics": decide_statistics,
            "linear_sources": decide_linear_sources, "linear_srs": decide_linear_srs, "context": decide_context}


def main(argv=None, say=None, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lists", type=Path, help=f"the lists of the campaign (default: {RECORDS}/{cp.LISTS_FILE})")
    parser.add_argument("--unit", required=True, help="the unit of the lists")
    parser.add_argument("--step", required=True, type=int, help="the number of its step, from one")
    parser.add_argument("--job", required=True, type=Path, help="the directory that the step writes into")
    parser.add_argument("--units", required=True, type=Path, help="the directory that holds the units of this host")
    parser.add_argument("--entries", required=True, choices=tuple(cp.ENTRIES))
    parser.add_argument("--protocol", help="held-out entries: the seal of the frozen protocol")
    parser.add_argument("--quick", action="store_true", help="the smallest size of the step, on the open groups")
    args = parser.parse_args(argv)
    say = say or (lambda text: print(text, flush=True))
    try:
        run = Run(args, say, root)
        step = run.step
        table = STAGES if step["kind"] == "stage" else DECIDERS
        if step["adapter"] not in table:
            raise StageError(f"{step['adapter']!r} is no adapter of a {step['kind']}: " + ", ".join(sorted(table)))
        if step["kind"] == "stage":
            named = set_roles(step["adapter"], run.roles)
            say(f"ws_stage: {run.unit['id']} step {run.number}: the groups " + ", ".join(run.roles)
                + (" are named on " + ", ".join(named) if named else ""))
        if step["kind"] == "decide" and run.quick and step.get("below") and not place_of(run).is_dir():
            # A quick stage forms the samples of one part of its unit, the default filter of the second receiver, and
            # the steps that decide on the other parts have nothing to read. The rehearsal forms every part.
            say(f"ws_stage: {run.unit['id']} step {run.number} ({step['adapter']}): a quick stage formed no samples under "
                f"{step['below']}: nothing is decided there by a quick run")
            return 0
        run.job.mkdir(parents=True, exist_ok=True)
        table[step["adapter"]](run)
        say(f"ws_stage: {run.unit['id']} step {run.number} ({step['adapter']}): done")
        return 0
    except (StageError, cp.CampaignError, ws.WorkshopError) as error:
        print(f"ws_stage: {cp.printable(error, 2000)}", file=sys.stderr)
        return 2
    except Exception as error:  # a fault of a tool is kept whole in the log of the step, and named in one line
        traceback.print_exc()
        print(f"ws_stage: the step ended with {type(error).__name__}: {cp.printable(error, 2000)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
