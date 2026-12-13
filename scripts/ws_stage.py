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
from pathlib import Path
import platform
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
    "m3_session": (),
}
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
    cell = tool.Cell(plan, study, protocol, run.cell, run.job, run.say)
    cell.directory.mkdir(parents=True, exist_ok=True)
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
          "source_stage": adapt_source_stage, "further_stage": adapt_further_stage, "m3_session": adapt_m3_session}


# ---------------------------------------------------------------- the frozen artifacts decide
class Decision:
    """What one decide step writes for one cell: a file of scores per artifact and group, and the summary."""

    def __init__(self, run, adapter):
        self.run, self.adapter = run, adapter
        self.directory = run.job / run.cell / "decide" / adapter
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
        path = write_once(self.directory / f"{name}-{arm}-{role}.json", record)
        line = {"id": artifact["id"], "sha256": artifact["sha256"], "arm": arm, "role": role, "threshold": threshold,
                "file": str(path.relative_to(self.run.job)), "sha256_of_file": cp.file_sha256(path)}
        line.update({key: found[key] for key in ("windows", "ties", "strict", "inclusive", "depends", "reported_by",
                                                 "target_present", "target_absent", "detected", "false_alarms",
                                                 "without_a_score")})
        self.lines.append(line)
        if kept is not None and role == "validation":
            self.parity.append(cp.parity_of(artifact["id"], arm, windows, scores, kept["windows"], kept["scores"],
                                            self.tolerance))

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
        write_once(self.directory / SUMMARY_FILE, summary)
        depends = sum(line["reported_by"] != "count" for line in self.lines)
        self.run.say(f"ws_stage: {self.run.cell} decide {self.adapter}: {len(self.lines)} rows of scores; {depends} depend "
                     f"on the reading of a tie by more than {self.allowed} window(s); {len(beyond)} of {len(self.parity)} "
                     f"validation rows lie beyond {self.tolerance:g} of the kept scores")
        # A score that differs is recorded with its row and held at the freeze, where the tolerance of the lists is set
        # from what the whole rehearsal showed. Windows that are not those of the kept job stop the step here.
        if apart and not self.run.quick:
            raise StageError(self.left(apart[0], self.directory / SUMMARY_FILE))


def set_aside(path):
    """Rename what an interrupted attempt left, with the suffix .interrupted-N. It stays."""
    path = Path(path)
    number = 1
    while path.with_name(f"{path.name}.interrupted-{number}").exists():
        number += 1
    moved = path.with_name(f"{path.name}.interrupted-{number}")
    path.rename(moved)
    return moved


def decide_cnn(run):
    """Every frozen artifact of the cuSense-like chain of I-06 on every arm of its support, at its frozen threshold."""
    from ocudu_cuda_isac.episodes import domain_matrix as evaluator
    from ocudu_cuda_isac.sensing import cusense

    made = Decision(run, "cnn")
    if made.done():
        return
    kept, here = run.kept() / run.cell, run.left_by() / run.cell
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
    for arm in sorted({arm for _, _, tested in models.values() for arm in tested}):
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
    kept, here = run.kept() / run.cell, run.left_by() / run.cell
    heads = read_json(kept / tool.RECORDS["fit"])["fits"]
    rows_of = {row["id"]: row for row in read_json(kept / tool.RECORDS["rows"])["rows"]}
    short = dm.CELL_SHORT[run.cell]
    if run.quick:
        heads = heads[:1]
    for fit in heads:
        tag, trained = fit["window"], fit["trained_on"]
        run.held(fit["id"], fit["artifact_sha256"])
        head = presence.open_artifact(kept / fit["directory"] / "artifact", fit["artifact_sha256"])
        scores_kept = read_json(kept / "scores" / "delay_doppler" / tag / f"{fit['arm']}.json")["tested"]
        for stage in (sc.FITTED if tag == sc.RECORD_ENTRY else (trained,)):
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
    kept, here = run.kept() / run.cell, run.left_by() / run.cell
    arms = read_json(kept / tool.RECORDS["control"])["arms"]
    rows_of = {row["id"]: row for row in read_json(kept / tool.RECORDS["rows"])["rows"]}
    short = dm.CELL_SHORT[run.cell]
    for arm in (sc.CONTROL_ARMS[:1] if run.quick else sc.CONTROL_ARMS):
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


DECIDERS = {"cnn": decide_cnn, "linear": decide_linear, "statistics": decide_statistics,
            "linear_sources": decide_linear_sources}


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
