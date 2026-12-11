#!/usr/bin/env python3
"""The job of the controls of the stage matrix: what I-06 built wrong, corrected, and what it left unmeasured (implementation index I-06.5).

A half step behind I-06. It launches no receiver, fits no CNN and traces no set: it reads the
archives, the sample sets, the artifacts and the scores that the accepted job of
scripts/stage_matrix.py kept, and it needs no GPU and holds no lock. Six stages per cell, and
each ends with one record:

  scan       every kept capture, verified against the record of its replay: its four stages on
             the pilot support; the windows of I-06 formed again as that step built them, and
             required to be those that the job wrote before a window of this step is kept; the
             windows of 1, 2, 4 and 8 TDD periods and of the demonstration with the window mean
             removed; the stages against the stored channel          scan.json, stage_fidelity.json
  fit        the linear head of Sprint 3.4 on each window and on each of o1_grid, o2_pilot_ls
             and o3_executed, by the function train of scripts/train_presence.py      heads.json
  score      every head on the validation windows of the stages it is tested on      scores.json
  control    the three statistics of sensing/template_control.py on the window tensors of the
             CNN, with the templates of the target-absent training windows          control.json
  position   every diagonal model of the CNN per window and, after the smoothing of its
             artifact, at the last window of each member, on the CPU                position.json
  rows       the rows of F1 for the delay-Doppler chain, of F13 and of F14, their pairs, their
             floors, every row by noise level and clutter state, the spread of two fits and the
             registry of the heads and the templates
                               stage_controls.json, fit_spread.json, controls_registry.json

    python scripts/stage_controls.py plan                    what the job would read and form; reads no archive
    python scripts/stage_controls.py run                     run or resume the job
    python scripts/stage_controls.py status                  what a job directory holds

A stage whose record exists is not run again, and nothing is overwritten: what an interrupted
stage left is renamed, with the suffix .interrupted-N, and stays. The job directory is
results/runs/i06-controls-<the first 16 digits of the plan hash> unless --job names another. The
job of I-06 is found at the directory of its plan, or named with --source; its plan is the one
that experiments/infocom_ws/matrix/controls.json names by its hash. With --probe the tool reads
the quick job of I-06 that a quick check left, which --source then names.

The tool reads training and validation entries (rule 1). It needs NumPy and PyTorch on the CPU.
"""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import stage_controls as sc  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import stage_matrix as matrix  # noqa: E402

STUDY = "experiments/infocom_ws/matrix/controls.json"
JOB_SCHEMA = "ws-controls-job/v1"
SCAN_SCHEMA = "controls-scan/v1"
FITS_SCHEMA = "controls-fits/v1"
SCORES_SCHEMA = "controls-scores/v1"
CONTROL_SCHEMA = "controls-statistics/v1"
STAGES = ("scan", "fit", "score", "control", "position", "rows")
RECORDS = {"scan": "scan.json", "fit": "heads.json", "score": "scores.json", "control": "control.json",
           "position": "position.json", "rows": "stage_controls.json"}
FIDELITY_FILE, SPREAD_FILE, REGISTRY_FILE = "stage_fidelity.json", "fit_spread.json", "controls_registry.json"
BESIDE = {"scan": (FIDELITY_FILE, "windows.json"), "rows": (SPREAD_FILE, REGISTRY_FILE)}
COPIED = ("stage_controls.json", FIDELITY_FILE, SPREAD_FILE, "position.json", REGISTRY_FILE)
ROLES = ws.OPEN_GROUPS
JobError = matrix.JobError
digest, read_json, write_once, set_aside, shown, utc_now = (matrix.digest, matrix.read_json, matrix.write_once,
                                                            matrix.set_aside, matrix.shown, matrix.utc_now)


# ---------------------------------------------------------------- the plan
def source_of(study, source=None, probe=False):
    """The job of I-06 that this step reads: (its plan, its directory, the protocol, whether the directory holds it).

    The plan is the one that the kept job records. It is the plan of the accepted run where the
    study names it by the first 16 digits of its hash, and the plan of a quick job under --probe.
    Where the directory holds no job, the plan is the one that this tree resolves, so that a
    plan can be shown on a host without the job.
    """
    job_of = study["job_of"]
    if digest(ROOT / job_of["study"]) != job_of["study_sha256"]:
        raise JobError(f"{job_of['study']} has another hash than {job_of['study_sha256'][:16]}, which the study of this "
                       f"step names: the accepted job of {sc.SOURCE_INDEX} was run on that file, and it is not edited")
    resolved, _, protocol = matrix.resolve(ROOT / job_of["study"], probe)
    directory = Path(source) if source else matrix.default_job(resolved)
    if not (directory / "job.json").is_file():
        return resolved, directory, protocol, False
    kept = read_json(directory / "job.json").get("plan") or {}
    if kept.get("sha256") != dm.sha256_of({key: value for key, value in kept.items() if key != "sha256"}):
        raise JobError(f"{shown(directory)} holds a plan that does not have the hash it names")
    mode = "probe" if probe else "matrix"
    if kept.get("mode") != mode or (kept.get("study") or {}).get("sha256") != job_of["study_sha256"]:
        raise JobError(f"{shown(directory)} holds a job in the mode {kept.get('mode')!r} of the study "
                       f"{str((kept.get('study') or {}).get('sha256'))[:16]}, and this step reads the job in the mode "
                       f"{mode} of the study {job_of['study_sha256'][:16]}")
    if not probe and kept["sha256"][:16] != job_of["plan_sha256_16"]:
        raise JobError(f"{shown(directory)} holds the job of the plan {kept['sha256'][:16]}, and the study of this step "
                       f"names the accepted job of the plan {job_of['plan_sha256_16']}")
    return kept, directory, protocol, True


def plan_of(study, study_file, source_plan, protocol, symbols):
    """The plan of this job from its study and the plan of the job it reads. symbols maps a cell to its DM-RS symbols."""
    from ocudu_cuda_isac.episodes import stage_controls as evaluator
    from ocudu_cuda_isac.sensing import features

    probe = source_plan["mode"] == "probe"
    made = {}
    for name, item in source_plan["cells"].items():
        as_built = item["specs"]["delay_doppler"]
        specs = evaluator.specs_of(as_built, study, item["short"])
        if any(item["periods"] % window["periods"] for window in study["windows"].values()):
            raise JobError(f"the entries of the set {item['set']} hold {item['periods']} periods, which the windows of this "
                           "step do not divide")
        made[name] = {
            "cell": name, "short": item["short"], "set": item["set"], "set_dir": item["set_dir"],
            "set_manifest_sha256": item["set_manifest_sha256"], "slots": item["slots"], "periods": item["periods"],
            "dmrs_symbols": list(symbols[name]),
            "as_built_sha256": {arm: features.spec_sha256(as_built[arm]) for arm in evaluator.ARMS},
            "specs": specs,
            "spec_sha256": {tag: {arm: features.spec_sha256(spec) for arm, spec in arms.items()}
                            for tag, arms in specs.items()},
            "acquisition_ms": {tag: evaluator.sample_times_ms(arms["o2"], symbols[name])[1] for tag, arms in specs.items()}}
    budget = dict(source_plan["budget"]["delay_doppler"])
    if probe:
        budget["min_per_class"] = study["probe"]["min_per_class"]
    plan = {"schema": JOB_SCHEMA, "index": sc.INDEX, "mode": source_plan["mode"],
            "study": {"path": study_file["path"], "sha256": study_file["sha256"]},
            "source": {"index": sc.SOURCE_INDEX, "mode": source_plan["mode"], "plan_sha256": source_plan["sha256"],
                       "study_sha256": study["job_of"]["study_sha256"], "seeds": source_plan["seeds"],
                       "seed_of_record": source_plan["seed_of_record"]},
            "protocol": dict(protocol), "budget": budget,
            "budget_sha256": dm.sha256_of({"chain": "delay_doppler", "budget": budget, "windows": study["windows"],
                                           "static": study["static"]}),
            "targets": study["targets"], "cells": made}
    plan["sha256"] = dm.sha256_of(plan)
    return plan


def resolve(study_path=None, source=None, probe=False):
    """Everything the job is made of, resolved and hashed, before an archive is read.

    Returns (plan, study, protocol, the directory of the job of I-06, whether it is on this host).
    """
    from ocudu_cuda_isac.episodes import cell as cells

    study_path = Path(study_path or ROOT / STUDY)
    study = sc.check_study(read_json(study_path))
    source_plan, directory, protocol, present = source_of(study, source, probe)
    symbols = {name: cells.load(name)["pusch"]["dmrs"]["symbols"] for name in source_plan["cells"]}
    record = ws.load_json(ROOT / "experiments/infocom_ws" / ws.PROTOCOL_FILE)
    # The plan names the protocol and the resampling it declares, and not its status: a draft that is frozen
    # later is the same study, and the job of this step stays where its plan put it.
    protocol = {"protocol": record["protocol"], "version": record["version"],
                "resampling": {"seed": record["resampling"]["seed"], "count": record["resampling"]["count"]}}
    plan = plan_of(study, {"path": shown(study_path), "sha256": digest(study_path)}, source_plan, protocol, symbols)
    return plan, study, protocol, directory, present


def default_job(plan):
    return ROOT / "results" / "runs" / f"i06-controls-{plan['sha256'][:16]}"


def describe(plan, job, source, present, say=print):
    """What the job would read and form, as lines."""
    say(f"stage_controls: plan {plan['sha256'][:16]}, mode {plan['mode']}, study {plan['study']['path']} "
        f"{plan['study']['sha256'][:16]}; it reads the job of {sc.SOURCE_INDEX} of the plan {plan['source']['plan_sha256'][:16]} "
        f"in {shown(source)}" + ("" if present else ", which is not on this host"))
    for cell, item in plan["cells"].items():
        say(f"  {cell}: set {item['set']}, {item['periods']} periods of the slots {item['slots']}; the windows and their "
            "acquisition time, from the first sample to the end of the last: "
            + ", ".join(f"{tag} {item['acquisition_ms'][tag]:.2f} ms" for tag in sc.ENTRIES))
    say(f"  per cell: {len(sc.ENTRIES) * len(sc.FITTED)} linear heads, {len(sc.ENTRIES)} oracle rows, "
        f"{len(sc.CONTROL_ARMS)} arms of the control with {len(sc.STATISTICS)} statistics each, and the position of "
        f"every diagonal model of the CNN with {len(plan['source']['seeds'])} seed(s); two targets, that of rule 2 and "
        f"{plan['targets']['common']['alerts']} alerts of {plan['targets']['common']['of']}")
    say(f"  job directory: {shown(job)}" + (" (exists)" if Path(job).exists() else " (new)"))
    say("  no receiver is launched, no CNN is fitted and no set is traced: the job runs on the CPU and holds no lock")


# ---------------------------------------------------------------- one cell of a job
class Cell:
    """What the stages of one cell share."""

    def __init__(self, plan, study, name, job, source, say):
        self.plan, self.study, self.name, self.say = plan, study, name, say
        self.item, self.directory, self.source = plan["cells"][name], Path(job) / name, Path(source) / name
        self.short, self.quick = self.item["short"], plan["mode"] == "probe"

    def record(self, stage):
        return self.directory / RECORDS[stage]

    def samples(self, tag, arm, role):
        return self.directory / "samples" / "delay_doppler" / tag / arm / f"{role}.jsonl"

    def spec_path(self, tag, arm):
        return self.directory / "specs" / f"delay_doppler-{tag}-{arm}.json"


def fresh(cell, *paths):
    """Set aside what an interrupted stage left of some files or directories."""
    for path in paths:
        moved = set_aside(path)
        if moved:
            cell.say(f"  {cell.name}: what an interrupted stage left was set aside as {moved.name}")


def verified(path, files, what):
    """A file of the job of I-06 with the hash that the record of its stage names. Returns the path."""
    path = Path(path)
    for name, value in files.items():
        if not path.with_name(name).is_file() or digest(path.with_name(name)) != value:
            raise JobError(f"{what}: {shown(path.with_name(name))} is absent or does not have the hash that the job of "
                           f"{sc.SOURCE_INDEX} recorded for it")
    return path


def kept_samples(cell, replay, chain, arm, role):
    entry = replay["samples"][chain][arm][role]
    return verified(cell.source / entry["file"], entry["files"], f"the samples of {chain} on {arm}, {role}"), entry


def open_capture(cell, capture):
    """What one kept capture replays and its two archives, verified against the record of its replay.

    Returns (the Replay of the capture, {"o2", "o3"} archives, its episode keys, what was
    verified). This is the one place where the tool opens a capture: a unit stand-in fills it.
    """
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.episodes import grid_apply, presence_head
    from ocudu_cuda_isac.episodes import native_estimate as plans
    from ocudu_cuda_isac.sensing import obs

    where = cell.source / "records" / capture["name"]
    try:
        part = read_json(where / "capture.json")
        if digest(where / presence_head.PLAN) != capture["plan_sha256"] \
                or any(part.get(name) != capture[name] for name in ("name", "role", "episodes", "opportunities", "records")):
            raise JobError(f"the capture {shown(where)} is not the one that the record of the replay names: its plan, its "
                           "episodes or its counts differ")
        try:
            channel = grid_apply.load_plan(where / presence_head.CHANNEL_PLAN)
        except grid_apply.GridApplyError:  # a plan that the job wrote is read as it is
            channel = read_json(where / presence_head.CHANNEL_PLAN)
        try:
            plan = plans.load_plan(where / presence_head.PLAN)
        except plans.NativeEstimatePlanError:
            plan = read_json(where / presence_head.PLAN)
        archives = {stream: obs.open_archive(where / f"consumer-{stream}") for stream in ("o2", "o3")}
    except (OSError, ValueError, obs.ObsError) as error:
        raise JobError(f"the capture {shown(where)} cannot be read: {error}") from None
    counts = {stream: len(archive.records) for stream, archive in archives.items()}
    if counts != capture["records"]:
        raise JobError(f"the archives of {shown(where)} hold {counts} records, and the replay recorded {capture['records']}")
    try:
        context = dmx.Replay(channel, plan)
    except dmx.DomainMatrixError as error:
        raise JobError(f"the capture {shown(where)}: {error}") from None
    return context, archives, presence_head.keys_of(channel), {
        "name": capture["name"], "role": capture["role"], "plan_sha256": capture["plan_sha256"], "records": counts,
        "verified": "the plan by its hash, the episodes and the counts against the record of the replay, and both "
                    "archives by their reports"}


def stage_scan(cell):
    from ocudu_cuda_isac.episodes import stage_controls as evaluator
    from ocudu_cuda_isac.sensing import features, presence

    out, item, started = cell.directory, cell.item, time.monotonic()
    if not (cell.source / "replay.json").is_file():
        raise JobError(f"{shown(cell.source)} holds no record of a replay: the job of {sc.SOURCE_INDEX} is not on this host")
    replay, table = read_json(cell.source / "replay.json"), read_json(cell.source / "split.json")
    as_built = {arm: read_json(cell.source / "specs" / f"delay_doppler-{arm}.json") for arm in evaluator.ARMS}
    for arm, spec in as_built.items():
        if features.spec_sha256(spec) != item["as_built_sha256"][arm]:
            raise JobError(f"{cell.name}: the specification of the delay-Doppler chain on {arm} in the job is not the one "
                           "of its plan")
    kept = {arm: {role: presence.read_samples(kept_samples(cell, replay, "delay_doppler", arm, role)[0])
                  for role in ROLES} for arm in evaluator.ARMS}
    fresh(cell, out / "samples", out / "specs", out / "oracle", *(out / name for name in BESIDE["scan"]))
    out.mkdir(parents=True, exist_ok=True)
    state = evaluator.new_state()
    reproduced = {arm: {role: {"formed": 0, "of_the_job": len(kept[arm][role]), "identical": 0} for role in ROLES}
                  for arm in evaluator.ARMS}
    rows = {tag: {arm: {role: [] for role in ROLES} for arm in evaluator.ARMS} for tag in sc.ENTRIES}
    oracle = {tag: {role: [] for role in ROLES} for tag in sc.ENTRIES}
    windows = {tag: {} for tag in sc.ENTRIES}
    captures = []
    for capture in replay["captures"]:
        role, begun = capture["role"], time.monotonic()
        context, archives, keys, facts = open_capture(cell, capture)
        try:
            part = evaluator.scan_capture(context, archives, keys, role, table, as_built, item["specs"], state)
        except (evaluator.StageControlsError, KeyError) as error:
            raise JobError(f"{cell.name} {capture['name']}: {error}") from None
        finally:
            context.close()
        # The windows of I-06, formed again: every vector and every label is the one that the job wrote, or
        # nothing of this capture is kept.
        held = set(keys)
        for arm in evaluator.ARMS:
            found = evaluator.compare_as_built(part["as_built"][arm],
                                               [row for row in kept[arm][role] if row["episode"] in held])
            if not found["formed"] == found["of_the_job"] == found["identical"]:
                raise JobError(f"{cell.name} {capture['name']}: the windows of {sc.SOURCE_INDEX} formed again on {arm} are "
                               f"not those that the job wrote: {found['identical']} of {found['formed']} formed here are "
                               f"identical, and the job holds {found['of_the_job']} for this capture; the first that "
                               f"differs is the window {found['first_that_differs']}. No window of this step is kept")
            reproduced[arm][role]["formed"] += found["formed"]
            reproduced[arm][role]["identical"] += found["identical"]
        for tag in sc.ENTRIES:
            for arm in evaluator.ARMS:
                rows[tag][arm][role] += part["rows"][tag][arm]
            oracle[tag][role] += part["oracle"][tag]
            for identifier, known in part["windows"][tag].items():
                windows[tag][identifier] = dict(known, role=role)
        captures.append(dict(facts, seconds=time.monotonic() - begun))
        cell.say(f"  {cell.name} {capture['name']}: {facts['records']['o2']} opportunities read, the windows of "
                 f"{sc.SOURCE_INDEX} reproduced on four stages, {time.monotonic() - begun:.0f} s")
    for arm in evaluator.ARMS:
        for role in ROLES:
            found = reproduced[arm][role]
            if not found["formed"] == found["of_the_job"] == found["identical"]:
                raise JobError(f"{cell.name}: {found['identical']} of {found['of_the_job']} {role} windows of "
                               f"{sc.SOURCE_INDEX} on {arm} were reproduced")
    samples = {}
    for tag in sc.ENTRIES:
        samples[tag] = {}
        for arm in evaluator.ARMS:
            write_once(cell.spec_path(tag, arm), item["specs"][tag][arm])
            samples[tag][arm] = {}
            for role in ROLES:
                found = rows[tag][arm][role]
                entry = {"windows": len(found), "target_present": sum(row["label"] for row in found),
                         "target_absent": sum(1 - row["label"] for row in found), "file": None, "sha256": None}
                if arm != "o0":
                    if not entry["target_present"] or not entry["target_absent"]:
                        raise JobError(f"{cell.name}: the window {tag} on {arm} holds no {role} window of a class")
                    path = presence.write_samples(cell.samples(tag, arm, role), found)
                    entry.update(file=str(path.relative_to(out)), sha256=digest(path))
                samples[tag][arm][role] = entry
        write_once(out / "oracle" / f"{tag}.json", oracle[tag])
    write_once(out / "windows.json", {"schema": "controls-windows/v1", "set": table["set_id"], "windows": windows})
    fidelity = dict(evaluator.fidelity_record(state), schema=sc.FIDELITY_SCHEMA, index=sc.INDEX, cell=cell.name,
                    mode=cell.plan["mode"], plan_sha256=cell.plan["sha256"], group="training and validation",
                    graded=False)
    write_once(out / FIDELITY_FILE, fidelity)
    expected = {tag: {role: len(evaluator.expected_windows(table, role, cell.study["windows"][tag]["periods"]))
                      for role in ROLES} for tag in sc.ENTRIES}
    record = {
        "schema": SCAN_SCHEMA, "index": sc.INDEX, "cell": cell.name, "mode": cell.plan["mode"],
        "plan_sha256": cell.plan["sha256"], "source": {"plan_sha256": cell.plan["source"]["plan_sha256"],
                                                      "directory": shown(cell.source)},
        "set": replay["set"], "captures": captures, "reproduced": reproduced,
        "windows": {tag: {role: {"expected": expected[tag][role],
                                 "closed": sum(known["role"] == role for known in windows[tag].values())}
                          for role in ROLES} for tag in sc.ENTRIES},
        "acquisition": {tag: {"planned_ms": item["acquisition_ms"][tag],
                              "measured_us": sorted(state["acquisition_us"].get(tag, ())),
                              "samples": cell.study["windows"][tag]["periods"]
                              * len(item["specs"][tag]["o2"]["sequence"]["slots_in_period"])
                              * len(item["specs"][tag]["o2"]["sequence"]["reference_symbols"])} for tag in sc.ENTRIES},
        "statuses": state["statuses"], "samples": samples,
        "files": {FIDELITY_FILE: digest(out / FIDELITY_FILE), "windows.json": digest(out / "windows.json")},
        "seconds": time.monotonic() - started, "host": platform.node(), "utc": utc_now(), "graded": False}
    write_once(cell.record("scan"), record)
    return record


def stage_fit(cell):
    from ocudu_cuda_isac.sensing import features, presence

    out, plan = cell.directory, cell.plan
    scan = read_json(cell.record("scan"))
    trainer = matrix.load_script("i065_train_presence", ROOT / "scripts" / "train_presence.py")
    points, fits = {}, []
    for tag in sc.ENTRIES:
        negatives = scan["samples"][tag]["o2"]["validation"]["target_absent"]
        points[tag] = point = sc.operating_point(negatives, plan["targets"]["common"], cell.quick)
        least = 1 if not point["resolved"] else min(point["negatives"], point["needed"] if point["ranked_at_target"]
                                                    else ws.EXPECTED_ALERTS)
        for stage in sc.FITTED:
            arm = dm.SHORT[stage]
            where = out / "fits" / tag / arm
            directory, config = where / "head", where / "head.settings.json"
            begun = time.monotonic()
            settings = dict(plan["budget"], schema=presence.SETTINGS_SCHEMA, head_id=f"ws-{cell.short}-dd-{tag}-{arm}",
                            threshold={"target_false_alarm": point["target"], "min_negatives": least})
            if not (directory / "freeze.json").is_file():
                fresh(cell, directory, config)
                write_once(config, settings)
                try:
                    trainer.train(cell.samples(tag, arm, "training"), cell.samples(tag, arm, "validation"),
                                  read_json(cell.spec_path(tag, arm)), settings, directory)
                except (presence.PresenceError, features.FeaturesError) as error:
                    raise JobError(f"{cell.name}: the head of the window {tag} on {arm} was not fitted: {error}") from None
            freeze = read_json(directory / "freeze.json")
            fits.append({
                "id": settings["head_id"], "cell": cell.name, "chain": "delay_doppler", "window": tag, "arm": arm,
                "trained_on": stage, "support": dm.PAIRED_SUPPORT, "directory": str(directory.relative_to(out)),
                "artifact_sha256": freeze["artifact"]["sha256"], "weights_sha256": freeze["artifact"]["weights_sha256"],
                "normalizer_sha256": freeze["artifact"]["normalizer_sha256"], "threshold": freeze["threshold"],
                "settings_sha256": freeze["settings_sha256"], "budget_sha256": plan["budget_sha256"],
                "spec_sha256": freeze["input"]["spec_sha256"],
                "samples": {role: freeze["manifests"][role]["samples_sha256"] for role in ROLES},
                "fit": freeze["fit"], "reload": freeze["reload"], "frozen_utc": freeze["frozen_utc"],
                "seconds": time.monotonic() - begun})
    record = {"schema": FITS_SCHEMA, "index": sc.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"], "operating_points": points, "budget": plan["budget"],
              "budget_sha256": plan["budget_sha256"], "fits": fits,
              "tool": "the function train of scripts/train_presence.py, the tool that Sprint 3.4 accepted, called in "
                      "this process", "utc": utc_now(), "graded": False}
    write_once(cell.record("fit"), record)
    return record


def stage_score(cell):
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.sensing import presence

    out, plan = cell.directory, cell.plan
    heads = read_json(cell.record("fit"))
    fresh(cell, out / "scores" / "delay_doppler")
    files, scored = {}, 0
    held = {}
    for fit in heads["fits"]:
        tag, trained = fit["window"], fit["trained_on"]
        try:
            head = presence.open_artifact(out / fit["directory"] / "artifact", fit["artifact_sha256"])
        except presence.PresenceError as error:
            raise JobError(f"{cell.name}: the head {fit['id']} does not verify: {error}") from None
        tested = {}
        for stage in (sc.FITTED if tag == sc.RECORD_ENTRY else (trained,)):
            arm = dm.SHORT[stage]
            if (tag, arm) not in held:
                held[(tag, arm)] = presence.read_samples(cell.samples(tag, arm, "validation"))
            rows = held[(tag, arm)]
            try:
                logits = dmx.score_dd(head, rows)
            except dmx.DomainMatrixError as error:
                raise JobError(f"{cell.name}: {error}") from None
            tested[arm] = {"windows": [row["window"] for row in rows], "logits": logits}
            scored += len(rows)
        path = write_once(out / "scores" / "delay_doppler" / tag / f"{fit['arm']}.json",
                          {"schema": dmx.SCORES_SCHEMA, "cell": cell.name, "chain": "delay_doppler", "window": tag,
                           "trained_on": trained, "artifact_sha256": fit["artifact_sha256"], "group": "validation",
                           "tested": tested})
        files[str(path.relative_to(out))] = digest(path)
    record = {"schema": SCORES_SCHEMA, "index": sc.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"], "files": files, "windows_scored": scored, "utc": utc_now(), "graded": False}
    write_once(cell.record("score"), record)
    return record


def stage_control(cell):
    from ocudu_cuda_isac.episodes import stage_controls as evaluator
    from ocudu_cuda_isac.sensing import cusense
    from ocudu_cuda_isac.sensing import template_control as control

    out, plan, study, started = cell.directory, cell.plan, cell.study, time.monotonic()
    replay, table = read_json(cell.source / "replay.json"), read_json(cell.source / "split.json")
    fits = read_json(cell.source / "fits.json")
    conditions = sc.conditions_of(table)
    # The clutter state of a training entry is a label of its calibration. No state of another group is handed on.
    states = {row["episode_id"]: conditions[row["episode_id"]]["clutter"] for row in table["episodes"]
              if row["group"] == "training"}
    fresh(cell, out / "templates", out / "scores" / "control")
    arms = {}
    for arm in sc.CONTROL_ARMS:
        spec = read_json(cell.source / "specs" / f"cusense_like-{arm}.json")
        paths = {role: kept_samples(cell, replay, "cusense_like", arm, role) for role in ROLES}
        try:
            sets = {role: cusense.read_samples(paths[role][0]) for role in ROLES}
            templates, rows, delay, scores, nearest = evaluator.control_of(
                sets["training"], sets["validation"], states, spec, study["control"]["delay_bound_ns"])
        except (cusense.CuSenseError, evaluator.StageControlsError) as error:
            raise JobError(f"{cell.name}: the control of the arm {arm}: {error}") from None
        calibration = {"group": "training", "label": 0, "windows": len(rows),
                       "sha256": paths["training"][1]["files"][paths["training"][0].name],
                       "windows_sha256": cusense.ids_sha256(row["window"] for row in rows)}
        try:
            manifest = control.write_templates(out / "templates" / arm, templates, spec, calibration, delay)
        except control.TemplateError as error:
            raise JobError(f"{cell.name}: the templates of the arm {arm}: {error}") from None
        pooled = manifest["templates"][control.POOLED]["sha256"]
        # The template of the energy statistic is the one template that the artifacts of the arm hold.
        same, artifacts = 0, [fit for fit in fits["fits"] if fit["chain"] == "cusense_like" and fit["arm"] == arm]
        for fit in artifacts:
            try:
                held = cusense.open_artifact(cell.source / fit["directory"] / "artifact", fit["artifact_sha256"])
            except cusense.CuSenseError as error:
                raise JobError(f"{cell.name}: the artifact {fit['id']} does not verify: {error}") from None
            same += held.manifest["template"]["sha256"] == pooled
            if fit["samples"]["training"] != calibration["sha256"]:
                raise JobError(f"{cell.name}: the artifact {fit['id']} was fitted on another training sample file than "
                               "the one the templates of the control are fitted on")
        if not artifacts or same != len(artifacts):
            raise JobError(f"{cell.name}: the pooled template of the arm {arm} is that of {same} of {len(artifacts)} "
                           "artifacts of the CNN on this arm: the statistic template_energy reads the one template of the "
                           "chain")
        own = sum(conditions[row["pair"]]["clutter"] == state for row, state in zip(sets["validation"].rows, nearest))
        path = write_once(out / "scores" / "control" / f"{arm}.json", {
            "schema": SCORES_SCHEMA, "cell": cell.name, "arm": arm, "group": "validation",
            "templates_sha256": manifest["sha256"], "windows": [row["window"] for row in sets["validation"].rows],
            "statistics": scores, "nearest": nearest})
        arms[arm] = {"stage": sc.ARM_STAGE[arm], "spec_sha256": manifest["spec_sha256"],
                     "templates_sha256": manifest["sha256"], "directory": f"templates/{arm}",
                     "states": sorted(name for name in templates if name != control.POOLED),
                     "calibration": calibration, "delay": delay, "pooled_template_sha256": pooled,
                     "artifacts_with_the_pooled_template": {"same": same, "of": len(artifacts)},
                     "nearest_is_the_own_state": {"windows": len(nearest), "own": int(own),
                                                  "read_by": "the evaluator alone: the state of a validation window "
                                                             "is no input of a statistic"},
                     "scores": {"file": str(path.relative_to(out)), "sha256": digest(path)},
                     "validation": {"windows": len(sets["validation"].rows),
                                    "target_present": sum(row["label"] for row in sets["validation"].rows)}}
        del sets, templates
        cell.say(f"  {cell.name} control {arm}: {len(arms[arm]['states'])} clutter state(s), delay bin {delay['bin']} of "
                 f"{delay['bin_ns']:.2f} ns, the nearest template is that of the window's own state on {own} of "
                 f"{len(nearest)} validation windows")
    # o1_grid is recorded as the bytes of o2_pilot_ls: the tensors of every window are equal by hash.
    equal = {}
    first, second = next(iter(study["control"]["same_bytes"].items()))
    for role in ROLES:
        mine = {row["window"]: row for row in sample_rows(kept_samples(cell, replay, "cusense_like", first, role)[0])}
        theirs = {row["window"]: row for row in sample_rows(kept_samples(cell, replay, "cusense_like", second, role)[0])}
        equal[role] = {"windows": len(mine), "equal_by_hash": sum(
            name in theirs and (theirs[name]["mean_sha256"], theirs[name]["count_sha256"])
            == (row["mean_sha256"], row["count_sha256"]) for name, row in mine.items())}
    record = {"schema": CONTROL_SCHEMA, "index": sc.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"], "statistics": dict(control.RULES), "arms": arms,
              "same_bytes": {"arm": first, "of": second, "windows": equal},
              "seconds": time.monotonic() - started, "utc": utc_now(), "graded": False}
    write_once(cell.record("control"), record)
    return record


def sample_rows(path):
    """The rows of a sample file of the CNN, without its tensors."""
    with open(path, encoding="ascii") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def stage_position(cell):
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.episodes import stage_controls as evaluator
    from ocudu_cuda_isac.sensing import cusense

    plan, study, started = cell.plan, cell.study, time.monotonic()
    replay, fits = read_json(cell.source / "replay.json"), read_json(cell.source / "fits.json")
    grid = read_json(cell.source / "grid.json")
    within = study["position"]["within_m"]
    rows, predictors, limit = [], None, study["tolerance"]["map_logit"]
    for arm, stage, support in dmx.arm_names()["cusense_like"]:
        try:
            samples = cusense.read_samples(kept_samples(cell, replay, "cusense_like", arm, "validation")[0])
        except cusense.CuSenseError as error:
            raise JobError(f"{cell.name}: the validation samples of the arm {arm}: {error}") from None
        if predictors is None:
            # The truth is that of the windows, whatever stage an arm reads.
            training = [row["position_m"] for row in sample_rows(
                kept_samples(cell, replay, "cusense_like", arm, "training")[0]) if row["label"] == 1]
            every, last = evaluator.truth_positions(samples)
            area = grid["area"]
            points = {"centre_of_the_area": [sum(area["x_m"]) / 2.0, sum(area["y_m"]) / 2.0],
                      "mean_training_position": [sum(position[axis] for position in training) / max(len(training), 1)
                                                 for axis in (0, 1)]}
            predictors = {name: {"point_m": point,
                                 "per_window": sc.error_facts(evaluator.predictor_errors(every, point), within),
                                 "last_window_of_each_member": sc.error_facts(evaluator.predictor_errors(last, point),
                                                                              within)}
                          for name, point in points.items()}
        for fit in [fit for fit in fits["fits"] if fit["chain"] == "cusense_like" and fit["arm"] == arm]:
            kept = read_json(cell.source / "scores" / "cusense_like" / arm / f"seed-{fit['seed']}.json")["tested"][arm]
            if kept["windows"] != [row["window"] for row in samples.rows]:
                raise JobError(f"{cell.name}: the scores of {fit['id']} are not in the order of its validation samples")
            try:
                model = cusense.Model(cusense.open_artifact(cell.source / fit["directory"] / "artifact",
                                                            fit["artifact_sha256"]), "cpu")
                found = evaluator.position_of(model, samples, kept, within)
            except (cusense.CuSenseError, evaluator.StageControlsError) as error:
                raise JobError(f"{cell.name}: the position of {fit['id']}: {error}") from None
            again = found["formed_again"]
            rows.append(dict(found, id=fit["id"], arm=arm, trained_on=stage, support=support, seed=fit["seed"],
                             artifact_sha256=fit["artifact_sha256"],
                             per_window_of_the_job=sc.error_facts(kept["errors_m"] or [], within),
                             within_tolerance=again["largest_logit_difference"] <= limit))
            cell.say(f"  {cell.name} position {fit['id']}: {again['windows']} maps formed again, the largest difference "
                     f"of a logit from the job is {again['largest_logit_difference']:.2e}")
        del samples
    record = {"schema": sc.POSITION_SCHEMA, "index": sc.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"], "group": "validation", "within_m": within,
              "area": grid["area"], "predictors": predictors, "rows": rows, "tolerance": {"map_logit": limit},
              "what": "the error of the position of every target-present validation window of each diagonal model of "
                      "the CNN, per window and at the last window of each member after the smoothing of the artifact, "
                      "beside two predictors that read no channel. The maps are formed again on the CPU",
              "seconds": time.monotonic() - started, "utc": utc_now(), "graded": False}
    write_once(cell.record("position"), record)
    return record


def stage_rows(cell):
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.episodes import native_estimate as ne
    from ocudu_cuda_isac.episodes import stage_controls as evaluator

    out, plan, study, started = cell.directory, cell.plan, cell.study, time.monotonic()
    replay, table = read_json(cell.source / "replay.json"), read_json(cell.source / "split.json")
    job_windows = read_json(cell.source / "windows.json")["windows"]
    job_matrix, job_fits = read_json(cell.source / "domain_matrix.json"), read_json(cell.source / "fits.json")
    scan, heads, control, position = (read_json(cell.record(stage)) for stage in ("scan", "fit", "control", "position"))
    windows = read_json(out / "windows.json")["windows"]
    fresh(cell, *(out / name for name in BESIDE["rows"]))
    conditions, labels_of = sc.conditions_of(table), table["labels"]
    inputs = {role: replay["inputs"][role]["sha256"] for role in ROLES}
    records = {replay["inputs"][role]["sha256"]: replay["inputs"][role] for role in ROLES}
    produced = sorted(replay["paths"].get(ne.BACKEND, {}))
    producer = {"backend": ne.BACKEND, "path": "+".join(produced), "steps": replay["producer_steps"].get("o3", [])}
    runs = [capture["name"] for capture in replay["captures"]]
    common = plan["targets"]["common"]
    set_id, rows, lines = table["set_id"], [], {}

    def facts_of(identifiers, known):
        found = [known[name] for name in identifiers]
        return [labels_of[item["case"]] for item in found], [item["episode"] for item in found]

    def lines_of(identifiers, known):
        return [{"set": set_id, "episode": known[name]["episode"], "case": known[name]["case"],
                 "period": known[name]["period"], "window": name} for name in identifiers]

    def conditioned(seed, scores, labels, pairs, entry):
        return {"seed": seed, "rule_2": sc.by_condition(scores, labels, pairs, conditions, entry["threshold"]["logit"]),
                "common": sc.by_condition(scores, labels, pairs, conditions, entry["common"]["threshold"]["logit"])}

    def base(identifier, role, chain, support, trained, tested, point, predictor, seeds, by, cells, acquisition,
             background, note=None):
        row = {"schema": dm.ROW_SCHEMA, "id": identifier, "role": role, "cell": cell.name, "set": set_id,
               "group": "validation", "chain": chain, "support": support, "trained_on": trained, "tested_on": tested,
               "training_domain": dm.TRAINING_DOMAINS.get(trained), "inputs": inputs,
               "budget": {"sha256": plan["budget_sha256"] if chain == "delay_doppler"
                          else plan_budget(job_fits, "cusense_like")},
               "operating_point": point,
               "producer": producer if dm.EXECUTED_STAGE in (trained, tested) else None, "predictor": predictor,
               "seeds": seeds, "summary": dm.summary_of(seeds), "cells": cells, "runs": runs,
               "acquisition": acquisition, "background": background, "by_condition": by}
        if note:
            row["note"] = note
        return row

    def acquisition_of(tag):
        measured = scan["acquisition"][tag]["measured_us"]
        if len(measured) != 1:
            raise JobError(f"{cell.name}: the windows of {tag} do not have one acquisition time: {measured}")
        return sc.acquisition_record(tag, sc.ENTRIES[tag], study["windows"][tag]["periods"],
                                     scan["acquisition"][tag]["samples"], measured[0],
                                     plan["cells"][cell.name]["periods"] // study["windows"][tag]["periods"])

    motion = sc.background_record("none", what="no template: the window mean is removed, and the chain reads what moves "
                                               "inside its window")
    # The delay-Doppler chain: the matrix of the window of record, the diagonal of every other window.
    for fit in heads["fits"]:
        tag, trained, arm = fit["window"], fit["trained_on"], fit["arm"]
        kept = read_json(out / "scores" / "delay_doppler" / tag / f"{arm}.json")["tested"]
        point = heads["operating_points"][tag]
        count = scan["windows"][tag]["validation"]["expected"] // 2
        expected = {"present": count, "absent": count}
        for tested_arm, scores in kept.items():
            tested = sc.ARM_STAGE[tested_arm]
            labels, pairs = facts_of(scores["windows"], windows[tag])
            entry = sc.seed_entry(None, fit["artifact_sha256"], scores["logits"], labels, point, expected,
                                  fit["threshold"]["logit"] if tested == trained else None)
            identifier = sc.row_id(cell.short, "delay_doppler", tag, trained, tested)
            fields = [("normalizer", trained), ("weights", trained), ("threshold", tested)]
            rows.append(base(identifier, sc.role_of("delay_doppler", tag, trained, tested), "delay_doppler",
                             dm.PAIRED_SUPPORT, trained, tested, point, dm.predictor_record(trained, tested, fields),
                             [entry], [conditioned(None, scores["logits"], labels, pairs, entry)],
                             sc.cell_ids(cell.name, "delay_doppler", tag, trained, tested), acquisition_of(tag), motion))
            lines[identifier] = lines_of(scores["windows"], windows[tag])
    # On the stored channel nothing is fitted: an oracle row counts the windows with moving power.
    for tag in sc.ENTRIES:
        answers = [window for window in read_json(out / "oracle" / f"{tag}.json")["validation"]]
        count = scan["windows"][tag]["validation"]["expected"] // 2
        counts = evaluator.oracle_counts(answers, {"present": count, "absent": count})
        scores = [1.0 if window["answer"] == "moving" else 0.0 if window["answer"] == sc.QUIET else None
                  for window in answers]
        by = {"seed": None, "oracle": sc.by_condition(scores, [window["label"] for window in answers],
                                                      [window["pair"] for window in answers], conditions, 0.5)}
        seed = {"seed": None, "artifact_sha256": None, "threshold": None, "detection": counts, "common": None,
                "position": None}
        identifier = sc.row_id(cell.short, "delay_doppler", tag, sc.ORACLE, sc.ORACLE, oracle=True)
        predictor = dict(dm.predictor_record(sc.ORACLE, sc.ORACLE, []), fitted=False)
        rows.append(base(identifier, "oracle", "delay_doppler", dm.PAIRED_SUPPORT, sc.ORACLE, sc.ORACLE, None, predictor,
                         [seed], [by], sc.cell_ids(cell.name, "delay_doppler", tag, sc.ORACLE, sc.ORACLE, oracle=True),
                         acquisition_of(tag), motion,
                         "an oracle row: a target-absent window of the stored channel holds no moving power and gives "
                         "no vector, so nothing is fitted. It counts the windows with moving power, and a window "
                         "without any is quiet and never missing"))
    # The detector on one window and one background: the CNN of an arm, and the statistics on its input.
    one = acquisition_of(sc.ONE_PERIOD)
    count = scan["windows"][sc.ONE_PERIOD]["validation"]["expected"] // 2
    expected = {"present": count, "absent": count}
    for arm in sc.CONTROL_ARMS:
        found, stage = control["arms"][arm], sc.ARM_STAGE[arm]
        support = dm.DEPLOYED_SUPPORT if arm.endswith("-deployed") else dm.PAIRED_SUPPORT
        kept = read_json(out / found["scores"]["file"])
        labels, pairs = facts_of(kept["windows"], job_windows)
        point = sc.operating_point(labels.count(0), common, cell.quick)
        calibration = {name: found["calibration"][name] for name in ("group", "label", "windows", "sha256")}
        seeds, by = [], []
        for fit in [fit for fit in job_fits["fits"] if fit["chain"] == "cusense_like" and fit["arm"] == arm]:
            scores = read_json(cell.source / "scores" / "cusense_like" / arm / f"seed-{fit['seed']}.json")["tested"][arm]
            if scores["windows"] != kept["windows"]:
                raise JobError(f"{cell.name}: the scores of {fit['id']} and the statistics of the arm {arm} are not on "
                               "one list of windows")
            entry = sc.seed_entry(fit["seed"], fit["artifact_sha256"], scores["logits"], labels, point, expected,
                                  fit["threshold"]["logit"], dmx.position_statistics(scores["errors_m"] or []))
            seeds.append(entry)
            by.append(conditioned(fit["seed"], scores["logits"], labels, pairs, entry))
        fields = [("template", stage), ("normalizer", stage), ("weights", stage), ("threshold", stage)]
        identifier = sc.row_id(cell.short, "cusense_like", sc.ONE_PERIOD, stage, stage, support)
        rows.append(base(identifier, "F14", "cusense_like", support, stage, stage, point,
                         dm.predictor_record(stage, stage, fields, support == dm.DEPLOYED_SUPPORT), seeds, by,
                         sc.cell_ids(cell.name, "cusense_like", sc.ONE_PERIOD, stage, stage, support, "cusense_like"), one,
                         sc.background_record("template", 1, "pooled", calibration, None,
                                              "the one template of the artifact: the mean of the target-absent "
                                              "training windows of the set, over its clutter states")))
        lines[identifier] = lines_of(kept["windows"], job_windows)
        for statistic in sc.STATISTICS:
            scores = kept["statistics"][statistic]
            entry = sc.seed_entry(None, found["templates_sha256"], scores, labels, point, expected)
            per_state = sc.TEMPLATE_SETS[statistic] == "per_clutter_state"
            predictor = dict(dm.predictor_record(stage, stage, [("template", stage), ("threshold", stage)]),
                             statistic=statistic, fitted=False)
            identifier = sc.row_id(cell.short, sc.CONTROL_CHAIN, sc.ONE_PERIOD, stage, stage, support, statistic)
            rows.append(base(identifier, "F14", sc.CONTROL_CHAIN, support, stage, stage, point, predictor, [entry],
                             [conditioned(None, scores, labels, pairs, entry)],
                             sc.cell_ids(cell.name, sc.CONTROL_CHAIN, sc.ONE_PERIOD, stage, stage, support, statistic), one,
                             sc.background_record(
                                 "template", len(found["states"]) if per_state else 1, sc.TEMPLATE_SETS[statistic],
                                 calibration, "training" if per_state else None,
                                 "one template for each clutter state of the training group, the nearest taken from the "
                                 "window alone" if per_state else "the one template of the artifact")))
            lines[identifier] = lines_of(kept["windows"], job_windows)
    # The floors of rule 14, with the diagonal rows of the CNN that the matrix of I-06 holds and this record does not.
    floors = sc.floors_of(rows, study["floors"])
    held = {row["tested_on"] for row in rows if row["chain"] == "cusense_like" and row["support"] == dm.PAIRED_SUPPORT}
    for row in job_matrix["rows"]:
        if row["chain"] == "cusense_like" and row["role"] == "F1" and row["trained_on"] not in held:
            area = (row["summary"].get("area_under_curve") or {}).get("least")
            floors.append({"row": row["id"], "role": "F1", "kind": "arm_of_a_pair", "area_under_curve": area,
                           "floor": study["floors"]["value"], "passes": area is not None and area >= study["floors"]["value"],
                           "of": sc.SOURCE_INDEX})
    # A quick check reads a few entries: it writes their floors and holds no row to them.
    blocked = [] if cell.quick else sc.blocked_of(floors)
    names = {item["row"] for item in blocked}
    by_id = {row["id"]: row for row in rows}
    wanted = {tag: evaluator.expected_windows(table, "validation", study["windows"][tag]["periods"]) for tag in sc.ENTRIES}
    members = evaluator.expected_members(table, "validation")
    pairs = []
    for family, first, second, key in sc.pairs_of(rows, records, names):
        if family == "F13":
            coverage = sc.member_coverage(lines[first], lines[second], members)
        else:
            coverage = dm.coverage(lines[first], lines[second], wanted[by_id[first]["acquisition"]["tag"]])
        pairs.append({"family": family, "row": first, "control": second, "varies": key, "cells": by_id[first]["cells"],
                      "coverage": coverage,
                      "at": f"{common['alerts']}/{common['of']}" if family == "F13" else "the target of rule 2"})
    # Every row of the matrix of I-06 by noise level and clutter state, from the scores it kept.
    matrix_by = []
    for path in sorted((cell.source / "scores").glob("*/*/*.json")):
        kept = read_json(path)
        for tested, scores in sorted(kept["tested"].items()):
            labels, pairs_of_windows = facts_of(scores["windows"], job_windows)
            trained = dm.arm_name(kept["trained_on"], kept["support"])
            matrix_by.append({"chain": kept["chain"], "trained": trained, "tested": tested, "seed": kept["seed"],
                              "row": f"{cell.short}-{dm.CHAINS[kept['chain']]['short']}-{trained}-on-{tested}",
                              "threshold": scores["threshold"],
                              "by": sc.by_condition(scores["logits"], labels, pairs_of_windows, conditions,
                                                    scores["threshold"])})
    spread = spread_record(cell, job_fits, job_windows, labels_of, heads, control)
    write_once(out / SPREAD_FILE, spread)
    registry = {"schema": sc.REGISTRY_SCHEMA, "index": sc.INDEX, "cell": cell.name, "mode": plan["mode"],
                "plan_sha256": plan["sha256"],
                "heads": [{key: fit[key] for key in ("id", "cell", "window", "trained_on", "artifact_sha256", "threshold",
                                                     "budget_sha256", "samples", "settings_sha256", "directory",
                                                     "spec_sha256", "weights_sha256", "frozen_utc")}
                          for fit in heads["fits"]],
                "templates": [{"id": f"ws-{cell.short}-templates-{arm}", "cell": cell.name, "arm": arm,
                               "sha256": found["templates_sha256"], "directory": found["directory"],
                               "templates": found["states"] + ["pooled"], "calibration": found["calibration"],
                               "delay": found["delay"], "spec_sha256": found["spec_sha256"]}
                              for arm, found in control["arms"].items()]}
    registry["counts"] = sc.check_registry(registry)
    write_once(out / REGISTRY_FILE, registry)
    record = {
        "schema": sc.CONTROLS_SCHEMA, "index": sc.INDEX, "selector": sc.SELECTOR, "cell": cell.name, "mode": plan["mode"],
        "plan_sha256": plan["sha256"], "source": {"index": sc.SOURCE_INDEX, "plan_sha256": plan["source"]["plan_sha256"]},
        "set": replay["set"], "group": "validation", "graded": False, "targets": plan["targets"],
        "operating_points": heads["operating_points"], "inputs": records, "window_of_record": sc.RECORD_ENTRY,
        "reproduced": scan["reproduced"], "rows": rows, "pairs": pairs, "floors": floors, "blocked": blocked,
        "floors_checked": not cell.quick, "matrix_by_condition": matrix_by,
        "same_bytes": control["same_bytes"],
        "position": {"file": RECORDS["position"], "sha256": digest(cell.record("position")),
                     "rows": len(position["rows"])},
        "files": {SPREAD_FILE: digest(out / SPREAD_FILE), REGISTRY_FILE: digest(out / REGISTRY_FILE),
                  FIDELITY_FILE: digest(out / FIDELITY_FILE)},
        "seconds": {"rows": time.monotonic() - started, "scan": scan["seconds"]},
        "note": "every count is that of the validation windows on which the thresholds of this record were frozen: "
                "the rows describe the build and are no result. The two chains read different information and no pair "
                "ranks one beside the other (rule 13). The held-out entries are read under the frozen protocol"}
    record["counts"] = sc.check_controls(record)
    write_once(cell.record("rows"), record)
    return record


def plan_budget(job_fits, chain):
    return job_fits["budget_sha256"][chain]


def spread_record(cell, job_fits, job_windows, labels_of, heads, control):
    """The spread of two fits of one seed on the same tensors, for both fitted chains (rule 15)."""
    plan, study, out = cell.plan, cell.study, cell.directory
    first, second = study["spread"]["fits"]
    sampling = plan["protocol"]["resampling"]
    found = []
    for seed in plan["source"]["seeds"]:
        for tested in study["spread"]["tested"]:
            sides = []
            for arm in (first, second):
                kept = read_json(cell.source / "scores" / "cusense_like" / arm / f"seed-{seed}.json")["tested"][tested]
                sides.append({"logits": kept["logits"], "threshold": kept["threshold"], "windows": kept["windows"]})
            if sides[0]["windows"] != sides[1]["windows"]:
                raise JobError(f"{cell.name}: the two fits of the seed {seed} were not scored on one list of windows")
            known = [job_windows[name] for name in sides[0]["windows"]]
            made = sc.spread_of_two(sides[0], sides[1], [item["episode"] for item in known],
                                    [labels_of[item["case"]] for item in known], sampling["seed"], sampling["count"])
            found.append(dict(made, chain="cusense_like", seed=seed, tested=tested, fits=[first, second]))
    heads_by = {(fit["window"], fit["arm"]): fit for fit in heads["fits"]}
    linear = []
    for tag in sc.ENTRIES:
        mine, theirs = heads_by[(tag, first)], heads_by[(tag, second)]
        scores = [read_json(out / "scores" / "delay_doppler" / tag / f"{arm}.json")["tested"] for arm in (first, second)]
        item = {"chain": "delay_doppler", "window": tag, "fits": [first, second],
                "same_weights": mine["weights_sha256"] == theirs["weights_sha256"],
                "same_normalizer": mine["normalizer_sha256"] == theirs["normalizer_sha256"],
                "threshold_difference": abs(mine["threshold"]["logit"] - theirs["threshold"]["logit"])}
        if second in scores[0] and second in scores[1]:
            a, b = scores[0][second], scores[1][second]
            item["decisions_that_differ"] = sum(
                (x > mine["threshold"]["logit"]) != (y > theirs["threshold"]["logit"])
                for x, y in zip(a["logits"], b["logits"]))
            item["windows"] = len(a["logits"])
        linear.append(item)
    return {"schema": sc.SPREAD_SCHEMA, "index": sc.INDEX, "cell": cell.name, "mode": plan["mode"],
            "plan_sha256": plan["sha256"], "group": "validation", "graded": False,
            "same_bytes": control["same_bytes"], "resampling": sampling,
            "cusense_like": found, "delay_doppler": linear,
            "what": "two fits of one seed on the tensors of o1_grid and of o2_pilot_ls, which are equal by hash: what "
                    "they differ by is the floor under a difference between two rows of that chain (rule 15). The fit "
                    "of the linear head is deterministic"}


RUNNERS = {"scan": stage_scan, "fit": stage_fit, "score": stage_score, "control": stage_control,
           "position": stage_position, "rows": stage_rows}


def run(plan, study, job, source, only_cells=None, only_stages=None, say=print):
    """Run or resume a job. Returns 0 when every stage of every cell asked for has its record."""
    job = Path(job)
    job.mkdir(parents=True, exist_ok=True)
    if (job / "job.json").is_file():
        known = read_json(job / "job.json")
        if known.get("plan", {}).get("sha256") != plan["sha256"]:
            raise JobError(f"{shown(job)} holds the job of the plan {str(known.get('plan', {}).get('sha256'))[:16]}, and "
                           f"this plan is {plan['sha256'][:16]}: a changed study runs in a directory of its own")
    else:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=False).stdout.strip() or None
        write_once(job / "job.json", {"schema": JOB_SCHEMA, "plan": plan, "source": shown(source),
                                      "created_utc": utc_now(), "host": platform.node(), "commit": commit,
                                      "python": platform.python_version()})
    stages = [stage for stage in STAGES if only_stages is None or stage in only_stages]
    for name in plan["cells"]:
        if only_cells is not None and name not in only_cells:
            continue
        cell = Cell(plan, study, name, job, source, say)
        for stage in stages:
            if cell.record(stage).is_file():
                say(f"stage_controls: {name} {stage}: done ({shown(cell.record(stage))})")
                continue
            earlier = [before for before in STAGES[:STAGES.index(stage)] if not cell.record(before).is_file()]
            if earlier:
                raise JobError(f"{name}: the stage {stage} needs the record of the stage {earlier[0]} first")
            say(f"stage_controls: {name} {stage}: started {utc_now()}")
            begun = time.monotonic()
            RUNNERS[stage](cell)
            say(f"stage_controls: {name} {stage}: finished in {time.monotonic() - begun:.0f} s")
    return 0 if complete(plan, job) else 1


def state(plan, job):
    """What a job directory holds: {cell: {stage: the file of its record or None}}."""
    job = Path(job)
    return {name: {stage: (shown(job / name / RECORDS[stage]) if (job / name / RECORDS[stage]).is_file() else None)
                   for stage in STAGES} for name in plan["cells"]}


def complete(plan, job):
    return all(all(found.values()) for found in state(plan, job).values()) \
        and all((Path(job) / name / beside).is_file() for name in plan["cells"] for beside in COPIED)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("plan", "run", "status"))
    parser.add_argument("--study", type=Path, help=f"the declared study (default: {STUDY})")
    parser.add_argument("--job", type=Path, help="the job directory (default: results/runs/i06-controls-<plan hash>)")
    parser.add_argument("--source", type=Path,
                        help=f"the directory of the job of {sc.SOURCE_INDEX} to read (default: that of its plan)")
    parser.add_argument("--probe", action="store_true", help="read a quick job of I-06, which --source names")
    parser.add_argument("--cell", action="append", choices=tuple(dm.CELL_SHORT), help="only this cell (repeatable)")
    parser.add_argument("--stage", action="append", choices=STAGES, help="only this stage (repeatable)")
    args = parser.parse_args(argv)
    try:
        if args.probe and args.source is None and args.command == "run":
            raise JobError("--probe reads the quick job of I-06 that a quick check left: name its directory with --source")
        plan, study, _, source, present = resolve(args.study, args.source, args.probe)
        job = args.job or default_job(plan)
        if args.command == "plan":
            describe(plan, job, source, present)
            print("stage_controls: the plan resolves; no archive was read and nothing was written")
            return 0
        if args.command == "status":
            describe(plan, job, source, present)
            for name, found in state(plan, job).items():
                print(f"  {name}: " + ", ".join(f"{stage} {'done' if found[stage] else 'open'}" for stage in STAGES))
            print("stage_controls: the job is " + ("complete" if complete(plan, job) else "not complete"))
            return 0 if complete(plan, job) else 1
        if not present:
            raise JobError(f"{shown(source)} holds no job of {sc.SOURCE_INDEX}: this step reads what that job kept. Name "
                           "its directory with --source")
        status = run(plan, study, job, source, args.cell, args.stage)
        print(f"stage_controls: the job in {shown(job)} is " + ("complete" if status == 0 else "not complete: stages remain"))
        return status
    except (JobError, dm.DomainError, ws.WorkshopError, ValueError, OSError) as error:
        print(f"stage_controls: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
