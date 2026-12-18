#!/usr/bin/env python3
"""The job of implementation index I-19: the learned suppressor of the released SRS chain (selector srs_suppressor).

A step of the review addendum of the workshop paper (docs/dev/DEVELOPMENT_PEER_REVIEW.md), family
F15. The released chain is the detection of the pinned NVIDIA Aerial ISAC SDK, and its one
learned stage is NeuralMTI, in early access. It runs in the environment isac-sdk of I-08, from
the SDK's own command, on a set that is traced for it at the numerology of its checkpoint, and
the two environments exchange files. Nothing of the SDK is fitted here, and no chain of this
project is fitted on the set.

    python scripts/run_srs_suppressor.py preflight            the checkpoint and the answer of its stage to the cell
    python scripts/run_srs_suppressor.py plan                 what the job would run; launches nothing
    python scripts/run_srs_suppressor.py approve --cost FILE --set-budget FILE --by NAME
    python scripts/run_srs_suppressor.py run --cost FILE      run or resume the job
    python scripts/run_srs_suppressor.py status

The preflight comes before anything is traced: a trace of hours is not spent on a cell that the
checkpoint refuses in seconds. It writes the record released-checkpoint/v1, and the cell is
held to what that record states.

The job proves the environment first, once, into verify.json, by the function of I-08. Then
eleven stages, each of which ends with one record, is never run twice and overwrites nothing:

  set        the set by the tool of I-03 as it is, on the configuration of this step: the
             recorded approval of its plan, the trace, which is the night and uses the CPU
             alone, and every hash again                                                set.json
  occasions  the stage of I-07, called as functions on the entries of the group: the grid of
             every occasion, the least squares on the comb and what the SRS estimator of the
             pin reports on the executing backend                                 occasions.json
  export     the export of I-08, in which a member holds every occasion of its entry  export.json
  traces     baselines/aerial_isac_sdk/members_trace.py, in isac-sdk: each member a UE of its
             own, under both conditions of the receive chain                         traces.json
  example    the release on its own example, or its blocked cell                    example.json
  shipped    both arms as shipped on the validation negatives of each condition     shipped.json
  points     the search of cfar.pfa for each arm and condition, on the negatives alone, and the
             record that freezes every point, with its hash                          points.json
  detect     behind the freeze: the positives of every arm, condition and point, and the
             control of the phase compensation                                       detect.json
  timing     the time of an interval as the SDK's own real-time replay states it     timing.json
  oracle     the floor: the stored channel on the decided intervals, and where the truth lies
                                                                                     oracle.json
  rows       the rows of F15, the pairs and the planned cells of the family            rows.json

When every stage has its record the job writes srs_suppressor.json.

The stage set launches no receiver and takes no lock. Every later stage holds the host by rule
G5 of the guard. The quick check of the step, make check-i19, runs the smallest instance of
this job with --probe inside its run directory, on a probe of the set that it traces there, and
writes cost.json and set_budget.json. The job starts with that cost and with the two recorded
approvals. It is in no gate: make accept-i19 reads what it left.

How the stages of I-07 and I-08 are called. Their tools hold a study to the index of their own
step and to the two cells of protocol W, so neither takes the study of this step. The functions
that do the work take a cell and its records as arguments, and this tool calls those: the
fixture and the replay of scripts/source_stage.py, with the group of this step in the constant
ROLES that they read, the launches of a part as the collection set them, and the export and the
proof of the environment of I-08. No file of either step is edited, and no kept job of either
is read.
"""

import argparse
import contextlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import channel_sources as cs  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
from ocudu_cuda_isac.evaluation import stage_controls as sc  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import check_pins  # noqa: E402
import research_sets  # noqa: E402
import run_srs_baseline as baseline_tool  # noqa: E402
import source_stage as kept_tool  # noqa: E402
from source_stage import Host, JobError, digest, line_fit, printable, read_json, set_aside, shown, utc_now, write_once  # noqa: E402

STUDY = "experiments/infocom_ws/addendum/suppressor/suppressor.json"
JOB_SCHEMA = "ws-suppressor-job/v1"
COST_SCHEMA = "srs-suppressor-cost/v1"
APPROVAL_SCHEMA = "ws-suppressor-job-approval/v1"
SDK_RUN_SCHEMA = "suppressor-sdk-run/v1"
STAGES = ("set", "occasions", "export", "traces", "example", "shipped", "points", "detect", "timing", "oracle", "rows")
RECORDS = {"set": "set.json", "occasions": "occasions.json", "export": "export.json", "traces": "traces.json",
           "example": "example.json", "shipped": "shipped.json", "points": "points.json", "detect": "detect.json",
           "timing": "timing.json", "oracle": "oracle.json", "rows": "rows.json"}
# The stage set traces on the CPU and launches no receiver: it holds no lock, so that a night of tracing does not
# hold the host against a run on its GPU.
UNLOCKED = ("set",)
VERIFY_FILE, RECORD_FILE, CELLS_FILE = baseline_tool.VERIFY_FILE, "srs_suppressor.json", "cells.jsonl"
CASES = ("negatives", "positives")
SIZING = "sizing"
RESULTS = baseline_tool.RESULTS
# A launch of the native tool in which the device made no estimator is set aside and made again, at most this many
# times at one start, as the collection of the campaign did (rules 33 and 49 of the testing page).
SRS_LAUNCHES = 3
# The corrections that the measured application names for a link and that this step knows: the timing advance, as
# in I-08, and the phase compensation, for which the study holds a control.
KNOWN_CORRECTIONS = ("phase", "timing_advance")
# A unit module stands a tracer double here. None is the tracer of the simulation environment.
TRACER_FACTORY = None


def located(path):
    return Path(path) if Path(path).is_absolute() else ROOT / path


def launch(*args, **kwargs):
    """One command with its output in a log: the launcher of I-08, read where it is called so that a double answers."""
    return baseline_tool.launch(*args, **kwargs)


def write_lines(path, lines):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines), encoding="ascii")
    return {"file": path.name, "sha256": digest(path), "lines": len(lines)}


def read_lines(path):
    return [json.loads(text) for text in Path(path).read_text(encoding="ascii").splitlines() if text.strip()]


# ---------------------------------------------------------------- the checkpoint
def checkpoint_path(study):
    return ROOT / study["checkpoint"]["directory"] / study["checkpoint"]["file"]


def read_checkpoint(study, commit):
    """The record of the preflight and the file it names, held to each other. Returns (record, path of the weights)."""
    path = ROOT / study["checkpoint"]["record"]
    if not path.is_file():
        raise JobError(f"{shown(path)} does not exist: the preflight comes before anything is traced. Run: python "
                       "scripts/run_srs_suppressor.py preflight")
    record = sp.check_checkpoint(read_json(path), commit)
    weights = located(record["weights"]["path"])
    if not weights.is_file():
        raise JobError(f"the weights {shown(weights)} that the record of the preflight names are not on this host: run "
                       "the preflight here")
    if digest(weights) != record["weights"]["sha256"]:
        raise JobError(f"{shown(weights)} does not have the SHA-256 that the record of the preflight holds, "
                       f"{record['weights']['sha256'][:16]}: a run with another file is no arm")
    return record, weights


def preflight_request(study, plan, sdk, weights, others=()):
    """What the preflight in isac-sdk reads: the cell as its profile declares it, the cadence and where the weights lie."""
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import srs_baseline as export_tool

    declared = study["probe"]["preflight"]
    asked = []
    for name in others:
        try:
            resource = export_tool.resource_of(cells.load(name))
        except export_tool.ExportError:
            continue
        asked.append({"resource": resource, "occasion_period_ns": export_tool.occasion_period_ns(resource)})
    return {"sdk_root": str(sdk.export), "detection_file": study["sdk"]["detection_file"],
            "simulation_file": study["release"]["simulation_file"], "device": study["run"]["device"],
            "checkpoint": {"path": str(weights)},
            "cell": {"resource": plan["cell"]["resource"], "occasion_period_ns": plan["cell"]["occasion_period_ns"]},
            "other_cells": asked,
            "cadence": {"interval_occasions": plan["cadence"]["interval_occasions"],
                        "step_occasions": plan["cadence"]["step_occasions"]},
            "ue": {"imsi_base": study["trace"]["imsi_base"], "rnti_base": study["trace"]["rnti_base"]},
            "synthetic": dict(declared)}


def checkpoint_record(study, plan, found, weights):
    """The record released-checkpoint/v1 of what the preflight read. Refused where the study expects another file."""
    drift, cadence = study["impairments"], plan["cadence"]
    simulation = found["simulation_file"]
    stated = simulation["impairments"]
    if sorted(stated) != sorted(drift["expected"]) or any(float(stated[key]) != float(drift["expected"][key]) for key in stated):
        raise JobError(f"the file of the pin, {simulation['path']}, holds the impairments {json.dumps(stated, sort_keys=True)}, "
                       f"and the study expects {json.dumps(drift['expected'], sort_keys=True)}: the values are those of the "
                       "file, so the study is written from it before a trace")
    if float(simulation["snapshot_interval_s"]) != float(drift["expected_snapshot_interval_s"]):
        raise JobError(f"the file of the pin places an interval every {simulation['snapshot_interval_s']:g} s, and the study "
                       f"declares {drift['expected_snapshot_interval_s']:g} s")
    trained = found["trained_chain"]
    if int(trained.get("window_size", -1)) != cadence["interval_occasions"]:
        raise JobError(f"the checkpoint holds an interval of {trained.get('window_size')} occasions, and the study declares "
                       f"{cadence['interval_occasions']}: the checkpoint decides, and the study is written from it")
    for name in ("as_written", "rx_drift"):
        answer = found["answer"][name]
        if answer.get("status") != 0 or answer.get("stage") != "ran" \
                or answer.get("intervals") != study["probe"]["preflight"]["intervals"]:
            raise JobError(f"the stage of the checkpoint did not answer a synthetic trace of {plan['cell']['name']} "
                           f"{'as written' if name == 'as_written' else 'under rx_drift'}: status {answer.get('status')}, "
                           f"{answer.get('intervals')} intervals, {printable(answer.get('message'), 600)!r}")
    record = {
        "schema": sp.CHECKPOINT_SCHEMA, "index": sp.INDEX, "label": sp.LABEL,
        "sdk": {"name": sp.SDK_NAME, "commit": plan["sdk"]["commit"], "version": found["software"]["sdk"]},
        "weights": dict(found["weights"], path=shown(weights)),
        "early_access": True, "trained_on": study["checkpoint"]["trained_on"],
        "trained_chain": trained, "train_config": found["train_config"], "derived": found["derived"],
        "tolerance": found["tolerance"],
        "detection_file": found["detection_file"], "simulation_file": simulation,
        "cadence": {"interval_occasions": cadence["interval_occasions"], "step_occasions": cadence["step_occasions"],
                    "snapshot_interval_s": float(simulation["snapshot_interval_s"]),
                    "slot_rate_hz": cadence["slot_rate_hz"],
                    "of": "the step between two intervals that the file of the pin states, at the slot rate of the cell"},
        "answer": found["answer"],
        "refusals": {name: {key: answer.get(key) for key in ("status", "stage", "message", "carrier_hz", "scs_hz",
                                                             "slot_rate_hz", "pilots", "antennas")}
                     for name, answer in sorted(found["refusals"].items())},
        "software": found["software"], "utc": utc_now()}
    record["sha256"] = sp.sha256_of(record)
    return sp.check_checkpoint(record, plan["sdk"]["commit"])


def preflight(study, plan, say=print):
    """Read the checkpoint and ask its stage, in isac-sdk, and write the record of the step. Returns 0 where the cell
    is the one that the checkpoint was trained on."""
    from ocudu_cuda_isac.episodes import cell as cells

    sdk = baseline_tool.Sdk(study)
    if not sdk.python.is_file():
        raise JobError(f"the environment {study['sdk']['environment']} is not made: make baseline-env")
    if not sdk.export.is_dir():
        raise JobError(f"the export of the pinned commit, {shown(sdk.export)}, is not made: make baseline-env")
    weights = checkpoint_path(study)
    weights.parent.mkdir(parents=True, exist_ok=True)
    # Every preflight has a directory of its own, beside the weights that the study names: two preflights of one
    # second do not meet, and a study whose paths lie elsewhere writes nothing below the build directory of the tree.
    held = weights.parent / "preflight"
    held.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=utc_now().replace(":", "") + "-", dir=held))
    (work / "work").mkdir()
    request = preflight_request(study, plan, sdk, weights, ws.AXES["cell"])
    (work / "request.json").write_text(json.dumps(request, indent=1, sort_keys=True) + "\n", encoding="ascii")
    command = [sdk.python, "-I", sdk.adapter / "suppressor_preflight.py", "--request", work / "request.json", "--work",
               work / "work", "--output", work / "preflight.json"]
    say("run_srs_suppressor: the preflight, in isac-sdk: " + shlex.join(str(word) for word in command))
    status, last = launch(command, work / "preflight.log", study["sdk"]["timeout_s"], baseline_tool.sdk_env(), cwd=work)
    found = read_json(work / "preflight.json") if (work / "preflight.json").is_file() else {}
    if status != 0 or found.get("weights") is None:
        raise JobError(f"the preflight ended with status {status}: {found.get('refused') or last} "
                       f"({shown(work / 'preflight.log')}). The weights are fetched by download_weights() of the pin from "
                       "its repository: where this host does not reach it, put the file that the pinned source names at "
                       f"{shown(weights)} and run the preflight again; its SHA-256 is held either way")
    record = checkpoint_record(study, plan, found, weights)
    held = record["weights"]
    say(f"  weights: {held['repository']} at {held['revision']}, {held['file']}, {held['bytes']} bytes, SHA-256 "
        f"{held['sha256'][:16]}, which is the one that the pinned source names; "
        + ("fetched by this run" if held["fetched_by_this_run"] else "found on this host") + f" ({held['path']})")
    trained, derived = record["trained_chain"], record["derived"]
    say(f"  trained chain: {float(trained['carrier_freq_hz']) / 1e9:.5f} GHz, {float(trained['subcarrier_spacing_hz']) / 1e3:g} "
        f"kHz, {float(trained['slot_rate_hz']):g} occasions a second, intervals of {trained['window_size']}, SRS "
        f"configuration {trained['srs_config_idx']} on comb {trained['srs_comb_size']}, {trained['n_ant']} antennas; a "
        f"map of {derived['map']}, a range bin of {derived['range_bin_m']:.3f} m and a velocity bin of "
        f"{derived['velocity_bin_mps']:.4f} m/s, held within {100 * record['tolerance']['bin_relative']:g} percent")
    simulation = record["simulation_file"]
    say(f"  the file of the pin {simulation['path']} {simulation['sha256'][:16]}: an interval every "
        f"{simulation['snapshot_interval_s']:g} s, impairments {json.dumps(simulation['impairments'], sort_keys=True)}")
    for name, answer in record["answer"].items():
        nearest = answer.get("nearest")
        say(f"  answer {name}: stage {answer.get('stage')}, {answer.get('intervals')} intervals, "
            f"{answer.get('observations')} observations"
            + (f", nearest to the target at {nearest['range_m']:.2f} m and {nearest['velocity_mps']:.2f} m/s where it "
               f"was set at {answer['set']['path_m']:g} m and {answer['set']['rate_mps']:g} m/s" if nearest else ""))
    for name, answer in record["refusals"].items():
        say(f"  {name}: " + (f"refused by the SDK: {printable(answer['message'], 400)}" if answer["status"] != 0 else
                             "NOT refused by the SDK"))
    profile = cells.load(plan["cell"]["name"])
    refusals = sp.cell_refusals(profile, record)
    if refusals:
        refused = work / "checkpoint-refused.json"
        refused.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")
        say(f"run_srs_suppressor: the checkpoint refuses the cell {plan['cell']['name']}: " + "; ".join(refusals))
        say(f"  the checkpoint decides, and the profile is written from it. Nothing was recorded in the tree; what the "
            f"preflight read is in {shown(refused)}")
        return 1
    path = ROOT / study["checkpoint"]["record"]
    if path.is_file():
        known = read_json(path)
        if (known.get("weights") or {}).get("sha256") == held["sha256"] and (known.get("sdk") or {}).get("commit") \
                == record["sdk"]["commit"] and known.get("trained_chain") == record["trained_chain"]:
            say(f"run_srs_suppressor: {shown(path)} holds this checkpoint already and is kept as it is; what this run "
                f"read is in {shown(work)}")
            return 0
        raise JobError(f"{shown(path)} holds the record of another checkpoint or another commit of the SDK: move it away "
                       "and run the preflight again")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")
    say(f"run_srs_suppressor: the cell {plan['cell']['name']} is the one that the checkpoint states; recorded in "
        f"{shown(path)} ({record['sha256'][:16]}): commit it with the approvals of the step")
    return 0


# ---------------------------------------------------------------- the plan
def tool_config(study):
    return research_sets.load_config(ROOT / study["set"]["tool_config"])


def resolve(study_path=None, probe=False):
    """Everything the job is made of, resolved and hashed, before anything is launched. Returns (plan, study, protocol).

    The plan holds the name and the version of the protocol and no status of it, so that the
    freeze of the addendum moves no directory of this step (rule 59). It holds nothing that a
    host measured, and nothing of a set as a disk holds it: the set is traced by the job.
    """
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import research_set as research
    from ocudu_cuda_isac.episodes import srs_baseline as export_tool
    from ocudu_cuda_isac.episodes import srs_suppressor as evaluator

    study_path = Path(study_path or ROOT / STUDY)
    study = sp.check_study(read_json(study_path))
    protocol = ws.load_json(ROOT / study["records"] / ws.PROTOCOL_FILE)
    if protocol["protocol"] != study["protocol"]["protocol"] or protocol["version"] != study["protocol"]["version"]:
        raise JobError(f"the study stands behind protocol {study['protocol']['protocol']} version "
                       f"{study['protocol']['version']}, and the tree holds {protocol['protocol']} version "
                       f"{protocol['version']}")
    sp.check_group(study["group"])
    lock = check_pins.load_lock(ROOT)[sp.SDK_NAME]
    try:
        profile = cells.load(study["cell"]["name"])
        resource = export_tool.resource_of(profile)
        whole = evaluator.check_set(research.load_set(ROOT / study["set"]["config"]), study, profile)
    except (cells.CellError, export_tool.ExportError, research.ResearchError, evaluator.SetError) as error:
        raise JobError(str(error)) from None
    period_ns = export_tool.occasion_period_ns(resource)
    rate = 1e9 / period_ns
    sp.check_entry_occasions(whole.periods, study, rate)
    occasions = study["probe"]["periods"] if probe else whole.periods
    cadence = sp.cadence_of(study, rate, occasions)
    if cadence["intervals"] < 1 or (not probe and cadence["intervals"] != study["cadence"]["intervals"]):
        raise JobError(f"an entry of {occasions} occasions holds {cadence['intervals']} intervals at the cadence of the "
                       f"study, which declares {study['cadence']['intervals']}")
    region = sp.search_region(resource["srs"]["pilots"], resource["srs"]["comb_size"], resource["carrier"]["scs_hz"],
                              study, period_ns * 1e-9)
    held = study["occasions"]
    if digest(ROOT / held["study_of"]) != held["study_sha256"]:
        raise JobError(f"{held['study_of']} has another hash than {held['study_sha256'][:16]}, which the study of this step "
                       f"names: the stage of {sb.SOURCE_INDEX} is called with the tolerances and the backends of that file, "
                       "and it is not edited")
    kept_study = read_json(ROOT / held["study_of"])
    adapter = ROOT / study["sdk"]["adapter"]
    plan = {"schema": JOB_SCHEMA, "index": sp.INDEX, "label": sp.LABEL, "mode": "probe" if probe else "job",
            "study": {"path": shown(study_path), "sha256": digest(study_path)},
            "protocol": {"protocol": protocol["protocol"], "version": protocol["version"]},
            "sdk": {"name": sp.SDK_NAME, "commit": lock["commit"], "url": lock["url"]},
            "group": study["group"],
            "cell": {"name": study["cell"]["name"], "short": study["cell"]["short"],
                     "profile_sha256": cells.profile_sha256(profile), "resource": resource, "occasion_period_ns": period_ns,
                     "facts": sp.cell_facts(profile)},
            "set": {"id": whole.set_id, "config_sha256": whole.config_sha256, "common_sha256": whole.common_sha256,
                    "periods": whole.periods,
                    "probe": {"periods": study["probe"]["periods"],
                              "validation_per_trajectory": study["probe"]["validation_per_trajectory"]} if probe else None},
            "occasions": {"index": sb.SOURCE_INDEX, "study_sha256": held["study_sha256"],
                          "backends": list(kept_study["replay"]["backends"]),
                          "executing_backend": kept_study["replay"]["executing_backend"],
                          "entries_per_run": study["probe"]["entries_per_run"] if probe else held["entries_per_run"],
                          "launches": SRS_LAUNCHES},
            "cadence": cadence, "search_region": region,
            "adapter": {name: digest(adapter / name) for name in ("members_trace.py", "to_trace.py")},
            "sizes": list(study["probe"]["sizes"]) if probe else None}
    plan["sha256"] = sp.sha256_of(plan)
    return plan, study, protocol


def default_job(plan):
    return ROOT / "results" / "runs" / f"i19-suppressor-{plan['sha256'][:16]}"


def binding_of(plan):
    """What a cost and an approval bind of a plan: the study, the pin, the cell and the set by its configuration.
    Nothing that a host measured. The quick job and the job of one study have one binding."""
    return sp.sha256_of({"index": plan["index"], "study_sha256": plan["study"]["sha256"], "sdk": plan["sdk"]["commit"],
                         "profile_sha256": plan["cell"]["profile_sha256"], "set": plan["set"]["id"],
                         "set_config_sha256": plan["set"]["config_sha256"], "common_sha256": plan["set"]["common_sha256"],
                         "occasions_study_sha256": plan["occasions"]["study_sha256"], "adapter": plan["adapter"]})


def describe(plan, study, job, say=print):
    """What the job would run. Returns the things of this host that it needs and that are missing, as text."""
    sdk = baseline_tool.Sdk(study)
    cadence, region, cell = plan["cadence"], plan["search_region"], plan["cell"]
    say(f"run_srs_suppressor: plan {plan['sha256'][:16]} ({plan['mode']}), study {plan['study']['path']} "
        f"{plan['study']['sha256'][:16]}, behind protocol {plan['protocol']['protocol']} version "
        f"{plan['protocol']['version']}, under the label {plan['label']}")
    say(f"  job directory: {shown(job)}")
    facts = cell["facts"]
    say(f"  cell {cell['name']} {cell['profile_sha256'][:16]}: {facts['carrier_hz'] / 1e9:.5f} GHz, "
        f"{facts['scs_hz'] / 1e3:g} kHz, {facts['slot_rate_hz']:g} occasions a second, SRS configuration "
        f"{facts['configuration_index']} on comb {facts['comb_size']}, {facts['antennas']} antennas; a cell of the addendum "
        f"and no entry of the axis cell ({', '.join(ws.AXES['cell'])})")
    say(f"  set {plan['set']['id']} {plan['set']['config_sha256'][:16]}: entries of {plan['set']['periods']} occasions"
        + ("" if plan["set"]["probe"] is None else f"; the quick job traces a probe of {plan['set']['probe']['periods']} "
           f"occasions with {plan['set']['probe']['validation_per_trajectory']} entries of a validation trajectory")
        + f"; group {plan['group']}")
    say(f"  cadence: intervals of {cadence['interval_occasions']} occasions, {1e3 * cadence['interval_s']:g} ms, one every "
        f"{cadence['step_occasions']} occasions, {cadence['snapshot_interval_s']:g} s; an entry of {cadence['occasions']} "
        f"occasions holds {cadence['intervals']}, of which the last {cadence['decided']} are decided on and "
        f"{len(cadence['history_intervals'])} fill the history of the stage")
    say(f"  search region: {region['delay_bins']} delay bins of {region['delay_resolution_ns']:.2f} ns, "
        f"{region['delay_ns'][0]:.1f} to {region['delay_ns'][1]:.1f} ns, and {region['doppler_hz'][0]:g} to "
        f"{region['doppler_hz'][1]:g} Hz inside an unambiguous span of {region['doppler_unambiguous_hz'][1]:g} Hz; a "
        f"Doppler cell of an interval is {sp.doppler_cell_mps(facts['carrier_hz'], cadence['interval_s']):.3f} m/s of path "
        "rate")
    say(f"  occasions: the stage of {plan['occasions']['index']} on the backends "
        f"{', '.join(plan['occasions']['backends'])}, executing {plan['occasions']['executing_backend']}, in runs of "
        f"{plan['occasions']['entries_per_run']} entries, at most {plan['occasions']['launches']} launches of a part")
    say(f"  arms: {', '.join(study['arms'])}; conditions: {', '.join(study['conditions'])}, the pair of record under "
        f"{study['pair_of_record']}; points: {', '.join(study['points'])}; controls: "
        + (", ".join(control["id"] for control in study["controls"]) or "none")
        + f"; detection file {study['sdk']['detection_file']}; device {study['run']['device']}")
    say(f"  SDK: {sp.SDK_NAME} at {sdk.commit[:12]}; export {shown(sdk.export)} "
        + ("exists" if sdk.export.is_dir() else "is NOT made") + f"; environment {shown(sdk.environment)} "
        + ("exists" if sdk.python.is_file() else "is NOT made: make baseline-env"))
    missing = []
    if not sdk.python.is_file():
        missing.append("the environment isac-sdk")
    record = ROOT / study["checkpoint"]["record"]
    if not record.is_file():
        say(f"  checkpoint: {shown(record)} is NOT written: the preflight comes before anything is traced")
        missing.append("the record of the preflight")
    else:
        try:
            from ocudu_cuda_isac.episodes import cell as cells

            held = sp.check_checkpoint(read_json(record), sdk.commit)
            refusals = sp.cell_refusals(cells.load(cell["name"]), held)
            say(f"  checkpoint: {held['weights']['file']} at {held['weights']['revision']}, SHA-256 "
                f"{held['weights']['sha256'][:16]}, in early access; "
                + ("the cell is the one that it states" if not refusals else "it REFUSES the cell: " + "; ".join(refusals)))
            if refusals:
                missing.append("a cell that the checkpoint states")
            if not located(held["weights"]["path"]).is_file():
                missing.append("the weights of the checkpoint")
        except sp.SuppressorError as error:
            say(f"  checkpoint: {shown(record)} is refused: {error}")
            missing.append("a record of the preflight that holds")
    if plan["mode"] == "job":
        try:
            config = tool_config(study)
            state, directory = research_sets.state_of(config, research_sets.load_sets(config)[0])
            approval = research_sets.read_approval(config)
            say(f"  set on this host: {state} ({shown(directory)}); approval of its plan: "
                + ("none" if approval is None else f"{approval['plan_sha256'][:16]} by {approval['approved_by']}"))
        except (research_sets.ResearchError, ValueError) as error:
            say(f"  set: {error}")
        approval = read_approval(study)
        say("  approval of the job: " + ("none" if approval is None else
                                         f"by {approval.get('approved_by')} at {approval.get('utc')}, binding "
                                         f"{str(approval.get('binding_sha256'))[:16]}"
                                         + ("" if approval.get("binding_sha256") == binding_of(plan) else
                                            ", which is NOT that of this tree")))
    else:
        say(f"  quick job: runs of the SDK on {plan['sizes']} members, {study['probe']['bisections']} bisections of a "
            f"search where the job has {study['points']['at_point']['search']['bisections']}, runs of the native tool of "
            f"{plan['occasions']['entries_per_run']} entries")
    return missing


# ---------------------------------------------------------------- cost and approval
def read_approval(study):
    path = ROOT / study["cost"]["approval"]
    return read_json(path) if path.is_file() else None


def check_cost(plan, cost):
    if not isinstance(cost, dict) or cost.get("schema") != COST_SCHEMA:
        raise JobError(f"the cost is no {COST_SCHEMA} record: it is cost.json of make check-i19")
    if (cost.get("job") or {}).get("binding_sha256") != binding_of(plan):
        raise JobError(f"the cost was written for the study {str((cost.get('job') or {}).get('binding_sha256'))[:16]}, and "
                       f"the tree holds {binding_of(plan)[:16]}: write the cost of this tree first, with make check-i19")
    return cost


def approval_of(plan, cost, approved_by, note=None):
    """The ws-suppressor-job-approval/v1 record of one reviewed cost. It binds the study and nothing of a host."""
    check_cost(plan, cost)
    if not isinstance(approved_by, str) or not approved_by.strip() or not approved_by.isascii():
        raise JobError("an approval names who approved, in ASCII")
    if cost.get("fits_free_disk") is False:
        raise JobError("the cost says that the disk of the host that measured it does not hold the job: a plan that the "
                       "disk does not hold is not approved")
    return {"schema": APPROVAL_SCHEMA, "index": plan["index"], "label": plan["label"], "approved_by": approved_by.strip(),
            "utc": utc_now(), "binding_sha256": binding_of(plan), "study": dict(plan["study"]),
            "cost": {"hours": cost["hours"], "bytes": cost["bytes"], "rule": cost["rule"], "measured_on": cost.get("host")},
            "note": note}


def check_start(plan, study, cost, say=print):
    """May the job start? It names the cost of the quick check of this tree and the recorded approval of it."""
    check_cost(plan, cost)
    say(f"run_srs_suppressor: the quick check wrote about {cost['hours']:.1f} h and {cost['bytes'] / 1e9:.0f} GB for this "
        f"job on {cost.get('host')}, the trace of the set among it")
    approval = read_approval(study)
    if approval is None or approval.get("schema") != APPROVAL_SCHEMA or approval.get("binding_sha256") != binding_of(plan):
        raise JobError(f"{study['cost']['approval']} holds no approval of this study. Review cost.json and set_budget.json "
                       "of make check-i19, then: python scripts/run_srs_suppressor.py approve --cost FILE --set-budget "
                       "FILE --by NAME")
    say(f"  approved by {approval['approved_by']} at {approval['utc']} ({study['cost']['approval']})")
    return approval


# ---------------------------------------------------------------- the job and its stages
class Job:
    """What the stages of a job share."""

    def __init__(self, plan, study, protocol, directory, say):
        self.plan, self.study, self.protocol, self.directory, self.say = plan, study, protocol, Path(directory), say
        self.quick = plan["mode"] == "probe"
        self.sdk = baseline_tool.Sdk(study)
        self.cell, self.short, self.group = plan["cell"]["name"], plan["cell"]["short"], plan["group"]
        self.resource, self.cadence, self.region = plan["cell"]["resource"], plan["cadence"], plan["search_region"]
        self._exports, self._checkpoint = {}, None

    def record(self, stage):
        return self.directory / RECORDS[stage]

    def read(self, stage):
        return read_json(self.record(stage))

    def checkpoint(self):
        if self._checkpoint is None:
            self._checkpoint = read_checkpoint(self.study, self.plan["sdk"]["commit"])
        return self._checkpoint

    def exported(self, case):
        """The export of one member of the pair: (its record, the times of arrival of each member in ns)."""
        from ocudu_cuda_isac.episodes import srs_baseline as export_tool

        if case not in self._exports:
            self._exports[case] = export_tool.read_export(self.directory / "export" / case)
        return self._exports[case]

    def members(self, case, count=None):
        from ocudu_cuda_isac.episodes import srs_suppressor as evaluator

        found = evaluator.members_of(self.exported(case)[0], self.study)
        return found if count is None else found[:count]

    def entries(self):
        """The entries of the group as the stage of I-07 wrote them for this job."""
        rows = read_json(self.directory / self.cell / kept_tool.ENTRIES_FILE)["entries"]
        return [row for row in rows if row["group"] == self.group]

    def fresh(self, *paths):
        for path in paths:
            moved = set_aside(path)
            if moved:
                self.say(f"  an interrupted attempt was set aside as {moved.name}")


def stage_set(job):
    from ocudu_cuda_isac.episodes import research_set as research
    from ocudu_cuda_isac.episodes import srs_suppressor as evaluator

    study, begun = job.study, time.monotonic()
    try:
        config = tool_config(study)
        sets = research_sets.load_sets(config)
        if len(sets) != 1 or sets[0].set_id != study["set"]["id"]:
            raise JobError(f"{study['set']['tool_config']} names the one set of this step, {study['set']['id']}")
        whole, approval = sets[0], None
        factory = TRACER_FACTORY or research.default_tracer
        if job.quick:
            item = evaluator.probe_of(whole, study, config["probe"]["trajectories"])
            directory = job.directory / "data" / item.set_id
            if not (directory / "manifest.json").is_file():
                research.trace_set(item, directory, config["variant"], tracer_factory=factory)
        else:
            item = whole
            approval = research_sets.approved(config, sets)
            state, directory = research_sets.state_of(config, whole)
            if state != "traced":
                directory = ROOT / config["data_root"] / whole.set_id
                job.say(f"  set: tracing {whole.set_id} into {shown(directory)}"
                        + (", continuing an earlier start" if state == "started" else "")
                        + "; it uses the CPU alone, holds no lock and can be stopped and started again")

                def progress(done, total, entry, started=time.monotonic()):
                    if done == total or done % 10 == 0:
                        job.say(f"  set: episode {done} of {total} ({entry['group']}, {entry['condition']['clutter']}, "
                                f"{entry['condition']['snr_db']:g} dB), {time.monotonic() - started:.0f} s")

                research.trace_set(whole, directory, config["variant"], research.excluded_of(approval, whole.set_id),
                                   progress, tracer_factory=factory)
        manifest, facts = research.verify_set(directory, config["verify_workers"])
    except (research.ResearchError, evaluator.SetError) as error:
        raise JobError(f"the set: {error}") from None
    if manifest["set_id"] != item.set_id or manifest["config_sha256"] != item.config_sha256 \
            or manifest["cell"] != job.cell or manifest["profile_sha256"] != job.plan["cell"]["profile_sha256"]:
        raise JobError(f"{shown(directory)} is not the set {item.set_id} of the configuration and the profile that the "
                       "tree holds: a set is never overwritten, so a changed configuration is traced under a name of its own")
    groups = {group: sum(row["group"] == group for row in manifest["episodes"]) for group in research.GROUPS}
    record = {"schema": "srs-suppressor-set/v1", "index": sp.INDEX, "label": sp.LABEL, "mode": job.plan["mode"],
              "plan_sha256": job.plan["sha256"], "set_id": manifest["set_id"], "probe_of": manifest.get("probe_of"),
              "directory": shown(directory), "manifest_sha256": facts["manifest_sha256"],
              "config_sha256": manifest["config_sha256"], "profile_sha256": manifest["profile_sha256"],
              "counts": manifest["counts"], "entries": groups,
              "trace": {key: manifest["trace"].get(key) for key in ("seconds", "seconds_per_opportunity", "node", "utc",
                                                                    "episodes_traced")},
              "variant": manifest.get("mitsuba_variant"),
              "verified": {key: facts[key] for key in ("episodes", "files", "bytes", "seconds")},
              "approval": None if approval is None else {"file": config["approval"], "plan_sha256": approval["plan_sha256"],
                                                         "approved_by": approval["approved_by"], "utc": approval["utc"]},
              "tool": {"config": study["set"]["tool_config"], "of": "scripts/research_sets.py, the tool of I-03 as it is"},
              "seconds": time.monotonic() - begun, "utc": utc_now()}
    write_once(job.record("set"), record)
    job.say(f"  set: {record['set_id']} {record['manifest_sha256'][:16]}, {manifest['counts']['episodes']} pairs, "
            f"{manifest['counts']['opportunities']} opportunities, {manifest['counts']['bytes'] / 1e9:.2f} GB, every hash "
            f"again in {facts['seconds']:.0f} s; {groups[job.group]} entries of {job.group}"
            + ("" if record["trace"]["seconds_per_opportunity"] is None else
               f"; traced at {record['trace']['seconds_per_opportunity']:.3f} s an opportunity"))


@contextlib.contextmanager
def stage_of_i07(group, launches):
    """The stage of I-07 for one group: its functions read the groups and the launches of a part in these constants."""
    from ocudu_cuda_isac.episodes import channel_sources as kept_evaluator

    saved = (kept_tool.ROLES, kept_evaluator.ROLES, kept_tool.LAUNCHES)
    kept_tool.ROLES = kept_evaluator.ROLES = (group,)
    kept_tool.LAUNCHES = launches
    try:
        yield
    finally:
        kept_tool.ROLES, kept_evaluator.ROLES, kept_tool.LAUNCHES = saved


def occasions_cell(job):
    """The cell of this job as the stage functions of I-07 take one: a plan and a study of their shape, by argument."""
    held, placed = job.plan["occasions"], job.read("set")
    kept_study = read_json(ROOT / job.study["occasions"]["study_of"])
    plan = {"schema": kept_tool.JOB_SCHEMA, "index": sp.INDEX, "mode": job.plan["mode"], "source": cs.SOURCE,
            "study": dict(job.plan["study"]), "protocol": dict(job.plan["protocol"]),
            "backends": list(held["backends"]), "executing_backend": held["executing_backend"], "take": None,
            "entries_per_run": held["entries_per_run"],
            "cells": {job.cell: {"cell": job.cell, "short": job.short, "set": placed["set_id"],
                                 "set_dir": placed["directory"], "set_manifest_sha256": placed["manifest_sha256"]}}}
    return kept_tool.Cell(plan, kept_study, job.protocol, job.cell, job.directory, job.say)


def stage_occasions(job):
    begun = time.monotonic()
    sp.check_group(job.group, addendum_record())
    cell = occasions_cell(job)
    with stage_of_i07(job.group, job.plan["occasions"]["launches"]):
        for stage in ("fixture", "replay"):
            if cell.record(stage).is_file():
                continue
            cell.directory.mkdir(parents=True, exist_ok=True)
            kept_tool.RUNNERS[stage](cell)
    replay = read_json(cell.record("replay"))
    rows = job.entries()
    short = [row["episode_id"] for row in rows if row["opportunities"] != job.cadence["occasions"]]
    if short:
        raise JobError(f"the entry {short[0]} holds another count of occasions than {job.cadence['occasions']}, which the "
                       "cadence of the job reads")
    control = replay["control"]
    if control["o1"]["differ"] or control["o2"]["differ"]:
        raise JobError(f"the offline control of the occasions differs on {control['o1']['differ']} elements of the grid "
                       f"and {control['o2']['differ']} of the least squares ({shown(cell.record('replay'))})")
    executing = job.plan["occasions"]["executing_backend"]
    record = {"schema": "srs-suppressor-occasions/v1", "index": sp.INDEX, "label": sp.LABEL, "mode": job.plan["mode"],
              "plan_sha256": job.plan["sha256"], "cell": job.cell, "set": replay["set"],
              "set_manifest_sha256": replay["set_manifest_sha256"], "group": job.group, "groups_read": replay["groups"],
              "entries": len(rows), "occasions": replay["occasions"], "directory": job.cell,
              "stage_of": {"index": sb.SOURCE_INDEX, "study_sha256": job.plan["occasions"]["study_sha256"],
                           "functions": ["source_stage.stage_fixture", "source_stage.stage_replay"]},
              "executing_backend": executing,
              "backends": {name: {key: found[key] for key in ("acceleration_mode", "estimated", "dropped")}
                           for name, found in replay["backends"].items()},
              "launches": replay.get("launches"), "not_replayed": replay["not_replayed"], "control": control,
              "fixture_sha256": replay["fixture_sha256"], "replay_sha256": digest(cell.record("replay")),
              "tool": replay["tool"], "bytes": replay["bytes"],
              "parts": [{"name": part["name"], "entries": len(part["episodes"]), "occasions": part["occasions"],
                         "seconds": part["seconds"]} for part in replay["parts"]],
              "seconds": dict(replay["seconds"], stage=time.monotonic() - begun), "utc": utc_now()}
    write_once(job.record("occasions"), record)
    done = record["backends"][executing]
    aside = len((replay.get("launches") or {}).get("set_aside") or [])
    job.say(f"  occasions: {len(rows)} entries of {job.group}, {replay['occasions'][job.group]['replayed']} of "
            f"{replay['occasions'][job.group]['of']} occasions replayed; {executing} estimated {done['estimated']} and "
            f"dropped {done['dropped']}; {aside} launches were set aside and made again; the offline control differs on "
            f"no element of {control['o1']['elements']} of the grid and {control['o2']['elements']} of the least squares")


def stage_export(job):
    from ocudu_cuda_isac.episodes import srs_baseline as export_tool

    begun = time.monotonic()
    job.fresh(job.directory / "export")
    held = job.plan["occasions"]
    executing = held["executing_backend"]
    source = export_tool.Source(job.directory, job.cell)
    try:
        rows = source.rows(job.group)
        if executing not in source.replay["backends"]:
            raise JobError(f"the replay kept no estimate of the executing backend {executing!r}")
        beside = next((name for name in sorted(source.replay["backends"]) if name != executing), None)
        path, sequence = source.sequence()
        record = export_tool.export(source, rows, job.directory / "export", sp.export_view(job.study, job.cadence["occasions"]),
                                    job.resource, executing,
                                    {"index": sp.INDEX, "plan_sha256_16": job.plan["sha256"][:16], "job": shown(job.directory),
                                     "set": job.read("set")["set_id"]}, beside)
    except export_tool.ExportError as error:
        raise JobError(f"the export: {error}") from None
    finally:
        source.close()
    record.update(index=sp.INDEX, label=sp.LABEL, mode=job.plan["mode"], plan_sha256=job.plan["sha256"],
                  set=job.read("set")["set_id"], executing_backend=executing, resource=job.resource,
                  sequence={"file": shown(path), "sha256": sequence},
                  member={"occasions": job.cadence["occasions"],
                          "period_ns": sp.member_period_ns(job.study, job.cadence["occasions"],
                                                           job.plan["cell"]["occasion_period_ns"]),
                          "what": "a member holds every occasion of its entry, uniform in time: the interval of the "
                                  "export of I-08 is the whole member here, and the cadence is a flag of the application"},
                  seconds=time.monotonic() - begun, utc=utc_now())
    write_once(job.record("export"), record)
    other = record["time_of_arrival"]["from_the_other_backend"] or {"occasions": 0}
    job.say(f"  export: {record['entries']} entries, {record['occasions']['records']} occasions of both members; the "
            f"least squares formed again differs on {record['control']['o2_differ']} of "
            f"{record['control']['o2_elements']} elements of the kept one; scale {record['scale']['value']:.4g}; "
            f"{other['occasions']} occasions take their time of arrival from the other backend")


def trace_name(condition, name):
    return f"trace/{condition}/{name}"


def stage_traces(job):
    out, sdk, study = job.directory, job.sdk, job.study
    export = job.read("export")
    simulation = sdk.export / study["release"]["simulation_file"]
    wanted = {condition: {name: (name, None) for name in CASES} for condition in sp.CONDITIONS}
    if job.quick:
        wanted[study["pair_of_record"]][SIZING] = ("negatives", job.plan["sizes"][0])
    made = {}
    for condition, traces in wanted.items():
        made[condition] = {}
        for name, (case, members) in traces.items():
            where = out / trace_name(condition, name)
            if not (where / "trace.json").is_file():
                job.fresh(where)
                where.parent.mkdir(parents=True, exist_ok=True)
                request = sp.trace_request(study, condition, job.cadence, simulation,
                                           digest(simulation) if condition == "rx_drift" else None)
                asked = where.parent / f"{name}.request.json"
                asked.write_text(json.dumps(request, indent=1, sort_keys=True) + "\n", encoding="ascii")
                command = [sdk.python, "-I", sdk.adapter / "members_trace.py", "--export", out / "export" / case,
                           "--request", asked, "--output-dir", where] + (["--members", members] if members else [])
                begun = time.monotonic()
                log = where.parent / f"{name}.log"
                status, last = launch(command, log, sdk.study["timeout_s"], baseline_tool.sdk_env())
                if status != 0 or not (where / "trace.json").is_file():
                    raise JobError(f"members_trace.py ended with status {status} on {condition}/{name}: {last} "
                                   f"({shown(log)})")
                write_once(where / "seconds.json", {"seconds": time.monotonic() - begun})
            report = read_json(where / "trace.json")
            try:
                sp.check_trace(report, condition, study, export["cases"][case]["export_sha256"])
            except sp.SuppressorError as error:
                raise JobError(f"the trace {condition}/{name}: {error}") from None
            if digest(where / report["trace"]["file"]) != report["trace"]["sha256"]:
                raise JobError(f"the trace {condition}/{name} does not have the hash that its record names")
            held = report["cadence"]
            if (held["interval_occasions"], held["step_occasions"], held["intervals_per_member"]) != \
                    (job.cadence["interval_occasions"], job.cadence["step_occasions"], job.cadence["intervals"]):
                raise JobError(f"the trace {condition}/{name} holds another cadence than the plan")
            band = study["trace"]["rms_band"]
            if not band[0] <= report["rms_on_the_comb"] <= band[1]:
                raise JobError(f"the root mean square of a sample of the trace {condition}/{name}, "
                               f"{report['rms_on_the_comb']:.3g}, lies outside the declared band")
            made[condition][name] = {
                "directory": trace_name(condition, name), "case": case, "condition": condition,
                "members": report["members"], "links": len(report["links"]), "records": report["records"],
                "bytes": report["trace"]["bytes"], "sha256": report["trace"]["sha256"],
                "iq_sha256": report["trace"]["iq_sha256"], "rms_on_the_comb": report["rms_on_the_comb"],
                "round_trip": report["round_trip"], "time_of_arrival_us": report["time_of_arrival_us"],
                "cadence": held, "impairments": report["impairments"], "software": report["software"],
                "report_sha256": digest(where / "trace.json"), "seconds": read_json(where / "seconds.json")["seconds"]}
    write_once(job.record("traces"), {
        "schema": "srs-suppressor-traces/v1", "index": sp.INDEX, "label": sp.LABEL, "mode": job.plan["mode"],
        "plan_sha256": job.plan["sha256"], "traces": made,
        "simulation_file": {"path": study["release"]["simulation_file"], "sha256": digest(simulation)},
        "adapter": {name: {"file": shown(sdk.adapter / name), "sha256": digest(sdk.adapter / name)}
                    for name in ("members_trace.py", "to_trace.py")},
        "both_arms_read": "one trace for each condition and member of the pair, byte for byte", "utc": utc_now()})
    job.say("  traces: " + "; ".join(
        f"{condition} {name}: {item['members']} members, each a UE of its own, {item['records']} records in "
        f"{item['bytes'] / 1e6:.0f} MB, round trip within "
        f"{item['round_trip']['largest_error_over_the_rounding_of_half_precision']:.3f} of the rounding"
        for condition, traces in made.items() for name, item in traces.items()))


# ---------------------------------------------------------------- a run of the SDK
def common_arguments(job, trace):
    carrier = job.resource["carrier"]
    return ["--capture", job.directory / trace / "srs_iq.trace", "--carrier-hz", repr(carrier["carrier_hz"]),
            "--scs-hz", repr(carrier["scs_hz"]), "-c", job.sdk.detection_file]


def flags_of(job, arm, pfa=None, extra=()):
    return sp.flags_of(job.study, arm, job.checkpoint()[1], pfa, extra)


def run_sdk(job, condition, arm, name, trace, flags, tool=None):
    """One run of a command of the SDK in a directory of its own. A run that has its record is read and never made twice."""
    directory = job.directory / "runs" / condition / arm / name
    if (directory / "run.json").is_file():
        return read_json(directory / "run.json")
    job.fresh(directory)
    directory.mkdir(parents=True)
    sdk = job.sdk
    command = [sdk.command, tool or sdk.study["detect"], *common_arguments(job, trace), *flags, "--device",
               job.study["run"]["device"], "-o", directory / "out"]
    begun = time.monotonic()
    status, last = launch(command, directory / "sdk.log", sdk.study["timeout_s"], baseline_tool.sdk_env(), cwd=directory)
    seconds = time.monotonic() - begun
    results = directory / "out" / RESULTS
    skipped = baseline_tool.SKIPPED.search(baseline_tool.said(directory / "sdk.log"))
    record = {"schema": SDK_RUN_SCHEMA, "condition": condition, "arm": arm, "name": name, "trace": trace,
              "trace_sha256": digest(job.directory / trace / "srs_iq.trace"),
              "command": [str(word) for word in command], "flags": [str(word) for word in flags], "status": status,
              "last_line": last, "seconds": seconds, "log": shown(directory / "sdk.log"),
              "skipped_by_the_sdk": int(skipped.group(1)) if skipped else 0,
              "results": {"file": shown(results), "sha256": digest(results), "bytes": results.stat().st_size}
              if status == 0 and results.is_file() else None, "utc": utc_now()}
    write_once(directory / "run.json", record)
    return record


def print_config(job, condition, arm, name, flags):
    """The effective configuration that the SDK prints for some flags: its own statement of what a run would use."""
    directory = job.directory / "runs" / condition / arm
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / f"{name}.config.log"
    command = [job.sdk.command, job.sdk.study["detect"], *common_arguments(job, trace_name(condition, "negatives")),
               *flags, "--print-config"]
    status, last = launch(command, log, job.sdk.study["timeout_s"], baseline_tool.sdk_env(), cwd=directory)
    text = baseline_tool.said(log)
    try:
        if status != 0:
            raise ValueError(last)
        return json.loads(text[text.index("{"):]), [str(word) for word in command]
    except ValueError as error:
        raise JobError(f"the SDK did not print its configuration for {condition}/{arm}/{name}: {error} ({shown(log)})") \
            from None


def results_of(run):
    return read_json(located(run["results"]["file"]))


def check_results(job, run, arm):
    """Hold the results of a run to its arm and to the corrections that the study knows. Returns the results."""
    results = results_of(run)
    if sp.stage_ran(results) != (arm != sp.BASE_ARM):
        raise JobError(f"the results of {run['condition']}/{arm}/{run['name']} "
                       + ("do not name the stage of the checkpoint" if arm != sp.BASE_ARM else
                          "name the stage of a checkpoint") + f": the run is no run of the arm {arm} ({run['log']})")
    for correction in sp.corrections_of(results):
        unknown = sorted(set(correction) - set(KNOWN_CORRECTIONS))
        if unknown:
            raise JobError(f"the results of {run['condition']}/{arm}/{run['name']} name the correction {unknown[0]}, for "
                           "which the study holds no control: the study gains one before the job (rule 28 of the testing "
                           "page)")
    return results


def decisions_of(job, run, arm, case, count=None):
    """The results document of a run as decisions, one for each interval of each member of its trace."""
    _, toa = job.exported(case)
    try:
        return sp.import_results(check_results(job, run, arm), job.members(case, count), job.cadence, job.region,
                                 job.resource["carrier"]["carrier_hz"], toa)
    except sp.SuppressorError as error:
        raise JobError(f"the results of {run['condition']}/{arm}/{run['name']} are refused: {error}") from None


def ran(run):
    return run["status"] == 0 and run["results"] is not None


def run_facts(run):
    return {key: run[key] for key in ("status", "last_line", "seconds", "log", "skipped_by_the_sdk", "results",
                                      "trace_sha256")}


def stage_example(job):
    """The release on its own example: the two commands of the page of the pin, as they are."""
    study, sdk = job.study, job.sdk
    release, example = study["release"], study["release"]["example"]
    base = sdk.export / example["directory"]
    _, weights = job.checkpoint()
    runs, files = {}, {}
    for name in (example["network"], example["world"], Path(release["simulation_file"]).name,
                 Path(study["sdk"]["detection_file"]).name):
        files[name] = digest(base / name) if (base / name).is_file() else None
    for name, extra in (("run_on", []), ("run_off", ["--no-neural-mti"])):
        directory = job.directory / "example" / name
        if not (directory / "run.json").is_file():
            job.fresh(directory)
            directory.mkdir(parents=True)
            # The detection file names its checkpoint relative to the working directory, as the page of the pin
            # says: the file of the preflight stands there under the name that the pin gives it.
            named = directory / example["checkpoint_as_named"]
            named.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(weights, named)
            command = [sdk.command, release["simulated"], "-n", base / example["network"], "-w", base / example["world"],
                       "--sim", sdk.export / release["simulation_file"], "--cpi-slots", example["cpi_slots"], "-c",
                       sdk.detection_file, "-o", name, *extra]
            begun = time.monotonic()
            status, last = launch(command, directory / "sdk.log", example["timeout_s"], baseline_tool.sdk_env(),
                                  cwd=directory)
            results = directory / name / RESULTS
            write_once(directory / "run.json", {
                "schema": SDK_RUN_SCHEMA, "name": name, "command": [str(word) for word in command], "cwd": shown(directory),
                "status": status, "last_line": last, "seconds": time.monotonic() - begun, "log": shown(directory / "sdk.log"),
                "results": {"file": shown(results), "sha256": digest(results), "bytes": results.stat().st_size}
                if status == 0 and results.is_file() else None, "utc": utc_now()})
        run = read_json(directory / "run.json")
        stated = None
        if ran(run):
            try:
                results = results_of(run)
                snapshots = [snapshot for link in results["links"] for snapshot in link["snapshots"]]
                stated = {"links": len(results["links"]), "intervals": len(snapshots),
                          "observations": sum(len(snapshot["observations"]) for snapshot in snapshots),
                          "intervals_with_an_observation": sum(1 for snapshot in snapshots if snapshot["observations"]),
                          "stage": "ran" if sp.stage_ran(results) else "off", "schema": results.get("schema")}
            except (KeyError, TypeError, ValueError) as error:
                stated = {"unread": f"the results of the example were not read: {error!r}"}
        runs[name] = dict(run, stated=stated)
    blocked = [name for name, run in runs.items() if not ran(run)]
    record = {"schema": "srs-suppressor-example/v1", "index": sp.INDEX, "label": sp.LABEL, "mode": job.plan["mode"],
              "plan_sha256": job.plan["sha256"], "state": "blocked" if blocked else "ran",
              "reason": None if not blocked else (
                  f"the command of the page of the pin, {release['simulated']} on its own example, ended with status "
                  f"{runs[blocked[0]]['status']} in the environment of this step: {runs[blocked[0]]['last_line']!r}. The "
                  f"environment is installed with the extra {study['sdk']['extra']}, and the example is traced by the "
                  "ray tracer of the SDK"),
              "page": release["neural_mti_readme"], "files": files, "runs": runs,
              "what": "the reference of what the checkpoint does where the release documents it, on this host and at "
                      "this commit. No receiver of this project is in it, it is no row of a family, and it supports no "
                      "comparison with one",
              "utc": utc_now()}
    write_once(job.record("example"), record)
    job.say("  example: " + (f"blocked: {printable(record['reason'], 300)}" if blocked else "; ".join(
        f"{name}: {run['stated']}" for name, run in runs.items())))


def stage_shipped(job):
    """Both arms as the pin ships them, on the validation negatives of each condition. No positive is read."""
    study = job.study
    shipped_file = read_json(job.sdk.detection_file)
    made = {}
    for condition in sp.CONDITIONS:
        made[condition] = {}
        for arm in sp.ARMS:
            flags = flags_of(job, arm)
            configuration, command = print_config(job, condition, arm, "as_shipped", flags)
            run = run_sdk(job, condition, arm, "shipped-negatives", trace_name(condition, "negatives"), flags)
            entry = {"flags": [str(word) for word in flags], "configuration_command": command,
                     "configuration": configuration, "differs_from_the_shipped_file": sp.differs_from_shipped(
                         configuration, shipped_file),
                     "command": run["command"], "run": run_facts(run), "state": "decided", "reason": None,
                     "negatives": None, "history": None, "predecessors": None, "corrections": None}
            if ran(run):
                decisions = decisions_of(job, run, arm, "negatives")
                entry.update(negatives=sp.counts_of(decisions)["target_absent"], history=sp.history_of(decisions),
                             predecessors=sp.predecessors_of(decisions), corrections=sp.corrections_of(results_of(run)))
            else:
                entry.update(state="blocked", reason=(
                    f"the SDK's own command, as shipped, decided on no interval of the trace under {condition} and ended "
                    f"with status {run['status']}: {run['last_line']!r}"))
            made[condition][arm] = entry
        try:
            first, second = (made[condition][arm] for arm in (sp.ARMS[1], sp.BASE_ARM))
            sp.check_changed(sp.changed_settings(first["flags"], second["flags"]), sp.ARM_FLAGS,
                             f"the arms as shipped under {condition}")
            sp.config_changes(first["configuration"], second["configuration"], sp.ARM_FLAGS)
        except sp.SuppressorError as error:
            raise JobError(str(error)) from None
    record = {"schema": "srs-suppressor-shipped/v1", "index": sp.INDEX, "label": sp.LABEL, "mode": job.plan["mode"],
              "plan_sha256": job.plan["sha256"], "point": "as_shipped", "what": study["points"]["as_shipped"]["what"],
              "detection_file": {"path": study["sdk"]["detection_file"], "sha256": digest(job.sdk.detection_file)},
              "checkpoint_sha256": job.checkpoint()[0]["weights"]["sha256"], "conditions": made,
              "read": {"target_absent": True, "target_present": False}, "utc": utc_now()}
    write_once(job.record("shipped"), record)
    job.say("  shipped: " + "; ".join(
        f"{condition} {arm}: " + (f"{entry['negatives']['alerts']} of {entry['negatives']['eligible']} decided negatives "
                                  "alert" if entry["state"] == "decided" else f"blocked: {printable(entry['reason'], 200)}")
        for condition, arms in made.items() for arm, entry in arms.items()))


def rule_of(job):
    """The rule of the operating point on the decided intervals of the validation negatives of this job."""
    negatives = len(job.members("negatives")) * job.cadence["decided"]
    try:
        return sp.allowed_of(job.study, negatives, job.quick)
    except (dm.DomainError, sp.SuppressorError) as error:
        raise JobError(str(error)) from None


def search_arm(job, condition, arm, shipped):
    """The declared search of cfar.pfa for one arm under one condition, on the validation negatives alone."""
    point, counted = rule_of(job), {}

    def evaluate(text):
        run = run_sdk(job, condition, arm, f"search-{text}", trace_name(condition, "negatives"), flags_of(job, arm, text))
        if not ran(run):
            raise JobError(f"the SDK ended with status {run['status']} at cfar.pfa {text} under {condition}/{arm}: "
                           f"{run['last_line']} ({run['log']})")
        decisions = decisions_of(job, run, arm, "negatives")
        counted[text] = dict(sp.counts_of(decisions)["target_absent"], command=run["command"], seconds=run["seconds"],
                             skipped_by_the_sdk=run["skipped_by_the_sdk"])
        return counted[text]["alerts"]

    declared = dict(job.study["points"]["at_point"]["search"])
    if job.quick:
        declared["bisections"] = job.study["probe"]["bisections"]
    try:
        found = sb.search_pfa(evaluate, float(shipped["configuration"]["cfar"]["pfa"]), declared, point["allowed"])
        found["declared"] = declared
    except (sb.BaselineError, KeyError, TypeError, ValueError) as error:
        raise JobError(f"the search of {condition}/{arm} did not run: {error}") from None
    return point, found, counted


def stage_points(job):
    """The point of each arm under each condition, found on the negatives alone, and the record that freezes them all."""
    study, shipped = job.study, job.read("shipped")
    listed = list(study["points"]["at_point"]["changes"])
    made = {}
    for condition in sp.CONDITIONS:
        made[condition] = {}
        for arm in sp.ARMS:
            base = shipped["conditions"][condition][arm]
            if base["state"] != "decided":
                made[condition][arm] = {"state": "blocked", "pfa": None, "reason": "the arm as shipped decided on no "
                                        f"interval under this condition, so nothing is searched: {base['reason']}"}
                continue
            point, found, counted = search_arm(job, condition, arm, base)
            chosen = found["pfa"] or found["steps"][0]["pfa"]
            flags = [str(word) for word in flags_of(job, arm, chosen)]
            configuration, command = print_config(job, condition, arm, "at_point", flags)
            try:
                changed = sp.check_changed(sp.changed_settings(base["flags"], flags), listed,
                                           f"the points of {arm} under {condition}")
                differing = sp.config_changes(base["configuration"], configuration, listed)
            except sp.SuppressorError as error:
                raise JobError(str(error)) from None
            tally = counted[chosen]
            first = counted[found["steps"][0]["pfa"]]
            reason = None if found["met"] else (
                f"the rule of the operating point is not met within the declared search: at cfar.pfa "
                f"{found['steps'][-1]['pfa']}, its lower bound, {found['steps'][-1]['alerts']} of {tally['of']} decided "
                f"validation negatives alert, and {point['allowed']} are allowed")
            made[condition][arm] = {
                "state": "decided" if found["met"] else "blocked", "reason": reason, "pfa": found["pfa"], "flags": flags,
                "listed": listed, "changed": changed, "configuration": configuration, "configuration_command": command,
                "configuration_changes": differing,
                "operating_point": dict(point, met=found["met"], alerts=tally["alerts"] if found["met"] else None,
                                        eligible=tally["eligible"], skipped=tally["skipped"], pfa=found["pfa"]),
                "search": found, "commands": [counted[step["pfa"]]["command"] for step in found["steps"]],
                "negatives": {step["pfa"]: {key: counted[step["pfa"]][key] for key in
                                            ("of", "eligible", "skipped", "alerts", "quiet", "seconds")}
                              for step in found["steps"]},
                "first_step_is_the_run_as_shipped": {
                    "alerts": [first["alerts"], base["negatives"]["alerts"]],
                    "same": first["alerts"] == base["negatives"]["alerts"] and first["eligible"] == base["negatives"]["eligible"],
                    "what": "the first run of a search names the shipped value of cfar.pfa as a flag: its count is "
                            "that of the run as shipped, which names none"}}
    export = job.read("export")
    record = {
        "schema": sp.POINTS_SCHEMA, "index": sp.INDEX, "label": sp.LABEL, "mode": job.plan["mode"],
        "plan_sha256": job.plan["sha256"], "cell": job.cell, "group": job.group, "point": "at_point",
        "what": study["points"]["at_point"]["what"], "checkpoint_sha256": job.checkpoint()[0]["weights"]["sha256"],
        "detection_file": {"path": study["sdk"]["detection_file"], "sha256": digest(job.sdk.detection_file)},
        "shipped_record_sha256": digest(job.record("shipped")), "conditions": made,
        "interval": dict(job.cadence), "search_region": job.region, "antennas": job.resource["antennas"],
        "occasions": export["occasions"], "sdk": dict(job.plan["sdk"]), "verify_sha256": digest(job.directory / VERIFY_FILE),
        "read_before_the_freeze": {"target_absent": True, "target_present": False,
                                   "what": "every run before this record read the trace of the target-absent members "
                                           "alone, as shipped and in every search: the positives of a condition are read "
                                           "behind the freeze of both of its points"},
        "frozen_utc": utc_now(), "frozen_monotonic_ns": time.monotonic_ns()}
    record["sha256"] = sp.sha256_of(record)
    try:
        sp.check_points(record, record["checkpoint_sha256"])
    except sp.SuppressorError as error:
        raise JobError(f"the record of the points is refused: {error}") from None
    write_once(job.record("points"), record)
    job.say("  points: " + "; ".join(
        f"{condition} {arm}: " + (f"cfar.pfa {entry['pfa']} lets {entry['operating_point']['alerts']} of "
                                  f"{entry['operating_point']['negatives']} alert where "
                                  f"{entry['operating_point']['allowed']} are allowed, in {entry['search']['runs']} runs"
                                  if entry["state"] == "decided" else f"blocked: {printable(entry['reason'], 160)}")
        for condition, arms in made.items() for arm, entry in arms.items()) + f"; frozen as {record['sha256'][:16]}")


def condition_counts(job, decisions):
    """The decided intervals of an arm by noise level and clutter state: [detected, target-present, alerts, target-absent]."""
    conditions = {}
    for case in CASES:
        for member in job.exported(case)[0]["members"]:
            condition = member.get("condition") or {}
            conditions[member["episode_id"]] = {"clutter": str(condition.get("clutter", "none")),
                                                "snr_db": condition.get("snr_db")}
    decided = [item for item in decisions if item["decided"]]
    scores = [None if not item["eligible"] else 1.0 if item["alert"] else 0.0 for item in decided]
    return sc.by_condition(scores, [item["label"] for item in decided], [item["episode_id"] for item in decided],
                           conditions, 0.5)


def both_cases(job, condition, arm, name, flags, negatives_name, positives_name):
    """The decisions of both members of the pair for some flags: the negatives of an earlier run, and the positives now."""
    runs = {"negatives": run_sdk(job, condition, arm, negatives_name, trace_name(condition, "negatives"), flags),
            "positives": run_sdk(job, condition, arm, positives_name, trace_name(condition, "positives"), flags)}
    for case, run in runs.items():
        if not ran(run):
            raise JobError(f"the SDK ended with status {run['status']} on the {case} of {condition}/{arm}/{name}: "
                           f"{run['last_line']} ({run['log']})")
    decisions = [item for case in CASES for item in decisions_of(job, runs[case], arm, case)]
    path = job.directory / "decisions" / f"{condition}-{arm}-{name}.jsonl"
    written = write_lines(path, decisions)
    return {"flags": [str(word) for word in flags], "commands": [runs[case]["command"] for case in CASES],
            "detection": sp.counts_of(decisions), "history": sp.history_of(decisions),
            "predecessors": sp.predecessors_of(decisions), "by_condition": condition_counts(job, decisions),
            "decisions": dict(written, file=f"decisions/{path.name}"),
            "corrections": sp.corrections_of(results_of(runs["positives"])),
            "traces": {case: runs[case]["trace_sha256"] for case in CASES},
            "runs": {case: run_facts(runs[case]) for case in CASES}}


def stage_detect(job):
    """Behind the freeze: the positives of every arm, condition and point, and the controls at the frozen points."""
    try:
        points = sp.check_points(job.read("points"), job.checkpoint()[0]["weights"]["sha256"])
    except sp.SuppressorError as error:
        raise JobError(f"the points: {error}") from None
    shipped = job.read("shipped")
    job.fresh(job.directory / "decisions")
    made = {}
    for condition in sp.CONDITIONS:
        made[condition] = {}
        for arm in sp.ARMS:
            entry = {"as_shipped": None, "at_point": None, "controls": {}}
            if shipped["conditions"][condition][arm]["state"] == "decided":
                entry["as_shipped"] = both_cases(job, condition, arm, "as_shipped", flags_of(job, arm),
                                                 "shipped-negatives", "shipped-positives")
            frozen = points["conditions"][condition][arm]
            if frozen["state"] == "decided":
                pfa = frozen["pfa"]
                entry["at_point"] = dict(both_cases(job, condition, arm, "at_point", flags_of(job, arm, pfa),
                                                    f"search-{pfa}", f"positives-{pfa}"), pfa=pfa)
                for control in job.study["controls"]:
                    flags = flags_of(job, arm, pfa, control["flags"])
                    try:
                        sp.check_changed(sp.changed_settings(frozen["flags"], flags),
                                         list(sb.settings_of(control["flags"])), f"the control {control['id']} and its arm")
                    except sp.SuppressorError as error:
                        raise JobError(str(error)) from None
                    configuration, command = print_config(job, condition, arm, f"control-{control['id']}", flags)
                    one, two = sb.flatten(frozen["configuration"]), sb.flatten(configuration)
                    entry["controls"][control["id"]] = dict(
                        both_cases(job, condition, arm, control["id"], flags, f"control-{control['id']}-negatives",
                                   f"control-{control['id']}-positives"),
                        pfa=pfa, what=control["what"], added_flags=list(control["flags"]), arm_of_a_pair=False,
                        configuration=configuration, configuration_command=command,
                        # What the SDK prints of its detection for the control beside its arm: stated, and no refusal,
                        # since a control sets a correction of the capture and no setting of the detection.
                        configuration_changes=[{"key": key, "at_point": one.get(key), "control": two.get(key)}
                                               for key in sorted(set(one) | set(two))
                                               if key not in sp.LOCAL_CONFIG and one.get(key) != two.get(key)])
            made[condition][arm] = entry
    write_once(job.record("detect"), {"schema": "srs-suppressor-detect/v1", "index": sp.INDEX, "label": sp.LABEL,
                                      "mode": job.plan["mode"], "plan_sha256": job.plan["sha256"],
                                      "points_record_sha256": points["sha256"], "after_the_freeze": True,
                                      "conditions": made, "utc": utc_now()})
    said = []
    for condition, arms in made.items():
        for arm, entry in arms.items():
            for name, found in [("as_shipped", entry["as_shipped"]), ("at_point", entry["at_point"])] \
                    + list(entry["controls"].items()):
                if found is None:
                    said.append(f"{condition} {arm} {name}: no decision")
                    continue
                present, absent = found["detection"]["target_present"], found["detection"]["target_absent"]
                said.append(f"{condition} {arm} {name}: {present['detected']} of {present['eligible']} detected, "
                            f"{absent['alerts']} of {absent['eligible']} alerts")
    job.say("  detect: " + "; ".join(said))


def stage_timing(job):
    """The time of an interval for each arm, as the SDK's own real-time replay states it, beside no latency of this
    project."""
    points, traces = job.read("points"), job.read("traces")
    verified = read_json(job.directory / VERIFY_FILE)
    condition = job.study["pair_of_record"]
    torch = verified["environment"]["torch"]
    runtime = (f"{sp.SDK_NAME} {verified['sdk']['version']} at {verified['sdk']['commit'][:12]}, torch "
               f"{torch.get('version')} on {job.study['run']['device']}"
               + (f" ({torch.get('device')}, CUDA {torch.get('cuda')})" if torch.get("device") else "")
               + f", Python {verified['environment']['python']}, on {platform.node()}")
    per_member = job.cadence["intervals"]
    made = {}
    for arm in sp.ARMS:
        frozen = points["conditions"][condition][arm]
        pfa = frozen["pfa"] if frozen["state"] == "decided" else None
        flags = flags_of(job, arm, pfa)
        replay = run_sdk(job, condition, arm, "realtime", trace_name(condition, "negatives"), flags,
                         job.sdk.study["realtime"])
        stated = sb.parse_per_cpi(baseline_tool.said(located(replay["log"]))) if replay["status"] == 0 else None
        whole = run_sdk(job, condition, arm, "shipped-negatives", trace_name(condition, "negatives"), flags_of(job, arm))
        sized = [(traces["traces"][condition]["negatives"]["members"] * per_member, whole["seconds"])]
        if job.quick:
            small = run_sdk(job, condition, arm, "sizing", trace_name(condition, SIZING), flags_of(job, arm))
            if not ran(small):
                raise JobError(f"the run of the smaller size ended with status {small['status']} for {arm}: "
                               f"{small['last_line']} ({small['log']})")
            sized.append((traces["traces"][condition][SIZING]["members"] * per_member, small["seconds"]))
        start, rate, how = line_fit(sized)
        made[arm] = {
            "flags": [str(word) for word in flags], "condition": condition,
            "sdk_reported": None if stated is None else dict(
                stated, command=replay["command"], intervals=traces["traces"][condition]["negatives"]["members"] * per_member,
                what="the line per CPI of aerial-isac detect-realtime without pacing: the detection of one interval, as "
                     "the SDK times it after its own warm-up; reading the trace is outside it"),
            "realtime": {key: replay[key] for key in ("status", "last_line", "seconds", "log")},
            "process": {"runs": [{"intervals": x, "seconds": y} for x, y in sized], "seconds_per_run": start,
                        "seconds_per_interval": rate, "fit": how,
                        "what": "the wall time of a run of aerial-isac detect-measured, which holds the start of the "
                                "interpreter, the loading of the checkpoint and the reading of the trace"},
            "time_per_interval": {"seconds": stated["median_ms"] / 1e3 if stated else rate,
                                  "source": "sdk_reported" if stated else "process", "runtime": runtime}}
    write_once(job.record("timing"), {
        "schema": "srs-suppressor-timing/v1", "index": sp.INDEX, "label": sp.LABEL, "mode": job.plan["mode"],
        "plan_sha256": job.plan["sha256"], "arms": made,
        "beside": "no latency of this project: the time of an interval of the released chain is stated beside no service "
                  "time of a receiver of this study, and it supports no latency statement",
        "utc": utc_now()})
    job.say("  timing: " + "; ".join(
        f"{arm}: " + (f"the SDK states {entry['sdk_reported']['median_ms']:.2f} ms per interval in the median and "
                      f"{entry['sdk_reported']['p99_ms']:.2f} ms at the 99th percentile" if entry["sdk_reported"] else
                      f"the real-time replay gave no line ({entry['realtime']['last_line']}); a run costs "
                      f"{entry['process']['seconds_per_run']:.1f} s and {1e3 * entry['process']['seconds_per_interval']:.1f} "
                      f"ms per interval ({entry['process']['fit']})")
        for arm, entry in made.items()) + f"; {runtime}")


def stage_oracle(job):
    from ocudu_cuda_isac.episodes import srs_suppressor as evaluator

    begun = time.monotonic()
    sp.check_group(job.group, addendum_record())
    rows = job.entries()
    job.fresh(job.directory / "oracle")
    try:
        answers, account = evaluator.oracle(rows, job.resource, job.cadence, job.region, job.study)
        counts = evaluator.oracle_counts(answers, len(rows))
        lines, truth = evaluator.truth_of(rows, job.resource, job.cadence)
    except evaluator.SetError as error:
        raise JobError(f"the oracle: {error}") from None
    written = write_lines(job.directory / "oracle" / "answers.jsonl", answers)
    placed = write_lines(job.directory / "oracle" / "truth.jsonl", lines)
    write_once(job.record("oracle"), {
        "schema": "srs-suppressor-oracle/v1", "index": sp.INDEX, "label": sp.LABEL, "mode": job.plan["mode"],
        "plan_sha256": job.plan["sha256"], "stage": job.study["oracle"]["stage"], "detection": counts, "account": account,
        "answers": dict(written, file="oracle/answers.jsonl"), "truth": dict(truth, lines=dict(placed, file="oracle/truth.jsonl")),
        "what": "the floor of the family: an interval with moving power on the stored channel holds a mover. Nothing is "
                "fitted. An arm of the SDK under this floor is reported as that and is no blocked row",
        "seconds": time.monotonic() - begun, "utc": utc_now()})
    present, absent = counts["target_present"], counts["target_absent"]
    job.say(f"  oracle: {present['detected']} of {present['of']} decided target-present intervals hold moving power and "
            f"{absent['alerts']} of {absent['of']} target-absent ones; the truth of {truth['inside_the_first_cell']} of "
            f"{truth['intervals']} decided intervals lies inside the first Doppler cell of "
            f"{truth['doppler_cell_mps']:.3f} m/s")


def stage_rows(job):
    """The rows of F15 with the fields of baseline-row/v1, the pair of each condition and point, and the planned cells."""
    study, plan = job.study, job.plan
    export, shipped, points, found = (job.read(stage) for stage in ("export", "shipped", "points", "detect"))
    timing, floor, traces = job.read("timing"), job.read("oracle"), job.read("traces")
    record, _ = job.checkpoint()
    cadence = job.cadence
    period_ms = plan["cell"]["occasion_period_ns"] / 1e6
    interval = {"occasions": cadence["interval_occasions"], "step_occasions": cadence["step_occasions"],
                "snapshot_interval_s": cadence["snapshot_interval_s"], "intervals_per_member": cadence["intervals"],
                "decided_per_member": cadence["decided"], "period_ms": period_ms,
                "duration_ms": cadence["interval_occasions"] * period_ms}
    acquisition = {"window_ms": interval["duration_ms"], "occasions": interval["occasions"],
                   "windows_per_member": cadence["decided"],
                   "what": "from the first occasion of a decided interval to its last, by the period of the resource; the "
                           f"stage of the checkpoint holds the {len(cadence['history_intervals'])} intervals before it"}
    held = {"early_access": True, "trained_on": record["trained_on"], "sha256": record["weights"]["sha256"],
            "revision": record["weights"]["revision"], "file": record["weights"]["file"]}
    reads = ("the stored grid of the SRS symbol in an E3 trace, in half precision at the one scale of the cell, each "
             "member a UE of its own; the SDK despreads it with its own pilot")

    def base(identifier, role, chain, arm, stage, said, state, reason, rule, detection, by, made_of, acquired, cells=()):
        try:
            return sp.check_row({
                "schema": sp.ROW_SCHEMA, "id": identifier, "role": role, "family": sp.FAMILY, "cells": list(cells),
                "cell": job.cell, "set": job.read("set")["set_id"], "group": job.group, "chain": chain, "arm": arm,
                "stage": stage, "reads": said, "state": state, "reason": reason, "interval": interval,
                "search_region": job.region, "antennas": job.resource["antennas"], "occasions": export["occasions"],
                "operating_point": rule, "detection": detection, "by_condition": by, "acquisition": acquired,
                "baseline_record_sha256": points["sha256"] if chain == sp.CHAIN_SDK else None, "made_of": made_of,
                "label": sp.LABEL, "graded": False}, job.cell)
        except sp.SuppressorError as error:
            raise JobError(f"a row is refused: {error}") from None

    def made_of(condition, arm, point, entry, stage, more=None):
        trace = traces["traces"][condition]
        drift = trace["negatives"]["impairments"]
        made = {"suppressor": arm, "condition": condition, "point": point, "checkpoint": held,
                "impairments": None if drift is None else {"function": drift["function"], "seed": drift["seed"],
                                                           "values": drift["values"], "file_sha256": drift["sha256"]},
                "detection_file_sha256": points["detection_file"]["sha256"],
                "flags": entry["flags"] if entry else [str(word) for word in flags_of(job, arm)],
                "record": RECORDS[stage], "sha256": digest(job.record(stage)), "sdk": plan["sdk"]["commit"],
                "traces": {case: trace[case]["sha256"] for case in CASES},
                "history": entry["history"] if entry else None, "predecessors": entry["predecessors"] if entry else None,
                "corrections": entry["corrections"] if entry else None,
                "decisions": entry["decisions"] if entry else None}
        made.update(more or {})
        return made

    rows, pairs, refusals = [], [], []
    for condition in sp.CONDITIONS:
        for arm in sp.ARMS:
            decided, frozen = found["conditions"][condition][arm], points["conditions"][condition][arm]
            base_run = shipped["conditions"][condition][arm]
            allowed = rule_of(job)
            # as_shipped: the file as it is. Its rule is that of the study, and whether it is met is stated.
            identifier = sp.row_id(job.short, arm, condition, "as_shipped")
            entry = decided["as_shipped"]
            if entry is None:
                rows.append(base(identifier, sp.FAMILY, sp.CHAIN_SDK, arm, sp.STAGE, reads, "blocked", base_run["reason"],
                                 None, None, None, made_of(condition, arm, "as_shipped", None, "shipped"), None,
                                 [identifier]))
            else:
                tally = entry["detection"]["target_absent"]
                rule = {"group": job.group, "negatives": tally["of"], "allowed": allowed["allowed"],
                        "target": allowed["target"], "met": tally["alerts"] <= allowed["allowed"],
                        "alerts": tally["alerts"], "pfa": str(base_run["configuration"]["cfar"]["pfa"])}
                rows.append(base(identifier, sp.FAMILY, sp.CHAIN_SDK, arm, sp.STAGE, reads, "decided", None, rule,
                                 entry["detection"], entry["by_condition"],
                                 made_of(condition, arm, "as_shipped", entry, "shipped",
                                         {"differs_from_the_shipped_file": base_run["differs_from_the_shipped_file"]}),
                                 acquisition, [identifier]))
            identifier = sp.row_id(job.short, arm, condition, "at_point")
            entry = decided["at_point"]
            if entry is None:
                rows.append(base(identifier, sp.FAMILY, sp.CHAIN_SDK, arm, sp.STAGE, reads, "blocked", frozen["reason"],
                                 None, None, None, made_of(condition, arm, "at_point", None, "points"), None, [identifier]))
            else:
                rule = {key: frozen["operating_point"][key] for key in ("group", "negatives", "allowed", "target", "met",
                                                                        "alerts", "pfa")}
                rows.append(base(identifier, sp.FAMILY, sp.CHAIN_SDK, arm, sp.STAGE, reads, "decided", None, rule,
                                 entry["detection"], entry["by_condition"],
                                 made_of(condition, arm, "at_point", entry, "points",
                                         {"changed": frozen["changed"], "listed": frozen["listed"],
                                          "search_runs": frozen["search"]["runs"]}), acquisition, [identifier]))
            for name, entry in decided["controls"].items():
                tally = entry["detection"]["target_absent"]
                rule = {"group": job.group, "negatives": tally["of"], "allowed": allowed["allowed"],
                        "target": allowed["target"], "met": tally["alerts"] <= allowed["allowed"],
                        "alerts": tally["alerts"], "pfa": entry["pfa"]}
                rows.append(base(sp.row_id(job.short, arm, condition, role="control", name=name), "control", sp.CHAIN_SDK,
                                 arm, sp.STAGE, reads, "decided", None, rule, entry["detection"], entry["by_condition"],
                                 made_of(condition, arm, "at_point", entry, "detect",
                                         {"control": name, "what": entry["what"], "added_flags": entry["added_flags"],
                                          "arm_of_a_pair": False}), acquisition))
    counted = floor["detection"]
    rows.append(base(sp.row_id(job.short, role="oracle"), "oracle", sp.CHAIN_PROJECT, None, study["oracle"]["stage"],
                     "the stored channel g H on the comb, on the decided intervals: nothing is fitted, and an interval "
                     "with moving power is an alert", "decided", None,
                     {"group": job.group, "negatives": counted["target_absent"]["of"], "allowed": 0, "target": None,
                      "met": False, "alerts": counted["target_absent"]["alerts"]}, counted, None,
                     {"oracle": True, "answers_sha256": floor["answers"]["sha256"], "truth": floor["truth"],
                      "record": RECORDS["oracle"], "sha256": digest(job.record("oracle"))}, acquisition))
    by_id = {row["id"]: row for row in rows}
    members = 2 * len(job.members("negatives"))
    for condition in sp.CONDITIONS:
        for point in sp.POINTS:
            first, second = (by_id[sp.row_id(job.short, arm, condition, point)] for arm in (sp.ARMS[1], sp.BASE_ARM))
            try:
                pair = sp.check_pair(first, second)
            except sp.SuppressorError as error:
                refusals.append({"first": first["id"], "second": second["id"], "reason": str(error)})
                continue
            decided_of = []
            for row in (first, second):
                lines = read_lines(job.directory / row["made_of"]["decisions"]["file"])
                decided_of.append({(item["episode_id"], item["case"], item["interval"]): (item["eligible"], bool(item["alert"]))
                                   for item in lines if item["decided"]})
            table = {label: sp.pair_table({key: value for key, value in decided_of[0].items() if key[1] == case},
                                          {key: value for key, value in decided_of[1].items() if key[1] == case})
                     for label, case in (("target_absent", "a"), ("target_present", "b"))}
            pairs.append(dict(pair, table=table, members=members, of_record=condition == study["pair_of_record"]))
    cells = sp.cell_lines(study)
    for line in cells:
        sp.check_cell_line(line, study)
    write_lines(job.directory / CELLS_FILE, cells)
    write_once(job.record("rows"), {
        "schema": "srs-suppressor-rows/v1", "index": sp.INDEX, "label": sp.LABEL, "mode": plan["mode"],
        "plan_sha256": plan["sha256"], "points_record_sha256": points["sha256"], "rows": rows, "pairs": pairs,
        "not_paired": refusals, "floor": {"detection": counted, "truth": floor["truth"]},
        "time_per_interval": {arm: entry["time_per_interval"] for arm, entry in timing["arms"].items()},
        "planned_cells": {"file": CELLS_FILE, "sha256": digest(job.directory / CELLS_FILE), "lines": len(cells),
                          "what": "the planned cells of F15 as ws-addendum-cell/v1 lines, formed and checked by the "
                                  "module of this step. This step edits neither the lists nor the tool of the addendum: "
                                  "they are set into the lists by I-20"},
        "graded": False, "utc": utc_now()})
    job.say(f"  rows: {len(rows)} rows of {sp.FAMILY}, {sum(row['state'] == 'blocked' for row in rows)} blocked, "
            f"{len(pairs)} pair(s), {len(refusals)} refused; {len(cells)} planned cells")


RUNNERS = {"set": stage_set, "occasions": stage_occasions, "export": stage_export, "traces": stage_traces,
           "example": stage_example, "shipped": stage_shipped, "points": stage_points, "detect": stage_detect,
           "timing": stage_timing, "oracle": stage_oracle, "rows": stage_rows}


# ---------------------------------------------------------------- the record of the step
def addendum_record():
    """The frozen record of the addendum, where I-20 has written it."""
    path = ROOT / sp.ADDENDUM_FILE
    return read_json(path) if path.is_file() else None


def write_record(plan, study, job):
    """srs_suppressor.json, from the records of every stage. Checked before it is written."""
    job = Path(job)
    verified = read_json(job / VERIFY_FILE)
    held = {stage: read_json(job / RECORDS[stage]) for stage in STAGES}
    checkpoint, _ = read_checkpoint(study, plan["sdk"]["commit"])
    rows, points, found = held["rows"], held["points"], held["detect"]
    arms = {}
    for condition in sp.CONDITIONS:
        arms[condition] = {}
        for arm in sp.ARMS:
            base, frozen, decided = held["shipped"]["conditions"][condition][arm], points["conditions"][condition][arm], \
                found["conditions"][condition][arm]
            arms[condition][arm] = {
                "as_shipped": {"state": base["state"], "reason": base["reason"], "flags": base["flags"],
                               "commands": [base["command"]] + (decided["as_shipped"]["commands"][1:]
                                                                 if decided["as_shipped"] else []),
                               "configuration": base["configuration"],
                               "differs_from_the_shipped_file": base["differs_from_the_shipped_file"],
                               "detection": decided["as_shipped"]["detection"] if decided["as_shipped"] else None,
                               "history": decided["as_shipped"]["history"] if decided["as_shipped"] else None,
                               "corrections": base["corrections"]},
                "at_point": {key: frozen.get(key) for key in ("state", "reason", "pfa", "flags", "listed", "changed",
                                                              "configuration", "configuration_changes", "operating_point",
                                                              "search", "commands")}
                | {"detection": decided["at_point"]["detection"] if decided["at_point"] else None,
                   "history": decided["at_point"]["history"] if decided["at_point"] else None,
                   "positives_command": decided["at_point"]["commands"][1] if decided["at_point"] else None},
                "controls": {name: {key: entry[key] for key in ("what", "added_flags", "pfa", "flags", "commands",
                                                               "configuration", "configuration_changes", "detection",
                                                               "history", "corrections")}
                             for name, entry in decided["controls"].items()}}
    record = {
        "schema": sp.RECORD_SCHEMA, "index": sp.INDEX, "selector": sp.SELECTOR, "family": sp.FAMILY, "label": sp.LABEL,
        "mode": plan["mode"], "plan_sha256": plan["sha256"], "study": plan["study"], "protocol": plan["protocol"],
        "sdk": {"name": sp.SDK_NAME, "commit": plan["sdk"]["commit"], "url": plan["sdk"]["url"],
                "version": verified["sdk"]["version"], "verify": verified, "verify_sha256": digest(job / VERIFY_FILE)},
        "cell": {"name": plan["cell"]["name"], "short": plan["cell"]["short"],
                 "profile_sha256": plan["cell"]["profile_sha256"], "facts": plan["cell"]["facts"],
                 "refused_cells": checkpoint["refusals"]},
        "set": held["set"], "group": plan["group"], "checkpoint": checkpoint,
        "occasions": {key: held["occasions"][key] for key in ("entries", "occasions", "executing_backend", "backends",
                                                             "launches", "not_replayed", "control", "stage_of")},
        "export": {"occasions": held["export"]["occasions"], "time_of_arrival": held["export"]["time_of_arrival"],
                   "read_as_written": held["export"]["control"], "scale": held["export"]["scale"],
                   "member": held["export"]["member"]},
        "traces": {condition: {name: {key: item[key] for key in ("members", "links", "records", "bytes", "sha256",
                                                                 "round_trip", "rms_on_the_comb", "impairments")}
                               for name, item in traces.items()} for condition, traces in held["traces"]["traces"].items()},
        "cadence": plan["cadence"], "search_region": plan["search_region"], "arms": arms, "points": points,
        "rows": rows["rows"], "pairs": rows["pairs"], "not_paired": rows["not_paired"], "floor": rows["floor"],
        "example": {key: held["example"][key] for key in ("state", "reason", "page", "files", "what")}
        | {"runs": {name: {key: run.get(key) for key in ("command", "status", "last_line", "seconds", "results", "stated")}
                    for name, run in held["example"]["runs"].items()}},
        "time_per_interval": rows["time_per_interval"],
        "timing": {arm: {key: entry[key] for key in ("sdk_reported", "process", "condition")}
                   for arm, entry in held["timing"]["arms"].items()},
        "planned_cells": rows["planned_cells"], "adapted": study["adapted"],
        "pair_of_record": study["pair_of_record"], "graded": False, "host": platform.node(), "utc": utc_now()}
    try:
        sp.check_record(record)
    except sp.SuppressorError as error:
        raise JobError(f"the record of the step is refused: {error}") from None
    write_once(job / RECORD_FILE, record)
    return record


# ---------------------------------------------------------------- cost
def cost_of(probe_plan, probe_job, plan, study, set_budget=None):
    """What the job costs on this host, from a finished quick job: the srs-suppressor-cost/v1 record.

    The trace of the set is its budget, at the rate that the probe measured. The occasions, the
    export and the traces grow with the occasions. A run of the SDK costs its start and its
    intervals (rule 23 of the testing page): the quick job holds runs of two sizes for each
    arm, and a line through them separates the two.
    """
    from ocudu_cuda_isac.episodes import research_set as research

    probe_job = Path(probe_job)
    held = {stage: read_json(probe_job / RECORDS[stage]) for stage in ("set", "occasions", "export", "traces", "timing",
                                                                       "oracle", "example")}
    tests = read_json(probe_job / VERIFY_FILE)["tests"]["seconds"] or 0.0
    config = tool_config(study)
    whole = research_sets.load_sets(config)[0]
    if set_budget is None:
        timing = {whole.set_id: held["set"]["trace"]["seconds_per_opportunity"]}
        set_budget = research_sets.make_budget(config, [whole], timing if timing[whole.set_id] is not None else None)
    planned = next(row for row in set_budget["sets"] if row["set_id"] == whole.set_id)
    entries = planned["episodes"][plan["group"]]
    occasions = 2 * entries * plan["cadence"]["occasions"]
    trace_hours = set_budget["total"]["hours_one_process"] or 0.0
    # The occasions: a run of the native tool costs its start and its occasions, and the offline control its occasions.
    parts = held["occasions"]["parts"]
    start, rate, how = line_fit([(part["occasions"], part["seconds"]["tool"]) for part in parts])
    measured = sum(part["occasions"] for part in parts)
    offline = sum(part["seconds"]["offline"] for part in parts) / max(measured, 1)
    runs = -(-entries // plan["occasions"]["entries_per_run"])
    kept_bytes = sum(held["occasions"]["bytes"].values()) / max(measured, 1)
    staged = runs * start + occasions * (rate + offline)
    # The export and the traces of both conditions, by the record.
    records = held["export"]["occasions"]["records"]
    wrote = held["export"]["seconds"] + sum(item["seconds"] for traces in held["traces"]["traces"].values()
                                            for name, item in traces.items() if name != SIZING)
    size = sum(case["grid"]["bytes"] for case in held["export"]["cases"].values()) \
        + sum(item["bytes"] for traces in held["traces"]["traces"].values() for name, item in traces.items() if name != SIZING)
    # The runs of the SDK: for each condition and arm, as shipped on both members, the search at most, the positives
    # of the point, and both members of each control.
    search = 2 + study["points"]["at_point"]["search"]["bisections"]
    each = 2 + search + 1 + 2 * len(study["controls"])
    intervals = entries * study["cadence"]["intervals"]
    sdk_seconds, arms = 0.0, {}
    for arm, entry in held["timing"]["arms"].items():
        process = entry["process"]
        seconds = (len(sp.CONDITIONS) * each + 1) * (process["seconds_per_run"] + process["seconds_per_interval"] * intervals)
        arms[arm] = {"runs_at_most": len(sp.CONDITIONS) * each + 1, "intervals_of_a_run": intervals,
                     "seconds_per_run": process["seconds_per_run"], "seconds_per_interval": process["seconds_per_interval"],
                     "fit": process["fit"], "hours": seconds / 3600.0}
        sdk_seconds += seconds
    example = sum(run["seconds"] for run in held["example"]["runs"].values())
    floor = held["oracle"]["seconds"] * entries / max(held["oracle"]["account"]["entries"], 1)
    seconds = staged + occasions * wrote / max(records, 1) + sdk_seconds + example + floor + tests
    job_bytes = int(occasions * (kept_bytes + size / max(records, 1)))
    total = int(set_budget["total"]["bytes"]) + job_bytes
    root = ROOT / config["data_root"]
    probe = root
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    traced = research_sets.state_of(config, whole)[0] == "traced"
    needed = job_bytes + (0 if traced else int(set_budget["total"]["bytes"]))
    return {"schema": COST_SCHEMA, "index": plan["index"], "label": plan["label"], "host": platform.node(), "utc": utc_now(),
            "job": {"plan_sha256": plan["sha256"], "binding_sha256": binding_of(plan)},
            "measured_by": {"plan_sha256": probe_plan["sha256"], "job": shown(probe_job), "processes": 1},
            "hours": trace_hours + seconds / 3600.0, "bytes": total,
            "set": {"set_id": whole.set_id, "plan_sha256": set_budget["plan_sha256"], "episodes": planned["episodes"],
                    "opportunities": planned["opportunities"], "bytes": set_budget["total"]["bytes"], "hours": trace_hours,
                    "seconds_per_opportunity": held["set"]["trace"]["seconds_per_opportunity"],
                    "traced_on_this_host": traced, "uses": "the CPU alone, as one process, and holds no lock"},
            "job_after_the_trace": {
                "hours": seconds / 3600.0, "bytes": job_bytes, "entries": entries, "occasions": occasions,
                "occasions_stage": {"runs": runs, "seconds_per_run": start, "seconds_per_occasion": rate,
                                    "offline_seconds_per_occasion": offline, "fit": how, "hours": staged / 3600.0},
                "records": {"seconds_per_record_written": wrote / max(records, 1),
                            "bytes_per_record": size / max(records, 1)},
                "sdk": arms, "example_seconds": example, "oracle_seconds": floor, "tests_seconds": tests,
                "holds": "the host by rule G5, from the occasions to the rows"},
            "disk": {"data_root": shown(root), "free_bytes": free, "needed_bytes": needed},
            "fits_free_disk": needed <= free,
            "rule": "the trace of the set at the rate of its probe, by the budget of the tool of I-03; the occasions as "
                    "runs of the native tool, each its start and its occasions, with the offline control; the records "
                    "written to the export and to the traces of both conditions; the runs of the SDK that the declared "
                    "searches allow at most, each its start and its intervals, for each arm; the example, the floor and "
                    "the SDK's own tests once. Each rate was measured by the quick job of this tree as one process on "
                    "this host: an estimate, and no expectation of a gate"}


# ---------------------------------------------------------------- the job
def state(plan, job):
    return {stage: (Path(job) / RECORDS[stage]).is_file() for stage in STAGES}


def complete(plan, job):
    return all(state(plan, job).values()) and (Path(job) / VERIFY_FILE).is_file() and (Path(job) / RECORD_FILE).is_file()


def tree_state():
    """The commit of the tree and whether it holds a change that is in no commit (rule 27 of the testing page)."""
    def git(*words):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *words], capture_output=True, text=True, check=False,
                                  timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = git("rev-parse", "HEAD").strip() or None
    changes = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
    return commit, changes


def run(plan, study, protocol, job, host_held=False, only_stages=None, cost=None, say=print):
    """Run or resume a job. Returns 0 when every stage has its record and the record of the step is written."""
    from ocudu_cuda_isac.episodes import cell as cells

    job = Path(job)
    if not baseline_tool.Sdk(study).python.is_file():
        raise JobError(f"the environment {study['sdk']['environment']} is not made: make baseline-env")
    checkpoint, _ = read_checkpoint(study, plan["sdk"]["commit"])
    sp.check_cell(cells.load(plan["cell"]["name"]), checkpoint)
    sp.check_group(plan["group"], addendum_record())
    stages = [stage for stage in STAGES if only_stages is None or stage in only_stages]
    if plan["mode"] == "job" and any(not (job / RECORDS[stage]).is_file() for stage in stages):
        if cost is None:
            raise JobError("the job starts with the cost that the quick check of this tree wrote: run --cost FILE, with "
                           "cost.json of make check-i19")
        check_start(plan, study, cost, say)
    job.mkdir(parents=True, exist_ok=True)
    if (job / "job.json").is_file():
        known = read_json(job / "job.json")
        if known.get("plan", {}).get("sha256") != plan["sha256"]:
            raise JobError(f"{shown(job)} holds the job of the plan {str(known.get('plan', {}).get('sha256'))[:16]}, and "
                           f"this plan is {plan['sha256'][:16]}: a changed study runs in a directory of its own")
    else:
        commit, changes = tree_state()
        write_once(job / "job.json", {"schema": JOB_SCHEMA, "plan": plan, "created_utc": utc_now(),
                                      "host": platform.node(), "commit": commit, "tree_committed": not changes,
                                      "tree_changes": changes[:40], "python": platform.python_version(), "cost": cost,
                                      "checkpoint_sha256": checkpoint["weights"]["sha256"]})
    work = Job(plan, study, protocol, job, say)

    def some(names):
        for stage in names:
            if work.record(stage).is_file():
                say(f"run_srs_suppressor: {stage}: done ({shown(work.record(stage))})")
                continue
            earlier = [before for before in STAGES[:STAGES.index(stage)] if not work.record(before).is_file()]
            if earlier:
                raise JobError(f"the stage {stage} needs the record of the stage {earlier[0]} first")
            say(f"run_srs_suppressor: {stage}: started {utc_now()}")
            begun = time.monotonic()
            RUNNERS[stage](work)
            say(f"run_srs_suppressor: {stage}: finished in {time.monotonic() - begun:.0f} s")

    some([stage for stage in stages if stage in UNLOCKED])
    later = [stage for stage in stages if stage not in UNLOCKED]
    if any(not work.record(stage).is_file() for stage in later):
        with Host(job.name, host_held, job / f"lock-{utc_now().replace(':', '')}.log"):
            baseline_tool.ensure_verified(study, job, say)
            some(later)
    if all(state(plan, job).values()) and not (job / RECORD_FILE).is_file():
        write_record(plan, study, job)
    return 0 if complete(plan, job) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("preflight", "plan", "approve", "run", "status"))
    parser.add_argument("--study", type=Path, help=f"the declared study (default: {STUDY})")
    parser.add_argument("--job", type=Path, help="the job directory (default: results/runs/i19-suppressor-<plan hash>)")
    parser.add_argument("--probe", action="store_true", help="the smallest instance: a probe of the set, runs of two sizes")
    parser.add_argument("--stage", action="append", choices=STAGES, help="only this stage (repeatable)")
    parser.add_argument("--host-held", action="store_true", help="the caller holds the host by rule G5 already")
    parser.add_argument("--cost", type=Path, help="run, approve: cost.json of make check-i19, written on this host")
    parser.add_argument("--set-budget", type=Path, help="approve: set_budget.json of make check-i19")
    parser.add_argument("--by", help="approve: who approves")
    parser.add_argument("--note", help="approve: a note to keep with the approvals")
    args = parser.parse_args(argv)
    try:
        plan, study, protocol = resolve(args.study, args.probe)
        job = args.job or default_job(plan)
        if args.command == "preflight":
            return preflight(study, plan)
        if args.command == "plan":
            missing = describe(plan, study, job)
            print("run_srs_suppressor: the plan resolves; " + ("on this host it lacks " + " and ".join(missing) if missing
                                                                 else "this host holds what it reads")
                  + "; nothing was launched or written")
            return 0
        if args.command == "approve":
            if args.probe or args.cost is None or args.set_budget is None or not args.by:
                raise JobError("approve takes the cost of the job, the budget of the set and who approves them: --cost FILE "
                               "--set-budget FILE --by NAME, without --probe")
            approval = approval_of(plan, read_json(args.cost), args.by, args.note)
            research_sets.command_approve(argparse.Namespace(budget=args.set_budget, by=args.by, note=args.note),
                                          tool_config(study))
            path = ROOT / study["cost"]["approval"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(approval, indent=2, sort_keys=True) + "\n", encoding="ascii")
            print(f"approved by {approval['approved_by']} at {approval['utc']}: study {approval['binding_sha256'][:16]}, "
                  f"about {approval['cost']['hours']:.1f} h and {approval['cost']['bytes'] / 1e9:.0f} GB")
            print(f"recorded in {shown(path)}: commit both approvals and the record of the preflight, then run the job")
            return 0
        if args.command == "status":
            describe(plan, study, job)
            print(f"  verify: {'done' if (Path(job) / VERIFY_FILE).is_file() else 'open'}")
            print("  " + ", ".join(f"{stage} {'done' if done else 'open'}" for stage, done in state(plan, job).items()))
            print("run_srs_suppressor: the job is " + ("complete" if complete(plan, job) else "not complete"))
            return 0 if complete(plan, job) else 1
        cost = read_json(args.cost) if args.cost else None
        status = run(plan, study, protocol, job, args.host_held, args.stage, cost)
        print(f"run_srs_suppressor: the job in {shown(job)} is " + ("complete" if status == 0 else
                                                                    "not complete: stages remain"))
        return status
    except (JobError, sp.SuppressorError, sb.BaselineError, cs.SourceMatrixError, dm.DomainError, ws.WorkshopError,
            research_sets.ResearchError, ValueError, OSError) as error:
        print(f"run_srs_suppressor: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
