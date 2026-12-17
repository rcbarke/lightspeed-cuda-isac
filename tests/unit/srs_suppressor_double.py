"""Doubles for the unit gate of implementation index I-19 (selector srs_suppressor).

Four things of a host are stood in for, and nothing else:

  the tracer     the tracer double of I-03, where the job traces the probe of its set
  srs_stage      the double of the native tool of I-07, behind the stage functions of that step
  the pin        the stand-in of the pinned SDK of I-08, with the files that this step reads of
                 it beside those: the detection file and the simulation file that the pin ships
                 for the suppressor, and the two files of its example
  isac-sdk       launch() takes the command lines of the job and writes what the real programs
                 write: the preflight, the trace writer members_trace.py, and the commands
                 detect-measured, detect-realtime and detect-simulated of the SDK. Every other
                 command is handed to the double of I-08: the pin check, the probe of the
                 environment and the SDK's own tests

The detection of the double is no detection of the SDK and its network is none. It forms one
number for each interval of each member, the power that the window mean leaves on the comb over
the power it removes, and reports one observation inside the search region where that number
exceeds a level that falls as cfar.pfa rises. With the network the number is lowered, and under
rx_drift the arm without it gains a residue, so that the two arms and the two conditions give
different counts, a search has something to bisect, and every record of the job is formed and
checked. What the real SDK does with a trace of this adapter is the business of
tests/unit/test_srs_suppressor_sdk.py and of the quick check on the host. The fields of the
results document were laid beside those of the pinned SDK, version 4, as its measured
application wrote them for a trace of two members on 2026-12-17.

OBSERVE maps (member, interval) to observations that the double reports in place of its own,
SKIP names intervals on which it decides nothing, CORRECTION adds a correction to what a link
names, STAGE_OFF makes a run with the network write results that do not name its stage, EXAMPLE
makes the example of the release run, and TRAINED changes what the checkpoint of the double
holds of its trained chain.
"""

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ocudu_cuda_isac.evaluation import srs_baseline as sb
from ocudu_cuda_isac.evaluation import srs_suppressor as sp

import channel_sources_double as kept_double
import paired_episodes_double as tracer
import srs_baseline_double as base

ROOT = Path(__file__).resolve().parents[2]
COMMIT = base.COMMIT
PARKING = "examples/simulation/parking-lot"
IMPAIRMENTS = {"ta_jitter_ns": 0.295, "phase_random_walk_deg": 2.0, "cfo_hz": 5.0}
INTERVAL, STEP_S, INTERVALS, PERIODS = 4, 0.0125, 3, 14
PIN_FILES = {
    f"{PARKING}/neural-mti.json": json.dumps({"cfar": {"pfa": 1e-12, "guard_extent": [0.77, 0.0]},
                                              "plot": {"min_range_plot": 0.0, "max_range_plot": 125.0},
                                              "neural_mti": {"checkpoint": "checkpoints/neural_mti_v0.1.0.pt"}}) + "\n",
    f"{PARKING}/neural-mti-sim.json": json.dumps({"snapshot_interval_s": STEP_S, "impairments": IMPAIRMENTS}) + "\n",
    f"{PARKING}/network.json": "{}\n", f"{PARKING}/walk-world.json": "{}\n",
    "src/aerial_isac/pipeline/neural_mti/README.md": "the page of the double\n"}
OBSERVE, SKIP, CORRECTION, LAUNCHED = {}, set(), {}, []
STAGE_OFF, EXAMPLE, TRAINED = [False], {"runs": False}, {}
NETWORK_GAIN, DRIFT_RESIDUE = 0.5, 0.05
WEIGHTS = b"the weights of the double\n"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def make_pin(root):
    """The stand-in of the pin of I-08 with the files of the suppressor in the pin and in its export."""
    root = Path(base.make_pin(root))
    for where in (root / "pin", root / "build" / f"{sb.SDK_NAME}-{COMMIT[:12]}"):
        for name, text in PIN_FILES.items():
            (where / name).parent.mkdir(parents=True, exist_ok=True)
            (where / name).write_text(text, encoding="ascii")
    return root


def _option(words):
    start = next(index for index, word in enumerate(words) if word.startswith("-"))
    return sb.settings_of(words[start:])


def _named(words):
    return {words[index]: words[index + 1] for index in range(len(words) - 1) if words[index].startswith("--")}


def run_members_trace(words):
    """members_trace.py: the record of a trace in which every member is a UE of its own."""
    option = _named(words)
    source, out = Path(option["--export"]), Path(option["--output-dir"])
    export = json.loads((source / "export.json").read_text(encoding="ascii"))
    request = json.loads(Path(option["--request"]).read_text(encoding="ascii"))
    members = int(option.get("--members", len(export["members"])))
    occasions, cadence = export["interval"]["occasions"], request["cadence"]
    interval, step = cadence["interval_occasions"], cadence["step_occasions"]
    held = sp.intervals_of(occasions, interval, step)
    if held < cadence["intervals"]:
        return 1, (f"members_trace: TraceError: {cadence['intervals']} intervals of {interval} occasions, one every {step} "
                   f"occasions, need {sp.needed_occasions(cadence['intervals'], interval, step)} occasions, and a member "
                   f"of this export holds {occasions}")
    condition, drift = request["condition"], None
    if condition == "rx_drift":
        declared = request["impairments"]
        shipped = json.loads(Path(declared["file"]).read_text(encoding="ascii"))
        if sha256(Path(declared["file"]).read_bytes()) != declared["sha256"] or shipped["impairments"] != declared["expected"]:
            return 1, "members_trace: TraceError: the values of the impairments are those of the file of the pin and no others"
        drift = {"function": sp.IMPAIR_FUNCTION, "file": declared["file"], "sha256": declared["sha256"],
                 "values": shipped["impairments"], "snapshot_interval_s": shipped["snapshot_interval_s"],
                 "seed": declared["seed"], "occasions_impaired": members * held * interval}
    out.mkdir(parents=True)
    period_ns = export["interval"]["occasion_period_ns"]
    export_sha = sha256((source / "export.json").read_bytes())
    data = (f"the double of a trace of {export_sha} {members} {condition} "
            f"{None if drift is None else drift['seed']}\n").encode("ascii")
    (out / "srs_iq.trace").write_bytes(data)
    links = [{"member": member, "rnti": sp.identity_of(request["ue"], member)[0],
              "imsi": sp.identity_of(request["ue"], member)[1], "episode_id": export["members"][member]["episode_id"],
              "case": export["members"][member]["case"],
              "first_ns": export["clock"]["first_ns"] + member * export["clock"]["member_period_ns"]}
             for member in range(members)]
    report = {"schema": sp.TRACE_SCHEMA, "condition": condition, "export": {"path": str(source), "sha256": export_sha},
              "cell": export["cell"], "case": export["case"], "members": members, "of_members": len(export["members"]),
              "records": members * occasions, "occasions_per_member": occasions,
              "cadence": {"interval_occasions": interval, "step_occasions": step, "intervals_per_member": held,
                          "intervals_of_the_request": cadence["intervals"], "occasion_period_ns": period_ns,
                          "snapshot_interval_s": step * period_ns / 1e9, "slot_rate_hz": 1e9 / period_ns},
              "links": links, "one_member_per_link": True, "impairments": drift,
              "trace": {"file": "srs_iq.trace", "bytes": len(data), "sha256": sha256(data), "iq_sha256": sha256(data),
                        "symbols": 1, "bytes_per_record": 52542},
              "ue_map": {"file": "ue_map.csv", "ues": members}, "scale": export["scale"]["value"], "rms_on_the_comb": 1.0,
              "largest_magnitude": 2.0,
              "round_trip": {"reader": "the double", "records": min(members * occasions, request["round_trip_records"]),
                             "largest_error_over_the_rounding_of_half_precision": 0.5, "rounding": sb.HALF_PRECISION},
              "time_of_arrival_us": {"source": export["time_of_arrival"]["source"], "min": 0.0, "median": 0.0, "max": 0.0},
              "software": {"sdk": "the double", "writer": "the double"}}
    (out / "trace.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return 0, f"members_trace: {report['records']} records of {members} members under {condition}"


def _statistic(grid, comb):
    held = np.asarray(grid, dtype=np.complex128)[:, :, comb]
    mean = held.mean(axis=0, keepdims=True)
    return float(np.sum(np.abs(held - mean) ** 2) / max(float(np.sum(np.abs(mean) ** 2)) * held.shape[0], 1e-30))


def run_detect(words, realtime=False):
    """detect-measured and detect-realtime: a results document with one link for each member of the trace."""
    option = _option(words)
    capture = Path(option["--capture"])
    report = json.loads((capture.parent / "trace.json").read_text(encoding="ascii"))
    source = Path(report["export"]["path"])
    export = json.loads((source / "export.json").read_text(encoding="ascii"))
    shipped = json.loads(Path(option["--config"]).read_text(encoding="ascii"))
    pfa = float(option.get("--pfa", shipped["cfar"]["pfa"]))
    network = None if "--no-neural-mti" in option else {"checkpoint": str(option.get("--neural-mti",
                                                                                     shipped["neural_mti"]["checkpoint"])),
                                                        "device": option.get("--device", "auto"), "n_integrated": 8}
    config = {"preprocessing": {"clutter": "svd", "svd_n_clutter": 1}, "cfar": dict(shipped["cfar"], pfa=pfa),
              "plot": dict(shipped["plot"]), "neural_mti": network,
              "output": {"dir": str(option.get("--out-dir", ".")), "results_name": "observations.json"}}
    if "--print-config" in option:
        return 0, json.dumps(config, indent=2)
    if network is not None and not Path(network["checkpoint"]).is_file():
        return 1, f"NeuralMTI checkpoint {network['checkpoint']} not found"
    slots = int(option.get("--cpi-slots", 128))
    step = round(float(option["--snapshot-interval-s"]) * report["cadence"]["slot_rate_hz"])
    occasions = report["occasions_per_member"]
    if slots > occasions:
        return 1, f"no uniformly sampled CPI of {slots} slots in the selection"
    grid = np.memmap(source / "o1.c64", dtype="<c8", mode="r", shape=tuple(export["grid"]["shape"]))
    comb = export["srs"]["first_subcarrier"] + export["srs"]["comb_size"] * np.arange(export["srs"]["pilots"])
    level = 0.02 * -math.log10(pfa)
    corrections = {"timing_advance": {"mode": option.get("--ta-mode", "per_slot"), "max_abs_us": 10.0},
                   "phase": {"mode": option.get("--phase-mode", "band_xcorr_common"), "coherence_threshold": 0.8}}
    corrections.update(copy.deepcopy(CORRECTION))
    links = []
    for link in report["links"]:
        member, snapshots = link["member"], []
        for number in range(sp.intervals_of(occasions, slots, step)):
            if (member, number) in SKIP:
                continue
            first = member * occasions + number * step
            strength = _statistic(grid[first:first + slots], comb)
            if network is None and report["condition"] == "rx_drift":
                strength += DRIFT_RESIDUE
            if network is not None:
                strength *= NETWORK_GAIN
            found = OBSERVE.get((member, number))
            if found is None:
                found = [{"range_m": 15.0, "velocity_mps": -2.0, "power": strength, "snr": strength / 0.02}] \
                    if strength > level else []
            snapshots.append({"time": 1.0 + member + 0.1 * number, "records": [number * step, number * step + slots],
                              "time_s": float(number), "los_range_m": 12.0, "n_ports": 1,
                              "detector_info": {"n_groups": len(found)}, "observations": copy.deepcopy(found)})
        links.append({"link_id": f"{link['imsi']}->RU",
                      "source": {"kind": "measured_capture", "path": str(capture), "imsi": link["imsi"],
                                 "rnti": link["rnti"], "slot_rate_hz": report["cadence"]["slot_rate_hz"], "n_slots": slots,
                                 "n_rx_ant": export["antennas"], "carrier_frequency_hz": float(option["--carrier-hz"]),
                                 "corrections": corrections, "device": option.get("--device", "auto")},
                      "range_resolution_m": 1.22, "velocity_resolution_mps": 0.26, "snapshots": snapshots})
    results = {"schema": sb.SDK_RESULTS_SCHEMA,
               "detection_config": dict(config, neural_mti=None) if STAGE_OFF[0] else config, "links": links}
    out = Path(option["--out-dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "observations.json").write_text(json.dumps(results, indent=1) + "\n", encoding="ascii")
    said = f"wrote {out / 'observations.json'}"
    return 0, (said + "\n" + base.PER_CPI) if realtime else said


def run_simulated(words, cwd):
    """detect-simulated: the environment of the double holds no ray tracer, unless EXAMPLE says that it runs."""
    if not EXAMPLE["runs"]:
        return 1, "ModuleNotFoundError: No module named 'mitsuba'"
    out = Path(cwd) / words[words.index("-o") + 1]
    out.mkdir(parents=True, exist_ok=True)
    network = None if "--no-neural-mti" in words else {"checkpoint": "checkpoints/neural_mti_v0.1.0.pt"}
    if network is not None and not (Path(cwd) / network["checkpoint"]).is_file():
        return 1, f"NeuralMTI checkpoint {network['checkpoint']} not found (a relative path is read from the working directory)"
    results = {"schema": sb.SDK_RESULTS_SCHEMA, "detection_config": {"neural_mti": network},
               "links": [{"link_id": "ue->ru", "snapshots": [{"observations": [{"range_m": 20.0}]}, {"observations": []}]}]}
    (out / "observations.json").write_text(json.dumps(results) + "\n", encoding="ascii")
    return 0, f"wrote {out / 'observations.json'}"


def run_preflight(words):
    """suppressor_preflight.py: what the checkpoint of the double holds, and the answers of its stage."""
    option = _named(words)
    request = json.loads(Path(option["--request"]).read_text(encoding="ascii"))
    weights = Path(request["checkpoint"]["path"])
    fetched = not weights.is_file()
    if fetched:
        weights.write_bytes(WEIGHTS)
    root = Path(request["sdk_root"])
    resource, period_ns = request["cell"]["resource"], request["cell"]["occasion_period_ns"]
    digest = sha256(weights.read_bytes())
    trained = {"carrier_freq_hz": resource["carrier"]["carrier_hz"], "subcarrier_spacing_hz": resource["carrier"]["scs_hz"],
               "slot_rate_hz": 1e9 / period_ns, "window_size": request["cadence"]["interval_occasions"],
               "fft_size_delay": 4096, "fft_size_doppler": 128, "svd_num_clutter": 1,
               "srs_config_idx": resource["srs"]["c_srs"], "srs_comb_size": resource["srs"]["comb_size"],
               "n_ant": resource["antennas"]}
    trained.update(TRAINED)
    simulation = json.loads((root / request["simulation_file"]).read_text(encoding="ascii"))
    intervals = request["synthetic"]["intervals"]

    def answer(stage):
        return {"status": 0, "stage": stage, "intervals": intervals, "observations": intervals, "message": "the double",
                "nearest": {"range_m": request["synthetic"]["target_path_m"],
                            "velocity_mps": request["synthetic"]["target_rate_mps"], "snr": 30.0},
                "set": {"path_m": request["synthetic"]["target_path_m"], "rate_mps": request["synthetic"]["target_rate_mps"]}}

    made = {"schema": sp.PREFLIGHT_SCHEMA, "software": {"sdk": "1.1.0", "numpy": "2.4.6", "torch": "2.13.0",
                                                         "python": "3.12.0", "device": request["device"],
                                                         "imports_this_project": False},
            "weights": {"repository": "nvidia/aerial-isac-neural-mti", "revision": "v0.1.0", "file": "neural_mti.pt",
                        "url": "https://example.invalid/neural_mti.pt", "sha256_named_by_the_pin": digest, "sha256": digest,
                        "bytes": weights.stat().st_size, "fetched_by_this_run": fetched, "function": "download_weights",
                        "source": {"file": "src/aerial_isac/pipeline/neural_mti/weights.py", "sha256": "0" * 64}},
            "trained_chain": trained, "train_config": {"channels": 7, "temporal_span": 8},
            "derived": {"map": [128, 107], "range_bin_m": 0.61, "velocity_bin_mps": 0.129, "path_span_m": 129.3},
            "tolerance": {"bin_relative": 0.02, "of": "the double"},
            "detection_file": {"path": request["detection_file"],
                               "sha256": sha256((root / request["detection_file"]).read_bytes()),
                               "content": json.loads((root / request["detection_file"]).read_text(encoding="ascii"))},
            "simulation_file": {"path": request["simulation_file"],
                                "sha256": sha256((root / request["simulation_file"]).read_bytes()),
                                "snapshot_interval_s": simulation["snapshot_interval_s"],
                                "impairments": simulation["impairments"], "content": simulation},
            "answer": {"as_written": answer("ran"), "rx_drift": answer("ran"), "without_the_network": answer("off")},
            "refusals": {item["resource"]["cell"]: {
                "status": 1, "stage": None, "carrier_hz": item["resource"]["carrier"]["carrier_hz"],
                "scs_hz": item["resource"]["carrier"]["scs_hz"], "slot_rate_hz": 1e9 / item["occasion_period_ns"],
                "pilots": item["resource"]["srs"]["pilots"], "antennas": item["resource"]["antennas"],
                "message": f"RD chain differs from the checkpoint's at {item['resource']['cell']} (the double)"}
                for item in request["other_cells"]}}
    Path(option["--output"]).write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="ascii")
    return 0, f"suppressor_preflight: wrote {option['--output']}"


def launch(command, log, timeout, env=None, cwd=None):
    """run_srs_baseline.launch for the doubles of this step. What it does not know is a command of the double of I-08."""
    words = [str(word) for word in command]
    if any(word.endswith("members_trace.py") for word in words):
        status, said = run_members_trace(words)
    elif any(word.endswith("suppressor_preflight.py") for word in words):
        status, said = run_preflight(words)
    elif len(words) > 1 and words[1] in ("detect-measured", "detect-realtime"):
        status, said = run_detect(words, realtime=words[1] == "detect-realtime")
    elif len(words) > 1 and words[1] == "detect-simulated":
        status, said = run_simulated(words, cwd)
    else:
        return base.launch(command, log, timeout, env, cwd)
    LAUNCHED.append(words)
    Path(log).write_text(" ".join(words) + "\n" + said + "\n", encoding="ascii")
    lines = said.strip().splitlines()
    return status, lines[-1] if lines else ""


def study_of(root, **changes):
    """The study of the tree for the doubles, written under root: (path, study).

    Every path that a job writes lies under root. The cadence is a small one, so that a probe of
    a few occasions holds three intervals of which the first fills the history: intervals of 4
    occasions, one every 5, in entries of 14, and a set configuration with entries of that
    length. Every other declaration is that of the tree.
    """
    root = Path(root)
    study = json.loads((ROOT / "experiments/infocom_ws/addendum/suppressor/suppressor.json").read_text(encoding="ascii"))
    config = json.loads((ROOT / study["set"]["tool_config"]).read_text(encoding="ascii"))
    listed = json.loads((ROOT / "configs/episodes/ws_common.json").read_text(encoding="ascii"))["trajectories"]
    chosen = []
    for group in ("training", "validation", "held_out", "reserve"):
        chosen.append(next(item["id"] for item in listed if item["group"] == group))
    # The set of the double: that of the tree with entries of the few occasions that the small cadence needs.
    made = json.loads((ROOT / study["set"]["config"]).read_text(encoding="ascii"))
    made["trace"]["periods"] = PERIODS
    made["windows"] = {"periods": INTERVAL, "stride_periods": round(STEP_S * 400)}
    made["common"] = str(ROOT / "configs/episodes/ws_common.json")
    made["grant"] = str(ROOT / study["cell"]["grant"])
    (root / "ws_srs_sdk_100.json").write_text(json.dumps(made, indent=1) + "\n", encoding="ascii")
    study["set"]["config"] = str(root / "ws_srs_sdk_100.json")
    config.update(data_root=str(root / "data"), approval=str(root / "set_approval.json"),
                  sets=[str(root / "ws_srs_sdk_100.json")])
    config["probe"] = {"trajectories": chosen, "periods": PERIODS}
    (root / "set_config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="ascii")
    kept_path, _ = kept_double.study_of(root)
    study["set"]["tool_config"] = str(root / "set_config.json")
    study["occasions"].update(study_of=str(kept_path), study_sha256=sha256(Path(kept_path).read_bytes()))
    study["sdk"].update(environment=str(root / "isac-sdk"), export_root=str(root / "build"))
    study["checkpoint"].update(record=str(root / "checkpoint.json"), directory=str(root / "weights"))
    study["cost"].update(approval=str(root / "approval.json"), set_approval=str(root / "set_approval.json"))
    study["run"]["device"] = "cpu"
    study["cadence"] = {"interval_occasions": INTERVAL, "snapshot_interval_s": STEP_S, "intervals": INTERVALS, "decided": 2}
    study["impairments"]["expected_snapshot_interval_s"] = STEP_S
    study["base_flags"] = ["--cpi-slots", str(INTERVAL), "--snapshot-interval-s", repr(STEP_S), "--no-plot"]
    study["points"]["at_point"]["search"]["bisections"] = 4
    study["probe"].update(periods=PERIODS, validation_per_trajectory=2, sizes=[1, 2], bisections=2, entries_per_run=[1, 2])
    study["probe"]["preflight"]["intervals"] = INTERVALS
    for key, value in changes.items():
        study[key] = value
    path = root / "suppressor.json"
    path.write_text(json.dumps(study, indent=1) + "\n", encoding="ascii")
    return path, study


def install(tool, root):
    """Put the doubles in the places that the job of the step reads. Returns what undoes it."""
    baseline_tool, kept_tool = tool.baseline_tool, tool.kept_tool
    saved = (baseline_tool.launch, baseline_tool.Sdk, kept_tool.launch, kept_tool.find_tool, tool.TRACER_FACTORY)
    make_pin(root)
    baseline_tool.launch, baseline_tool.Sdk = launch, base.Sdk
    kept_tool.launch, kept_tool.find_tool = kept_double.launch, kept_double.find_tool
    tool.TRACER_FACTORY = tracer.factory()

    def restore():
        baseline_tool.launch, baseline_tool.Sdk, kept_tool.launch, kept_tool.find_tool, tool.TRACER_FACTORY = saved
        OBSERVE.clear()
        SKIP.clear()
        CORRECTION.clear()
        TRAINED.clear()
        STAGE_OFF[0] = False
        EXAMPLE["runs"] = False

    return restore


__all__ = ["launch", "make_pin", "study_of", "install", "OBSERVE", "SKIP", "CORRECTION", "STAGE_OFF", "EXAMPLE", "TRAINED",
           "LAUNCHED", "COMMIT"]
