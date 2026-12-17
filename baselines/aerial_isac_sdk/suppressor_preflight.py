#!/usr/bin/env python3
"""The preflight of the learned suppressor of the pinned SDK: its checkpoint and the answer of its stage (index I-19).

    isac-sdk/bin/python baselines/aerial_isac_sdk/suppressor_preflight.py --request FILE --work DIR --output FILE

This file runs in the environment isac-sdk and nowhere else. It imports the pinned NVIDIA Aerial
ISAC SDK, NumPy and the three files of this directory that it builds on, and it never imports
the package of this project. A trace of hours is not spent on a cell that a checkpoint refuses
in seconds, so the job of the step asks here first, before a set is traced:

  weights      the checkpoint by download_weights() of the pin, where it is not on disk, and the
               SHA-256 of the file beside the one that the pinned source names
  trained      the configuration that the checkpoint itself holds of its trained chain, with
               what the pin derives of it: the bins, the map and the span of the stage
  shipped      the detection file and the simulation file that the pin ships for the
               checkpoint, by their hashes, with the cadence and the impairments of the second
  answer       the answer of the stage to a synthetic trace of the proposed cell at that
               cadence: a few intervals of a direct path and one target from the closed form of
               the pin, written by the trace writer of this step, members_trace.py, once as
               written and once under impair_csi with the values of the pin, and once without
               the network
  refusals     the same question for each cell of protocol W: the message with which the SDK's
               own command refuses its numerology

Nothing is decided here: the job of the step forms the record released-checkpoint/v1 from what
this file writes and holds the profile of the cell to it. Every command of the SDK runs on the
device that the request names.
"""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import members_trace  # noqa: E402
import to_trace  # noqa: E402
import vectors  # noqa: E402

SCHEMA = "released-checkpoint-preflight/v1"
SPEED_OF_LIGHT_M_S = 299792458.0


def plain(value):
    """A value of a checkpoint as JSON holds it: numbers, text and containers of them."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "item") and np.ndim(value) == 0:
        return value.item()
    return repr(value)


def read_weights(request):
    """The checkpoint on disk, fetched by the function of the pin where it is absent: what the source names and
    what the file is."""
    from aerial_isac.pipeline.neural_mti import weights

    path = Path(request["checkpoint"]["path"])
    fetched = False
    if not path.is_file():
        weights.download_weights(path)
        fetched = True
    digest = to_trace.sha256_file(path)
    return path, {"repository": weights.REPO, "revision": weights.REVISION, "file": weights.FILENAME,
                  "url": weights.url(), "sha256_named_by_the_pin": weights.SHA256, "sha256": digest,
                  "bytes": path.stat().st_size, "fetched_by_this_run": fetched, "function": "download_weights",
                  "source": {"file": "src/aerial_isac/pipeline/neural_mti/weights.py",
                             "sha256": to_trace.sha256_file(Path(weights.__file__).resolve())}}


def read_trained(path):
    """What the checkpoint holds of its trained chain, and what the pin derives of it."""
    from aerial_isac.pipeline.neural_mti.config import DSPConfig
    from aerial_isac.pipeline.neural_mti.inference import checkpoint_temporal, load_checkpoint
    from aerial_isac.pipeline.neural_mti.stage import GEOMETRY_KEYS, NeuralMtiStage
    from aerial_isac.sensing.geometry import range_mode_scale

    held = load_checkpoint(path)
    trained, train = plain(held["dsp_config"]), plain(held["train_config"])
    config = DSPConfig.from_dict(held["dsp_config"])
    axis = config.velocity_axis_mps
    scale = range_mode_scale(config.range_mode)
    tolerance = inspect.signature(NeuralMtiStage.check_axes).parameters["rtol"].default
    derived = {"pilots": int(config.n_sc), "map": [int(value) for value in config.rd_shape],
               "range_bin_m": float(config.delay_res_m), "velocity_bin_mps": float(abs(axis[1] - axis[0])),
               "path_span_m": float((config.n_range - 1) * config.delay_res_m / scale), "range_mode": config.range_mode,
               "wavelength_m": float(config.wavelength_m), "interval_s": float(config.window_span_s),
               "temporal": plain(checkpoint_temporal(held["train_config"])),
               "geometry_keys": {key: plain(held["dsp_config"].get(key)) for key in GEOMETRY_KEYS},
               "parameters": int(sum(int(np.prod(tuple(value.shape))) for value in held["model"].values())),
               "format": plain(held.get("format"))}
    return trained, {key: train[key] for key in sorted(train) if isinstance(train[key], (bool, int, float, str, type(None)))}, \
        derived, {"bin_relative": float(tolerance), "of": "NeuralMtiStage.check_axes of the pin"}


def read_shipped(request):
    root = Path(request["sdk_root"])
    detection, simulation = root / request["detection_file"], root / request["simulation_file"]
    shipped = json.loads(simulation.read_text(encoding="utf-8"))
    return {"path": request["detection_file"], "sha256": to_trace.sha256_file(detection),
            "content": json.loads(detection.read_text(encoding="utf-8"))}, \
        {"path": request["simulation_file"], "sha256": to_trace.sha256_file(simulation),
         "snapshot_interval_s": float(shipped["snapshot_interval_s"]), "impairments": shipped["impairments"],
         "content": shipped}


def synthetic_export(directory, resource, setting, cadence, period_ns):
    """A member of a few intervals at the cadence: a direct path and one target, from the closed form of the pin."""
    from aerial_isac.pipeline.channel_synth import Path as Scatterer
    from aerial_isac.pipeline.channel_synth import synth_channel

    _, tones = vectors.pilot(resource)
    interval, step = cadence["interval_occasions"], cadence["step_occasions"]
    occasions = members_trace.needed_occasions(setting["intervals"], interval, step)
    carrier = resource["carrier"]
    h = synth_channel(tones, occasions, resource["antennas"],
                      paths=[Scatterer(setting["direct_path_m"], 0.0, 1.0),
                             Scatterer(setting["target_path_m"], setting["target_rate_mps"], setting["target_amplitude"])],
                      carrier_hz=carrier["carrier_hz"], scs_hz=carrier["scs_hz"], slot_rate_hz=1e9 / period_ns,
                      amp_scale=1.0).astype(np.complex128)
    generator = np.random.default_rng(setting["seed"])
    h = h + setting["noise"] * (generator.standard_normal(h.shape) + 1j * generator.standard_normal(h.shape)) / np.sqrt(2.0)
    times = 1_000_000_000 + period_ns * np.arange(occasions)
    vectors.write_export(directory, resource, vectors.grid_of(resource, h), times, np.zeros(occasions), 1, occasions)
    return occasions


def ask(request, work, name, resource, period_ns, checkpoint, condition, network=True):
    """One run of the SDK's own command on a synthetic trace of a cell. Returns what it answered."""
    setting, cadence = request["synthetic"], dict(request["cadence"], intervals=request["synthetic"]["intervals"])
    directory = Path(work) / name
    occasions = synthetic_export(directory / "export", resource, setting, cadence, period_ns)
    ask_for = {"schema": members_trace.REQUEST_SCHEMA, "condition": condition, "cadence": cadence, "ue": request["ue"],
               "round_trip_records": 4}
    root = Path(request["sdk_root"])
    if condition == "rx_drift":
        simulation = root / request["simulation_file"]
        shipped = json.loads(simulation.read_text(encoding="utf-8"))
        ask_for["impairments"] = {"file": str(simulation), "sha256": to_trace.sha256_file(simulation),
                                  "expected": shipped["impairments"], "seed": setting["seed"]}
    made = {"cell": resource["cell"], "condition": condition, "network": network, "occasions": occasions,
            "carrier_hz": resource["carrier"]["carrier_hz"], "scs_hz": resource["carrier"]["scs_hz"],
            "slot_rate_hz": 1e9 / period_ns, "pilots": resource["srs"]["pilots"], "antennas": resource["antennas"]}
    try:
        report = members_trace.write(directory / "export", directory / "trace", ask_for)
    except to_trace.TraceError as error:
        return dict(made, status=None, stage=None, message=f"members_trace: {error}", trace=None)
    interval_s = cadence["step_occasions"] * period_ns / 1e9
    words = vectors.command_of(
        "detect-measured", "--capture", directory / "trace" / to_trace.TRACE_FILE, "--carrier-hz",
        repr(float(resource["carrier"]["carrier_hz"])), "--scs-hz", repr(float(resource["carrier"]["scs_hz"])), "-c",
        root / request["detection_file"], "--cpi-slots", cadence["interval_occasions"], "--snapshot-interval-s",
        repr(interval_s), "--no-plot", "--device", request["device"], "-o", directory / "out",
        *(["--neural-mti", checkpoint] if network else ["--no-neural-mti"]))
    status, last = vectors.run(words, directory / "detect.log")
    made.update(status=status, message=last, command=words,
                trace={"sha256": report["trace"]["sha256"], "records": report["records"],
                       "intervals": report["cadence"]["intervals_per_member"], "impairments": report["impairments"]})
    results = directory / "out" / "observations.json"
    if status != 0 or not results.is_file():
        return dict(made, stage=None)
    document = json.loads(results.read_text())
    snapshots = [snapshot for link in document["links"] for snapshot in link["snapshots"]]
    found = [item for snapshot in snapshots for item in snapshot["observations"]]
    resolution = (document["links"][0]["range_resolution_m"], document["links"][0]["velocity_resolution_mps"])
    nearest = min(found, key=lambda item: abs(item["range_m"] - setting["target_path_m"]) / resolution[0]
                  + abs(item["velocity_mps"] - setting["target_rate_mps"]) / resolution[1]) if found else None
    made.update(stage="ran" if (document.get("detection_config") or {}).get("neural_mti") is not None else "off",
                intervals=len(snapshots), records=[snapshot["records"] for snapshot in snapshots],
                observations=len(found), nearest=nearest, set={"path_m": setting["target_path_m"],
                                                               "rate_mps": setting["target_rate_mps"]},
                range_resolution_m=resolution[0], velocity_resolution_mps=resolution[1],
                corrections=document["links"][0]["source"]["corrections"],
                results_sha256=hashlib.sha256(results.read_bytes()).hexdigest())
    return made


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="a new directory for the synthetic traces")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="ascii"))
    import aerial_isac.sensing
    import torch

    args.work.mkdir(parents=True, exist_ok=True)
    made = {"schema": SCHEMA,
            "software": {"sdk": importlib.metadata.version("aerial-isac-sdk"), "numpy": np.__version__,
                         "torch": torch.__version__, "python": sys.version.split()[0], "device": request["device"],
                         "module": str(Path(aerial_isac.sensing.__file__).resolve()),
                         "imports_this_project": "ocudu_cuda_isac" in sys.modules}}
    try:
        path, made["weights"] = read_weights(request)
    except (FileNotFoundError, ValueError, OSError) as error:
        made["weights"] = None
        made["refused"] = f"the weights are not on this host and were not fetched: {error}"
        args.output.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="ascii", errors="backslashreplace")
        print(f"suppressor_preflight: {made['refused']}")
        return 1
    made["trained_chain"], made["train_config"], made["derived"], made["tolerance"] = read_trained(path)
    made["detection_file"], made["simulation_file"] = read_shipped(request)
    period_ns = int(request["cell"]["occasion_period_ns"])
    resource = request["cell"]["resource"]
    made["answer"] = {
        "as_written": ask(request, args.work, "answer-as-written", resource, period_ns, path, "as_estimated"),
        "rx_drift": ask(request, args.work, "answer-rx-drift", resource, period_ns, path, "rx_drift"),
        "without_the_network": ask(request, args.work, "answer-svd", resource, period_ns, path, "as_estimated", False)}
    made["refusals"] = {item["resource"]["cell"]: ask(request, args.work, f"refusal-{item['resource']['cell']}",
                                                      item["resource"], int(item["occasion_period_ns"]), path,
                                                      "as_estimated")
                        for item in request.get("other_cells", [])}
    args.output.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="ascii", errors="backslashreplace")
    print(f"suppressor_preflight: wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
