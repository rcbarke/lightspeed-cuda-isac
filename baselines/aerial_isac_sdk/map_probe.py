#!/usr/bin/env python3
"""The probe of the map behind the learned suppressor of the pinned SDK (implementation index I-20).

    isac-sdk/bin/python baselines/aerial_isac_sdk/map_probe.py --request FILE --output FILE
    isac-sdk/bin/python baselines/aerial_isac_sdk/map_probe.py --vector WORK --request FILE --output FILE

This file runs in the environment isac-sdk and nowhere else. It imports the pinned NVIDIA Aerial
ISAC SDK, NumPy and the files of this directory that it builds on, and it never imports the
package of this project.

The rows of I-19 state that the released detection chain with checkpoint v0.1.0 reports no
observation, and that no run looked at the map behind the network: a map of values that are no
numbers, a blank map and a level under the threshold would each give those counts. This file
looks. It runs the measured application of the pin, aerial_isac.pipeline.run_measured_detection,
by its own main() and with the command line of an arm, in this one process, and observes two
functions of the pin where the application calls them:

  neural_mti_map     the step of the detection chain that hands the combined power map of an
                     interval to the stage of the checkpoint and takes the filtered map back.
                     The observer calls the function as it is, returns what it returned, and
                     notes of the map before and behind the network: the cells that are no
                     numbers, the median and the peak, the peak over the median, the strongest
                     cell outside the zero-Doppler notch of the stage, and what the network
                     left of that cell
  detect_in_window   the detection of one interval on the map that the chain hands to the
                     detector. The observer notes how many observations the detector found over
                     the whole map and inside the reported window, and asks the pin's own
                     cfar_stage, which the pin exposes so that the stage can be inspected, for
                     the same map: the guard and the training window in bins, whether an axis
                     wraps, which cells the detector evaluates at all, and whether the strongest
                     cell of the map is one of them

Read at the pin for the second observer (aerial_isac.sensing.peak.ca_cfar and
aerial_isac.pipeline.detection.neural_mti_cfar, v1.1.0): with the stage on, the range axis of
the map is a crop of the span of the checkpoint and the detector does not wrap over its edges,
and a cell within the guard and the training window of an edge that does not wrap is left
unevaluated, with no detection and a noise estimate of zero. Which path lengths that leaves
to a detector under the detection file of the pin is a number of a run, and the probe states it.

One thing of the application is replaced, and it is no step of its chain: the pool of processes
on which it runs the intervals of a capture. The application spawns its workers, which would
import the pin afresh and without an observer, so the probe hands each UE of the capture to the
same task function in a loop of this process, one UE a task, as the application itself does
where the stage is on. The results document of a probe is the one that the application wrote,
and the vector of this file holds it to the results of the SDK's own command on the same trace.

A probe is a diagnostic: no arm, no row and no result. With --vector it writes a synthetic
trace of two members by the writer of this directory, with a stand-in network of the SDK's own
class, and probes that: the unit vector of tests/unit/test_ws_addendum_sdk.py.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

SCHEMA = "suppressor-map-probe-run/v1"
REQUEST_SCHEMA = "suppressor-map-probe-request/v1"
REPLACED = ("the pool of processes of the measured application, by a loop in this process that hands each UE of the "
            "capture to the application's own task function")
OBSERVED = ("aerial_isac.pipeline.measured_cpi.neural_mti_map", "aerial_isac.pipeline.measured_cpi.detect_in_window")
# How far two values of an observation may lie apart where a probe and the SDK's own command decided alike: the
# application runs its intervals in worker processes of one BLAS thread, and the probe in this process.
SAME_RELATIVE = 1e-4


def as_array(value):
    """A map of the pin as a NumPy array of double precision, from a tensor on any device or from an array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def ratio_db(top, bottom):
    """Ten times the decimal logarithm of a ratio of two powers, or None where it has none."""
    if top is None or bottom is None or not np.isfinite(top) or not np.isfinite(bottom) or top <= 0 or bottom <= 0:
        return None
    return float(10.0 * np.log10(top / bottom))


def facts_of(power, outside):
    """What is said of one power map [Doppler, range]: its cells that are no numbers, its median, its peak and the
    median of the rows outside the zero-Doppler notch, which is the floor that the stage refers a map to."""
    finite = np.isfinite(power)
    held = power[finite]
    rows = power[outside]
    floor = rows[np.isfinite(rows)]
    median = float(np.median(held)) if held.size else None
    peak = float(held.max()) if held.size else None
    return {"cells": int(power.size), "not_numbers": int(power.size - int(finite.sum())),
            "zero": int((power == 0).sum()), "median": median, "peak": peak,
            "peak_over_median_db": ratio_db(peak, median),
            "floor": float(np.median(floor)) if floor.size else None}


def region_of(before, after, bins, outside, region, floors):
    """The strongest cell of a region of the map over the floor, before the network and behind it, in dB.

    region names path lengths and range rates on the axes of the SDK. The rows of the
    zero-Doppler notch of the stage are left out. It asks for no detector and no threshold: two
    such numbers, of a member with a target and of its member without one, say what the network
    leaves of a mover against what it leaves of the residue of the room.
    """
    if not region:
        return None
    rate, path = np.asarray(bins[0], dtype=float), np.asarray(bins[1], dtype=float)
    rows = outside & (np.abs(rate) <= float(region["range_rate_mps"]))
    columns = (path >= float(region["path_m"][0])) & (path <= float(region["path_m"][1]))
    if not rows.any() or not columns.any():
        return None
    made = {"cells": int(rows.sum()) * int(columns.sum())}
    for name, held, floor in (("before", before, floors[0]), ("after", after, floors[1])):
        part = held[np.ix_(rows, columns)]
        part = part[np.isfinite(part)]
        made[f"{name}_peak_over_floor_db"] = ratio_db(float(part.max()), floor) if part.size else None
    return made


def note_of(stage, power, axis_bins, out, bins, named, region=None):
    """One interval as the observer of neural_mti_map notes it: the map before the network and behind it."""
    before, after = as_array(power), as_array(out)
    range_bins = np.asarray(axis_bins[1], dtype=float)
    # The span that the network sees starts at path length zero: the crop of the function, formed again.
    first = int(np.searchsorted(range_bins, -0.5 * abs(range_bins[1] - range_bins[0])))
    before = before[:, first:first + after.shape[1]]
    velocity = np.abs(np.asarray(stage.cfg.velocity_axis_mps, dtype=float))
    outside = velocity > float(stage.cfg.velocity_res_mps)
    one, two = facts_of(before, outside), facts_of(after, outside)
    known = np.isfinite(before) & np.isfinite(after)
    masked = np.where(outside[:, None] & np.isfinite(before), before, -np.inf)
    cell = None
    if np.isfinite(masked).any():
        row, column = (int(index) for index in np.unravel_index(int(np.argmax(masked)), masked.shape))
        cell = {"doppler_bin": row, "range_bin": column, "range_rate_mps": float(np.asarray(bins[0], dtype=float)[row]),
                "path_m": float(np.asarray(bins[1], dtype=float)[column]),
                "before_over_floor_db": ratio_db(float(before[row, column]), one["floor"]),
                "after_over_floor_db": ratio_db(float(after[row, column]) if np.isfinite(after[row, column]) else None,
                                                two["floor"]),
                "attenuation_db": ratio_db(float(after[row, column]) if np.isfinite(after[row, column]) else None,
                                           float(before[row, column]))}
    return {"link": str(named.get("link_id")), "time_s": float(named.get("time_s")), "stage": "ran",
            "map": [int(value) for value in after.shape], "before": one, "after": two, "strongest_cell": cell,
            "lowered_by_3_db_share": float((after[known] < 0.5 * before[known]).mean()) if known.any() else None,
            "raised_cells": int((after[known] > before[known] * (1.0 + 1e-6)).sum()) if known.any() else None,
            "region": region_of(before, after, bins, outside, region, (one["floor"], two["floor"])),
            "span_m": float(stage.span_m)}


def detector_of(power, cfar, named):
    """What the detector of the pin does with one map: its window in bins, the cells that it evaluates and the
    strongest cell outside zero Doppler, by the pin's own cfar_stage on the same map and settings."""
    from aerial_isac.pipeline import detection

    bins = named["axis_bins"]
    spacing = detection.axis_bin_spacing(bins)
    stage = detection.cfar_stage(power, cfar, axis_oversampling=named["axis_oversampling"], axis_bin_spacing=spacing,
                                 n_integrated=named["n_integrated"])
    held, noise, threshold = as_array(power), as_array(stage.noise), as_array(stage.threshold)
    flagged = as_array(stage.detections) > 0
    evaluated = noise > 0
    columns = np.flatnonzero(evaluated.any(axis=0))
    doppler, path = np.asarray(bins[0], dtype=float), np.asarray(bins[1], dtype=float)
    finite = held[np.isfinite(held)]
    median = float(np.median(finite)) if finite.size else None
    outside = np.abs(doppler) > float(named["axis_resolution"][0])
    masked = np.where(outside[:, None] & np.isfinite(held), held, -np.inf)
    cell = None
    if np.isfinite(masked).any():
        row, column = (int(index) for index in np.unravel_index(int(np.argmax(masked)), masked.shape))
        cell = {"doppler_bin": row, "range_bin": column, "range_rate_mps": float(doppler[row]),
                "path_m": float(path[column]), "evaluated": bool(evaluated[row, column]),
                "flagged": bool(flagged[row, column]), "over_median_db": ratio_db(float(held[row, column]), median),
                "over_threshold_db": ratio_db(float(held[row, column]), float(threshold[row, column]))
                if evaluated[row, column] else None}
    return {"wrap": [bool(item) for item in np.broadcast_to(np.asarray(cfar.wrap, dtype=bool), (2,))],
            "pfa": float(cfar.pfa), "n_integrated": int(named["n_integrated"]), "map": [int(v) for v in held.shape],
            "guard_bins": [int(v) for v in np.asarray(stage.guard_cells).tolist()],
            "training_bins": [int(v) for v in np.asarray(stage.training_cells).tolist()],
            "bin_m": float(spacing[1]), "map_path_m": [float(path[0]), float(path[-1])],
            "evaluated_cells_share": float(evaluated.mean()),
            "evaluated_range_bins": [int(columns[0]), int(columns[-1])] if columns.size else None,
            "evaluated_path_m": [float(path[columns[0]]), float(path[columns[-1]])] if columns.size else None,
            "flagged_cells": int(flagged.sum()), "threshold_factor_db": ratio_db(float(stage.threshold_factor), 1.0),
            "reported_window_m": [float(v) for v in named["range_window_m"]], "strongest_cell": cell}


def probe(argv, region=None):
    """The measured application of the pin on one command line, observed. Returns the record of the run."""
    from aerial_isac.pipeline import measured_cpi
    from aerial_isac.pipeline import run_measured_detection as application

    notes, faults, maps = [], [], {}
    kept = (measured_cpi.neural_mti_map, measured_cpi.detect_in_window, application.map_snapshots)

    def seen_map(stage, power, axis_bins, **named):
        out, bins = kept[0](stage, power, axis_bins, **named)
        try:
            maps[(str(named.get("link_id")), float(named.get("time_s")))] = note_of(stage, power, axis_bins, out, bins,
                                                                                    named, region)
        except Exception as error:  # noqa: BLE001 - an observer never stops the application that it observes
            faults.append(f"neural_mti_map: {type(error).__name__}: {error}")
        return out, bins

    def seen_window(power, cfar, **named):
        out = kept[1](power, cfar, **named)
        try:
            link, time_s = str(named.get("link_id")), float(named.get("time"))
            note = maps.pop((link, time_s), None) or {"link": link, "time_s": time_s, "stage": "off", "before": None,
                                                      "after": None, "strongest_cell": None}
            if getattr(out, "shape", None) == ():
                found, n_found = out.item()
                note["observations"] = {"whole_map": int(n_found), "in_window": int(len(found.observations))}
                note["detector"] = detector_of(power, cfar, named)
            notes.append(note)
        except Exception as error:  # noqa: BLE001
            faults.append(f"detect_in_window: {type(error).__name__}: {error}")
        return out

    def in_process(jobs, task, workers, *, tally=None, tally_label="", whole_jobs=False, **kwargs):
        return [task(job, job.windows, **kwargs) for job in jobs]

    measured_cpi.neural_mti_map, measured_cpi.detect_in_window, application.map_snapshots = seen_map, seen_window, in_process
    status, message = None, None
    try:
        status = int(application.main([str(word) for word in argv]))
    except SystemExit as stop:
        status = stop.code if isinstance(stop.code, int) else 1
        message = None if isinstance(stop.code, int) else str(stop.code)
    except (ValueError, OSError, RuntimeError) as error:
        status, message = 1, f"{type(error).__name__}: {error}"
    finally:
        measured_cpi.neural_mti_map, measured_cpi.detect_in_window, application.map_snapshots = kept
    order = {}
    for note in notes:
        note["imsi"] = note["link"].split("->")[0]
        note["order"] = order.get(note["link"], 0)
        order[note["link"]] = note["order"] + 1
    return {"status": status, "message": message, "argv": [str(word) for word in argv], "intervals": notes,
            "links": len(order), "observer_faults": faults[:8], "replaced": REPLACED, "observed": list(OBSERVED)}


def alike(mine, theirs):
    """Did a probe and the SDK's own command decide alike on one UE: the same intervals, the same count of
    observations in each, and every value of an observation within SAME_RELATIVE."""
    if mine is None or theirs is None or len(mine) != len(theirs):
        return False
    for (records, found), (other_records, other_found) in zip(mine, theirs):
        if list(records) != list(other_records) or len(found) != len(other_found):
            return False
        for one, two in zip(found, other_found):
            if any(abs(a - b) > SAME_RELATIVE * max(abs(a), abs(b), 1e-12) for a, b in zip(one, two)):
                return False
    return True


def results_of(argv):
    """The results document that the application wrote for a command line, with its hash, or None."""
    words = [str(word) for word in argv]
    out = Path(words[words.index("-o") + 1]) if "-o" in words else None
    path = None if out is None else out / "observations.json"
    if path is None or not path.is_file():
        return None, None
    return json.loads(path.read_text()), {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def software():
    import aerial_isac.sensing
    import torch

    return {"sdk": importlib.metadata.version("aerial-isac-sdk"), "numpy": np.__version__, "torch": torch.__version__,
            "python": sys.version.split()[0], "module": str(Path(aerial_isac.sensing.__file__).resolve()),
            "imports_this_project": "ocudu_cuda_isac" in sys.modules}


def run(request):
    """One probe of one capture, as a request names it."""
    if request.get("schema") != REQUEST_SCHEMA or not isinstance(request.get("argv"), list):
        raise ValueError(f"the request is no {REQUEST_SCHEMA} object with the command line of the measured application")
    made = probe(request["argv"], request.get("region"))
    document, held = results_of(request["argv"])
    made.update(schema=SCHEMA, name=request.get("name"), results=held, software=software(),
                stage_named_by_the_results=None if document is None
                else (document.get("detection_config") or {}).get("neural_mti") is not None,
                observations_of_the_results=None if document is None else sum(
                    len(snapshot["observations"]) for link in document["links"] for snapshot in link["snapshots"]))
    return made


def vector(request, work):
    """The unit vector: a trace of two members with a stand-in network, probed, beside the SDK's own command.

    The first member holds a direct path and a mover, the second a direct path alone. The probe
    and the command of the SDK read the same trace with the same flags, and what each decided
    for each interval of each member is laid side by side: an observer that changed a decision
    would show here.
    """
    import members_trace
    import suppressor_vectors as made_by
    import to_trace

    setting, resource = request["links"], request["links"]["resource"]
    period_ns, generator = setting["occasion_period_ns"], np.random.default_rng(20261218)
    occasions = members_trace.needed_occasions(setting["intervals"], setting["interval_occasions"], setting["step_occasions"])
    parts = [made_by.member_channel(resource, occasions, period_ns, mover, setting["noise"], generator)
             for mover in setting["movers"]]
    directory = Path(work) / "probe"
    network = made_by.stand_in_checkpoint(Path(work) / "stand-in.pt", resource, 1e9 / period_ns,
                                          setting["interval_occasions"])
    made_by.export_of(directory / "export", resource, parts, period_ns, setting["member_period_ns"])
    report = members_trace.write(directory / "export", directory / "trace",
                                 made_by.request_of(setting, "as_estimated", setting["intervals"]))
    trace = directory / "trace" / to_trace.TRACE_FILE
    made = {"schema": "suppressor-map-probe-vector/v1", "software": software(), "network": network,
            "links": report["links"], "intervals": setting["intervals"], "runs": {}}
    for name, flags in (("stand_in", ["--neural-mti", network["path"]]), ("svd", ["--no-neural-mti"])):
        argv = ["--capture", trace, "--carrier-hz", repr(float(resource["carrier"]["carrier_hz"])), "--scs-hz",
                repr(float(resource["carrier"]["scs_hz"])), "-c", Path(request["sdk_root"]) / request["detection_file"],
                "--cpi-slots", setting["interval_occasions"], "--snapshot-interval-s",
                repr(setting["step_occasions"] * period_ns / 1e9), "--no-plot", "--pfa", setting["pfa"], "--device", "cpu",
                "-o", directory / f"probe-{name}", *flags]
        probed = run({"schema": REQUEST_SCHEMA, "name": name, "argv": argv, "region": request.get("region")})
        document, _ = results_of(argv)
        own = made_by.detect(request, setting, trace, directory / f"command-{name}", directory / f"command-{name}.log", flags)
        same = []
        for link in report["links"]:
            mine = None if document is None else made_by.observations_of(document, link["imsi"])
            theirs = None if own["status"] != 0 else made_by.observations_of(own["results"], link["imsi"])
            same.append({"imsi": link["imsi"], "same": alike(mine, theirs),
                         "intervals": None if mine is None else len(mine)})
        made["runs"][name] = {"probe": probed, "command_status": own["status"], "command_last_line": own["last_line"],
                              "same_as_the_command": same}
    return made


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vector", type=Path, help="a directory for the fixtures of the unit vector")
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="ascii"))
    if args.vector is not None:
        args.vector.mkdir(parents=True, exist_ok=True)
        made = vector(request, args.vector)
    else:
        made = run(request)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="ascii", errors="backslashreplace")
    print(f"map_probe: wrote {args.output}")
    return 0 if args.vector is not None or made["status"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
