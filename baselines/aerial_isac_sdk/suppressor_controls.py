#!/usr/bin/env python3
"""Two controls of the learned suppressor of the pinned SDK (implementation index I-21).

    isac-sdk/bin/python baselines/aerial_isac_sdk/suppressor_controls.py --request FILE --output FILE
    isac-sdk/bin/python baselines/aerial_isac_sdk/suppressor_controls.py --mover WORK --request FILE --output FILE

This file runs in the environment isac-sdk and nowhere else. It imports the pinned NVIDIA Aerial
ISAC SDK, NumPy and the files of this directory that it builds on, the probe of I-20 among them,
and it never imports the package of this project.

The probe of I-20 showed why the released chain with the checkpoint reports nothing in the room:
with the stage on, the detector of the pin evaluates a band of path lengths under the detection
file that the pin ships, and the returns of the room lie outside it. That leaves two things
that no run has shown, and this file shows them.

  --mover   A mover from the closed form of the pin, at a speed that the release names for its
            training, placed inside the band that the detector evaluates and outside it, beside
            a member with no mover. The measured application reads the trace twice, with the
            checkpoint and with --no-neural-mti, under the observers of the probe of I-20. It
            says whether the chain with the released weights reports a target at all, and
            whether the band is what decides it.

  matched   The measured application on one trace of a job, with the stage on, under the same
            observers. Where the application hands a map to the network and takes one back,
            both maps are read by one detector: the CFAR of the shipped detection file with no
            window along range, so that every range cell of the cropped map is evaluated. The
            noise estimate is that of the pin's own cfar_stage. What is noted for an interval
            is the largest ratio of a cell to its noise estimate inside the search region, in
            dB, before the network and behind it. No threshold is applied here: a threshold is
            frozen on validation negatives by the tool of the step, and a decision is that
            ratio against it. The two maps are read by the same code with the same settings,
            which is what the pair of the released chain does not offer: there the arm with
            the stage evaluates 13 of 107 range bins and the arm without it every cell.

Nothing of the application is replaced but its pool of processes, as in the probe of I-20. The
detection that the application itself makes, with the shipped file, is observed as before and
changes nothing here. A control is a diagnostic or a stated comparison: no arm and no row of F15.
"""

import argparse
import dataclasses
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import map_probe as observer  # noqa: E402

SCHEMA = "suppressor-controls-run/v1"
MOVER_SCHEMA = "suppressor-controls-mover/v1"
REQUEST_SCHEMA = "suppressor-controls-request/v1"
REGIONS = ("whole", "outside_the_notch")
SPEC_FIELDS = ("guard_width_range_cells", "guard_extent_range_m", "training_extent_range_m")


def pair(values):
    return [float(value) for value in np.broadcast_to(np.asarray(values, dtype=float), (2,))]


def matched_cfar(cfar, spec):
    """The detector of the shipped file with no window along range: its Doppler window and everything else as the
    application resolved them for the stage, and a guard and a training extent of the declared size along range."""
    if sorted(spec) != sorted(SPEC_FIELDS):
        raise ValueError("the matched detector names " + ", ".join(SPEC_FIELDS))
    return dataclasses.replace(
        cfar, guard_width=[pair(cfar.guard_width)[0], float(spec["guard_width_range_cells"])],
        guard_extent=[pair(cfar.guard_extent)[0], float(spec["guard_extent_range_m"])],
        training_extent=[pair(cfar.training_extent)[0], float(spec["training_extent_range_m"])])


def by_hand(power, row, column, guard, training, wraps):
    """The cell-averaging estimate of one cell, formed again without the pin: the mean of the cells of the full
    window that are not in the guard window. None where the window leaves the map along an axis that does not wrap."""
    cells = []
    for d_row in range(-(guard[0] + training[0]), guard[0] + training[0] + 1):
        for d_column in range(-(guard[1] + training[1]), guard[1] + training[1] + 1):
            if abs(d_row) <= guard[0] and abs(d_column) <= guard[1]:
                continue
            at_row, at_column = row + d_row, column + d_column
            if wraps[0]:
                at_row %= power.shape[0]
            elif not 0 <= at_row < power.shape[0]:
                return None
            if wraps[1]:
                at_column %= power.shape[1]
            elif not 0 <= at_column < power.shape[1]:
                return None
            cells.append(power[at_row, at_column])
    return float(np.mean(cells)) if cells else None


def matched_of(before, behind, cfar, named, outside, region, spec):
    """One interval as the matched detector reads it: the largest ratio of a cell to its noise estimate in each
    region, before the network and behind it, with the cell that holds it.

    before and behind are the two maps on the same cells, [Doppler, range]. region names path
    lengths and range rates on the axes of the SDK; outside marks the rows that lie outside the
    zero-Doppler notch of the stage.
    """
    from aerial_isac.pipeline import detection

    held = matched_cfar(cfar, spec)
    bins = named["axis_bins"]
    spacing = detection.axis_bin_spacing(bins)
    rate, path = np.asarray(bins[0], dtype=float), np.asarray(bins[1], dtype=float)
    rows = np.abs(rate) <= float(region["range_rate_mps"])
    columns = (path >= float(region["path_m"][0])) & (path <= float(region["path_m"][1]))
    chosen = {"whole": rows, "outside_the_notch": rows & outside}
    made = {"regions": {name: {"cells": int(mask.sum()) * int(columns.sum())} for name, mask in chosen.items()}}
    for label, power in (("before", before), ("behind", behind)):
        stage = detection.cfar_stage(power, held, axis_oversampling=named["axis_oversampling"], axis_bin_spacing=spacing,
                                     n_integrated=named["n_integrated"])
        noise = observer.as_array(stage.noise)
        guard = [int(value) for value in np.asarray(stage.guard_cells).tolist()]
        training = [int(value) for value in np.asarray(stage.training_cells).tolist()]
        wraps = [bool(item) for item in np.broadcast_to(np.asarray(held.wrap, dtype=bool), (2,))]
        usable = (noise > 0) & np.isfinite(power)
        ratio = np.where(usable, power / np.where(noise > 0, noise, 1.0), -np.inf)
        made.setdefault("window", {"guard_bins": guard, "training_bins": training, "wrap": wraps,
                                   "method": str(getattr(held, "method", "")),
                                   "training_cells": int((2 * (guard[0] + training[0]) + 1) * (2 * (guard[1] + training[1]) + 1)
                                                         - (2 * guard[0] + 1) * (2 * guard[1] + 1)),
                                   "evaluated_cells_share": float((noise > 0).mean())})
        for name, mask in chosen.items():
            part = ratio[np.ix_(mask, columns)]
            entry = made["regions"][name]
            entry[f"{label}_evaluated"] = int(usable[np.ix_(mask, columns)].sum())
            if not np.isfinite(part).any():
                entry[f"{label}_db"], entry[f"{label}_cell"] = None, None
                continue
            row_in, column_in = (int(index) for index in np.unravel_index(int(np.argmax(part)), part.shape))
            row, column = int(np.flatnonzero(mask)[row_in]), int(np.flatnonzero(columns)[column_in])
            entry[f"{label}_db"] = float(10.0 * np.log10(part[row_in, column_in]))
            entry[f"{label}_cell"] = {"doppler_bin": row, "range_bin": column, "range_rate_mps": float(rate[row]),
                                      "path_m": float(path[column])}
            if name == REGIONS[0]:
                # The estimate of the pin at that cell against the same estimate formed by hand, where the detector
                # averages its cells: the matched detector is what its declaration says it is.
                mine = by_hand(power, row, column, guard, training, wraps) if made["window"]["method"] == "ca" else None
                entry[f"{label}_by_hand_relative"] = None if mine is None or mine <= 0 else \
                    float(abs(mine - noise[row, column]) / mine)
    return made


def probe(argv, region=None, matched=None):
    """The measured application of the pin on one command line, under the observers of the probe of I-20, with the
    two maps of an interval read by the matched detector where one is declared. Returns the record of the run."""
    from aerial_isac.pipeline import measured_cpi
    from aerial_isac.pipeline import run_measured_detection as application

    notes, faults, maps = [], [], {}
    kept = (measured_cpi.neural_mti_map, measured_cpi.detect_in_window, application.map_snapshots)

    def seen_map(stage, power, axis_bins, **named):
        out, bins = kept[0](stage, power, axis_bins, **named)
        try:
            key = (str(named.get("link_id")), float(named.get("time_s")))
            before, range_bins = observer.as_array(power), np.asarray(axis_bins[1], dtype=float)
            # The crop of the function, formed again, as the probe of I-20 forms it.
            first = int(np.searchsorted(range_bins, -0.5 * abs(range_bins[1] - range_bins[0])))
            maps[key] = (observer.note_of(stage, power, axis_bins, out, bins, named, region),
                         before[:, first:first + observer.as_array(out).shape[1]])
        except Exception as error:  # noqa: BLE001 - an observer never stops the application that it observes
            faults.append(f"neural_mti_map: {type(error).__name__}: {error}")
        return out, bins

    def seen_window(power, cfar, **named):
        out = kept[1](power, cfar, **named)
        try:
            link, time_s = str(named.get("link_id")), float(named.get("time"))
            note, before = maps.pop((link, time_s), (None, None))
            note = note or {"link": link, "time_s": time_s, "stage": "off", "before": None, "after": None,
                            "strongest_cell": None}
            if getattr(out, "shape", None) == ():
                found, n_found = out.item()
                note["observations"] = {"whole_map": int(n_found), "in_window": int(len(found.observations))}
                note["detector"] = observer.detector_of(power, cfar, named)
                if matched is not None and before is not None:
                    doppler = np.asarray(named["axis_bins"][0], dtype=float)
                    outside = np.abs(doppler) > float(named["axis_resolution"][0])
                    note["matched"] = matched_of(before, observer.as_array(power), cfar, named, outside, region, matched)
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
            "links": len(order), "observer_faults": faults[:8], "replaced": observer.REPLACED,
            "observed": list(observer.OBSERVED)}


def run(request):
    """One trace of a job under the observers, as a request names it."""
    if request.get("schema") != REQUEST_SCHEMA or not isinstance(request.get("argv"), list):
        raise ValueError(f"the request is no {REQUEST_SCHEMA} object with the command line of the measured application")
    made = probe(request["argv"], request.get("region"), request.get("matched"))
    document, held = observer.results_of(request["argv"])
    made.update(schema=SCHEMA, name=request.get("name"), results=held, software=observer.software(),
                matched_detector=request.get("matched"),
                stage_named_by_the_results=None if document is None
                else (document.get("detection_config") or {}).get("neural_mti") is not None)
    return made


def mover(request, work):
    """The control of a mover: a trace of members from the closed form of the pin, read with the checkpoint and
    without the stage.

    request["links"]["movers"] names a member each: its direct path, and the path, the range
    rate and the amplitude of its mover, or an amplitude of zero for none. request["arms"] names
    the flags of each arm. With stand_in a network of the SDK's own class at the weights of its
    initialization takes the place of the checkpoint: the unit vector of the step, and no
    statement about the release.
    """
    import members_trace
    import suppressor_vectors as made_by
    import to_trace

    setting, resource = request["links"], request["links"]["resource"]
    period_ns, generator = setting["occasion_period_ns"], np.random.default_rng(int(request.get("seed", 20261218)))
    occasions = members_trace.needed_occasions(setting["intervals"], setting["interval_occasions"], setting["step_occasions"])
    parts = [made_by.member_channel(resource, occasions, period_ns, item, setting["noise"], generator)
             for item in setting["movers"]]
    directory = Path(work) / "mover"
    network = None
    if request.get("stand_in"):
        network = made_by.stand_in_checkpoint(Path(work) / "stand-in.pt", resource, 1e9 / period_ns,
                                              setting["interval_occasions"])
    made_by.export_of(directory / "export", resource, parts, period_ns, setting["member_period_ns"])
    report = members_trace.write(directory / "export", directory / "trace",
                                 made_by.request_of(setting, "as_estimated", setting["intervals"]))
    trace = directory / "trace" / to_trace.TRACE_FILE
    made = {"schema": MOVER_SCHEMA, "software": observer.software(), "stand_in": network, "links": report["links"],
            "intervals": setting["intervals"], "movers": setting["movers"], "runs": {}}
    for arm in request["arms"]:
        flags = [network["path"] if network and word == "{checkpoint}" else word for word in arm["flags"]]
        argv = ["--capture", trace, "--carrier-hz", repr(float(resource["carrier"]["carrier_hz"])), "--scs-hz",
                repr(float(resource["carrier"]["scs_hz"])), "-c", Path(request["sdk_root"]) / request["detection_file"],
                "--cpi-slots", setting["interval_occasions"], "--snapshot-interval-s",
                repr(setting["step_occasions"] * period_ns / 1e9), "--no-plot", "--device", request.get("device", "cpu"),
                "-o", directory / f"run-{arm['name']}", *flags]
        if setting.get("pfa") is not None:
            argv += ["--pfa", setting["pfa"]]
        found = run({"schema": REQUEST_SCHEMA, "name": arm["name"], "argv": argv, "region": request.get("region"),
                     "matched": request.get("matched")})
        made["runs"][arm["name"]] = found
    return made


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mover", type=Path, help="a directory for the trace of the control of a mover")
    args = parser.parse_args(argv)
    request = json.loads(args.request.read_text(encoding="ascii"))
    if args.mover is not None:
        args.mover.mkdir(parents=True, exist_ok=True)
        made = mover(request, args.mover)
        status = 0 if all(found["status"] == 0 for found in made["runs"].values()) else 1
    else:
        made = run(request)
        status = 0 if made["status"] == 0 else 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(made, indent=1, sort_keys=True) + "\n", encoding="ascii", errors="backslashreplace")
    print(f"suppressor_controls: wrote {args.output}")
    return status


if __name__ == "__main__":
    sys.exit(main())
