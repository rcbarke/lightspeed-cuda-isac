"""Doubles for the unit gate of implementation index I-08.5 (the half step behind I-08, selector srs_sdk_baseline).

The doubles of I-08, tests/unit/srs_baseline_double.py, stand in for the kept job of I-07, for
the pin with its export and its environment, and for the programs of isac-sdk. This module
keeps all three and replaces one answer of the third: what `aerial-isac detect-measured` and
`detect-realtime` write. The double of I-08 decides on intervals that are a whole member and
refuses any other in the words of the SDK. A sweep asks for shorter intervals, so this double
answers as the pinned SDK answered a first run on a development host on 2026-12-11:

  the configuration      what --print-config prints: the whole effective configuration, block
                         for block as the SDK printed it for its shipped detection file, with
                         the values of the stand-in of that file and the value of --pfa
  the windows            intervals of --cpi-slots records every --snapshot-interval-s on the
                         clock of the trace: the windows of a member one after the other, none
                         across two members and none skipped
  the refusal            where the cyclic CFAR window that the configuration gives is longer
                         than the Doppler axis, status 1 and the last line of the SDK, word for
                         word: at 4 and at 8 records of the shipped file
  the results document   the fields of aerial-isac-detection-results/4 as that run wrote them:
                         the corrections of the link, timing_advance and phase, its resolution,
                         the CFAR window in cells, and the records of every interval

The detection of the double is no detection of the SDK, as in I-08: one number for each window,
the power that the window mean leaves on the comb over the power it removes, and one
observation inside the search region where that number exceeds a level that falls as cfar.pfa
rises. What the real SDK does with a trace is the business of tests/unit/test_srs_sweep_sdk.py
and of the quick check on the host.

OBSERVE and SKIP are those of the double of I-08. A key is a member number, which names every
window of that member, or (member, window). ACCEPT names intervals that this double decides
on although the configuration refuses them, and CORRECTIONS what a results document names.

FAIL names runs that fail without an answer of the SDK: {records of an interval: how many
runs of that length fail}. Such a run ends with status 1 and the last line DEVICE_ERROR, the
one line that the first job of the step showed on the Spark on 2026-12-11, where the run of
an interval of 16 records failed on the device and was recorded as a blocked cell. A run
that fails so is no answer of the SDK, and the job stops on it (rule 33 of the testing page).
"""

import copy
import json
import math
from pathlib import Path

import numpy as np

from ocudu_cuda_isac.evaluation import srs_baseline as sb
from ocudu_cuda_isac.evaluation import srs_sweep as sw

import srs_baseline_double as double

ROOT = Path(__file__).resolve().parents[2]
# The effective configuration that the pinned SDK printed for its shipped detection file, block for block.
CONFIGURATION = {
    "preprocessing": {"oversampling_delay": 1.2, "oversampling_doppler": 1.2, "fft_size_power_of_two": True,
                      "clutter": "none", "svd_n_clutter": 1, "clutter_band_hz": 0.0, "static_spatial_null_rank": 0,
                      "svd_fallback": False, "slow_time_window": "blackman", "range_window": "hann"},
    "cfar": {"guard_width": [3.0, 2.0], "guard_extent": [0.77, 0.0], "training_extent": [3.1, 48.9], "method": "ca",
             "os_rank": 0.75, "pfa": 1e-12, "wrap": [True, True], "grouping": "local_maximum",
             "grouping_extent": [0.39, 4.8], "sub_bin_refinement": True},
    "plot": {"enabled": False, "name_template": "observations_{name}.png", "power_reference": None,
             "max_velocity_plot": 100.0, "min_range_plot": -50.0, "max_range_plot": 300.0, "db_floor": -25.0,
             "db_ceil": 0.0},
    "output": {"dir": ".", "results_name": "observations.json"}, "neural_mti": None}
# The last line of a run of the pinned SDK whose CFAR window is longer than its Doppler axis, word for word.
REFUSAL = ("ValueError: wrapped axis 0 has length {length}, but the training window needs at least {needs} samples "
           "(2 * (guard_cells + training_cells) + 1); the cyclic window would overlap itself and the effective Pfa would "
           "not match the requested one")
# What the results document of that run names under links[].source.corrections.
CORRECTIONS = {"timing_advance": {"mode": "per_slot", "max_abs_us": 10.0},
               "phase": {"mode": "band_xcorr_common", "zero_doppler_anchor": True, "gamma_gate": False,
                         "coherence_threshold": 0.8}}
# The last line of a run that failed on the device, as the Spark showed it. What stood above it is not
# known to this double, and it invents none of it.
DEVICE_ERROR = "For more detailed error information, run with CUDA_LOG_FILE=stderr"
ACCEPT, FAIL = set(), {}
OBSERVE, SKIP, LAUNCHED = double.OBSERVE, double.SKIP, double.LAUNCHED
OBSERVATION = {"range_m": 15.0, "velocity_mps": -2.0, "range_std_m": 0.2, "velocity_std_mps": 0.01,
               "spatial_freq_v": None, "spatial_freq_h": None}


def configuration_of(option):
    """The effective configuration of a command line: that of the pin with the stand-in of its shipped file and --pfa."""
    shipped = json.loads(Path(option["--config"]).read_text(encoding="ascii"))
    made = copy.deepcopy(CONFIGURATION)
    made["cfar"].update(shipped["cfar"])
    if "--pfa" in option:
        made["cfar"]["pfa"] = float(option["--pfa"])
    made["output"]["dir"] = str(option.get("--out-dir", "."))
    return made


def _named(table, member, window):
    return table.get((member, window), table.get(member)) if isinstance(table, dict) else None


def run_detect(words, realtime=False):
    """What a command of the SDK answers: (status, what it printed)."""
    option = double._option(words)
    report, export, source = double._trace_of(option["--capture"])
    config = configuration_of(option)
    if "--print-config" in option:
        return 0, json.dumps(config, indent=2)
    occasions, slots = export["interval"]["occasions"], int(option.get("--cpi-slots", 128))
    if FAIL.get(slots, 0) > 0:
        FAIL[slots] -= 1
        return 1, "Traceback (most recent call last):\n  raise self._exception\n" + DEVICE_ERROR
    period_s = export["interval"]["occasion_period_ns"] * 1e-9
    carrier_hz = float(option["--carrier-hz"])
    if slots > occasions or occasions % slots:
        return 1, (f"{report['members']} snapshots skipped for crossing a scheduling gap or a dropped record\n"
                   f"no uniformly sampled CPI of {slots} slots in the selection")
    window = sw.doppler_window(config, slots, period_s, carrier_hz)
    if not window["accepted"] and slots not in ACCEPT:
        return 1, ("Traceback (most recent call last):\n  raise self._exception\n"
                   + REFUSAL.format(length=window["doppler_fft"], needs=window["needs"]))
    shape = export["grid"]["shape"]
    grid = np.memmap(source / "o1.c64", dtype="<c8", mode="r", shape=tuple(shape))
    comb = export["srs"]["first_subcarrier"] + export["srs"]["comb_size"] * np.arange(export["srs"]["pilots"])
    pfa = float(config["cfar"]["pfa"])
    level = 0.02 * -math.log10(pfa)
    wavelength = sb.SPEED_OF_LIGHT_M_S / carrier_hz
    snapshots = []
    for member in range(report["members"]):
        for number in range(occasions // slots):
            if member in SKIP or (member, number) in SKIP:
                continue
            first = member * occasions + number * slots
            strength = double._statistic(grid[first:first + slots], comb)
            found = _named(OBSERVE, member, number)
            if found is None:
                found = [dict(OBSERVATION, power=strength, snr=strength / 0.02)] if strength > level else []
            snapshots.append({"time": 1.0 + first * period_s, "records": [first, first + slots],
                              "time_s": first * period_s, "los_range_m": 12.0, "n_ports": 1,
                              "detector_info": {"n_detection_cells": 3 * len(found), "n_groups": len(found)},
                              "observations": copy.deepcopy(found)})
    # The resolution that the SDK states grows as the interval shrinks: 1.026 m/s at 32 records and 2.120 at 16.
    rate = {32: 1.0257455215517857, 16: 2.11990391288726}.get(slots, 1.0257455215517857 * 32.0 / slots)
    length = 28.32209931075302 if export["srs"]["pilots"] < 1000 else 4.983653617229259
    results = {"schema": sb.SDK_RESULTS_SCHEMA, "detection_config": config, "links": [{
        "link_id": f"{export['ue']['imsi']}->RU",
        "source": {"kind": "measured_capture", "path": str(option["--capture"]), "imsi": export["ue"]["imsi"],
                   "rnti": export["ue"]["rnti"], "slot_rate_hz": 1.0 / period_s, "n_slots": slots,
                   "n_rx_ant": export["antennas"], "n_comb_tones": export["srs"]["pilots"],
                   "comb_size": export["srs"]["comb_size"], "carrier_frequency_hz": carrier_hz,
                   "corrections": dict(copy.deepcopy(CORRECTIONS),
                                       timing_advance={"mode": option.get("--ta-mode", "per_slot"), "max_abs_us": 10.0}),
                   "device": option.get("--device", "auto"), "timing_margin_m": 100.0,
                   "range_reference": "synchronisation"},
        "axes": {"velocity_bin_spacing": window["bin_mps"], "velocity_oversampling": window["oversampling"],
                 "velocity_resolution": rate, "range_resolution": length},
        "range_ambiguity_m": 4996.54, "velocity_ambiguity_mps": wavelength / period_s,
        "range_resolution_m": length, "velocity_resolution_mps": rate, "detector": "CfarConfig",
        "detector_cells": {"method": "ca", "guard_cells": [window["guard_cells"], 4],
                           "training_cells": [window["training_cells"], 6],
                           "grouping_cells": [window["grouping_cells"], 1], "expected_false_alarm_cells": 1.0},
        "snapshots": snapshots}]}
    out = Path(option["--out-dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "observations.json").write_text(json.dumps(results, indent=1) + "\n", encoding="ascii")
    said = f"wrote {out / 'observations.json'}"
    return 0, (said + "\n" + double.PER_CPI) if realtime else said


def launch(command, log, timeout, env=None, cwd=None):
    """run_srs_baseline.launch for the doubles of the half step. A command of the SDK is answered here, any other by I-08's."""
    words = [str(word) for word in command]
    if len(words) > 1 and words[1] in ("detect-measured", "detect-realtime"):
        LAUNCHED.append(words)
        status, said = run_detect(words, realtime=words[1] == "detect-realtime")
        Path(log).write_text(" ".join(words) + "\n" + said + "\n", encoding="ascii")
        lines = said.strip().splitlines()
        return status, lines[-1] if lines else ""
    return double.launch(command, log, timeout, env, cwd)


def study_of(root, parent_path, parent_plan, entries=(4, 8, 16, 32), **changes):
    """The study of the tree for the doubles, written under root: (path, study).

    It reads the job of I-08 that the doubles ran, by the hash of its study and of its plan, and
    declares a common target that the few entries of a stand-in set resolve: the alerts that
    its longest entry allows, of its negatives. Every other declaration is that of the tree.
    """
    study = json.loads((ROOT / "experiments/infocom_ws/baseline/sweep.json").read_text(encoding="ascii"))
    study["job_of"].update(study=str(parent_path), study_sha256=double.sha256(Path(parent_path).read_bytes()),
                           plan_sha256_16=parent_plan["sha256"][:16])
    study["entries"] = [{"tag": f"i{count}", "occasions": count} for count in entries]
    study["probe"] = {"bisections": 2}
    for key, value in changes.items():
        study[key] = value
    path = Path(root) / "sweep.json"
    path.write_text(json.dumps(study, indent=1) + "\n", encoding="ascii")
    return path, study


def install(tool, root):
    """Put the doubles in the place of the launcher and of the pin of the tool of I-08. Returns what undoes it."""
    restore = double.install(tool, root)
    tool.launch = launch

    def undo():
        restore()
        ACCEPT.clear()
        FAIL.clear()

    return undo


__all__ = ["launch", "run_detect", "study_of", "install", "configuration_of", "CONFIGURATION", "CORRECTIONS", "REFUSAL",
           "DEVICE_ERROR", "ACCEPT", "FAIL", "OBSERVE", "SKIP", "LAUNCHED"]
