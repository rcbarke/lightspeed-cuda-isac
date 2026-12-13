"""Doubles for the unit gate of implementation index I-07 (selector channel_sources).

Two things of a host are stood in for, and nothing else:

  srs_stage   the native tool of native/ocudu_adapter/srs, which links the pinned receiver. launch()
              takes the command line of the tool and writes what the tool writes: the same files,
              the same shapes and the same fields of the two reports. The grid of an occasion is
              formed with the array forms of the accepted channel application and least squares
              (ocudu_cuda_isac.episodes.stage_views), so its O1 and O2 are the bytes of the tool.
              The estimator is a stand-in of the pin's: it removes no delay, takes the mean of
              the least squares over the comb, and divides by its noise deviation as the pin
              does. It reports a time alignment of zero, which no receiver of a room does
  the sets    small research sets at both cells, traced with the tracer double of I-03

The fields of the two reports and of a line of estimates were laid beside those of the tool
itself, built against the pinned source on its host path, before the step was delivered: the
same keys at every level. Each of the two is exact against the offline control on its own
transmit grid; the grids differ in the last bits of the sequence, which the pin reads from tables
of single precision. A change of the tool is followed here by hand.

DROP names occasions whose estimate a backend drops, {backend: {sequence numbers}}, and FLIP an
occasion whose stored grid the double changes by one bit after it formed O2: two faults of a
host that the job must count and the gate must name.
"""

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ocudu_cuda_isac.episodes import cell as cells
from ocudu_cuda_isac.episodes import channel_sources as evaluator
from ocudu_cuda_isac.episodes import grid_apply as replay
from ocudu_cuda_isac.episodes import research_set as research
from ocudu_cuda_isac.episodes import stage_views as views
from ocudu_cuda_isac.sensing.sources import srs

import paired_episodes_double as tracer

ROOT = Path(__file__).resolve().parents[2]
RESOLUTION_S = 3.2552083333333335e-08
DROP, FLIP = {}, set()
LAUNCHED = []
CALL_BOUNDARY = "the call of the double"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def _write(path, data):
    Path(path).write_bytes(data)
    return {"sha256": sha256(data), "bytes": len(data)}


def _estimate(squares, stored):
    """The stand-in of the estimator on one occasion: squares [rx, pilot], stored [rx, pilot] of the comb."""
    raw = squares.astype(np.complex128).mean(axis=-1)
    noise = float(np.mean(np.abs(squares.astype(np.complex128) - raw[:, None]) ** 2))
    summed = float(np.sum(np.abs(raw) ** 2))
    deviation = max(math.sqrt(noise), math.sqrt(summed) * 0.01)
    scaled = (raw / deviation).astype("<c8")
    return {"produced": True, "coefficients": [[float(value.real), float(value.imag)] for value in scaled],
            "epre_db": 10.0 * math.log10(float(np.mean(np.abs(stored) ** 2))),
            "rsrp_db": 10.0 * math.log10(summed / len(raw)), "noise_variance": noise, "time_alignment_s": 0.0,
            "resolution_s": RESOLUTION_S, "min_s": -1.171875e-06, "max_s": 1.171875e-06}


def _spread(count):
    return {"count": count, "mean": 40.0 if count else 0.0, "p50": 40.0 if count else 0.0, "p99": 45.0 if count else 0.0,
            "max": 50.0 if count else 0.0}


def _information(configuration):
    info = srs.information(configuration)
    return dict(info, source="the double")


def run_fixture(config_path, output_dir, with_cuda):
    raw = Path(config_path).read_bytes()
    config = json.loads(raw)
    made = config["configuration"]
    info = srs.information(made)
    subcarriers = 12 * config["grid_size_rb"]
    sequence = np.array(srs.sequence(info["sequence_group"], info["sequence_number"], info["n_cs"], info["n_cs_max"],
                                     info["sequence_length"])).astype("<c8")
    elements = srs.mask(made)
    x = np.zeros((14, subcarriers), dtype="<c8")
    rows, columns = np.array(elements).T
    x[rows, columns] = np.tile(sequence, len(elements) // len(sequence))
    files = {evaluator.X_FILE: _write(Path(output_dir) / evaluator.X_FILE, x.tobytes()),
             evaluator.SEQUENCE_FILE: _write(Path(output_dir) / evaluator.SEQUENCE_FILE, sequence.tobytes())}
    files[evaluator.X_FILE].update(shape=[1, 14, subcarriers], axes=["tx_port", "symbol", "subcarrier"],
                                   dtype="complex64, little-endian")
    files[evaluator.SEQUENCE_FILE].update(shape=[len(sequence)], dtype="complex64, little-endian")
    comb = views.bf16(sequence.view("<f4")).view("<c8")
    squares, _ = views.least_squares(np.tile(comb, (config["rx_ports"], 1)), np.tile(sequence, (config["rx_ports"], 1)))
    unity = {}
    for name in ["host"] + (["cuda"] if with_cuda else []):
        found = _estimate(squares, np.tile(comb, (config["rx_ports"], 1)))
        unity[name] = {"estimate": found, "passed": True, "largest_coefficient_difference": 0.0, "tolerance": 1e-3,
                       "reason": None}
    report = {"schema": evaluator.FIXTURE_NATIVE_SCHEMA, "config_sha256": sha256(raw),
              "carrier": {"scs_khz": config["scs_khz"], "grid_size_rb": config["grid_size_rb"], "subcarriers": subcarriers},
              "rx_ports": config["rx_ports"], "slot": {"sfn": config["sfn"], "slot": config["slot"]},
              "configuration": made, "information": _information(made),
              "mask": {"elements": len(elements), "sha256": srs.mask_sha256(elements), "first": elements[0],
                       "last": elements[-1], "written_by": "the mapping of the double"},
              "sequence": {"generator": "the double", "length": len(sequence), "largest_off_unit_magnitude": 0.0},
              "amplitude": 1.0, "files": files, "unity": unity, "unity_passed": True, "acceleration_available": with_cuda}
    (Path(output_dir) / evaluator.NATIVE_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    return 0, "the double wrote a fixture"


def run_plan(plan_path, output_dir):
    out = Path(output_dir)
    plan_raw = Path(plan_path).read_bytes()
    plan = json.loads(plan_raw)
    channel_raw = Path(plan["channel"]["path"]).read_bytes()
    channel = json.loads(channel_raw)
    source = json.loads(Path(plan["source"]["path"]).read_text(encoding="ascii"))
    made = plan["configuration"]
    info = srs.information(made)
    pilots, start, symbols = info["sequence_length"], made["start_symbol"], made["nof_symbols"]
    comb = info["mapping_initial_subcarrier"] + info["comb_size"] * np.arange(pilots)
    reference = np.array([complex(*pair) for pair in source["reference"]["values"][0]]).astype("<c8")
    gain, x, owner, entries = evaluator._stimulus(channel)
    o1, o2, valid, lines = [], [], [], []
    counts = {name: {"estimated": 0, "dropped": 0} for name in plan["backends"]}
    for number, item in enumerate(channel["opportunities"]):
        directory, case, _ = owner[item["realization_id"]]
        entry = entries[directory]
        stored = views.grid_values(entry.h(case, item["index"])[:, start:start + symbols, :],
                                   x[start:start + symbols, :][None, :, :], entry.w(item["index"])[:, start:start + symbols, :],
                                   gain)
        squares, good = views.least_squares(stored[:, :, comb], reference.reshape(symbols, pilots)[None, :, :])
        found = {}
        for name in plan["backends"]:
            if number in DROP.get(name, ()):
                found[name] = {"produced": False}
                counts[name]["dropped"] += 1
            else:
                found[name] = _estimate(squares[:, 0, :], stored[:, 0, :][:, comb])
                counts[name]["estimated"] += 1
        if number in FLIP:
            stored = stored.copy()
            stored.view("<u4")[0, 0, 0] ^= 0x00010000
        o1.append(stored)
        o2.append(squares)
        valid.append(good.astype(np.uint8))
        lines.append(json.dumps({"sequence": number, "opportunity_id": item["opportunity_id"],
                                 "realization_id": item["realization_id"], "index": item["index"], "sfn": item["sfn"],
                                 "slot": item["slot"], "o2_valid": int(good.sum()), "estimates": found}) + "\n")
    for entry in entries.values():
        entry.close()
    total, ports = len(channel["opportunities"]), len(plan["rx_ports"])
    subcarriers = 12 * plan["carrier"]["grid_size_rb"]
    files = {evaluator.O1_FILE: _write(out / evaluator.O1_FILE, np.stack(o1).tobytes()),
             evaluator.O2_FILE: _write(out / evaluator.O2_FILE, np.stack(o2).tobytes()),
             evaluator.VALID_FILE: _write(out / evaluator.VALID_FILE, np.stack(valid).tobytes()),
             evaluator.ESTIMATES_FILE: _write(out / evaluator.ESTIMATES_FILE, "".join(lines).encode("ascii"))}
    files[evaluator.O1_FILE].update(shape=[total, ports, symbols, subcarriers],
                                    axes=["opportunity", "rx_port", "srs_symbol", "subcarrier"], dtype="complex64")
    files[evaluator.O2_FILE].update(shape=[total, ports, symbols, pilots],
                                    axes=["opportunity", "rx_port", "srs_symbol", "pilot"], dtype="complex64")
    files[evaluator.VALID_FILE].update(shape=[total, ports, symbols, pilots], dtype="uint8")
    files[evaluator.ESTIMATES_FILE].update(lines=total)
    complete = all(counted["dropped"] == 0 for counted in counts.values())
    elements = srs.mask(made)
    report = {
        "schema": evaluator.NATIVE_SCHEMA, "run_id": plan["run_id"], "plan_sha256": sha256(plan_raw),
        "channel_plan_sha256": sha256(channel_raw), "source_sha256": plan["source"]["sha256"],
        "carrier": dict(plan["carrier"], subcarriers=subcarriers), "rx_ports": plan["rx_ports"], "configuration": made,
        "information": _information(made), "mask": {"elements": len(elements), "sha256": srs.mask_sha256(elements)},
        "reference": {"largest_difference_to_the_generator_of_the_pin": 0.0, "tolerance": plan["tolerance"]["sequence"],
                      "pilots": len(elements)},
        "transmit_grid": {"pilots": len(elements), "pilots_that_differ_from_the_generator_of_the_pin": 0},
        "gain": {"value": gain, "source": channel["gain"]["source"]}, "rule": "the rule of the double",
        "opportunities": total, "o2": {"values": total * ports * symbols * pilots, "valid": int(np.stack(valid).sum())},
        "fill_us": _spread(total),
        "backends": {name: {"acceleration_mode": {"cuda": "enabled", "host": "disabled"}[name],
                            "estimated": counts[name]["estimated"], "dropped": counts[name]["dropped"],
                            "first_call_us": 400.0, "call_us": _spread(max(total - 1, 0)), "call_boundary": CALL_BOUNDARY}
                     for name in plan["backends"]},
        "complete": complete, "acceleration_available": "cuda" in plan["backends"],
        "grid": {"factory": "the double", "storage": "complex bf16"}, "files": files, "verified": []}
    (out / evaluator.NATIVE_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    return (0 if complete else 1), "the double replayed a plan"


def launch(command, log, timeout, env=None):
    """source_stage.launch for the tool of the double. Any other command is refused: the unit gate launches nothing."""
    words = [str(word) for word in command]
    LAUNCHED.append(words)
    Path(log).write_text(" ".join(words) + "\n", encoding="ascii")
    if not words or Path(words[0]).name != "srs_stage":
        return 0, "the double answered for a command of the host"
    option = {word: words[index + 1] for index, word in enumerate(words[:-1]) if word.startswith("--")}
    if "--fixture" in words:
        return run_fixture(option["--config"], option["--output-dir"], "--cuda" in words)
    return run_plan(option["--plan"], option["--output-dir"])


def device_down(launches, part="validation-000"):
    """A launcher in which the backend cuda estimates nothing in the first launches of one part.

    It is the fault that the first rehearsal of the Spark showed at ota_100mhz: the estimator of the device was not
    made in two processes of srs_stage, each of which ended with status 1, 0 estimated and every occasion dropped.
    """
    left, every = [launches], type("Every", (), {"__contains__": lambda self, number: True})()

    def launcher(command, log, timeout, env=None):
        words = [str(word) for word in command]
        down = "--plan" in words and Path(words[words.index("--plan") + 1]).parent.name == part and left[0] > 0
        if down:
            left[0] -= 1
            DROP["cuda"] = every
        try:
            return launch(command, log, timeout, env)
        finally:
            if down:
                DROP.pop("cuda", None)
    return launcher


def find_tool(build):
    """source_stage.find_tool: a file that stands where the tool stands, so that its hash can be taken."""
    tool = Path(build) / "srs" / "srs_stage"
    tool.parent.mkdir(parents=True, exist_ok=True)
    if not tool.exists():
        tool.write_text("the double of srs_stage\n", encoding="ascii")
    return tool, {"build": str(build), "receipt_completed_utc": None, "ocudu_build": None, "tests_run": 0,
                  "srs_sources": {}}


_SHARED = {}


def shared_sets(per_group=None, periods=16):
    """One trace of the small sets for every unit module of a process: the root that holds them."""
    import atexit
    import shutil
    import tempfile

    key = (json.dumps(per_group, sort_keys=True), periods)
    if key not in _SHARED:
        root = Path(tempfile.mkdtemp(prefix="i07-sets-"))
        atexit.register(shutil.rmtree, root, ignore_errors=True)
        trace_sets(root, per_group, periods)
        _SHARED[key] = root
    return _SHARED[key]


def trace_sets(root, per_group=None, periods=16, cells_wanted=("demo_20mhz", "ota_100mhz")):
    """Small SRS sets at the cells, traced with the tracer double: {cell: directory}, under root/data.

    per_group, {group: n}, is the number of trajectories of each open group: one episode each, as
    a probe of a set has them. The sets carry the names of the study, so that a job reads them as
    it reads the sets of the host.
    """
    per_group = per_group or {"training": 3, "validation": 3}
    made = {}
    for cell in cells_wanted:
        name = {"demo_20mhz": "ws_srs_20", "ota_100mhz": "ws_srs_100"}[cell]
        whole = research.load_set(ROOT / "configs" / "episodes" / f"{name}.json")
        chosen = []
        for group in research.GROUPS:
            listed = [item["id"] for item in whole.common["trajectories"] if item["group"] == group]
            chosen += listed[:per_group.get(group, 1)]
        probe = whole.subset(chosen, periods)
        probe.set_id = name
        probe.config["set_id"] = name
        probe.config_sha256 = research.sha256_of(probe.config)
        directory = Path(root) / "data" / name
        research.trace_set(probe, directory, "double", tracer_factory=tracer.factory())
        made[cell] = directory
    return made


def study_of(root, backends=("cuda", "host"), probe_entries=3, sizes=(1, 2), entries_per_run=2, data=None, interval=16):
    """The study of the tree with the sets of the double, written under root: (path, study).

    data is the root that holds the sets, where it is another than root. The interval is that of
    the small sets: an episode of the double holds 16 occasions, where one of the study holds 32.
    """
    study = json.loads((ROOT / "experiments/infocom_ws/sources/sources.json").read_text(encoding="ascii"))
    study = copy.deepcopy(study)
    study["replay"].update(backends=list(backends), executing_backend=backends[0], entries_per_run=entries_per_run,
                           adapter_build=str(Path(root) / "build"), data_root=str(Path(data or root) / "data"))
    study["probe"] = {"entries": {"training": probe_entries, "validation": probe_entries}, "entries_per_run": list(sizes)}
    study["interval"] = {"occasions": interval}
    path = Path(root) / "sources.json"
    path.write_text(json.dumps(study, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return path, study


def profile(cell):
    return cells.load(cell)


__all__ = ["launch", "find_tool", "device_down", "trace_sets", "shared_sets", "study_of", "profile", "replay", "DROP",
           "FLIP", "LAUNCHED"]
