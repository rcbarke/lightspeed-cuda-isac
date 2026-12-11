"""Doubles for the unit gate of implementation index I-08 (selector srs_sdk_baseline).

Three things of a host are stood in for, and nothing else:

  the kept job   a job of I-07 on small SRS sets of the tracer double of I-03, run behind the
                 double of that step: two entries on each of a few trajectories, so that a group
                 holds more negatives than the rule of the operating point expects alerts
  the pin        a small tree in the place of the pinned SDK, an export of it, and an
                 environment that imports from the export: what verify compares, file for file
  isac-sdk       launch() takes the command lines of the job and writes what the real programs
                 write: the pin check, the probe of the environment, the SDK's own tests, the
                 trace writer of baselines/aerial_isac_sdk, and the commands detect-measured and
                 detect-realtime of the SDK with their results document

The detection of the double is no detection of the SDK. It forms one number for each member of
a trace, the power that the window mean leaves on the comb over the power it removes, and
reports one observation inside the search region where that number exceeds a level that falls
as cfar.pfa rises. So a search has something to bisect, a run asks for intervals that the trace
holds or is refused in the words of the SDK, and every record of the job is formed and checked.
What the real SDK does with a trace is the business of tests/unit/test_srs_baseline_sdk.py and
of the quick check on the host. The fields of the results document were laid beside those of
the pinned SDK, version 4, before the step was delivered.

OBSERVE maps a member number to observations that the double reports for it in place of its
own, and SKIP names members on which it decides nothing: two outcomes that a gate must count.
"""

import copy
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np

from ocudu_cuda_isac.episodes import research_set as research
from ocudu_cuda_isac.evaluation import srs_baseline as sb

import channel_sources_double as kept_double
import paired_episodes_double as tracer

ROOT = Path(__file__).resolve().parents[2]
COMMIT = json.loads((ROOT / "ext/lock.json").read_text(encoding="ascii"))["references"]
COMMIT = next(item["commit"] for item in COMMIT if item["name"] == sb.SDK_NAME)
PIN_FILES = {"src/aerial_isac/pipeline/__init__.py": "PIPELINE = 1\n", "src/aerial_isac/pipeline/detection.py": "PFA = 1e-6\n",
             "src/aerial_isac/sensing/__init__.py": "SENSING = 1\n", "requirements.txt": "numpy==2.4.6\npytest==9.1.1\n",
             "examples/simulation/detection.json": json.dumps({"cfar": {"pfa": 1e-12, "guard_extent": [0.77, 0.0]}}) + "\n",
             "tests/test_nothing.py": "def test_nothing():\n    pass\n"}
OBSERVE, SKIP, LAUNCHED = {}, set(), []
TESTS = {"line": "12 passed, 3 skipped in 1.00s", "status": 0, "failed": ()}
PER_CPI = "per CPI: median 1.50 ms, p99 2.00 ms, max 2.50 ms, against the shortest snapshot interval, 160 ms"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class Sdk:
    """run_srs_baseline.Sdk for the stand-in of the pin under a root of a test."""

    root = None

    def __init__(self, study):
        root = Path(Sdk.root)
        self.study, self.commit = study["sdk"], COMMIT
        self.item = {"commit": COMMIT, "url": "https://example.invalid/aerial-isac-sdk.git", "path": "ext/aerial-isac-sdk"}
        self.worktree = root / "pin"
        self.export = root / "build" / f"{sb.SDK_NAME}-{COMMIT[:12]}"
        self.environment = root / "isac-sdk"
        self.python = self.environment / "bin" / "python"
        self.command = self.environment / "bin" / self.study["command"]
        self.detection_file = self.export / self.study["detection_file"]
        self.adapter = ROOT / self.study["adapter"]


def make_pin(root):
    """The stand-in of the pinned source, its export and an environment that imports from the export."""
    root = Path(root)
    for base in (root / "pin", root / "build" / f"{sb.SDK_NAME}-{COMMIT[:12]}"):
        for name, text in PIN_FILES.items():
            (base / name).parent.mkdir(parents=True, exist_ok=True)
            (base / name).write_text(text, encoding="ascii")
    (root / "isac-sdk" / "bin").mkdir(parents=True, exist_ok=True)
    for name in ("python", "aerial-isac"):
        (root / "isac-sdk" / "bin" / name).write_text("the double of isac-sdk\n", encoding="ascii")
    Sdk.root = root
    return root


def _option(words):
    """The flags of a command line with their values, as the checker of the step reads them."""
    start = next(index for index, word in enumerate(words) if word.startswith("-"))
    return sb.settings_of(words[start:])


def _statistic(grid, comb):
    """One number for one member: the power that the window mean leaves on the comb over the power it removes."""
    held = np.asarray(grid, dtype=np.complex128)[:, :, comb]
    mean = held.mean(axis=0, keepdims=True)
    return float(np.sum(np.abs(held - mean) ** 2) / max(float(np.sum(np.abs(mean) ** 2)) * held.shape[0], 1e-30))


def _trace_of(capture):
    directory = Path(capture).parent
    report = json.loads((directory / "trace.json").read_text(encoding="ascii"))
    export = json.loads((Path(report["export"]["path"]) / "export.json").read_text(encoding="ascii"))
    return report, export, Path(report["export"]["path"])


def run_to_trace(words):
    option = {words[index]: words[index + 1] for index in range(len(words) - 1) if words[index].startswith("--")}
    source, out = Path(option["--export"]), Path(option["--output-dir"])
    export = json.loads((source / "export.json").read_text(encoding="ascii"))
    members = int(option.get("--members", len(export["members"])))
    records = members * export["interval"]["occasions"]
    out.mkdir(parents=True)
    data = ("the double of a trace of " + sha256((source / "export.json").read_bytes()) + f" {members}\n").encode("ascii")
    (out / "srs_iq.trace").write_bytes(data)
    (out / "ue_map.csv").write_text("rnti,imsi,t_start,t_end\n4601,001010000000001,1.000000,\n", encoding="ascii")
    report = {"schema": sb.TRACE_SCHEMA, "export": {"path": str(source), "sha256": sha256((source / "export.json").read_bytes())},
              "cell": export["cell"], "case": export["case"], "members": members, "of_members": len(export["members"]),
              "records": records, "occasions": export["interval"]["occasions"],
              "trace": {"file": "srs_iq.trace", "bytes": len(data), "sha256": sha256(data), "symbols": 1,
                        "bytes_per_record": 52542},
              "ue_map": {"file": "ue_map.csv", "imsi": export["ue"]["imsi"], "rnti": export["ue"]["rnti"]},
              "scale": export["scale"]["value"], "rms_on_the_comb": 1.0, "largest_magnitude": 2.0,
              "round_trip": {"reader": "the double", "records": min(records, export["round_trip_records"]),
                             "largest_error_over_the_rounding_of_half_precision": 0.5, "rounding": sb.HALF_PRECISION},
              "time_of_arrival_us": {"source": export["time_of_arrival"]["source"], "min": 0.0, "median": 0.0, "max": 0.0},
              "software": {"sdk": "the double", "writer": "the double"}}
    (out / "trace.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return 0, f"to_trace: {records} records of {members} members"


def run_detect(words, realtime=False):
    option = _option(words)
    report, export, source = _trace_of(option["--capture"])
    shipped = json.loads(Path(option["--config"]).read_text(encoding="ascii"))
    pfa = float(option.get("--pfa", shipped["cfar"]["pfa"]))
    config = {"preprocessing": {"clutter_band_hz": 0.0}, "cfar": dict(shipped["cfar"], pfa=pfa),
              "output": {"dir": str(option.get("--out-dir", "out")), "results_name": "observations.json"}}
    if "--print-config" in option:
        return 0, json.dumps(config, indent=2)
    occasions, slots = export["interval"]["occasions"], int(option.get("--cpi-slots", 128))
    if slots != occasions:
        return 1, (f"{report['members']} snapshots skipped for crossing a scheduling gap or a dropped record\n"
                   f"no uniformly sampled CPI of {slots} slots in the selection")
    shape = export["grid"]["shape"]
    grid = np.memmap(source / "o1.c64", dtype="<c8", mode="r", shape=tuple(shape))
    comb = export["srs"]["first_subcarrier"] + export["srs"]["comb_size"] * np.arange(export["srs"]["pilots"])
    level = 0.02 * -math.log10(pfa)
    snapshots = []
    for member in range(report["members"]):
        if member in SKIP:
            continue
        strength = _statistic(grid[member * occasions:(member + 1) * occasions], comb)
        found = OBSERVE.get(member)
        if found is None:
            found = [{"range_m": 15.0, "velocity_mps": -2.0, "power": strength, "snr": strength / 0.02}] \
                if strength > level else []
        snapshots.append({"time": 1.0 + member, "records": [member * occasions, (member + 1) * occasions],
                          "time_s": float(member), "los_range_m": 12.0, "n_ports": 1,
                          "detector_info": {"n_groups": len(found)}, "observations": copy.deepcopy(found)})
    results = {"schema": sb.SDK_RESULTS_SCHEMA, "detection_config": config, "links": [{
        "link_id": f"{export['ue']['imsi']}->RU",
        "source": {"kind": "measured_capture", "path": str(option["--capture"]), "imsi": export["ue"]["imsi"],
                   "slot_rate_hz": 200.0, "n_slots": occasions, "n_rx_ant": export["antennas"],
                   "carrier_frequency_hz": float(option["--carrier-hz"]),
                   "corrections": {"timing_advance": {"mode": option.get("--ta-mode", "per_slot"), "max_abs_us": 10.0}},
                   "device": option.get("--device", "auto")},
        "range_resolution_m": 4.98, "velocity_resolution_mps": 1.03, "snapshots": snapshots}]}
    out = Path(option["--out-dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "observations.json").write_text(json.dumps(results, indent=1) + "\n", encoding="ascii")
    said = f"wrote {out / 'observations.json'}"
    return 0, (said + "\n" + PER_CPI) if realtime else said


def launch(command, log, timeout, env=None, cwd=None):
    """run_srs_baseline.launch for the doubles. Any other command is refused: the unit gate launches nothing."""
    words = [str(word) for word in command]
    LAUNCHED.append(words)
    if any(word.endswith("check_pins.py") for word in words):
        status, said = 0, f"ext/aerial-isac-sdk {COMMIT} (the double)"
    elif "-c" in words and "PROBE" in words[words.index("-c") + 1]:
        root = Path(Sdk.root)
        export = root / "build" / f"{sb.SDK_NAME}-{COMMIT[:12]}"
        names = words[words.index("-c") + 2:]
        made = {"python": "3.12.0", "executable": words[0], "prefix": str(root / "isac-sdk"), "base_prefix": "/usr",
                "packages": {name: str(export / "src" / "aerial_isac" / name) for name in ("pipeline", "sensing")},
                "sdk": "1.1.0", "imports_this_project": False,
                "installed": {name: {"numpy": "2.4.6", "pytest": "9.1.1"}.get(name) for name in names},
                "torch": {"version": "2.13.0", "cuda_available": False, "cuda": None, "device": None}}
        status, said = 0, "PROBE " + json.dumps(made, sort_keys=True)
    elif "pytest" in words:
        status = TESTS["status"]
        said = "\n".join([f"FAILED {name} - AssertionError" for name in TESTS["failed"]] + [TESTS["line"]])
    elif words[-1:] and any(word.endswith("to_trace.py") for word in words):
        status, said = run_to_trace(words)
    elif len(words) > 1 and words[1] in ("detect-measured", "detect-realtime"):
        status, said = run_detect(words, realtime=words[1] == "detect-realtime")
    else:
        raise AssertionError(f"the unit gate launches no such command: {words[:4]}")
    Path(log).write_text(" ".join(words) + "\n" + said + "\n", encoding="ascii")
    lines = said.strip().splitlines()
    return status, lines[-1] if lines else ""


_SHARED = {}


def kept_job(per_trajectory=2, trajectories=3, periods=16):
    """A complete job of I-07 on small sets, behind the double of that step, once for a process: (root, job, study file).

    Each group holds per_trajectory entries on each of some trajectories. The job is run in the
    mode that the accepted job has, with a cost that binds its plan.
    """
    import atexit
    import tempfile

    import source_stage as kept_tool

    key = (per_trajectory, trajectories, periods)
    if key not in _SHARED:
        root = Path(tempfile.mkdtemp(prefix="i08-kept-"))
        atexit.register(shutil.rmtree, root, ignore_errors=True)
        for name in ("ws_srs_20", "ws_srs_100"):
            whole = research.load_set(ROOT / "configs" / "episodes" / f"{name}.json")
            chosen = []
            for group in research.GROUPS:
                listed = [item["id"] for item in whole.common["trajectories"] if item["group"] == group]
                chosen += listed[:trajectories if group in ("training", "validation") else 1]
            probe = whole.subset(chosen, periods)
            stride = whole.config["episodes"]["validation"].get("stride_s") or 0.5
            for group in ("training", "validation"):
                probe.config["episodes"][group] = {"per_trajectory": per_trajectory, "stride_s": stride}
            probe.set_id = name
            probe.config["set_id"] = name
            probe.config_sha256 = research.sha256_of(probe.config)
            research.trace_set(probe, root / "data" / name, "double", tracer_factory=tracer.factory())
        saved = (kept_tool.launch, kept_tool.find_tool)
        kept_tool.launch, kept_tool.find_tool = kept_double.launch, kept_double.find_tool
        try:
            study_path, _ = kept_double.study_of(root, entries_per_run=3, interval=periods)
            plan, study, protocol = kept_tool.resolve(study_path)
            cost = {"schema": kept_tool.COST_SCHEMA, "hours": 0.01, "bytes": 1, "needs_approval": False, "rule": "the double",
                    "job": {"plan_sha256": plan["sha256"], "binding_sha256": kept_tool.binding_of(plan)}, "host": "the double"}
            status = kept_tool.run(plan, study, protocol, root / "job", host_held=True, cost=cost, say=lambda text: None)
        finally:
            kept_tool.launch, kept_tool.find_tool = saved
        if status != 0:
            raise AssertionError("the stand-in of the kept job did not complete")
        _SHARED[key] = (root, root / "job", study_path, plan)
    return _SHARED[key]


def study_of(root, kept, occasions=16, entries=None, sizes=(2, 4), **changes):
    """The study of the tree for the doubles, written under root: (path, study).

    It reads the stand-in of the kept job, an interval of the occasions that its entries hold,
    and the environment of the double. Every other declaration is that of the tree.
    """
    _, _, kept_study, kept_plan = kept
    study = json.loads((ROOT / "experiments/infocom_ws/baseline/baseline.json").read_text(encoding="ascii"))
    study["job_of"].update(study=str(kept_study), study_sha256=sha256(Path(kept_study).read_bytes()),
                           plan_sha256_16=kept_plan["sha256"][:16])
    study["interval"] = {"occasions": occasions}
    study["windows"] = [{"tag": f"i{occasions}", "occasions": occasions, "role": "F4", "common": None},
                        {"tag": "w8", "occasions": 8, "role": "F3", "common": {"alerts": 5, "of": 144}}]
    study["arms"]["at_point"]["search"]["bisections"] = 6
    study["run"]["device"] = "cpu"
    study["probe"] = {"entries": entries or {"training": 4, "validation": 4}, "sizes": list(sizes), "min_per_class": 1,
                      "bisections": 2}
    study["sdk"].update(environment=str(Path(root) / "isac-sdk"), export_root=str(Path(root) / "build"))
    # The budget of the head is that of the study of I-06, with the classes that the small sets can fill.
    budget = json.loads((ROOT / study["chain"]["budget_of"]["study"]).read_text(encoding="ascii"))
    budget["budget"][study["chain"]["budget_of"]["chain"]]["min_per_class"] = 2
    (Path(root) / "matrix.json").write_text(json.dumps(budget), encoding="ascii")
    study["chain"]["budget_of"]["study"] = str(Path(root) / "matrix.json")
    for key, value in changes.items():
        study[key] = value
    path = Path(root) / "baseline.json"
    path.write_text(json.dumps(study, indent=1) + "\n", encoding="ascii")
    return path, study


def install(tool, root):
    """Put the doubles in the place of the launcher and of the pin of a tool module. Returns what undoes it."""
    saved = (tool.launch, tool.Sdk)
    make_pin(root)
    tool.launch, tool.Sdk = launch, Sdk

    def restore():
        tool.launch, tool.Sdk = saved
        OBSERVE.clear()
        SKIP.clear()

    return restore


__all__ = ["launch", "Sdk", "make_pin", "kept_job", "study_of", "install", "OBSERVE", "SKIP", "LAUNCHED", "TESTS", "COMMIT"]
