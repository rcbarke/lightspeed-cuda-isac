"""Doubles for the unit gate of implementation index I-09 (selector channel_sources, the six further sources).

Two things of a host are stood in for, and nothing else:

  source_fixture   the native tool of native/ocudu_adapter/sources, which links the generators of the
                   pinned source. launch() takes the command line of the tool and writes what the
                   tool writes: the same files, the same shapes and the same fields of its report.
                   A transmit grid holds the values of the second implementation,
                   ocudu_cuda_isac.sensing.sources.further, as the grid of the pin stores them. The
                   tool itself was laid beside this double before the step was delivered, built
                   against the pinned source on its host path: at the default entry of every
                   source at both cells its grids hold these values, with no value that differs
  the sets         small research sets of the further sources at both cells, traced with the
                   tracer double of I-03

The proof of the PUCCH reference is the estimator of the pin's receiver. Its double returns a
channel of one where the grid holds the reference of the entry, and fails where it does not: it
states what the tool states and proves nothing of a receiver.

REFUSE names sources whose entry the double of the tool refuses, {source: message}, WRONG sources
whose grid it writes with one changed value, and FAIL_PROOF makes the proof of the PUCCH reference
fail: three faults of a pin or of an entry that the job must turn into a blocked source.
"""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from ocudu_cuda_isac.episodes import cell as cells
from ocudu_cuda_isac.episodes import further_sources as evaluator
from ocudu_cuda_isac.episodes import research_set as research
from ocudu_cuda_isac.sensing.sources import further

import paired_episodes_double as tracer

ROOT = Path(__file__).resolve().parents[2]
SETS = {"demo_20mhz": "ws_sources_20", "ota_100mhz": "ws_sources_100"}
GENERATORS = {"ssb": "pss_processor, sss_processor and dmrs_pbch_processor of the pin",
              "pdsch_dmrs": "dmrs_pdsch_processor of the pin, one layer on one port",
              "pdcch_dmrs": "dmrs_pdcch_processor of the pin, one layer on one port",
              "pucch_dmrs": "the pseudo-random generator of the pin, with the initial state, the advance and the "
                            "amplitude of dmrs_pucch_estimator_format2 of the pin: the pin holds no PUCCH generator",
              "csi_rs": "nzp_csi_rs_generator of the pin, one port", "prs": "prs_generator of the pin, one port"}
REFUSE, WRONG = {}, set()
FAIL_PROOF = [False]
LAUNCHED = []


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def _proof(passed, rx_ports):
    return {"passed": passed,
            "estimator": "dmrs_pucch_estimator of the pin, format 2: the DM-RS estimator of its PUCCH receiver",
            "channel": "unity: the transmit grid on every receive port, without noise", "rx_ports": rx_ports,
            "largest_difference_to_one": 0.0 if passed else 1.5, "tolerance": 2e-2,
            "largest_time_alignment_s": 0.0, "time_alignment_bound_s": 8.138020833333334e-09,
            "ports": [{"port": port, "largest_difference_to_one": 0.0 if passed else 1.5, "rsrp": 1.0, "epre": 1.0,
                       "noise_variance": 0.0, "time_alignment_s": 0.0} for port in range(rx_ports)],
            "reason": None if passed else "the estimated channel differs from one beyond the tolerance"}


def run_fixture(config_path, output_dir):
    """What source_fixture --config writes. Returns its exit status and its last line."""
    config = json.loads(Path(config_path).read_text(encoding="ascii"))
    raw = Path(config_path).read_bytes()
    output_dir = Path(output_dir)
    grid_rb, subcarriers = config["grid_size_rb"], 12 * config["grid_size_rb"]
    made, passed = [], True
    for item in config["sources"]:
        source, entry = item["source"], item["configuration"]
        if source in REFUSE:
            return 2, f"source_fixture: {REFUSE[source]}"
        occasions = []
        for slot in item["slots"]:
            try:
                found = further.occasion(source, entry, slot, grid_rb, config["scs_khz"])
            except further.SourceError as error:
                return 2, f"source_fixture: {error}"
            x = np.zeros((14, subcarriers), dtype="<c8")
            for symbol, subcarrier, value in found:
                x[symbol, subcarrier] = further.stored(value)
            if source in WRONG:
                symbol, subcarrier, _ = found[len(found) // 2]
                x[symbol, subcarrier] = -x[symbol, subcarrier]
            name = f"x_{source}_slot{slot:02d}.c64"
            data = x.tobytes()
            (output_dir / name).write_bytes(data)
            proof = None
            if source == "pucch_dmrs":
                proof = _proof(not FAIL_PROOF[0], config["rx_ports"])
                passed = passed and proof["passed"]
            occasions.append({"slot": slot, "x": {"file": name, "sha256": sha256(data), "bytes": len(data)},
                              "shape": [14, subcarriers],
                              "mask": {"sha256": further.mask_sha256([[a, b] for a, b, _ in found]), "elements": len(found),
                                       "symbols": sorted({a for a, _, _ in found}),
                                       "what": "the elements that the generator filled"},
                              "unity": proof})
        made.append({"source": source, "generator": GENERATORS[source], "configuration": entry, "occasions": occasions})
    report = {"schema": evaluator.FIXTURE_NATIVE_SCHEMA, "config_sha256": sha256(raw), "cell": config.get("cell"),
              "carrier": {"scs_khz": config["scs_khz"], "grid_size_rb": grid_rb, "subcarriers": subcarriers},
              "rx_ports": config["rx_ports"],
              "storage": "complex bf16 in the pinned resource grid, widened without change",
              "written_by": "the double of the generators of the pinned source", "sources": made}
    (output_dir / evaluator.NATIVE_REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    return (0 if passed else 1), f"source_fixture: {len(made)} source(s) written to {output_dir}"


def launch(command, log, timeout, env=None):
    """The double of the one process that the job launches: source_fixture."""
    words = [str(word) for word in command]
    LAUNCHED.append(words)
    status, last = run_fixture(words[words.index("--config") + 1], words[words.index("--output-dir") + 1])
    Path(log).write_text(" ".join(words) + "\n" + last + "\n", encoding="ascii")
    return status, last


def find_tool(build):
    tool = Path(build) / "sources" / "source_fixture"
    tool.parent.mkdir(parents=True, exist_ok=True)
    if not tool.exists():
        tool.write_text("the double of source_fixture\n", encoding="ascii")
    return tool, {"build": str(build), "receipt_completed_utc": None, "ocudu_build": "double", "tests_run": 0,
                  "sources": {}}


_SHARED = {}


def shared_sets(per_group=None, periods=8):
    """One trace of the small sets for every unit module of a process: the root that holds them."""
    import atexit
    import shutil
    import tempfile

    key = (json.dumps(per_group, sort_keys=True), periods)
    if key not in _SHARED:
        root = Path(tempfile.mkdtemp(prefix="i09-sets-"))
        atexit.register(shutil.rmtree, root, ignore_errors=True)
        trace_sets(root, per_group, periods)
        _SHARED[key] = root
    return _SHARED[key]


def trace_sets(root, per_group=None, periods=8, cells_wanted=("demo_20mhz", "ota_100mhz")):
    """Small sets of the further sources at the cells, traced with the tracer double: {cell: directory}.

    per_group, {group: n}, is the number of trajectories of each open group: one episode each. An
    entry holds every traced slot of its periods, so a set at ota_100mhz is 70 MB a period-set of
    eight: the default is two entries of each open group.
    """
    per_group = per_group or {"training": 2, "validation": 2}
    made = {}
    for cell in cells_wanted:
        name = SETS[cell]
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


def study_of(root, probe_entries=2, entries_per_part=1, data=None):
    """The study of the tree with the sets of the double, written under root: (path, study)."""
    study = json.loads((ROOT / "experiments/infocom_ws/sources/further.json").read_text(encoding="ascii"))
    study = copy.deepcopy(study)
    study["replay"].update(entries_per_part=entries_per_part, adapter_build=str(Path(root) / "build"),
                           data_root=str(Path(data or root) / "data"))
    study["probe"] = {"entries": {"training": probe_entries, "validation": probe_entries}, "min_per_class": 1}
    path = Path(root) / "further.json"
    path.write_text(json.dumps(study, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return path, study


def profile(cell):
    return cells.load(cell)


__all__ = ["launch", "find_tool", "trace_sets", "shared_sets", "study_of", "profile", "run_fixture", "REFUSE", "WRONG",
           "FAIL_PROOF", "LAUNCHED"]
