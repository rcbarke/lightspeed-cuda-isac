"""The evaluator of a staged sensing source (implementation index I-07, selector channel_sources).

A lean pass of Sprint 6.9 for the source srs. What stands between a research set and the row of
ocudu_cuda_isac.evaluation.channel_sources:

  fixture   the transmit grid of one occasion, as the native tool srs_stage wrote it with the
            sequence generator of the pinned source: bound by hash, compared pilot for pilot with
            the second implementation in ocudu_cuda_isac.sensing.sources.srs, and stored as the
            grid and the occupied elements that the channel application of Sprint 2.3 reads
  plans     the channel plan of a run, grid-apply-plan/v1 with the occasion as its one grant, and
            the plan of the staged tool, srs-stage-plan/v1
  Part      what one run of the tool left: the stored grid of the SRS symbol (O1), the least
            squares on the comb (O2) and the result of the pin's estimator for each backend
  control   O1 and O2 formed again offline from the stored H, X and W, element for element, by
            the arithmetic of the accepted modules (ocudu_cuda_isac.episodes.stage_views)
  evidence  what the estimator returned: every estimate produced, the two backends beside each
            other, and the wideband coefficient against the least squares it is a mean of
  fidelity  the least squares against the stored channel on the comb, by noise level

Evaluator only: this module reads the stored channel and the labels of a set. NumPy on the CPU.
Nothing here launches a process: scripts/source_stage.py does.
"""

import json
import math
from pathlib import Path

import numpy as np

from ..evaluation import channel_sources as cs
from ..sensing.sources import srs
from . import cell as cells
from . import episode as episodes
from . import grid_apply as replay
from . import research_set as research
from . import stage_views as views

# The groups that a job replays. The build step replays the open groups. The runner of the campaign names the
# groups of a run here, once for its process, after it named the frozen protocol (workshop step I-15).
ROLES = cs.ws.OPEN_GROUPS
FIXTURE_CONFIG_SCHEMA = "srs-fixture-config/v1"
FIXTURE_NATIVE_SCHEMA = "srs-fixture-native/v1"
FIXTURE_SCHEMA = "source-fixture/v1"
STAGE_PLAN_SCHEMA = "srs-stage-plan/v1"
NATIVE_SCHEMA = "srs-stage-native/v1"
PART_SCHEMA = "source-part/v1"
CHANNEL_PLAN, STAGE_PLAN, NATIVE_REPORT = "channel-plan.json", "plan.json", "native.json"
X_FILE, SEQUENCE_FILE = "x_native.c64", "sequence.c64"
O1_FILE, O2_FILE, VALID_FILE, ESTIMATES_FILE = "o1_symbol.c64", "o2_comb.c64", "o2_valid.u8", "estimates.jsonl"
OUTPUTS = (O1_FILE, O2_FILE, VALID_FILE, ESTIMATES_FILE)
STORE = "store"
ESTIMATE_FIELDS = ("coefficients", "epre_db", "rsrp_db", "noise_variance", "time_alignment_s", "resolution_s", "min_s",
                   "max_s")
# The tolerances of the pin's own comparison of its two estimator paths, in
# tests/unittests/phy/upper/signal_processors/srs/srs_estimator_cuda_test.cpp: the relative error
# of the channel matrix, the EPRE and the RSRP in dB, the relative noise variance and the time
# alignment in seconds. They were declared there at 45 dB and are no expectation of this study.
PIN_TOLERANCES = {"coefficients_relative": 6.0e-2, "epre_db": 2.0e-2, "rsrp_db": 2.0e-2,
                  "noise_variance_relative": 1.5e-1, "time_alignment_s": 5.0e-9}


class SourceStageError(ValueError):
    """A staged source cannot be formed from what a tool or a set left. The message says why."""


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise SourceStageError(f"cannot read {path}: {error}") from None


def write_json(path, value):
    path = Path(path)
    if path.exists():
        raise SourceStageError(f"{path} already exists. A record of a staged source is never overwritten.")
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return path


# ---------------------------------------------------------------- the open groups of a set
def spread(rows, count):
    """Some rows of a group, spread over it in the order of the set. Every row where count is None."""
    if count is None or count >= len(rows):
        return list(rows)
    if type(count) is not int or count < 1:
        raise SourceStageError("a quick job takes at least one entry of a group")
    return [rows[(index * len(rows)) // count] for index in range(count)]


def table_of(set_dir, protocol, take=None):
    """The training and the validation entries of a traced research set. Returns (rows, set manifest).

    The group of an entry is that of its trajectory, as the set fixed it before a trace, and a
    group that the protocol does not open is not read (rule 1 of the study). The manifest of
    every entry is read against the hash that the set holds of it, and no array is opened. take,
    {"training": n, "validation": m}, keeps some entries of each group for a quick job.
    """
    set_dir = Path(set_dir)
    try:
        manifest = research.load_manifest(set_dir)
        listed = {group: spread(research.rows_of(manifest, group, protocol), (take or {}).get(group))
                  for group in ROLES}
    except research.ResearchError as error:
        raise SourceStageError(str(error)) from None
    rows, seen = [], set()
    for group in ROLES:
        for row in listed[group]:
            directory = (set_dir / row["directory"]).resolve()
            if research.file_sha256(directory / "manifest.json") != row["manifest_sha256"]:
                raise SourceStageError(f"the manifest of episode {row['episode_id']} differs from the set manifest")
            entry = read_json(directory / "manifest.json")
            try:
                realizations = {case["id"]: case["realization_id"] for case in entry["cases"]}
                if sorted(realizations) != sorted(episodes.CASES) or realizations != row["realizations"] \
                        or seen & set(realizations.values()):
                    raise SourceStageError(f"episode {row['episode_id']} is no matched pair under its own realizations")
                seen.update(realizations.values())
                rows.append({"episode_id": row["episode_id"], "trajectory": row["trajectory"], "group": group,
                             "pair_key": row["pair_key"], "directory": str(directory), "condition": row["condition"],
                             "periods": entry["schedule"]["periods"], "opportunities": row["opportunities"],
                             "realizations": realizations, "grid_gain": replay.entry_calibration(entry)[0],
                             "manifest_sha256": row["manifest_sha256"]})
            except (KeyError, TypeError, replay.GridApplyError) as error:
                raise SourceStageError(f"the entry {row['episode_id']} is incomplete: {error!r}") from None
    if any(not [row for row in rows if row["group"] == group] for group in ROLES):
        raise SourceStageError("the entries read hold no entry of a group")
    return rows, manifest


def chunks(rows, group, sizes):
    """The entries of one group in runs. One run holds one grid gain, as the channel application takes one.

    sizes is the size of every run, or a list of sizes that are used in turn: a quick job declares
    runs of two sizes, so that what a run costs once is separated from what an occasion costs.
    """
    sizes = [sizes] if type(sizes) is int else list(sizes)
    if not sizes or any(type(size) is not int or size < 1 for size in sizes):
        raise SourceStageError("a run holds at least one entry")
    by_gain = {}
    for row in rows:
        if row["group"] == group:
            by_gain.setdefault(row["grid_gain"], []).append(row)
    made, turn = [], 0
    for gain in sorted(by_gain):
        waiting = by_gain[gain]
        while waiting:
            size = sizes[turn % len(sizes)]
            made.append(waiting[:size])
            waiting = waiting[size:]
            turn += 1
    return made


# ---------------------------------------------------------------- the fixture
def fixture_config(profile, entry, sfn=0):
    """The srs-fixture-config/v1 object that srs_stage --fixture reads: one occasion of one entry of a cell."""
    carrier = profile["carrier"]
    return {"schema": FIXTURE_CONFIG_SCHEMA, "cell": profile["cell"], "scs_khz": carrier["scs_khz"],
            "grid_size_rb": carrier["grid_size_rb"], "rx_ports": profile["antennas"]["rx_ports"], "sfn": sfn,
            "slot": entry["slot"], "configuration": entry["configuration"]}


def source_record(profile, entry, sfn=0):
    """The sensing-source/v1 record of one occasion of an entry, from the second implementation."""
    carrier = profile["carrier"]
    return srs.build({"scs_khz": carrier["scs_khz"], "sfn": sfn, "slot": entry["slot"],
                      "grid_size_rb": carrier["grid_size_rb"], "configuration": entry["configuration"]})


def _complex(path, count=None):
    values = np.fromfile(path, dtype="<c8")
    if count is not None and values.size != count:
        raise SourceStageError(f"{path} holds {values.size} complex values, not {count}")
    return values


def bind_fixture(directory, profile, entry, tolerance, backends):
    """Bind what srs_stage --fixture wrote in directory, and store what the channel application reads.

    The report of the tool is compared with the second implementation, value for value: what the
    pin derives of the resource, the mask it wrote, by element and by digest, and its sequence,
    pilot for pilot within the tolerance. The transmit grid holds the sequence of the generator
    on the mask and zero elsewhere. On the unity channel every backend that the step names passed.
    Writes store/x.npy, store/mask_index.npy and source.json, and returns the source-fixture/v1
    record. Refused with the first difference.
    """
    directory = Path(directory)
    report = read_json(directory / NATIVE_REPORT)
    wanted = fixture_config(profile, entry)
    if report.get("schema") != FIXTURE_NATIVE_SCHEMA:
        raise SourceStageError(f"{directory / NATIVE_REPORT} is no {FIXTURE_NATIVE_SCHEMA} report")
    try:
        if report["configuration"] != wanted["configuration"] or report["carrier"]["grid_size_rb"] != wanted["grid_size_rb"] \
                or report["carrier"]["scs_khz"] != wanted["scs_khz"] or report["rx_ports"] != wanted["rx_ports"] \
                or report["slot"] != {"sfn": wanted["sfn"], "slot": wanted["slot"]}:
            raise SourceStageError("the fixture was written for another entry or another cell than the one it is bound to")
        info = srs.information(entry["configuration"])
        pinned = {key: report["information"][key] for key in info}
        if pinned != info:
            differing = sorted(key for key in info if pinned[key] != info[key])
            raise SourceStageError(f"the pin derives another {differing[0]} of the resource than the source module: "
                                   f"{pinned[differing[0]]} and {info[differing[0]]}")
        elements = srs.mask(entry["configuration"])
        digest = srs.mask_sha256(elements)
        if report["mask"]["sha256"] != digest or report["mask"]["elements"] != len(elements):
            raise SourceStageError(f"the mask that the pin's mapping wrote, {report['mask']['elements']} elements "
                                   f"{report['mask']['sha256'][:16]}, differs from the mask of the source module, "
                                   f"{len(elements)} elements {digest[:16]}")
        if digest != cells.mask_sha256(entry):
            raise SourceStageError("the mask of the occasion differs from the segments of the entry in the cell profile: "
                                   "the source is refused before anything is replayed")
        files = report["files"]
        for name in (X_FILE, SEQUENCE_FILE):
            if replay.sha256_file(directory / name) != files[name]["sha256"]:
                raise SourceStageError(f"{name} does not have the hash that the report of the fixture binds")
        subcarriers = cells.SUBCARRIERS_PER_RB * profile["carrier"]["grid_size_rb"]
        pilots = info["sequence_length"]
        sequence = _complex(directory / SEQUENCE_FILE, pilots)
        x = _complex(directory / X_FILE, cells.SYMBOLS_PER_SLOT * subcarriers).reshape(cells.SYMBOLS_PER_SLOT, subcarriers)
        record = source_record(profile, entry)
        reference = np.array([complex(*pair) for pair in record["reference"]["values"][0]])
        difference = float(np.max(np.abs(reference - np.tile(sequence.astype(np.complex128), len(elements) // pilots))))
        if not difference <= tolerance:
            raise SourceStageError(f"the sequence of the pin's generator differs from the sequence of the source module "
                                   f"by {difference:.3g}, beyond the tolerance {tolerance:g}")
        rows, columns = np.array(elements, dtype=np.int64).T
        occupied = np.zeros(x.shape, dtype=bool)
        occupied[rows, columns] = True
        on_mask = x[rows, columns]
        if not np.array_equal(on_mask.view("<f4"), np.tile(sequence, len(elements) // pilots).view("<f4")) \
                or np.count_nonzero(x[~occupied]):
            raise SourceStageError("the transmit grid does not hold the sequence of the generator on the mask and zero "
                                   "on every other element")
        unity = report["unity"]
        missing = [name for name in backends if name not in unity]
        failed = [name for name in backends if name in unity and not unity[name]["passed"]]
        if missing or failed:
            raise SourceStageError(
                f"the unity channel was not run on the backend {missing[0]}" if missing else
                f"on the unity channel the backend {failed[0]} did not report a time alignment of zero within its "
                f"resolution and equal coefficients: {unity[failed[0]]['reason']}")
    except (KeyError, TypeError, IndexError) as error:
        raise SourceStageError(f"the report of the fixture is incomplete: {error!r}") from None
    store = directory / STORE
    store.mkdir()
    x_ref = replay.write_complex(store / "x.npy", (1, cells.SYMBOLS_PER_SLOT, subcarriers),
                                 [complex(value) for value in x.reshape(-1)])
    mask_ref = replay.write_index(store / "mask_index.npy", elements)
    source_path = write_json(directory / "source.json", record)
    return {
        "schema": FIXTURE_SCHEMA, "source": srs.NAME, "cell": profile["cell"], "entry": "default",
        "configuration": entry["configuration"], "slot": entry["slot"], "information": info,
        "mask": {"sha256": digest, "elements": len(elements), "written_by": report["mask"]["written_by"],
                 "equals": ["the mask of ocudu_cuda_isac.sensing.sources.srs", "the segments of the cell profile"]},
        "sequence": {"generator": report["sequence"]["generator"], "sha256": files[SEQUENCE_FILE]["sha256"],
                     "largest_difference_to_the_source_module": difference, "tolerance": tolerance},
        "x": {"native": {"path": str((directory / X_FILE).resolve()), "sha256": files[X_FILE]["sha256"]}, **x_ref},
        "active": mask_ref, "source_record": replay.file_ref(source_path),
        "unity": {name: {"passed": unity[name]["passed"], "estimate": unity[name]["estimate"],
                         "largest_coefficient_difference": unity[name]["largest_coefficient_difference"]}
                  for name in backends},
        "acceleration_available": report["acceleration_available"], "report_sha256": replay.sha256_file(directory / NATIVE_REPORT)}


# ---------------------------------------------------------------- plans
def occasion_id(cell):
    """The name of the one grant of a channel plan: the occasion of the default entry of a cell."""
    return f"srs-{cell}-default"


def channel_plan(run_id, rows, profile, fixture):
    """The grid-apply-plan/v1 of one run: the entries of rows, both members of each pair, every occasion.

    rows are rows of a split table (ocudu_cuda_isac.episodes.domain_matrix.table_of), whose entry
    manifests were verified against the set. The one grant of the plan is the SRS occasion: its
    transmit grid and its occupied elements are those of the bound fixture, and its record is the
    source record. One run holds one grid gain.
    """
    if not rows:
        raise SourceStageError("a run replays at least one entry")
    entry = profile["sources"][srs.NAME]
    pattern, carrier = profile["tdd"]["pattern"], profile["carrier"]
    grant = occasion_id(profile["cell"])
    sources, opportunities, gain, power = [], [], None, None
    for row in rows:
        directory = Path(row["directory"])
        manifest = read_json(directory / "manifest.json")
        try:
            entry_gain, entry_power = replay.entry_calibration(manifest)
        except replay.GridApplyError as error:
            raise SourceStageError(f"the entry {row['episode_id']}: {error}") from None
        if gain is None:
            gain, power = entry_gain, entry_power
        elif entry_gain != gain:
            raise SourceStageError(f"two gains in one run: {gain!r} and {entry_gain!r} (episode {row['episode_id']})")
        recorded = {case["id"]: case for case in manifest["cases"]}
        for case in sorted(episodes.CASES):
            realization = recorded[case]["realization_id"]
            sources.append({
                "realization_id": realization,
                "h": {"path": str(directory / episodes.FILES[case]), "sha256": manifest["files"][episodes.FILES[case]]["sha256"]},
                "w": {"path": str(directory / episodes.FILES["w"]), "sha256": manifest["files"][episodes.FILES["w"]]["sha256"]},
                "entry": {"episode_id": row["episode_id"], "grid_gain": entry_gain, "reference_power": entry_power}})
            for item in manifest["opportunities"]:
                if item["slot"] % len(pattern) != entry["slot"]:
                    raise SourceStageError(f"the entry {row['episode_id']} holds an opportunity on slot {item['slot']}, "
                                           f"which is no slot of the SRS occasion, slot {entry['slot']} of a period")
                opportunities.append({"opportunity_id": f"{realization}.{item['index']:04d}",
                                      "realization_id": realization, "index": item["index"], "grant_id": grant,
                                      "sfn": item["sfn"], "slot": item["slot"]})
    plan = {"schema": replay.PLAN_SCHEMA, "run_id": run_id, "access": "offline_stimulus",
            "carrier": {"rx_ports": profile["antennas"]["rx_ports"], "tx_ports": 1, "symbols": cells.SYMBOLS_PER_SLOT,
                        "subcarriers": cells.SUBCARRIERS_PER_RB * carrier["grid_size_rb"]},
            "gain": {"value": gain, "source": "entry", "reference_power": power,
                     "rule": "calibration.grid_gain of the entry, 1 / sqrt(reference_power); " + replay.RULE},
            "grants": [{"grant_id": grant, "record_sha256": fixture["source_record"]["sha256"], "slot": entry["slot"],
                        "x": {key: fixture["x"][key] for key in ("path", "sha256")}, "active": [fixture["active"]]}],
            "sources": sources, "opportunities": opportunities}
    try:
        return replay.check_plan(plan)
    except replay.GridApplyError as error:
        raise SourceStageError(f"the channel plan of {run_id} is refused: {error}") from None


def stage_plan(run_id, channel_ref, profile, fixture, backends, tolerance):
    """The srs-stage-plan/v1 of one run of srs_stage."""
    carrier = profile["carrier"]
    return {"schema": STAGE_PLAN_SCHEMA, "run_id": run_id, "channel": channel_ref,
            "source": {key: fixture["source_record"][key] for key in ("path", "sha256")},
            "carrier": {"scs_khz": carrier["scs_khz"], "grid_size_rb": carrier["grid_size_rb"]},
            "configuration": fixture["configuration"], "rx_ports": list(range(profile["antennas"]["rx_ports"])),
            "backends": list(backends), "tolerance": {"sequence": tolerance}}


# ---------------------------------------------------------------- one run of the tool
class Part:
    """What one run of srs_stage left in a directory, with its plans beside it.

    directory holds channel-plan.json, plan.json and out/ with the report and the four files of
    the tool. verify computes every hash again; without it the sizes are compared.
    """

    def __init__(self, directory, verify=True):
        self.directory = Path(directory)
        self.out = self.directory / "out"
        self.plan = read_json(self.directory / STAGE_PLAN)
        self.channel = read_json(self.directory / CHANNEL_PLAN)
        self.report = report = read_json(self.out / NATIVE_REPORT)
        if report.get("schema") != NATIVE_SCHEMA:
            raise SourceStageError(f"{self.out / NATIVE_REPORT} is no {NATIVE_SCHEMA} report")
        try:
            if report["plan_sha256"] != replay.sha256_file(self.directory / STAGE_PLAN) \
                    or report["channel_plan_sha256"] != replay.sha256_file(self.directory / CHANNEL_PLAN) \
                    or report["channel_plan_sha256"] != self.plan["channel"]["sha256"]:
                raise SourceStageError(f"{self.directory}: the report of the tool names other plans than those beside it")
            self.count = report["opportunities"]
            if self.count != len(self.channel["opportunities"]):
                raise SourceStageError(f"{self.directory}: the tool reports {self.count} occasions and the channel plan "
                                       f"holds {len(self.channel['opportunities'])}")
            for name in OUTPUTS:
                path, entry = self.out / name, report["files"][name]
                if path.stat().st_size != entry["bytes"] or (verify and replay.sha256_file(path) != entry["sha256"]):
                    raise SourceStageError(f"{path} differs from the size or the hash that the report of the tool binds")
            self.o1_shape = tuple(report["files"][O1_FILE]["shape"])
            self.o2_shape = tuple(report["files"][O2_FILE]["shape"])
            self.backends = list(self.plan["backends"])
        except (KeyError, TypeError, OSError) as error:
            raise SourceStageError(f"{self.directory}: the run of the tool is incomplete: {error!r}") from None
        self._o1 = self._o2 = self._valid = self._lines = None

    @property
    def o1(self):
        """The stored grid of the SRS symbols: [occasion, rx_port, srs_symbol, subcarrier], mapped."""
        if self._o1 is None:
            self._o1 = np.memmap(self.out / O1_FILE, dtype="<c8", mode="r", shape=self.o1_shape)
        return self._o1

    @property
    def o2(self):
        """The least squares on the comb: [occasion, rx_port, srs_symbol, pilot], mapped."""
        if self._o2 is None:
            self._o2 = np.memmap(self.out / O2_FILE, dtype="<c8", mode="r", shape=self.o2_shape)
        return self._o2

    @property
    def valid(self):
        if self._valid is None:
            self._valid = np.memmap(self.out / VALID_FILE, dtype=np.uint8, mode="r", shape=self.o2_shape)
        return self._valid

    @property
    def lines(self):
        """The lines of estimates.jsonl, one per occasion, in the order of the channel plan."""
        if self._lines is None:
            with open(self.out / ESTIMATES_FILE, encoding="ascii") as stream:
                self._lines = [json.loads(line) for line in stream]
            planned = self.channel["opportunities"]
            if len(self._lines) != len(planned) or any(
                    line["sequence"] != index or line["opportunity_id"] != planned[index]["opportunity_id"]
                    for index, line in enumerate(self._lines)):
                raise SourceStageError(f"{self.out / ESTIMATES_FILE} does not hold one line for each occasion of the "
                                       "channel plan, in its order")
        return self._lines

    def close(self):
        self._o1 = self._o2 = self._valid = None


def _stimulus(channel):
    """The arrays of a channel plan: the gain, the transmit grid, and for each occasion its entry, case and index."""
    owner, entries = {}, {}
    names = {name: case for case, name in episodes.FILES.items() if case in episodes.CASES}
    for source in channel["sources"]:
        path = Path(source["h"]["path"])
        entries.setdefault(str(path.parent), views.Entry(path.parent))
        owner[source["realization_id"]] = (str(path.parent), names[path.name], source["entry"]["episode_id"])
    x = views.transmit_grid(channel["grants"][0]["x"]["path"])
    return channel["gain"]["value"], x, owner, entries


def control(part, information, reference):
    """O1 and O2 of every occasion of a part, formed again offline and compared element for element.

    O1 is bf16(single(g (H X + W))) on the SRS symbols of every receive port, over the whole
    carrier, and O2 its least squares on the comb: ocudu_cuda_isac.episodes.stage_views, the
    array forms of the accepted channel application and of the accepted pilot least squares. A
    difference of one bit is counted. Returns the counts, and the stored channel on the comb is
    kept out of them: fidelity() reads it.
    """
    gain, x, owner, entries = _stimulus(part.channel)
    start, symbols = part.plan["configuration"]["start_symbol"], part.plan["configuration"]["nof_symbols"]
    comb = information["mapping_initial_subcarrier"] + information["comb_size"] * np.arange(information["sequence_length"])
    counted = {"occasions": 0, "o1": {"elements": 0, "differ": 0, "occasions_that_differ": 0},
               "o2": {"elements": 0, "differ": 0, "occasions_that_differ": 0, "valid": 0, "validity_differs": 0}}
    pilots = information["sequence_length"]
    try:
        for index, item in enumerate(part.channel["opportunities"]):
            directory, case, _ = owner[item["realization_id"]]
            entry = entries[directory]
            h = entry.h(case, item["index"])[:, start:start + symbols, :]
            w = entry.w(item["index"])[:, start:start + symbols, :]
            formed = views.grid_values(h, x[start:start + symbols, :][None, :, :], w, gain)
            stored = np.asarray(part.o1[index])
            wrong = int(np.count_nonzero(formed.view("<u4") != stored.view("<u4")))
            counted["o1"]["elements"] += formed.size
            counted["o1"]["differ"] += wrong
            counted["o1"]["occasions_that_differ"] += wrong > 0
            squares, valid = views.least_squares(stored[:, :, comb], reference.reshape(symbols, pilots)[None, :, :])
            kept, kept_valid = np.asarray(part.o2[index]), np.asarray(part.valid[index]).astype(bool)
            wrong = int(np.count_nonzero(squares.view("<u4") != kept.view("<u4")))
            counted["o2"]["elements"] += squares.size
            counted["o2"]["differ"] += wrong
            counted["o2"]["occasions_that_differ"] += wrong > 0
            counted["o2"]["valid"] += int(np.count_nonzero(kept_valid))
            counted["o2"]["validity_differs"] += int(np.count_nonzero(valid != kept_valid))
            counted["occasions"] += 1
    finally:
        for entry in entries.values():
            entry.close()
    return counted


def _spread(values):
    """Nearest-rank quantiles of a list of numbers, as the native core forms them."""
    values = sorted(float(value) for value in values)
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p99": None, "max": None}

    def rank(quantile):
        return values[min(len(values) - 1, max(0, math.ceil(quantile * len(values)) - 1))]

    return {"count": len(values), "mean": sum(values) / len(values), "p50": rank(0.5), "p99": rank(0.99), "max": values[-1]}


def check_estimate(found, ports):
    """Why an estimate of one backend is not one that the estimator produced, or None where it is."""
    if not isinstance(found, dict) or found.get("produced") is not True:
        return "the estimator produced no estimate: the forced device path dropped it"
    if set(found) != set(ESTIMATE_FIELDS) | {"produced"}:
        return "the estimate does not hold the fields that the estimator of the pin returns"
    values = found["coefficients"]
    if not isinstance(values, list) or len(values) != ports or any(
            not isinstance(pair, list) or len(pair) != 2 or any(type(part) not in (int, float) for part in pair)
            for pair in values):
        return f"the estimate does not hold one wideband coefficient for each of the {ports} receive ports"
    if any(type(found[key]) not in (int, float) or not math.isfinite(found[key])
           for key in ("epre_db", "rsrp_db", "noise_variance", "time_alignment_s", "resolution_s")):
        return "a field of the estimate is not a finite number"
    if not found["resolution_s"] > 0 or not found["noise_variance"] >= 0:
        return "the estimate holds no resolution of its time alignment, or a negative noise variance"
    return None


def noise_deviation(found):
    """The deviation the pin divided its coefficients by, from the fields it returns (srs_core noise_deviation)."""
    summed = 10.0 ** (found["rsrp_db"] / 10.0) * len(found["coefficients"])
    return max(math.sqrt(found["noise_variance"]), math.sqrt(summed) * cs.NOISE_FLOOR_RATIO)


def wideband(squares, found, information, scs_hz):
    """The wideband coefficients that the least squares on the comb gives with the time alignment of an estimate.

    The estimator of the pin compensates the phase of its time alignment across the comb and
    takes the mean: c[rx] = mean over n of H[rx, n] exp(j (n p + p k0 / K)) with
    p = 2 pi TA scs K, K the comb and k0 its first subcarrier, in the unit of the grid. It then
    divides by its noise deviation. squares is [rx, pilot] of one symbol.
    """
    comb, first = information["comb_size"], information["mapping_initial_subcarrier"]
    step = 2.0 * math.pi * found["time_alignment_s"] * scs_hz * comb
    phase = np.exp(1j * (np.arange(squares.shape[-1]) * step + step * first / comb))
    return (np.asarray(squares, dtype=np.complex128) * phase).mean(axis=-1)


def evidence(part, information, scs_hz, tolerance):
    """What the estimator of the pin returned for the occasions of a part.

    For each backend: the estimates it produced, and for each of them the wideband coefficients
    in the unit of the grid against the mean of the least squares on the comb, compensated with
    the time alignment that the same estimate reports. Beside two backends: how far the device
    path lies from the host path, by the quantities of the pin's own comparison.
    """
    ports = part.o2_shape[1]
    made = {name: {"occasions": 0, "produced": 0, "problems": [], "wideband": {"compared": 0, "beyond": 0, "relative": []},
                   "time_alignment_s": [], "resolution_s": set(), "noise_variance": [], "rsrp_db": []}
            for name in part.backends}
    pair = {"occasions": 0, "within": 0, "coefficients_relative": [], "epre_db": [], "rsrp_db": [],
            "noise_variance_relative": [], "time_alignment_s": []} if len(part.backends) == 2 else None
    for index, line in enumerate(part.lines):
        found = line["estimates"]
        squares = None
        for name in part.backends:
            entry, item = made[name], found.get(name)
            entry["occasions"] += 1
            problem = check_estimate(item, ports)
            if problem:
                if len(entry["problems"]) < 3:
                    entry["problems"].append(f"occasion {line['opportunity_id']}: {problem}")
                continue
            entry["produced"] += 1
            if squares is None:
                squares = np.asarray(part.o2[index][:, 0, :])
            expected = wideband(squares, item, information, scs_hz)
            got = np.array([complex(*value) for value in item["coefficients"]]) * noise_deviation(item)
            scale = float(np.max(np.abs(expected)))
            relative = float(np.max(np.abs(got - expected)) / scale) if scale > 0 else math.inf
            entry["wideband"]["compared"] += 1
            entry["wideband"]["beyond"] += not relative <= tolerance
            entry["wideband"]["relative"].append(relative)
            entry["time_alignment_s"].append(item["time_alignment_s"])
            entry["resolution_s"].add(item["resolution_s"])
            entry["noise_variance"].append(item["noise_variance"])
            entry["rsrp_db"].append(item["rsrp_db"])
        if pair is not None:
            first, second = (found.get(name) for name in part.backends)
            if check_estimate(first, ports) or check_estimate(second, ports):
                continue
            a = np.array([complex(*value) for value in first["coefficients"]])
            b = np.array([complex(*value) for value in second["coefficients"]])
            reference = float(np.sqrt(np.sum(np.abs(b) ** 2)))
            deltas = {"coefficients_relative": float(np.sqrt(np.sum(np.abs(a - b) ** 2)) / reference) if reference > 0 else math.inf,
                      "epre_db": abs(first["epre_db"] - second["epre_db"]), "rsrp_db": abs(first["rsrp_db"] - second["rsrp_db"]),
                      "noise_variance_relative": abs(first["noise_variance"] - second["noise_variance"])
                      / max(abs(second["noise_variance"]), 1e-12),
                      "time_alignment_s": abs(first["time_alignment_s"] - second["time_alignment_s"])}
            pair["occasions"] += 1
            pair["within"] += all(deltas[key] <= PIN_TOLERANCES[key] for key in PIN_TOLERANCES)
            for key, value in deltas.items():
                pair[key].append(value)
    return made, pair


def merge_evidence(parts, backends, tolerance):
    """The evidence of every part of a cell as one record: counts summed, distributions formed once."""
    record = {"backends": {}, "between_backends": None, "wideband_tolerance": tolerance}
    for name in backends:
        entries = [made[name] for made, _ in parts]
        relative = [value for entry in entries for value in entry["wideband"]["relative"]]
        alignment = [value for entry in entries for value in entry["time_alignment_s"]]
        record["backends"][name] = {
            "occasions": sum(entry["occasions"] for entry in entries), "produced": sum(entry["produced"] for entry in entries),
            "problems": [text for entry in entries for text in entry["problems"]][:3],
            "wideband": {"compared": sum(entry["wideband"]["compared"] for entry in entries),
                         "beyond_tolerance": sum(entry["wideband"]["beyond"] for entry in entries),
                         "relative_difference": _spread(relative)},
            "time_alignment_ns": _spread([1e9 * value for value in alignment]),
            "time_alignment_resolution_ns": sorted(1e9 * value for entry in entries for value in entry["resolution_s"])[:4],
            "noise_variance": _spread([value for entry in entries for value in entry["noise_variance"]]),
            "rsrp_db": _spread([value for entry in entries for value in entry["rsrp_db"]])}
    pairs = [pair for _, pair in parts if pair is not None]
    if pairs:
        record["between_backends"] = {
            "first": backends[0], "second": backends[1], "occasions": sum(pair["occasions"] for pair in pairs),
            "within_the_tolerances_of_the_pin": sum(pair["within"] for pair in pairs), "tolerances": dict(PIN_TOLERANCES),
            "note": "the tolerances are those of the pin's own comparison of its two paths, declared there at 45 dB on "
                    "a flat channel. They are recorded beside these occasions and are no expectation of this step",
            **{key: _spread([value for pair in pairs for value in pair[key]]) for key in PIN_TOLERANCES}}
    return record


def fidelity(part, information, rows_by_episode):
    """The least squares against the stored channel on the comb, as error power over channel power.

    Returns {noise level: [error power, channel power, occasions]} over the occasions of a part.
    The stored channel enters the grid as g H: the unit of every stage of this study.
    """
    gain, _, owner, entries = _stimulus(part.channel)
    start = part.plan["configuration"]["start_symbol"]
    comb = information["mapping_initial_subcarrier"] + information["comb_size"] * np.arange(information["sequence_length"])
    made = {}
    try:
        for index, item in enumerate(part.channel["opportunities"]):
            directory, case, episode = owner[item["realization_id"]]
            truth = views.scaled_channel(entries[directory].h(case, item["index"])[:, start, :][:, comb], gain)
            squares = np.asarray(part.o2[index][:, 0, :])
            level = str(rows_by_episode[episode]["condition"]["snr_db"])
            entry = made.setdefault(level, [0.0, 0.0, 0])
            entry[0] += float(np.sum(np.abs(squares.astype(np.complex128) - truth) ** 2))
            entry[1] += float(np.sum(np.abs(truth.astype(np.complex128)) ** 2))
            entry[2] += 1
    finally:
        for entry in entries.values():
            entry.close()
    return made


def merge_fidelity(parts):
    made = {}
    for part in parts:
        for level, (error, power, count) in part.items():
            entry = made.setdefault(level, [0.0, 0.0, 0])
            entry[0], entry[1], entry[2] = entry[0] + error, entry[1] + power, entry[2] + count
    return {level: {"occasions": count, "error_db": 10.0 * math.log10(error / power) if error > 0 and power > 0 else None}
            for level, (error, power, count) in sorted(made.items(), key=lambda item: float(item[0]))}


# ---------------------------------------------------------------- what a chain may read of a replay
def replayed(part, owner_rows):
    """The occasions of a part that every backend of the step estimated: a set of (episode, opportunity index)."""
    episode_of = {source["realization_id"]: source["entry"]["episode_id"] for source in part.channel["sources"]}
    whole = {}
    for line in part.lines:
        produced = all((line["estimates"].get(name) or {}).get("produced") is True for name in part.backends)
        key = (episode_of[line["realization_id"]], line["index"])
        whole[key] = whole.get(key, True) and produced
    return {key for key, both in whole.items() if both and key[0] in owner_rows}
