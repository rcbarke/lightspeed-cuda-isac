"""The evaluator of the six further sources (implementation index I-09, selector channel_sources).

A lean pass of Sprint 6.9. What stands between a research set of the further sources and the
rows of ocudu_cuda_isac.evaluation.further_sources:

  fixture   the transmit grid of every occasion of a source, as the native tool source_fixture
            wrote it with the generator of the pinned source: bound by hash, its mask held
            against the source module and the cell profile, element for element, and its values
            against the second implementation in ocudu_cuda_isac.sensing.sources.further
  replay    offline and in Python. For every occasion the received elements are the stored
            channel times the reference plus the noise of the set, times the grid gain of the
            entry, stored as the grid of the pin stores a value, complex bf16; then the least
            squares on the reference. Both are the array forms of the accepted channel
            application and of the accepted pilot least squares (episodes.stage_views)
  Part      what a part of a replay kept: O1 and O2 on the reference elements, by hash
  windows   the occasions as windows of the delay-Doppler chain, through the feature stream that
            Sprint 3.3 accepted: the comb that the study names, one occasion per TDD period, and
            for the oracle row the stored channel on that comb

A downlink source is observed at the position of the UE through one receive plane: the stored
channel of one array element, by reciprocity. No receiver of a UE runs, and every row of such a
source carries the label simulated_reception.

The record definition of the observer holds one source code, that of the PUSCH DM-RS. A view
record of this module carries it, as the layout asks, and the specification and the row name
the source: a code of its own is the work of a native unit, which this step does not have.

Evaluator only: this module reads the stored channel and the labels of a set. NumPy on the CPU.
Nothing here launches a process: scripts/further_sources.py does.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ..evaluation import further_sources as fs
from ..sensing import features
from ..sensing import obs
from ..sensing.sources import further
from . import cell as cells
from . import channel_sources as kept
from . import episode as episodes
from . import stage_views as views

FIXTURE_CONFIG_SCHEMA = "source-fixture-config/v1"
FIXTURE_NATIVE_SCHEMA = "source-fixture-native/v1"
FIXTURE_SCHEMA = "source-fixture/v1"
PART_SCHEMA = "further-source-part/v1"
NATIVE_REPORT = "native.json"
O1_FILE, O2_FILE, VALID_FILE, OCCASIONS_FILE, PART_FILE = "o1.c64", "o2.c64", "o2_valid.u8", "occasions.jsonl", "part.json"
OUTPUTS = (O1_FILE, O2_FILE, VALID_FILE, OCCASIONS_FILE)
STAGE_CODE = {name: code for code, name in obs.STAGES.items()}["O2"]
LAYOUT_CODE = {name: code for code, name in obs.LAYOUTS.items()}[views.VIEW_LAYOUT]
DTYPE_CODE = {name: code for code, name in obs.DTYPES.items()}[views.VIEW_DTYPE]
SOURCE_CODE = {name: code for code, name in obs.SOURCES.items()}["pusch_dmrs"]
TIME_CODE = {name: code for code, name in obs.TIME_UNITS.items()}["tc"]
EVIDENCE_CODE = {name: code for code, name in obs.EVIDENCE.items()}["audit"]
LS_STEP = {name: bit for bit, name in obs.STEPS.items()}["pilot_ls"]
MOVING, QUIET = "moving", "quiet"
QUIET_REASON = "the view holds no finite power outside the static column"  # the answer of the stream, word for word

SourceStageError = kept.SourceStageError
read_json, write_json, table_of, spread = kept.read_json, kept.write_json, kept.table_of, kept.spread


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def slots_per_frame(profile):
    return further.slots_per_frame(profile["carrier"]["scs_khz"])


def occasion_slots(profile, source):
    """The slots of a frame in which an occasion of the default entry of a source lies."""
    entry, frame = profile["sources"][source], slots_per_frame(profile)
    if frame % entry["period_slots"]:
        raise SourceStageError(f"the period of {source}, {entry['period_slots']} slots, does not divide a frame: the "
                               "occasions of a frame would differ from frame to frame")
    return list(range(entry["slot"], frame, entry["period_slots"]))


# ---------------------------------------------------------------- the fixture
def fixture_config(profile, source):
    """The source-fixture-config/v1 object that source_fixture reads: one source of one cell."""
    carrier, entry = profile["carrier"], profile["sources"][source]
    return {"schema": FIXTURE_CONFIG_SCHEMA, "cell": profile["cell"], "scs_khz": carrier["scs_khz"],
            "grid_size_rb": carrier["grid_size_rb"], "rx_ports": profile["antennas"]["rx_ports"],
            "sources": [{"source": source, "slots": occasion_slots(profile, source),
                         "configuration": entry["configuration"]}]}


def transmit_grid(path, profile):
    """A transmit grid of the tool: complex64 [symbol, subcarrier] of one port."""
    subcarriers = cells.SUBCARRIERS_PER_RB * profile["carrier"]["grid_size_rb"]
    values = np.fromfile(path, dtype="<c8")
    if values.size != cells.SYMBOLS_PER_SLOT * subcarriers:
        raise SourceStageError(f"{path} holds {values.size} complex values, not the grid of a slot")
    return values.reshape(cells.SYMBOLS_PER_SLOT, subcarriers)


def bind_fixture(directory, profile, source):
    """Bind what source_fixture wrote for one source in directory. Returns the source-fixture/v1 record.

    Held, each before anything is replayed: the mask that the generator filled is that of the
    source module and of the segments of the cell profile, by element and by digest; no source
    of the cell claims an element of another; the transmit grid holds on the mask the values of
    the second implementation as the grid of the pin stores them, with none that differs, and
    zero elsewhere; and for a source that the pin receives and does not generate, its receiver
    proved the reference on the unity channel. Refused with the first difference.
    """
    directory = Path(directory)
    report = read_json(directory / NATIVE_REPORT)
    wanted = fixture_config(profile, source)
    entry, grid_rb = profile["sources"][source], profile["carrier"]["grid_size_rb"]
    if report.get("schema") != FIXTURE_NATIVE_SCHEMA:
        raise SourceStageError(f"{directory / NATIVE_REPORT} is no {FIXTURE_NATIVE_SCHEMA} report")
    try:
        if report["carrier"]["grid_size_rb"] != grid_rb or report["carrier"]["scs_khz"] != wanted["scs_khz"] \
                or report["rx_ports"] != wanted["rx_ports"] or len(report["sources"]) != 1 \
                or report["sources"][0]["source"] != source \
                or report["sources"][0]["configuration"] != entry["configuration"]:
            raise SourceStageError("the fixture was written for another source, entry or cell than the one it is bound to")
        elements = further.mask(source, entry["configuration"], grid_rb)
        digest = further.mask_sha256(elements)
        if digest != cells.mask_sha256(entry) or [tuple(item) for item in elements] != cells.source_elements(entry):
            raise SourceStageError(f"the mask of the source module differs from the segments of the entry {source} in "
                                   "the cell profile: the source is refused before anything is replayed")
        further.claims({name: (profile["sources"][name]["slot"], cells.source_elements(profile["sources"][name]))
                        for name in cells.SOURCES})
        rows, columns = np.array(elements, dtype=np.int64).T
        occasions, largest, proofs = {}, 0.0, {}
        made = report["sources"][0]
        if [item["slot"] for item in made["occasions"]] != wanted["sources"][0]["slots"]:
            raise SourceStageError("the fixture does not hold one occasion for each slot of a frame that the entry names")
        for item in made["occasions"]:
            slot, path = item["slot"], directory / item["x"]["file"]
            if item["mask"]["sha256"] != digest or item["mask"]["elements"] != len(elements):
                raise SourceStageError(f"the mask that the generator of the pin filled in slot {slot}, "
                                       f"{item['mask']['elements']} elements {item['mask']['sha256'][:16]}, differs from "
                                       f"the mask of the cell profile, {len(elements)} elements {digest[:16]}: the "
                                       "source is refused before anything is replayed")
            if sha256_file(path) != item["x"]["sha256"]:
                raise SourceStageError(f"{path.name} does not have the hash that the report of the fixture binds")
            x = transmit_grid(path, profile)
            occupied = np.zeros(x.shape, dtype=bool)
            occupied[rows, columns] = True
            second = further.occasion(source, entry["configuration"], slot, grid_rb, profile["carrier"]["scs_khz"])
            ideal = np.array([value for _, _, value in second]).astype("<c8")
            expected = np.array([further.stored(value) for _, _, value in second]).astype("<c8")
            on_mask = x[rows, columns]
            differ = int(np.count_nonzero(on_mask != expected))
            if differ or np.count_nonzero(x[~occupied]):
                raise SourceStageError(f"the transmit grid of {source} in slot {slot} does not hold the values of the "
                                       f"source module on the mask and zero on every other element: {differ} of "
                                       f"{len(elements)} values differ")
            if not np.all(np.abs(on_mask) > 0):
                raise SourceStageError(f"a configured element of {source} has zero reference power")
            largest = max(largest, float(np.max(np.abs(ideal.astype(np.complex128) - on_mask))))
            occasions[str(slot)] = {"slot": slot, "path": str(path.resolve()), "sha256": item["x"]["sha256"],
                                    "bytes": item["x"]["bytes"], "values_that_differ": differ}
            if item["unity"] is not None:
                proofs[str(slot)] = item["unity"]
        uplink = entry["link_direction"] == "uplink"
        if uplink != bool(proofs) or any(proof.get("passed") is not True for proof in proofs.values()) \
                or (uplink and len(proofs) != len(occasions)):
            failed = next((proof for proof in proofs.values() if proof.get("passed") is not True), None)
            raise SourceStageError(
                f"the receiver of the pin did not prove the reference of {source} on the unity channel"
                + (f": {failed.get('reason')}" if failed else ": the fixture holds no proof of an occasion"))
    except (KeyError, TypeError, IndexError, further.SourceError) as error:
        if isinstance(error, further.SourceError):
            raise SourceStageError(str(error)) from None
        raise SourceStageError(f"the report of the fixture is incomplete: {error!r}") from None
    record = further.builder(source)({"scs_khz": profile["carrier"]["scs_khz"], "sfn": 0,
                                      "slot": wanted["sources"][0]["slots"][0], "grid_size_rb": grid_rb,
                                      "configuration": entry["configuration"]})
    source_path = write_json(directory / "source.json", record)
    first = next(iter(proofs.values()), None)
    return {
        "schema": FIXTURE_SCHEMA, "source": source, "cell": profile["cell"], "entry": "default",
        "configuration": entry["configuration"], "slot": entry["slot"], "slots_of_a_frame": wanted["sources"][0]["slots"],
        "slot_dependent": further.slot_dependent(source),
        "mask": {"sha256": digest, "elements": len(elements), "symbols": sorted({symbol for symbol, _ in elements}),
                 "written_by": made["generator"],
                 "equals": ["the mask of ocudu_cuda_isac.sensing.sources.further", "the segments of the cell profile"]},
        "values": {"generator": made["generator"], "storage": report["storage"], "values_that_differ": 0,
                   "largest_rounding_of_the_grid": largest,
                   "rule": "every element of the mask holds the value of the second implementation as the grid of the "
                           "pin stores it, complex bf16; the largest rounding is the distance of a stored value from "
                           "the value of the sequence in single precision"},
        "x": occasions, "source_record": {"path": str(source_path.resolve()), "sha256": sha256_file(source_path)},
        "proof": None if first is None else {
            "passed": True, "estimator": first["estimator"], "channel": first["channel"], "rx_ports": first["rx_ports"],
            "largest_difference_to_one": max(proof["largest_difference_to_one"] for proof in proofs.values()),
            "largest_time_alignment_s": max(proof["largest_time_alignment_s"] for proof in proofs.values()),
            "tolerance": first["tolerance"], "occasions": len(proofs)},
        "report_sha256": sha256_file(directory / NATIVE_REPORT)}


class Reference:
    """The transmit grid of a bound source on its mask, for each slot of a frame that holds an occasion."""

    def __init__(self, fixture, profile, verify=True):
        self.source, self.fixture = fixture["source"], fixture
        entry = profile["sources"][self.source]
        self.elements = further.mask(self.source, entry["configuration"], profile["carrier"]["grid_size_rb"])
        self.rows, self.columns = np.array(self.elements, dtype=np.int64).T
        self.slot, self.period = entry["slot"], entry["period_slots"]
        self.values = {}
        for key, item in fixture["x"].items():
            if verify and sha256_file(item["path"]) != item["sha256"]:
                raise SourceStageError(f"{item['path']} does not have the hash that the fixture binds")
            self.values[int(key)] = np.ascontiguousarray(transmit_grid(item["path"], profile)[self.rows, self.columns])

    def of_slot(self, slot):
        if slot not in self.values:
            raise SourceStageError(f"the fixture of {self.source} holds no occasion in slot {slot} of a frame")
        return self.values[slot]


# ---------------------------------------------------------------- the occasions of an entry
def occasions_of(row, reference, tdd_period):
    """The occasions of one source in one entry: [(opportunity index, sfn, slot of the frame)], one per period.

    The entry holds every traced slot of every period. The occasions of a source are the
    opportunities on its slot of the TDD period, in the order of the set.
    """
    manifest = read_json(Path(row["directory"]) / "manifest.json")
    found = [(item["index"], item["sfn"], item["slot"]) for item in manifest["opportunities"]
             if item["slot"] % tdd_period == reference.slot]
    if len(found) != row["periods"]:
        raise SourceStageError(f"the entry {row['episode_id']} holds {len(found)} opportunities on slot {reference.slot} "
                               f"of a period and {row['periods']} periods: the occasions of {reference.source} are not "
                               "one per period")
    return found


def received(entry, case, index, slot, reference, planes, gain):
    """O1 and O2 of one occasion: (stored values [plane, pilot], least squares [plane, pilot], valid).

    Y = bf16(single(g (H X + W))) on the reference elements, then H = Y conj(X) / |X|^2:
    views.grid_values and views.least_squares, operation by operation.
    """
    x = reference.of_slot(slot)
    h = np.asarray(entry.h(case, index)[:, reference.rows, reference.columns])[planes]
    w = np.asarray(entry.w(index)[:, reference.rows, reference.columns])[planes]
    stored = views.grid_values(h, x[None, :], w, gain)
    squares, valid = views.least_squares(stored, x[None, :])
    return stored, squares, valid, h


def replay_part(rows, reference, planes, tdd_period, directory):
    """Replay the occasions of some entries of one source and keep them in directory. Returns the part record.

    The order of the archive is that of rows, then of the members of a pair, then of the periods.
    The stored channel is read and not kept: the fidelity of the least squares against it is
    summed here, by noise level.
    """
    directory = Path(directory)
    directory.mkdir(parents=True)
    pilots, lines = len(reference.elements), []
    fidelity, count = {}, 0
    digests = {name: hashlib.sha256() for name in (O1_FILE, O2_FILE, VALID_FILE)}
    sizes = dict.fromkeys(digests, 0)
    streams = {name: open(directory / name, "wb") for name in digests}
    try:
        for row in rows:
            entry = views.Entry(Path(row["directory"]))
            try:
                found = occasions_of(row, reference, tdd_period)
                level = str(row["condition"]["snr_db"])
                for case in sorted(episodes.CASES):
                    for period, (index, sfn, slot) in enumerate(found):
                        stored, squares, valid, h = received(entry, case, index, slot, reference, planes, row["grid_gain"])
                        truth = views.scaled_channel(h, row["grid_gain"])
                        sums = fidelity.setdefault(level, [0.0, 0.0, 0])
                        sums[0] += float(np.sum(np.abs(squares.astype(np.complex128) - truth) ** 2))
                        sums[1] += float(np.sum(np.abs(truth.astype(np.complex128)) ** 2))
                        sums[2] += 1
                        for name, data in ((O1_FILE, stored.tobytes()), (O2_FILE, squares.tobytes()),
                                           (VALID_FILE, valid.astype(np.uint8).tobytes())):
                            streams[name].write(data)
                            digests[name].update(data)
                            sizes[name] += len(data)
                        lines.append({"sequence": count, "episode_id": row["episode_id"], "case": case, "period": period,
                                      "index": index, "sfn": sfn, "slot": slot,
                                      "realization_id": row["realizations"][case]})
                        count += 1
            finally:
                entry.close()
    finally:
        for stream in streams.values():
            stream.close()
    text = "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines).encode("ascii")
    (directory / OCCASIONS_FILE).write_bytes(text)
    files = {name: {"sha256": digests[name].hexdigest(), "bytes": sizes[name]} for name in digests}
    files[OCCASIONS_FILE] = {"sha256": hashlib.sha256(text).hexdigest(), "bytes": len(text)}
    return {"schema": PART_SCHEMA, "source": reference.source, "episodes": [row["episode_id"] for row in rows],
            "occasions": count, "planes": list(planes), "pilots": pilots, "shape": [count, len(planes), pilots],
            "files": files, "fidelity": fidelity}


class Part:
    """What one part of a replay kept, read as it was written: every hash is computed again."""

    def __init__(self, directory, verify=True):
        self.directory = Path(directory)
        self.record = record = read_json(self.directory / PART_FILE)
        if record.get("schema") != PART_SCHEMA:
            raise SourceStageError(f"{self.directory / PART_FILE} is no {PART_SCHEMA} record")
        try:
            for name in OUTPUTS:
                path, entry = self.directory / name, record["files"][name]
                if path.stat().st_size != entry["bytes"] or (verify and sha256_file(path) != entry["sha256"]):
                    raise SourceStageError(f"{path} differs from the size or the hash that the record of its part binds")
            self.shape = tuple(record["shape"])
            self.count = record["occasions"]
        except (KeyError, TypeError, OSError) as error:
            raise SourceStageError(f"{self.directory}: the part of the replay is incomplete: {error!r}") from None
        self._maps, self._lines = {}, None

    def _map(self, name, dtype):
        if name not in self._maps:
            self._maps[name] = np.memmap(self.directory / name, dtype=dtype, mode="r", shape=self.shape)
        return self._maps[name]

    @property
    def o1(self):
        return self._map(O1_FILE, "<c8")

    @property
    def o2(self):
        return self._map(O2_FILE, "<c8")

    @property
    def valid(self):
        return self._map(VALID_FILE, np.uint8)

    @property
    def lines(self):
        if self._lines is None:
            with open(self.directory / OCCASIONS_FILE, encoding="ascii") as stream:
                self._lines = [json.loads(line) for line in stream]
            if len(self._lines) != self.count or any(line["sequence"] != index for index, line in enumerate(self._lines)):
                raise SourceStageError(f"{self.directory / OCCASIONS_FILE} does not hold one line for each occasion, in "
                                       "its order")
        return self._lines

    def close(self):
        self._maps.clear()


def control(part, rows_by_episode, reference, planes):
    """O1 and O2 of every occasion of a part, formed again from the set and compared element for element."""
    counted = {"occasions": 0, "o1": {"elements": 0, "differ": 0}, "o2": {"elements": 0, "differ": 0, "validity_differs": 0}}
    entries = {}
    try:
        for index, line in enumerate(part.lines):
            row = rows_by_episode[line["episode_id"]]
            if line["episode_id"] not in entries:
                entries[line["episode_id"]] = views.Entry(Path(row["directory"]))
            stored, squares, valid, _ = received(entries[line["episode_id"]], line["case"], line["index"], line["slot"],
                                                 reference, planes, row["grid_gain"])
            kept_o1, kept_o2 = np.asarray(part.o1[index]), np.asarray(part.o2[index])
            counted["o1"]["elements"] += stored.size
            counted["o1"]["differ"] += int(np.count_nonzero(stored.view("<u4") != kept_o1.view("<u4")))
            counted["o2"]["elements"] += squares.size
            counted["o2"]["differ"] += int(np.count_nonzero(squares.view("<u4") != kept_o2.view("<u4")))
            counted["o2"]["validity_differs"] += int(np.count_nonzero(valid != np.asarray(part.valid[index]).astype(bool)))
            counted["occasions"] += 1
    finally:
        for entry in entries.values():
            entry.close()
    return counted


def merge_fidelity(parts):
    """The least squares against the stored channel, as error power over channel power, by noise level."""
    made = {}
    for part in parts:
        for level, (error, power, count) in part.items():
            entry = made.setdefault(level, [0.0, 0.0, 0])
            entry[0], entry[1], entry[2] = entry[0] + error, entry[1] + power, entry[2] + count
    return {level: {"occasions": count, "error_db": 10.0 * math.log10(error / power) if error > 0 and power > 0 else None}
            for level, (error, power, count) in sorted(made.items(), key=lambda item: float(item[0]))}


def flat_recovery(reference, planes, gains):
    """The unit vector of the card: least squares on a known flat channel recovers it.

    gains holds one complex gain for each plane. The received grid is formed without noise at a
    grid gain of one, stored as the grid stores it and divided by the reference. Returns the
    largest relative error over every plane, pilot and slot of the fixture: the rounding of the
    stored grid and nothing else.
    """
    worst = 0.0
    for slot in sorted(reference.values):
        x = reference.of_slot(slot)
        h = np.array(gains, dtype="<c8")[planes][:, None] * np.ones((1, x.size), dtype="<c8")
        stored = views.grid_values(h, x[None, :], np.zeros(h.shape, dtype="<c8"), 1.0)
        squares, valid = views.least_squares(stored, x[None, :])
        if not valid.all():
            raise SourceStageError(f"the least squares of {reference.source} on a flat channel is not finite")
        worst = max(worst, float(np.max(np.abs(squares.astype(np.complex128) - h) / np.abs(h))))
    return worst


# ---------------------------------------------------------------- the windows of the chain
def spec_of(cell, source, profile, view, chain, occasions, stage):
    """The window of the delay-Doppler chain on one source: one occasion per period, the window mean removed."""
    entry = profile["sources"][source]
    arm = "o0" if stage == fs.ORACLE_STAGE else "o2"
    try:
        return features.check_spec({
            "schema": features.SPEC_SCHEMA, "spec_id": f"ws-{fs.CELL_SHORT[cell]}-dd-{source}-w{occasions}-{arm}",
            "input": {"stage": "O2", "source": "pusch_dmrs", "layout": views.VIEW_LAYOUT, "dtype": views.VIEW_DTYPE},
            "radio": {"scs_khz": profile["carrier"]["scs_khz"], "period_slots": entry["period_slots"]},
            "sequence": {"slots_in_period": [entry["slot"]], "reference_symbols": list(range(len(view["symbols"])))},
            "window": {"periods": occasions, "hop_periods": occasions, "min_valid_fraction": chain["min_valid_fraction"]},
            "steps": {"cube": "comb_cube", "static": chain["static"], "delay": chain["delay"], "doppler": chain["doppler"],
                      "features": "dd_compact"},
            "view": {"delay_bins": chain["delay_bins"],
                     "doppler_grid": dict(chain["doppler_grid"]) if chain["doppler"] == "ndft" else None,
                     "floor_db": chain["floor_db"]}})
    except (features.FeaturesError, KeyError, TypeError) as error:
        raise SourceStageError(f"the window of the delay-Doppler chain on {source} at {cell} is refused: {error}") from None


def view_index(reference, view):
    """Where the elements of the view lie in the mask of a source: [symbol of the view][pilot] -> index of the mask."""
    place = {tuple(element): index for index, element in enumerate(reference.elements)}
    try:
        return np.array([[place[(symbol, view["first_subcarrier"] + view["step"] * pilot)] for pilot in range(view["count"])]
                         for symbol in view["symbols"]], dtype=np.int64)
    except KeyError as error:
        raise SourceStageError(f"the view of {reference.source} names the element {error}, which its mask does not "
                               "hold") from None


def key_of(realization):
    """The 64-bit key of one member of an entry in the header of a view record."""
    return int(hashlib.sha256(realization.encode("ascii")).hexdigest()[:16], 16)


def view_record(values, valid, key, sequence, absolute_slot, scs_khz, view, planes, steps):
    """A view record in the layout of O2: [plane, symbol of the view, pilot] of one occasion, with the times of its slot."""
    count, symbols, pilots = values.shape
    payload = np.ascontiguousarray(np.where(valid, values, 0), dtype="<c8").tobytes()
    mask = np.packbits(np.ascontiguousarray(valid, dtype=np.uint8).ravel(), bitorder="little").tobytes()
    bits = 0
    for symbol in view["symbols"]:
        bits |= 1 << symbol
    first = features.symbol_time_tc(scs_khz, absolute_slot, view["symbols"][0])
    last = features.symbol_time_tc(scs_khz, absolute_slot, view["symbols"][-1]) + features.estimator.useful_tc(scs_khz)
    header = obs.new_header(
        epoch=1, sequence=sequence, episode=key, opportunity=sequence, grant=0, absolute_slot=absolute_slot, cell=0, ue=0,
        stage=STAGE_CODE, source=SOURCE_CODE, layout=LAYOUT_CODE, dtype=DTYPE_CODE, producer_steps=steps, scale=1.0,
        rank=3, shape=[count, symbols, pilots], strides=[symbols * pilots, pilots, 1],
        first_subcarrier=view["first_subcarrier"], subcarrier_step=view["step"], subcarrier_count=pilots,
        dmrs_symbols=bits, rx_count=count, layer_count=1, antenna_map=list(planes),
        mask_bytes=len(mask), payload_bytes=len(payload), host_bytes=0, time_unit=TIME_CODE, digest_kind=0,
        evidence=EVIDENCE_CODE, port=0, t_first_sample=first, t_last_sample=last,
        t_ready_ns=0, t_publish_ns=0, digest=bytes(32), valid=int(np.count_nonzero(valid)), reserved=0)
    return obs.Record(header, b"", mask, payload)


def windows(parts, rows_by_episode, spec, reference, view, planes, profile, set_id, stage):
    """The windows of the occasions that some parts hold, on one stage. Returns (sample rows, account, answers).

    stage o2_pilot_ls reads the least squares that the replay kept. stage o0_reference reads the
    stored channel g H on the comb of the view from the set: the oracle. Every member of an
    entry is one history of the stream, and a window is named by its set, its entry, its member
    and its first period. An answer names one window that closed and says whether its view held
    moving power: moving, quiet, or the status of the stream where it closed for another reason.
    """
    where = view_index(reference, view)
    frames, scs = slots_per_frame(profile), profile["carrier"]["scs_khz"]
    period_slots = profile["sources"][reference.source]["period_slots"]
    stream = features.Stream(spec)
    made, answers = [], []
    account = {"members": 0, "windows": 0, "target_present": 0, "target_absent": 0, "not_ok": [], "acquisition_us": None,
               "axes": None}
    sequence, entries = 0, {}
    try:
        for part in parts:
            origin, member = None, None
            for index, line in enumerate(part.lines):
                row = rows_by_episode[line["episode_id"]]
                if (line["episode_id"], line["case"]) != member:
                    member, origin = (line["episode_id"], line["case"]), None
                    account["members"] += 1
                absolute = line["sfn"] * frames + line["slot"]
                origin = absolute // period_slots if origin is None else origin
                if stage == fs.ORACLE_STAGE:
                    if line["episode_id"] not in entries:
                        entries[line["episode_id"]] = views.Entry(Path(row["directory"]))
                    h = np.asarray(entries[line["episode_id"]].h(line["case"], line["index"])
                                   [:, reference.rows, reference.columns])[planes]
                    values = views.scaled_channel(h, row["grid_gain"])[:, where]
                    valid, steps = np.ones(values.shape, dtype=bool), 0
                else:
                    values = np.asarray(part.o2[index])[:, where]
                    valid, steps = np.asarray(part.valid[index]).astype(bool)[:, where], LS_STEP
                record = view_record(values, valid, key_of(line["realization_id"]), sequence, absolute, scs, view, planes,
                                     steps)
                sequence += 1
                label = int(episodes.CASES[line["case"]])
                for answer in stream.push(record):
                    if answer["status"] == "insufficient_history":
                        continue
                    name = None
                    if answer["window"] is not None:
                        name = (f"{set_id}/{line['episode_id']}/{line['case']}/"
                                f"{answer['window']['first_period'] - origin:04d}")
                    said = MOVING if answer["status"] == "ok" else QUIET \
                        if (answer["status"], answer["reason"]) == ("invalid", QUIET_REASON) else answer["status"]
                    answers.append({"window": name, "entry": line["episode_id"], "case": line["case"], "label": label,
                                    "answer": said})
                    if answer["status"] != "ok":
                        account["not_ok"].append({"window": name, "status": answer["status"], "reason": answer["reason"]})
                        continue
                    made.append({"schema": "presence-sample/v1", "window": name,
                                 "episode": f"{line['episode_id']}/{line['case']}", "split": row["group"],
                                 "scene": row["trajectory"], "pair": line["episode_id"], "label": label,
                                 "spec_sha256": answer["spec_sha256"], "names": answer["features"]["names"],
                                 "values": answer["features"]["values"]})
                    account["windows"] += 1
                    account["target_present" if label else "target_absent"] += 1
                    if account["axes"] is None:
                        account["acquisition_us"] = answer["time"]["acquisition_us"]
                        account["axes"] = {"delay": {key: answer["axes"]["delay"][key]
                                                     for key in ("bins", "resolution_ns", "kept_ns")},
                                           "doppler": {key: answer["axes"]["doppler"][key]
                                                       for key in ("resolution_hz", "unambiguous_hz")},
                                           "slow_time_samples": answer["axes"]["slow_time"]["samples"],
                                           "names": len(answer["features"]["names"])}
    finally:
        for entry in entries.values():
            entry.close()
    account["counts"] = dict(stream.counts)
    account["not_ok"] = account["not_ok"][:8]
    return made, account, answers


def oracle_counts(answers, expected):
    """What an oracle row counts on the stored channel: the windows with moving power and those with none, by label."""
    made = {"target_present": {"of": expected["present"], "eligible": 0, "skipped": 0, "detected": 0, "missed": 0},
            "target_absent": {"of": expected["absent"], "eligible": 0, "skipped": 0, "alerts": 0, "quiet": 0}}
    for item in answers:
        side = made["target_present" if item["label"] else "target_absent"]
        if item["answer"] not in (MOVING, QUIET):
            continue
        side["eligible"] += 1
        if item["label"]:
            side["detected" if item["answer"] == MOVING else "missed"] += 1
        else:
            side["alerts" if item["answer"] == MOVING else "quiet"] += 1
    for side in made.values():
        if side["eligible"] > side["of"]:
            raise SourceStageError("more windows closed than the entries hold")
        side["skipped"] = side["of"] - side["eligible"]
    return made


def tally_of(scores, labels, level, expected):
    """The decisions of the chain at one threshold, by label, with every denominator."""
    present = [value for value, label in zip(scores, labels) if label == 1]
    absent = [value for value, label in zip(scores, labels) if label == 0]
    return {"target_present": {"of": expected["present"], "eligible": len(present),
                               "skipped": expected["present"] - len(present),
                               "detected": sum(value > level for value in present),
                               "missed": sum(value <= level for value in present)},
            "target_absent": {"of": expected["absent"], "eligible": len(absent), "skipped": expected["absent"] - len(absent),
                              "alerts": sum(value > level for value in absent),
                              "quiet": sum(value <= level for value in absent)}}


__all__ = ["SourceStageError", "Part", "Reference", "bind_fixture", "control", "fixture_config", "flat_recovery",
           "merge_fidelity", "occasion_slots", "occasions_of", "oracle_counts", "replay_part", "spec_of", "table_of",
           "tally_of", "view_index", "view_record", "windows"]
