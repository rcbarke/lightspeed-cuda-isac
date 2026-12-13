"""The kept SRS occasions as an export for the released chain, and as windows of this project's chain (I-08).

Implementation index I-08, selector srs_sdk_baseline. This step launches no receiver. It reads
what the accepted job of I-07 kept at each cell, results/runs/i07-sources-<plan>/<cell>: the
stored grid of the SRS symbol of every occasion, the least squares on the comb, and the
wideband result of the pin's estimator, with the hashes that job bound them by.

  Source            that job at one cell, read as it was written: a part is opened through the
                    reader of I-07, which computes every hash again, and an occasion is found
                    by its realization and its index in the channel plan of its part
  export            the occasions of some entries as an srs-baseline-export/v1 directory for
                    each member of the pair: the grid of every record, one line per record with
                    its time on the clock of the trace and the time of arrival that the pin's
                    estimator reported, and the one scale of the cell. The least squares is
                    formed again from every grid it writes and held against the kept one, bit
                    for bit: the trace and this project's chain read the same occasions
  windows           the same occasions as windows of the delay-Doppler chain, through the
                    feature stream that Sprint 3.3 accepted: the least squares on the comb as
                    view records in the layout of O2, one occasion per TDD period, and for the
                    oracle row the stored channel on the comb

The record definition of the observer holds one source code, that of the PUSCH DM-RS. A view
record of this module carries it, as the layout asks, and the specification and the row name
SRS: a code of its own is the work of a native unit, which this step does not have.

No sensing is done on the way to the released chain: export copies and counts.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ..evaluation import srs_baseline as sb
from ..sensing import features
from ..sensing import obs
from ..sensing.sources import srs
from . import channel_sources as kept
from . import episode as episodes
from . import stage_views as views

GRID_FILE, OCCASIONS_FILE, EXPORT_FILE = "o1.c64", "occasions.jsonl", "export.json"
CASE_NAMES = {"a": "negatives", "b": "positives"}
STAGE_CODE = {name: code for code, name in obs.STAGES.items()}["O2"]
LAYOUT_CODE = {name: code for code, name in obs.LAYOUTS.items()}[views.VIEW_LAYOUT]
DTYPE_CODE = {name: code for code, name in obs.DTYPES.items()}[views.VIEW_DTYPE]
SOURCE_CODE = {name: code for code, name in obs.SOURCES.items()}["pusch_dmrs"]
TIME_CODE = {name: code for code, name in obs.TIME_UNITS.items()}["tc"]
EVIDENCE_CODE = {name: code for code, name in obs.EVIDENCE.items()}["audit"]
LS_STEP = {name: bit for bit, name in obs.STEPS.items()}["pilot_ls"]
ORACLE, READ = sb.ws.TRUTH_STAGE, sb.STAGE
MOVING, QUIET = "moving", "quiet"
QUIET_REASON = "the view holds no finite power outside the static column"  # the answer of the stream, word for word


class ExportError(ValueError):
    """The kept job does not hold what this step reads of it, or an occasion is not what that job wrote."""


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    if path.exists():
        raise ExportError(f"{path} already exists. A record of an export is never overwritten.")
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return path


def resource_of(profile):
    """The SRS resource of the default entry of a cell as the export and the trace name it."""
    carrier, entry = profile["carrier"], profile["sources"][srs.NAME]
    refusal = srs.baseline_refusal(entry)
    if refusal is not None:
        raise ExportError(f"the default SRS entry of {profile['cell']} is no input of the baseline: {refusal}")
    made, info = entry["configuration"], srs.information(entry["configuration"])
    slots_per_frame = features.estimator.slots_per_frame(carrier["scs_khz"])
    return {"cell": profile["cell"], "antennas": profile["antennas"]["rx_ports"],
            "carrier": {"carrier_hz": float(carrier["carrier_hz"]), "scs_hz": 1000.0 * carrier["scs_khz"],
                        "scs_khz": carrier["scs_khz"], "grid_size_rb": carrier["grid_size_rb"],
                        "subcarriers": 12 * carrier["grid_size_rb"], "slots_per_frame": slots_per_frame},
            "srs": {"c_srs": made["configuration_index"], "b_srs": made["bandwidth_index"],
                    "sequence_id": made["sequence_id"], "comb_size": made["comb_size"], "comb_offset": made["comb_offset"],
                    "cyclic_shift": made["cyclic_shift"], "start_symbol": made["start_symbol"],
                    "symbols": made["nof_symbols"], "ports": made["nof_antenna_ports"],
                    "period_slots": made["periodicity"]["slots"], "slot_offset": made["periodicity"]["offset"],
                    "frequency_shift": made["freq_shift"], "group_or_sequence_hopping": made["hopping"],
                    "pilots": info["sequence_length"], "sounding_blocks": info["sounding_blocks"],
                    "first_subcarrier": info["mapping_initial_subcarrier"]}}


def occasion_period_ns(resource):
    """The time between two occasions: the period of the resource in slots of the carrier."""
    slot_ns = 10_000_000 // resource["carrier"]["slots_per_frame"]
    return resource["srs"]["period_slots"] * slot_ns


def comb_of(resource):
    made = resource["srs"]
    return made["first_subcarrier"] + made["comb_size"] * np.arange(made["pilots"])


# ---------------------------------------------------------------- the kept job of I-07 at one cell
class Source:
    """The job of I-07 at one cell, read as that job wrote it."""

    def __init__(self, job, cell):
        self.cell, self.directory = cell, Path(job) / cell
        try:
            self.replay = kept.read_json(self.directory / "replay.json")
            self.entries = kept.read_json(self.directory / "entries.json")["entries"]
            self.fixture = kept.read_json(self.directory / "fixture.json")["fixture"]
            if self.replay["cell"] != cell or self.fixture["cell"] != cell:
                raise ExportError(f"{self.directory} holds the records of another cell than {cell}")
            self.records = {part["name"]: part for part in self.replay["parts"]}
            self.where = {episode: part["name"] for part in self.replay["parts"] for episode in part["episodes"]}
            self.backends = sorted(self.replay["backends"])
        except (kept.SourceStageError, KeyError, TypeError) as error:
            raise ExportError(f"{self.directory} holds no complete replay of {sb.SOURCE_INDEX}: {error}") from None
        self._parts = {}
        self.verified = {}

    def rows(self, group, take=None):
        """The entries of a group in the order of the set, or some of them spread over it."""
        try:
            return kept.spread([row for row in self.entries if row["group"] == group], take)
        except kept.SourceStageError as error:
            raise ExportError(str(error)) from None

    def reference(self):
        """The reference of the least squares: the source record beside the fixture, by the hash the fixture binds."""
        path = self.directory / "fixture" / "source.json"
        if sha256_file(path) != self.fixture["source_record"]["sha256"]:
            raise ExportError(f"{path} does not have the hash that the fixture of {sb.SOURCE_INDEX} binds")
        record = kept.read_json(path)
        return np.array([complex(*pair) for pair in record["reference"]["values"][0]]).astype("<c8")

    def sequence(self):
        """The sequence of the pin's generator, as its fixture wrote it: (path, sha256)."""
        path = self.directory / "fixture" / kept.SEQUENCE_FILE
        if sha256_file(path) != self.fixture["sequence"]["sha256"]:
            raise ExportError(f"{path} does not have the hash that the fixture of {sb.SOURCE_INDEX} binds")
        return path, self.fixture["sequence"]["sha256"]

    def part(self, name):
        """One part of the replay through the reader of I-07: every hash is computed again, once."""
        if name not in self._parts:
            record = self.records[name]
            try:
                part = kept.Part(self.directory / "replay" / name, verify=True)
                for key in kept.OUTPUTS:
                    if part.report["files"][key]["sha256"] != record["files"][key]["sha256"]:
                        raise ExportError(f"{self.directory / 'replay' / name}: {key} is not the file that the record of "
                                          "the replay binds")
                part.at = {(item["realization_id"], item["index"]): number
                           for number, item in enumerate(part.channel["opportunities"])}
                _ = part.lines
            except kept.SourceStageError as error:
                raise ExportError(str(error)) from None
            self._parts[name] = part
            self.verified[name] = {key: record["files"][key]["sha256"] for key in kept.OUTPUTS}
        return self._parts[name]

    def occasions(self, row, case):
        """The occasions of one member of an entry in their order: (index, part, number in the part, opportunity)."""
        try:
            part = self.part(self.where[row["episode_id"]])
            realization = row["realizations"][case]
            return [(index, part, part.at[(realization, index)], part.channel["opportunities"][part.at[(realization, index)]])
                    for index in range(row["opportunities"])]
        except KeyError as error:
            raise ExportError(f"the replay of {sb.SOURCE_INDEX} holds no occasion {error} of the entry "
                              f"{row['episode_id']}") from None

    def close(self):
        for part in self._parts.values():
            part.close()
        self._parts.clear()


def measured_of(estimate):
    """The receiver measurements of a trace record beside the time of arrival, from the wideband result of the pin.

    The detection of the pinned SDK reads the time of arrival alone. These three are written so
    that a record holds what its receiver reported and no constant.
    """
    rsrp, noise = estimate.get("rsrp_db"), estimate.get("noise_variance")
    usable = all(type(value) in (int, float) and math.isfinite(value) for value in (rsrp, noise)) and noise > 0
    signal = 10.0 ** (rsrp / 10.0) if usable else 0.0
    return {"wideband_snr_db": rsrp - 10.0 * math.log10(noise) if usable else 0.0, "signal_energy": signal,
            "noise_energy": float(noise) if usable else 0.0}


def occasions_sha256(keys):
    """The identity of a set of occasions: SHA-256 over the sorted [entry, member, index, digest of the grid]."""
    return hashlib.sha256(json.dumps(sorted(keys), separators=(",", ":")).encode("ascii")).hexdigest()


def export(source, rows, directory, study, resource, backend, made_of, fallback=None):
    """Write the export of some entries of a cell, one directory for each member of the pair. Returns its record.

    fallback names the other backend of the replay. Where the executing backend produced no
    estimate of an occasion, which its forced device path returns empty, the time of arrival and
    the measurements of that record are those that the other backend of the pin produced for
    the same grid, and the record of the export counts and names such occasions. Without a
    fallback such an occasion is refused, as the job of I-08 refuses it.

    rows are entries of one group. Every record is one occasion: the stored grid of its SRS
    symbol on every antenna. A member holds the occasions of one interval, on the clock of the
    trace: one occasion per period of the resource, and between two members a gap of whole
    intervals, so that no interval of a reader spans two members. The scale is one number for
    the cell, which puts the root mean square of a sample on the comb at the declared value.
    """
    directory = Path(directory)
    occasions, trace = study["interval"]["occasions"], study["trace"]
    period_ns = occasion_period_ns(resource)
    member_ns = (1 + trace["gap_intervals"]) * occasions * period_ns
    comb, pilots = comb_of(resource), resource["srs"]["pilots"]
    reference = source.reference().reshape(1, pilots)[None, :, :]
    frames = resource["carrier"]["slots_per_frame"]
    control = {"occasions": 0, "o2_elements": 0, "o2_differ": 0, "occasions_that_differ": 0}
    square, count, cases, keys = 0.0, 0, {}, []
    other = {"backend": fallback, "occasions": 0, "first": []}
    for case in sorted(episodes.CASES):
        where = directory / CASE_NAMES[case]
        where.mkdir(parents=True)
        members, lines, digest = [], [], hashlib.sha256()
        with open(where / GRID_FILE, "wb") as stream:
            for member, row in enumerate(rows):
                if row["opportunities"] != occasions:
                    raise ExportError(f"the entry {row['episode_id']} holds {row['opportunities']} occasions, and an "
                                      f"interval of the study holds {occasions}")
                members.append({"member": member, "episode_id": row["episode_id"], "case": case,
                                "label": int(episodes.CASES[case]), "realization_id": row["realizations"][case],
                                "trajectory": row["trajectory"], "condition": row["condition"]})
                first = None
                for index, part, number, item in source.occasions(row, case):
                    stored = np.asarray(part.o1[number])
                    if stored.shape != (resource["antennas"], 1, resource["carrier"]["subcarriers"]):
                        raise ExportError(f"the grid of an occasion has the shape {list(stored.shape)}: this step reads "
                                          "one SRS symbol over the whole carrier on every antenna")
                    absolute = item["sfn"] * frames + item["slot"]
                    first = absolute if first is None else first
                    if absolute - first != index * resource["srs"]["period_slots"]:
                        raise ExportError(f"the occasions of the entry {row['episode_id']} are not one per period of the "
                                          "resource: the slow time of a member would not be uniform")
                    squares, _ = views.least_squares(stored[:, :, comb], reference)
                    wrong = int(np.count_nonzero(squares.view("<u4") != np.asarray(part.o2[number]).view("<u4")))
                    control["occasions"] += 1
                    control["o2_elements"] += squares.size
                    control["o2_differ"] += wrong
                    control["occasions_that_differ"] += wrong > 0
                    estimate = part.lines[number]["estimates"].get(backend) or {}
                    if trace["time_of_arrival"] == "pin":
                        if estimate.get("produced") is not True:
                            beside = (part.lines[number]["estimates"].get(fallback) or {}) if fallback else {}
                            if beside.get("produced") is not True:
                                raise ExportError(f"the backend {backend} produced no estimate of the occasion "
                                                  f"{item['opportunity_id']}"
                                                  + (f", and neither did the backend {fallback}" if fallback else "")
                                                  + ": its record would hold no time of arrival")
                            estimate = beside
                            other["occasions"] += 1
                            if len(other["first"]) < 32:
                                other["first"].append(item["opportunity_id"])
                        toa = float(estimate["time_alignment_s"])
                    else:
                        toa = 0.0
                    data = np.ascontiguousarray(stored[:, 0, :], dtype="<c8").tobytes()
                    stream.write(data)
                    digest.update(data)
                    on_comb = stored[:, 0, :][:, comb].astype(np.complex128)
                    square, count = square + float(np.sum(np.abs(on_comb) ** 2)), count + on_comb.size
                    one = hashlib.sha256(data).hexdigest()
                    keys.append([row["episode_id"], case, index, one])
                    lines.append({"record": len(lines), "member": member, "index": index,
                                  "time_ns": trace["first_ns"] + member * member_ns + index * period_ns,
                                  "sfn": item["sfn"] % 1024, "slot": item["slot"], "absolute_slot": absolute, "toa_s": toa,
                                  "measured": measured_of(estimate), "o1_sha256": one,
                                  "from": {"part": part.directory.name, "sequence": number,
                                           "opportunity_id": item["opportunity_id"]}})
        (where / OCCASIONS_FILE).write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines),
                                            encoding="ascii")
        cases[case] = {"members": members, "records": len(lines), "grid_sha256": digest.hexdigest(),
                       "toa_ns": [1e9 * line["toa_s"] for line in lines]}
    if control["o2_differ"]:
        raise ExportError(f"the least squares formed again from the stored grid differs from the kept one on "
                          f"{control['o2_differ']} of {control['o2_elements']} elements, in "
                          f"{control['occasions_that_differ']} of {control['occasions']} occasions: this tree does not "
                          f"read the job of {sb.SOURCE_INDEX} as it was written")
    if not count or not square > 0:
        raise ExportError("the occasions of the export hold no power on the comb")
    rms = math.sqrt(square / count)
    scale = trace["rms"] / rms
    record = {"schema": "srs-baseline-export-stage/v1", "cell": resource["cell"], "group": rows[0]["group"],
              "entries": len(rows), "occasions_per_member": occasions, "control": control,
              "scale": {"value": scale, "rms_on_the_comb_before": rms, "rms_on_the_comb_after": trace["rms"],
                        "rule": "one number for the cell: the declared root mean square of a sample on the comb over the "
                                "root mean square of the stored grid there, over every record of both members"},
              "clock": {"first_ns": trace["first_ns"], "occasion_period_ns": period_ns, "member_period_ns": member_ns,
                        "interval_ns": occasions * period_ns,
                        "rule": "a member begins every member period, and its occasions follow one period of the "
                                "resource apart: between two members lie whole intervals without a record"},
              "occasions": {"members": 2 * len(rows), "records": len(keys), "sha256": occasions_sha256(keys),
                            "what": "SHA-256 over the sorted [entry, member of the pair, occasion, SHA-256 of its grid]"},
              "time_of_arrival": {"source": trace["time_of_arrival"],
                                  "backend": backend if trace["time_of_arrival"] == "pin" else None,
                                  "from_the_other_backend": None if fallback is None else dict(
                                      other, of=len(keys),
                                      what=f"occasions of which the backend {backend} produced no estimate: their time of "
                                           f"arrival and measurements are those of the backend {fallback} of the pin on "
                                           "the same grid")},
              "parts": dict(sorted(source.verified.items())), "cases": {}}
    for case, found in cases.items():
        where = directory / CASE_NAMES[case]
        shape = [found["records"], resource["antennas"], resource["carrier"]["subcarriers"]]
        made = dict(resource, schema=sb.EXPORT_SCHEMA, group=rows[0]["group"], case=case,
                    label=int(episodes.CASES[case]), set=made_of["set"],
                    ue={"imsi": trace["imsi"], "rnti": trace["rnti"]},
                    interval={"occasions": occasions, "occasion_period_ns": period_ns,
                              "duration_ns": occasions * period_ns},
                    clock=record["clock"], scale=record["scale"], time_of_arrival=record["time_of_arrival"],
                    round_trip_records=trace["round_trip_records"], members=found["members"],
                    grid={"file": GRID_FILE, "bytes": (where / GRID_FILE).stat().st_size, "sha256": found["grid_sha256"],
                          "shape": shape, "dtype": "<c8", "stage": READ,
                          "what": "the stored grid of the SRS symbol, [record, rx, subcarrier]"},
                    occasions={"file": OCCASIONS_FILE, "bytes": (where / OCCASIONS_FILE).stat().st_size,
                               "sha256": sha256_file(where / OCCASIONS_FILE), "lines": found["records"]},
                    source=made_of)
        write_json(where / EXPORT_FILE, made)
        toa = sorted(found["toa_ns"])
        # How far the time of arrival moves inside one interval: what a correction per record puts into slow time.
        spans = sorted(max(found["toa_ns"][first:first + occasions]) - min(found["toa_ns"][first:first + occasions])
                       for first in range(0, found["records"], occasions))
        record["cases"][CASE_NAMES[case]] = {
            "toa_span_within_an_interval_ns": {"median": spans[len(spans) // 2], "max": spans[-1]},
            "case": case, "label": int(episodes.CASES[case]), "directory": CASE_NAMES[case], "members": len(found["members"]),
            "records": found["records"], "export_sha256": sha256_file(where / EXPORT_FILE),
            "grid": {"bytes": made["grid"]["bytes"], "sha256": found["grid_sha256"]},
            "toa_ns": {"min": toa[0], "median": toa[len(toa) // 2], "max": toa[-1]}}
    return record


def read_export(directory):
    """The export of one member of the pair as the importer needs it: (export, the times of arrival by member in ns)."""
    directory = Path(directory)
    made = kept.read_json(directory / EXPORT_FILE)
    if made.get("schema") != sb.EXPORT_SCHEMA:
        raise ExportError(f"{directory / EXPORT_FILE} is no {sb.EXPORT_SCHEMA} record")
    toa = {}
    with open(directory / OCCASIONS_FILE, encoding="ascii") as stream:
        for text in stream:
            line = json.loads(text)
            toa.setdefault(line["member"], []).append(1e9 * line["toa_s"])
    return made, toa


# ---------------------------------------------------------------- the windows of this project's chain
def spec_of(short, tag, periods, resource, chain, delay_bins, stage):
    """The window of the delay-Doppler chain on SRS: one occasion per period, the window mean removed."""
    arm = sb.dm.SHORT[stage]
    try:
        return features.check_spec({
            "schema": features.SPEC_SCHEMA, "spec_id": f"ws-{short}-dd-srs-{tag}-{arm}",
            "input": {"stage": "O2", "source": "pusch_dmrs", "layout": views.VIEW_LAYOUT, "dtype": views.VIEW_DTYPE},
            "radio": {"scs_khz": resource["carrier"]["scs_khz"], "period_slots": resource["srs"]["period_slots"]},
            "sequence": {"slots_in_period": [resource["srs"]["slot_offset"]], "reference_symbols": [0]},
            "window": {"periods": periods, "hop_periods": periods, "min_valid_fraction": chain["min_valid_fraction"]},
            "steps": {"cube": "comb_cube", "static": chain["static"], "delay": chain["delay"], "doppler": chain["doppler"],
                      "features": "dd_compact"},
            "view": {"delay_bins": delay_bins, "doppler_grid": None, "floor_db": chain["floor_db"]}})
    except (features.FeaturesError, KeyError, TypeError) as error:
        raise ExportError(f"the window {tag} of the delay-Doppler chain on SRS is refused: {error}") from None


def key_of(realization):
    """The 64-bit key of one member of an entry in the header of a view record."""
    return int(hashlib.sha256(realization.encode("ascii")).hexdigest()[:16], 16)


def view_record(values, valid, key, sequence, absolute_slot, resource, steps):
    """A view record in the layout of O2: [rx, one SRS symbol, pilot] of one occasion, with the times of its slot."""
    ports, symbols, pilots = values.shape
    scs, made = resource["carrier"]["scs_khz"], resource["srs"]
    payload = np.ascontiguousarray(np.where(valid, values, 0), dtype="<c8").tobytes()
    mask = np.packbits(np.ascontiguousarray(valid, dtype=np.uint8).ravel(), bitorder="little").tobytes()
    first = features.symbol_time_tc(scs, absolute_slot, made["start_symbol"])
    header = obs.new_header(
        epoch=1, sequence=sequence, episode=key, opportunity=sequence, grant=0, absolute_slot=absolute_slot, cell=0, ue=0,
        stage=STAGE_CODE, source=SOURCE_CODE, layout=LAYOUT_CODE, dtype=DTYPE_CODE, producer_steps=steps, scale=1.0,
        rank=3, shape=[ports, symbols, pilots], strides=[symbols * pilots, pilots, 1],
        first_subcarrier=made["first_subcarrier"], subcarrier_step=made["comb_size"], subcarrier_count=pilots,
        dmrs_symbols=1 << made["start_symbol"], rx_count=ports, layer_count=1, antenna_map=list(range(ports)),
        mask_bytes=len(mask), payload_bytes=len(payload), host_bytes=0, time_unit=TIME_CODE, digest_kind=0,
        evidence=EVIDENCE_CODE, port=0, t_first_sample=first, t_last_sample=first + features.estimator.useful_tc(scs),
        t_ready_ns=0, t_publish_ns=0, digest=bytes(32), valid=int(np.count_nonzero(valid)), reserved=0)
    return obs.Record(header, b"", mask, payload)


def windows(source, rows, specs, resource, set_id, stage):
    """The windows of some entries on one stage, for several specifications at once.

    Returns ({tag: sample rows}, {tag: account}, {tag: answers}). An answer names one window that
    closed, with its entry, its member and its label, and says whether its view held moving
    power: moving, quiet, or the status of the stream where it closed for another reason.

    stage o1_grid reads the least squares on the comb that the job of I-07 kept, which export
    showed to be the least squares of the stored grid, bit for bit. stage o0_reference reads the
    stored channel g H on the comb from the set: the oracle. Every member of an entry is one
    history of a stream, and a window is named by its entry, its member and its first period.
    """
    comb, frames, start = comb_of(resource), resource["carrier"]["slots_per_frame"], resource["srs"]["start_symbol"]
    streams = {tag: features.Stream(spec) for tag, spec in specs.items()}
    made, answers = {tag: [] for tag in specs}, {tag: [] for tag in specs}
    account = {tag: {"members": 0, "windows": 0, "target_present": 0, "target_absent": 0, "not_ok": [],
                     "acquisition_us": None, "axes": None} for tag in specs}
    sequence = 0
    for row in rows:
        entry = views.Entry(Path(row["directory"])) if stage == ORACLE else None
        try:
            for case in sorted(episodes.CASES):
                key, label = key_of(row["realizations"][case]), int(episodes.CASES[case])
                origin = None
                for tag in specs:
                    account[tag]["members"] += 1
                for index, part, number, item in source.occasions(row, case):
                    absolute = item["sfn"] * frames + item["slot"]
                    origin = absolute // resource["srs"]["period_slots"] if origin is None else origin
                    if stage == ORACLE:
                        values = views.scaled_channel(entry.h(case, index)[:, start, :][:, comb], row["grid_gain"])[:, None, :]
                        valid, steps = np.ones(values.shape, dtype=bool), 0
                    else:
                        values, valid = np.asarray(part.o2[number]), np.asarray(part.valid[number]).astype(bool)
                        steps = LS_STEP
                    record = view_record(values, valid, key, sequence, absolute, resource, steps)
                    sequence += 1
                    for tag, stream in streams.items():
                        for line in stream.push(record):
                            if line["status"] == "insufficient_history":
                                continue
                            name = None
                            if line["window"] is not None:
                                name = f"{set_id}/{row['episode_id']}/{case}/{line['window']['first_period'] - origin:04d}"
                            answer = MOVING if line["status"] == "ok" else QUIET \
                                if (line["status"], line["reason"]) == ("invalid", QUIET_REASON) else line["status"]
                            answers[tag].append({"window": name, "entry": row["episode_id"], "case": case, "label": label,
                                                 "answer": answer})
                            if line["status"] == "ok":
                                period = line["window"]["first_period"] - origin
                                made[tag].append({
                                    "schema": "presence-sample/v1",
                                    "window": f"{set_id}/{row['episode_id']}/{case}/{period:04d}",
                                    "episode": f"{row['episode_id']}/{case}", "split": row["group"],
                                    "scene": row["trajectory"], "pair": row["episode_id"], "label": label,
                                    "spec_sha256": line["spec_sha256"], "names": line["features"]["names"],
                                    "values": line["features"]["values"]})
                                found = account[tag]
                                found["windows"] += 1
                                found["target_present" if label else "target_absent"] += 1
                                if found["axes"] is None:
                                    found["acquisition_us"] = line["time"]["acquisition_us"]
                                    found["axes"] = {"delay": {name: line["axes"]["delay"][name] for name in
                                                               ("bins", "resolution_ns", "kept_ns")},
                                                     "doppler": {name: line["axes"]["doppler"][name] for name in
                                                                 ("resolution_hz", "sample_interval_s", "unambiguous_hz")},
                                                     "slow_time_samples": line["axes"]["slow_time"]["samples"],
                                                     "names": len(line["features"]["names"])}
                            else:
                                account[tag]["not_ok"].append({"window": name, "status": line["status"],
                                                              "reason": line["reason"], "entry": row["episode_id"],
                                                              "case": case})
        finally:
            if entry is not None:
                entry.close()
    for tag, stream in streams.items():
        account[tag]["counts"] = dict(stream.counts)
    return made, account, answers


def oracle_counts(answers, expected):
    """What an oracle row counts on the stored channel: the windows with moving power and those with none, by label.

    Nothing is fitted. A target-present window with moving power is detected and a target-absent
    one is an alert; a window without any is quiet; a window that closed for another reason, or
    did not close, is skipped and stays in its denominator.
    """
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
            raise ExportError("more windows closed than the entries hold")
        side["skipped"] = side["of"] - side["eligible"]
    return made


__all__ = ["ExportError", "Source", "export", "read_export", "resource_of", "spec_of", "windows", "oracle_counts",
           "occasions_sha256"]
