"""The estimates of the Framework's receiver as observation records (implementation index I-10, selector framework_pusch).

A replay of an aerial-stimulus/v1 directory through the tap of adapters/aerial_framework leaves,
for every opportunity, three estimates of the pinned Aerial Framework as files. This module maps
two of them to observation records on the pilot support of the grant:

  matched_filter   the matched filter of each DM-RS symbol on the comb: the counterpart of the
                   stage O2 of DeepSig-OCUDU. Stage O2, producer step pilot_ls
  filtered         the estimate of each DM-RS symbol on the comb after the channel filter of the
                   row: the executed estimate of that receiver. Stage O3, steps pilot_ls and smoothing

The third, one interpolated estimate per slot, stays a file of the replay.

A record is [receive plane, reference symbol, pilot] complex64 in the layout of the observer,
ocudu_o2_comb_c64, with the keys, the allocation, the antenna map and the sample times that the
record of DeepSig-OCUDU of the same opportunity carries: the two are joined by their keys and
compared element by element. What differs is named in the host block and in the import record
under the key host: aerial_framework, with the channel filter of the row.

The amplitude. The grant boosts its DM-RS by the 3 dB of TS 38.214, and the Framework divides its
matched filter by sqrt(energy): its estimates are those of the observer times one real factor,
declared_scale(). The importer divides by it once, in double
precision, and the import record names it. The control of the port holds the result against O2.

NumPy on the CPU. Nothing here is imported by the sensing package, and nothing imports the
Framework: the two stacks exchange files.
"""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from ..sensing import obs
from ..sensing import pilot_ls as reference
from . import aerial_stimulus as stimuli
from . import episode as episodes
from . import pilot_ls as pl
from . import stage_views as views
from ..evaluation import trained_filter

HOST = "aerial_framework"
IMPORT_SCHEMA = "framework-import/v1"
REPLAY_SCHEMA = "framework-replay/v1"
IMPORT_FILE = "import.json"
FILTERS = ("free_energy_filter", "weighted_threshold_filter", "identity_filter")
# The names under which an estimate is imported: the three filters of step I-10, and behind them the entries of the
# trained filter of step I-18, a trained configuration of ai_tukey_filter each, with the probe of its quick check.
# The host block of a record holds the place of a name in this list, so a name is added at its end and none moves:
# a record that step I-10 or the collection imported reads as it did.
FILTER_NAMES = FILTERS + trained_filter.ENTRY_NAMES + (trained_filter.PROBE,)
STEP_BITS = {name: bit for bit, name in obs.STEPS.items()}
# What an estimate of the tap becomes as a record. The archive names are those of a capture of DeepSig-OCUDU.
ESTIMATES = {
    "matched_filter": {"stage": "O2", "steps": STEP_BITS["pilot_ls"], "archive": "consumer-o2",
                       "counterpart": "o2_pilot_ls"},
    "filtered": {"stage": "O3", "steps": STEP_BITS["pilot_ls"] | STEP_BITS["smoothing"], "archive": "consumer-o3",
                 "counterpart": "o3_executed"},
}
CODES = {"stage": {name: code for code, name in obs.STAGES.items()},
         "layout": {name: code for code, name in obs.LAYOUTS.items()}[reference.LAYOUT],
         "dtype": {name: code for code, name in obs.DTYPES.items()}[reference.DTYPE],
         "source": {name: code for code, name in obs.SOURCES.items()}["pusch_dmrs"],
         "time": {name: code for code, name in obs.TIME_UNITS.items()}[reference.TIME_UNIT],
         "digest": 1, "evidence": {name: code for code, name in obs.EVIDENCE.items()}["audit"]}
# The host block of an imported record: kind 2, the sequence of the opportunity in its stimulus, its frame and
# slot, the estimate and the channel filter. The staged harness writes kind 1.
HOST_BLOCK = struct.Struct("<IIIIII")
HOST_KIND = 2
HOST_FIELDS = ("kind", "opportunity_sequence", "sfn", "slot", "estimate", "channel_filter")


class FrameworkImportError(ValueError):
    """An estimate of the Framework cannot be mapped to an observation record. The message says why."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


# ---------------------------------------------------------------- the layout of the Framework
def declared_scale(convention):
    """The matched filter of the Framework over the pilot least squares of the observer: one real factor.

    The grant transmits its DM-RS with the amplitude dmrs_amplitude_grant, and the Framework
    multiplies by a reference of unit power and normalizes by sqrt(energy): the amplitude of the
    grant over sqrt(energy), 10^(3/20) / sqrt(2) for the grant of the study. The receiver of the
    pin, run without lowering on a unity vector, returns that factor to six digits; its half
    precision moves single elements by about one part in ten thousand, inside the tolerance.
    """
    return float(convention["dmrs_amplitude_grant"]) / float(convention["dmrs_amplitude_framework"])


def comb_of(inner):
    """The pilot support of the Framework's estimates of one grant: (DM-RS symbols, subcarriers of the comb).

    DM-RS type 1 of port 0: every second subcarrier of the allocation, from its first.
    """
    first = 12 * inner["start_prb"]
    return list(inner["dmrs_sym_idxs"]), [first + 2 * pilot for pilot in range(6 * inner["n_prb"])]


def comb_values(parts, inner, rx_antennas):
    """(real_imag, port, dmrs_symbol, rx_antenna, comb) of the tap -> complex64 [rx_antenna, dmrs_symbol, comb] of port 0.

    An array of another shape is refused with both shapes: an axis that was swapped is caught
    here where its size differs, and by the encoded-index fixture of the unit module where not.
    """
    wanted = (2, len(inner["dmrs_port_nums"]), len(inner["dmrs_sym_idxs"]), rx_antennas, 6 * inner["n_prb"])
    parts = np.asarray(parts)
    if parts.shape != wanted:
        raise FrameworkImportError(f"an estimate of the shape {list(parts.shape)} is not in the layout (real_imag, port, "
                                   f"dmrs_symbol, rx_antenna, comb) of the Framework for this grant, {list(wanted)}")
    values = np.empty(wanted[2:], dtype="<c8")
    values.real, values.imag = parts[0, 0], parts[1, 0]
    return np.ascontiguousarray(values.transpose(1, 0, 2))


def to_view(source, lattice, inner, grid_map, values, scale=None):
    """An estimate of the Framework on the pilot rectangle of a sensing source: (values, valid).

    values is comb_values(): [rx antenna of the grid, DM-RS symbol in the order of the grant,
    comb]. grid_map names the array element of each plane of the stimulus grid, and the source
    the element of each plane of a record: the planes are put in the order of the record by
    their elements. A pilot of the source that the comb of the Framework does not hold is
    refused with both. With a scale the values are divided by it once, in double precision.
    """
    symbols, comb = comb_of(inner)
    if sorted(symbols) != list(source.symbols):
        raise FrameworkImportError(f"the Framework estimates the DM-RS symbols {sorted(symbols)}, and the sensing source "
                                   f"of the grant holds the reference symbols {list(source.symbols)}")
    where = {subcarrier: column for column, subcarrier in enumerate(comb)}
    missing = [subcarrier for subcarrier in source.subcarriers if subcarrier not in where]
    if missing:
        raise FrameworkImportError(f"the pilot at the subcarrier {missing[0]} of the sensing source lies outside the comb "
                                   f"of the Framework, {comb[0]} to {comb[-1]} in steps of 2")
    if sorted(grid_map) != sorted(source.antenna_map):
        raise FrameworkImportError(f"the grid of the stimulus holds the array elements {sorted(grid_map)}, and the "
                                   f"record {sorted(source.antenna_map)}")
    if values.shape != (len(grid_map), len(symbols), len(comb)):
        raise FrameworkImportError(f"an estimate of the shape {list(values.shape)} does not hold {len(grid_map)} planes, "
                                   f"{len(symbols)} DM-RS symbols and {len(comb)} pilots")
    planes = [list(grid_map).index(element) for element in source.antenna_map]
    rows = [symbols.index(symbol) for symbol in source.symbols]
    columns = [where[subcarrier] for subcarrier in source.subcarriers]
    made = values[planes][:, rows][:, :, columns]
    if scale is not None:
        if type(scale) is not float or not np.isfinite(scale) or not scale > 0:
            raise FrameworkImportError("the declared scale of an estimate is a finite, positive real number")
        scaled = np.empty(made.shape, dtype="<c8")
        with np.errstate(over="ignore", invalid="ignore"):
            scaled.real = (made.real.astype(np.float64) / scale).astype("<f4")
            scaled.imag = (made.imag.astype(np.float64) / scale).astype("<f4")
        made = scaled
    valid = np.isfinite(made.real) & np.isfinite(made.imag) & lattice.filled[None]
    return np.where(valid, made, 0).astype("<c8"), valid


# ---------------------------------------------------------------- one record
def host_block(sequence, sfn, slot, estimate, channel_filter):
    return HOST_BLOCK.pack(HOST_KIND, sequence, sfn, slot, list(ESTIMATES).index(estimate),
                           FILTER_NAMES.index(channel_filter))


def read_host_block(data):
    """The host block of an imported record, in words. A block of the staged harness is refused."""
    if len(data) != HOST_BLOCK.size:
        raise FrameworkImportError(f"the host block of an imported record holds {HOST_BLOCK.size} bytes")
    block = dict(zip(HOST_FIELDS, HOST_BLOCK.unpack(data)))
    if block["kind"] != HOST_KIND:
        raise FrameworkImportError(f"the host block is of the kind {block['kind']}, not of the Framework's import")
    return dict(block, host=HOST, estimate=list(ESTIMATES)[block["estimate"]],
                channel_filter=FILTER_NAMES[block["channel_filter"]])


def record_of(source, values, valid, estimate, channel_filter, item, grant_record_sha256, absolute_slot, epoch, sequence,
              cell=0, ue=0):
    """The observation record of one estimate of one opportunity: an obs.Record in the layout of the observer.

    item is the opportunity of the stimulus. The keys are those that the staged harness writes
    for it: the key of its realization, of its identifier and of the record of its grant. The
    sample times are those of the reference symbols of the grant in its slot.
    """
    shape = tuple(source.shape)
    if values.shape != shape or valid.shape != shape:
        raise FrameworkImportError(f"a view of the shape {list(values.shape)} does not fit the pilot rectangle "
                                   f"{list(shape)} of the grant")
    what = ESTIMATES[estimate]
    payload = np.ascontiguousarray(np.where(valid, values, 0), dtype="<c8").tobytes()
    mask = np.packbits(np.ascontiguousarray(valid, dtype=np.uint8).ravel(), bitorder="little").tobytes()
    block = host_block(item["sequence"], item["sfn"], item["slot"], estimate, channel_filter)
    first, last = reference.sample_times(source, absolute_slot)
    bits = 0
    for symbol in source.symbols:
        bits |= 1 << symbol
    header = obs.new_header(
        epoch=epoch, sequence=sequence, episode=int(item["episode_key"], 16), opportunity=int(item["opportunity_key"], 16),
        grant=int(reference.opaque_key(grant_record_sha256), 16), absolute_slot=absolute_slot, cell=cell, ue=ue,
        stage=CODES["stage"][what["stage"]], source=CODES["source"], layout=CODES["layout"], dtype=CODES["dtype"],
        producer_steps=what["steps"], scale=source.amplitude, rank=3, shape=list(shape), strides=list(source.strides),
        first_subcarrier=source.subcarriers[0], subcarrier_step=source.subcarrier_step,
        subcarrier_count=len(source.subcarriers), dmrs_symbols=bits, rx_count=source.rx_planes, layer_count=1,
        antenna_map=list(source.antenna_map), mask_bytes=len(mask), payload_bytes=len(payload), host_bytes=len(block),
        time_unit=CODES["time"], digest_kind=CODES["digest"], evidence=CODES["evidence"], port=source.port,
        t_first_sample=first, t_last_sample=last, t_ready_ns=0, t_publish_ns=0,
        digest=hashlib.sha256(payload).digest(), valid=int(np.count_nonzero(valid)), reserved=0)
    return obs.Record(header, block, mask, payload)


def write_archive(directory, records, epoch):
    """Records as an archive that obs.open_archive verifies: one file each and the report of a reader that kept all."""
    directory = Path(directory)
    if directory.exists():
        raise FrameworkImportError(f"{directory} already exists. An import is never overwritten.")
    directory.mkdir(parents=True)
    rows = []
    for record in records:
        data = record.to_bytes()
        (directory / obs.record_name(epoch, record.sequence)).write_bytes(data)
        rows.append({"epoch": epoch, "sequence": record.sequence, "opportunity": f"{record.header['opportunity']:016x}",
                     "depth": None, "bytes": len(data), "t_publish_ns": record.header["t_publish_ns"], "t_read_ns": None,
                     "delay_ns": None, "intact": True, "file": True})
    report = {"schema": obs.CONSUMER_SCHEMA, "reader": "framework-import", "definition": f"{obs.DEFINITION:016x}",
              "wait": None, "epoch": epoch, "ended": "imported", "host": HOST,
              "counts": {"published": len(rows), "kept": len(rows), "not_kept": 0}, "records": rows}
    (directory / "consumer.json").write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    return report


# ---------------------------------------------------------------- a replay of the tap
def read_replay(directory, stimulus):
    """The record and the lines of one replay of the tap, held to the stimulus they name and to their own hash."""
    directory = Path(directory)
    try:
        summary = read_json(directory / "replay.json")
        lines = [json.loads(line) for line in (directory / "replay.jsonl").read_text(encoding="ascii").splitlines() if line]
    except (OSError, ValueError) as error:
        raise FrameworkImportError(f"{directory} holds no readable replay of the tap: {error}") from None
    if summary.get("schema") != REPLAY_SCHEMA or summary.get("lines_sha256") != file_sha256(directory / "replay.jsonl"):
        raise FrameworkImportError(f"{directory / 'replay.json'} is no {REPLAY_SCHEMA} record with the lines it names")
    record = stimulus.record
    if summary.get("stimulus_sha256") != record["sha256"] or summary.get("cell") != record["cell"]:
        raise FrameworkImportError(f"the replay in {directory} is of the stimulus {summary.get('stimulus_id')} of the cell "
                                   f"{summary.get('cell')}, and not of {record['stimulus_id']} of the cell {record['cell']}")
    if summary.get("channel_filter") not in FILTER_NAMES:
        raise FrameworkImportError(f"the replay names the channel filter {summary.get('channel_filter')!r}")
    return summary, lines


def read_estimate(directory, bound):
    """One estimate of a replay line, held to its hash: float32 in the shape its line names."""
    data = (Path(directory) / bound["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != bound["sha256"] or bound.get("dtype") != "<f4":
        raise FrameworkImportError(f"{bound['file']} is not the float32 estimate that its line names by hash")
    return np.frombuffer(data, dtype="<f4").reshape(tuple(bound["shape"]))


def sources_of(stimulus):
    """grant -> (sensing source, lattice) from the copies that the stimulus holds, each against its hash."""
    made = {}
    for name in stimulus.record["grants"]:
        try:
            source = pl.load_source(stimulus.sensing(name))
        except pl.PilotLsPlanError as error:
            raise FrameworkImportError(f"the sensing source of the grant {name} of the stimulus: {error}") from None
        made[name] = (source, views.Lattice(source))
    return made


def import_replay(stimulus, replay_dir, output, epoch=1, scaled=True):
    """Every estimate of one replay as observation records: two archives and the import record under the key host.

    output/consumer-o2 holds the matched filter and output/consumer-o3 the filtered estimate,
    one record per opportunity in the order of the stimulus, and output/import.json what was
    mapped: the stimulus, the replay, the channel filter, the declared scale of each grant and
    the count of valid elements. scaled False keeps the amplitude of the Framework.
    """
    output = Path(output)
    if output.exists():
        raise FrameworkImportError(f"{output} already exists. An import is never overwritten.")
    summary, lines = read_replay(replay_dir, stimulus)
    record = stimulus.record
    sources, clock = sources_of(stimulus), reference.SlotClock()
    by_sequence = {line["sequence"]: line for line in lines}
    made = {name: [] for name in ESTIMATES}
    scales, counts = {}, {name: {"records": 0, "elements": 0, "valid": 0} for name in ESTIMATES}
    for item in record["opportunities"]:
        line = by_sequence.get(item["sequence"])
        if line is None:
            continue
        if line["opportunity_key"] != item["opportunity_key"] or line["grant_id"] != item["grant_id"]:
            raise FrameworkImportError(f"the line {item['sequence']} of the replay is of another opportunity than the "
                                       "stimulus holds there")
        grant = record["grants"][item["grant_id"]]
        source, lattice = sources[item["grant_id"]]
        inner = grant["receiver"]["inner"]
        scale = declared_scale(grant["receiver"]["convention"]) if scaled else None
        scales[item["grant_id"]] = scale
        absolute = clock.absolute_slot(item["realization_id"], source.scs_khz, item["sfn"], item["slot"])
        for name in ESTIMATES:
            parts = read_estimate(replay_dir, line["estimates"][name])
            values, valid = to_view(source, lattice, inner, grant["sensing"]["antenna_map"],
                                    comb_values(parts, inner, record["carrier"]["rx_ports"]), scale)
            made[name].append(record_of(source, values, valid, name, summary["channel_filter"], item,
                                        grant["record_sha256"], absolute, epoch, len(made[name])))
            counts[name]["records"] += 1
            counts[name]["elements"] += int(valid.size)
            counts[name]["valid"] += int(valid.sum())
    if not made["matched_filter"]:
        raise FrameworkImportError(f"the replay in {replay_dir} holds no opportunity of the stimulus")
    output.mkdir(parents=True)
    for name, what in ESTIMATES.items():
        write_archive(output / what["archive"], made[name], epoch)
    result = {
        "schema": IMPORT_SCHEMA, "host": HOST, "stimulus_id": record["stimulus_id"], "stimulus_sha256": record["sha256"],
        "cell": record["cell"], "label": record["label"], "channel_filter": summary["channel_filter"],
        "replay": {"sha256": file_sha256(Path(replay_dir) / "replay.json"), "lines_sha256": summary["lines_sha256"],
                   "engines": summary.get("engines"), "gpu": summary.get("gpu"), "executor": summary.get("executor")},
        "layout": reference.LAYOUT, "dtype": reference.DTYPE, "epoch": epoch,
        "estimates": {name: dict(what, **counts[name]) for name, what in ESTIMATES.items()},
        "amplitude": {"scaled": scaled, "declared_scale": scales,
                      "rule": "an estimate of the Framework divided once, in double precision, by the amplitude of the "
                              "DM-RS of the grant over sqrt(energy): the convention of the observer"},
        "opportunities": {"of": len(record["opportunities"]), "imported": len(made["matched_filter"])}}
    (output / IMPORT_FILE).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return result


def open_import(directory):
    """The import record of a directory and its two verified archives: (record, {"o2", "o3"})."""
    directory = Path(directory)
    try:
        record = read_json(directory / IMPORT_FILE)
        archives = {what["archive"][-2:]: obs.open_archive(directory / what["archive"]) for what in ESTIMATES.values()}
    except (OSError, ValueError, obs.ObsError) as error:
        raise FrameworkImportError(f"{directory} holds no readable import: {error}") from None
    if record.get("schema") != IMPORT_SCHEMA or record.get("host") != HOST:
        raise FrameworkImportError(f"{directory / IMPORT_FILE} is no {IMPORT_SCHEMA} record of the host {HOST}")
    return record, archives


# ---------------------------------------------------------------- the other receiver, and the stored channel
class Capture:
    """A kept replay of DeepSig-OCUDU: its tapped plan, the channel plan that plan leads to, and both archives.

    plan is the path of the plan of the tapped run, and o2 and o3 the directories of its two
    consumers. The channel plan is read where the replay plan of the tapped plan binds it, each
    file against the hash that names it, unless channel names it directly: a capture of the
    matrix of I-06 keeps it beside its plan.
    """

    def __init__(self, plan, o2, o3, channel=None):
        try:
            self.plan_path = Path(plan)
            self.plan = read_json(plan)
            if channel is None:
                bound = self.plan["replay_plan"]
                if file_sha256(bound["path"]) != bound["sha256"]:
                    raise FrameworkImportError(f"{bound['path']} is not the replay plan that {plan} binds by hash")
                bound = read_json(bound["path"])["channel_plan"]
                if file_sha256(bound["path"]) != bound["sha256"]:
                    raise FrameworkImportError(f"{bound['path']} is not the channel plan that the replay plan binds by hash")
                channel = bound["path"]
            self.channel_path = Path(channel)
            self.channel = read_json(channel)
            self.archives = {"o2": obs.open_archive(o2), "o3": obs.open_archive(o3)}
            self.sources = {item["grant_id"]: pl.load_source(item) for item in self.plan["sources"]}
        except (OSError, ValueError, KeyError, TypeError, obs.ObsError, pl.PilotLsPlanError) as error:
            raise FrameworkImportError(f"the capture of {plan} cannot be read: {error}") from None
        self.lattices = {name: views.Lattice(source) for name, source in self.sources.items()}

    def stages(self, record):
        """The two stages that the capture kept of the opportunity of one O2 record: {stage: (values, valid)}."""
        executed = self.archives["o3"].by_opportunity.get(record.header["opportunity"])
        made = {"o2_pilot_ls": views.o2_view(record)}
        if executed is not None:
            made["o3_executed"] = views.o3_view(executed, record)
        return made


class Channel:
    """The stored channel behind a channel plan on the pilot support: the stage o0_reference. Evaluator only.

    It opens the entries that the plan names, so it exists where the set does: on the host that
    exported the stimulus. noise() is the noise level of the entry of a realization.
    """

    def __init__(self, plan):
        try:
            self.gain = plan["gain"]["value"]
            names = {name: case for case, name in episodes.FILES.items() if case in episodes.CASES}
            self.entries, self.owner, self.levels = {}, {}, {}
            for source in plan["sources"]:
                path = Path(source["h"]["path"])
                if str(path.parent) not in self.entries:
                    self.entries[str(path.parent)] = views.Entry(path.parent)
                key = reference.opaque_key(source["realization_id"])
                self.owner[key] = (str(path.parent), names[path.name])
                try:
                    self.levels[key] = read_json(path.parent / "manifest.json")["noise"]["snr_db"]
                except (OSError, ValueError, KeyError, TypeError):
                    self.levels[key] = None
            self.where = {(reference.opaque_key(item["realization_id"]), reference.opaque_key(item["opportunity_id"])):
                          item["index"] for item in plan["opportunities"]}
        except (KeyError, TypeError, views.StageViewError) as error:
            raise FrameworkImportError(f"the channel plan does not name the entries it replays: {error!r}") from None

    def noise(self, episode_key):
        return self.levels.get(episode_key)

    def reference(self, lattice, episode_key, opportunity_key):
        """g H of one opportunity on a pilot rectangle: (values, valid), or None where the plan does not hold it."""
        index = self.where.get((episode_key, opportunity_key))
        if index is None or episode_key not in self.owner:
            return None
        directory, case = self.owner[episode_key]
        return views.o0_view(lattice, self.entries[directory].h(case, index), self.gain)

    def close(self):
        for entry in self.entries.values():
            entry.close()


def view_of(record):
    """(values, valid) of a record in the layout of the observer, whatever receiver wrote it."""
    try:
        return views.o2_view(record)
    except views.StageViewError as error:
        raise FrameworkImportError(str(error)) from None


def keys_of(record):
    """The join keys of a record as text: (episode, opportunity, grant)."""
    header = record.header
    return f"{header['episode']:016x}", f"{header['opportunity']:016x}", f"{header['grant']:016x}"


def stimulus_of(directory, verify=True):
    try:
        return stimuli.open_stimulus(directory, verify)
    except stimuli.StimulusError as error:
        raise FrameworkImportError(str(error)) from None
