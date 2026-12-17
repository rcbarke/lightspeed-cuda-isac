"""The channels of the room as the trainer of the pinned channel filter reads them (implementation index I-18).

The trainer of the fourth channel filter of the pinned Aerial Framework reads clean channels and
nothing else: train_data.safetensors and val_data.safetensors, each one tensor H__sc_sym_rxant,
[channel][subcarrier][symbol][antenna], as a real and an imaginary part in single precision,
with a dataset_config.yaml beside them that names the count of blocks
(ran/py/src/ran/phy/jax/pusch/ai_tukey_filter/train_ai_tukey_filter_model.py: _load_channel_data).
It applies the DM-RS and the noise itself. A research set stores that very tensor for every
opportunity, [opportunity][antenna][port][symbol][subcarrier] at its absolute amplitude, so the
training entries of a PUSCH set are the channels of a fit once their axes are put in the order of
the trainer and their level is that at which the tap presents a grid.

  the level   the model reads the noise and the total energy of a delay profile in dB as they are.
              The grid of the receiver carries the gain of its entry, calibration.grid_gain, which
              brings the target-absent case of that entry to one, and the matched filter of the
              Framework divides by sqrt(energy) where the grant boosts its DM-RS: the tap presents
              a channel H of an entry as the grid gain of that entry times the declared amplitude
              factor times H. Every channel is written at the level of its own entry, so that a
              fit on them has a gain of one. The entries of one set hold more than one grid gain,
              one for each target-absent case that they were calibrated on
  the groups  the target-present member of every opportunity of the training entries is the
              training file, and that of the validation entries the validation file. An entry of
              the group held_out or reserve is opened by nothing here, and another group than the
              two is refused before a file is opened
  the file    the safetensors layout, written here without the library: eight bytes of header
              length, a JSON header that names each tensor with its type, its shape and its
              offsets, and the tensors. A unit module holds a file of this writer against the
              reader of the trainer

NumPy on the CPU. Nothing of the Framework is imported: the two stacks exchange files.
"""

import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import time

import numpy as np

from ..evaluation import trained_filter as records
from . import aerial_stimulus as stimuli
from . import grant as grants
from . import grid_apply
from . import research_set as rs

TENSOR = records.CHANNEL_TENSOR
CASE = "b"
CASE_FILE = "b_h.npy"
PARTS = {"train": "training", "val": "validation"}
RECORD_FILE = "channels.json"
CONFIG_FILE = "dataset_config.yaml"
HEADER_ALIGN = 8
NOISE_RULE_TOLERANCE_DB = 0.01


class ChannelsError(ValueError):
    """The channels of a fit cannot be written, or a file of them is refused. The message says why."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------- the file that the trainer reads
def header_of(count, subcarriers, symbols=records.SYMBOLS, antennas=records.ANTENNAS):
    """The safetensors header of one file of channels, as bytes, with the offset of each part behind it."""
    size = count * subcarriers * symbols * antennas * 4
    shape = [count, subcarriers, symbols, antennas]
    header = {f"{TENSOR}.imag": {"dtype": "F32", "shape": shape, "data_offsets": [0, size]},
              f"{TENSOR}.real": {"dtype": "F32", "shape": shape, "data_offsets": [size, 2 * size]}}
    text = json.dumps(header, separators=(",", ":")).encode("ascii")
    text += b" " * (-len(text) % HEADER_ALIGN)
    return struct.pack("<Q", len(text)) + text, {"imag": 0, "real": size}, size


def create(path, count, subcarriers):
    """A new file of count channels, with its header written and its two parts mapped for writing: (real, imag).

    The parts are filled channel by channel and the maps are flushed by the caller, so a body of
    any size is written without holding it in memory.
    """
    path = Path(path)
    if path.exists():
        raise ChannelsError(f"{path} already exists. A body of channels is written once.")
    head, offsets, size = header_of(count, subcarriers)
    with open(path, "wb") as stream:
        stream.write(head)
        stream.truncate(len(head) + 2 * size)
    shape = (count, subcarriers, records.SYMBOLS, records.ANTENNAS)
    return tuple(np.memmap(path, dtype="<f4", mode="r+", offset=len(head) + offsets[part], shape=shape)
                 for part in ("real", "imag"))


def read_header(path):
    """The header of a safetensors file as a dict, without its metadata, and the offset of its data."""
    with open(path, "rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ChannelsError(f"{path} holds no header")
        (length,) = struct.unpack("<Q", raw)
        if not 0 < length < 100_000_000:
            raise ChannelsError(f"{path} names a header of {length} bytes")
        try:
            header = json.loads(stream.read(length).decode("utf-8"))
        except ValueError as error:
            raise ChannelsError(f"the header of {path} is no JSON: {error}") from None
    header.pop("__metadata__", None)
    return header, 8 + length


def open_parts(path, blocks):
    """The two parts of a file of channels, mapped read only: (real, imag). The file is held to the tensor that the
    trainer reads first, by its header."""
    header, start = read_header(path)
    refusal = records.tensor_refusal(header, blocks)
    if refusal:
        raise ChannelsError(f"{path}: {refusal}")
    made = []
    for part in ("real", "imag"):
        item = header[f"{TENSOR}.{part}"]
        made.append(np.memmap(path, dtype="<f4", mode="r", offset=start + item["data_offsets"][0],
                              shape=tuple(item["shape"])))
    return tuple(made)


def mean_power(real, imag, chunk=256):
    """The mean power of the channels of a file, in double precision, formed in pieces."""
    total, count = 0.0, 0
    for begin in range(0, real.shape[0], chunk):
        first = np.asarray(real[begin:begin + chunk], dtype=np.float64)
        second = np.asarray(imag[begin:begin + chunk], dtype=np.float64)
        total += float((first * first).sum() + (second * second).sum())
        count += first.size
    return total / count if count else 0.0


def dataset_config(blocks, extra=None):
    """dataset_config.yaml as the trainer reads it: it takes num_prb and nothing else (train_ai_tukey_filter_model)."""
    lines = [f"num_prb: {int(blocks)}", "num_sc_per_prb: 12"]
    lines += [f"{key}: {json.dumps(value)}" for key, value in sorted((extra or {}).items())]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the channels of a research set
def to_trainer(stored):
    """One opportunity of an entry, [antenna][symbol][subcarrier], in the order of the trainer:
    [subcarrier][symbol][antenna]."""
    stored = np.asarray(stored)
    if stored.ndim != 3 or stored.shape[0] != records.ANTENNAS or stored.shape[1] != records.SYMBOLS:
        raise ChannelsError(f"the stored channel of an opportunity has the shape {list(stored.shape)}, and not "
                            f"[{records.ANTENNAS} antennas][{records.SYMBOLS} symbols][subcarrier]")
    return stored.transpose(2, 1, 0)


def rows_of(manifest, group, protocol):
    """The entries of one group of a set that a fit may read. Another group than training and validation is refused
    here, before the reader of the set is asked: nothing of this module opens an entry of held_out or reserve."""
    refusal = records.groups_refusal([group])
    if refusal:
        raise ChannelsError(f"the set {manifest.get('set_id')}: {refusal}")
    return rs.rows_of(manifest, group, protocol)


def level_of(entry_manifest):
    """The level at which the tap presents the stored channel of an entry: {"grid_gain", "declared_scale", "factor"}.

    The grid of the receiver is Y = g (H X + W) with the gain of the entry, and the matched filter
    of the Framework divides by sqrt(energy) where the grant boosts its DM-RS: its estimate is the
    stored channel times g times the amplitude of the grant over sqrt(energy).
    """
    gain, power = grid_apply.entry_calibration(entry_manifest)
    convention = stimuli.receiver_parameters(grants.build(entry_manifest["grant"]))["convention"]
    scale = float(convention["dmrs_amplitude_grant"]) / float(convention["dmrs_amplitude_framework"])
    return {"grid_gain": gain, "reference_power": power, "declared_scale": scale, "factor": gain * scale}


def entry_levels(set_dir, rows):
    """The level at which the tap presents each entry of some rows of a set, from the manifest of each: a list of
    level records in the order of the rows. An entry whose manifest gives no level is refused by its name."""
    found = []
    for row in rows:
        try:
            manifest = json.loads((Path(set_dir) / row["directory"] / "manifest.json").read_text(encoding="ascii"))
            level = level_of(manifest)
            if not all(type(level[key]) in (int, float) and math.isfinite(level[key]) and level[key] > 0
                       for key in ("grid_gain", "declared_scale", "factor")):
                raise ValueError(f"its level is {level}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ChannelsError(f"the entry {row.get('episode_id')} of {row.get('directory')} gives no level at which "
                                f"the tap presents it: {type(error).__name__}: {error}") from None
        found.append(level)
    return found


def levels_summary(levels):
    """What the levels of some entries are together: {"by", "entries", "distinct", "grid_gain", "declared_scale",
    "factor"}, each of the three as its smallest and its largest value."""
    if not levels:
        raise ChannelsError("a body of channels holds an entry")
    made = {"by": "entry", "entries": len(levels), "distinct": len({level["factor"] for level in levels})}
    for key in ("grid_gain", "declared_scale", "factor"):
        made[key] = {"min": min(level[key] for level in levels), "max": max(level[key] for level in levels)}
    made["spread_db"] = 20.0 * math.log10(made["factor"]["max"] / made["factor"]["min"])
    return made


def site_levels(set_dir, protocol, limit=None):
    """The levels of every entry that a fit on a set would read, from the manifests alone: no array is opened and
    nothing is written. {"set", "counts": {part: entries}, "level": the summary, "by_part": {part: the summary}}."""
    set_dir = Path(set_dir)
    manifest = rs.load_manifest(set_dir)
    by_part, every = {}, []
    for part, group in PARTS.items():
        rows = rows_of(manifest, group, protocol)
        rows = rows[:limit] if limit else rows
        if not rows:
            raise ChannelsError(f"the set {manifest['set_id']} holds no entry of the group {group}")
        levels = entry_levels(set_dir, rows)
        by_part[part] = levels_summary(levels)
        every += levels
    return {"set": manifest["set_id"], "counts": {part: found["entries"] for part, found in by_part.items()},
            "level": levels_summary(every), "by_part": by_part}


def write_site(set_dir, protocol, output, limit=None, verify=True, progress=None):
    """Write the channels of a PUSCH set for a fit and return their record filter-channels/v1.

    The copy of the set is held to its manifest first: every file of every entry that is read
    has the size and the hash that the manifest names. Every channel is written at the level at
    which the tap presents its own entry, and the level of every entry is formed before a byte
    is written. limit keeps the first entries of each group, for a quick check. The directory
    is new, and a body is written once.

    A body is written beside its place, in <output>.partial, and moved there whole with its
    record. What an attempt that did not end left in that directory is a body of nothing: no
    record names it and nothing reads it. It is removed here, by the attempt that failed where
    it can and by the next one where it could not, and progress is told so.
    """
    set_dir, output = Path(set_dir), Path(output)
    manifest = rs.load_manifest(set_dir)
    if output.exists():
        raise ChannelsError(f"{output} already exists. A body of channels is written once.")
    staging = output.with_name(output.name + ".partial")
    if staging.exists():
        left = sum(item.stat().st_size for item in staging.rglob("*") if item.is_file())
        shutil.rmtree(staging)
        if progress:
            progress(f"{staging.name} held {left} bytes of an attempt that did not end, with no record: removed, and "
                     "the body is written again")
    chosen = {}
    for part, group in PARTS.items():
        rows = rows_of(manifest, group, protocol)
        chosen[part] = rows[:limit] if limit else rows
        if not chosen[part]:
            raise ChannelsError(f"the set {manifest['set_id']} holds no entry of the group {group}")
    if verify:
        for part, rows in chosen.items():
            for row in rows:
                problem = rs._verify_row(set_dir, row)
                if problem:
                    raise ChannelsError(f"the copy of the set {manifest['set_id']} on this host is not the set: {problem}")
    # Everything that can refuse an entry is asked before the directory is made: its level, its array and its grid.
    levels = {part: entry_levels(set_dir, rows) for part, rows in chosen.items()}
    shapes, subcarriers = {}, set()
    for part, rows in chosen.items():
        shapes[part] = []
        for row in rows:
            stored = np.load(set_dir / row["directory"] / CASE_FILE, mmap_mode="r", allow_pickle=False)
            if stored.ndim != 5 or stored.shape[2] != 1 or stored.dtype != np.dtype("<c8"):
                raise ChannelsError(f"{row['directory']}/{CASE_FILE} is not complex64 [opportunity][antenna][one port]"
                                    "[symbol][subcarrier]")
            shapes[part].append(stored.shape)
            del stored
        found = {shape[4] for shape in shapes[part]}
        if len(found) != 1:
            raise ChannelsError(f"the entries of the group {PARTS[part]} hold {sorted(found)} subcarriers: one grid")
        subcarriers |= found
    if len(subcarriers) != 1:
        raise ChannelsError(f"the groups of the set hold {sorted(subcarriers)} subcarriers: one grid")
    subcarriers = subcarriers.pop()
    blocks = subcarriers // 12
    began = time.monotonic()
    staging.mkdir(parents=True)
    try:
        counts, power, files, entries = {}, {}, {}, {}
        for part, rows in chosen.items():
            total = sum(shape[0] for shape in shapes[part])
            real, imag = create(staging / f"{part}_data.safetensors", total, subcarriers)
            at, entries[part] = 0, []
            for number, (row, level) in enumerate(zip(rows, levels[part])):
                stored = np.load(set_dir / row["directory"] / CASE_FILE, mmap_mode="r", allow_pickle=False)
                for index in range(stored.shape[0]):
                    values = to_trainer(stored[index, :, 0]) * np.float64(level["factor"])
                    real[at], imag[at] = values.real.astype("<f4"), values.imag.astype("<f4")
                    at += 1
                entries[part].append({"episode_id": row["episode_id"], "group": row["group"], "trajectory": row["trajectory"],
                                      "opportunities": int(stored.shape[0]), "manifest_sha256": row["manifest_sha256"],
                                      "grid_gain": level["grid_gain"], "declared_scale": level["declared_scale"],
                                      "factor": level["factor"]})
                del stored
                if progress and (number + 1) % 20 == 0:
                    progress(f"{part}: {number + 1} of {len(rows)} entries, {at} of {total} channels")
            real.flush()
            imag.flush()
            counts[part], power[part] = total, mean_power(real, imag)
            del real, imag
            path = staging / f"{part}_data.safetensors"
            files[path.name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
        (staging / CONFIG_FILE).write_text(dataset_config(blocks, {"source": manifest["set_id"]}), encoding="ascii")
        files[CONFIG_FILE] = {"sha256": file_sha256(staging / CONFIG_FILE), "bytes": (staging / CONFIG_FILE).stat().st_size}
        level = dict(levels_summary([level for part in chosen for level in levels[part]]),
                     by_part={part: levels_summary(levels[part]) for part in chosen})
        record = records.check_channels({
            "schema": records.CHANNELS_SCHEMA, "label": records.LABEL, "body": "site", "kind": "research_set",
            "tensor": {"name": TENSOR, "axes": ["channel", "subcarrier", "symbol", "antenna"], "dtype": "F32",
                       "parts": ["real", "imag"], "blocks": blocks},
            "counts": counts, "mean_power": power, "files": files,
            "source": {"set": manifest["set_id"], "manifest_sha256": file_sha256(set_dir / "manifest.json"),
                       "member": "the target-present member of every opportunity", "case": CASE, "groups": dict(PARTS),
                       "level": level, "entries": entries, "limit": limit, "verified": bool(verify)},
            "seconds": time.monotonic() - began,
            "states": "the stored channels of the set in the axes of the trainer, each at the level at which the tap "
                      "presents the grid of its own entry: the grid gain of that entry times the amplitude of the DM-RS of "
                      "the grant over sqrt(energy). Every entry names its level"})
        (staging / RECORD_FILE).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="ascii")
        staging.rename(output)
    except BaseException:
        # An attempt that ends here, by a fault or by the hand of its owner, leaves nothing to ask the next one about.
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return record


def stored_at_level(set_dir, row_directory, case, index):
    """One stored channel of an entry as the trainer reads a channel, at the level of the tap, with that level:
    (complex64 [subcarrier][symbol][antenna], level record). For the check of the level, on single opportunities."""
    directory = Path(set_dir) / row_directory if set_dir is not None else Path(row_directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="ascii"))
    level = level_of(manifest)
    stored = np.load(directory / {"a": "a_h.npy", "b": CASE_FILE}[case], mmap_mode="r", allow_pickle=False)
    values = (to_trainer(stored[index, :, 0]) * np.float64(level["factor"])).astype("<c8")
    return values, dict(level, snr_db=manifest["noise"]["snr_db"], episode_id=manifest["episode_id"],
                        noise_power=grid_noise_power(manifest, level))


def grid_noise_power(entry_manifest, level=None):
    """The noise power that an entry holds on a resource element of the grid of the receiver: (grid_gain sigma)^2.

    The grid is Y = g (H X + W) with E|W|^2 = sigma^2, both of the manifest of the entry. A set
    forms sigma^2 as its reference power over 10^(snr_db / 10) and its gain as one over the root
    of that reference power, so this is 10^(-snr_db / 10) where the entry follows both rules. It
    is read from the two recorded numbers and held against that figure.
    """
    level = level or level_of(entry_manifest)
    noise = entry_manifest.get("noise") or {}
    sigma, named = noise.get("sigma"), noise.get("snr_db")
    if not isinstance(sigma, (int, float)) or isinstance(sigma, bool) or not sigma > 0:
        raise ChannelsError(f"the entry {entry_manifest.get('episode_id')} records no noise.sigma above zero")
    power = (float(level["grid_gain"]) * float(sigma)) ** 2
    if isinstance(named, (int, float)) and not isinstance(named, bool) \
            and abs(10.0 * math.log10(power) + float(named)) > NOISE_RULE_TOLERANCE_DB:
        raise ChannelsError(f"the entry {entry_manifest.get('episode_id')} names the noise level {named:g} dB, and its "
                            f"grid gain and its sigma hold {-10.0 * math.log10(power):.4f} dB against its reference "
                            "power: the noise of its grid is not that of its rule")
    return power
