"""A causal encoder of the receiver's context: histories, sample sets, the fit and the frozen model (implementation index I-14, selector causal_encoders).

A lean pass of Sprint 6.5 for hypothesis H3. The cuSense-like chain of Sprint 3.5 averages the
uplink slots of one TDD period into one window and decides on the average, and it answers a
window that lacks a slot with a gap. A scheduler leaves slots without a grant and moves the
allocation from slot to slot, so this module keeps the opportunities of the same window apart:

  history   the records of one window, in the order of the ring: one to as many as the window has
            slots. Each is placed at the offset of its allocation on the frame of the window
            specification, and the rest of its frame is not valid. A slot without a grant holds
            no record. The history carries no state across a window: a new episode, a new epoch
            or a time that went back starts it again, and a history after a reset equals that of
            a new stream
  frame     X_t[a, k] of one record: the mean over its DM-RS symbols of |H_t| - |H_B|, minus a
            mean and over a scale. These are the formulas of the accepted front end, applied to
            one record in place of the average of a window. An element that is not valid is 0,
            whatever its value was
  context   the conditioning input of ocudu_cuda_isac.sensing.conditioning, one mask row and a
            few scalars per record. An arm of the axis conditioning reads it or reads zeros
  model     the entry gru of ocudu_cuda_isac.sensing.models.gru: one presence logit per history,
            decided when the window ends

A decision reads the records of its own window and nothing behind them. The label, the scene
and the position of a target are fields of a sample row, which a fit reads and a model never
sees: Model.score takes the tensors of a history and no row.

The steps that are not new are called and not copied: the refusal of a record, its planes, its
place on the frame, the subtraction of the background and the z-score are those of
ocudu_cuda_isac.sensing.cusense, and the threshold is frozen by
ocudu_cuda_isac.sensing.presence.calibrate_threshold.

NumPy and PyTorch. This module imports nothing of a host, a simulator or an episode. The two
libraries and the reference chains, which are written in them, are imported by the functions
that use them, so that the module imports on a host without NumPy and on one without PyTorch,
as every module of the package outside the reference chains does. Such a host reads the names
of the records and of the files, and forms no history.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

from . import conditioning
from .models import gru

HISTORY_SCHEMA = "context-history/v1"
SAMPLE_SCHEMA = "context-sample/v1"
ARTIFACT_SCHEMA = "context-artifact/v1"
SETTINGS_SCHEMA = "context-train-config/v1"
# The files of an artifact, the epsilon of the z-score and the settings of the optimizer are those of the accepted
# front end, ocudu_cuda_isac.sensing.cusense, written out: the front end is not imported when this file is read.
# tests/unit/test_causal_encoders.py holds each equal to the one it is written from.
MODEL_FILE, TEMPLATE_FILE, TEMPLATE_COUNT_FILE, WEIGHTS_FILE = ("model.json", "template.c64", "template.count.u4",
                                                               "weights.f32")
ARTIFACT_FILES = (MODEL_FILE, TEMPLATE_FILE, TEMPLATE_COUNT_FILE, WEIGHTS_FILE)
ANSWERS = ("ok", "gap", "invalid")      # what the window stream of Sprint 3.5 answers on the same records
SPLITS = ("training", "validation")
EPSILON = 1e-8
TENSORS = (("values", "<c8"), ("valid", "u1"), ("mask", "<f4"), ("context", "<f4"), ("present", "u1"))
SAMPLE_FIELDS = ("schema", "window", "episode", "split", "scene", "pair", "label", "pattern", "held_out", "period",
                 "records", "slots", "accepted", "spec_sha256", "elements", "producer_steps", "shape", "context", "index",
                 "sha256")
SETTINGS_FIELDS = ("schema", "model_id", "conditioning", "model", "optimizer", "seed", "device", "min_per_class",
                   "threshold")
OPTIMIZER_SETTINGS = ("entry", "learning_rate", "batch_size", "epochs", "weight_decay")
ARTIFACT_FIELDS = ("schema", "model_id", "entry", "conditioning", "input", "template", "normalizer", "model", "weights",
                   "threshold", "fitted_under", "output", "sha256")
OUTPUT = {"frame": "X_t[a, k] = (the mean over the DM-RS symbols of |H_t[a, k, s]| - |H_B[a, k, s]| - mean) / (scale + "
                   "epsilon) for the record t of the history; 0 where no symbol is valid",
          "presence_logit": "one logit per history, decided when its window ends",
          "decision": "present where the logit lies above the frozen threshold",
          "state": "the state of the encoder starts at zero with every history"}
CHUNK = 64  # histories that are turned into frames at a time


class CausalError(ValueError):
    """A history, a sample set, a fit or an artifact of the causal encoder violates the documented interface."""


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _fields(value, fields, name):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise CausalError(f"{name} requires exactly {', '.join(fields)}")
    return value


def history_slots(spec):
    """The length of a history: the slots of the window of a specification."""
    return len(spec["window"]["slots_in_period"])


def history_shape(spec):
    """[T, A, K, S] of the history of a specification: slots, array elements, positions and DM-RS symbols."""
    from . import cusense

    return [history_slots(spec)] + cusense.shape_of(spec)


# ---------------------------------------------------------------- histories
class History:
    """One closed history: its line and its tensors.

    values is complex64 [T, A, K, S] and valid bool of the same shape; mask is float32 [T, K],
    context float32 [T, C] and present float32 [T]. The records fill the first places in the
    order of the ring, and a place behind the last record is zero in every tensor.
    """

    def __init__(self, line, values, valid, mask, context, present):
        self.line, self.values, self.valid, self.mask, self.context, self.present = line, values, valid, mask, context, present

    def tensors(self):
        return {"values": self.values, "valid": self.valid, "mask": self.mask, "context": self.context,
                "present": self.present}


class HistoryStream:
    """The causal history stream of one window specification. push() takes the records in the order of the ring.

    A history closes with the record of the last slot of its window, with the first record of a
    later window, with a reset, or with flush() when the ring ends: in each case it holds the
    records of its own window and no other. Nothing is carried from one history to the next but
    the time of the record before, which the conditioning input reads as a gap.
    """

    def __init__(self, spec):
        from . import cusense

        self.spec = cusense.check_spec(spec)
        self.sha256 = cusense.spec_sha256(spec)
        self.slots = spec["window"]["slots_in_period"]
        self.steps, self.period_slots = len(self.slots), spec["radio"]["period_slots"]
        self.shape = cusense.shape_of(spec)
        self.width = conditioning.context_width(spec)
        self.counts = dict.fromkeys(("records", "rejected", "passed", "resets", "histories", "mixed") + ANSWERS, 0)
        self.rejected = []
        self._reset()

    def _reset(self):
        self.key = self.period = None
        self.last_slot = -1
        self.held = []
        self.before = self.window_before = None  # the first sample of the record before, and of the one before the window

    def _close(self):
        """The history of the records held, or nothing where they are of two arrays or two chains of steps."""
        import numpy as np

        held, self.held = self.held, []
        period, self.period = self.period, None
        if not held:
            return []
        if len({sample["elements"] for sample in held}) != 1 or len({tuple(sample["steps"]) for sample in held}) != 1:
            self.counts["mixed"] += 1
            return []
        rx, positions, symbols = self.shape
        count = len(held)
        values = np.zeros((self.steps, rx, positions, symbols), dtype=np.complex64)
        valid = np.zeros((self.steps, rx, positions, symbols), dtype=bool)
        for index, sample in enumerate(held):
            start, width = sample["offset"], sample["values"].shape[1]
            values[index, :, start:start + width, :] = sample["values"]
            valid[index, :, start:start + width, :] = sample["valid"]
        try:
            mask, context = conditioning.form([sample["record"] for sample in held], self.spec, self.window_before)
        except conditioning.ConditioningError as error:
            raise CausalError(f"the window {period} gives no conditioning input: {error}") from None
        padded_mask = np.zeros((self.steps, positions), dtype=np.float32)
        padded_context = np.zeros((self.steps, self.width), dtype=np.float32)
        padded_mask[:count], padded_context[:count] = mask, context
        present = np.zeros(self.steps, dtype=np.float32)
        present[:count] = 1.0
        # What the window stream of Sprint 3.5 answers on these records: it needs every slot of the window.
        if count != self.steps:
            answer = "gap"
        else:
            filled = valid.any(axis=0)
            answer = "ok" if filled.sum() / filled.size >= self.spec["window"]["min_valid_fraction"] else "invalid"
        epoch, episode = self.key
        first = held[0]
        line = {"schema": HISTORY_SCHEMA, "window": {"id": f"{epoch}/{episode:016x}/{period}", "epoch": epoch,
                                                     "episode": f"{episode:016x}", "period": period},
                "records": count, "slots": [sample["slot_in_period"] for sample in held], "accepted": answer,
                "spec_sha256": self.sha256, "elements": list(first["elements"]), "producer_steps": list(first["steps"]),
                "contributing": [{"sequence": sample["sequence"], "opportunity": sample["opportunity"],
                                  "absolute_slot": sample["absolute_slot"], "first_position": sample["offset"],
                                  "positions": int(sample["values"].shape[1])} for sample in held],
                "gaps_ms": [conditioning.gap_ms(held[index]["record"], held[index - 1]["record"])
                            for index in range(1, count)],
                "t_ready_ns": held[-1]["record"].header["t_ready_ns"],
                "valid_elements": int(valid.sum())}
        self.counts["histories"] += 1
        self.counts[answer] += 1
        return [History(line, values, valid, padded_mask, padded_context, present)]

    def push(self, record):
        """Take the next record of the ring. Returns the histories that it closes, oldest first."""
        from . import cusense

        self.counts["records"] += 1
        problem = cusense.refusal(record, self.spec)
        if problem is not None:
            self.counts["rejected"] += 1
            self.rejected.append({"sequence": record.header["sequence"], "reason": problem})
            return []
        header = record.header
        key, slot = (header["epoch"], header["episode"]), header["absolute_slot"]
        closed = []
        if key != self.key or slot <= self.last_slot:
            # Another epoch, another episode or a time that went back: a new history, with nothing of the old one.
            closed += self._close()
            if self.key is not None:
                self.counts["resets"] += 1
            self._reset()
            self.key = key
        self.last_slot = slot
        period, position = divmod(slot, self.period_slots)
        if position not in self.slots:
            self.counts["passed"] += 1
            return closed
        if self.period is not None and period != self.period:
            closed += self._close()
        if self.period is None:
            self.period, self.window_before = period, self.before
        values, valid = cusense.planes(record, self.spec)
        rx = header["rx_count"]
        self.held.append({
            "record": record, "values": values, "valid": valid, "slot_in_period": position,
            "offset": cusense.place(header["first_subcarrier"], self.spec["support"], header["subcarrier_count"]),
            "elements": tuple(sorted(header["antenna_map"][:rx])), "steps": cusense.steps_of(header),
            "sequence": header["sequence"], "opportunity": f"{header['opportunity']:016x}", "absolute_slot": slot})
        self.before = header["t_first_sample"]
        if position == self.slots[-1]:
            closed += self._close()
        return closed

    def flush(self):
        """Close the history that is open when the ring ends. Returns it in a list, or an empty list."""
        return self._close()


def run_records(records, spec):
    """Push records through a new stream in the given order and close the last history. Returns (histories, stream)."""
    stream, made = HistoryStream(spec), []
    for record in records:
        made += stream.push(record)
    made += stream.flush()
    return made, stream


# ---------------------------------------------------------------- sample sets
def sample_files(path):
    """The files of a sample set: the rows, and one file per tensor of its histories."""
    path = Path(path)
    return (path,) + tuple(path.with_suffix(f".{name}.{'c64' if kind == '<c8' else kind.strip('<')}")
                           for name, kind in TENSORS)


def tensor_shapes(shape, width):
    """The shape of each tensor of one history, by name."""
    steps, rx, positions, symbols = shape
    return {"values": (steps, rx, positions, symbols), "valid": (steps, rx, positions, symbols),
            "mask": (steps, positions), "context": (steps, width), "present": (steps,)}


def row_sha256(tensors, index):
    """The hash of the tensors of one history: SHA-256 over their bytes, in the order of TENSORS."""
    import numpy as np

    hasher = hashlib.sha256()
    for name, kind in TENSORS:
        hasher.update(np.ascontiguousarray(tensors[name][index], dtype=kind).tobytes())
    return hasher.hexdigest()


def check_sample(row):
    """Check one context-sample/v1 row and return it."""
    from . import presence

    _fields(row, SAMPLE_FIELDS, "a sample")
    if row["schema"] != SAMPLE_SCHEMA or row["split"] not in presence.SPLITS or type(row["label"]) is not int \
            or row["label"] not in (0, 1):
        raise CausalError(f"a sample is a {SAMPLE_SCHEMA} row with a split and a label of 0 or 1")
    for name in ("window", "episode", "scene", "pair", "pattern", "spec_sha256", "sha256"):
        if not isinstance(row[name], str) or not row[name]:
            raise CausalError(f"the {name} of a sample must be a nonempty string")
    shape = row["shape"]
    if not isinstance(shape, list) or len(shape) != 4 or any(type(value) is not int or value < 1 for value in shape) \
            or type(row["context"]) is not int or row["context"] < 1 or type(row["index"]) is not int or row["index"] < 0 \
            or type(row["records"]) is not int or not 1 <= row["records"] <= shape[0] \
            or not isinstance(row["slots"], list) or len(row["slots"]) != row["records"] \
            or not isinstance(row["elements"], list) or len(row["elements"]) != shape[1] \
            or not isinstance(row["producer_steps"], list) or row["accepted"] not in ANSWERS \
            or type(row["held_out"]) is not bool or type(row["period"]) is not int:
        raise CausalError(f"the history {row['window']} does not name its shape, its records, its array elements, its "
                          "producer steps and its pattern")
    return row


class SampleSet:
    """The rows of one sample file with the tensors of their histories, read as they lie on the disk."""

    def __init__(self, path, rows, tensors, files):
        self.path, self.rows, self.tensors, self.files = path, rows, tensors, files
        self.shape, self.width = list(rows[0]["shape"]), rows[0]["context"]


def write_samples(path, parts):
    """Write a sample set from one part or more: the rows, one per line, and the tensors of their histories.

    parts yields (rows, tensors): the rows of some histories and their tensors by name, in the
    order of the rows. The rows are numbered through the parts, each must name the hash of its
    tensors, and no file may exist. The files appear when the set is complete.
    """
    import numpy as np

    names = sample_files(path)
    if any(name.exists() for name in names):
        raise CausalError(f"{names[0]} or one of its tensor files already exists. A sample set is never overwritten.")
    names[0].parent.mkdir(parents=True, exist_ok=True)
    partial = [name.with_name(name.name + ".partial") for name in names]
    written, shape, width = [], None, None
    try:
        streams = [open(name, "wb") for name in partial[1:]]
        try:
            for rows, tensors in parts:
                if not rows:
                    continue
                if shape is None:
                    shape, width = list(rows[0]["shape"]), rows[0]["context"]
                wanted = tensor_shapes(shape, width)
                for name, kind in TENSORS:
                    held = np.asarray(tensors[name])
                    if held.shape != (len(rows),) + wanted[name]:
                        raise CausalError(f"the tensor {name} of a part has the shape {list(held.shape)}, and its "
                                          f"{len(rows)} rows name {list(wanted[name])} each")
                for index, row in enumerate(rows):
                    check_sample(row)
                    if row["shape"] != shape or row["context"] != width or row["sha256"] != row_sha256(tensors, index):
                        raise CausalError(f"the row of the history {row['window']} does not name the shape and the hash "
                                          "of its tensors")
                    written.append(dict(row, index=len(written)))
                for stream, (name, kind) in zip(streams, TENSORS):
                    stream.write(np.ascontiguousarray(tensors[name], dtype=kind).tobytes())
        finally:
            for stream in streams:
                stream.close()
        if not written:
            raise CausalError("there is no history to make a sample set of")
        if len({row["window"] for row in written}) != len(written):
            raise CausalError("a history is in the sample set twice")
        partial[0].write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in written), encoding="ascii")
        for source, target in zip(partial[1:] + partial[:1], names[1:] + names[:1]):
            os.replace(source, target)
    finally:
        for name in partial:
            if name.exists():
                name.unlink()
    return names[0]


def file_sha256(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_samples(path):
    """Read a sample set and verify the tensors of every history against the hash its row names.

    The tensors stay on the disk and are read where they are used.
    """
    import numpy as np

    names = sample_files(path)
    try:
        rows = [json.loads(text) for text in names[0].read_text(encoding="ascii").splitlines() if text.strip()]
    except (OSError, ValueError) as error:
        raise CausalError(f"cannot read the samples {path}: {error}") from None
    for row in rows:
        check_sample(row)
    if not rows:
        raise CausalError(f"the sample file {path} holds no row")
    shape, width = list(rows[0]["shape"]), rows[0]["context"]
    if any(row["shape"] != shape or row["context"] != width for row in rows) \
            or [row["index"] for row in rows] != list(range(len(rows))):
        raise CausalError(f"the rows of {path} do not name one shape and their places in order")
    tensors = {}
    for name, (label, kind) in zip(names[1:], TENSORS):
        wanted = (len(rows),) + tensor_shapes(shape, width)[label]
        try:
            size = name.stat().st_size
            if size != int(np.prod(wanted)) * np.dtype(kind).itemsize:
                raise CausalError(f"{name.name} does not hold one tensor of the shape {list(wanted[1:])} per row")
            tensors[label] = np.memmap(name, dtype=kind, mode="r", shape=wanted)
        except OSError as error:
            raise CausalError(f"cannot read the samples {path}: {error}") from None
    for index, row in enumerate(rows):
        if row["sha256"] != row_sha256(tensors, index):
            raise CausalError(f"the tensors of the history {row['window']} do not have the hash its row names")
    files = {name.name: {"bytes": name.stat().st_size, "sha256": file_sha256(name)} for name in names}
    return SampleSet(names[0], rows, tensors, files)


def check_split(training, validation):
    """Refuse sample rows that are not split before their histories. Returns the facts of the split.

    Every row of a role carries the split of that role. No history, episode key, pair or scene
    appears in both, every row was computed with one specification on one array, no row of the
    held-out split is in either, and no row was formed under a held-out allocation pattern: the
    refusal names the pattern.
    """
    seen = {}
    for role, rows in (("training", training), ("validation", validation)):
        for row in rows:
            check_sample(row)
            if row["held_out"]:
                raise CausalError(f"the history {row['window']} was formed under the pattern {row['pattern']}, which is "
                                  f"held out: no training and no validation entry holds a held-out pattern, and this one "
                                  f"is among the {role} samples")
            if row["split"] != role:
                raise CausalError(f"the history {row['window']} of the {row['split']} split is among the {role} "
                                  "samples" + (": a held-out sample is read after the freeze and never before"
                                               if row["split"] == "held_out" else ""))
        seen[role] = {name: {row[name] for row in rows} for name in ("window", "episode", "pair", "scene")}
        if len(seen[role]["window"]) != len(rows):
            raise CausalError(f"a history is among the {role} samples twice")
    for name, text in (("scene", "scene"), ("pair", "matched pair"), ("episode", "episode key"), ("window", "history")):
        both = sorted(seen["training"][name] & seen["validation"][name])
        if both:
            raise CausalError(f"the {text} {both[0]} is in the training and in the validation split: a split is made by "
                              "scene before any history is cut")
    rows = list(training) + list(validation)
    if not training or not validation:
        raise CausalError("a fit needs a training and a validation sample")
    first = rows[0]
    if any((row["spec_sha256"], row["shape"], row["context"], row["elements"], row["producer_steps"])
           != (first["spec_sha256"], first["shape"], first["context"], first["elements"], first["producer_steps"])
           for row in rows):
        raise CausalError("the samples were not computed with one specification, on one array and by one chain of "
                          "producer steps")
    return {"spec_sha256": first["spec_sha256"], "shape": first["shape"], "context": first["context"],
            "elements": first["elements"], "producer_steps": first["producer_steps"],
            "patterns": {role: sorted({row["pattern"] for row in found})
                         for role, found in (("training", training), ("validation", validation))},
            "scenes": {role: sorted(seen[role]["scene"]) for role in seen},
            "pairs": {role: len(seen[role]["pair"]) for role in seen}}


# ---------------------------------------------------------------- the background and the frames
def _only(rows, split, purpose):
    for row in rows:
        if row["split"] != split:
            raise CausalError(f"the history {row['window']} of the {row['split']} split was given to {purpose}, which "
                              f"reads the {split} split and no other sample")


def _fitted_on(rows):
    from . import cusense

    return {"split": "training", "windows": len(rows), "windows_sha256": cusense.ids_sha256(row["window"] for row in rows)}


def fit_template(sets):
    """The background template from the records of the target-absent training histories.

    sets is a list of (rows, tensors). Returns {"values", "count", "fitted_on"}: the complex mean
    of every element over the records in which it is valid, as complex64 [A, K, S], and the
    count of those records as uint32. It is the coherent mean of the accepted front end over
    the calibration records, taken record by record. A row of another split is refused.
    """
    import numpy as np

    total = count = None
    used = []
    for rows, tensors in sets:
        _only(rows, "training", "the fit of the template")
        chosen = [index for index, row in enumerate(rows) if row["label"] == 0]
        used += [rows[index] for index in chosen]
        for start in range(0, len(chosen), CHUNK):
            part = chosen[start:start + CHUNK]
            valid = np.asarray(tensors["valid"][part]).astype(bool)
            values = np.where(valid, np.asarray(tensors["values"][part]).astype(np.complex128), 0)
            if total is None:
                total, count = np.zeros(values.shape[2:], dtype=np.complex128), np.zeros(values.shape[2:], dtype=np.uint64)
            total += values.sum(axis=(0, 1))
            count += valid.sum(axis=(0, 1), dtype=np.uint64)
    if not used:
        raise CausalError("the template needs a target-absent training history")
    if count.max() >= 1 << 32:
        raise CausalError("the template counts more records than a uint32 holds")
    values = np.where(count > 0, total / np.maximum(count, 1), 0)
    return {"values": np.ascontiguousarray(values.astype("<c8")), "count": np.ascontiguousarray(count.astype("<u4")),
            "fitted_on": _fitted_on(used)}


def differences_of(values, valid, template):
    """Stage 2 before the z-score for some histories: (d float64 [N, T, A, K], taking part bool [N, T, A, K]).

    values and valid are [N, T, A, K, S]. An element takes part where the record holds a valid
    sample and the template holds one: |H_t| - |H_B|, averaged over the DM-RS symbols that took
    part. This is cusense.background_subtract on each record, with the count of a record 1
    where it is valid.
    """
    import numpy as np

    values = np.asarray(values).astype(np.complex128)
    usable = np.asarray(valid).astype(bool) & (np.asarray(template["count"]) > 0)
    stored = np.asarray(template["values"]).astype(np.complex128)
    difference = np.where(usable, np.abs(values) - np.abs(stored), 0.0)
    symbols = usable.sum(axis=-1)
    return np.where(symbols > 0, difference.sum(axis=-1) / np.maximum(symbols, 1), 0.0), symbols > 0


def fit_normalizer(sets, template):
    """Mean and deviation of the z-score over the records of the training histories. Returns the normalizer record.

    One mean and one population deviation over every record, antenna and position that takes
    part. A row of another split is refused. A set that does not vary keeps the scale 1.
    """
    count, total, squares, used = 0, 0.0, 0.0, []
    for rows, tensors in sets:
        _only(rows, "training", "the fit of the normalizer")
        used += list(rows)
        for start in range(0, len(rows), CHUNK):
            part = slice(start, start + CHUNK)
            d, taking = differences_of(tensors["values"][part], tensors["valid"][part], template)
            held = d[taking]
            count += held.size
            total += float(held.sum())
            squares += float((held * held).sum())
    if not count:
        raise CausalError("no position of a training history holds a valid sample")
    mean = total / count
    deviation = math.sqrt(max(squares / count - mean * mean, 0.0))
    constant = not deviation > 1e-12 * max(1.0, abs(mean))
    return {"entry": "zscore_global", "mean": mean, "scale": 1.0 if constant else deviation, "epsilon": EPSILON,
            "constant": constant, "elements": int(count), "fitted_on": _fitted_on(used)}


def frames_of(values, valid, template, normalizer):
    """The frames of some histories: float32 [N, T, A, K]. A position that does not take part is 0."""
    from . import cusense

    d, taking = differences_of(values, valid, template)
    return cusense.zscore(d, taking, normalizer["mean"], normalizer["scale"], normalizer["epsilon"])


def frames_of_set(tensors, template, normalizer):
    """The frames of every history of a sample set, formed some histories at a time."""
    import numpy as np

    count = tensors["values"].shape[0]
    made = np.zeros(tensors["values"].shape[:4], dtype=np.float32)
    for start in range(0, count, CHUNK):
        part = slice(start, start + CHUNK)
        made[part] = frames_of(tensors["values"][part], tensors["valid"][part], template, normalizer)
    return made


# ---------------------------------------------------------------- settings
def check_settings(settings):
    """Check a context-train-config/v1 object and return it."""
    _fields(settings, SETTINGS_FIELDS, "a training configuration")
    if settings["schema"] != SETTINGS_SCHEMA:
        raise CausalError(f"unsupported training configuration schema {settings['schema']!r}")
    if not isinstance(settings["model_id"], str) or not settings["model_id"] or not settings["model_id"].isascii():
        raise CausalError("model_id must be a nonempty ASCII string")
    try:
        conditioning.check_entry(settings["conditioning"])
    except conditioning.ConditioningError as error:
        raise CausalError(str(error)) from None
    _fields(settings["model"], gru.SETTINGS, "model")
    optimizer = _fields(settings["optimizer"], OPTIMIZER_SETTINGS, "optimizer")
    if optimizer["entry"] != "adam":
        raise CausalError('optimizer.entry is "adam"')
    for name, low, high in (("learning_rate", 0, 10), ("weight_decay", -1, 10)):
        value = optimizer[name]
        if type(value) not in (int, float) or not math.isfinite(value) or not low < value <= high or value < 0:
            raise CausalError(f"optimizer.{name} must be a finite number in its range")
    for name, high in (("batch_size", 1 << 20), ("epochs", 100000)):
        if type(optimizer[name]) is not int or not 1 <= optimizer[name] <= high:
            raise CausalError(f"optimizer.{name} must be an integer from 1 to {high}")
    if type(settings["seed"]) is not int or not 0 <= settings["seed"] < 2 ** 31:
        raise CausalError("seed must be an integer from 0 to 2^31 - 1")
    if settings["device"] not in ("auto", "cpu", "cuda"):
        raise CausalError('device is "auto", "cpu" or "cuda"')
    if type(settings["min_per_class"]) is not int or settings["min_per_class"] < 1:
        raise CausalError("min_per_class must be a positive integer")
    threshold = _fields(settings["threshold"], ("target_false_alarm", "min_negatives"), "threshold")
    if type(threshold["target_false_alarm"]) not in (int, float) or not 0 <= threshold["target_false_alarm"] < 1:
        raise CausalError("threshold.target_false_alarm must lie from 0 to below 1")
    if type(threshold["min_negatives"]) is not int or threshold["min_negatives"] < 1:
        raise CausalError("threshold.min_negatives must be a positive integer")
    return settings


def settings_sha256(settings):
    from . import cusense

    return _sha256(cusense.canonical(settings))


def model_config(settings, antennas, history, width):
    """The configuration of the model that a training configuration asks for, on an array, a history and an input."""
    from .models.cusense_cnn import ModelError

    try:
        return gru.declared_config(antennas, history, width, settings["model"])
    except ModelError as error:
        raise CausalError(str(error)) from None


def training_device(settings):
    """The device a fit runs on: the one the configuration names, or a CUDA device when PyTorch reaches one."""
    from . import presence

    name = presence.default_device() if settings["device"] == "auto" else settings["device"]
    try:
        return presence.device_of(name)
    except presence.PresenceError as error:
        raise CausalError(str(error).replace("a head runs", "a model runs")) from None


def conditioned(entry, mask, context):
    """The tensors of an arm of the axis conditioning, from those of a history."""
    try:
        return conditioning.apply(entry, mask, context)
    except conditioning.ConditioningError as error:
        raise CausalError(str(error)) from None


# ---------------------------------------------------------------- the fit
def measure_loss(net, data, labels, batch_size=256):
    """The loss of a model on some histories, in evaluation mode, in nats per history."""
    import torch

    was_training = net.training
    net.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, labels.shape[0], batch_size):
            part = slice(start, start + batch_size)
            logits = net(*(tensor[part] for tensor in data))
            total += float(torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels[part].to(logits.dtype), reduction="sum"))
    net.train(was_training)
    return total / max(labels.shape[0], 1)


def fit_model(rows, frames, mask, context, present, settings, device="cpu", monitor=None):
    """Fit the model on the training split. Returns (net on the CPU, history of the fit).

    rows are the rows of the training split, frames their frames [N, T, A, K], and mask, context
    and present the tensors of the arm that is fitted: zeros for mask and context under the
    entry none. The loss is the binary cross-entropy of the presence logit on every history,
    minimised by Adam from the seed of the configuration. The weights are those after the last
    epoch: no sample of another split selects them. monitor, (rows, frames, mask, context,
    present) of the validation split, is measured after every epoch and changes nothing.
    """
    import numpy as np
    import torch

    from . import presence

    _only(rows, "training", "the fit of the weights")
    check_settings(settings)
    labels = [row["label"] for row in rows]
    counts = (labels.count(0), labels.count(1))
    if min(counts) < settings["min_per_class"]:
        raise CausalError(f"the training split holds {counts[1]} target-present and {counts[0]} target-absent "
                          f"histories, and the fit needs {settings['min_per_class']} of each")
    frames = np.asarray(frames)
    if frames.dtype != np.float32 or frames.ndim != 4 or frames.shape[0] != len(rows):
        raise CausalError("the fit needs the frames of every training history as float32 [T, A, K]")
    device = presence.device_of(device) if not isinstance(device, torch.device) else device
    optimizer_settings = settings["optimizer"]
    torch.manual_seed(settings["seed"])
    order = torch.Generator().manual_seed(settings["seed"])
    net = gru.CausalGRU(model_config(settings, frames.shape[2], frames.shape[1], np.asarray(context).shape[2])).to(device)

    def placed(*arrays):
        return tuple(torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device) for array in arrays)
    data = placed(frames, mask, context, present)
    marks = torch.tensor(labels, dtype=torch.long).to(device)
    watched = None
    if monitor is not None:
        _only(monitor[0], "validation", "the monitor of the fit")
        watched = (placed(*monitor[1:]), torch.tensor([row["label"] for row in monitor[0]], dtype=torch.long).to(device))
    batch = optimizer_settings["batch_size"]
    initial = measure_loss(net, data, marks, batch)
    optimizer = torch.optim.Adam(net.parameters(), lr=optimizer_settings["learning_rate"],
                                 weight_decay=optimizer_settings["weight_decay"])
    epochs, started = [], time.perf_counter()
    for epoch in range(optimizer_settings["epochs"]):
        net.train()
        total, seen, begun = 0.0, 0, time.perf_counter()
        for chosen in torch.randperm(len(rows), generator=order).split(batch):
            chosen = chosen.to(device)
            optimizer.zero_grad()
            loss = gru.presence_loss(net(*(tensor[chosen] for tensor in data)), marks[chosen])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(chosen)
            seen += len(chosen)
        entry = {"epoch": epoch + 1, "loss": total / seen}
        if watched is not None:
            entry["validation"] = measure_loss(net, watched[0], watched[1], batch)
        # The loss of every step was read back to the host, so the time of an epoch holds its work on a device,
        # with the monitor of the epoch.
        entry["seconds"] = time.perf_counter() - begun
        epochs.append(entry)
        if not math.isfinite(entry["loss"]):
            raise CausalError(f"the loss of epoch {epoch + 1} is not finite")
    final = measure_loss(net, data, marks, batch)
    net = net.to("cpu").eval()
    if not all(bool(torch.isfinite(tensor).all()) for _, tensor in gru.tensors_of(net)):
        raise CausalError("the fit did not give finite weights")
    # The rate of a step where it is steady: the later half of the epochs. The first steps of a fit on a device
    # hold what is paid once, and are no rate (rule 23 of the testing page).
    per_epoch = math.ceil(len(rows) / batch)
    later = sorted(entry["seconds"] for entry in epochs[len(epochs) // 2:])
    steady = {"epochs": len(later), "steps_per_epoch": per_epoch, "seconds_per_step": later[len(later) // 2] / per_epoch,
              "what": "the median time of an epoch with its monitor over the later half of the epochs, by the steps of "
                      "an epoch"}
    history = {"optimizer": "Adam from the seed of the configuration, float32", "device": str(device),
               "loss": "mean binary cross-entropy of the presence logit over every history, in nats",
               "selection": "the weights after the last epoch: no sample of another split selects them",
               "settings": {"optimizer": optimizer_settings, "seed": settings["seed"],
                            "conditioning": settings["conditioning"]},
               "epochs": len(epochs), "steps": len(epochs) * per_epoch, "steady": steady,
               "seconds": time.perf_counter() - started, "initial_loss": initial, "final_loss": final,
               "initial_expected": {"loss": math.log(2.0), "why": "the head starts at zero: the presence logit is 0"},
               "per_epoch": epochs, "samples": {"target_present": counts[1], "target_absent": counts[0]},
               "repeatable": "the same rows, configuration and seed give the same weights on the CPU of one host; a "
                             "CUDA device does not promise the last bit, and the hash of the artifact names the fit "
                             "that was frozen"}
    return net, history


# ---------------------------------------------------------------- the artifact
def normalizer_sha256(normalizer):
    from . import cusense

    return cusense.normalizer_sha256(normalizer)


def check_manifest(manifest):
    """Check a context-artifact/v1 object and return it. The three binary files are checked by open_artifact."""
    from . import cusense
    from . import presence
    from .models.cusense_cnn import ModelError

    _fields(manifest, ARTIFACT_FIELDS, "an artifact")
    if manifest["schema"] != ARTIFACT_SCHEMA or manifest["entry"] != gru.ENTRY:
        raise CausalError(f"the artifact is no {ARTIFACT_SCHEMA} object of the entry {gru.ENTRY}")
    if not isinstance(manifest["model_id"], str) or not manifest["model_id"] or not manifest["model_id"].isascii():
        raise CausalError("model_id must be a nonempty ASCII string")
    wanted = _fields(manifest["input"], ("spec", "spec_sha256", "elements", "producer_steps", "history", "shapes", "dtype"),
                     "input")
    try:
        spec = cusense.check_spec(wanted["spec"])
    except cusense.CuSenseError as error:
        raise CausalError(str(error)) from None
    steps, rx, positions, symbols = history_shape(spec)
    described = _fields(manifest["conditioning"], ("entry", "definition_sha256", "names", "parts"), "conditioning")
    try:
        conditioning.check_entry(described["entry"])
    except conditioning.ConditioningError as error:
        raise CausalError(str(error)) from None
    names = conditioning.context_names(spec)
    if described["definition_sha256"] != conditioning.definition_sha256(spec) or described["names"] != names \
            or described["parts"] != list(conditioning.PARTS):
        raise CausalError("the conditioning input of the artifact is not the registered one of its specification: "
                          "another input is another model")
    shapes = {"frames": [1, steps, rx, positions], "mask": [1, steps, positions], "context": [1, steps, len(names)],
              "present": [1, steps]}
    if wanted["spec_sha256"] != cusense.spec_sha256(spec) or wanted["history"] != steps or wanted["shapes"] != shapes \
            or wanted["dtype"] != "<f4" or not isinstance(wanted["elements"], list) or len(wanted["elements"]) != rx \
            or wanted["elements"] != sorted(set(wanted["elements"])) or not isinstance(wanted["producer_steps"], list):
        raise CausalError(f"the input of a model is one history of its specification as <f4: {steps} places of "
                          f"[{rx}, {positions}], on {rx} array elements in rising order")
    template = _fields(manifest["template"], cusense.TEMPLATE_FIELDS, "template")
    size = rx * positions * symbols
    if (template["file"], template["dtype"], template["shape"], template["bytes"], template["count_file"],
            template["count_dtype"], template["count_bytes"]) != (TEMPLATE_FILE, "<c8", [rx, positions, symbols], 8 * size,
                                                                  TEMPLATE_COUNT_FILE, "<u4", 4 * size):
        raise CausalError(f"the template of a model is [{rx}, {positions}, {symbols}] as <c8 in {TEMPLATE_FILE} with its "
                          f"counts as <u4 in {TEMPLATE_COUNT_FILE}")
    normalizer = _fields(manifest["normalizer"], cusense.NORMALIZER_FIELDS, "normalizer")
    try:
        cusense.check_fitted_on(template["fitted_on"], "the template")
        cusense.check_fitted_on(normalizer["fitted_on"], "the normalizer")
    except cusense.CuSenseError as error:
        raise CausalError(str(error)) from None
    if normalizer["entry"] != "zscore_global" or normalizer["epsilon"] != EPSILON \
            or type(normalizer["scale"]) not in (int, float) or not normalizer["scale"] > 0 \
            or normalizer["sha256"] != normalizer_sha256(normalizer):
        raise CausalError("the normalizer does not have the hash the artifact names: the preprocessing state changed")
    model = _fields(manifest["model"], ("config", "config_sha256", "parameters", "heads", "losses"), "model")
    try:
        config = gru.check_config(model["config"])
    except ModelError as error:
        raise CausalError(str(error)) from None
    if (config["antennas"], config["history"], config["context"]) != (rx, steps, len(names)) \
            or model["config_sha256"] != gru.config_sha256(config) or model["heads"] != list(gru.HEADS) \
            or model["losses"] != gru.LOSSES or type(model["parameters"]) is not int:
        raise CausalError("the model is not the entry of the artifact on the array, the history and the conditioning "
                          "input of its specification")
    weights = _fields(manifest["weights"], cusense.WEIGHTS_FIELDS, "weights")
    tensors = weights["tensors"]
    if (weights["file"], weights["dtype"], weights["layout"]) != (WEIGHTS_FILE, "<f4", cusense.WEIGHTS_LAYOUT) \
            or not isinstance(tensors, list) or not tensors or type(weights["count"]) is not int \
            or weights["count"] != sum(item.get("count", 0) for item in tensors if isinstance(item, dict)) \
            or weights["bytes"] != 4 * weights["count"]:
        raise CausalError(f"the weights of a model are its tensors as <f4 in {WEIGHTS_FILE}, one after another")
    threshold = _fields(manifest["threshold"], cusense.THRESHOLD_FIELDS, "threshold")
    if threshold["entry"] != "frozen_threshold" or threshold["rule"] != presence.THRESHOLD_RULE \
            or any(type(threshold[name]) not in (int, float) or not math.isfinite(threshold[name])
                   for name in ("logit", "probability", "target_false_alarm")) \
            or any(type(threshold[name]) is not int or threshold[name] < 0 for name in ("negatives", "allowed", "exceeding")) \
            or threshold["exceeding"] > threshold["allowed"] or threshold["negatives"] < 1 \
            or threshold["allowed"] != math.floor(threshold["target_false_alarm"] * threshold["negatives"]):
        raise CausalError("the threshold does not follow its rule: " + presence.THRESHOLD_RULE)
    if threshold["sha256"] != cusense.part_sha256(threshold):
        raise CausalError("the threshold does not have the hash it names: it was moved after it was frozen")
    under = _fields(manifest["fitted_under"], ("patterns", "held_out"), "fitted_under")
    if not isinstance(under["patterns"], list) or not under["patterns"] or under["held_out"] is not False:
        raise CausalError("an artifact names the allocation patterns it was fitted under, and none of them is held out")
    if manifest["output"] != OUTPUT:
        raise CausalError("the output of a model is the frame, the presence logit and the decision of this module")
    if manifest["sha256"] != cusense.part_sha256(manifest):
        raise CausalError("model.json does not have the hash it names: the artifact was altered after it was frozen")
    return manifest


class Artifact:
    """A verified context-artifact/v1 artifact: its manifest, its template and the bytes of its weights."""

    def __init__(self, directory, manifest, template, template_count, weights):
        self.directory, self.manifest, self.weights = directory, manifest, weights
        self.template = {"values": template, "count": template_count}
        self.sha256 = manifest["sha256"]
        self.spec, self.spec_sha256 = manifest["input"]["spec"], manifest["input"]["spec_sha256"]
        self.entry = manifest["conditioning"]["entry"]
        self.threshold = manifest["threshold"]["logit"]


def write_artifact(directory, model_id, entry, spec, elements, producer_steps, template, normalizer, net, threshold,
                   patterns):
    """Write a context-artifact/v1 artifact into a new directory and return its manifest.

    template is what fit_template returns, normalizer what fit_normalizer returns, net a model
    of the entry gru, threshold the record of presence.calibrate_threshold, and patterns the
    names of the allocation patterns of the training rows. The directory appears when it is
    complete.
    """
    import numpy as np

    from . import cusense
    from .models.cusense_cnn import ModelError

    directory = Path(directory)
    if directory.exists():
        raise CausalError(f"{directory} already exists. An artifact is never overwritten.")
    cusense.check_spec(spec)
    steps, rx, positions, symbols = history_shape(spec)
    values = np.ascontiguousarray(template["values"], dtype="<c8")
    count = np.ascontiguousarray(template["count"], dtype="<u4")
    if list(values.shape) != [rx, positions, symbols] or values.shape != count.shape:
        raise CausalError(f"the template has the shape {list(values.shape)}, and a record of the specification "
                          f"{[rx, positions, symbols]}")
    if not np.isfinite(values.real).all() or not np.isfinite(values.imag).all():
        raise CausalError("the template holds a value that is not finite")
    try:
        data, layout = gru.pack(net)
        config = gru.check_config(net.config)
    except ModelError as error:
        raise CausalError(str(error)) from None
    names = conditioning.context_names(spec)
    held = count[count > 0]
    described = {"entry": "zscore_global", "mean": float(normalizer["mean"]), "scale": float(normalizer["scale"]),
                 "epsilon": EPSILON}
    manifest = {
        "schema": ARTIFACT_SCHEMA, "model_id": model_id, "entry": config["entry"],
        "conditioning": {"entry": entry, "definition_sha256": conditioning.definition_sha256(spec), "names": names,
                         "parts": list(conditioning.PARTS)},
        "input": {"spec": spec, "spec_sha256": cusense.spec_sha256(spec), "elements": list(elements),
                  "producer_steps": list(producer_steps), "history": steps,
                  "shapes": {"frames": [1, steps, rx, positions], "mask": [1, steps, positions],
                             "context": [1, steps, len(names)], "present": [1, steps]}, "dtype": "<f4"},
        "template": {"file": TEMPLATE_FILE, "dtype": "<c8", "shape": list(values.shape), "bytes": values.nbytes,
                     "sha256": _sha256(values.tobytes()), "count_file": TEMPLATE_COUNT_FILE, "count_dtype": "<u4",
                     "count_bytes": count.nbytes, "count_sha256": _sha256(count.tobytes()),
                     "valid_elements": int((count > 0).sum()), "records_min": int(held.min()) if held.size else 0,
                     "records_max": int(count.max()) if count.size else 0, "fitted_on": dict(template["fitted_on"])},
        "normalizer": dict(described, sha256=normalizer_sha256(described), fitted_on=dict(normalizer["fitted_on"])),
        "model": {"config": config, "config_sha256": gru.config_sha256(config), "parameters": gru.parameters_of(net),
                  "heads": list(gru.HEADS), "losses": gru.LOSSES},
        "weights": {"file": WEIGHTS_FILE, "dtype": "<f4", "layout": cusense.WEIGHTS_LAYOUT, "tensors": layout,
                    "count": len(data) // 4, "bytes": len(data), "sha256": _sha256(data)},
        "threshold": cusense.threshold_record(threshold),
        "fitted_under": {"patterns": sorted(patterns), "held_out": False}, "output": dict(OUTPUT)}
    manifest["sha256"] = cusense.part_sha256(manifest)
    check_manifest(manifest)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
        staging = Path(temporary) / "artifact"
        staging.mkdir()
        (staging / TEMPLATE_FILE).write_bytes(values.tobytes())
        (staging / TEMPLATE_COUNT_FILE).write_bytes(count.tobytes())
        (staging / WEIGHTS_FILE).write_bytes(data)
        (staging / MODEL_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="ascii")
        staging.rename(directory)
    return manifest


def open_artifact(directory, sha256=None):
    """Verify an artifact and return it. With sha256 it must be the one that a freeze record names."""
    import numpy as np

    directory = Path(directory)
    try:
        manifest = json.loads((directory / MODEL_FILE).read_text(encoding="ascii"))
        values = (directory / TEMPLATE_FILE).read_bytes()
        count = (directory / TEMPLATE_COUNT_FILE).read_bytes()
        data = (directory / WEIGHTS_FILE).read_bytes()
    except (OSError, ValueError) as error:
        raise CausalError(f"{directory} is not a complete model: {error}") from None
    check_manifest(manifest)
    template, weights = manifest["template"], manifest["weights"]
    if len(values) != template["bytes"] or _sha256(values) != template["sha256"] or len(count) != template["count_bytes"] \
            or _sha256(count) != template["count_sha256"]:
        raise CausalError("the template or its counts do not have the size and the hash that model.json names: the "
                          "background was altered")
    if len(data) != weights["bytes"] or _sha256(data) != weights["sha256"]:
        raise CausalError("weights.f32 does not have the size and the hash that model.json names: the checkpoint was "
                          "altered")
    shape = tuple(template["shape"])
    stored = np.frombuffer(values, dtype="<c8").reshape(shape)
    counted = np.frombuffer(count, dtype="<u4").reshape(shape)
    if not np.isfinite(stored.real).all() or not np.isfinite(stored.imag).all() \
            or not np.isfinite(np.frombuffer(data, dtype="<f4")).all():
        raise CausalError("the template or the weights hold a value that is not finite")
    extra = sorted(path.name for path in directory.iterdir() if path.name not in ARTIFACT_FILES)
    if extra:
        raise CausalError(f"the artifact holds {extra[0]}: a frozen model is {', '.join(ARTIFACT_FILES)} and nothing else")
    if sha256 is not None and manifest["sha256"] != sha256:
        raise CausalError(f"the artifact has the hash {manifest['sha256']}, and {sha256} was asked for")
    return Artifact(directory, manifest, stored, counted, data)


# ---------------------------------------------------------------- the frozen model
class Scorer:
    """The arithmetic of a model on one device: one history at a time, as float32."""

    def __init__(self, config, data, layout, device="cpu"):
        import torch

        from . import presence
        from .models.cusense_cnn import ModelError

        try:
            self.device = presence.device_of(device) if not isinstance(device, torch.device) else device
            net = gru.unpack(gru.CausalGRU(config), data, layout)
        except (ModelError, presence.PresenceError) as error:
            raise CausalError(str(error)) from None
        self.net = net.eval().to(self.device)

    def predict(self, frames, mask, context, present):
        """Score one history. Returns (logit, time in ns), the time from the tensors in host memory to the logit there."""
        # A copy of each tensor: a history that is read from a file is not writable, and a tensor is.
        import numpy as np
        import torch

        from .models.cusense_cnn import ModelError

        arrays = [np.array(array, dtype=np.float32, order="C") for array in (frames, mask, context, present)]
        if any(not np.isfinite(array).all() for array in arrays):
            raise CausalError("the history holds a value that is not finite")
        started = time.perf_counter_ns()
        try:
            with torch.inference_mode():
                logit = float(self.net(*(torch.from_numpy(array).to(self.device) for array in arrays)).cpu()[0])
        except ModelError as error:
            raise CausalError(str(error)) from None
        elapsed = time.perf_counter_ns() - started
        if not math.isfinite(logit):
            raise CausalError("the score of the history is not finite")
        return logit, elapsed


class Model:
    """One frozen causal encoder, loaded once in a process and bound to one device.

    A model holds no state between two histories: the state of its encoder starts at zero with
    each one, so the score of a history does not depend on what was scored before it.
    """

    def __init__(self, artifact, device="cpu"):
        self.artifact = artifact if isinstance(artifact, Artifact) else open_artifact(artifact)
        manifest = self.artifact.manifest
        self.scorer = Scorer(manifest["model"]["config"], self.artifact.weights, manifest["weights"]["tensors"], device)
        self.device, self.entry, self.threshold = self.scorer.device, self.artifact.entry, self.artifact.threshold
        self.shape = history_shape(self.artifact.spec)
        self.width = len(manifest["conditioning"]["names"])

    def prepare(self, values, valid):
        """The frames of one history from its records: float32 [1, T, A, K]."""
        import numpy as np

        values, valid = np.asarray(values), np.asarray(valid)
        if list(values.shape) != self.shape or values.shape != valid.shape:
            raise CausalError(f"the history has the shape {list(values.shape)}, and the model was fitted on {self.shape}")
        frames = frames_of(values[None], valid[None], self.artifact.template, self.artifact.manifest["normalizer"])
        if not np.isfinite(frames).all():
            raise CausalError("the history holds a value that is not finite as float32")
        return np.ascontiguousarray(frames, dtype="<f4")

    def score(self, values, valid, mask, context, present):
        """Score the tensors of one history: the logit and the decision.

        mask and context are the conditioning input of the history. The arm of the artifact
        decides what is read of them: under none they are replaced by zeros here, whatever they
        hold. No row, no label and no later record is an argument.
        """
        import numpy as np

        started = time.perf_counter_ns()
        frames = self.prepare(values, valid)
        mask, context = np.asarray(mask, dtype=np.float32), np.asarray(context, dtype=np.float32)
        present = np.asarray(present, dtype=np.float32)
        steps, positions = self.shape[0], self.shape[2]
        if mask.shape != (steps, positions) or context.shape != (steps, self.width) or present.shape != (steps,):
            raise CausalError(f"the conditioning input of a history is a mask [{steps}, {positions}], a context [{steps}, "
                              f"{self.width}] and the marks of its {steps} places")
        mask, context = conditioned(self.entry, mask, context)
        frontend = time.perf_counter_ns() - started
        logit, elapsed = self.scorer.predict(frames, mask[None], context[None], present[None])
        return {"logit": logit, "probability": 1.0 / (1.0 + math.exp(-logit)), "present": logit > self.threshold,
                "frontend_ns": frontend, "infer_ns": elapsed}

    def score_history(self, history):
        return self.score(history.values, history.valid, history.mask, history.context, history.present)


def scores_of(model, tensors, indices=None):
    """The logit of some histories of a sample set as a frozen model computes them: one history at a time."""
    import numpy as np

    chosen = range(tensors["values"].shape[0]) if indices is None else indices
    return [model.score(tensors["values"][index], np.asarray(tensors["valid"][index]).astype(bool), tensors["mask"][index],
                        tensors["context"][index], tensors["present"][index])["logit"] for index in chosen]
