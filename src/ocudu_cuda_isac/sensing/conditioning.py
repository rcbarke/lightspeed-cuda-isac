"""The conditioning input of a causal encoder: what a model is told about the receiver (implementation index I-14, selector causal_encoders).

Hypothesis H3 asks whether a sensing method that is told what the receiver did can use it. This
module registers that input once, for every encoder, and forms it from what an observation
record obs/v1 already carries. No field is added to the record:

  mask    the groups allocation and validity: where the record lies on the frame of the plan, and
          which of its elements the receiver marked valid. One value per position of the frame,
          the share of its elements with a set validity bit, and three scalars: the share of the
          frame that is valid, and the first position and the width of the allocation
  time    the group time: the gap from the first sample of the opportunity before to the first
          sample of this one, and the age of this opportunity at the decision, from its last
          sample to the end of the window. Radio time, in the unit that the record names
  state   the groups radio and host: the place of the slot in the TDD period, and the half of the
          frame that the host block of the staged harness names

The axis conditioning has two entries. Under none a model reads the frame with its invalid
elements set to zero and nothing else: the tensors of this module are zero, whatever a record
holds. Under mask_time_state it reads them.

A value is admitted by its time mark and not by its name: only what the receiver had completed
when the last record of a window was ready is an input. Every field above is read from a record
of the window, whose mark is its t_ready_ns. A value that a record does not carry, such as the
CRC of a decode, is offered with its own mark and is refused where that mark lies behind the
last record: the CRC of the last slot of a window is no input, and that of a slot before it is
one where its decode had ended.

What is no input, and why. The opaque join keys and the position of an opportunity in a plan
name an episode, and the truth of an episode must not reach a model through them. A duration of
the host, such as the time from the tap of an estimate to its completion, differs between two
replays of one opportunity, so a model that read it could not be formed again from the same
episode. The registry names the fields that are read, and a field outside it cannot change the
input.

NumPy on the CPU. This module imports the readers of the sensing package and nothing of a host,
a simulator or an episode. NumPy and the front end, which is written in it, are imported by the
functions that use them, so that the module imports on a host without NumPy, as every module of
the package outside the reference chains does: the registry, the names and the admission rule
need neither.
"""

import hashlib
import json

from . import native_estimate
from . import obs
from . import pilot_ls as estimator

SCHEMA = "conditioning-input/v1"
ENTRIES = ("none", "mask_time_state")
PARTS = ("mask", "time", "state")
# Everything this input reads of a record, by the group of the record that carries it.
FIELDS = {
    "allocation": ("first_subcarrier", "subcarrier_step", "subcarrier_count", "dmrs_symbols", "rx_count"),
    "validity": ("mask_bytes", "the validity bits"),
    "time": ("time_unit", "t_first_sample", "t_last_sample", "t_ready_ns"),
    "radio": ("absolute_slot",),
    "host": ("host_bytes", "kind", "slot"),
}
MASK_SCALARS = ("mask.fill", "mask.first", "mask.width")
TIME_SCALARS = ("time.has_previous", "time.gap", "time.age")
STATE_FLAGS = ("state.half_frame", "state.has_host")
TC_PER_SECOND = estimator.TC_PER_SECOND


class ConditioningError(ValueError):
    """A value is no input of a decision, or a record gives no conditioning input. The message says why."""


# ---------------------------------------------------------------- the registered input
def context_names(spec):
    """The names of the scalars that one opportunity hands a model, in order: mask, time, state."""
    slots = spec["window"]["slots_in_period"]
    return list(MASK_SCALARS) + list(TIME_SCALARS) + [f"state.slot[{slot}]" for slot in slots] + list(STATE_FLAGS)


def context_width(spec):
    return len(context_names(spec))


def definition(spec):
    """The conditioning-input/v1 record of a window specification: what is read, in which unit, and what is not."""
    return {
        "schema": SCHEMA, "entries": list(ENTRIES), "parts": list(PARTS),
        "fields": {group: list(names) for group, names in FIELDS.items()},
        "mask": {"shape": "[opportunity, position]", "positions": spec["support"]["subcarriers"],
                 "value": "the share of the elements of a position, over the receive planes and the DM-RS symbols, "
                          "whose validity bit is set; a position outside the allocation is 0"},
        "context": {"shape": "[opportunity, scalar]", "names": context_names(spec),
                    "units": {"mask.fill": "share of the elements of the frame with a set validity bit",
                              "mask.first": "first position of the allocation over the positions of the frame",
                              "mask.width": "positions of the allocation over the positions of the frame",
                              "time.has_previous": "1 where the history holds an opportunity before this one",
                              "time.gap": "first sample of the opportunity before to the first sample of this one, "
                                          "in TDD periods",
                              "time.age": "last sample of this opportunity to the end of the window, in TDD periods",
                              "state.slot": "1 at the place of the slot in the TDD period",
                              "state.half_frame": "1 in the second half of a frame, from the host block",
                              "state.has_host": "1 where the record carries the host block of the staged harness"}},
        "admission": "by time mark: a value is an input where the receiver had completed it when the last record of "
                     "the window was ready",
        "under_none": "every tensor of this input is zero: the model reads the frame with its invalid elements set to "
                      "zero and nothing else",
        "not_read": ["the join keys epoch, sequence, episode, opportunity and grant", "the position of an opportunity "
                     "in its plan", "a duration of the host: it differs between two replays of one opportunity",
                     "the CRC of a decode: no record carries it, and it is admitted by its mark where a pass adds it"]}


def definition_sha256(spec):
    """The hash by which an artifact names the conditioning input it was fitted with."""
    return hashlib.sha256(json.dumps(definition(spec), sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()


def check_entry(entry):
    if entry not in ENTRIES:
        raise ConditioningError(f"{entry!r} is no entry of the axis conditioning: " + ", ".join(ENTRIES))
    return entry


# ---------------------------------------------------------------- admission by time mark
def admitted(mark_ns, ready_ns):
    """Had the receiver completed a value when the last record of a window was ready? Marks are host times in ns."""
    return type(mark_ns) is int and type(ready_ns) is int and mark_ns <= ready_ns


def admit(name, mark_ns, ready_ns):
    """Admit one value as an input of a decision by its time mark, or refuse it with its name. Returns True.

    name says what the value is, for the message alone: the rule reads the mark. A value without
    a mark is refused, since nothing says when it existed.
    """
    if not admitted(mark_ns, ready_ns):
        raise ConditioningError(
            f"{name} is no input of this decision: " + (
                "it carries no time mark" if type(mark_ns) is not int else
                f"it was completed at {mark_ns} ns, {mark_ns - ready_ns} ns after the last record of the window was ready "
                f"at {ready_ns} ns") + ". A value is admitted by its time mark and not by its name: only what the "
                                       "receiver had completed when the last record of the window was ready is an input")
    return True


# ---------------------------------------------------------------- one record
def validity_bits(record, spec):
    """The validity bits of one record as [rx, position, dmrs_symbol], in the order of the frame: the sampling mask.

    These are the bits that the receiver set, and no rule of a front end: an element whose bit
    is set and whose value is zero is a sampled element here.
    """
    import numpy as np

    header, shape = record.header, tuple(record.shape)
    elements = int(np.prod(shape))
    if len(record.mask) != (elements + 7) // 8:
        raise ConditioningError("the validity bits of the record do not have the size of its shape")
    bits = np.unpackbits(np.frombuffer(record.mask, dtype=np.uint8), bitorder="little")[:elements].astype(bool)
    rx = header["rx_count"]
    order = sorted(range(rx), key=lambda plane: header["antenna_map"][plane])
    if spec["input"]["layout"] == native_estimate.LAYOUT:
        made = bits.reshape(shape).transpose(2, 1, 3, 0).reshape(rx, shape[1] * shape[3], shape[0])
    else:
        made = bits.reshape(shape).transpose(0, 2, 1)
    return made[order]


def sampling_mask(record, spec):
    """The sampling mask of one record on the frame of a specification: float32 [positions], and its three scalars.

    The record is placed at the offset of its allocation, as the front end places it, and the
    rest of the frame is not sampled.
    """
    import numpy as np

    from . import cusense

    support = spec["support"]
    positions = support["subcarriers"]
    bits = validity_bits(record, spec)
    try:
        offset = cusense.place(record.header["first_subcarrier"], support, bits.shape[1])
    except cusense.CuSenseError as error:
        raise ConditioningError(str(error)) from None
    made = np.zeros(positions, dtype=np.float32)
    made[offset:offset + bits.shape[1]] = bits.mean(axis=(0, 2), dtype=np.float64)
    fill = float(bits.sum()) / float(bits.shape[0] * positions * bits.shape[2])
    return made, [fill, offset / positions, bits.shape[1] / positions]


def window_end(spec, record):
    """The end of the window that a record lies in, in the time unit of the record: the last sample of its last slot.

    The window is the uplink slots of one TDD period, and a decision is made when it ends,
    whether or not its last slot held a grant. The last DM-RS symbol is that of the record.
    """
    from . import cusense
    from . import features

    scs, period_slots = spec["radio"]["scs_khz"], spec["radio"]["period_slots"]
    period = record.header["absolute_slot"] // period_slots
    last = period * period_slots + spec["window"]["slots_in_period"][-1]
    symbol = cusense.symbols_of(record.header)[-1]
    return features.symbol_time_tc(scs, last, symbol) + estimator.useful_tc(scs)


def period_units(spec):
    """The length of one TDD period in the time unit of a record of this specification."""
    from . import features

    return features.period_tc(spec["radio"]["scs_khz"], spec["radio"]["period_slots"])


def time_of(record, spec, previous_first_sample):
    """The time scalars of one record: [has_previous, gap, age], in TDD periods.

    previous_first_sample is the first sample of the opportunity before it in the same history,
    or None for the first opportunity of a history.
    """
    header = record.header
    if obs.TIME_UNITS.get(header["time_unit"]) != "tc":
        raise ConditioningError("the conditioning input reads radio time in T_c, and the record names another unit")
    period = float(period_units(spec))
    age = (window_end(spec, record) - header["t_last_sample"]) / period
    if previous_first_sample is None:
        return [0.0, 0.0, age]
    gap = (header["t_first_sample"] - previous_first_sample) / period
    if gap <= 0:
        raise ConditioningError("the opportunity before a record does not lie before it: a history is in the order of "
                                "the ring")
    return [1.0, gap, age]


def gap_ms(record, previous):
    """The time from the first sample of one record to the first sample of the next, in milliseconds."""
    return 1000.0 * (record.header["t_first_sample"] - previous.header["t_first_sample"]) / TC_PER_SECOND


def state_of(record, spec):
    """The state scalars of one record: the place of its slot in the TDD period, and what its host block names."""
    header, slots = record.header, spec["window"]["slots_in_period"]
    position = header["absolute_slot"] % spec["radio"]["period_slots"]
    if position not in slots:
        raise ConditioningError(f"the slot {header['absolute_slot']} is no slot of the window")
    made = [1.0 if slot == position else 0.0 for slot in slots]
    half, has_host = 0.0, 0.0
    if header["host_bytes"] == obs.STAGED_HOST.size:
        try:
            block = obs.staged_host(record.host)
            frame = estimator.slots_per_frame(spec["radio"]["scs_khz"])
            half, has_host = (1.0 if block["slot"] % frame >= frame // 2 else 0.0), 1.0
        except obs.ObsError:
            half, has_host = 0.0, 0.0
    return made + [half, has_host]


def form(records, spec, previous_first_sample=None):
    """The conditioning input of the records of one window, in their order: (mask [n, positions], context [n, scalars]).

    Every record is admitted by its time mark against the last record of the window. This is the
    input under mask_time_state; apply() gives the one of an entry.
    """
    import numpy as np

    if not records:
        raise ConditioningError("a window without a record has no conditioning input")
    ready = records[-1].header["t_ready_ns"]
    masks, rows, before = [], [], previous_first_sample
    for index, record in enumerate(records):
        admit(f"the record {record.header['sequence']} of the window", record.header["t_ready_ns"], ready)
        mask, scalars = sampling_mask(record, spec)
        rows.append(scalars + time_of(record, spec, before) + state_of(record, spec))
        masks.append(mask)
        before = record.header["t_first_sample"]
    return np.stack(masks), np.asarray(rows, dtype=np.float32)


def apply(entry, mask, context):
    """The tensors that an arm of the axis conditioning reads: those given under mask_time_state, zeros under none."""
    import numpy as np

    check_entry(entry)
    mask, context = np.asarray(mask, dtype=np.float32), np.asarray(context, dtype=np.float32)
    if entry == "none":
        return np.zeros_like(mask), np.zeros_like(context)
    return mask, context
