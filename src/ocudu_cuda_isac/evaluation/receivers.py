"""Two receivers on one stimulus: their observations paired, compared and read by one frozen chain (index I-10).

DeepSig-OCUDU and the Framework's receiver are handed the same grids. This module pairs their
observation records by the keys that both carry, the episode with its noise realization, the
opportunity and the grant, compares the estimates of a pair on the pilot support that both
hold, and states what lies between them: the error as a share of the power of the second, the
best complex factor, and the shift along the support under which they agree best. Two fabricated
sets that differ by a known factor and a shift of one position are reported as exactly that.

Records without common support are excluded and counted, and every count carries its
denominator. Nothing here is graded: two receivers are not expected to give equal estimates
after their filters, and what moves between them is the result. The one equality is the control
of the port, on the matched filter, where a difference is a fault of the stimulus or of an axis.

The frozen chain of the comparison is the cuSense-like model that I-06 fitted on the pilot least
squares of DeepSig-OCUDU at the cell. frozen_refusal() refuses any other model: one that was
fitted again, on either receiver, has another hash than the registry of that job names.

NumPy on the CPU for the comparison. frozen_scores() imports the sensing chain when it is
called, and with it PyTorch: it runs where the chain of I-06 runs.
"""

import math

import numpy as np

from ..episodes import stage_views as views
from ..sensing import obs
from . import trained_filter

PARITY_SCHEMA = "receiver-parity/v1"
ROW_SCHEMA = "receiver-row/v1"
HOSTS = ("deepsig_ocudu", "aerial_framework")
FROZEN_STAGE = "o2_pilot_ls"
FROZEN_CHAIN = "cusense_like"
MAX_SHIFT = 2
# The planned cells of family F9 that a row of this module fills (experiments/infocom_ws/cells.jsonl).
FILTER_SHORT = {"free_energy_filter": "free_energy", "weighted_threshold_filter": "weighted_threshold",
                "identity_filter": "identity"}
# The cells of the addendum of 2026-12-16 that a row of a trained configuration of the fourth filter fills
# (experiments/infocom_ws/addendum/filter/cells.jsonl, step I-18): no cell of protocol W, and under the label addendum.
ENTRY_SHORT = trained_filter.ENTRY_SHORT


class ReceiversError(ValueError):
    """Two sets of observations cannot be compared as documented. The message says why."""


def key_of(record):
    """What pairs two records: the episode with its noise realization, the opportunity and the grant."""
    header = record.header
    return header["episode"], header["opportunity"], header["grant"]


def view_of(record):
    """(values, valid) of a record in the comb layout of the observer."""
    try:
        return views.o2_view(record)
    except views.StageViewError as error:
        raise ReceiversError(f"the record {record.header['sequence']}: {error}") from None


def support_of(record):
    """The pilot support of a record in carrier coordinates: (array elements, symbols, subcarriers)."""
    header = record.header
    planes = list(header["antenna_map"][:header["rx_count"]])
    symbols = [symbol for symbol in range(32) if header["dmrs_symbols"] >> symbol & 1]
    subcarriers = [header["first_subcarrier"] + header["subcarrier_step"] * pilot
                   for pilot in range(header["subcarrier_count"])]
    return planes, symbols, subcarriers


def common_support(first, second):
    """Where two records hold the same elements: two triples of index lists, or None where they share none.

    The planes are matched by their array elements, the rows by their symbols and the columns
    by their subcarriers, each in the order of the first record.
    """
    mine, theirs = support_of(first), support_of(second)
    found = []
    for axis in range(3):
        where = {value: index for index, value in enumerate(theirs[axis])}
        shared = [(index, where[value]) for index, value in enumerate(mine[axis]) if value in where]
        if not shared:
            return None
        found.append(([a for a, _ in shared], [b for _, b in shared]))
    return tuple(axis[0] for axis in found), tuple(axis[1] for axis in found)


def take(values, valid, index):
    planes, rows, columns = index
    return (np.ascontiguousarray(values[planes][:, rows][:, :, columns]),
            np.ascontiguousarray(valid[planes][:, rows][:, :, columns]))


# ---------------------------------------------------------------- what lies between two estimates
class Sums:
    """The sums that state one estimate against another over many elements: its error and its best complex factor."""

    def __init__(self):
        self.elements, self.power, self.mine, self.error, self.cross = 0, 0.0, 0.0, 0.0, 0j

    def add(self, values, other, both):
        a, b = values[both].astype(np.complex128), other[both].astype(np.complex128)
        self.elements += int(both.sum())
        self.power += float((np.abs(b) ** 2).sum())
        self.mine += float((np.abs(a) ** 2).sum())
        self.error += float((np.abs(a - b) ** 2).sum())
        self.cross += complex((a * np.conj(b)).sum())

    def facts(self):
        """Error and residual as shares of the power of the second estimate. None where it holds no power."""
        if not self.elements or not self.power > 0:
            return {"elements": self.elements, "error": None, "error_db": None, "factor": None, "factor_abs": None,
                    "factor_phase_rad": None, "residual": None, "residual_db": None}
        factor = self.cross / self.power
        error = self.error / self.power
        residual = max(self.mine - abs(self.cross) ** 2 / self.power, 0.0) / self.power

        def decibel(value):
            return 10.0 * math.log10(value) if value > 0 else None
        return {"elements": self.elements, "error": error, "error_db": decibel(error),
                "factor": [factor.real, factor.imag], "factor_abs": abs(factor),
                "factor_phase_rad": math.atan2(factor.imag, factor.real), "residual": residual,
                "residual_db": decibel(residual)}


def relation(values, valid, other, other_valid, max_shift=MAX_SHIFT, step=1):
    """The shift along the support and the complex factor under which two estimates of one opportunity agree best.

    For every shift s of -max_shift to max_shift positions the first estimate at position k is
    held against the second at k + s, with its best complex factor, and the shift with the least
    residual is returned with that factor. Two sets that differ by a factor c and a shift of one
    position give {"shift": 1, "factor": c, "residual": 0}. step is the distance of two positions
    in subcarriers. A tie is decided for the smaller shift, and zero first.
    """
    if values.shape != other.shape:
        raise ReceiversError("the two estimates do not lie on one support")
    width, best = values.shape[-1], None
    for shift in sorted(range(-max_shift, max_shift + 1), key=lambda s: (abs(s), s)):
        if abs(shift) >= width:
            continue
        low, high = max(0, -shift), min(width, width - shift)
        sums = Sums()
        sums.add(values[..., low:high], other[..., low + shift:high + shift],
                 valid[..., low:high] & other_valid[..., low + shift:high + shift])
        found = sums.facts()
        if found["residual"] is not None and (best is None or found["residual"] < best[1]["residual"] - 1e-12):
            best = (shift, found)
    if best is None:
        return {"shift": None, "shift_subcarriers": None, "factor": None, "residual": None, "elements": 0}
    shift, found = best
    return {"shift": shift, "shift_subcarriers": shift * step, "factor": found["factor"], "residual": found["residual"],
            "elements": found["elements"]}


def pair_records(first, second):
    """Join two lists of records by their keys: (pairs in the order of the first, account with every denominator).

    Two records are of one opportunity where their episode and opportunity keys are equal. A pair
    whose records then name different grants is no pair: it is excluded and counted as other_grant,
    so that a grant key formed otherwise by one receiver is seen as that and not as a set without pairs.
    """
    known = {}
    for record in second:
        if key_of(record)[:2] in known:
            raise ReceiversError("the second set holds two records of one opportunity")
        known[key_of(record)[:2]] = record
    seen, pairs, other = set(), [], 0
    for record in first:
        key = key_of(record)[:2]
        if key in seen:
            raise ReceiversError("the first set holds two records of one opportunity")
        seen.add(key)
        if key in known and key_of(known[key]) != key_of(record):
            other += 1
        elif key in known:
            pairs.append((record, known[key]))
    return pairs, {"first": len(first), "second": len(second), "paired": len(pairs), "other_grant": other,
                   "only_first": len(first) - len(pairs) - other, "only_second": len(second) - len(pairs) - other}


def parity(first, second, tolerance=None, max_shift=MAX_SHIFT):
    """Two sets of records of one stimulus, pair by pair on their common pilot support.

    Returns the coverage with its denominators, the element comparison under the declared
    tolerance (stage_views.compare; without one, bit identity), the error of the first against
    the second, and the shifts under which the pairs agree best, counted. A pair without common
    support is excluded and counted.
    """
    pairs, account = pair_records(first, second)
    found, sums, shifts, factors, excluded, partial = [], Sums(), {}, [], 0, 0
    for mine, theirs in pairs:
        index = common_support(mine, theirs)
        if index is None:
            excluded += 1
            continue
        a, a_valid = take(*view_of(mine), index[0])
        b, b_valid = take(*view_of(theirs), index[1])
        if a.size < int(np.prod(mine.shape)) or b.size < int(np.prod(theirs.shape)):
            partial += 1
        found.append(views.compare(a, a_valid, b, b_valid, tolerance))
        sums.add(a, b, a_valid & b_valid)
        between = relation(a, a_valid, b, b_valid, max_shift, mine.header["subcarrier_step"])
        shifts[str(between["shift"])] = shifts.get(str(between["shift"]), 0) + 1
        if between["factor"] is not None:
            factors.append(complex(*between["factor"]))
    merged = views.merge_comparisons(found)
    mean = sum(factors) / len(factors) if factors else None
    return {"coverage": dict(account, compared=len(found), no_common_support=excluded, on_part_of_a_support=partial),
            "comparison": merged, "tolerance": tolerance,
            "within": bool(found) and merged["beyond_tolerance"] == 0 and merged["validity_differs"] == 0,
            "error": sums.facts(),
            "relation": {"shifts": dict(sorted(shifts.items())), "max_shift": max_shift,
                         "factor_at_best_shift": None if mean is None else [mean.real, mean.imag],
                         "what": "for each pair, the shift along its support, in positions, with the least residual "
                                 "after the best complex factor; and the mean of those factors"}}


def fidelity(records, channel, lattices, grant_of):
    """A set of records against the stored channel g H on the pilot support, by noise level.

    channel is episodes.framework_pusch.Channel, lattices maps a grant to its pilot rectangle and
    grant_of a record to the name of its grant. Returns {"all" and "snr_db=<level>": facts}, with
    the records that the channel plan does not hold counted.
    """
    by, absent = {"all": Sums()}, 0
    for record in records:
        episode, opportunity = f"{record.header['episode']:016x}", f"{record.header['opportunity']:016x}"
        stored = channel.reference(lattices[grant_of(record)], episode, opportunity)
        if stored is None:
            absent += 1
            continue
        values, valid = view_of(record)
        if values.shape != stored[0].shape:
            raise ReceiversError(f"the record {record.header['sequence']} does not lie on the pilot rectangle of its grant")
        both = valid & stored[1]
        level = channel.noise(episode)
        for name in ("all",) + (() if level is None else (f"snr_db={level:g}",)):
            by.setdefault(name, Sums()).add(values, stored[0], both)
    return {"by": {name: sums.facts() for name, sums in sorted(by.items())}, "records": len(records),
            "not_in_the_plan": absent,
            "what": "the error and the best complex factor of the estimate against o0_reference, g H on the pilot "
                    "support, as a share of the power of the reference"}


# ---------------------------------------------------------------- the frozen chain
def frozen_refusal(registry, candidate):
    """Why a model is not the frozen model of the comparison, or None.

    registry names the model that the job of I-06 froze: {"artifact_sha256", "cell", "chain",
    "trained_on"}. candidate is what is about to score: the same fields, with "host" where a fit
    names the receiver it read. A model that was fitted again has another hash, and is refused
    with both.
    """
    if registry.get("chain") != FROZEN_CHAIN or registry.get("trained_on") != FROZEN_STAGE:
        return (f"the frozen chain of the comparison is {FROZEN_CHAIN} fitted on {FROZEN_STAGE}, and the registry names "
                f"{registry.get('chain')} fitted on {registry.get('trained_on')}")
    if candidate.get("artifact_sha256") != registry.get("artifact_sha256"):
        return (f"the model {str(candidate.get('artifact_sha256'))[:16]} is not the frozen model "
                f"{str(registry.get('artifact_sha256'))[:16]} of the comparison: a model that was fitted again is refused")
    for name in ("cell", "chain", "trained_on"):
        if candidate.get(name) != registry.get(name):
            return f"the model names the {name} {candidate.get(name)!r}, and the frozen model {registry.get(name)!r}"
    if candidate.get("host") not in (None, HOSTS[0]):
        return (f"the model was fitted on the observations of {candidate['host']}: the frozen model of the comparison is "
                f"fitted once, on the pilot least squares of {HOSTS[0]}")
    return None


def cell_id(host, estimate, channel_filter=None, station=False, band="100"):
    """The planned cell of family F9 that a row fills: host and estimate, with the filter of an executed Framework row."""
    if host not in HOSTS or estimate not in ("o2", "o3"):
        raise ReceiversError(f"no cell of F9 for the host {host!r} and the estimate {estimate!r}")
    name = f"f9-{band}-{'deepsig' if host == HOSTS[0] else 'framework'}-{estimate}"
    if host == HOSTS[1] and estimate == "o3":
        if channel_filter not in FILTER_SHORT and channel_filter not in ENTRY_SHORT:
            raise ReceiversError(f"an executed row of the Framework names its channel filter, not {channel_filter!r}")
        name += f"-{FILTER_SHORT.get(channel_filter) or ENTRY_SHORT[channel_filter]}"
    if station:
        if host != HOSTS[1]:
            raise ReceiversError("the rows of the station are those of the Framework")
        name += "-station"
    return name


def decisions(logits, labels, threshold):
    """Counts of one frozen model on one set of windows at one threshold, with every denominator."""
    if len(logits) != len(labels):
        raise ReceiversError("a logit and a label for every window")
    present = [value for value, label in zip(logits, labels) if label == 1]
    absent = [value for value, label in zip(logits, labels) if label == 0]
    return {"target_present": {"of": len(present), "detected": sum(value > threshold for value in present)},
            "target_absent": {"of": len(absent), "alerts": sum(value > threshold for value in absent)},
            "threshold": threshold}


def threshold_of(logits, labels, alerts, of):
    """The threshold of a stage: the smallest logit under which at most alerts of the target-absent windows alert.

    The operating point of the study is a count of alerts among a count of target-absent
    windows. A set with another count of them is refused: a threshold is that of the stage it
    reads, on the windows that the point names.
    """
    absent = sorted((value for value, label in zip(logits, labels) if label == 0), reverse=True)
    if len(absent) != of:
        raise ReceiversError(f"the operating point names {of} target-absent windows, and the set holds {len(absent)}")
    if not 0 <= alerts < of:
        raise ReceiversError("the operating point allows fewer alerts than it has windows")
    return absent[alerts]


def point_at(point, absent):
    """The operating point of the study on a set with another count of target-absent windows: the same share of them.

    The point of the study is a count of alerts among a count of target-absent windows. A
    capture holds a part of a group, and a limited run a part of a capture. On such a set the
    alerts allowed are the same share of its target-absent windows, rounded down, so that the
    share of alerts never lies above that of the study, and the point says which point of the
    study it is a share of. A set without a target-absent window has no threshold and is refused.
    """
    if type(absent) is not int or absent < 1:
        raise ReceiversError("a set without a target-absent window has no threshold: no row is formed on it")
    if absent == point["of"]:
        return dict(point)
    return dict(point, alerts=(point["alerts"] * absent) // point["of"], of=absent,
                of_the_study={"alerts": point["alerts"], "of": point["of"]})


def on_common(scored):
    """The scores of several arms on the windows that every arm holds: ({arm: (logits, labels, windows)}, their count).

    Two receivers are compared on the same windows. A run that replays a part of a capture
    through one receiver holds fewer windows of it than the records of the other, and a row
    formed on each arm's own windows would compare two sets. Each arm keeps its own order. A
    window that two arms label differently is refused: it is no window of one entry.
    """
    if not scored:
        raise ReceiversError("no arm was scored")
    shared = None
    for logits, labels, windows in scored.values():
        if not len(logits) == len(labels) == len(windows) or len(set(windows)) != len(windows):
            raise ReceiversError("an arm holds a logit, a label and a name for every window, each window once")
        shared = set(windows) if shared is None else shared & set(windows)
    made, label_of = {}, {}
    for name, (logits, labels, windows) in scored.items():
        keep = [index for index, window in enumerate(windows) if window in shared]
        for index in keep:
            if label_of.setdefault(windows[index], labels[index]) != labels[index]:
                raise ReceiversError(f"the window {windows[index]} carries two labels in two arms")
        made[name] = ([logits[index] for index in keep], [labels[index] for index in keep],
                      [windows[index] for index in keep])
    return made, len(shared)


def row(host, estimate, channel_filter, station, registry, logits, labels, point, windows, platform):
    """One row of F9: a frozen model on the windows of one receiver and one estimate, at the threshold of that stage."""
    threshold = threshold_of(logits, labels, point["alerts"], point["of"])
    return {"schema": ROW_SCHEMA, "cell": cell_id(host, estimate, channel_filter, station), "host": host,
            "estimate": estimate, "channel_filter": channel_filter, "placement": "gb300_instances" if station else "one_spark",
            "platform": platform, "model": {key: registry.get(key) for key in ("artifact_sha256", "cell", "chain",
                                                                              "trained_on", "seed")},
            "operating_point": dict(point), "windows": len(windows), "decisions": decisions(logits, labels, threshold),
            "labels": ["functional", "tv_direct"]}


def frozen_scores(model, records, spec, table, role, truth, keys, path):
    """Every record of one receiver arm through the window stream of the cuSense-like chain and one frozen model.

    Returns (logits, labels, window identifiers, account). The windows are formed as the job of
    I-06 forms them, by the stream and the sample join of that chain, and written to path. This
    imports the sensing chain and PyTorch, and it fits nothing.
    """
    from ..episodes import cusense_frontend
    from ..sensing import cusense

    stream, lines = cusense.WindowStream(spec), []
    for record in records:
        lines += stream.push(record)
    sealed = cusense.seal(lines, stream)
    means, counts = cusense.stacked(stream)
    rows, means, counts, account = cusense_frontend.samples(sealed, means, counts, table, role, truth, keys)
    cusense.write_samples(path, rows, means, counts)
    logits = [float(model.score(means[index], counts[index])["logit"]) for index in range(len(rows))]
    refused = sorted({line["reason"] for line in sealed if line["status"] == "rejected" and line["reason"]})
    return (logits, [row_["label"] for row_ in rows], [row_["window"] for row_ in rows],
            dict(account, counts=dict(stream.counts), refused=refused[:4]))


def on_matched(filtered, matched, view):
    """The filtered estimates of one receiver as a frozen chain reads them: each on the record of its least squares.

    A frozen model reads windows of the stage that its specification names. The estimate that a
    receiver executed is handed to it on the pilot support of the least-squares record of the
    same opportunity, under the header of that record: view(base, record) forms that record. An
    estimate whose opportunity has no least-squares record is refused, where a stream would
    leave it out of its window without a word.
    """
    by = {}
    for record in matched:
        if by.setdefault(key_of(record), record) is not record:
            raise ReceiversError("two least-squares records are of one opportunity: an estimate is viewed on one")
    lost = [record for record in filtered if key_of(record) not in by]
    if lost:
        raise ReceiversError(f"{len(lost)} of {len(filtered)} filtered estimates have no least-squares record of their "
                             f"opportunity, first the opportunity {lost[0].header['opportunity']:016x}: no view of them is "
                             "formed")
    return [view(by[key_of(record)], record) for record in filtered]


def no_window(label, records, account):
    """What is said of an arm whose records gave no window, in the words of the stream that read them."""
    counts = (account or {}).get("counts") or {}
    refused = (account or {}).get("refused") or []
    said = ", ".join(f"{count} {name}" for name, count in counts.items() if count and name != "records") or "nothing"
    return (f"the arm {label} gave no window: of {records} record(s) the window stream answered {said}"
            + (f". It refused a record with: {refused[0]}" if refused else "")
            + ". No row is formed on an arm that the frozen chain cannot read")


def described(record):
    """The header of a record in words, with the host block of an import where it carries one."""
    made = record.described()
    made["keys"]["key"] = [f"{value:016x}" for value in key_of(record)]
    return made


__all__ = ["PARITY_SCHEMA", "ROW_SCHEMA", "HOSTS", "ReceiversError", "Sums", "cell_id", "common_support", "decisions",
           "on_common", "point_at", "on_matched", "no_window",
           "described", "fidelity", "frozen_refusal", "frozen_scores", "key_of", "pair_records", "parity", "relation",
           "row", "support_of", "take", "threshold_of", "view_of", "obs"]
