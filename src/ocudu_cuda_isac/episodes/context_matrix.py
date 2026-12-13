"""The evaluator of the receiver's context (implementation index I-14, selector causal_encoders).

What stands between the replay of a research set under an allocation pattern and the rows of
ocudu_cuda_isac.evaluation.context_matrix:

  spec        the window that both entries read: the receiver's estimate on every subcarrier, in
              the uplink slots of one TDD period. It is the specification of the deployed entry
              of I-06, so that the reference row and both arms read one history
  histories   every record of the stage O3 of a capture through the history stream of
              ocudu_cuda_isac.sensing.causal, each record checked against the place that its
              pattern gives it, and the samples of the capture written beside it
  windows     what the cuSense-like chain reads of the same history: the coherent mean of its
              records, as the accepted window stream forms it where every slot arrived
  scores      a frozen arm on the histories of a sample set, and the reference entry on the mean
              of the same records
  rows        context-row/v1: one arm or the reference entry, at a cell, under one scope

Evaluator only: this module reads labels. It needs NumPy and PyTorch, through the modules it
calls.
"""

import json
from pathlib import Path

import numpy as np

from ..evaluation import context_matrix as cm
from ..evaluation import domain_matrix as dm
from ..evaluation import stage_controls as sc
from ..evaluation import workshop as ws
from ..sensing import causal, conditioning, cusense
from . import allocation, presence_head
from . import domain_matrix as dmx
from . import episode as episodes

CAPTURE_SCHEMA = "context-capture/v1"
FUNCTION_SCHEMA = "context-function/v1"
SCORES_SCHEMA = "context-scores/v1"
WINDOWS_SCHEMA = "context-windows/v1"
SAMPLES_FILE = "context.jsonl"
ROLES = ws.OPEN_GROUPS
table_of, inputs_of, service_times, executed_paths, merge_times = (dmx.table_of, dmx.inputs_of, dmx.service_times,
                                                                  dmx.executed_paths, dmx.merge_times)


class ContextMatrixError(ValueError):
    """The rows of the receiver's context cannot be formed from what a run left. The message says why."""


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise ContextMatrixError(f"cannot read {path}: {error}") from None


# ---------------------------------------------------------------- the window of both entries
def spec_of(cell, profile, derived, slots):
    """The window specification of a cell: that of the deployed entry of I-06, by its fields and so by its hash."""
    try:
        return dmx.cnn_spec(cell, cm.REFERENCE_ARM, profile, derived, slots)
    except dmx.DomainMatrixError as error:
        raise ContextMatrixError(str(error)) from None


def conditioning_record(spec):
    """What a plan states of the conditioning input of a cell: its registered definition and the hash of it."""
    return {"definition": conditioning.definition(spec), "sha256": conditioning.definition_sha256(spec),
            "width": conditioning.context_width(spec)}


def eligible_periods(pattern, periods):
    """The periods of an entry of that many in which a pattern grants one slot or more."""
    slots = pattern["burst_slots"]
    given = allocation.given(pattern, periods * slots)
    return sum(any(value is not None for value in given[period * slots:(period + 1) * slots]) for period in range(periods))


def expected_windows(table, group, pattern):
    """The window keys that the entries of one group hold under a pattern: every eligible period of every member."""
    made = []
    for row in table["episodes"]:
        if row["group"] != group:
            continue
        given = allocation.given(pattern, row["periods"] * pattern["burst_slots"])
        slots = pattern["burst_slots"]
        for case in sorted(episodes.CASES):
            made += [(table["set_id"], row["episode_id"], case, period) for period in range(row["periods"])
                     if any(value is not None for value in given[period * slots:(period + 1) * slots])]
    return made


# ---------------------------------------------------------------- one capture
def _stacked(histories, spec):
    shape, width = causal.history_shape(spec), conditioning.context_width(spec)
    wanted = causal.tensor_shapes(shape, width)
    if not histories:
        return {name: np.zeros((0,) + wanted[name], dtype=kind) for name, kind in causal.TENSORS}
    return {name: np.stack([np.asarray(getattr(history, name)).astype(kind) for history in histories])
            for name, kind in causal.TENSORS}


def capture_histories(channel, archive, spec, table, role, pattern, cell, directory, protocol=None):
    """Every record of the stage O3 of one capture through the history stream. Returns a context-capture/v1 part.

    channel is the channel plan of the capture, archive the verified archive of its O3 ring,
    and pattern the allocation-pattern/v1 record it was replayed under. The entries of a
    training or a validation capture must not be replayed under a held-out pattern: that is
    refused before a record is read, with the name of the pattern. The samples of the capture
    are written into directory, which must not exist.
    """
    try:
        cm.check_use(pattern, role, protocol)
    except dm.DomainError as error:
        raise ContextMatrixError(str(error)) from None
    directory = Path(directory)
    if directory.exists():
        raise ContextMatrixError(f"{directory} already exists. The samples of a capture are never overwritten.")
    try:
        where = allocation.opportunities_of(channel)
        placement, problems = allocation.placement_problems(archive.records, channel, pattern, cell)
        histories, stream = causal.run_records(archive.records, spec)
    except (allocation.AllocationError, causal.CausalError, cusense.CuSenseError) as error:
        raise ContextMatrixError(f"the records of the capture give no history: {error}") from None
    lookup = presence_head.by_key(table)
    slots, name = pattern["burst_slots"], pattern["pattern"]
    rows, windows, kept = [], {}, []
    tensors = _stacked(histories, spec)
    for index, history in enumerate(histories):
        line = history.line
        known = lookup.get(line["window"]["episode"])
        if known is None:
            raise ContextMatrixError(f"the history {line['window']['id']} belongs to no realization of the set")
        if known["split"] != role:
            raise ContextMatrixError(f"the history {line['window']['id']} belongs to the {known['split']} split, and "
                                     f"this capture was read as {role}")
        found = [where.get((int(line["window"]["episode"], 16), int(item["opportunity"], 16)))
                 for item in line["contributing"]]
        periods = {item["index"] // slots for item in found if item is not None}
        if None in found or len(periods) != 1:
            raise ContextMatrixError(f"the history {line['window']['id']} holds a record of no opportunity of the plan, or "
                                     "records of two periods of its entry")
        period = periods.pop()
        identifier = f"{name}/{line['window']['id']}"
        rows.append({"schema": causal.SAMPLE_SCHEMA, "window": identifier, "episode": line["window"]["episode"],
                     "split": known["split"], "scene": known["scene"], "pair": known["pair"], "label": known["label"],
                     "pattern": name, "held_out": bool(pattern["held_out"]), "period": period,
                     "records": line["records"], "slots": line["slots"], "accepted": line["accepted"],
                     "spec_sha256": line["spec_sha256"], "elements": line["elements"],
                     "producer_steps": line["producer_steps"], "shape": causal.history_shape(spec),
                     "context": conditioning.context_width(spec), "index": index,
                     "sha256": causal.row_sha256(tensors, index)})
        windows[identifier] = {"episode": known["pair"], "case": known["case"], "period": period, "pattern": name,
                               "records": line["records"], "accepted": line["accepted"], "window": line["window"]["id"]}
        kept.append(line)
    try:
        causal.write_samples(directory / SAMPLES_FILE, [(rows, tensors)])
    except causal.CausalError as error:
        raise ContextMatrixError(f"the histories of the capture give no samples: {error}") from None
    keys = set(presence_head.keys_of(channel))
    eligible = sum(eligible_periods(pattern, row["periods"]) for row in table["episodes"]
                   for key in row["keys"].values() if key in keys)
    return {"schema": CAPTURE_SCHEMA, "role": role, "pattern": name, "pattern_sha256": pattern["sha256"],
            "records": len(archive.records), "placement": dict(placement, problems=problems[:8], faults=len(problems)),
            "histories": len(rows), "eligible": eligible,
            "by_records": {str(count): sum(row["records"] == count for row in rows)
                           for count in range(1, causal.history_slots(spec) + 1)},
            "accepted": {answer: sum(row["accepted"] == answer for row in rows) for answer in causal.ANSWERS},
            "target_present": sum(row["label"] for row in rows), "target_absent": sum(1 - row["label"] for row in rows),
            "gaps_ms": sorted({round(value, 6) for line in kept for value in line["gaps_ms"]}),
            "counts": dict(stream.counts), "rejected": stream.rejected[:8],
            "producer_steps": kept[0]["producer_steps"] if kept else [], "windows": windows,
            "payload_bytes": sorted({record.header["payload_bytes"] for record in archive.records})}


def function_check(channel, archive, spec, pattern, cell):
    """What the records of a replay under a pattern show of its function, without a sample: a context-function/v1 part.

    This is what is read of the reference pair of I-02 under a held-out pattern: no model reads
    it, and no entry of a research set is opened for it. Every granted opportunity has a record
    at the offset of its block range, and the histories hold the records that the pattern
    grants.
    """
    try:
        placement, problems = allocation.placement_problems(archive.records, channel, pattern, cell)
        histories, stream = causal.run_records(archive.records, spec)
    except (allocation.AllocationError, causal.CausalError, cusense.CuSenseError) as error:
        raise ContextMatrixError(f"the records of the replay give no history: {error}") from None
    counts = {}
    for item in channel["opportunities"]:
        counts[item["realization_id"]] = max(counts.get(item["realization_id"], 0), item["index"] + 1)
    slots = pattern["burst_slots"]
    eligible = sum(eligible_periods(pattern, (count + -count % slots) // slots) for count in counts.values())
    lines = [history.line for history in histories]
    return {"schema": FUNCTION_SCHEMA, "pattern": pattern["pattern"], "pattern_sha256": pattern["sha256"],
            "held_out": bool(pattern["held_out"]), "records": len(archive.records),
            "placement": dict(placement, problems=problems[:8], faults=len(problems)),
            "histories": len(lines), "eligible": eligible,
            "by_records": {str(count): sum(line["records"] == count for line in lines)
                           for count in range(1, causal.history_slots(spec) + 1)},
            "accepted": {answer: sum(line["accepted"] == answer for line in lines) for answer in causal.ANSWERS},
            "gaps_ms": sorted({round(value, 6) for line in lines for value in line["gaps_ms"]}),
            "counts": dict(stream.counts), "rejected": stream.rejected[:8]}


def merged_parts(directories):
    """The samples of several captures, part by part, for one sample set: an iterable of (rows, tensors)."""
    for directory in directories:
        try:
            part = causal.read_samples(Path(directory) / SAMPLES_FILE)
        except causal.CausalError as error:
            raise ContextMatrixError(f"the samples of a capture cannot be read: {error}") from None
        yield part.rows, part.tensors


# ---------------------------------------------------------------- scores
def window_lines(rows, windows, set_id):
    """A window line per sample row, in order: the key that joins two arms, and the label."""
    made = []
    for row in rows:
        known = windows.get(row["window"])
        if known is None:
            raise ContextMatrixError(f"the history {row['window']} is not among the windows of the cell")
        made.append({"set": set_id, "episode": known["episode"], "case": known["case"], "period": known["period"],
                     "window": row["window"], "label": row["label"], "pattern": row["pattern"], "records": row["records"],
                     "accepted": row["accepted"]})
    return made


def score_arm(model, samples):
    """Every history of a sample set through one frozen arm, with the arithmetic of the frozen model."""
    try:
        return [float(value) for value in causal.scores_of(model, samples.tensors)]
    except causal.CausalError as error:
        raise ContextMatrixError(f"the model {model.artifact.sha256[:16]} does not score these histories: {error}") from None


def reference_window(values, valid, records):
    """What the cuSense-like chain reads of one history: the coherent mean of its records, and their count per element.

    This is the average that the accepted window stream forms, on the records that the history
    holds: all of them where every slot arrived, and fewer under a pattern that leaves a slot
    without a grant.
    """
    mean, count = cusense.coherent_mean(np.asarray(values[:records]).astype(np.complex128),
                                        np.asarray(valid[:records]).astype(bool))
    return np.ascontiguousarray(mean.astype("<c8")), np.ascontiguousarray(count.astype("u1"))


def score_reference(model, samples):
    """Every history of a sample set through the frozen CNN of I-06, as it was fitted: on the mean of the records.

    The CNN was fitted on windows of three slots of one allocation. It is given here what the
    same receiver hands it when the scheduler changes that: the mean of the records that exist.
    """
    logits = []
    try:
        for index, row in enumerate(samples.rows):
            mean, count = reference_window(samples.tensors["values"][index], samples.tensors["valid"][index], row["records"])
            logits.append(float(model.score(mean, count)["logit"]))
    except cusense.CuSenseError as error:
        raise ContextMatrixError(f"the reference entry {model.artifact.sha256[:16]} does not score these windows: "
                                 f"{error}") from None
    return logits


def tallies(logits, lines, level, conditions):
    """The decisions of one arm at one threshold: by condition, by the records of a history, and by episode."""
    labels, pairs = [line["label"] for line in lines], [line["episode"] for line in lines]
    by_records, by_episode = {}, {}
    for score, line in zip(logits, lines):
        tally = by_records.setdefault(str(line["records"]), [0, 0, 0, 0])
        tally[1 if line["label"] else 3] += 1
        if score > level:
            tally[0 if line["label"] else 2] += 1
        if line["label"]:
            found = by_episode.setdefault(line["episode"], [0, 0])
            found[0] += score > level
            found[1] += 1
    return {"by_condition": sc.by_condition(logits, labels, pairs, conditions, level),
            "by_records": dict(sorted(by_records.items()))}, {name: tuple(found) for name, found in by_episode.items()}


def seed_entry(seed, artifact_sha256, threshold, logits, lines, expected, conditions, frozen=None):
    """What one seed of one row states: its threshold, its decisions there with every denominator, and its tallies."""
    labels = [line["label"] for line in lines]
    found, by_episode = tallies(logits, lines, threshold["logit"], conditions)
    made = dict({"seed": seed, "artifact_sha256": artifact_sha256, "threshold": threshold,
                 "detection": dm.detection(logits, labels, threshold, expected)}, **found)
    if frozen is not None:
        made["frozen_logit"] = float(frozen)
        made["frozen_minus_recomputed"] = float(frozen) - threshold["logit"]
    return made, by_episode


def accepted_stream(logits, lines, level, expected):
    """What the cuSense-like chain decides where its own stream answers: a window that lacks a slot has no decision.

    The accepted window stream answers a window with fewer records than slots with a gap, and
    nothing is decided on it. Such a window stays in its denominator as missing.
    """
    held = [(score, line["label"]) for score, line in zip(logits, lines) if line["accepted"] == "ok"]
    answers = {answer: {"target_present": sum(line["accepted"] == answer and line["label"] == 1 for line in lines),
                        "target_absent": sum(line["accepted"] == answer and line["label"] == 0 for line in lines)}
               for answer in causal.ANSWERS}
    return {"answers": answers,
            "detection": dm.detection([score for score, _ in held], [label for _, label in held], {"logit": level}, expected)}


def frozen_threshold(record):
    """The threshold of a fit as a row carries it: the fields of its artifact with the group it was frozen on."""
    return dict({key: record[key] for key in ("logit", "target_false_alarm", "negatives", "allowed", "exceeding")},
                group=dm.THRESHOLD_GROUP, rule=record.get("rule"))
