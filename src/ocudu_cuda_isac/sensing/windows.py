"""Splits, windows and the join of the stages of a research set (implementation index I-03, Sprint 6.4).

The lean pass of the card causal_windows that the workshop paper needs, on the sets of
episodes/research_set.py:

  split      the groups of the trajectories, fixed before a window is cut. A trajectory has one
             group, the two members of a pair stay in one group, and a fit names training entries
             only. research-splits/v1
  windows    the window index of the groups that a run may read: one line per complete window of
             one case of one episode, research-window/v1. It is an evaluator file: it holds the
             label of every window and is read by no runtime path
  features   the causal features of one observation: the values of the last observations on a
             fixed pilot support with one validity bit each and the age of each observation.
             Nothing after the current observation and no truth field is read
  join       the four stages of one opportunity, joined by episode, grant and time on the pilot
             support they share, with the coverage of each stage and its denominator. O0 is the
             stored channel on the pilot elements: the evaluator and offline oracle rows read it,
             and a runtime join refuses it
  fit        a scaler or a background is fitted on the training group, and a sample of another
             group is refused as a fit input

A missing pilot has a false validity bit and a stored zero a true one: validity says whether a
value was observed, never whether it is large.

The module is of the sensing package and keeps its import rule, which the demonstration suite
checks from Sprint 3.3 on (tests/unit/test_core_imports.py): it imports the standard library, the
package itself and NumPy, and no evaluator module. The split, the cut, the index, the join and
the coverage are of the standard library. A scaler, the features and the O0 reference are NumPy
on the CPU and import it when they are called, so that the module also imports on a host without
NumPy, where that check imports every module of the package but those it lists by name.
"""

import hashlib
import json
from pathlib import Path

from .sources import pusch_dmrs

SPLITS_SCHEMA = "research-splits/v1"
WINDOW_SCHEMA = "research-window/v1"
FIT_SCHEMA = "research-fit-manifest/v1"
JOIN_SCHEMA = "stage-join/v1"
FEATURE_SCHEMA = "causal-window-features/v1"
# The groups and the truth stage of the protocol of the workshop paper, evaluation/workshop.py, written out:
# the evaluation package is no import of the sensing package. tests/unit/test_causal_windows.py compares them.
GROUPS = ("training", "validation", "held_out", "reserve")
OPEN_GROUPS = ("training", "validation")
FIT_GROUP = "training"
TRUTH_STAGE = "o0_reference"
STAGES = ("o0_reference", "o1_grid", "o2_pilot_ls", "o3_executed")
RUNTIME_STAGES = tuple(stage for stage in STAGES if stage != TRUTH_STAGE)
CASES = {"a": False, "b": True}
TC_PER_SECOND = pusch_dmrs.TC_PER_SECOND


class WindowError(ValueError):
    """A split, a window, a feature request, a join or a fit violates the documented interface."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


# ---------------------------------------------------------------- the split, before a window is cut
def check_rows(rows):
    """Refuse a trajectory that two groups name and a pair whose members lie in two groups.

    A row names a member of a pair: set, episode, case, trajectory and group. Returns the group
    of every trajectory.
    """
    owner, pairs = {}, {}
    for row in rows:
        group, trajectory = row["group"], row["trajectory"]
        if group not in GROUPS:
            raise WindowError(f"{group!r} is no group of a set: " + ", ".join(GROUPS))
        if owner.setdefault(trajectory, group) != group:
            raise WindowError(f"the trajectory {trajectory} is named by the groups {owner[trajectory]} and {group}: a "
                              "trajectory has one group, fixed before a window is cut")
        key = (row["set"], row["episode"])
        if pairs.setdefault(key, group) != group:
            raise WindowError(f"the members of the pair {row['episode']} of the set {row['set']} lie in the groups "
                              f"{pairs[key]} and {group}: a pair stays in one group")
    return owner


def member_rows(manifest):
    """Both members of every pair of a set manifest, as rows for check_rows."""
    return [{"set": manifest["set_id"], "episode": row["episode_id"], "case": case, "trajectory": row["trajectory"],
             "group": row["group"]} for row in manifest["episodes"] for case in CASES]


def split(manifests):
    """The research-splits/v1 record of the sets. The order of a manifest does not change it."""
    owner = check_rows([row for manifest in manifests for row in member_rows(manifest)])
    assignments = {manifest["assignment_sha256"] for manifest in manifests}
    if len(assignments) != 1:
        raise WindowError("the sets are split by one assignment of the trajectories: their assignment hashes differ")
    listed = {}
    for manifest in manifests:
        groups = {}
        for group in GROUPS:
            rows = [row for row in manifest["episodes"] if row["group"] == group]
            groups[group] = {"trajectories": sorted({row["trajectory"] for row in rows}),
                             "episodes": sorted(row["episode_id"] for row in rows), "pairs": len(rows),
                             "members": 2 * len(rows)}
        listed[manifest["set_id"]] = {"cell": manifest["cell"], "kind": manifest["kind"], "groups": groups,
                                      "excluded_trajectories": sorted(manifest["excluded_trajectories"])}
    record = {"schema": SPLITS_SCHEMA, "index": "I-03", "assignment_sha256": next(iter(assignments)),
              "rule": "by trajectory, before a window is cut; the two members of a pair stay in one group; a fit reads "
                      "the group training alone; held_out is read under the frozen protocol and reserve by no run of "
                      "version 1",
              "trajectories": {group: sorted(name for name, found in owner.items() if found == group) for group in GROUPS},
              "sets": dict(sorted(listed.items()))}
    record["sha256"] = sha256_of(record)
    return record


def check_fit(entries, splits):
    """Refuse a fit input that is no training entry, or that names a trajectory of another group."""
    owner = {name: group for group in GROUPS for name in splits["trajectories"][group]}
    entries = list(entries)
    for entry in entries:
        found = owner.get(entry["trajectory"])
        if entry.get("group") != FIT_GROUP or found != FIT_GROUP:
            raise WindowError(f"the fit input {entry.get('episode')} names the trajectory {entry['trajectory']} of the "
                              f"group {found} as a {entry.get('group')} entry: scalers and backgrounds are fitted on "
                              "the training group alone")
    return len(entries)


def fit_manifest(manifests, splits):
    """Which entries a scaler or a background of each set is fitted on: the training group, by hash."""
    listed = {}
    for manifest in manifests:
        rows = [row for row in manifest["episodes"] if row["group"] == FIT_GROUP]
        check_fit([{"episode": row["episode_id"], "trajectory": row["trajectory"], "group": row["group"]}
                   for row in rows], splits)
        listed[manifest["set_id"]] = {
            "group": FIT_GROUP, "episodes": len(rows),
            "background": {"members": "case a of every training episode: the target-absent channel of its clutter state",
                           "count": len(rows)},
            "scaler": {"members": "both cases of every training episode", "count": 2 * len(rows)},
            "inputs_sha256": sha256_of(sorted([row["episode_id"], row["manifest_sha256"]] for row in rows)),
            "by_clutter": {state: sum(row["condition"]["clutter"] == state for row in rows)
                           for state in sorted({row["condition"]["clutter"] for row in rows})}}
    return {"schema": FIT_SCHEMA, "index": "I-03", "splits_sha256": splits["sha256"],
            "rule": "a fit names training entries only; a threshold is frozen on validation negatives; a background is "
                    "fitted per clutter state where a chain keeps one",
            "sets": dict(sorted(listed.items()))}


def fit_scaler(samples):
    """Mean and scale per column over the valid values of training samples. Another group is refused."""
    if not samples:
        raise WindowError("a scaler needs a sample")
    for sample in samples:
        if sample.get("group") != FIT_GROUP:
            raise WindowError(f"a sample of the group {sample.get('group')} is declared as a fit input: scalers and "
                              "backgrounds are fitted on the training group alone")
    import numpy as np

    values = np.stack([np.abs(np.asarray(sample["values"], dtype=np.complex64)) for sample in samples])
    valid = np.stack([np.asarray(sample["valid"], dtype=bool) for sample in samples])
    count = np.maximum(valid.sum(axis=0), 1)
    mean = np.where(valid, values, 0.0).sum(axis=0) / count
    spread = np.sqrt(np.where(valid, (values - mean) ** 2, 0.0).sum(axis=0) / count)
    return {"mean": mean.astype(np.float32), "scale": np.where(spread > 0, spread, 1.0).astype(np.float32),
            "samples": len(samples), "group": FIT_GROUP}


# ---------------------------------------------------------------- the window index
def streams_of(manifest):
    """The streams of a set: a source and the slots of a period that it is observed on."""
    named = {}
    for slot, entry in manifest["trace_schedule"]["slots"].items():
        for source in entry["sources"]:
            named.setdefault(source, []).append(int(slot))
    return {source: sorted(slots) for source, slots in sorted(named.items())}


def cut(manifest, rows, opportunities_of, available=None):
    """Cut the windows of the given episodes of one set. Returns (windows, account).

    rows are the episodes of the groups that the run may read: the split is made before this
    call, and a window never holds opportunities of two episodes. opportunities_of(row) returns
    the opportunities of an episode as its manifest lists them. A window is `periods` consecutive
    TDD periods of one stream, and it is complete when every slot of the stream is present in
    each of them. available, a set of (episode, opportunity), names what a replay delivered:
    without it every stored opportunity counts.
    """
    spec, streams = manifest["config"]["windows"], streams_of(manifest)
    windows, account = [], {"complete": 0, "incomplete": 0, "periods_outside_a_window": 0}
    for row in rows:
        if row["group"] not in GROUPS:
            raise WindowError(f"episode {row['episode_id']} names no group of a set")
        listed = opportunities_of(row)
        for source, slots in streams.items():
            by_period = {}
            for item in listed:
                if item["slot"] % len(manifest["trace_schedule"]["cell_pattern"]) in slots:
                    by_period.setdefault(item["period"], []).append(item)
            last = max(by_period, default=-1)
            starts = range(0, last + 2 - spec["periods"], spec["stride_periods"])
            covered = {period for start in starts for period in range(start, start + spec["periods"])}
            account["periods_outside_a_window"] += len(set(by_period) - covered) * len(CASES)
            for start in starts:
                members = [item for period in range(start, start + spec["periods"])
                           for item in sorted(by_period.get(period, []), key=lambda item: item["index"])]
                complete = len(members) == spec["periods"] * len(slots) and (
                    available is None or all((row["episode_id"], item["index"]) in available for item in members))
                for case, present in CASES.items():
                    if not complete:
                        account["incomplete"] += 1
                        continue
                    account["complete"] += 1
                    identity = f"{manifest['set_id']}:{row['episode_id']}:{case}:{source}:{start}"
                    windows.append({
                        "schema": WINDOW_SCHEMA, "window": "wn-" + hashlib.sha256(identity.encode("ascii")).hexdigest()[:12],
                        "set": manifest["set_id"], "cell": manifest["cell"], "kind": manifest["kind"], "source": source,
                        "group": row["group"], "trajectory": row["trajectory"], "episode": row["episode_id"],
                        "pair_key": row["pair_key"], "case": case, "target_present": present,
                        "realization": row["realizations"][case], "condition": row["condition"],
                        "first_period": start, "periods": spec["periods"],
                        "opportunities": [item["index"] for item in members],
                        "slots": [item["slot"] for item in members],
                        "first_slot_start_tc": members[0]["slot_start_tc"],
                        "last_slot_start_tc": members[-1]["slot_start_tc"], "complete": True})
    windows.sort(key=lambda item: (item["set"], item["episode"], item["case"], item["source"], item["first_period"]))
    return windows, account


def index_lines(windows):
    """The bytes of window_index.jsonl: one canonical line per window, in a fixed order."""
    return b"".join(canonical(item) + b"\n" for item in windows)


def negatives(windows, group="validation"):
    """Eligible target-absent windows of a group, by set and source: what rule 2 counts."""
    counted = {}
    for item in windows:
        if item["group"] == group and not item["target_present"] and item["complete"]:
            counted[(item["set"], item["source"])] = counted.get((item["set"], item["source"]), 0) + 1
    return counted


# ---------------------------------------------------------------- causal features of one observation
def features(stream, index, length, support):
    """The causal features of observation `index` of one stream of one episode, as arrays and as bytes.

    stream is the list of observations in order. An observation is None where none arrived, or a
    mapping with time_tc and values, a mapping of (symbol, subcarrier) to a complex value. Only
    these two fields are read, of the observations index - length + 1 to index: a later
    observation and a truth field cannot change a byte. A pilot of the support that an
    observation does not hold has a false validity bit and the value zero, a stored zero a true
    bit. The age of an observation is the time from it to the current one, in seconds.
    """
    if type(index) is not int or not 0 <= index < len(stream) or type(length) is not int or length < 1:
        raise WindowError("a feature request names an observation of the stream and a history of one or more")
    if stream[index] is None:
        raise WindowError("the current observation did not arrive: there is nothing to decide on")
    support = [tuple(element) for element in support]
    if len(set(support)) != len(support) or not support:
        raise WindowError("the pilot support of a feature request lists every element once")
    import numpy as np

    values = np.zeros((length, len(support)), dtype="<c8")
    valid = np.zeros((length, len(support)), dtype=np.uint8)
    age = np.zeros(length, dtype="<f4")
    present = np.zeros(length, dtype=np.uint8)
    now = stream[index]["time_tc"]
    for place, position in enumerate(range(index - length + 1, index + 1)):
        item = stream[position] if position >= 0 else None
        if item is None:
            continue
        if item["time_tc"] > now:
            raise WindowError("the stream is not in time order")
        present[place] = 1
        age[place] = (now - item["time_tc"]) / TC_PER_SECOND
        held = item["values"]
        for column, element in enumerate(support):
            if element in held:
                values[place, column] = held[element]
                valid[place, column] = 1
    return {"schema": FEATURE_SCHEMA, "values": values, "valid": valid, "age_s": age, "present": present,
            "bytes": values.tobytes() + valid.tobytes() + age.tobytes() + present.tobytes()}


# ---------------------------------------------------------------- the join of the stages
def join(stages, denominator, runtime=False):
    """Join the stages of each opportunity by episode, grant and time on the pilot support they share.

    stages maps a stage to its rows: episode, grant, time_tc and support, a list of (symbol,
    subcarrier), with optionally inputs, the hashes of the H, X and W that produced the row.
    denominator lists the keys (episode, grant, time_tc) that the set holds for the groups read:
    the coverage of a stage is counted against it. A runtime join refuses O0. Rows of one key
    whose input hashes differ are refused, and so are two rows of one stage with one key and a
    row whose key the set does not hold. An opportunity that a stage did not produce is an
    exclusion with its stage, and is in no joined row.
    """
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        raise WindowError(f"{unknown[0]!r} is no stage: " + ", ".join(STAGES))
    if runtime and TRUTH_STAGE in stages:
        raise WindowError(f"{TRUTH_STAGE} is the stored channel: the evaluator and offline oracle rows read it, and a "
                          "runtime join does not")
    wanted = [tuple(key) for key in denominator]
    if len(set(wanted)) != len(wanted):
        raise WindowError("the denominator of a join lists every opportunity once")
    known, held = set(wanted), {}
    for stage, rows in stages.items():
        held[stage] = {}
        for row in rows:
            key = (row["episode"], row["grant"], row["time_tc"])
            if key not in known:
                raise WindowError(f"a row of {stage} names the opportunity {key}, which the set does not hold for the "
                                  "groups read")
            if key in held[stage]:
                raise WindowError(f"two rows of {stage} name the opportunity {key}: rows of two scene pairs never merge")
            held[stage][key] = row
    joined, exclusions = [], []
    for key in wanted:
        missing = [stage for stage in stages if key not in held[stage]]
        if missing:
            exclusions += [{"episode": key[0], "grant": key[1], "time_tc": key[2], "stage": stage,
                            "reason": "the stage produced no row for this opportunity"} for stage in missing]
            continue
        rows = {stage: held[stage][key] for stage in stages}
        inputs = [row["inputs"] for row in rows.values() if row.get("inputs") is not None]
        if any(item != inputs[0] for item in inputs[1:]):
            raise WindowError(f"the rows of the opportunity {key} were produced from different H, X or W: a paired row "
                              "shares its inputs")
        common = None
        for row in rows.values():
            support = {tuple(element) for element in row["support"]}
            common = support if common is None else common & support
        common = sorted(common or ())
        joined.append({"episode": key[0], "grant": key[1], "time_tc": key[2], "stages": sorted(rows),
                       "support": [list(element) for element in common], "support_elements": len(common),
                       "support_sha256": sha256_of([list(element) for element in common]),
                       "dropped_elements": {stage: len(rows[stage]["support"]) - len(common) for stage in sorted(rows)}})
    total = len(wanted)
    return {"schema": JOIN_SCHEMA, "rows": joined, "joined": len(joined), "of": total,
            "coverage": {stage: {"present": len(held[stage]), "of": total,
                                 "fraction": len(held[stage]) / total if total else None} for stage in stages},
            "exclusions": exclusions}


def coverage(denominator, produced):
    """The coverage table of the stages: for each stage what it produced, over the denominator of the set."""
    total = len(denominator)
    return {stage: {"present": produced.get(stage, 0), "of": total,
                    "fraction": produced.get(stage, 0) / total if total else None} for stage in STAGES}


def o0_reference(entry_directory, case, opportunity, pilots):
    """O0 of one opportunity: the stored channel of one case on the pilot elements, [rx port, pilot].

    The file is the array of the episode contract, read in place. Evaluator only.
    """
    import numpy as np

    stored = np.load(Path(entry_directory) / f"{case}_h.npy", mmap_mode="r", allow_pickle=False)
    symbols = [element[0] for element in pilots]
    subcarriers = [element[1] for element in pilots]
    return np.asarray(stored[opportunity, :, 0][:, symbols, subcarriers])


def support_of(grant):
    """The pilot support of a grant, as the join takes it."""
    return [list(element) for element in grant.pilot_index]
