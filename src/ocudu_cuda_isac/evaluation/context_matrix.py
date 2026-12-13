"""The receiver's context: allocation patterns, the rows of family F12 and their checker (implementation index I-14, selector causal_encoders).

A lean pass of Sprints 6.5, 6.4 and 6.7 for hypothesis H3: whether a sensing method that is told
what the receiver did can use it. A scheduler changes the allocation from slot to slot and
leaves slots without a grant, and a sensing method meets the result as a mask, a set of time
stamps and a receiver state. This module holds everything of the step that is decided without
hardware and without an array:

  ranges     a block range of a cell by its name: full, the whole carrier, which is the grant of
             the research sets; inner, a region of Sprint 5.1; low and high, the two halves; and
             narrow, twelve blocks in the middle
  patterns   allocation-pattern/v1: for every opportunity of an episode a block range or no
             grant, the name of the pattern and whether it is held out. Four patterns are seen,
             and training and validation entries hold them. Four are held out, and no training
             and no validation entry holds one: the loader refuses it with its name
  counts     the eligible windows of a pattern and a group with their denominators. They follow
             from the pattern and the split of a set: no entry is opened for them
  rows       context-row/v1: one arm of the axis conditioning, none or mask_time_state, on the
             executed stage at one cell, under one pattern or under the seen patterns together,
             with the three seeds of the study. One row of each scope carries the label
             reference: the cuSense-like CNN of I-06 as it was fitted, on the same windows. It
             is an arm of no pair
  pairs      a pair of F12 varies the conditioning and nothing else. The checker refuses a pair
             whose arms differ in seed, budget, history or split, a row under its floor
             (rule 14) and the reference row as an arm

Nothing here starts a process, reads a clock or imports NumPy. Standard library only. ASCII only.
"""

import hashlib
import re

from . import domain_matrix as dm
from . import stage_controls as sc
from . import workshop as ws
from .domain_matrix import DomainError

STUDY_SCHEMA = "ws-context-study/v1"
PATTERN_SCHEMA = "allocation-pattern/v1"
MATRIX_SCHEMA = "context-matrix/v1"
ROW_SCHEMA = "context-row/v1"
REGISTRY_SCHEMA = dm.REGISTRY_SCHEMA
INDEX, SELECTOR, FAMILY, SOURCE_INDEX, CONTROLS_INDEX = "I-14", "causal_encoders", "F12", dm.INDEX, sc.INDEX
AXIS = "conditioning"
ENTRIES = ("none", "mask_time_state")
CONTROL_ENTRY = "none"
MODEL, REFERENCE_MODEL = "gru", "cusense_cnn"
CHAIN, REFERENCE_CHAIN = "causal_encoder", "cusense_like"
STAGE, SUPPORT = dm.EXECUTED_STAGE, dm.DEPLOYED_SUPPORT
REFERENCE_ARM = dm.arm_name(STAGE, SUPPORT)
REFERENCE_LABEL = "reference"
ROLES = (FAMILY, REFERENCE_LABEL)
RANGES = ("full", "inner", "low", "high", "narrow")
SET_RANGE = "full"                      # the grant of the research sets
SEEN = ("full", "inner", "full_inner", "full_skip2")
HELD_OUT = ("low_high", "narrow", "inner_skip1", "random")
PATTERNS = SEEN + HELD_OUT
SEEN_SCOPE = "seen"                     # the seen patterns together: the windows a threshold is frozen on
RULES = ("every", "in_turn", "skip", "draw")
FIXTURE_GROUP = "fixture"               # the reference pair of I-02, which no model reads
BLOCK_SUBCARRIERS = 12
BLOCK_PILOTS = 6                        # DM-RS configuration type 1, one CDM group: every second subcarrier
CELL_SHORT = dm.CELL_SHORT
SCOPES = (SEEN_SCOPE,) + PATTERNS
ROW_FIELDS = ("schema", "id", "role", "cell", "set", "group", "stage", "support", "chain", "model", "conditioning",
              "patterns", "history", "inputs", "budget", "operating_point", "producer", "predictor", "seeds", "summary",
              "floor", "cells", "runs", "labels")
ROW_OPTIONAL = ("note", "stream")
HEX = dm.HEX
NAME = re.compile(r"^[a-z0-9][a-z0-9_]*$")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _count(value):
    return isinstance(value, int) and not isinstance(value, bool)


# ---------------------------------------------------------------- ranges
def check_range(item, blocks, where):
    """One block range of a cell: {"first_block", "blocks"} inside the carrier."""
    if not isinstance(item, dict) or set(item) != {"first_block", "blocks"} or not _count(item["first_block"]) \
            or not _count(item["blocks"]) or item["first_block"] < 0 or item["blocks"] < 1 \
            or item["first_block"] + item["blocks"] > blocks:
        raise DomainError(f"{where} names its first block and its count of blocks, inside the {blocks} blocks of its cell")
    return item


def check_ranges(ranges, blocks, cell):
    """The named ranges of one cell, stated in blocks. Returns them.

    full is the whole carrier. low and high are the two halves: they share no block and cover the
    carrier together. narrow is twelve blocks in the middle.
    """
    if not isinstance(ranges, dict) or set(ranges) != set(RANGES):
        raise DomainError(f"ranges.{cell} names the ranges " + ", ".join(RANGES) + " and no other")
    for name, item in ranges.items():
        check_range(item, blocks, f"the range {name} at {cell}")
    full, low, high, narrow = (ranges[name] for name in ("full", "low", "high", "narrow"))
    if (full["first_block"], full["blocks"]) != (0, blocks):
        raise DomainError(f"the range full at {cell} is the whole carrier of {blocks} blocks: the grant of the sets")
    if low["first_block"] != 0 or high["first_block"] != low["blocks"] or low["blocks"] + high["blocks"] != blocks \
            or abs(low["blocks"] - high["blocks"]) > 1:
        raise DomainError(f"the ranges low and high at {cell} are the two halves of the carrier: they share no block "
                          "and cover it together")
    if narrow["blocks"] != 12 or narrow["first_block"] != (blocks - 12) // 2:
        raise DomainError(f"the range narrow at {cell} is twelve blocks in the middle of the carrier")
    return ranges


def default_ranges(blocks, inner):
    """The ranges of a cell of some blocks, with the region inner as Sprint 5.1 states it there."""
    low = blocks // 2
    return {"full": {"first_block": 0, "blocks": blocks}, "inner": dict(inner),
            "low": {"first_block": 0, "blocks": low}, "high": {"first_block": low, "blocks": blocks - low},
            "narrow": {"first_block": (blocks - 12) // 2, "blocks": 12}}


def placement(item):
    """Where a block range lies on the subcarrier axis of its cell, and the pilots it holds on the comb of a DM-RS symbol."""
    return {"first_block": item["first_block"], "blocks": item["blocks"],
            "first_subcarrier": BLOCK_SUBCARRIERS * item["first_block"],
            "subcarriers": BLOCK_SUBCARRIERS * item["blocks"], "pilots_per_dmrs_symbol": BLOCK_PILOTS * item["blocks"]}


# ---------------------------------------------------------------- patterns
def check_rule(rule, where):
    """The rule of one pattern: which range each opportunity of an episode is given, or none."""
    if not isinstance(rule, dict) or rule.get("kind") not in RULES:
        raise DomainError(f"{where} states its rule: one of " + ", ".join(RULES))
    kind = rule["kind"]
    if kind == "every":
        good = set(rule) == {"kind", "range"} and rule["range"] in RANGES
    elif kind == "in_turn":
        good = set(rule) == {"kind", "ranges"} and isinstance(rule["ranges"], list) and len(rule["ranges"]) >= 2 \
            and all(name in RANGES for name in rule["ranges"]) and len(set(rule["ranges"])) == len(rule["ranges"])
    elif kind == "skip":
        good = set(rule) == {"kind", "range", "burst_slot"} and rule["range"] in RANGES and _count(rule["burst_slot"]) \
            and rule["burst_slot"] >= 0
    else:
        choices = rule.get("choices")
        good = set(rule) == {"kind", "choices", "seed"} and isinstance(choices, list) and len(choices) >= 2 \
            and all(name is None or name in RANGES for name in choices) and len(set(choices)) == len(choices) \
            and _count(rule["seed"]) and rule["seed"] >= 0
    if not good:
        raise DomainError(f"{where}: the rule {kind} names " + {
            "every": "one range", "in_turn": "two or more different ranges, given to the opportunities in turn",
            "skip": "one range and the slot of every burst that is not granted, counted from zero",
            "draw": "its choices, a range or null for no grant, each once, and its seed"}[kind])
    return rule


def draw(seed, name, index, count):
    """The seeded draw of one opportunity: a whole number below count, from the SHA-256 of seed, pattern and index.

    A draw depends on nothing but its three names, so that a pattern is the same record on every
    host and under every release of Python.
    """
    text = f"allocation-pattern/v1:{seed}:{name}:{index}".encode("ascii")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big") % count


def realize(name, rule, periods, burst_slots):
    """The range of every opportunity of an episode under one rule, in the order of the episode: a name or None.

    An episode holds periods bursts of burst_slots uplink slots, and its opportunities count
    upward through them. in_turn counts the opportunities of the episode, so that two ranges
    alternate across the bursts as well as inside one.
    """
    check_rule(rule, f"the pattern {name}")
    if not _count(periods) or not _count(burst_slots) or periods < 1 or burst_slots < 1:
        raise DomainError("an episode holds one period or more of one uplink slot or more")
    if rule["kind"] == "skip" and rule["burst_slot"] >= burst_slots:
        raise DomainError(f"the pattern {name} leaves out the slot {rule['burst_slot']} of a burst of {burst_slots} slots")
    made = []
    for index in range(periods * burst_slots):
        slot = index % burst_slots
        if rule["kind"] == "every":
            made.append(rule["range"])
        elif rule["kind"] == "in_turn":
            made.append(rule["ranges"][index % len(rule["ranges"])])
        elif rule["kind"] == "skip":
            made.append(None if slot == rule["burst_slot"] else rule["range"])
        else:
            made.append(rule["choices"][draw(rule["seed"], name, index, len(rule["choices"]))])
    return made


def pattern_record(name, declared, ranges, periods, burst_slots):
    """The allocation-pattern/v1 record of one declared pattern: a range or no grant for every opportunity of an episode.

    declared is the entry of the study, {"held_out", "rule", "states"}, and ranges the ranges of
    every cell. The record states the ranges it uses in blocks for each cell, so that it is read
    without the study.
    """
    if name not in PATTERNS or not isinstance(declared, dict) or set(declared) != {"held_out", "rule", "states"} \
            or declared["held_out"] is not (name in HELD_OUT) or not _text(declared["states"]):
        raise DomainError(f"the pattern {name!r} is one of " + ", ".join(PATTERNS) + ", states what it does in words, and "
                          "is held out where it is one of " + ", ".join(HELD_OUT))
    given = realize(name, declared["rule"], periods, burst_slots)
    used = sorted({value for value in given if value is not None}, key=RANGES.index)
    opportunities = [{"index": index, "period": index // burst_slots, "burst_slot": index % burst_slots, "range": value}
                     for index, value in enumerate(given)]
    eligible = sum(any(given[period * burst_slots + slot] is not None for slot in range(burst_slots))
                   for period in range(periods))
    record = {"schema": PATTERN_SCHEMA, "pattern": name, "held_out": bool(declared["held_out"]),
              "states": declared["states"], "rule": declared["rule"], "periods": periods, "burst_slots": burst_slots,
              "opportunities": opportunities,
              "ranges": {cell: {value: dict(ranges[cell][value]) for value in used} for cell in CELL_SHORT},
              "counts": {"opportunities": len(given), "granted": sum(value is not None for value in given),
                         "not_granted": sum(value is None for value in given), "windows": periods,
                         "eligible_windows": eligible,
                         "by_range": {value: given.count(value) for value in used}}}
    record["sha256"] = dm.sha256_of(record)
    return check_pattern(record)


def check_pattern(record):
    """One allocation-pattern/v1 record: it is what its rule realizes, and it has the hash it names. Returns it."""
    needed = ("schema", "pattern", "held_out", "states", "rule", "periods", "burst_slots", "opportunities", "ranges",
              "counts", "sha256")
    if not isinstance(record, dict) or record.get("schema") != PATTERN_SCHEMA or set(record) != set(needed):
        raise DomainError(f"the record is no {PATTERN_SCHEMA} object")
    name = record["pattern"]
    if name not in PATTERNS or record["held_out"] is not (name in HELD_OUT):
        raise DomainError(f"the pattern {name!r} is no pattern of this step, or its record says another thing of being "
                          "held out than its name: " + ", ".join(HELD_OUT) + " are held out")
    if record["sha256"] != dm.sha256_of({key: value for key, value in record.items() if key != "sha256"}):
        raise DomainError(f"the pattern {name} does not have the hash it names: a changed pattern is another record")
    given = realize(name, record["rule"], record["periods"], record["burst_slots"])
    listed = record["opportunities"]
    if [item.get("range") for item in listed] != given or any(
            (item.get("index"), item.get("period"), item.get("burst_slot"))
            != (index, index // record["burst_slots"], index % record["burst_slots"]) for index, item in enumerate(listed)):
        raise DomainError(f"the opportunities of the pattern {name} are not those that its rule gives")
    used = {value for value in given if value is not None}
    for cell, found in record["ranges"].items():
        if cell not in CELL_SHORT or set(found) != used:
            raise DomainError(f"the pattern {name} states the ranges it uses, and no other, in blocks for each cell")
        for value, item in found.items():
            check_range(item, item["first_block"] + item["blocks"], f"the range {value} of the pattern {name} at {cell}")
    return record


def allocation_of(record, cell, index):
    """What one opportunity of an episode is given under a pattern at a cell: its placement, or None for no grant."""
    try:
        name = record["opportunities"][index]["range"]
    except (IndexError, TypeError):
        raise DomainError(f"the pattern {record.get('pattern')} holds no opportunity {index}: an episode of its set holds "
                          f"{len(record.get('opportunities') or [])}") from None
    if name is None:
        return None
    if cell not in record["ranges"]:
        raise DomainError(f"the pattern {record['pattern']} states no range for the cell {cell}")
    return dict(placement(record["ranges"][cell][name]), range=name)


def check_use(record, group, protocol=None, named_sha256=None):
    """May entries of this group be replayed under this pattern? Raises DomainError where they may not.

    A pattern that is held out is in no training and no validation entry, and the refusal names
    it. The fixture, the reference pair of I-02, is read by no model and may be replayed under
    any pattern. An entry of held_out is read under the frozen protocol alone, and one of reserve
    by no run of version 1 (rule 1).
    """
    name = record["pattern"]
    if group == FIXTURE_GROUP:
        return
    if group not in ws.GROUPS:
        raise DomainError(f"{group!r} is no group of a set: " + ", ".join(ws.GROUPS) + f", or {FIXTURE_GROUP}")
    if record["held_out"] and group in ws.OPEN_GROUPS:
        raise DomainError(f"the pattern {name} is held out: no training and no validation entry holds it, and a "
                          f"{group} entry was named under it. The seen patterns are " + ", ".join(SEEN))
    if group not in ws.OPEN_GROUPS:
        try:
            ws.check_read(group, protocol or {}, named_sha256)
        except ws.WorkshopError as error:
            raise DomainError(f"an entry of {group} under the pattern {name}: {error}") from None


def eligible_counts(record, pairs):
    """The windows of one group under one pattern, with their denominators: what a run of that group can decide on.

    pairs is the count of matched pairs of the group. A window is one TDD period of one member
    of a pair. It is eligible where the pattern grants one slot or more of its burst: a period
    without a grant holds no record, and nothing decides on it. Both members of a pair hold one
    allocation, so half of every count is target-present.
    """
    if not _count(pairs) or pairs < 0:
        raise DomainError("a group holds a whole number of matched pairs")
    counts = record["counts"]
    return {"pairs": pairs, "members": 2 * pairs,
            "windows": {"of": 2 * pairs * counts["windows"], "eligible": 2 * pairs * counts["eligible_windows"],
                        "without_a_grant": 2 * pairs * (counts["windows"] - counts["eligible_windows"])},
            "target_present": {"of": pairs * counts["windows"], "eligible": pairs * counts["eligible_windows"]},
            "target_absent": {"of": pairs * counts["windows"], "eligible": pairs * counts["eligible_windows"]},
            "records": {"of": 2 * pairs * counts["opportunities"], "granted": 2 * pairs * counts["granted"]}}


def window_slots(record, period):
    """The burst slots of one period that a pattern grants, in order."""
    slots = record["burst_slots"]
    return [slot for slot in range(slots) if record["opportunities"][period * slots + slot]["range"] is not None]


# ---------------------------------------------------------------- the declared study
def check_study(study):
    """The declared configuration of the step, experiments/infocom_ws/allocation/context.json. Returns it."""
    needed = ("schema", "index", "selector", "families", "job_of", "controls_of", "cells", "ranges", "patterns", "episode",
              "stage", "support", "history", "model", "conditioning", "seeds", "seed_of_record", "spread", "budget",
              "operating_point", "floor", "reference", "score", "export", "replay", "probe", "readings")
    if not isinstance(study, dict) or study.get("schema") != STUDY_SCHEMA or study.get("index") != INDEX:
        raise DomainError(f"the study is no {STUDY_SCHEMA} object of {INDEX}")
    missing = [name for name in needed if name not in study]
    if missing or set(study) - set(needed) - {"note"}:
        raise DomainError("the study " + (f"lacks the field {missing[0]}" if missing else "holds a field it does not define"))
    if study["selector"] != SELECTOR or study["families"] != [FAMILY]:
        raise DomainError(f"the study is of the selector {SELECTOR} and of the family {FAMILY}")
    job = study["job_of"]
    if not isinstance(job, dict) or set(job) != {"index", "study", "study_sha256", "plan_sha256_16", "run", "host"} \
            or job["index"] != SOURCE_INDEX or not HEX.match(str(job["study_sha256"])) \
            or not re.fullmatch(r"[0-9a-f]{16}", str(job["plan_sha256_16"])) or not _text(job["study"]):
        raise DomainError(f"job_of names the accepted job of {SOURCE_INDEX}, whose reference entry is the row reference: "
                          "its study with its hash, the first 16 digits of the hash of its plan, the run that accepted "
                          "it and its host")
    half = study["controls_of"]
    if not isinstance(half, dict) or set(half) != {"index", "plan_sha256_16", "run", "statistic", "arm"} \
            or half["index"] != CONTROLS_INDEX or not re.fullmatch(r"[0-9a-f]{16}", str(half["plan_sha256_16"])) \
            or half["statistic"] not in sc.STATISTICS or half["arm"] != REFERENCE_ARM:
        raise DomainError(f"controls_of names the accepted job of {CONTROLS_INDEX} by the first 16 digits of the hash of "
                          f"its plan, the statistic whose row says what the background alone detects, and the arm "
                          f"{REFERENCE_ARM}")
    cells = study["cells"]
    if not isinstance(cells, dict) or set(cells) != set(CELL_SHORT):
        raise DomainError("the study names both cells: " + ", ".join(CELL_SHORT))
    for name, entry in cells.items():
        if not isinstance(entry, dict) or set(entry) != {"set", "config", "blocks"} or not _text(entry["set"]) \
                or not _count(entry["blocks"]):
            raise DomainError(f"cells.{name} names its set, the configuration of that set and its count of blocks")
    if not isinstance(study["ranges"], dict) or set(study["ranges"]) != set(cells):
        raise DomainError("the study states the ranges in blocks for each cell")
    for name, entry in cells.items():
        check_ranges(study["ranges"][name], entry["blocks"], name)
    episode = study["episode"]
    if not isinstance(episode, dict) or set(episode) != {"periods", "burst_slots"} \
            or any(not _count(value) or value < 1 for value in episode.values()):
        raise DomainError("the study states the periods and the uplink slots of a burst that an episode of its sets holds")
    patterns = study["patterns"]
    if not isinstance(patterns, dict) or set(patterns) != set(PATTERNS):
        raise DomainError("the study declares the patterns " + ", ".join(PATTERNS) + " and no other")
    for name, declared in patterns.items():
        pattern_record(name, declared, study["ranges"], episode["periods"], episode["burst_slots"])
    if study["stage"] != STAGE or study["support"] != SUPPORT:
        raise DomainError(f"the arms read the stage {STAGE} as the receiver exports it, on the support {SUPPORT}")
    model, conditioning = study["model"], study["conditioning"]
    if not isinstance(model, dict) or model.get("entry") != MODEL or model.get("heads") != ["presence"]:
        raise DomainError(f"the one model of this step is the entry {MODEL} on the head presence")
    if not isinstance(conditioning, dict) or conditioning.get("entries") != list(ENTRIES) \
            or conditioning.get("control") != CONTROL_ENTRY:
        raise DomainError("the axis conditioning has the entries " + " and ".join(ENTRIES) + f", and {CONTROL_ENTRY} is "
                          "the control")
    seeds = study["seeds"]
    if not isinstance(seeds, list) or len(seeds) != 3 or len(set(seeds)) != 3 \
            or any(type(seed) is not int or not 0 <= seed < 2 ** 31 for seed in seeds) or study["seed_of_record"] not in seeds:
        raise DomainError("the study declares the three seeds of I-06, and its seed of record is one of them")
    spread = study["spread"]
    if not isinstance(spread, dict) or set(spread) != {"arm", "seed"} or spread["arm"] not in ENTRIES \
            or spread["seed"] != seeds[0]:
        raise DomainError("spread names the arm that is fitted a second time, on the first seed of the study (rule 15)")
    point = study["operating_point"]
    if not isinstance(point, dict) or point.get("target") != ws.FALSE_ALARM_TARGET \
            or point.get("expected_alerts") != ws.EXPECTED_ALERTS or point.get("group") != dm.THRESHOLD_GROUP:
        raise DomainError(f"the operating point of the study is rule 2: the target {ws.FALSE_ALARM_TARGET} with "
                          f"{ws.EXPECTED_ALERTS} expected alerts on {dm.THRESHOLD_GROUP} negatives")
    floor = study["floor"]
    if not isinstance(floor, dict) or set(floor) != {"value", "on", "rule"} or type(floor["value"]) not in (int, float) \
            or not 0.5 < floor["value"] < 1 or floor["rule"] != 14:
        raise DomainError("the study declares the floor of rule 14: an area under the curve on the validation windows of "
                          "the seen patterns")
    reference = study["reference"]
    if not isinstance(reference, dict) or set(reference) != {"chain", "arm", "label"} \
            or (reference["chain"], reference["arm"], reference["label"]) != (REFERENCE_CHAIN, REFERENCE_ARM,
                                                                              REFERENCE_LABEL):
        raise DomainError(f"reference names the chain {REFERENCE_CHAIN} on the arm {REFERENCE_ARM} under the label "
                          f"{REFERENCE_LABEL}")
    for name in ("history", "budget", "score", "export", "replay"):
        if not isinstance(study[name], dict) or not study[name]:
            raise DomainError(f"the study declares {name} as an object")
    probe = study["probe"]
    if not isinstance(probe, dict) or set(probe) != {"entries", "entries_per_run", "epochs", "min_per_class", "rates"} \
            or set(probe["entries"]) != set(ws.OPEN_GROUPS) \
            or any(type(value) is not int or value < 1 for value in probe["entries"].values()):
        raise DomainError("the quick check of the study names the entries it takes of each open group, the entries of "
                          "a run, its epochs, the least count per class and the rates it measures")
    size = probe["entries_per_run"]
    if type(size) is not int or size < 1 or probe["entries"]["training"] <= size or not probe["entries"]["training"] % size \
            or type(probe["epochs"]) is not int or probe["epochs"] < 8 or not isinstance(probe["rates"], dict) \
            or set(probe["rates"]) != {"runs", "fit"} or any(not _text(value) for value in probe["rates"].values()):
        raise DomainError("a quick check that gives a cost holds runs of two sizes and a fit of eight epochs or more, "
                          "and says so before it runs: the training entries it takes are more than one run and no whole "
                          "number of runs, and rates names how the rate of a run and of a fit is measured (rule 23 of "
                          "the testing page)")
    if not isinstance(study["readings"], list) or any(not _text(item) for item in study["readings"]):
        raise DomainError("the study lists the readings of its card that the owner confirms, as text")
    return study


def patterns_of(study):
    """Every allocation-pattern/v1 record that a study declares, by name: the seen ones first, then the held-out ones."""
    episode = study["episode"]
    return {name: pattern_record(name, study["patterns"][name], study["ranges"], episode["periods"],
                                 episode["burst_slots"]) for name in PATTERNS}


# ---------------------------------------------------------------- rows
def row_id(short, arm, scope):
    """The identifier of a row: f12-<cell>-<arm>-<scope>. arm is an entry of the axis conditioning or reference."""
    if arm not in ENTRIES + (REFERENCE_LABEL,) or scope not in SCOPES:
        raise DomainError(f"a row is an arm of {', '.join(ENTRIES)} or the row {REFERENCE_LABEL}, under one of "
                          + ", ".join(SCOPES))
    return f"f12-{short}-{arm}-{scope}"


def cell_ids(cell, arm, scope):
    """The planned cells of the cell list that one row of a build realizes on validation entries.

    The planned cells of F12 read held-out trajectories, under the held-out patterns and, as
    the control, under the seen ones. The row of a build under the seen patterns together is
    the build of the planned cell of its arm under those patterns. A row under one pattern
    states a part of it and realizes no cell of its own.
    """
    if cell not in CELL_SHORT:
        raise DomainError(f"the cell {cell!r} is not of this step")
    return [f"f12-{CELL_SHORT[cell]}-{arm}-seen"] if scope == SEEN_SCOPE else []


def planned_ids():
    """The identifiers of every planned cell of F12 in the cell list, both cells."""
    return [f"f12-{short}-{arm}-{scope}" for short in CELL_SHORT.values() for scope in ("held", "seen")
            for arm in ENTRIES + (REFERENCE_LABEL,)]


def area_of(row):
    """The area under the curve of a row: the least of its seeds, or None for a row without scores."""
    values = [item["detection"]["area_under_curve"] for item in row["seeds"]
              if isinstance(item.get("detection"), dict) and item["detection"].get("area_under_curve") is not None]
    return min(values) if values else None


def floor_record(row, floor):
    """The floor of rule 14 for one row: a condition of an arm under the seen patterns together, a figure elsewhere."""
    if row["role"] != FAMILY:
        return None
    area = area_of(row)
    kind = "arm_of_a_pair" if row["patterns"]["scope"] == SEEN_SCOPE else "reported"
    return {"kind": kind, "area_under_curve": area, "floor": floor["value"],
            "passes": area is not None and area >= floor["value"]}


def blocked_of(rows):
    """The rows under a floor that is a condition of them, with the rows of the same arm under one pattern.

    An arm under its floor on the seen patterns does not function, and it is an arm of no pair
    under any pattern (rule 14).
    """
    arms = {(row["cell"], row["conditioning"]): row for row in rows
            if row["role"] == FAMILY and (row.get("floor") or {}).get("kind") == "arm_of_a_pair"
            and not row["floor"]["passes"]}
    made = []
    for row in rows:
        failed = arms.get((row["cell"], row["conditioning"])) if row["role"] == FAMILY else None
        if failed is not None:
            area = failed["floor"]["area_under_curve"]
            made.append({"row": row["id"],
                         "reason": f"the arm {row['conditioning']} has an area under the curve of "
                                   f"{'unknown' if area is None else format(area, '.4f')} on the validation windows of the "
                                   f"seen patterns, under the declared floor of {failed['floor']['floor']:g}: the model "
                                   "does not function on this arm (rule 14)"})
    return made


def check_row(row):
    """One row of the context matrix. Raises DomainError with the row and the rule."""
    where = f"the row {row.get('id')!r}" if isinstance(row, dict) else "a row"
    if not isinstance(row, dict) or row.get("schema") != ROW_SCHEMA:
        raise DomainError(f"{where} is no {ROW_SCHEMA} object")
    missing = [name for name in ROW_FIELDS if name not in row]
    unknown = sorted(set(row) - set(ROW_FIELDS) - set(ROW_OPTIONAL))
    if missing or unknown:
        raise DomainError(f"{where} " + (f"lacks the field {missing[0]}" if missing else
                                         f"holds the field {unknown[0]}, which its record does not define"))
    if row["role"] not in ROLES or row["cell"] not in CELL_SHORT or (row["stage"], row["support"]) != (STAGE, SUPPORT):
        raise DomainError(f"{where} is a row of {FAMILY} or the row {REFERENCE_LABEL}, at a cell of the study, on the "
                          f"stage {STAGE} and the support {SUPPORT}")
    reference = row["role"] == REFERENCE_LABEL
    if reference:
        if (row["chain"], row["model"], row["conditioning"]) != (REFERENCE_CHAIN, REFERENCE_MODEL, None) \
                or REFERENCE_LABEL not in row["labels"]:
            raise DomainError(f"{where} is the row {REFERENCE_LABEL}: the chain {REFERENCE_CHAIN} with the model "
                              f"{REFERENCE_MODEL} as I-06 fitted it, which reads no conditioning input and carries "
                              "the label")
    elif (row["chain"], row["model"]) != (CHAIN, MODEL) or row["conditioning"] not in ENTRIES:
        raise DomainError(f"{where} is an arm of {FAMILY}: the model {MODEL} under one of " + ", ".join(ENTRIES))
    if row["group"] not in ws.OPEN_GROUPS:
        raise DomainError(f"{where} reads the group {row['group']!r}: a build acceptance reads training and validation "
                          "entries, and held_out is read under the frozen protocol alone (rule 1)")
    patterns = row["patterns"]
    if not isinstance(patterns, dict) or set(patterns) != {"scope", "names", "digests", "held_out"} \
            or patterns["scope"] not in SCOPES or not isinstance(patterns["names"], list) or not patterns["names"] \
            or set(patterns["digests"]) != set(patterns["names"]) \
            or any(not HEX.match(str(value)) for value in patterns["digests"].values()):
        raise DomainError(f"{where} names the patterns it was formed under, each with the hash of its record")
    held = [name for name in patterns["names"] if name in HELD_OUT]
    if held or patterns["held_out"] is not False or any(name not in SEEN for name in patterns["names"]):
        raise DomainError(f"{where} reads the group {row['group']} under the pattern {(held or patterns['names'])[0]}, "
                          "which is held out or no pattern of this step: no training and no validation entry holds a "
                          "held-out pattern")
    if patterns["scope"] == SEEN_SCOPE and patterns["names"] != list(SEEN) \
            or patterns["scope"] != SEEN_SCOPE and patterns["names"] != [patterns["scope"]]:
        raise DomainError(f"{where} names the scope {patterns['scope']} and other patterns than that scope holds")
    history = row["history"]
    if not isinstance(history, dict) or set(history) != {"entry", "spec_sha256", "slots", "least"} \
            or not HEX.match(str(history["spec_sha256"])) or not _count(history["slots"]) or history["slots"] < 1:
        raise DomainError(f"{where} names the history it reads: the window of the cuSense-like chain by the hash of its "
                          "specification, its slots and the least count of records that it decides on")
    inputs = row["inputs"]
    if not isinstance(inputs, dict) or set(inputs) != {"training", dm.THRESHOLD_GROUP} \
            or any(not HEX.match(str(value)) for value in inputs.values()):
        raise DomainError(f"{where} does not name the inputs of its fit and of its threshold by their hashes")
    if not isinstance(row["budget"], dict) or not HEX.match(str(row["budget"].get("sha256"))):
        raise DomainError(f"{where} names no budget by its hash")
    producer = row["producer"]
    if not isinstance(producer, dict) or not _text(producer.get("backend")) or not _text(producer.get("path")) \
            or not isinstance(producer.get("steps"), list) or not producer["steps"]:
        raise DomainError(f"{where} reads {STAGE} and does not name the backend that produced it, with its executed path "
                          "and its chain of steps: the estimate exists only where the receiver executed")
    dm.check_predictor(row["predictor"], where)
    point = row["operating_point"]
    if not isinstance(point, dict) or point.get("group") != dm.THRESHOLD_GROUP or not isinstance(point.get("target"), float):
        raise DomainError(f"{where} states no operating point on the {dm.THRESHOLD_GROUP} negatives of its arm")
    seeds = row["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise DomainError(f"{where} holds no seed")
    seen = set()
    for item in seeds:
        if item.get("seed") in seen:
            raise DomainError(f"{where} holds the seed {item.get('seed')} twice")
        seen.add(item.get("seed"))
        if not HEX.match(str(item.get("artifact_sha256"))):
            raise DomainError(f"{where} names an artifact without its hash")
        dm.check_threshold(item.get("threshold"), where)
    floor = row["floor"]
    if (floor is None) != reference or (floor is not None and floor.get("kind") not in sc.FLOOR_KINDS):
        raise DomainError(f"{where}: an arm of {FAMILY} states its floor, and the row {REFERENCE_LABEL} has none")
    if not isinstance(row["cells"], list) or not isinstance(row["runs"], list) or not row["runs"] \
            or not isinstance(row["labels"], list):
        raise DomainError(f"{where} names the cells of the cell list it realizes, the runs behind it and its labels")
    return row


# ---------------------------------------------------------------- pairs
def check_pair(first, second, blocked=()):
    """One pair of F12: the same model with the conditioning input on and off. Returns the key it varies.

    second is the control, the arm none. The two arms were fitted on the same seeds and the same
    budget, read the same history and the same split under the same patterns, and stand at one
    operating point. A row under its floor and the row reference are arms of no pair.
    """
    for row in (first, second):
        check_row(row)
        if row["role"] != FAMILY:
            raise DomainError(f"the row {row['id']} carries the label {REFERENCE_LABEL}: it states what a model that was "
                              "fitted on one allocation does when the scheduler changes it, and it is an arm of no pair")
        if row["id"] in blocked:
            raise DomainError(f"the row {row['id']} is under its floor and is a blocked row: a model that does not "
                              "function is an arm of no pair (rule 14)")
    names = f"the rows {first['id']} and {second['id']}"
    for name in ("cell", "set", "group", "stage", "support", "model"):
        if first[name] != second[name]:
            raise DomainError(f"{names} differ in {name}, {first[name]!r} and {second[name]!r}: a comparison changes one "
                              f"axis, and the family {FAMILY} varies {AXIS} (rule 4)")
    if first["patterns"] != second["patterns"]:
        raise DomainError(f"{names} were formed under different patterns, {first['patterns']['scope']} and "
                          f"{second['patterns']['scope']}: a pair of {FAMILY} shares its allocation")
    if sorted(item["seed"] for item in first["seeds"]) != sorted(item["seed"] for item in second["seeds"]):
        raise DomainError(f"{names} were fitted on different seeds: both arms of a pair have the same seeds")
    if first["budget"] != second["budget"]:
        raise DomainError(f"{names} were fitted on different budgets: both arms of a pair have one budget")
    if first["history"] != second["history"]:
        raise DomainError(f"{names} read different histories: both arms of a pair read the window of the cuSense-like "
                          "chain, record for record")
    if first["inputs"] != second["inputs"]:
        raise DomainError(f"{names} were not formed from the same split: both arms of a pair are fitted and thresholded "
                          "on the same entries")
    mine, theirs = dict(first["operating_point"]), dict(second["operating_point"])
    if mine != theirs:
        raise DomainError(f"{names} are at different operating points: an arm at another target is not ranked beside "
                          "the others (rule 2)")
    if second["conditioning"] != CONTROL_ENTRY or first["conditioning"] == CONTROL_ENTRY:
        raise DomainError(f"{names} are no pair of the family {FAMILY}: the control is the arm {CONTROL_ENTRY}, and the "
                          "other arm is given the conditioning input")
    return AXIS


def pairs_of(rows, blocked=()):
    """Every pair of F12 among the rows of one cell, checked: [(row, control, key)]. A blocked row is in none."""
    made, controls = [], {}
    for row in rows:
        if row["role"] == FAMILY and row["conditioning"] == CONTROL_ENTRY:
            controls[(row["cell"], row["patterns"]["scope"])] = row
    for row in sorted((row for row in rows if row["role"] == FAMILY and row["conditioning"] != CONTROL_ENTRY),
                      key=lambda row: SCOPES.index(row["patterns"]["scope"])):
        control = controls.get((row["cell"], row["patterns"]["scope"]))
        if control is not None and row["id"] not in blocked and control["id"] not in blocked:
            made.append((row["id"], control["id"], check_pair(row, control, blocked)))
    return made


def exceeds_spread(differences, spread):
    """Rule 15: is a difference between two rows larger than the spread of a fit in every seed?

    differences are the paired statistics of the seeds, {"difference", "excludes_zero"}, and
    spread the absolute paired difference of two fits of one seed on the same bytes. A value
    that is no number exceeds nothing.
    """
    values = [item.get("difference") for item in differences]
    if spread is None or any(value is None or value != value for value in values) or spread != spread or not values:
        return False
    return all(abs(value) > abs(spread) for value in values)


# ---------------------------------------------------------------- the matrix and its registry
def check_matrix(record):
    """The context matrix of a cell: every row, every pattern, the counts and every pair. Returns its counts."""
    if not isinstance(record, dict) or record.get("schema") != MATRIX_SCHEMA or not isinstance(record.get("rows"), list) \
            or not isinstance(record.get("patterns"), dict):
        raise DomainError(f"the record is no {MATRIX_SCHEMA} object with its patterns and its rows")
    patterns = record["patterns"]
    if set(patterns) != set(PATTERNS):
        raise DomainError("the matrix holds every pattern of the step and no other: " + ", ".join(PATTERNS))
    for name, item in patterns.items():
        check_pattern(item["record"])
        if item["record"]["pattern"] != name or item["sha256"] != item["record"]["sha256"]:
            raise DomainError(f"the matrix holds another record under the name {name} than the one its hash names")
        if not isinstance(item.get("eligible"), dict) or set(item["eligible"]) != set(ws.GROUPS):
            raise DomainError(f"the matrix states the eligible counts of the pattern {name} for every group, with their "
                              "denominators")
    rows = [check_row(row) for row in record["rows"]]
    if len({row["id"] for row in rows}) != len(rows):
        raise DomainError("a row is in the matrix twice")
    for row in rows:
        for name, value in row["patterns"]["digests"].items():
            if patterns[name]["sha256"] != value:
                raise DomainError(f"the row {row['id']} names another record of the pattern {name} than the matrix holds")
    blocked = [item["row"] for item in record.get("blocked") or []]
    pairs = pairs_of(rows, blocked)
    return {"rows": len(rows), "by_role": {role: sum(row["role"] == role for row in rows) for role in ROLES},
            "by_scope": {scope: sum(row["patterns"]["scope"] == scope for row in rows)
                         for scope in (SEEN_SCOPE,) + SEEN},
            "pairs": len(pairs), "blocked": len(blocked),
            "cells_realized": sorted({name for row in rows for name in row["cells"]})}


def check_registry(record):
    """model-registry/v1 of this step: both arms with their seeds, their thresholds and, where one exists, an engine."""
    counts = dm.check_registry(record)
    arms = {}
    for item in record["artifacts"]:
        where = f"the artifact {item.get('id')!r}"
        if item.get("chain") != CHAIN or item.get("model") != MODEL or item.get("conditioning") not in ENTRIES \
                or (item["trained_on"], item["support"]) != (STAGE, SUPPORT):
            raise DomainError(f"{where} is no arm of {FAMILY}: the model {MODEL} under an entry of {AXIS}, fitted on "
                              f"{STAGE}")
        if sorted(item.get("patterns") or []) != sorted(SEEN):
            raise DomainError(f"{where} was fitted under other patterns than the seen ones: no training and no "
                              "validation entry holds a held-out pattern")
        if item.get("role") not in ("arm", "spread"):
            raise DomainError(f"{where} is an arm of a pair or the second fit of one seed, which measures the spread")
        if item["role"] == "arm":
            arms.setdefault(item["conditioning"], set()).add(item["seed"])
    if set(arms) != set(ENTRIES) or len({frozenset(seeds) for seeds in arms.values()}) != 1:
        raise DomainError("the registry holds both arms on the same seeds")
    return dict(counts, by_arm={name: len(seeds) for name, seeds in sorted(arms.items())},
                spread=sum(item["role"] == "spread" for item in record["artifacts"]))


def check(action, *errors):
    """The message of a refusal, or None where the action is not refused. For a seeded fault."""
    try:
        action()
    except (errors or (DomainError, ws.WorkshopError)) as error:
        return str(error)
    return None
