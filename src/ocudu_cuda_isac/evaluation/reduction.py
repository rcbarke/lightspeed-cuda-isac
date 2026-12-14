"""The reduction of protocol W: outcomes, intervals, findings, the ledger of the manuscript and the claim map
(workshop step I-17, selector study_metrics).

A lean pass of Sprints 9.2, 9.3 and 9.5 for the endpoints of protocol W. The plan is
docs/dev/DEVELOPMENT_INFOCOM_WS.md and the requirement is docs/interfaces/WS_MANUSCRIPT.md.
scripts/ws_reduce.py reads the records of the collection and calls this module, which holds
what is decided without a file, a process or a clock:

  outcomes            every eligible window is counted once. A target-present window is a
                      timely and correct positive, or it is late, dropped, wrong, abstained or
                      missing, and all of them stay in the denominator. A target-absent window
                      alerts, is a valid negative or is missing. A deadline is inclusive.
  rows                the decisions of one frozen artifact on one arm and group at its frozen
                      threshold, the area under its curve, and the same row by noise level and
                      by clutter state. A score equal to its threshold is no alert.
  intervals           the resampling of the frozen protocol: over episodes, with its seed, its
                      count and its confidence. Two rows that share their episodes are resampled
                      on the same draws, so that their difference is a paired one.
  ws-manuscript/v1    the ledger: every statement of the draft with an identifier, a kind, the
                      value that the draft states and its rounding. It is written before a count
                      on a held-out entry is formed, and a verdict is never written into it.
  verdicts            confirmed, corrected, rebased, qualified, kept, withdrawn, closed or open:
                      one for every entry, in a record of its own beside the ledger.
  ws-findings/v1      the comparisons of the frozen protocol and no others, each with its
                      effect, its interval, its decision and its denominators.
  figure/v1           the record of one recipe: what it read by hash, what it wrote by hash.
  ws-claims/v1        the claim map: an entry of the ledger is an entry of the map.

Nothing here starts a process, reads a clock or opens a record of the campaign. It adds no rule
to the study: every rule that it applies is one of the frozen protocol or of its lists.
Standard library only. ASCII only.
"""

import math
import random
import re

from . import campaign as cp

INDEX = "I-17"
SELECTOR = "study_metrics"
LEDGER_SCHEMA = "ws-manuscript/v1"
VERDICTS_SCHEMA = "ws-manuscript-verdicts/v1"
METRICS_SCHEMA = "ws-metrics/v1"
FINDINGS_SCHEMA = "ws-findings/v1"
OUTCOME_SCHEMA = "ws-outcome/v1"
PLAN_SCHEMA = "ws-figure-plan/v1"
FIGURE_SCHEMA = "figure/v1"
PUBLISHED_SCHEMA = "ws-published/v1"
PUBLICATION_SCHEMA = "ws-publication/v1"
NOTES_SCHEMA = "ws-manuscript-notes/v1"
REBUILD_SCHEMA = "ws-evidence/v1"
BINDING_SCHEMA = "ws-manuscript-binding/v1"
MANUSCRIPT_DIR = "experiments/infocom_ws/manuscript"
LEDGER_FILE, VERDICTS_FILE, METRICS_FILE, FINDINGS_FILE = "ledger.json", "verdicts.json", "metrics.json", "findings.json"
PLAN_FILE, PUBLISHED_FILE, PUBLICATION_FILE, REBUILD_FILE = "figure_plan.json", "published.json", "publication.json", \
    "rebuild.json"
BINDING_FILE, FIGURES_FILE = "binding.json", "figures.json"
OUTCOMES_FILE = "outcomes.jsonl"
# What a row of the ledger is, by where its value comes from (rule 2 of the requirement).
KINDS = ("held-out", "timed", "acceptance", "constant", "published", "derived", "text")
# What the reduction says of an entry when it ends (rule 3 of the requirement).
VERDICTS = ("confirmed", "corrected", "rebased", "qualified", "kept", "withdrawn", "closed", "open")
# The open items of the draft that stay the owner's: an entry of them may end open.
OWNERS = ("TD2", "TD3", "TD8")
# The two widths of a figure of the paper, in inches: one column and both.
WIDTHS_IN = (3.5, 7.16)
# The budget of the figure plan, by the owner's word of 2026-12-13: that of the manuscript.
FIGURES, TABLES = 2, 5
# What a recipe may open: the outputs of the reduction and the records beside them, and nothing else.
RECIPE_INPUTS = (METRICS_FILE, FINDINGS_FILE, LEDGER_FILE, VERDICTS_FILE, PLAN_FILE, PUBLISHED_FILE)
LFS_HEAD = "version https://git-lfs.github.com/spec/"
NUMBER_FORMS = ("count", "us", "ms", "percent", "points", "ratio", "db", "auc", "value", "text")
ENTRY_FIELDS = ("id", "section", "title", "kind", "states", "read_from", "reader", "numbers")
ENTRY_OPTIONAL = ("families", "units", "claim", "note", "open_item", "accepted", "label", "cells")
NUMBER_FIELDS = ("key", "draft", "form", "rounding")
NUMBER_OPTIONAL = ("of", "unit", "note", "where", "bound")
IDENTIFIER = re.compile(r"^[A-Z][A-Z0-9]*$")
KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
# The list of what the paper does not claim, as the card of the step holds it on 2026-12-14.
NOT_CLAIMED = (
    "a simulated result is not an over-the-air result",
    "a functional row carries no latency",
    "the decisions beside the scheduled gNB are load_only",
    "a source of I-09 reports accuracy alone",
    "one chain is native, so no two sensing methods are ranked under shared execution",
    "the levels are declared and not calibrated, and a derived level ranks nothing",
    "a published figure of another system is recorded beside a measured one and is no target",
    "the scheduled gNB stands behind a dummy radio unit and its lower PHY does not execute",
    "the context of H3 was not measured under a RAN load",
    "the hand-off of an E3 interface was not measured here",
    "no statement that a learned chain needs a shorter window than a classical one: the two chains of this study read "
    "different information",
    "no statement that a learned chain detects better than signal processing, which F14 does not show",
    "the position of this study is not at the published accuracy",
    "the detection of a chain that reads a template does not hold in a room for which none was fitted",
    "no statement that the conditioning input helps under allocations the model was fitted on, which the validation "
    "rows do not show",
    "the reference row does not measure the conditioning input: it differs from the arms in what it was fitted on and in "
    "its model",
    "no arm of F12 has a latency on the native core, since none has an engine there",
    "a difference of F12 at demo_20mhz below the spread of a fit is no difference",
    "a fit of this study does not repeat from its seed on a GPU",
    "no row of the sharing families was measured on entries that a model had not seen: a timed unit replays the "
    "workload of its accepted driver",
    "a count on the executed estimate is not exact to the window: it differs from one replay to the next by a few "
    "windows of a row at a threshold",
    "the cause of a launch in which the device made no estimator is not known beyond the refused memory of a GPU "
    "context, and the cause of an executed estimate that does not repeat is not known",
    "no timed row of the Spark was measured on a quiet host",
    "no row of the collection was formed by more than one replay: the collection is one",
)


# A line of the list that the claim map holds and the notes for the manuscript leave out, by the owner's word of
# 2026-12-14: the text does not discuss the state of the Spark in its timed session.
NOT_CLAIMED_RECORD_ONLY = ("no timed row of the Spark was measured on a quiet host",)


class ReductionError(ValueError):
    """A record, a row, an entry or a recipe of the reduction is refused. The message says why."""


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


# ---------------------------------------------------------------- outcomes, counted once
PRESENT_OUTCOMES = ("timely_correct", "late", "dropped", "wrong_estimate", "abstained", "missing")
ABSENT_OUTCOMES = ("alert", "valid_negative", "missing")


def present_outcomes(outcomes):
    """The eligible target-present windows of a row by their outcome: one timely and correct positive is a success.

    A late positive, a drop, a wrong estimate, an abstention and a missing result are no
    success, and every one of them stays in the denominator.
    """
    made = {name: 0 for name in PRESENT_OUTCOMES}
    for outcome in outcomes:
        if outcome not in made:
            raise ReductionError(f"{outcome!r} is no outcome of a target-present window: " + ", ".join(PRESENT_OUTCOMES))
        made[outcome] += 1
    eligible = len(outcomes)
    return {"eligible": eligible, "by_outcome": made, "timely_success": made["timely_correct"],
            "timely_success_share": made["timely_correct"] / eligible if eligible else None}


def absent_outcomes(outcomes):
    """The eligible target-absent windows of a row: alerts per eligible opportunity, among the observed, and coverage."""
    made = {name: 0 for name in ABSENT_OUTCOMES}
    for outcome in outcomes:
        if outcome not in made:
            raise ReductionError(f"{outcome!r} is no outcome of a target-absent window: " + ", ".join(ABSENT_OUTCOMES))
        made[outcome] += 1
    eligible, observed = len(outcomes), made["alert"] + made["valid_negative"]
    return {"eligible": eligible, "observed": observed, "by_outcome": made, "alerts": made["alert"],
            "alerts_per_eligible": made["alert"] / eligible if eligible else None,
            "alerts_per_observed": made["alert"] / observed if observed else None,
            "missing_coverage": made["missing"] / eligible if eligible else None}


def meets_deadline(release_us, allowance_us, completion_us):
    """Does a job meet its deadline? The deadline is inclusive, and a job that did not finish misses."""
    if not _number(release_us) or not _number(allowance_us) or allowance_us < 0:
        raise ReductionError("a deadline is stated from a release and an allowance that are numbers")
    return completion_us is not None and _number(completion_us) and completion_us <= release_us + allowance_us


def within_level(distribution, level_us):
    """What a distribution with its tails says of one level: is its 99th percentile inside it, and its longest sample?

    distribution holds p99_us and longest_us (or max_us) with its samples. Nothing is graded:
    a share of 0.99 or more lies inside the level where the 99th percentile does, and every
    sample where the longest does.
    """
    tail = distribution.get("p99_us")
    longest = distribution.get("longest_us", distribution.get("max_us"))
    return {"level_us": level_us, "p99_within": None if tail is None else tail <= level_us,
            "every_sample_within": None if longest is None else longest <= level_us}


def share_within(samples_us, level_us):
    """The share of some samples that lie inside a level, inclusive, with its counts."""
    inside = sum(1 for value in samples_us if value <= level_us)
    return {"level_us": level_us, "samples": len(samples_us), "within": inside,
            "share": inside / len(samples_us) if samples_us else None}


# ---------------------------------------------------------------- one row of sensing quality
def area_under_curve(scores, labels):
    """The area under the curve of a row: the share of pairs of a present and an absent window that are ordered.

    A tie counts a half. A window without a score is left out, and the count of the windows
    that entered is returned beside the area: (area or None, present, absent).
    """
    known = sorted((value, label) for value, label in zip(scores, labels) if value is not None)
    present = sum(1 for _, label in known if label == 1)
    absent = len(known) - present
    if not present or not absent:
        return None, present, absent
    rank_sum, index = 0.0, 0
    while index < len(known):
        end = index
        while end + 1 < len(known) and known[end + 1][0] == known[index][0]:
            end += 1
        middle = (index + end) / 2.0 + 1.0
        rank_sum += middle * sum(1 for position in range(index, end + 1) if known[position][1] == 1)
        index = end + 1
    return (rank_sum - present * (present + 1) / 2.0) / (present * absent), present, absent


def episode_tallies(scores, labels, pairs, threshold):
    """The decisions of a row by episode: {episode: [detected, target-present, alerts, target-absent]}."""
    if not (len(scores) == len(labels) == len(pairs)):
        raise ReductionError("a row holds one label and one episode for every score")
    made = {}
    for value, label, pair in zip(scores, labels, pairs):
        tally = made.setdefault(pair, [0, 0, 0, 0])
        tally[1 if label == 1 else 3] += 1
        if value is not None and value > threshold:
            tally[0 if label == 1 else 2] += 1
    return made


def by_condition(scores, labels, pairs, conditions, threshold):
    """The decisions of a row by noise level and by clutter state: [detected, present, alerts, absent] for each.

    conditions maps an episode to {"snr_db", "clutter"}. An episode that it does not hold is
    counted under unknown, and is no fault of the row.
    """
    made = {"snr_db": {}, "clutter": {}}
    for value, label, pair in zip(scores, labels, pairs):
        condition = (conditions or {}).get(pair) or {"snr_db": "unknown", "clutter": "unknown"}
        for name in ("snr_db", "clutter"):
            tally = made[name].setdefault(str(condition.get(name)), [0, 0, 0, 0])
            tally[1 if label == 1 else 3] += 1
            if value is not None and value > threshold:
                tally[0 if label == 1 else 2] += 1
    return {name: dict(sorted(found.items())) for name, found in made.items()}


def row_metrics(scores, labels, pairs, threshold, allowed=1, conditions=None):
    """Everything that is said of one row at one threshold, but its interval."""
    found = cp.decisions_of(scores, labels, threshold, allowed)
    area, _, _ = area_under_curve(scores, labels)
    return {"threshold": threshold, "windows": found["windows"], "target_present": found["target_present"],
            "target_absent": found["target_absent"], "detected": found["detected"], "alerts": found["false_alarms"],
            "without_a_score": found["without_a_score"], "ties": found["ties"], "reported_by": found["reported_by"],
            "area_under_curve": area, "episodes": len(set(pairs)),
            "by_condition": by_condition(scores, labels, pairs, conditions, threshold) if conditions is not None else None}


# ---------------------------------------------------------------- the resampling of the protocol
_DRAWS = {}


def draws(episodes, count, seed):
    """The resamples of a list of episodes, by index: count lists of len(episodes) indices, from one seed.

    The draws depend on the number of episodes, on the count and on the seed alone, so two rows
    over the same episodes are resampled on the same draws, and a reduction that is run twice
    forms the same intervals.
    """
    key = (episodes, count, seed)
    if key not in _DRAWS:
        if len(_DRAWS) > 8:
            _DRAWS.clear()
        source = random.Random(seed * 1000003 + episodes)
        _DRAWS[key] = [[source.randrange(episodes) for _ in range(episodes)] for _ in range(count)]
    return _DRAWS[key]


def _interval(values, confidence):
    ordered = sorted(values)
    if not ordered:
        return None
    low = (1.0 - confidence) / 2.0
    first = max(0, int(math.floor(low * len(ordered))))
    last = min(len(ordered) - 1, int(math.ceil((1.0 - low) * len(ordered))) - 1)
    return [ordered[first], ordered[last]]


def _columns(tallies, names, top, bottom):
    return [tallies[name][top] for name in names], [tallies[name][bottom] for name in names]


def _share(columns, picks):
    tops, bottoms = columns
    over = sum(bottoms[index] for index in picks)
    return None if not over else sum(tops[index] for index in picks) / over


def share_interval(tallies, sampling, what="detected"):
    """The interval of a share of one row, resampled over its episodes: [low, high], or None where it has none.

    what is detected, the share of the target-present windows that alert, or alerts, the share
    of the target-absent ones. sampling is the resampling of the protocol: seed, count and
    confidence.
    """
    top, bottom = (0, 1) if what == "detected" else (2, 3)
    names = sorted(tallies)
    if not names:
        return None
    columns = _columns(tallies, names, top, bottom)
    found = [_share(columns, picks) for picks in draws(len(names), sampling["count"], sampling["seed"])]
    return _interval([value for value in found if value is not None], sampling["confidence"])


def paired_difference(first, second, sampling, what="detected"):
    """The difference of a share between two rows that share their episodes, first minus second, with its interval.

    Both rows are resampled on the same draws of the episodes that both hold. Episodes that
    one row holds alone are counted and left out.
    """
    top, bottom = (0, 1) if what == "detected" else (2, 3)
    names = sorted(set(first) & set(second))
    alone = len(set(first) ^ set(second))
    if not names:
        return {"difference": None, "interval": None, "episodes": 0, "held_by_one_row": alone, "paired": True}
    whole = range(len(names))
    mine, theirs = _columns(first, names, top, bottom), _columns(second, names, top, bottom)
    one, two = _share(mine, whole), _share(theirs, whole)
    found = []
    for picks in draws(len(names), sampling["count"], sampling["seed"]):
        left, right = _share(mine, picks), _share(theirs, picks)
        if left is not None and right is not None:
            found.append(left - right)
    return {"difference": None if one is None or two is None else one - two,
            "interval": _interval(found, sampling["confidence"]), "episodes": len(names), "held_by_one_row": alone,
            "paired": True, "shares": [one, two]}


def unpaired_difference(first, second, sampling, what="detected"):
    """The difference of a share between two rows of two sets, each resampled over its own episodes. It is descriptive."""
    top, bottom = (0, 1) if what == "detected" else (2, 3)
    one_names, two_names = sorted(first), sorted(second)
    if not one_names or not two_names:
        return {"difference": None, "interval": None, "episodes": [len(one_names), len(two_names)], "paired": False}
    mine, theirs = _columns(first, one_names, top, bottom), _columns(second, two_names, top, bottom)
    one, two = _share(mine, range(len(one_names))), _share(theirs, range(len(two_names)))
    found = []
    for left_picks, right_picks in zip(draws(len(one_names), sampling["count"], sampling["seed"]),
                                       draws(len(two_names), sampling["count"], sampling["seed"] + 1)):
        left, right = _share(mine, left_picks), _share(theirs, right_picks)
        if left is not None and right is not None:
            found.append(left - right)
    return {"difference": None if one is None or two is None else one - two,
            "interval": _interval(found, sampling["confidence"]), "episodes": [len(one_names), len(two_names)],
            "paired": False, "shares": [one, two]}


def decision_of(interval):
    """The decision rule of the protocol on one interval: a difference is claimed where it excludes zero."""
    if interval is None:
        return "no interval"
    return "difference" if interval[0] > 0 or interval[1] < 0 else "none"


def middle(values):
    """The median of some values by the lower middle, so that it is a value that was measured. None of none."""
    ordered = sorted(value for value in values if value is not None)
    return None if not ordered else ordered[(len(ordered) - 1) // 2]


def spread_of_values(values):
    """The least, the median and the most of some values, with their count."""
    known = [value for value in values if value is not None]
    return {"count": len(known), "least": min(known) if known else None, "median": middle(known),
            "most": max(known) if known else None}


# ---------------------------------------------------------------- the ledger of the manuscript
def check_ledger(ledger):
    """The ledger: every entry with its kind and every number with the value of the draft and its rounding.

    Returns the counts. A verdict in an entry is refused: the ledger is written before a count
    on a held-out entry is formed, and what the reduction says of it is a record of its own.
    """
    if not isinstance(ledger, dict) or ledger.get("schema") != LEDGER_SCHEMA or ledger.get("index") != INDEX:
        raise ReductionError(f"the ledger is a {LEDGER_SCHEMA} object of {INDEX}")
    for name in ("draft", "written", "entries", "open_items"):
        if name not in ledger:
            raise ReductionError(f"the ledger names no {name}")
    seen, keys, numbers = set(), set(), 0
    for entry in ledger["entries"]:
        missing = [name for name in ENTRY_FIELDS if name not in entry]
        unknown = [name for name in entry if name not in ENTRY_FIELDS + ENTRY_OPTIONAL]
        where = f"the entry {entry.get('id')!r} of the ledger"
        if missing or unknown:
            raise ReductionError(f"{where} lacks {missing} or holds {unknown}"
                                 + (": a verdict is no field of the ledger" if "verdict" in unknown else ""))
        if not isinstance(entry["id"], str) or not IDENTIFIER.match(entry["id"]) or entry["id"] in seen:
            raise ReductionError(f"{where} has an identifier of its own, of capitals and digits")
        seen.add(entry["id"])
        kinds = entry["kind"]
        if not isinstance(kinds, list) or not kinds or any(kind not in KINDS for kind in kinds):
            raise ReductionError(f"{where} names its kinds, of " + ", ".join(KINDS))
        if not _text(entry["states"]) or not _text(entry["read_from"]) or not _text(entry["reader"]):
            raise ReductionError(f"{where} says what the draft states, where it is read from and by which reader")
        for number in entry["numbers"]:
            lacks = [name for name in NUMBER_FIELDS if name not in number]
            odd = [name for name in number if name not in NUMBER_FIELDS + NUMBER_OPTIONAL]
            if lacks or odd:
                raise ReductionError(f"a number of {where} lacks {lacks} or holds {odd}")
            if not isinstance(number["key"], str) or not KEY.match(number["key"]) or number["key"] in keys \
                    or not number["key"].startswith(entry["id"] + "."):
                raise ReductionError(f"the number {number['key']!r} of {where} has a key of its own that begins with "
                                     "the identifier of its entry")
            keys.add(number["key"])
            if number["form"] not in NUMBER_FORMS:
                raise ReductionError(f"the number {number['key']} is a " + ", ".join(NUMBER_FORMS))
            draft = number["draft"]
            parts = draft if isinstance(draft, list) else [draft]
            if number["form"] == "text":
                if not _text(draft):
                    raise ReductionError(f"the number {number['key']} states a text of the draft")
            elif not parts or len(parts) > 2 or any(not _number(part) for part in parts) or not _number(number["rounding"]) \
                    or number["rounding"] < 0:
                raise ReductionError(f"the number {number['key']} holds the value of the draft, one value or the two ends "
                                     "of a range, with a rounding that is not negative")
            numbers += 1
    items = ledger["open_items"]
    if not isinstance(items, list) or any(not _text(item.get("id")) or not _text(item.get("draft"))
                                          or not _text(item.get("closed_by")) for item in items):
        raise ReductionError("an open item of the ledger names itself, what the draft says and what closes it")
    return {"entries": len(seen), "numbers": numbers, "open_items": len(items),
            "by_kind": {kind: sum(kind in entry["kind"] for entry in ledger["entries"]) for kind in KINDS}}


def draft_part(ledger):
    """What of the ledger is the draft: every entry with its numbers. Its hash names the registration."""
    return [{"id": entry["id"], "numbers": [[number["key"], number["draft"], number["rounding"]]
                                            for number in entry["numbers"]]} for entry in ledger["entries"]]


def compare(draft, measured, rounding):
    """Does a measured value give the value of the draft within its rounding? A range is compared at both ends.

    Returns None where nothing was measured. A range of the draft is met by a measured range,
    [least, most], and by one measured value that lies inside it.
    """
    if measured is None:
        return None
    if isinstance(draft, str):
        return str(measured) == draft
    slack = rounding + 1e-9
    if isinstance(draft, list) and len(draft) == 2:
        if isinstance(measured, list) and len(measured) == 2:
            return all(part is not None and abs(part - wanted) <= slack for part, wanted in zip(measured, draft))
        return _number(measured) and draft[0] - slack <= measured <= draft[1] + slack
    wanted = draft[0] if isinstance(draft, list) else draft
    if isinstance(measured, list):
        return len(measured) == 1 and measured[0] is not None and abs(measured[0] - wanted) <= slack
    return _number(measured) and abs(measured - wanted) <= slack


def number_verdict(kind, number, found):
    """What the reduction says of one number of the ledger: (verdict, what it gives).

    found is what the reader of the entry formed for the key of the number, or None: its
    value, on held-out entries where the kind is held-out, the same quantity like for like
    with the draft under validation, and a reason where nothing was formed.
    """
    if found is None or (found.get("value") is None and found.get("validation") is None and not found.get("verdict")):
        return None, (found or {}).get("reason") or "no record gave this number"
    if found.get("verdict") in VERDICTS:
        return found["verdict"], found.get("reason")
    if "held-out" in kind and found.get("rebased", True):
        like = compare(number["draft"], found.get("validation"), number["rounding"])
        said = "no validation row stands beside it" if like is None else \
            "the validation row of the collection gives the value of the draft" if like else \
            "the validation row of the collection gives another value than the draft"
        return "rebased", said
    if number.get("bound") == "upper" and _number(found.get("value")):
        same = found["value"] <= number["draft"] + number["rounding"] + 1e-9
    else:
        same = compare(number["draft"], found.get("value"), number["rounding"])
    if same is None:
        return None, found.get("reason") or "no record gave this number"
    if "acceptance" in kind and not found.get("measured_again"):
        return "kept", "the record of the build acceptance gives the value of the draft" if same else \
            "the record of the build acceptance gives another value than the draft"
    return ("confirmed" if same else "corrected"), None


def entry_verdict(entry, verdicts, stated=None):
    """One verdict for an entry from those of its numbers, or the one that its reader stated for it."""
    if stated in VERDICTS:
        return stated
    found = [verdict for verdict in verdicts if verdict is not None]
    if not found:
        return None
    for name in ("withdrawn", "corrected", "qualified", "rebased", "kept", "confirmed", "closed", "open"):
        if name in found:
            return name
    return None


def check_verdicts(ledger, record):
    """Every entry of the ledger ends with one verdict, and none without a record or a reason. Returns the counts."""
    if not isinstance(record, dict) or record.get("schema") != VERDICTS_SCHEMA:
        raise ReductionError(f"the verdicts are a {VERDICTS_SCHEMA} object")
    held = {item["id"]: item for item in record.get("entries") or []}
    counts, problems = {name: 0 for name in VERDICTS}, []
    for entry in ledger["entries"]:
        item = held.get(entry["id"])
        if item is None or item.get("verdict") not in VERDICTS:
            problems.append(f"{entry['id']} has no verdict")
            continue
        if item["verdict"] == "open" and entry.get("open_item") not in OWNERS:
            problems.append(f"{entry['id']} is open, and it is no open item that stays the owner's")
        if not item.get("inputs") and not _text(item.get("reason")):
            problems.append(f"{entry['id']} names no record and gives no reason")
        counts[item["verdict"]] += 1
    extra = sorted(set(held) - {entry["id"] for entry in ledger["entries"]})
    if extra:
        problems.append(f"the verdicts name {extra[0]}, which is no entry of the ledger")
    return {"counts": counts, "problems": problems}


# ---------------------------------------------------------------- numbers of the text against the tables
def text_problems(text_numbers, table_numbers):
    """The numbers of the text that differ from the regenerated table by more than their declared rounding.

    text_numbers is [{"key", "value", "rounding", "table_key"}] and table_numbers {key: value}.
    """
    problems = []
    for number in text_numbers:
        held = table_numbers.get(number["table_key"])
        if held is None:
            problems.append(f"{number['key']} names {number['table_key']}, which the regenerated table does not hold")
        elif not compare(number["value"], held, number["rounding"]):
            problems.append(f"{number['key']} states {number['value']} and the regenerated table holds {held}, beyond "
                            f"the rounding {number['rounding']:g}")
    return problems


# ---------------------------------------------------------------- recipes
def check_width(width_in):
    """A figure of the paper is one column wide or two. Any other width is refused."""
    if not _number(width_in) or not any(abs(float(width_in) - allowed) < 1e-9 for allowed in WIDTHS_IN):
        raise ReductionError(f"a figure is {WIDTHS_IN[0]} or {WIDTHS_IN[1]} inches wide, and {width_in!r} is neither")
    return float(width_in)


def recipe_input(path):
    """May a recipe open this file? Only an output of the reduction: a raw log is refused."""
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1]
    if name not in RECIPE_INPUTS:
        raise ReductionError(f"a recipe reads the reduction and nothing else, and {path} is no output of it: "
                             + ", ".join(RECIPE_INPUTS))
    return path


def check_plan(plan):
    """The figure plan: exactly the figures and the tables of the manuscript, each with its finding and its claim."""
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA:
        raise ReductionError(f"the figure plan is a {PLAN_SCHEMA} object")
    approval = plan.get("approval") or {}
    if not _text(approval.get("by")) or not _text(approval.get("decided")) or not _text(approval.get("basis")):
        raise ReductionError("the figure plan is approved before anything is drawn: by whom, on which day and on what")
    items = plan.get("items") or []
    figures = [item for item in items if item.get("kind") == "figure"]
    tables = [item for item in items if item.get("kind") == "table"]
    if len(figures) != FIGURES or len(tables) != TABLES or len(items) != FIGURES + TABLES:
        raise ReductionError(f"the figure plan holds {FIGURES} figures and {TABLES} tables, the budget of the manuscript: "
                             f"it holds {len(figures)} and {len(tables)}")
    seen = set()
    for item in items:
        for name in ("id", "title", "shows", "claims", "entries", "recipe", "drawn"):
            if name not in item:
                raise ReductionError(f"the item {item.get('id')!r} of the figure plan names no {name}")
        if item["id"] in seen:
            raise ReductionError(f"the figure plan holds {item['id']} twice")
        seen.add(item["id"])
        if item["kind"] == "figure" and item["drawn"]:
            check_width(item.get("width_in"))
    return {"figures": len(figures), "tables": len(tables),
            "drawn": sum(1 for item in items if item["drawn"]), "approved_by": approval["by"]}


PUBLISHED_FIELDS = ("id", "published", "where", "source", "read", "found", "measured", "differs")
DAY = re.compile(r"^20\d\d-[01]\d-[0-3]\d$")


def check_published(record, ledger=None):
    """The published figures: each with its source, the day on which it was read there and what the reading found.

    A published figure is no target and enters no finding. An entry of the ledger of the kind
    published is confirmed by a figure of this record that names it and by nothing else.
    """
    if not isinstance(record, dict) or record.get("schema") != PUBLISHED_SCHEMA:
        raise ReductionError(f"the record of the published figures is a {PUBLISHED_SCHEMA} object")
    figures = record.get("figures")
    if not isinstance(figures, list) or not figures:
        raise ReductionError("the record of the published figures holds its figures as a list")
    seen, named = set(), set()
    for item in figures:
        if not isinstance(item, dict):
            raise ReductionError("a published figure is an object")
        for name in PUBLISHED_FIELDS:
            if not _text(item.get(name)):
                raise ReductionError(f"the published figure {item.get('id')!r} names no {name}")
        if item["id"] in seen:
            raise ReductionError(f"the record of the published figures holds {item['id']} twice")
        seen.add(item["id"])
        if not DAY.match(item["read"]):
            raise ReductionError(f"the published figure {item['id']} was read on a day, written 2026-12-14: "
                                 f"{item['read']!r}")
        if item.get("verdict", "confirmed") not in ("confirmed", "qualified", "corrected"):
            raise ReductionError(f"the reading of {item['id']} confirmed, qualified or corrected what the draft states")
        named |= set(item.get("entries") or [])
    if ledger is not None:
        known = {entry["id"] for entry in ledger["entries"]}
        if named - known:
            raise ReductionError("the record of the published figures names entries that the ledger does not hold: "
                                 + ", ".join(sorted(named - known)))
    return {"figures": len(figures), "entries": sorted(named), "read": sorted({item["read"] for item in figures})}


PUBLICATION_FIELDS = ("address", "version", "date", "licence", "dataset_index_sha256", "manifest")


def check_publication(record, index_sha256):
    """What the owner wrote behind the upload of the dataset: its address, and the index that it was packed from.

    The footnote of the manuscript on the dataset is bound to this record. Its hash of the
    index is that of the index of the tree, or the footnote names another dataset than the
    reduction read.
    """
    if not isinstance(record, dict) or record.get("schema") != PUBLICATION_SCHEMA:
        raise ReductionError(f"the record of the publication is a {PUBLICATION_SCHEMA} object")
    for name in PUBLICATION_FIELDS:
        if not record.get(name):
            raise ReductionError(f"the record of the publication names no {name}")
    if not str(record["address"]).startswith("https://"):
        raise ReductionError(f"the address of the dataset is an https address: {record['address']!r}")
    if not DAY.match(str(record["date"])):
        raise ReductionError(f"the dataset was published on a day, written 2026-12-14: {record['date']!r}")
    if not isinstance(record["manifest"], (list, dict)):
        raise ReductionError("the record of the publication holds every line of MANIFEST.sha256")
    if record["dataset_index_sha256"] != index_sha256:
        raise ReductionError(f"the published dataset was packed from the index {str(record['dataset_index_sha256'])[:16]}, "
                             f"and the tree holds the index {str(index_sha256)[:16]}")
    return {"address": record["address"], "version": str(record["version"]), "date": record["date"],
            "licence": record["licence"], "files": len(record["manifest"])}


def figure_record(item, inputs, outputs, utc, commit, deterministic=True):
    """The record figure/v1 of one recipe: what it read and what it wrote, each by hash."""
    return {"schema": FIGURE_SCHEMA, "index": INDEX, "id": item["id"], "kind": item["kind"], "title": item["title"],
            "recipe": item["recipe"], "shows": item["shows"], "claims": list(item["claims"]),
            "entries": list(item["entries"]), "width_in": item.get("width_in"), "inputs": dict(sorted(inputs.items())),
            "outputs": dict(sorted(outputs.items())), "deterministic": deterministic, "utc": utc, "commit": commit}


# ---------------------------------------------------------------- how a value is printed
def shown_count(value):
    """A count with its thousands, as the draft prints it: 1,152."""
    return f"{int(value):,}"


FORM_PLACES = {"auc": 4, "percent": 2, "points": 2, "ratio": 3, "us": 1, "ms": 3, "db": 2}


def places_of(rounding):
    """The decimal places that a rounding of half a unit of the last digit stands for, or None where it names none.

    The ledger holds the rounding of every number of the draft: 0.05 for a value that the draft
    prints with one decimal, 0.0005 for three. A count and an exact value have none.
    """
    if not _number(rounding) or rounding < 1e-8:
        return None
    return max(0, int(round(-math.log10(2.0 * rounding))))


def shown(value, form="value", places=None):
    """A value as the tables of the draft print it, by its form. A range with a negative end is joined by a word,
    since two dashes before a minus sign print as one long dash without it."""
    if value is None:
        return "--"
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and value[0] == value[1]:
            return shown(value[0], form, places)
        negative = any(_number(part) and part < 0 for part in value)
        return (" to " if negative else "--").join(shown(part, form, places) for part in value)
    if isinstance(value, str):
        return value
    if form == "count":
        return shown_count(round(value))
    if places is None:
        places = FORM_PLACES.get(form)
    return f"{value:g}" if places is None else f"{value:.{places}f}"


def shown_draft(number):
    """A number of the ledger as the draft prints it: at the decimal places that its rounding stands for."""
    if number["form"] in ("count", "text"):
        return shown(number["draft"], number["form"])
    return shown(number["draft"], number["form"], places_of(number["rounding"]))


def shown_measured(value, form, rounding=None):
    """A value that a record gives, for the text: at the places of its form, and at those of the draft where it
    prints more. A value without a unit keeps four significant digits where it is no whole number."""
    if form in ("count", "text") or value is None:
        return shown(value, form)
    if form == "value":
        def plain(part):
            return f"{part:.4g}" if isinstance(part, float) and part != int(part) else shown(part, form)
        if isinstance(value, (list, tuple)):
            return shown([plain(part) for part in value], "text") if value[0] != value[-1] else plain(value[0])
        return plain(value)
    return shown(value, form, max(FORM_PLACES.get(form, 0), places_of(rounding) or 0))


def tex_escape(text):
    """A text as LaTeX takes it in a cell of a table."""
    made = str(text)
    for old, new in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$")):
        made = made.replace(old, new)
    return made


def macro_lines(numbers):
    """Every number as a macro named by its key: \\ws{T1.20.o0.o2}. Returns the lines of numbers.tex.

    A key holds digits and points, which the name of a LaTeX macro may not, so each value is
    defined under a name of \\csname and read by one command with the key as its argument.
    """
    lines = ["% Every number of the ledger of the manuscript, by its key: \\ws{KEY}.",
             "% Written by scripts/ws_reduce.py from the reduction. A key that the reduction did not form is not defined.",
             "\\makeatletter",
             "\\newcommand{\\ws}[1]{\\@ifundefined{ws@#1}{\\textbf{??#1??}}{\\csname ws@#1\\endcsname}}"]
    for key in sorted(numbers):
        lines.append("\\expandafter\\def\\csname ws@" + key + "\\endcsname{" + tex_escape(numbers[key]) + "}")
    lines.append("\\makeatother")
    return lines


def is_lfs_pointer(first_line):
    """Is this the first line of a pointer of Git LFS, in place of the file it names?"""
    return str(first_line).startswith(LFS_HEAD)


# ---------------------------------------------------------------- the claim map
def claim_id(identifier):
    """The name of an entry of the ledger in the claim map."""
    return "ms." + identifier.lower()


def claim_entries(ledger, verdicts, bound, families):
    """The entries of the claim map that the ledger gives: one for every entry of it, bound to its inputs.

    bound maps an identifier to {"runs": [...], "inputs": {file: sha256}}, and families a
    family to its claim. An entry that names no family supports the claim E, the validation of
    the environment, where it is a build acceptance, and the claim of its first kind otherwise.
    """
    held = {item["id"]: item for item in verdicts["entries"]}
    made = []
    for entry in ledger["entries"]:
        found = bound.get(entry["id"]) or {}
        named = [families[name] for name in entry.get("families") or [] if name in families]
        claim = entry.get("claim") or (named[0] if named else "E")
        kind = "table" if entry["id"].startswith("T") and entry["id"][1:2].isdigit() else \
            "figure" if entry["id"].startswith("G") else "number"
        verdict = (held.get(entry["id"]) or {}).get("verdict")
        made.append({"id": claim_id(entry["id"]), "kind": kind, "claim": claim, "cells": list(entry.get("cells") or []),
                     "state": "bound" if found.get("runs") and found.get("inputs") else "declared",
                     "runs": list(found.get("runs") or []),
                     "inputs_sha256": dict(sorted(found["inputs"].items())) if found.get("runs") and found.get("inputs")
                     else None,
                     "source": f"scripts/ws_reduce.py, the reader {entry['reader']} of the entry {entry['id']}",
                     "label": entry.get("label"), "note": f"verdict: {verdict}" if verdict else "no verdict"})
    return made
