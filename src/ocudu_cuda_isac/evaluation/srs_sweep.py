"""The interval sweep of the released SRS chain and the alerts at the target, and its checker (implementation index I-08.5).

A half step behind I-08, selector srs_sdk_baseline, a pass of Sprints 6.15 and 6.7. The pair of
I-08 is stated at one interval, 32 occasions, at which both chains are at their ceiling. This
step states the pair at further intervals, entries of 4, 8, 16 and 32 occasions as windows
without overlap inside a member, and says of every alert of the released chain whether it lies
at the target. It launches no receiver and traces no set: it reads what the jobs of I-07 and
I-08 kept. What this module holds is what stands between those jobs and a row of the sweep:

  ws-srs-sweep/v1          the declared study of the step: the job of I-08 that it reads, the
                           entries, the common target, the corrections that the results
                           document of the pin names, the rule of the place of the target and
                           of an alert at it, and the quick job
  sweep-entry/v1           the released chain at one entry: the flags of at_point at that
                           interval, the two searches of cfar.pfa with the two values they
                           froze, or the message with which the SDK's own command refused the
                           entry; frozen and hashed before a target-present window is read
  sweep-decision/v1        one window of one member: eligible or skipped, the alert, and every
                           observation inside the search region
  sweep-row/v1             a row of F4 at one entry and one target: an arm of the baseline or
                           the chain of this project
  srs-sweep/v1             srs_sweep.json, the record of the step

The order of I-08 holds at every entry: the record of the baseline at an entry has a hash, the
head of this project's chain at that entry names it, and the pair checker refuses a head that
names the record of another entry. An entry at which the SDK's own command forms no interval
or refuses its configuration is a blocked cell with the SDK's message as its reason, and the
row of this project's chain at that entry is the arm of no pair.

A row grades nothing. The entries are validation entries, the thresholds of each arm were
frozen on their negatives, and a detection count of them describes a build and is no result.

Standard library only.
"""

import math
import re

from . import domain_matrix as dm
from . import srs_baseline as sb
from . import stage_controls as sc
from . import workshop as ws

INDEX, PARENT, SELECTOR, TICKETS, FAMILY = "I-08.5", sb.INDEX, sb.SELECTOR, sb.TICKETS, sb.FAMILY
STUDY_SCHEMA = "ws-srs-sweep/v1"
ENTRY_SCHEMA = "sweep-entry/v1"
DECISION_SCHEMA = "sweep-decision/v1"
ROW_SCHEMA = "sweep-row/v1"
RECORD_SCHEMA = "srs-sweep/v1"
TARGETS = ("entry", "common")
CHAIN_SDK, CHAIN_PROJECT = sb.CHAIN_SDK, sb.CHAIN_PROJECT
ARM = "at_point"
GROUP, STAGE, STATES, LABEL, HEX, NAME = sb.GROUP, sb.STAGE, sb.STATES, sb.LABEL, sb.HEX, sb.NAME
CELL_SHORT = sb.CELL_SHORT
ABSENT, PRESENT = "a", "b"  # the members of an entry, as episodes.episode.CASES names them
PLACE_STATIC, PLACE_WITHIN = "window_mean", "sdk_stated_resolution"
STUDY_FIELDS = ("schema", "index", "selector", "family", "tickets", "records", "job_of", "entries", "common_target",
                "corrections", "place", "summary", "probe", "cost", "readings", "note")
ENTRY_STATES = ("decided", "blocked")  # of a record of this step; the longest entry is kept by the job of I-08
BASELINE_STATES = ENTRY_STATES + ("kept",)
ROW_FIELDS = ("schema", "id", "family", "cells", "cell", "set", "group", "chain", "arm", "stage", "reads", "state",
              "reason", "entry", "target", "interval", "search_region", "antennas", "occasions", "operating_point",
              "detection", "by_condition", "acquisition", "at_target", "separation", "floor",
              "baseline_record_sha256", "made_of", "label", "graded")
# The message with which the CFAR of the pin refuses a cyclic window that is wider than its axis, as a run of
# aerial-isac detect-measured printed it at intervals of 4 and of 8 records (read at the pin, 2026-12-11).
REFUSAL = re.compile(r"wrapped axis (\d+) has length (\d+), but the training window needs at least (\d+) samples")
# The last line of the SDK's command where it forms no interval of the asked length on a trace, as the arm
# as_shipped of I-08 showed it.
NO_INTERVAL = re.compile(r"no uniformly sampled CPI of (\d+) slots")
# What a blocked entry of the released chain may rest on: an answer of the SDK about its configuration or about
# its intervals. A run that failed in any other way, a fault of the device or of the host among them, is a
# failed run. It is run again, and it blocks nothing (rule 33 of the testing page).
BLOCKED_BY = ("refusal_of_the_configuration", "no_interval_formed")


class SweepError(ValueError):
    """A record of the sweep is refused, or an entry, a row or a pair of it."""


_text, _count, _number, _fields_of = sb._text, sb._count, sb._number, sb._fields
sha256_of = sb.sha256_of


def _fields(value, fields, name):
    try:
        return _fields_of(value, fields, name)
    except sb.BaselineError as error:
        raise SweepError(str(error)) from None


# ---------------------------------------------------------------- the study
def check_study(study):
    """Check a ws-srs-sweep/v1 study and return it. Every refusal is made before anything is launched."""
    _fields(study, STUDY_FIELDS, "the study of the sweep")
    if study["schema"] != STUDY_SCHEMA or study["index"] != INDEX or study["selector"] != SELECTOR \
            or study["family"] != FAMILY or list(study["tickets"]) != list(TICKETS):
        raise SweepError(f"the study is no {STUDY_SCHEMA} record of {INDEX}, selector {SELECTOR}, family {FAMILY}")
    job_of = _fields(study["job_of"], ("index", "study", "study_sha256", "plan_sha256_16"), "job_of")
    if job_of["index"] != PARENT or not _text(job_of["study"]) or not HEX.match(str(job_of["study_sha256"])) \
            or not re.fullmatch("[0-9a-f]{16}", str(job_of["plan_sha256_16"])):
        raise SweepError(f"job_of names the accepted job of {PARENT} by its study, the hash of that study and the first "
                         "16 digits of the hash of its plan")
    entries = study["entries"]
    if not isinstance(entries, list) or len(entries) < 2:
        raise SweepError("entries lists the intervals of the sweep, at least two")
    for entry in entries:
        _fields(entry, ("tag", "occasions"), "an entry")
        if not NAME.match(str(entry["tag"])) or not _count(entry["occasions"], 2):
            raise SweepError("an entry has a tag and its occasions, at least two")
    counts = [entry["occasions"] for entry in entries]
    if len({entry["tag"] for entry in entries}) != len(entries) or counts != sorted(set(counts)):
        raise SweepError("the entries have different tags and different occasions, from the shortest to the longest")
    common = _fields(study["common_target"], ("alerts", "of"), "common_target")
    if not _count(common["alerts"], 1) or not _count(common["of"], 2) or not common["alerts"] < common["of"]:
        raise SweepError("common_target is a count of alerts of a larger count of target-absent windows: the one target "
                         "that every entry resolves (rule 2)")
    corrections = study["corrections"]
    if not isinstance(corrections, dict) or not corrections \
            or any(not NAME.match(str(name)) or not _text(mode) for name, mode in corrections.items()):
        raise SweepError("corrections maps every correction that the results document of the pin names to its mode, as "
                         "a first run showed it (rule 28 of the testing page)")
    place = _fields(study["place"], ("stage", "static", "oversampling", "floor_db", "within"), "place")
    if place["stage"] != ws.TRUTH_STAGE or place["static"] != PLACE_STATIC or not _count(place["oversampling"], 1) \
            or place["oversampling"] > 16 or not _number(place["floor_db"]) or not place["floor_db"] > 0 \
            or place["within"] != PLACE_WITHIN:
        raise SweepError(f"place forms the map of a window from {ws.TRUTH_STAGE}, the stored channel, with the "
                         f"{PLACE_STATIC} removed, at an oversampling of 1 to 16; it names the decibels under the power "
                         "of a window below which its moving power is none; and it holds an alert to the resolution "
                         f"that the SDK states ({PLACE_WITHIN})")
    fractions = _fields(study["summary"], ("detects_at",), "summary")["detects_at"]
    if not isinstance(fractions, list) or not fractions or any(not _number(value) or not 0 < value <= 1
                                                               for value in fractions) \
            or fractions != sorted(set(fractions)):
        raise SweepError("summary.detects_at lists the fractions of the target-present windows of a noise level at "
                         "which a chain is said to detect, each above 0 and at most 1, in rising order")
    probe = _fields(study["probe"], ("bisections",), "probe")
    if not _count(probe["bisections"], 1):
        raise SweepError("probe.bisections is the count of bisections of a search of the quick job, at least one")
    bound = _fields(study["cost"], ("approval_above",), "cost")["approval_above"]
    if not isinstance(bound, dict) or sorted(bound) != ["bytes", "hours"] or not _number(bound["hours"]) \
            or not _number(bound["bytes"]):
        raise SweepError("cost.approval_above holds the hours and the bytes above which a job waits for an approval")
    if not isinstance(study["readings"], list) or not study["readings"] or any(not _text(item) for item in study["readings"]):
        raise SweepError("the study lists the readings of its card that the owner confirms, as text")
    return study


def entries_of(study, parent):
    """The entries of a study against the study of the job it reads: [{"tag", "occasions", "windows_per_member", "kept"}].

    parent is the checked study of I-08. An entry is a window without overlap inside a member,
    so its occasions divide the interval of that job. The entry whose occasions are that
    interval is the pair of I-08: it is read from its job and is not run again.
    """
    interval = parent["interval"]["occasions"]
    made = []
    for entry in study["entries"]:
        if interval % entry["occasions"]:
            raise SweepError(f"the entry {entry['tag']} holds {entry['occasions']} occasions, which do not divide the "
                             f"{interval} of a member: a window lies inside one member and none across two")
        made.append({"tag": entry["tag"], "occasions": entry["occasions"],
                     "windows_per_member": interval // entry["occasions"], "kept": entry["occasions"] == interval})
    if [entry["kept"] for entry in made].count(True) != 1 or not made[-1]["kept"]:
        raise SweepError(f"the longest entry of the sweep is the interval of the job of {PARENT}, {interval} occasions: "
                         "the pair of that job is its control, read and not run again")
    if study["probe"]["bisections"] > parent["arms"]["at_point"]["search"]["bisections"]:
        raise SweepError(f"the quick job bisects a search at most as often as the job of {PARENT} declares")
    return made


def doppler_cell_hz(occasions, period_s):
    """The Doppler cell of a window without a taper: one over its duration. 4, 8, 16 and 32 occasions of 5 ms: 50 to 6.25 Hz."""
    return 1.0 / (occasions * period_s)


def windows_of(member_occasions, occasions):
    """The windows of one member as (first occasion, stop): without overlap, and none across two members."""
    if not _count(occasions, 1) or not _count(member_occasions, 1) or member_occasions % occasions:
        raise SweepError(f"windows of {occasions} occasions do not divide a member of {member_occasions}")
    return [(first, first + occasions) for first in range(0, member_occasions, occasions)]


def targets_of(negatives, common, quick=False):
    """The two operating points of an entry, with the alerts each allows in exact arithmetic (rule 2).

    entry is the target that the target-absent windows of the entry resolve: 0.01 where there
    are 500 of them, and otherwise the finest that leaves five expected alerts. common is the one
    target that every entry of the sweep resolves, at which the entries are compared: 5 of 128
    allows 10 of 256, 20 of 512 and 40 of 1,024. A quick job reads a few entries, and where
    its windows resolve neither it allows no alert and says so.
    """
    try:
        entry = sc.rule_point(negatives, quick)
        allowed = sc.common_allowed(negatives, common)
    except dm.DomainError as error:
        raise SweepError(str(error)) from None
    resolved = allowed >= ws.EXPECTED_ALERTS
    if not resolved and not quick:
        raise SweepError(f"{negatives} target-absent windows allow {allowed} alerts at the common target of "
                         f"{common['alerts']} of {common['of']}: the common target is one that every entry resolves "
                         f"with {ws.EXPECTED_ALERTS} expected alerts")
    return {"entry": entry,
            "common": {"group": GROUP, "target": common["alerts"] / common["of"], "alerts": common["alerts"],
                       "of": common["of"], "negatives": negatives, "allowed": allowed, "resolved": resolved}}


# ---------------------------------------------------------------- what was read at the pin
def doppler_window(configuration, occasions, period_s, carrier_hz):
    """The CFAR window of the pinned SDK along Doppler on a map of some slots, by the rules read in its source.

    configuration is the effective configuration that the SDK prints. The Doppler FFT is the
    slots times oversampling_doppler, rounded up, and up to a power of two where the
    configuration says so. The guard is the wider of guard_width, in Nyquist cells, and
    guard_extent, in m/s; the training and the grouping extents are in m/s. Each becomes whole
    bins of the map, rounded up. On a cyclic axis the SDK refuses a window of
    2 * (guard + training) + 1 bins that is longer than the axis. Returns what a run is held
    against: the sizes, and whether the command accepts them.
    """
    try:
        pre, cfar = configuration["preprocessing"], configuration["cfar"]
        size = math.ceil(round(occasions * float(pre["oversampling_doppler"]), 9))
        if pre["fft_size_power_of_two"]:
            size = 1 << (size - 1).bit_length()
        spacing = sb.SPEED_OF_LIGHT_M_S / float(carrier_hz) / float(period_s) / size
        oversampling = size / occasions
        guard = max(math.ceil(round(float(cfar["guard_width"][0]) * oversampling, 9)),
                    math.ceil(round(float(cfar["guard_extent"][0]) / spacing, 9)))
        training = math.ceil(round(float(cfar["training_extent"][0]) / spacing, 9))
        grouping = math.ceil(round(float(cfar["grouping_extent"][0]) / spacing, 9))
        cyclic = bool(cfar["wrap"][0])
    except (KeyError, TypeError, IndexError, ValueError, ZeroDivisionError) as error:
        raise SweepError(f"the configuration of the SDK does not hold what its CFAR window is formed of: {error!r}") from None
    needs = 2 * (guard + training) + 1
    return {"occasions": occasions, "doppler_fft": size, "oversampling": oversampling, "bin_mps": spacing,
            "guard_cells": guard, "training_cells": training, "grouping_cells": grouping, "needs": needs,
            "cyclic": cyclic, "accepted": not cyclic or needs <= size}


def parse_refusal(text):
    """The axis, its length and the samples that the window needs, where a line is the CFAR's refusal; else None."""
    found = REFUSAL.search(text or "")
    if not found:
        return None
    return {"axis": int(found.group(1)), "length": int(found.group(2)), "needs": int(found.group(3))}


def answer_of(text, pin):
    """What a run of the SDK's command that decided on no window says of an entry, or None where it says nothing of it.

    An entry of the released chain is blocked by an answer of the SDK and by nothing else: its
    command refuses its configuration, in the words of REFUSAL, or it forms no interval of the
    asked length on the trace, in the words of NO_INTERVAL. text is the last line of the run or
    a reason that quotes it, and pin what was read at the pin of the window of the entry. Any
    other last line, the error of a device among them, is no answer: None.
    """
    refusal = parse_refusal(text)
    if refusal is not None:
        return {"blocked_by": BLOCKED_BY[0], "refusal": refusal, "no_interval": None,
                "as_read_at_the_pin": bool(not pin["accepted"] and refusal["length"] == pin["doppler_fft"]
                                           and refusal["needs"] == pin["needs"])}
    found = NO_INTERVAL.search(text or "")
    if found:
        return {"blocked_by": BLOCKED_BY[1], "refusal": None, "no_interval": {"slots": int(found.group(1))},
                "as_read_at_the_pin": None}
    return None


def corrections_of(results):
    """Every correction that a results document of the SDK names, with its mode: {name: mode}."""
    try:
        named = results["links"][0]["source"]["corrections"]
        return {str(name): str(item["mode"]) for name, item in sorted(named.items())}
    except (KeyError, TypeError, IndexError) as error:
        raise SweepError(f"the results document names no corrections of its link: {error!r}") from None


def check_corrections(found, declared, where):
    """Refuse a correction that a run applied and the study did not declare, and one that it declared and no run names."""
    for name in sorted(set(found) | set(declared)):
        if found.get(name) != declared.get(name):
            raise SweepError(f"{where}: the results document names the correction {name} in the mode {found.get(name)!r}, "
                             f"and the study declares {declared.get(name)!r}. What a released product applies by default "
                             "is read in what it writes before a study is declared (rule 28 of the testing page)")
    return found


def resolution_of(results, carrier_hz):
    """The resolution that the SDK states in a results document, on the axes of the study."""
    try:
        link = results["links"][0]
        length, rate = float(link["range_resolution_m"]), float(link["velocity_resolution_mps"])
    except (KeyError, TypeError, IndexError, ValueError) as error:
        raise SweepError(f"the results document states no resolution of its link: {error!r}") from None
    if not length > 0 or not rate > 0:
        raise SweepError("the results document states a resolution that is no positive number")
    return {"delay_ns": sb.path_time_ns(length), "doppler_hz": abs(sb.doppler_hz(rate, carrier_hz)),
            "range_resolution_m": length, "velocity_resolution_mps": rate,
            "stated_in": "links[].range_resolution_m and links[].velocity_resolution_mps of the results document of the "
                         "SDK: the resolution with its tapers"}


# ---------------------------------------------------------------- the decisions of the released chain on windows
def key_of(item):
    """What names a window across the two chains and across the two members of an entry."""
    return (item["episode_id"], item["case"], item["first_occasion"])


def import_windows(results, members, member_occasions, occasions, region, carrier_hz, toa_ns=None):
    """The results document of one run of the SDK as decisions, one for each window of each member of its trace.

    A member holds member_occasions records and the SDK formed intervals of occasions records. An
    interval is a window of a member where it begins at a multiple of occasions inside that
    member and ends in it; any other is refused, since a window across two members holds a gap.
    A window on which the SDK formed no interval is ineligible: it is no miss and no quiet
    window, and it stays in the denominator of its label as skipped. Every observation inside
    the search region is kept, since an alert is held to the place of the target.
    """
    if not isinstance(results, dict) or results.get("schema") != sb.SDK_RESULTS_SCHEMA:
        raise SweepError(f"the results are no {sb.SDK_RESULTS_SCHEMA} document: a results document of another version is "
                         "mapped by a step that read it")
    links = results.get("links")
    if not isinstance(links, list) or len(links) != 1:
        raise SweepError("the results hold one link: the trace of this step holds one UE")
    spans = windows_of(member_occasions, occasions)
    try:
        source, snapshots = links[0]["source"], links[0]["snapshots"]
        timing = source["corrections"]["timing_advance"]
        mode, bound = timing["mode"], timing["max_abs_us"]
        if source["n_slots"] != occasions:
            raise SweepError(f"the SDK formed intervals of {source['n_slots']} records, and the entry holds {occasions}")
        known = {item["member"] for item in members}
        seen = {}
        for snapshot in snapshots:
            first, stop = snapshot["records"]
            member, inside_member = divmod(first, member_occasions)
            if stop - first != occasions or inside_member % occasions or inside_member + occasions > member_occasions:
                raise SweepError(f"an interval of the SDK spans the records {first} to {stop}, which are no window of "
                                 f"{occasions} occasions inside one member of {member_occasions}")
            if member not in known:
                raise SweepError(f"the SDK decided on the member {member}, which the trace does not hold")
            if (member, inside_member) in seen:
                raise SweepError(f"the SDK decided twice on the window {inside_member} of the member {member}")
            seen[(member, inside_member)] = snapshot
        decisions = []
        for item in members:
            held = list((toa_ns or {}).get(item["member"], ()))
            for number, (first, stop) in enumerate(spans):
                made = {"schema": DECISION_SCHEMA, "member": item["member"], "window": number, "first_occasion": first,
                        "occasions": occasions, "episode_id": item["episode_id"], "case": item["case"],
                        "label": item["label"]}
                snapshot = seen.get((item["member"], first))
                if snapshot is None:
                    made.update(eligible=False, alert=None, observations=0, inside=0, outside=0, strongest=None,
                                inside_observations=[],
                                reason="the SDK formed no uniformly sampled interval on the records of this window")
                else:
                    reference = sb.timing_reference_ns(held[first:stop], mode, bound)
                    found = [sb.observation_of(raw, carrier_hz, reference) for raw in snapshot["observations"]]
                    made.update(eligible=True, reason=None, timing_reference_ns=reference,
                                direct_path_ns=sb.path_time_ns(snapshot["los_range_m"]) + reference,
                                inside_observations=[one for one in found if sb.inside(one, region)],
                                **sb.decide(found, region))
                decisions.append(made)
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, (SweepError, sb.BaselineError)):
            raise SweepError(str(error)) from None
        raise SweepError(f"the results of the SDK are incomplete: {error!r}") from None
    return decisions


counts_of = sb.counts_of


# ---------------------------------------------------------------- the alerts at the target
def cyclic(difference, span):
    """A difference on a cyclic axis of some span, as the shorter way round."""
    return (difference + 0.5 * span) % span - 0.5 * span


def at_target(observations, place, resolution, region):
    """Where the observations of one alert lie against the place of the target.

    place is {"delay_ns", "doppler_hz"}: the peak of the map of the window that was formed from
    the stored channel. An alert lies at the target where an observation of it inside the search
    region lies within the stated resolution of that place, in delay and in Doppler; Doppler is
    cyclic over the unambiguous span of the region. Returns the nearest observation with its
    distances, and whether one lies at the target; None where the alert holds no observation.
    """
    for axis in ("delay_ns", "doppler_hz"):
        if not _number(resolution.get(axis)) or not resolution[axis] > 0:
            raise SweepError("an alert is held to a resolution in delay and in Doppler, and none is stated")
    if not observations:
        return None
    span = region["doppler_hz"][1] - region["doppler_hz"][0]
    made = []
    for one in observations:
        delay = one["path_time_ns"] - place["delay_ns"]
        shift = cyclic(one["doppler_hz"] - place["doppler_hz"], span)
        made.append((math.hypot(delay / resolution["delay_ns"], shift / resolution["doppler_hz"]), delay, shift, one))
    _, delay, shift, nearest = min(made, key=lambda item: item[0])
    return {"at_target": any(abs(item[1]) <= resolution["delay_ns"] and abs(item[2]) <= resolution["doppler_hz"]
                             for item in made),
            "off_delay_ns": delay, "off_doppler_hz": shift, "nearest": nearest}


def _spread(values):
    values = sorted(values)
    if not values:
        return None
    middle = values[len(values) // 2] if len(values) % 2 else 0.5 * (values[len(values) // 2 - 1] + values[len(values) // 2])
    return {"min": values[0], "median": middle, "max": values[-1]}


def alerts_at_target(decisions, places, resolution, region):
    """What a row of the released chain states of its target-present alerts, beside their count.

    decisions are the decisions of one arm on both members of every entry, and places maps the
    key of a target-present window to the place of its target, or to None where the stored
    channel holds no moving power inside the search region. Both members of an entry hold one
    noise realization, so an alert on noise returns in the target-present window: partner_alerts
    counts the detected windows whose target-absent partner alerts as well. The distances are
    those of the nearest observation from the place; beyond_resolution counts the placed alerts
    in which no observation lies within the stated resolution, and how many of those have a
    partner that alerts.
    """
    if resolution is None:
        raise SweepError("a row states alerts at the target with the resolution that they were held to, and none is stated")
    partner = {key_of(item): item for item in decisions if not item["label"]}
    made = {"detected": 0, "placed": 0, "at_target": 0, "off_target": 0, "no_place": 0, "partner_alerts": 0,
            "off_target_with_a_partner_that_alerts": 0, "windows": []}
    delays, shifts = [], []
    for item in decisions:
        if not item["label"] or not item["eligible"] or not item["alert"]:
            continue
        made["detected"] += 1
        other = partner.get((item["episode_id"], ABSENT, item["first_occasion"]))
        shared = bool(other and other["eligible"] and other["alert"])
        made["partner_alerts"] += shared
        place = places.get(key_of(item))
        line = {"episode_id": item["episode_id"], "first_occasion": item["first_occasion"], "partner_alerts": shared,
                "at_target": None, "off_delay_ns": None, "off_doppler_hz": None}
        found = at_target(item.get("inside_observations") or [], place, resolution, region) if place else None
        if found is None:
            made["no_place"] += 1
        else:
            made["placed"] += 1
            made["at_target" if found["at_target"] else "off_target"] += 1
            made["off_target_with_a_partner_that_alerts"] += shared and not found["at_target"]
            delays.append(found["off_delay_ns"])
            shifts.append(found["off_doppler_hz"])
            line.update(at_target=found["at_target"], off_delay_ns=found["off_delay_ns"],
                        off_doppler_hz=found["off_doppler_hz"])
        made["windows"].append(line)
    made.update(resolution={key: resolution[key] for key in ("delay_ns", "doppler_hz", "stated_in")},
                distance={"delay_ns": _spread(delays), "doppler_hz": _spread(shifts),
                          "of": "the nearest observation inside the search region minus the place of the target"},
                beyond_resolution=made["off_target"], exceeds=made["off_target"] > 0)
    return made


def separation(scores, labels, pairs, firsts, level):
    """What a row of this project's chain states in the place of a position: it places nothing.

    How many target-present scores lie above every target-absent one, and how many of the
    detected windows have a target-absent partner that alerts as well.
    """
    absent = [score for score, label in zip(scores, labels) if not label]
    present = [score for score, label in zip(scores, labels) if label]
    ceiling = max(absent) if absent else None
    alerts = {(pair, first) for score, label, pair, first in zip(scores, labels, pairs, firsts)
              if not label and score > level}
    return {"above_every_target_absent": sum(score > ceiling for score in present) if absent else len(present),
            "of": len(present), "largest_target_absent": ceiling,
            "smallest_target_present": min(present) if present else None,
            "partner_alerts": sum(1 for score, label, pair, first in zip(scores, labels, pairs, firsts)
                                  if label and score > level and (pair, first) in alerts)}


# ---------------------------------------------------------------- the record of the baseline at one entry
def check_entry(record):
    """Check the frozen record of the released chain at one entry and return it.

    Refused: a record without the hash it names, an entry whose threshold was searched on a
    target-present window, a changed setting that the arm does not list, a blocked entry
    without the message that a run showed, a blocked entry whose message is no answer of the
    SDK about its configuration or its intervals, and a refusal that names another window
    than was read at the pin.
    """
    if not isinstance(record, dict) or record.get("schema") != ENTRY_SCHEMA or record.get("index") != INDEX:
        raise SweepError(f"the record is no {ENTRY_SCHEMA} record of {INDEX}")
    try:
        where = f"the entry {record['entry']['tag']} at {record['cell']}"
        if record["state"] not in ENTRY_STATES:
            raise SweepError(f"{where} is " + " or ".join(ENTRY_STATES))
        if record["sha256"] != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
            raise SweepError(f"{where}: the record does not have the hash it names")
        read, trace = record["read_before_the_freeze"], record["trace"]
        captures = {str(command[command.index("--capture") + 1]) for command in record["commands"]}
        if read["target_present"] is not False or trace["label"] != 0 or captures - {str(trace["file"])}:
            raise SweepError(f"{where}: its threshold was searched on a target-present window. A threshold is frozen on "
                             "the target-absent windows of the entry alone, before a target-present record is read")
        if record["state"] == "blocked":
            if not _text(record["reason"]) or any(record["pfa"][name] is not None for name in TARGETS):
                raise SweepError(f"{where} is blocked: it states the message that a run of the SDK showed and no value")
            window = record["window"]
            answer = answer_of(record["reason"], window["read_at_the_pin"])
            if answer is None:
                raise SweepError(f"{where} is blocked, and the message of its run is no answer of the SDK about its "
                                 "configuration or its intervals. A run that failed in another way is a failed run: it is "
                                 "run again, and it is no blocked cell")
            if record.get("blocked_by") != answer["blocked_by"] or window["refusal"] != answer["refusal"] \
                    or window.get("no_interval") != answer["no_interval"]:
                raise SweepError(f"{where} is blocked by {answer['blocked_by']}, as the message of its run says, and its "
                                 "record states another reason or another window")
            if answer["refusal"] is not None and not (answer["as_read_at_the_pin"] and window["as_read_at_the_pin"] is True):
                read = window["read_at_the_pin"]
                raise SweepError(f"{where}: the SDK refuses a window that needs {answer['refusal']['needs']} of "
                                 f"{answer['refusal']['length']} Doppler bins, and at the pin it was read as "
                                 f"{read['needs']} of {read['doppler_fft']}, " + ("accepted" if read["accepted"] else
                                                                                   "refused")
                                 + ": the reading is corrected before the entry is frozen")
            return record
        if record.get("blocked_by") is not None:
            raise SweepError(f"{where} is decided and names what it is blocked by")
        sb.check_changed(record["changed"], record["listed"])
        for name in TARGETS:
            point = record["operating_points"][name]
            if not _count(point["allowed"]) or not _count(point["negatives"], 1) or not isinstance(point["met"], bool):
                raise SweepError(f"{where}: the target {name} is a count of alerts allowed among its target-absent windows")
            if point["met"] != _text(record["pfa"][name]) or (point["met"] and point["alerts"] > point["allowed"]):
                raise SweepError(f"{where}: at the target {name} the record states a value of cfar.pfa at which at most "
                                 "the allowed target-absent windows alert, or that the declared search met none")
    except sb.BaselineError as error:
        raise SweepError(f"the arm {ARM} of the entry: {error}") from None
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, SweepError):
            raise
        raise SweepError(f"the record of an entry is incomplete: {error!r}") from None
    return record


# ---------------------------------------------------------------- rows and pairs
def row_id(cell, tag, target, chain):
    return f"f4-{CELL_SHORT[cell]}-{tag}-{target}-" + ("project" if chain == CHAIN_PROJECT else f"sdk-{ARM}")


def cell_id(cell, tag, chain, kept=False):
    """The planned cell of the cell list that a row of an entry realizes. The kept entry realizes the cells of I-08."""
    if kept:
        return sb.row_id(cell, chain, ARM)
    return f"f4-{CELL_SHORT[cell]}-{tag}-" + ("project" if chain == CHAIN_PROJECT else f"sdk-{ARM}")


def planned_cells(cells):
    """The planned cells of the cell list that this step builds: {id: cell}, from the lines of cells.jsonl."""
    return {cell["id"]: cell for cell in cells if cell.get("family") == FAMILY and INDEX in cell.get("built_in", [])}


def check_row(row):
    """Check one sweep-row/v1 row and return it."""
    _fields(row, ROW_FIELDS, "a row of the sweep")
    where = f"the row {row.get('id')!r}"
    if row["schema"] != ROW_SCHEMA or row["family"] != FAMILY or row["chain"] not in (CHAIN_SDK, CHAIN_PROJECT) \
            or row["cell"] not in CELL_SHORT or row["group"] != GROUP or row["state"] not in STATES \
            or row["graded"] is not False or row["label"] != LABEL or row["target"] not in TARGETS:
        raise SweepError(f"{where} is no {ROW_SCHEMA} row of {FAMILY} on {GROUP} entries, at the target of its entry or "
                         "at the common one, that grades nothing")
    if (row["chain"] == CHAIN_SDK) != (row["arm"] == ARM):
        raise SweepError(f"{where}: a row of the SDK names the arm {ARM}, and a row of this project names none")
    if not HEX.match(str(row["baseline_record_sha256"])):
        raise SweepError(f"{where} names no record of the baseline: the released chain is frozen and hashed at an entry "
                         "before any row of that entry is formed")
    try:
        entry, interval = row["entry"], row["interval"]
        if not NAME.match(str(entry["tag"])) or not _count(entry["occasions"], 2) \
                or not _count(entry["windows_per_member"], 1) or interval["occasions"] != entry["occasions"] \
                or not _number(interval["period_ms"]) or not _number(interval["duration_ms"]):
            raise SweepError(f"{where} does not state its entry: its tag, its occasions, its windows in a member and the "
                             "time of its interval")
        if row["state"] == "blocked":
            if not _text(row["reason"]) or row["detection"] is not None or row["at_target"] is not None:
                raise SweepError(f"{where} is blocked: it states the reason that a run showed and no detection")
            return row
        if row["reason"] is not None:
            raise SweepError(f"{where} is decided and holds a reason")
        region, point, found = row["search_region"], row["operating_point"], row["detection"]
        if len(region["delay_ns"]) != 2 or len(region["doppler_hz"]) != 2 or not _count(row["antennas"], 1) \
                or not HEX.match(str(row["occasions"]["sha256"])) or not _count(row["occasions"]["members"], 1):
            raise SweepError(f"{where} does not state its search region, its antennas and its occasions")
        if point["group"] != GROUP or not _count(point["negatives"], 1) or not _count(point["allowed"]) \
                or not isinstance(point["met"], bool):
            raise SweepError(f"{where}: the operating point is a count of alerts allowed among {GROUP} negatives")
        for label, keys in (("target_present", ("detected", "missed")), ("target_absent", ("alerts", "quiet"))):
            tally = found[label]
            if any(not _count(tally[key]) for key in ("of", "eligible", "skipped") + keys) \
                    or tally["eligible"] + tally["skipped"] != tally["of"] or tally[keys[0]] + tally[keys[1]] != tally["eligible"]:
                raise SweepError(f"{where}: the counts of {label} do not add up to their denominators")
        if point["met"] and found["target_absent"]["alerts"] > point["allowed"]:
            raise SweepError(f"{where} says that its operating point is met with {found['target_absent']['alerts']} "
                             f"alerts where {point['allowed']} are allowed")
        placed = row["at_target"]
        if row["chain"] == CHAIN_SDK:
            if placed is None or row["separation"] is not None:
                raise SweepError(f"{where}: a row of the released chain states how many of its alerts lie at the target")
            resolution = placed.get("resolution")
            if not isinstance(resolution, dict) or not _number(resolution.get("delay_ns")) \
                    or not _number(resolution.get("doppler_hz")) or not _text(resolution.get("stated_in")):
                raise SweepError(f"{where} states alerts at the target without the resolution that they were held to")
            if placed["detected"] != found["target_present"]["detected"] \
                    or placed["at_target"] + placed["off_target"] != placed["placed"] \
                    or placed["placed"] + placed["no_place"] != placed["detected"] \
                    or placed["partner_alerts"] > placed["detected"]:
                raise SweepError(f"{where}: the alerts at the target do not add up to the detected windows")
        else:
            apart = row["separation"]
            if placed is not None or apart is None or not _count(apart["above_every_target_absent"]) \
                    or apart["of"] != found["target_present"]["eligible"] or apart["above_every_target_absent"] > apart["of"] \
                    or apart["partner_alerts"] > found["target_present"]["detected"]:
                raise SweepError(f"{where}: this project's chain places nothing: its row states how many target-present "
                                 "scores lie above every target-absent one, of its eligible windows")
            floor = row["floor"]
            if floor["kind"] != "reported" or not isinstance(floor["holds"], bool):
                raise SweepError(f"{where}: the floor of a sweep is that of its longest entry, and an entry under it is "
                                 "reported as that")
    except (KeyError, TypeError) as error:
        raise SweepError(f"{where} is incomplete: {error!r}") from None
    return row


def _same(first, second, key, parts, what):
    for part in parts:
        if first[key][part] != second[key][part]:
            raise SweepError(f"the arms {first['id']} and {second['id']} differ in {what}: {part} is "
                             f"{first[key][part]!r} and {second[key][part]!r}. A pair of {FAMILY} varies the chain alone, "
                             "at one interval")


def check_pair(baseline, project):
    """Refuse a pairing of the released chain with the chain of this project that varies more than the chain.

    Refused: a blocked arm, arms that differ in their occasions, in their target, in search
    region, in the occasions they read, in antennas or in the rule of the operating point, a
    head that names the record of the baseline at another entry, and an arm that changed a
    setting it does not list or does not meet its rule.
    """
    check_row(baseline)
    check_row(project)
    if baseline["chain"] != CHAIN_SDK or project["chain"] != CHAIN_PROJECT:
        raise SweepError(f"a pair of {FAMILY} holds an arm of the baseline and the chain of this project")
    for row in (baseline, project):
        if row["state"] != "decided":
            raise SweepError(f"the row {row['id']} is blocked and is the arm of no pair: {row['reason']}")
    _same(baseline, project, "entry", ("occasions", "windows_per_member", "tag"), "occasions")
    for key in ("cell", "set", "group", "stage", "antennas", "target"):
        if baseline[key] != project[key]:
            raise SweepError(f"the arms {baseline['id']} and {project['id']} differ in {key}: {baseline[key]!r} and "
                             f"{project[key]!r}")
    _same(baseline, project, "interval", ("occasions", "period_ms", "duration_ms"), "interval")
    _same(baseline, project, "search_region", ("delay_ns", "doppler_hz"), "search region")
    _same(baseline, project, "occasions", ("sha256", "members"), "the occasions they read")
    _same(baseline, project, "operating_point", ("group", "negatives", "allowed"), "the rule of the operating point")
    if project["baseline_record_sha256"] != baseline["baseline_record_sha256"]:
        raise SweepError(f"the head of {project['id']} names the record {project['baseline_record_sha256'][:16]} of the "
                         f"baseline, and the arm {baseline['id']} is of the record "
                         f"{baseline['baseline_record_sha256'][:16]}: a head is fitted after the record of the baseline "
                         "at its own entry is frozen, and it names the record of no other entry")
    made = baseline["made_of"]
    try:
        sb.check_changed(made["changed"], made["listed"])
    except sb.BaselineError as error:
        raise SweepError(str(error)) from None
    if not baseline["operating_point"]["met"]:
        raise SweepError(f"the arm {baseline['id']} does not meet the rule of the operating point and is paired with no "
                         "chain")
    return {"family": FAMILY, "varies": ["chain"], "first": baseline["id"], "second": project["id"],
            "cell": baseline["cell"], "entry": baseline["entry"]["tag"], "target": baseline["target"],
            "interval": baseline["interval"], "search_region": baseline["search_region"],
            "occasions": baseline["occasions"],
            "operating_point": {key: baseline["operating_point"][key] for key in ("group", "negatives", "allowed")}}


pair_table = sb.pair_table


def ceiling(row):
    """Whether a decided row is at its ceiling: every eligible target-present window detected (rule 15)."""
    tally = row["detection"]["target_present"]
    return tally["eligible"] > 0 and tally["detected"] == tally["eligible"]


# ---------------------------------------------------------------- what a sweep can state
def shortest(rows, fractions):
    """For one chain at one target: the shortest entry at which it detects, at each noise level.

    rows are the rows of that chain and target, one for each entry. A chain is said to detect at
    a noise level where it detects at least a declared fraction of the eligible target-present
    windows of that level; the fractions are those of the study. A blocked row has no count
    and is named as that. The intervals are stated side by side and are never pooled.
    """
    ordered = sorted(rows, key=lambda row: row["entry"]["occasions"])
    levels = sorted({level for row in ordered if row["state"] == "decided"
                     for level in row["by_condition"]["snr_db"]}, key=lambda text: (text == "None", text))
    made = {"entries": [row["entry"]["tag"] for row in ordered],
            "blocked": [row["entry"]["tag"] for row in ordered if row["state"] != "decided"], "snr_db": {}}
    for level in levels:
        counts, first = {}, {str(fraction): None for fraction in fractions}
        for row in ordered:
            if row["state"] != "decided":
                continue
            detected, present = row["by_condition"]["snr_db"].get(level, [0, 0, 0, 0])[:2]
            counts[row["entry"]["tag"]] = [detected, present]
            for fraction in fractions:
                # detected / present >= fraction, in whole numbers where the fraction is a decimal of the study
                if first[str(fraction)] is None and present and detected * 10 ** 9 >= round(fraction * 10 ** 9) * present:
                    first[str(fraction)] = row["entry"]["tag"]
        made["snr_db"][level] = {"detected_of": counts, "shortest_entry_at": first}
    return made


def check_record(record):
    """Check srs_sweep.json and return it: every entry, every row and every pair of it."""
    if not isinstance(record, dict) or record.get("schema") != RECORD_SCHEMA or record.get("index") != INDEX \
            or record.get("graded") is not False:
        raise SweepError(f"the record is no {RECORD_SCHEMA} record of {INDEX} that grades nothing")
    try:
        for name, cell in record["cells"].items():
            rows = {row["id"]: check_row(row) for row in cell["rows"]}
            tags = [entry["tag"] for entry in cell["entries"]]
            if len(set(tags)) != len(tags) or not tags:
                raise SweepError(f"{name}: the record holds its entries, each once")
            for entry in cell["entries"]:
                tag, base = entry["tag"], entry["baseline"]
                if base["state"] not in BASELINE_STATES or not HEX.match(str(base["record_sha256"])) \
                        or (base["state"] == "blocked" and not _text(base["reason"])):
                    raise SweepError(f"{name} {tag}: the released chain is decided, kept by the job of {PARENT}, or blocked "
                                     "with the message of a run, under a record with a hash")
                for target in entry["targets_stated"]:
                    for chain in (CHAIN_SDK, CHAIN_PROJECT):
                        row = rows.get(row_id(name, tag, target, chain))
                        if row is None:
                            raise SweepError(f"{name} {tag}: the chain {chain} has no row at the target {target}")
                        if row["baseline_record_sha256"] != base["record_sha256"]:
                            raise SweepError(f"{name} {tag}: the row {row['id']} names another record of the baseline than "
                                             "that of its entry")
                        if chain == CHAIN_SDK and (row["state"] == "blocked") != (base["state"] == "blocked"):
                            raise SweepError(f"{name} {tag}: the row {row['id']} and the record of its entry differ in "
                                             "whether the released chain decided")
            for pair in cell["pairs"]:
                again = check_pair(rows[pair["first"]], rows[pair["second"]])
                if any(pair[key] != again[key] for key in again):
                    raise SweepError(f"{name}: the pair {pair['first']} and {pair['second']} is not the one that its rows "
                                     "form")
            blocked = {row["entry"]["tag"] for row in rows.values() if row["chain"] == CHAIN_SDK and row["state"] == "blocked"}
            if any(rows[pair["second"]]["entry"]["tag"] in blocked for pair in cell["pairs"]):
                raise SweepError(f"{name}: a row of this project's chain is paired at an entry at which the released chain "
                                 "is blocked")
    except (KeyError, TypeError) as error:
        raise SweepError(f"the record of the sweep is incomplete: {error!r}") from None
    return record


def check(action, *errors):
    """The message of the refusal that an action raises, or None where it raises none."""
    try:
        action()
    except (SweepError, sb.BaselineError, dm.DomainError, ws.WorkshopError) + tuple(errors) as error:
        return str(error)
    return None


__all__ = ["SweepError", "check_study", "entries_of", "doppler_cell_hz", "windows_of", "targets_of", "doppler_window",
           "parse_refusal", "answer_of", "corrections_of", "check_corrections", "resolution_of", "import_windows",
           "counts_of",
           "at_target", "alerts_at_target", "separation", "check_entry", "check_row", "check_pair", "pair_table",
           "shortest", "check_record", "planned_cells"]
