"""Demonstration scorecard: releases, completions, decisions and truth joined after a run (Sprint 4.2, selector demo_scorecard).

A paced arm of Sprint 4.1 leaves four kinds of records, each written by the side that knew it:

  pacing/releases.jsonl   what the receiver was offered and when: one line per opportunity
  radio/radio.jsonl       what the decoder did with it: one record per transport block
  decisions.jsonl         what a sensor published: one line per answer of its window stream
  the episode set         what was there: the label and the position of the target. Evaluator-only

This module joins them offline and reduces the join to counts with their denominators. It reads
no file and no clock: a caller hands it the lines of verified outputs, and every rule below is a
function of those lines alone.

  Radio      A job is one release: the tap of one grid and its decodes. Its deadline is its
             scheduled release plus the allowance its run was configured with, and the deadline
             is inclusive. A release that was skipped and a job that never finished miss it. A
             transport block counts as decoded only when the evaluator found its bytes equal to
             the original ones: a CRC pass with other bytes is a correctness failure, whatever
             the receiver wrote. Goodput is correct payload bits over a stated time base.
  Sensing    An opportunity is one declared window: what the offered schedule and the
             specification of a branch give before the run. Every declared window ends in one of
             five states: timely, late, dropped, invalid, missing. Latency runs from the first
             contributing sample to the publication of the decision, through the clock map the
             levels name. Only a timely positive of a target-present window is a success. A
             positive of a target-absent window is a false alert whenever it was published.
  Clock map  The radio clock of a record is T_c from slot 0 of its epoch, the host clock is the
             monotonic clock of the run. release_is_slot_end ties them: the release of an
             opportunity is the instant its slot has ended on the air, which is when a receiver
             holds the whole grid. Sprint 4.1 named the opposite map, release_is_slot_start, for
             its figures from the release of the first slot. Under that map the receiver decodes
             a slot before its samples exist, and a decision of the accepted run is published
             about 93 us before its last contributing sample: the reduction refuses it as a
             negative latency. The interval from the release of the first slot to the decision is
             still reported, map-free, so that the figures of Sprint 4.1 can be read back.
  Parts      A latency is cut at consecutive marks of one clock, so its parts never overlap and
             add up to it exactly: the acquisition, which the schedule fixes, the rest of the
             last slot, the receiver's work up to the ready record, the publication, the ring,
             and the stages of the sensor. The PUSCH service time of the last slot overlaps
             those parts and is never added to them.
  Band       The frozen threshold is the logit of a validation window, and the receiver's own
             estimate differs between two decodes of one grid (Sprint 5.2). A window whose logit
             lies within the declared band of the threshold is counted by the decision that was
             published, is counted again under in_band, and every count of positives carries the
             bounds it could take if each window of the band had decided the other way.
  Cold       The first use of a receiver is a decode of the lead-in and no release. A join by key
             over pacing/lead_in.jsonl and pacing/releases.jsonl would count an opportunity
             twice: a line of the lead-in is refused as a release, and so is a second line under
             one key. The cold start is its own row, and a run without a lead-in is labeled cold
             and is never pooled with one that has it.

Nothing here is a grade. Deadlines and the allowance carry their status, "proposed" until Sprint
4.6 calibrates them. A count without an eligible case is reported as undefined, never as zero or
one. The independent reduction of the same raw files is evaluation/recount.py, which shares no
code with this module. Standard library only.
"""

import hashlib
import json
import math

from ..sensing import pilot_ls as radio_clock

SCHEMA = "demo-scorecard/v1"
ARM_SCHEMA = "demo-scorecard-arm/v1"
ROWS_SCHEMA = "demo-rows/v1"
LEVELS_SCHEMA = "demo-service-levels/v1"
RELEASE_SCHEMA = "pace-release/v1"
LEAD_IN_SCHEMA = "pace-lead-in/v1"
RADIO_SCHEMA = "radio/v1"
RECORD_FILE = "demo_scorecard.json"
ARMS = ("dsp_only", "capture_only", "ai_only", "concurrent", "concurrent_reference")
# What the sensing of an arm was computed from. A standalone replay is never pooled with a live acquisition.
ACQUISITIONS = ("none", "live", "standalone_replay")
BRANCHES = ("cusense_like", "delay_doppler")
STATUSES = ("proposed", "calibrated")
# The terminal state of a declared window, and the statuses of a decision line that give each.
WINDOW_STATES = ("timely", "late", "dropped", "invalid", "missing")
SCORED = "ok"
GIVEN_UP = {"gap": "dropped", "stale": "dropped", "stale_skipped": "dropped", "invalid": "invalid"}
PROGRESS = ("insufficient_history",)
UNKEYED = ("rejected",)
# The terminal state of a job, and of a transport block.
JOB_STATES = ("within_allowance", "overrun", "skipped", "unfinished")
RELEASE_OUTCOMES = ("on_time", "late", "skipped")
OUTCOMES = ("decoded", "payload_mismatch", "crc_fail", "decoder_error", "timeout", "not_dispatched")
QUANTILES = {"p50": 500, "p95": 950, "p99": 990, "p999": 999}
BAND_RULES = ("as_published",)
CLOCK_MAPS = {
    "release_is_slot_end": "the offered release of an opportunity is the instant its slot has ended on the air, on "
                           "the host's monotonic clock: a receiver holds the whole grid of a slot when the slot is "
                           "over. A sample at radio time t of that slot lies at the release minus the time from t to "
                           "the end of the slot",
    "release_is_slot_start": "the offered release of an opportunity is the instant its slot begins: the map Sprint 4.1 "
                             "named. A sample at radio time t of that slot lies at the release plus the time from the "
                             "start of the slot to t. It is not causal for a receiver that decodes a slot at its "
                             "release, and a decision that precedes its last sample is refused",
    "ready_is_last_sample": "no receiver runs: a record is ready when its slot ends, and the host time at which the "
                            "last record of a window was ready stands for its last contributing sample. The map of a "
                            "standalone replay of buffered records (Sprint 3.6)",
}
LIVE_MAPS = ("release_is_slot_end", "release_is_slot_start")
SELECTION = "one prospectively selected window per realization: its last declared window, whatever became of it"
UNITS = {"marks": "ns on the host monotonic clock of the run", "intervals": "ns in a row, us in a statistic",
         "radio_time": "T_c from slot 0 of the epoch, 1 / (480000 * 4096) s", "position": "m on the scene grid",
         "goodput": "bit/s on the stated time base", "score": "logit"}
LEVEL_FIELDS = ("schema", "status", "clock_map", "radio", "sensing", "threshold_band")


class ScorecardError(ValueError):
    """A join is not possible as documented: a key twice, a time before its cause, a window nobody declared."""


# ---------------------------------------------------------------- numbers
def nearest_rank(values, permille):
    """The nearest-rank quantile: the smallest value with at least permille thousandths of the list at or below it."""
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[max(1, (permille * len(ordered) + 999) // 1000) - 1]


def resolves(count, permille):
    """Whether count samples resolve a quantile: one sample at least lies beyond it."""
    return count * (1000 - permille) >= 1000


def summary(values):
    """Count, mean, extremes and nearest-rank quantiles of durations in microseconds.

    Every quantile carries the sample count. p999 is stated only when the count resolves it, and
    resolved says for each quantile whether one sample at least lies beyond it. An empty list has
    no value: it is undefined, never zero.
    """
    values = [float(value) for value in values]
    made = {"count": len(values), "mean_us": None, "min_us": None, "max_us": None, "undefined": None}
    made.update({f"{name}_us": None for name in QUANTILES})
    made["resolved"] = {name: resolves(len(values), permille) for name, permille in QUANTILES.items()}
    if not values:
        made["undefined"] = "no sample"
        return made
    made.update(mean_us=sum(values) / len(values), min_us=min(values), max_us=max(values))
    for name, permille in QUANTILES.items():
        if name != "p999" or made["resolved"][name]:
            made[f"{name}_us"] = nearest_rank(values, permille)
    return made


def microseconds(values_ns):
    return [value / 1000.0 for value in values_ns]


def ratio(numerator, denominator, of):
    """A count over its denominator. Without an eligible case the value is undefined."""
    if type(numerator) is not int or type(denominator) is not int or numerator < 0 or denominator < 0 \
            or numerator > denominator:
        raise ScorecardError(f"{numerator} of {denominator} {of} is no count over its denominator")
    return {"numerator": numerator, "denominator": denominator, "of": of,
            "value": numerator / denominator if denominator else None,
            "undefined": None if denominator else f"no eligible case: 0 {of}"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _integer(value, name, low=0):
    if type(value) is not int or value < low:
        raise ScorecardError(f"{name} must be an integer of at least {low}")
    return value


# ---------------------------------------------------------------- service levels
def check_levels(levels):
    """The deadlines, the allowance, the clock map and the band a scorecard is reduced with.

    They are declared before a run is read and carry one status: "proposed" until Sprint 4.6
    derives them from measurements, then "calibrated".
    """
    if not isinstance(levels, dict) or set(levels) != set(LEVEL_FIELDS) or levels["schema"] != LEVELS_SCHEMA:
        raise ScorecardError(f"service levels are a {LEVELS_SCHEMA} object with exactly {', '.join(LEVEL_FIELDS)}")
    if levels["status"] not in STATUSES:
        raise ScorecardError('the status of service levels is "proposed" or "calibrated"')
    if levels["clock_map"] not in CLOCK_MAPS:
        raise ScorecardError(f"unknown clock map {levels['clock_map']!r}: " + ", ".join(CLOCK_MAPS))
    radio, sensing, band = levels["radio"], levels["sensing"], levels["threshold_band"]
    if not isinstance(radio, dict) or set(radio) != {"allowance_us"}:
        raise ScorecardError("radio levels name exactly allowance_us")
    _integer(radio["allowance_us"], "radio.allowance_us", 1)
    if not isinstance(sensing, dict) or not sensing or set(sensing) - set(BRANCHES):
        raise ScorecardError("sensing levels name a deadline for one or more of: " + ", ".join(BRANCHES))
    for branch, item in sensing.items():
        if not isinstance(item, dict) or set(item) != {"deadline_us"}:
            raise ScorecardError(f"the sensing level of {branch} names exactly deadline_us")
        _integer(item["deadline_us"], f"sensing.{branch}.deadline_us", 1)
    if not isinstance(band, dict) or set(band) != {"logit", "rule"} or band["rule"] not in BAND_RULES:
        raise ScorecardError("threshold_band names its width as a logit and its rule: " + ", ".join(BAND_RULES))
    if isinstance(band["logit"], bool) or not isinstance(band["logit"], (int, float)) or not band["logit"] >= 0 \
            or not math.isfinite(band["logit"]):
        raise ScorecardError("threshold_band.logit is a finite number that is not negative")
    return levels


def levels_sha256(levels):
    return sha256_of(check_levels(levels))


# ---------------------------------------------------------------- clock map
def tc_ns(tc):
    """A span of the radio clock in nanoseconds: tc * 10**9 / (480000 * 4096), rounded half up."""
    return (tc * 3125 + 3072) // 6144


def sample_ns(clock_map, scs_khz, release_ns, absolute_slot, t_tc):
    """The host time of a sample of the radio clock inside the slot of one released opportunity."""
    begins = radio_clock.slot_start_tc(scs_khz, absolute_slot)
    ends = radio_clock.slot_start_tc(scs_khz, absolute_slot + 1)
    if type(t_tc) is not int or not begins <= t_tc <= ends:
        raise ScorecardError(f"the radio time {t_tc!r} does not lie in slot {absolute_slot}, which runs from "
                             f"{begins} to {ends} T_c")
    if clock_map == "release_is_slot_end":
        return release_ns - tc_ns(ends - t_tc)
    if clock_map == "release_is_slot_start":
        return release_ns + tc_ns(t_tc - begins)
    raise ScorecardError(f"the clock map {clock_map!r} places no sample by a release")


# ---------------------------------------------------------------- radio
def classify(outcome, crc_ok, equal):
    """The outcome an evaluator gives a transport block from the decoder's CRC flag and its own byte comparison.

    A block that was not dispatched, timed out or failed in the decoder keeps the receiver's
    outcome: none of them delivered bytes. Otherwise the CRC flag decides, and a CRC pass counts
    as decoded only with every byte equal to the original block.
    """
    if outcome in ("not_dispatched", "timeout", "decoder_error"):
        return outcome
    if not crc_ok:
        return "crc_fail"
    return "decoded" if equal else "payload_mismatch"


def _lead_in_rows(lead_in, releases, named):
    """The decodes of a lead-in, apart from every release: [{sequence, key, backend, outcome, service_us}]."""
    offered = {line["opportunity_id"] for line in releases}
    rows = []
    for position, line in enumerate(lead_in):
        if not isinstance(line, dict) or line.get("schema") != LEAD_IN_SCHEMA:
            raise ScorecardError(f"line {position} of the lead-in is no {LEAD_IN_SCHEMA} line")
        if line["opportunity_id"] not in offered:
            raise ScorecardError(f"the lead-in repeats {line['opportunity_id']}, which the schedule does not offer")
        for decode in line["decodes"]:
            rows.append({"sequence": line["sequence"], "opportunity_id": line["opportunity_id"], "key": decode["key"],
                         "backend": decode["backend"], "issued": bool(line["issued"]), "outcome": decode["outcome"],
                         "service_us": decode["service_us"], "t_start_ns": decode["t_start_ns"],
                         "t_callback_ns": decode["t_callback_ns"]})
    if named is not None and len(lead_in) != named["releases"]:
        raise ScorecardError(f"the report names a lead-in of {named['releases']} decodes, and {len(lead_in)} lines "
                             "were given")
    return rows


def reduce_radio(pacing, releases, records, checked=None, lead_in=()):
    """The radio side of one paced run as rows: one per job and one per transport block.

    pacing is the pace-report/v1 object of the run, releases the lines of pacing/releases.jsonl,
    records the radio/v1 records and lead_in the lines of pacing/lead_in.jsonl, which are no
    releases. checked maps the key of a block to what the evaluator found when it compared the
    decoded bytes with the original ones: {"original_bytes", "original_sha256", "decoded_sha256",
    "equal"}. Without it no byte was checked, and the rows say so.

    Refused, each as a ScorecardError: a key that is listed twice, a line of the lead-in among
    the releases, a release whose decode has no radio record, a radio record that no release
    names, a job that started before its release or ended before it started, and a lead-in the
    report does not name.
    """
    if not isinstance(pacing, dict) or type(pacing.get("allowance_us")) is not int or pacing["allowance_us"] < 1:
        raise ScorecardError("a paced run names its processing allowance in microseconds")
    allowance = pacing["allowance_us"] * 1000
    named = pacing.get("lead_in")
    if (named is None) != (not lead_in):
        raise ScorecardError("the report names a lead-in exactly when the lines of one are given: a run without a "
                             "lead-in is a cold run")
    by_key = {}
    for record in records:
        if not isinstance(record, dict) or record.get("schema") != RADIO_SCHEMA:
            raise ScorecardError(f"a radio record is no {RADIO_SCHEMA} record")
        if record["key"] in by_key:
            raise ScorecardError(f"duplicate key: the radio record {record['key']} is listed twice")
        by_key[record["key"]] = record
    jobs, blocks, seen, used = [], [], set(), set()
    for position, line in enumerate(releases):
        if not isinstance(line, dict) or line.get("schema") != RELEASE_SCHEMA:
            said = line.get("schema") if isinstance(line, dict) else None
            raise ScorecardError(f"line {position} of the releases is no {RELEASE_SCHEMA} line"
                                 + (": a decode of the lead-in is no release, and joined as one it would count its "
                                    "opportunity twice" if said == LEAD_IN_SCHEMA else ""))
        name, outcome = line["opportunity_id"], line["outcome"]
        if name in seen:
            raise ScorecardError(f"duplicate key: the opportunity {name} is released twice. A decode of the lead-in "
                                 "carries the key of the opportunity it repeats and is no release")
        seen.add(name)
        if outcome not in RELEASE_OUTCOMES:
            raise ScorecardError(f"release {position} has the unknown outcome {outcome!r}")
        release, start, done = line["t_release_ns"], line["t_start_ns"], line["t_done_ns"]
        deadline = release + allowance
        if outcome == "skipped":
            state = "skipped"
        elif start is None or start < release:
            raise ScorecardError(f"negative latency: the job of {name} started "
                                 f"{'at no time' if start is None else f'{release - start} ns before its release'}")
        elif done is None:
            state = "unfinished"
        elif done < start:
            raise ScorecardError(f"negative latency: the job of {name} ended {start - done} ns before it started")
        else:
            state = "within_allowance" if done <= deadline else "overrun"
        jobs.append({"sequence": line["sequence"], "opportunity_id": name,
                     "opportunity_key": radio_clock.opaque_key(name), "sfn": line["sfn"], "slot": line["slot"],
                     "offset_us": line["offset_us"], "outcome": outcome, "state": state, "overrun": bool(line["overrun"]),
                     "t_release_ns": release, "t_deadline_ns": deadline, "t_ready_ns": line["t_ready_ns"],
                     "t_start_ns": start, "t_done_ns": done, "blocks": len(line["decodes"])})
        for decode in line["decodes"]:
            key = decode["key"]
            if key in used:
                raise ScorecardError(f"duplicate key: two releases name the decode {key}")
            used.add(key)
            record = by_key.get(key)
            if record is None:
                raise ScorecardError(f"the release of {name} names the decode {key}, and no radio record has that key")
            if record["opportunity_id"] != name or record["backend"] != decode["backend"]:
                raise ScorecardError(f"the radio record {key} belongs to another opportunity or backend than the "
                                     "release that names it")
            began, called = decode["t_start_ns"], decode["t_callback_ns"]
            if called is not None and (began is None or called < began):
                raise ScorecardError(f"negative latency: the decode {key} called back before it started")
            if began is not None and began < release:
                raise ScorecardError(f"negative latency: the decode {key} started {release - began} ns before the "
                                     "release of its job")
            service = record["timing"]["service_us"]
            if service is not None and service < 0:
                raise ScorecardError(f"negative latency: the decode {key} names a service time of {service} us")
            crc_ok = bool(record["crc_ok"])
            found = None if checked is None else checked.get(key)
            if checked is not None and found is None:
                raise ScorecardError(f"the evaluator compared no bytes for the decode {key}")
            if found is None:
                equal, compared = bool(record["payload_match"]), False
            else:
                compared = crc_ok and found.get("decoded_sha256") is not None
                if crc_ok and not compared:
                    raise ScorecardError(f"the decode {key} passed its CRC, and the evaluator was given no bytes of it")
                equal = bool(found["equal"]) if compared else False
            evaluated = classify(record["outcome"], crc_ok, equal)
            size = record["tb"]["bytes"] if found is None else found["original_bytes"]
            path = record["path"] if isinstance(record["path"], dict) else {}
            blocks.append({
                "key": key, "backend": record["backend"], "opportunity_id": name, "sequence": line["sequence"],
                "grant_id": record["grant_id"], "outcome": record["outcome"], "evaluated": evaluated, "crc_ok": crc_ok,
                "payload_match": equal, "bytes": size, "compared": compared,
                "consistent": evaluated == record["outcome"] and equal == bool(record["payload_match"])
                and size == record["tb"]["bytes"],
                "correctness_failure": crc_ok and not equal, "service_us": service,
                "first_use": bool(record["timing"].get("first_use")), "resident": path.get("executed") == "resident",
                "retry": record["retry"], "t_start_ns": began, "t_callback_ns": called,
                "within_allowance": called is not None and called <= deadline,
                "decoded_sha256": record["decoded_sha256"] if found is None else found.get("decoded_sha256"),
                "original_sha256": None if found is None else found["original_sha256"]})
    unnamed = sorted(set(by_key) - used)
    if unnamed:
        raise ScorecardError(f"the radio record {unnamed[0]} is named by no release: {len(unnamed)} record(s) lie "
                             "outside the offered schedule")
    if not jobs:
        raise ScorecardError("a paced run offers at least one release")
    first, last = jobs[0], jobs[-1]
    return {"allowance_us": pacing["allowance_us"], "latest_start_us": pacing.get("latest_start_us"),
            "lead_in": None if named is None else {"releases": named["releases"], "lead_us": named["lead_us"]},
            "before_first_release_us": None if named is None else named.get("before_first_release_us"),
            "payload_checked": checked is not None, "jobs": jobs, "blocks": blocks,
            "lead_in_decodes": _lead_in_rows(list(lead_in), releases, named),
            "time_base_ns": last["t_deadline_ns"] - first["t_release_ns"],
            "schedule_sha256": sha256_of([[job["offset_us"] for job in jobs], pacing["allowance_us"],
                                          pacing.get("latest_start_us")])}


# ---------------------------------------------------------------- declared windows
def declared_windows(opportunities, scs_khz, period_slots, slots_in_period, periods=1, hop=1):
    """The windows that an offered schedule and the specification of a branch declare, before any run.

    opportunities are those of a channel plan, in its order, each with realization_id, sfn, slot
    and opportunity_id. A window of the cuSense-like branch is one period: the slots of
    slots_in_period. A window of the delay-Doppler branch spans periods periods and the next one
    ends hop periods later, counted from the first period of its realization that holds one of
    those slots, as its stream counts. A window is declared only when the schedule offers every
    opportunity it needs.
    Returns [{"episode", "index", "opportunities"}] with the opaque keys that records carry.
    """
    for value, name in ((period_slots, "period_slots"), (periods, "periods"), (hop, "hop")):
        _integer(value, name, 1)
    if not slots_in_period or any(type(slot) is not int or not 0 <= slot < period_slots for slot in slots_in_period):
        raise ScorecardError("the slots of a window lie inside its period")
    clock, held, order = radio_clock.SlotClock(), {}, []
    for item in opportunities:
        try:
            name = item["realization_id"]
            slot = clock.absolute_slot(name, scs_khz, item["sfn"], item["slot"])
            key = radio_clock.opaque_key(item["opportunity_id"])
        except (KeyError, TypeError, AttributeError) as error:
            raise ScorecardError(f"an opportunity names no realization, frame, slot or identifier: {error!r}") from None
        if name not in held:
            held[name] = {}
            order.append(name)
        period, place = divmod(slot, period_slots)
        if (period, place) in held[name]:
            raise ScorecardError(f"duplicate key: the realization {name} is offered slot {slot} twice")
        held[name][(period, place)] = key
    made = []
    for name in order:
        offered = held[name]
        present = sorted({period for period, place in offered if place in slots_in_period})
        if not present:
            continue
        last = present[0] + periods - 1
        while last <= present[-1]:
            wanted = [(period, place) for period in range(last - periods + 1, last + 1) for place in slots_in_period]
            if all(place in offered for place in wanted):
                made.append({"episode": radio_clock.opaque_key(name), "index": last,
                             "opportunities": [offered[place] for place in wanted]})
            last += hop
    return made


# ---------------------------------------------------------------- sensing
def window_index(window):
    """The index of a window in its realization: its period, or the last period of a window of several."""
    return window["period"] if "period" in window else window["last_period"]


def partition(marks, what, clock_map):
    """Cut a latency at consecutive marks of one clock. Returns ({part: ns}, total ns).

    marks is [(part, ns or None)]: the first entry is the start, every other one ends the part
    it names. A mark without a time joins its part to the next one. The parts never overlap and
    add up to the total. A mark before the one ahead of it is a negative latency.
    """
    kept = [(name, at) for name, at in marks if at is not None]
    if len(kept) < 2:
        raise ScorecardError(f"{what} names fewer than two marks: no latency follows")
    parts, before, origin = {}, kept[0][1], kept[0][0]
    for name, at in kept[1:]:
        if at < before:
            raise ScorecardError(f"negative latency: {what} has the mark {name} {before - at} ns before {origin}, "
                                 f"under the clock map {clock_map}")
        parts[name] = at - before
        before, origin = at, name
    return parts, before - kept[0][1]


def _stage_marks(line, native):
    """The marks behind the publication of the last record of a window, in the order they are taken."""
    if native:
        marks = line.get("marks") or {}
        return [("ring", marks.get("t_notify_ns")), ("hold", marks.get("t_submit_ns")), ("ingest", marks.get("t_ingest_ns")),
                ("kernels", marks.get("t_kernels_ns")), ("engine", marks.get("t_engine_ns")),
                ("collect", line["t_decision_ns"])]
    answered = line.get("t_window_ns", line.get("t_features_ns"))
    return [("front_end", answered), ("model", line["t_decision_ns"])]


def reduce_sensing(branch, decisions, declared, deadline_ns, clock_map, scs_khz, jobs=None, truth=None, band=None):
    """One sensing branch of one run as rows: one per declared window, each in exactly one state.

    decisions are the lines of a verified sensor output, declared the windows of
    declared_windows(), jobs the job rows of the receiver beside the sensor, and truth the
    evaluator-only table {episode key: {"label", "pair", "positions": {opportunity key: [x, y]}}}.
    Without truth a window has no label, and no presence count follows from it.

    A scored window is timely when its decision was published no later than deadline_ns after
    its first contributing sample: the deadline is inclusive. Refused, each as a ScorecardError:
    two terminal lines of one window, a decision of a window that was not declared, a scored
    window that names other observations than its declaration, a scored decision without a
    publication time, and a mark that lies before its cause.
    """
    if branch not in BRANCHES:
        raise ScorecardError(f"unknown branch {branch!r}: " + ", ".join(BRANCHES))
    if clock_map not in CLOCK_MAPS:
        raise ScorecardError(f"unknown clock map {clock_map!r}")
    live = clock_map in LIVE_MAPS
    if live and jobs is None:
        raise ScorecardError(f"the clock map {clock_map} places a sample by the release of its slot: it needs the jobs "
                             "of the receiver")
    _integer(deadline_ns, "a sensing deadline in ns", 1)
    by_job = {job["opportunity_key"]: job for job in jobs or []}
    terminal, counts = {}, {"lines": 0, "progress": 0, "unkeyed": 0, "stage_budget_late": 0}
    for line in decisions:
        counts["lines"] += 1
        status, window = line["status"], line.get("window")
        if status in PROGRESS:
            counts["progress"] += 1
            continue
        if status in UNKEYED or window is None:
            counts["unkeyed"] += 1
            continue
        if status != SCORED and status not in GIVEN_UP:
            raise ScorecardError(f"a decision line has the unknown status {status!r}")
        key = (window["episode"], window_index(window))
        if key in terminal:
            raise ScorecardError(f"duplicate key: the window {key[0]}/{key[1]} has two terminal decisions")
        terminal[key] = line
    wanted = {}
    for item in declared:
        key = (item["episode"], item["index"])
        if key in wanted:
            raise ScorecardError(f"duplicate key: the window {key[0]}/{key[1]} is declared twice")
        wanted[key] = item
    strangers = sorted(set(terminal) - set(wanted))
    if strangers:
        raise ScorecardError(f"the window {strangers[0][0]}/{strangers[0][1]} has a decision and was not declared: "
                             f"{len(strangers)} decision(s) belong to no opportunity of the offered schedule")
    last_of = {}
    for episode, index in wanted:
        last_of[episode] = max(last_of.get(episode, index), index)
    rows = []
    for key, item in wanted.items():
        episode, index = key
        known = None if truth is None else truth.get(episode)
        if truth is not None and known is None:
            raise ScorecardError(f"the window {episode}/{index} belongs to a realization the truth table does not hold")
        line = terminal.get(key)
        row = {"branch": branch, "episode": episode, "index": index, "state": "missing", "status": None, "reason": None,
               "label": None if known is None else int(known["label"]), "pair": None if known is None else known.get("pair"),
               "selected": index == last_of[episode], "present": None, "logit": None, "threshold_logit": None,
               "margin": None, "in_band": False, "input_sha256": None, "deadline_ns": deadline_ns, "latency_ns": None,
               "acquisition_ns": None, "post_window_ns": None, "parts_ns": None, "release_to_decision_ns": None,
               "from_last_release_ns": None, "after_radio_ns": None, "boundary_ns": None, "clock_residual_ns": None,
               "t_first_sample_ns": None, "t_last_sample_ns": None, "t_decision_ns": None, "position_m": None,
               "truth_m": None, "error_m": None, "smoothed_error_m": None, "kalman_error_m": None}
        if line is None:
            rows.append(row)
            continue
        row.update(status=line["status"], reason=line.get("reason"))
        if line["status"] != SCORED:
            row["state"] = GIVEN_UP[line["status"]]
            rows.append(row)
            continue
        name = f"the window {episode}/{index}"
        named = [entry["opportunity"] for entry in line["contributing"]]
        if named != item["opportunities"]:
            raise ScorecardError(f"{name} was scored from other observations than its declaration names")
        decided = line["t_decision_ns"]
        if type(decided) is not int:
            raise ScorecardError(f"{name} is scored and names no publication time: it is no live decision")
        time, native = line["time"], line.get("runtime") == "native"
        radio_span = tc_ns(time["t_last_sample"] - time["t_first_sample"])
        if live:
            first, last = by_job.get(named[0]), by_job.get(named[-1])
            if first is None or last is None or first["state"] == "skipped" or last["state"] == "skipped":
                raise ScorecardError(f"{name} is scored and names a release that did not run")
            began = sample_ns(clock_map, scs_khz, first["t_release_ns"], line["contributing"][0]["absolute_slot"],
                              time["t_first_sample"])
            ended = sample_ns(clock_map, scs_khz, last["t_release_ns"], line["contributing"][-1]["absolute_slot"],
                              time["t_last_sample"])
            marks = [("first_sample", began), ("acquisition", ended)]
            if clock_map == "release_is_slot_end":
                marks.append(("slot_remainder", last["t_release_ns"]))
            marks += [("receiver", line["t_ready_ns"]), ("publication", line["t_publish_ns"])]
            row.update(release_to_decision_ns=decided - first["t_release_ns"],
                       from_last_release_ns=decided - last["t_release_ns"],
                       after_radio_ns=None if last["t_done_ns"] is None else decided - last["t_done_ns"])
        else:
            ended = line["t_ready_ns"]
            if type(ended) is not int:
                raise ScorecardError(f"{name} names no time at which its last record was ready")
            began = ended - radio_span
            marks = [("first_sample", began), ("acquisition", ended), ("publication", line["t_publish_ns"])]
        parts, latency = partition(marks + _stage_marks(line, native), name, clock_map)
        if sum(parts.values()) != latency or latency != decided - began:
            raise ScorecardError(f"{name}: the parts of its latency do not add up to it")
        notified = (line.get("marks") or {}).get("t_notify_ns") if native else None
        score, verdict = line["score"], line["decision"]
        margin = score["logit"] - verdict["threshold_logit"]
        row.update(state="timely" if latency <= deadline_ns else "late", present=bool(verdict["present"]),
                   logit=score["logit"], threshold_logit=verdict["threshold_logit"], margin=margin,
                   in_band=band is not None and abs(margin) <= band, input_sha256=line["input"]["sha256"],
                   latency_ns=latency, acquisition_ns=ended - began, post_window_ns=decided - ended, parts_ns=parts,
                   boundary_ns=None if notified is None else decided - notified,
                   clock_residual_ns=(ended - began) - radio_span, t_first_sample_ns=began, t_last_sample_ns=ended,
                   t_decision_ns=decided)
        if (line.get("deadline") or {}).get("outcome") == "late":
            counts["stage_budget_late"] += 1
        location = line.get("location")
        if location is not None:
            row["position_m"] = [float(value) for value in location["position_m"]]
            if known is not None and row["label"] == 1:
                place = (known.get("positions") or {}).get(named[-1])
                if place is None:
                    raise ScorecardError(f"{name} ends at an opportunity for which the truth table holds no position")
                row["truth_m"] = [float(value) for value in place]
                row["error_m"] = math.dist(row["position_m"], row["truth_m"])
                smoothed = line.get("smoothed")
                if smoothed is not None:
                    # The smoothing stage is optional, and so is the filter behind the mean of the maps.
                    row["smoothed_error_m"] = math.dist(smoothed["position_m"], row["truth_m"])
                    if smoothed.get("kalman_position_m") is not None:
                        row["kalman_error_m"] = math.dist(smoothed["kalman_position_m"], row["truth_m"])
        rows.append(row)
    return {"branch": branch, "deadline_ns": deadline_ns, "clock_map": clock_map, "band_logit": band,
            "labeled": truth is not None, "lines": counts, "rows": rows}


# ---------------------------------------------------------------- one run
def check_account(stream, account):
    """Where the observations of one stream ended: {"eligible", "ended": {state: n}, "after_publication": {state: n}}."""
    try:
        eligible, ended, after = account["eligible"], dict(account["ended"]), dict(account["after_publication"])
        published = ended["published"]
        numbers = [eligible, *ended.values(), *after.values()]
    except (KeyError, TypeError) as error:
        raise ScorecardError(f"the account of the stream {stream} is incomplete: {error!r}") from None
    if any(type(value) is not int or value < 0 for value in numbers):
        raise ScorecardError(f"the account of the stream {stream} holds a value that is no count")
    return {"stream": stream, "eligible": eligible, "ended": ended, "after_publication": after,
            "balanced": eligible == sum(ended.values()) and published == sum(after.values())}


def reduce_arm(label, arm, acquisition, levels, radio=None, observations=None, sensing=(), identity=None):
    """The reduction of one launch of one arm: a demo-rows/v1 object.

    radio is the result of reduce_radio() or None for an arm without a receiver, observations
    maps a stream to its account, sensing lists the results of reduce_sensing(), and identity
    holds what two runs must share before they are pooled: the sharing label, the runtime, the
    artifact, the fault. The allowance of the levels must be the one the run was configured
    with, and every branch must have been reduced with the deadline, the map and the band of
    the levels.
    """
    check_levels(levels)
    if arm not in ARMS or acquisition not in ACQUISITIONS:
        raise ScorecardError(f"unknown arm {arm!r} or acquisition {acquisition!r}")
    if radio is not None and radio["allowance_us"] != levels["radio"]["allowance_us"]:
        raise ScorecardError(f"the run {label} was configured with an allowance of {radio['allowance_us']} us, and the "
                             f"levels name {levels['radio']['allowance_us']} us: a job is graded against its own "
                             "allowance")
    if (acquisition == "none") != (not sensing):
        raise ScorecardError(f"the run {label} names the acquisition {acquisition} and {len(list(sensing))} branches")
    if acquisition == "live" and radio is None:
        raise ScorecardError(f"the run {label} is a live acquisition without a receiver")
    branches = {}
    for item in sensing:
        branch = item["branch"]
        wanted = levels["sensing"].get(branch)
        expected = "ready_is_last_sample" if acquisition == "standalone_replay" else levels["clock_map"]
        if branch in branches or wanted is None or item["deadline_ns"] != wanted["deadline_us"] * 1000 \
                or item["clock_map"] != expected or item["band_logit"] != levels["threshold_band"]["logit"]:
            raise ScorecardError(f"the branch {branch} of the run {label} was not reduced once, with the deadline, the "
                                 "clock map and the band of the levels")
        branches[branch] = item
    accounts = {stream: check_account(stream, account) for stream, account in sorted((observations or {}).items())}
    return {"schema": ROWS_SCHEMA, "label": label, "arm": arm, "acquisition": acquisition, "levels": levels,
            "levels_sha256": levels_sha256(levels), "cold": radio is not None and radio["lead_in"] is None,
            "radio": radio, "observations": accounts, "sensing": branches, "identity": dict(identity or {})}


def pooling_problems(rows):
    """Why some runs cannot be reduced as one. An empty list: they offer one schedule under one set of conditions."""
    first, found = rows[0], []
    labels = [item["label"] for item in rows]
    if len(set(labels)) != len(labels):
        found.append("a run is listed twice")
    for item in rows[1:]:
        name = f"{item['label']} and {first['label']}"
        if (item["arm"], item["acquisition"]) != (first["arm"], first["acquisition"]):
            found.append(f"{name} are not runs of one arm and one acquisition")
        if item["levels_sha256"] != first["levels_sha256"]:
            found.append(f"{name} were not reduced with the same service levels")
        if (item["radio"] is None) != (first["radio"] is None):
            found.append(f"{name}: one has a receiver and the other has none")
        elif item["radio"] is not None:
            if item["radio"]["lead_in"] != first["radio"]["lead_in"]:
                found.append(f"{name}: a run without a lead-in is a cold run and is never pooled with a warm one, nor "
                             "are two runs of different lead-ins")
            if item["radio"]["schedule_sha256"] != first["radio"]["schedule_sha256"]:
                found.append(f"{name} were not offered the same schedule")
        if item["identity"] != first["identity"]:
            differing = sorted(key for key in set(item["identity"]) | set(first["identity"])
                               if item["identity"].get(key) != first["identity"].get(key))
            found.append(f"{name} differ in {', '.join(differing)}")
        if sorted(item["sensing"]) != sorted(first["sensing"]) or sorted(item["observations"]) != sorted(first["observations"]):
            found.append(f"{name} do not hold the same branches and streams")
    return found


# ---------------------------------------------------------------- the card
def _radio_card(rows):
    jobs = [job for item in rows for job in item["radio"]["jobs"]]
    blocks = [dict(block, run=item["label"]) for item in rows for block in item["radio"]["blocks"]]
    states = {state: sum(job["state"] == state for job in jobs) for state in JOB_STATES}
    released = [job for job in jobs if job["outcome"] != "skipped"]
    base_ns = sum(item["radio"]["time_base_ns"] for item in rows)
    backends = {}
    for name in sorted({block["backend"] for block in blocks}):
        mine = [block for block in blocks if block["backend"] == name]
        outcomes = {outcome: sum(block["evaluated"] == outcome for block in mine) for outcome in OUTCOMES}
        correct = [block for block in mine if block["evaluated"] == "decoded"]
        offered_bits, correct_bits = 8 * sum(block["bytes"] for block in mine), 8 * sum(block["bytes"] for block in correct)
        timed = [block for block in mine if block["service_us"] is not None and not block["first_use"]]
        backends[name] = {
            "scheduled": len(mine), "outcomes": outcomes,
            "crc_pass": ratio(sum(block["crc_ok"] for block in mine), len(mine), "scheduled transport blocks"),
            "payload_match": ratio(len(correct), len(mine), "scheduled transport blocks"),
            "correctness_failures": sum(block["correctness_failure"] for block in mine),
            "inconsistent_records": sum(not block["consistent"] for block in mine),
            "bytes_checked": sum(block["bytes"] for block in mine if block["compared"]),
            "bytes_matched": sum(block["bytes"] for block in correct if block["compared"]),
            "block_error_rate": ratio(len(mine) - len(correct), len(mine), "scheduled transport blocks"),
            "within_allowance": ratio(sum(block["within_allowance"] for block in mine), len(mine),
                                      "scheduled transport blocks"),
            "resident": sum(block["resident"] for block in mine),
            "unique_payloads": len({(block["run"], block["key"]) for block in correct}),
            "goodput": {"offered_bits": offered_bits, "correct_bits": correct_bits,
                        "offered_bit_s": 1e9 * offered_bits / base_ns if base_ns else None,
                        "goodput_bit_s": 1e9 * correct_bits / base_ns if base_ns else None,
                        "undefined": None if base_ns else "the time base is empty"},
            "service": summary([block["service_us"] for block in timed]),
            "service_left_out": {"first_use": sum(block["first_use"] for block in mine if block["service_us"] is not None),
                                 "why": "the first use of a processor inside a schedule, which only a cold run has"}}
    return {
        "allowance_us": rows[0]["radio"]["allowance_us"], "payload_checked": all(item["radio"]["payload_checked"] for item in rows),
        "deadline": "the scheduled release of a job plus the configured allowance, inclusive. A release that was skipped "
                    "and a job that never finished miss it and stay in the denominator",
        "jobs": {"offered": len(jobs), "released": len(released),
                 "outcomes": {outcome: sum(job["outcome"] == outcome for job in jobs) for outcome in RELEASE_OUTCOMES},
                 "states": states, "within_allowance": ratio(states["within_allowance"], len(jobs), "offered jobs"),
                 "misses": ratio(len(jobs) - states["within_allowance"], len(jobs), "offered jobs"),
                 "lateness": summary(microseconds(job["t_start_ns"] - job["t_release_ns"] for job in released)),
                 "release_to_done": summary(microseconds(job["t_done_ns"] - job["t_release_ns"] for job in released
                                                         if job["t_done_ns"] is not None))},
        "time_base": {"name": "offered_schedule", "seconds": base_ns / 1e9, "runs": len(rows),
                      "definition": "per run, from the first offered release to the last offered release plus the "
                                    "allowance, on the host monotonic clock; summed over the runs of a pool"},
        "unique_rule": "one payload per opportunity, backend and run: a block is counted once under its key, and no "
                       "retransmission exists on the staged harness (retry is 0 in every record)",
        "backends": backends}


def _presence_side(rows, label):
    mine = [row for row in rows if row["label"] == label]
    scored = [row for row in mine if row["state"] in ("timely", "late")]
    made = {"eligible": len(mine)}
    for state in ("timely", "late"):
        made[f"{state}_positive"] = sum(row["state"] == state and row["present"] for row in mine)
        made[f"{state}_negative"] = sum(row["state"] == state and not row["present"] for row in mine)
    for state in ("dropped", "invalid", "missing"):
        made[state] = sum(row["state"] == state for row in mine)
    made["scored"] = len(scored)
    return made, mine


def _bounds(count, could_leave, could_join):
    return {"as_published": count, "at_least": count - could_leave, "at_most": count + could_join}


def _presence_card(rows, opportunity):
    present, present_rows = _presence_side(rows, 1)
    absent, absent_rows = _presence_side(rows, 0)
    positives = absent["timely_positive"] + absent["late_positive"]
    negatives = absent["timely_negative"] + absent["late_negative"]
    present["timely_presence"] = ratio(present["timely_positive"], present["eligible"],
                                       f"eligible target-present {opportunity}s")
    absent.update(positive=positives, negative=negatives,
                  false_alert=ratio(positives, absent["eligible"], f"eligible target-absent {opportunity}s"),
                  false_alert_among_observed=ratio(positives, positives + negatives,
                                                   f"scored target-absent {opportunity}s"),
                  not_observed=ratio(absent["eligible"] - positives - negatives, absent["eligible"],
                                     f"eligible target-absent {opportunity}s"))

    def inside(side, state, decided):
        return sum(row["in_band"] and row["present"] is decided and (state is None or row["state"] == state)
                   for row in side)

    band = {"target_present": {"timely_positive_in_band": inside(present_rows, "timely", True),
                               "timely_negative_in_band": inside(present_rows, "timely", False),
                               "timely_positive": _bounds(present["timely_positive"], inside(present_rows, "timely", True),
                                                          inside(present_rows, "timely", False))},
            "target_absent": {"positive_in_band": inside(absent_rows, None, True),
                              "negative_in_band": inside(absent_rows, None, False),
                              "positive": _bounds(positives, inside(absent_rows, None, True),
                                                  inside(absent_rows, None, False))}}
    return {"opportunity": opportunity, "target_present": present, "target_absent": absent, "band": band,
            "unlabeled": sum(row["label"] is None for row in rows)}


def _position_card(rows):
    eligible = [row for row in rows if row["label"] == 1 and row["error_m"] is not None]

    def errors(field):
        values = sorted(row[field] for row in eligible if row[field] is not None)
        if not values:
            return {"eligible": 0, "mean_m": None, "median_m": None, "p90_m": None, "max_m": None,
                    "undefined": "no target-present window with a location"}
        return {"eligible": len(values), "mean_m": sum(values) / len(values), "median_m": nearest_rank(values, 500),
                "p90_m": nearest_rank(values, 900), "max_m": values[-1], "undefined": None}

    return {"unit": "m", "eligible": "scored windows of target-present realizations, whatever their presence decision "
                                     "and whether timely or late",
            "without_a_location": sum(row["label"] == 1 and row["error_m"] is None for row in rows),
            "raw": errors("error_m"), "smoothed": errors("smoothed_error_m"), "kalman": errors("kalman_error_m")}


def _sensing_card(branch, rows, parts):
    first = parts[0]
    scored = [row for row in rows if row["state"] in ("timely", "late")]
    states = {state: sum(row["state"] == state for row in rows) for state in WINDOW_STATES}
    names = []
    for row in scored:
        names += [name for name in row["parts_ns"] if name not in names]
    lines = {key: sum(item["lines"][key] for item in parts) for key in first["lines"]}
    selected = [row for row in rows if row["selected"]]
    residual = [abs(row["clock_residual_ns"]) for row in scored]
    return {
        "branch": branch, "labeled": all(item["labeled"] for item in parts),
        "deadline": {"us": first["deadline_ns"] / 1000.0, "ns": first["deadline_ns"], "inclusive": True,
                     "from": "the first contributing sample of the window", "to": "the publication of its decision"},
        "clock_map": first["clock_map"], "clock_map_definition": CLOCK_MAPS[first["clock_map"]],
        "windows": {"eligible": len(rows), "states": states, "scored": len(scored),
                    "timely": ratio(states["timely"], len(rows), "eligible windows"),
                    "statuses": {status: sum(row["status"] == status for row in rows)
                                 for status in sorted({row["status"] for row in rows if row["status"] is not None})}},
        "decision_lines": lines,
        "presence": {"windows": _presence_card(rows, "window"),
                     "episodes": dict(_presence_card(selected, "episode"), rule=SELECTION)},
        "band": {"logit": first["band_logit"], "in_band": sum(row["in_band"] for row in scored),
                 "rule": "a window whose logit lies within the band of the threshold is counted by the decision that "
                         "was published. It is counted again under in_band, and a count of positives states the "
                         "bounds it takes if every window of the band had decided the other way"},
        "latency": {"definition": "publication of the decision minus the first contributing sample, through the clock "
                                  "map; over the scored windows, timely and late",
                    "first_sample_to_decision": summary(microseconds(row["latency_ns"] for row in scored)),
                    "acquisition": summary(microseconds(row["acquisition_ns"] for row in scored)),
                    "post_window": summary(microseconds(row["post_window_ns"] for row in scored)),
                    "parts": {name: summary(microseconds(row["parts_ns"][name] for row in scored if name in row["parts_ns"]))
                              for name in names},
                    "parts_rule": "consecutive marks of one clock: the parts never overlap and add up to the latency "
                                  "of their window. The PUSCH service time of the last slot overlaps them and is not "
                                  "one of them",
                    "release_of_first_slot_to_decision": summary(microseconds(
                        row["release_to_decision_ns"] for row in scored if row["release_to_decision_ns"] is not None)),
                    "after_radio_job_of_last_slot": summary(microseconds(
                        row["after_radio_ns"] for row in scored if row["after_radio_ns"] is not None)),
                    "sensor_boundary": summary(microseconds(
                        row["boundary_ns"] for row in scored if row["boundary_ns"] is not None)),
                    "largest_clock_residual_ns": max(residual, default=None)},
        "position": _position_card(rows)}


def cold_start(rows, without=None):
    """The cold start of the receiver, apart from every count and statistic of a schedule."""
    lead = rows[0]["radio"]["lead_in"]
    decodes = [decode for item in rows for decode in item["radio"]["lead_in_decodes"]]
    backends = sorted({block["backend"] for item in rows for block in item["radio"]["blocks"]})
    made = {"apart": lead is not None, "lead_in": lead, "runs": len(rows), "source": None, "by_decode": {},
            "decodes": len(decodes), "decoded": sum(decode["outcome"] == "decoded" for decode in decodes),
            "before_first_release": summary([item["radio"]["before_first_release_us"] for item in rows
                                             if item["radio"]["before_first_release_us"] is not None]),
            "first_release": {}, "first_use_in_schedule": 0, "in_statistics_of_the_schedule": 0,
            "loss_without_lead_in": without}
    for name in backends:
        firsts = [[block for block in item["radio"]["blocks"] if block["backend"] == name][:1] for item in rows]
        made["first_release"][name] = summary([blocks[0]["service_us"] for blocks in firsts
                                               if blocks and blocks[0]["service_us"] is not None])
        used = sum(block["first_use"] for item in rows for block in item["radio"]["blocks"] if block["backend"] == name)
        made["first_use_in_schedule"] += used
    if lead is None:
        cold = [block["service_us"] for item in rows for block in item["radio"]["blocks"]
                if block["first_use"] and block["service_us"] is not None]
        made.update(label="cold", source="radio/radio.jsonl: the release that was the first use of its processor",
                    first_use=summary(cold),
                    meaning="no lead-in: the first release of every run is the first use of its receiver. Its service "
                            "time is left out of the service statistics, the releases it cost are counted in the "
                            "schedule, and the run is never pooled with a warm one")
        return made
    for name in backends:
        made["by_decode"][name] = [
            summary([decode["service_us"] for decode in decodes
                     if decode["backend"] == name and decode["sequence"] == position and decode["service_us"] is not None])
            for position in range(lead["releases"])]
    made.update(label="warm", source="pacing/lead_in.jsonl",
                meaning="the first use of the receiver is a decode of the lead-in: it is no release, no radio record "
                        "and no sample of a statistic of the schedule. A line of the lead-in carries the key of the "
                        "opportunity it repeats and is refused as a release")
    return made


def flat_counts(card):
    """Every integer count of a card under one dotted name: what an independent reduction has to reproduce."""
    made = {}
    radio = card["radio"]
    if radio is not None:
        jobs = radio["jobs"]
        made["radio.releases.offered"], made["radio.releases.released"] = jobs["offered"], jobs["released"]
        for outcome, count in jobs["outcomes"].items():
            made[f"radio.releases.{outcome}"] = count
        for state, count in jobs["states"].items():
            made[f"radio.jobs.{state}"] = count
        for name, backend in radio["backends"].items():
            prefix = f"radio.tb.{name}"
            made[f"{prefix}.scheduled"] = backend["scheduled"]
            for outcome, count in backend["outcomes"].items():
                made[f"{prefix}.{outcome}"] = count
            made[f"{prefix}.crc_pass"] = backend["crc_pass"]["numerator"]
            made[f"{prefix}.within_allowance"] = backend["within_allowance"]["numerator"]
            for key in ("correctness_failures", "bytes_checked", "bytes_matched", "resident", "unique_payloads"):
                made[f"{prefix}.{key}"] = backend[key]
            made[f"{prefix}.offered_bits"] = backend["goodput"]["offered_bits"]
            made[f"{prefix}.correct_bits"] = backend["goodput"]["correct_bits"]
            made[f"{prefix}.service_samples"] = backend["service"]["count"]
        cold = card["cold_start"]
        made["radio.lead_in.decodes"], made["radio.lead_in.decoded"] = cold["decodes"], cold["decoded"]
        made["radio.first_use_in_schedule"] = cold["first_use_in_schedule"]
    for stream, account in card["observations"].items():
        made[f"observations.{stream}.eligible"] = account["eligible"]
        for state, count in list(account["ended"].items()) + list(account["after_publication"].items()):
            made[f"observations.{stream}.{state}"] = count
    for branch, sensing in card["sensing"].items():
        prefix = f"sensing.{branch}"
        made[f"{prefix}.windows.eligible"] = sensing["windows"]["eligible"]
        made[f"{prefix}.windows.scored"] = sensing["windows"]["scored"]
        for state, count in sensing["windows"]["states"].items():
            made[f"{prefix}.windows.{state}"] = count
        made[f"{prefix}.windows.in_band"] = sensing["band"]["in_band"]
        made[f"{prefix}.lines"] = sensing["decision_lines"]["lines"]
        for scope in ("windows", "episodes"):
            for side in ("target_present", "target_absent"):
                for key, value in sensing["presence"][scope][side].items():
                    if type(value) is int:
                        made[f"{prefix}.{scope}.{side}.{key}"] = value
        made[f"{prefix}.position.eligible"] = sensing["position"]["raw"]["eligible"]
    return made


def scorecard(rows, cold_without=None):
    """The scorecard of one arm from one run or from several pooled ones: a demo-scorecard-arm/v1 object.

    rows is a list of reduce_arm() results. Runs are pooled only when pooling_problems() finds
    nothing: one arm, one acquisition, one schedule, the same lead-in, the same levels and the
    same conditions. cold_without is what a schedule without a lead-in was measured to lose,
    carried beside the cold start of this card.
    """
    rows = list(rows)
    if not rows:
        raise ScorecardError("a scorecard is reduced from at least one run")
    problems = pooling_problems(rows)
    if problems:
        raise ScorecardError("the runs are not pooled: " + "; ".join(problems[:3]))
    first = rows[0]
    levels = first["levels"]
    radio = None if first["radio"] is None else _radio_card(rows)
    observations = {}
    for stream in first["observations"]:
        accounts = [item["observations"][stream] for item in rows]
        observations[stream] = {
            "eligible": sum(account["eligible"] for account in accounts),
            "ended": {state: sum(account["ended"].get(state, 0) for account in accounts)
                      for state in sorted({state for account in accounts for state in account["ended"]})},
            "after_publication": {state: sum(account["after_publication"].get(state, 0) for account in accounts)
                                  for state in sorted({state for account in accounts
                                                       for state in account["after_publication"]})},
            "balanced": all(account["balanced"] for account in accounts)}
    sensing = {branch: _sensing_card(branch, [row for item in rows for row in item["sensing"][branch]["rows"]],
                                     [item["sensing"][branch] for item in rows]) for branch in first["sensing"]}
    # A service level is stated with its status wherever it is applied: proposed values grade nothing.
    if radio is not None:
        radio["allowance_status"] = levels["status"]
    for found in sensing.values():
        found["deadline"]["status"] = levels["status"]
        found["band"]["status"] = levels["status"]
    card = {"schema": ARM_SCHEMA, "graded": False, "arm": first["arm"], "acquisition": first["acquisition"],
            "runs": [item["label"] for item in rows], "pooled": len(rows), "cold": first["cold"],
            "identity": first["identity"], "levels": levels, "levels_sha256": first["levels_sha256"],
            "units": UNITS,
            "clock": {"host": "the monotonic clock of the host: every release, mark and publication",
                      "radio": "T_c from slot 0 of the epoch: the first and the last contributing sample of a record",
                      "map": None if first["acquisition"] == "none" else
                      ("ready_is_last_sample" if first["acquisition"] == "standalone_replay" else levels["clock_map"])},
            "radio": radio, "observations": observations, "sensing": sensing,
            "cold_start": None if radio is None else cold_start(rows, cold_without)}
    card["reconciliation"] = reconcile(card)
    card["counts"] = flat_counts(card)
    return card


def reconcile(card):
    """Every relation that makes each declared opportunity count once, with both sides. problems: those that fail."""
    identities = []

    def same(name, left, right, relation="="):
        holds = left == right if relation == "=" else left >= right
        identities.append({"identity": name, "left": left, "relation": relation, "right": right, "holds": holds})

    radio = card["radio"]
    if radio is not None:
        jobs = radio["jobs"]
        same("offered releases = on time + late + skipped", jobs["offered"], sum(jobs["outcomes"].values()))
        same("offered jobs = within allowance + overrun + skipped + unfinished", jobs["offered"],
             sum(jobs["states"].values()))
        same("skipped releases = skipped jobs", jobs["outcomes"]["skipped"], jobs["states"]["skipped"])
        for name, backend in radio["backends"].items():
            same(f"{name}: scheduled transport blocks = offered releases", backend["scheduled"], jobs["offered"])
            same(f"{name}: scheduled transport blocks = the sum of their outcomes", backend["scheduled"],
                 sum(backend["outcomes"].values()))
            same(f"{name}: blocks that were not dispatched >= skipped releases", backend["outcomes"]["not_dispatched"],
                 jobs["outcomes"]["skipped"], ">=")
            same(f"{name}: CRC passes = decoded + payload mismatches", backend["crc_pass"]["numerator"],
                 backend["outcomes"]["decoded"] + backend["outcomes"]["payload_mismatch"])
            same(f"{name}: correctness failures = payload mismatches", backend["correctness_failures"],
                 backend["outcomes"]["payload_mismatch"])
    for stream, account in card["observations"].items():
        same(f"{stream}: eligible observations = the sum of where they ended", account["eligible"],
             sum(account["ended"].values()))
        same(f"{stream}: published observations = released + reclaimed + pending", account["ended"]["published"],
             sum(account["after_publication"].values()))
        if radio is not None and stream in ("o2", "o3"):
            same(f"{stream}: released jobs >= eligible observations", radio["jobs"]["released"], account["eligible"], ">=")
    for branch, sensing in card["sensing"].items():
        windows = sensing["windows"]
        same(f"{branch}: eligible windows = timely + late + dropped + invalid + missing", windows["eligible"],
             sum(windows["states"].values()))
        same(f"{branch}: scored windows = timely + late", windows["scored"],
             windows["states"]["timely"] + windows["states"]["late"])
        if sensing["labeled"]:
            sides = sensing["presence"]["windows"]
            same(f"{branch}: eligible windows = target-present + target-absent", windows["eligible"],
                 sides["target_present"]["eligible"] + sides["target_absent"]["eligible"])
            for side in ("target_present", "target_absent"):
                mine = sides[side]
                same(f"{branch}: eligible {side} windows = the sum of their seven outcomes", mine["eligible"],
                     sum(mine[key] for key in ("timely_positive", "timely_negative", "late_positive", "late_negative",
                                               "dropped", "invalid", "missing")))
    return {"identities": identities, "problems": [item["identity"] for item in identities if not item["holds"]]}


# ---------------------------------------------------------------- comparisons
def pair_blocks(first, second):
    """The transport blocks of two reductions of one offered schedule, joined by key: deterministic data.

    first and second are reduce_arm() results, as the arm with the tap off and an arm with the
    tap on. A block that both decoded must have the same decoded bytes, and both must have been
    offered the same original block. Returns the counts and the problems.
    """
    mine = {block["key"]: block for block in first["radio"]["blocks"]}
    theirs = {block["key"]: block for block in second["radio"]["blocks"]}
    joined = sorted(set(mine) & set(theirs))
    made = {"first": first["label"], "second": second["label"], "joined": len(joined),
            "only_first": len(set(mine) - set(theirs)), "only_second": len(set(theirs) - set(mine)),
            "both_decoded": 0, "equal_bytes": 0, "decoded_in_one": 0, "problems": []}
    for key in joined:
        a, b = mine[key], theirs[key]
        if a["original_sha256"] != b["original_sha256"] or a["bytes"] != b["bytes"]:
            made["problems"].append(f"{key}: the two runs were not offered the same block")
            continue
        decoded = (a["evaluated"] == "decoded", b["evaluated"] == "decoded")
        if all(decoded):
            made["both_decoded"] += 1
            if a["decoded_sha256"] is not None and a["decoded_sha256"] == b["decoded_sha256"]:
                made["equal_bytes"] += 1
            else:
                made["problems"].append(f"{key}: the two runs decoded different bytes")
        elif any(decoded):
            made["decoded_in_one"] += 1
    if made["only_first"] or made["only_second"]:
        made["problems"].append(f"{made['only_first'] + made['only_second']} block(s) are offered in one run only")
    return made


def compare_counts(card_counts, other, needed=()):
    """What differs between the integer counts of a card and those of another reduction of the same files.

    Every name that both hold must have the same value, and every name of needed must be held
    by both. Returns the differences as text: an empty list means exact agreement.
    """
    found = [f"{name}: {card_counts[name]} against {other[name]}" for name in sorted(set(card_counts) & set(other))
             if card_counts[name] != other[name] or type(card_counts[name]) is not int or type(other[name]) is not int]
    found += [f"{name}: not reduced by both" for name in needed if name not in card_counts or name not in other]
    return found
