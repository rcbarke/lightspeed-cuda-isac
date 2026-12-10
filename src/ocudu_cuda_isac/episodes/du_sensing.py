"""The sensor beside the scheduled gNB: reader and second implementation (workshop step I-04, selector du_soak).

Workshop step I-04 is the pass of Sprint 5.3 that the workshop paper needs: the ring and the timed
path on the DU of Sprint 5.1, and the ledger that reconciles a launch. The native side is
native/ocudu_adapter/du/soak/: the observer pool, obs_pool, and its device side in du_gnb,
ring_handoff. This module is what the Python side holds of it, on the standard library alone:

  the observer plan, du-observer/v1, which an arm names beside its du-plan/v1 file;
  the place of a partial-band grant in the frame of the cell, a second time;
  the records a launch leaves, observer.jsonl and du_observer.json, and their reconciliation with
  grants.jsonl and radio.jsonl of the same launch, counted again without the native core;
  the windows of a launch: which are complete, and why each other one is ineligible;
  the decisions of a sensor beside the DU, which carry the label load_only and are refused by
  every detection count;
  the times of a launch, each with its sample count, as distributions and never as a grade.

Three arms. tap_off is the DU of Sprint 5.1 with no observer. capture_only publishes the
receiver's estimate of every admitted grant to the ring, where obs_tail reads and releases it.
concurrent publishes to sense_host, the second MPS client. The DU replays the stimulus classes of
Sprint 5.1 and no episode: this family says what sensing costs the scheduled gNB and how long the
sensor takes there, and nothing about detection.
"""

import json
import math
from pathlib import Path

OBSERVER_PLAN_SCHEMA = "du-observer/v1"
OBSERVATION_SCHEMA = "du-observation/v1"
OBSERVER_RUN_SCHEMA = "du-observer-run/v1"
SENSING_SCHEMA = "du-sensing/v1"
OBSERVER_VARIABLE = "ISAC_DU_OBSERVER"
OBSERVER_LINES_FILE = "observer.jsonl"
OBSERVER_REPORT_FILE = "du_observer.json"
SEAM_OBSERVER = "observer_ring"
LABEL_LOAD_ONLY = "load_only"
COPY_PRODUCER = "producer"
ARMS = ("tap_off", "capture_only", "concurrent")
# What reads the ring of an arm, or None where the arm has no ring.
CONSUMERS = {"tap_off": None, "capture_only": "obs_tail", "concurrent": "sense_host"}
OUTCOMES = ("published", "dropped", "absent", "refused", "failed", "abandoned")
SUBCARRIERS_PER_RB = 12
MAX_CREDITS = 64
PLAN_FIELDS = ("schema", "run_id", "arm", "label", "socket", "credits", "attach_ms", "drain_ms", "timeout_us",
               "expire_slots", "service_us", "copy_stream")
RING_FIELDS = ("credits", "attach_ms", "drain_ms", "timeout_us", "expire_slots", "service_us")
# Why a window is ineligible, in the order a slot is tested. The first slot of a window that is
# not published names the reason of the window.
WINDOW_REASONS = ("no_grant", "outside_set", "late", "not_dispatched", "not_captured", "other_epoch")


class DuSensingError(ValueError):
    """A plan, a record or a count of the sensor beside the DU is refused."""


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise DuSensingError(f"{name} is an integer from {low} to {high}")
    return value


def check_ring(ring):
    """The settings of the ring of an arm. Returns them."""
    if not isinstance(ring, dict) or set(ring) != set(RING_FIELDS):
        raise DuSensingError("the ring requires exactly " + ", ".join(RING_FIELDS))
    credits = _integer(ring["credits"], "credits", 2, MAX_CREDITS)
    if credits & (credits - 1):
        raise DuSensingError("credits is a power of two: the slot count of the ring")
    _integer(ring["attach_ms"], "attach_ms", 1, 3600000)
    _integer(ring["drain_ms"], "drain_ms", 0, 600000)
    _integer(ring["timeout_us"], "timeout_us", 0, 1000000)
    _integer(ring["expire_slots"], "expire_slots", 1, 1 << 15)
    _integer(ring["service_us"], "service_us", 0, 1000000)
    return ring


def observer_plan(run_id, arm, socket, ring):
    """The du-observer/v1 object of one launch: the ring its DU publishes to, and the label of what reads it."""
    if arm not in ARMS or CONSUMERS[arm] is None:
        raise DuSensingError(f"the arm {arm!r} has no ring: an observer plan is of the arms capture_only and concurrent")
    if not run_id or not isinstance(run_id, str):
        raise DuSensingError("an observer plan names its run")
    socket = str(socket)
    if not socket or not Path(socket).is_absolute():
        raise DuSensingError("an observer plan names the socket of its ring by an absolute path: the DU runs in the "
                             "directory of its arm")
    check_ring(ring)
    return {"schema": OBSERVER_PLAN_SCHEMA, "run_id": run_id, "arm": arm, "label": LABEL_LOAD_ONLY, "socket": socket,
            "credits": ring["credits"], "attach_ms": ring["attach_ms"], "drain_ms": ring["drain_ms"],
            "timeout_us": ring["timeout_us"], "expire_slots": ring["expire_slots"], "service_us": ring["service_us"],
            "copy_stream": COPY_PRODUCER}


def check_observer_plan(plan):
    """The rules of the native reader, a second time. Returns the plan."""
    if not isinstance(plan, dict) or set(plan) != set(PLAN_FIELDS) or plan["schema"] != OBSERVER_PLAN_SCHEMA:
        raise DuSensingError(f"an observer plan is a {OBSERVER_PLAN_SCHEMA} object with exactly " + ", ".join(PLAN_FIELDS))
    if plan["label"] != LABEL_LOAD_ONLY:
        raise DuSensingError("an observer plan carries the label load_only: the DU replays stimulus classes and no episode")
    if plan["copy_stream"] != COPY_PRODUCER:
        raise DuSensingError("an observer plan names the copy stream producer: a DU decodes PDUs back to back")
    observer_plan(plan["run_id"], plan["arm"], plan["socket"], {name: plan[name] for name in RING_FIELDS})
    return plan


# ---------------------------------------------------------------- the frame of the cell
def place(bwp_start, prb_start, prb_count, frame_blocks):
    """Where the estimate of a grant lies in the frame of its cell.

    A record of a partial-band grant holds the blocks of the grant alone. Its header places it at
    the first block of the grant in the carrier grid, and the rest of the frame is invalid: a grant
    of blocks 10 to 41 lands at subcarrier 120. Returns the first subcarrier, the subcarriers of
    the record, the subcarriers of the frame and the share of the frame that the record covers.
    """
    for value, name in ((bwp_start, "bwp_start"), (prb_start, "prb_start")):
        _integer(value, name, 0, 274)
    _integer(prb_count, "prb_count", 1, 275)
    _integer(frame_blocks, "frame_blocks", 1, 275)
    first_block = bwp_start + prb_start
    if first_block + prb_count > frame_blocks:
        raise DuSensingError(f"blocks {first_block} to {first_block + prb_count - 1} do not lie in a frame of "
                             f"{frame_blocks} blocks")
    return {"first_subcarrier": SUBCARRIERS_PER_RB * first_block, "subcarrier_count": SUBCARRIERS_PER_RB * prb_count,
            "frame_subcarriers": SUBCARRIERS_PER_RB * frame_blocks, "covered": prb_count / frame_blocks}


# ---------------------------------------------------------------- records of a launch
def _read_lines(path, schema):
    records = []
    try:
        text = Path(path).read_text(encoding="ascii")
    except (OSError, UnicodeError) as error:
        raise DuSensingError(f"cannot read {path}: {error}") from None
    for number, line in enumerate(text.splitlines()):
        try:
            record = json.loads(line)
        except ValueError:
            raise DuSensingError(f"{path}: line {number + 1} is no JSON object") from None
        if not isinstance(record, dict) or record.get("schema") != schema:
            raise DuSensingError(f"{path}: line {number + 1} is no {schema} record")
        records.append(record)
    return records


class ObserverRun:
    """What the observer of one launch left: its report and one line per admitted grant."""

    def __init__(self, directory):
        self.directory = Path(directory)
        try:
            self.report = json.loads((self.directory / OBSERVER_REPORT_FILE).read_text(encoding="ascii"))
        except (OSError, ValueError) as error:
            raise DuSensingError(f"{self.directory} holds no report of an observer: {error}") from None
        if not isinstance(self.report, dict) or self.report.get("schema") != OBSERVER_RUN_SCHEMA:
            raise DuSensingError(f"{self.directory / OBSERVER_REPORT_FILE} is no {OBSERVER_RUN_SCHEMA} report")
        self.lines = _read_lines(self.directory / OBSERVER_LINES_FILE, OBSERVATION_SCHEMA)


def dispatched_members(grants, radio):
    """The grants of a launch that the observer is told of: the admitted ones whose grid was handed over."""
    if len(grants) != len(radio):
        raise DuSensingError(f"{len(grants)} grants and {len(radio)} radio results: the two files hold one line per grant")
    return [line for line, result in zip(grants, radio)
            if line["admission"] == "admitted" and result["stage"] == "dispatched"]


def reconcile(report, lines, grants, radio):
    """Count the observer's lines again and set them beside its report, the ring and the grants.

    Returns {"violations": [...], ...counts}. A launch reconciles when the list is empty: every
    dispatched member has one line with one outcome, every credit that was taken came back, the
    counts of the pool are those of its lines and of the ring, every published record lies at the
    blocks of its grant, and the records of an epoch were published in the order of their slots.
    """
    violations = []

    def need(condition, text):
        if not condition:
            violations.append(text)

    pool, ring = report.get("pool", {}), report.get("ring", {})
    outcomes = {name: 0 for name in OUTCOMES}
    by_key = {}
    for line in lines:
        if line["outcome"] not in outcomes:
            violations.append(f"the line {line['key']} has the outcome {line['outcome']}: every line ends in one of "
                              + ", ".join(OUTCOMES))
            continue
        outcomes[line["outcome"]] += 1
        need(line["key"] not in by_key, f"the grant {line['key']} has two lines of the observer")
        by_key[line["key"]] = line
    members = dispatched_members(grants, radio)
    wanted = {line["key"]: line for line in members}
    missing, extra = sorted(set(wanted) - set(by_key)), sorted(set(by_key) - set(wanted))
    need(not missing, f"{len(missing)} dispatched member(s) have no line of the observer, first: {(missing or [''])[0]}")
    need(not extra, f"{len(extra)} line(s) of the observer are of no dispatched member, first: {(extra or [''])[0]}")
    for name in OUTCOMES:
        need(pool.get(name) == outcomes[name], f"the pool reports {pool.get(name)} {name} and its lines hold "
                                               f"{outcomes[name]}")
    need(pool.get("offered") == len(lines), f"the pool was offered {pool.get('offered')} grants and wrote {len(lines)} lines")
    need(pool.get("pending") == 0, f"{pool.get('pending')} line(s) of the pool have no outcome")
    credited = sum(1 for line in lines if line["credited"])
    need(pool.get("taken") == credited, f"the pool took {pool.get('taken')} credits and {credited} lines hold one")
    need(pool.get("taken") == pool.get("returned") and pool.get("open") == 0,
         f"{pool.get('taken')} credits were taken and {pool.get('returned')} came back: {pool.get('open')} are open at "
         "shutdown")
    need(ring.get("published") == outcomes["published"], f"the ring published {ring.get('published')} records and "
                                                       f"{outcomes['published']} lines are published")
    need(ring.get("cancelled") == pool.get("probes"), f"the ring gave back {ring.get('cancelled')} slots and the "
                                                     f"admission probed {pool.get('probes')} times")
    need(ring.get("faults") == 0, f"the ring counted {ring.get('faults')} fault(s) of the consumer's cursor")
    high = max([line["open"] for line in lines if line["credited"]], default=0)
    need(pool.get("high_water") == high, f"the pool reports a high-water mark of {pool.get('high_water')} open captures "
                                         f"and its lines hold {high}")
    need(high <= report.get("credits", 0), f"{high} captures were open at once with {report.get('credits')} credits")
    last = {}
    for line in lines:
        if line["outcome"] != "published":
            need(not line["credited"] or line["outcome"] != "dropped", f"the line {line['key']} was dropped with a credit")
            continue
        grant = wanted.get(line["key"])
        if grant is not None:
            allocation = grant["allocation"]
            first = SUBCARRIERS_PER_RB * (grant["bwp"]["start_rb"] + allocation["prb_start"])
            need(line["first_subcarrier"] == first and line["subcarrier_count"] == SUBCARRIERS_PER_RB * allocation["prb_count"],
                 f"the record of {line['key']} lies at subcarrier {line['first_subcarrier']} with "
                 f"{line['subcarrier_count']} subcarriers, and its grant at {first} with "
                 f"{SUBCARRIERS_PER_RB * allocation['prb_count']}")
        need(line["holes"] == 0 and line["valid"] > 0, f"the record of {line['key']} holds {line['holes']} holes")
        marks = [line[name] for name in ("t_admit_ns", "t_tap_ns", "t_submit_ns", "t_resolve_ns", "t_complete_ns",
                                         "t_publish_ns", "t_done_ns")]
        need(marks == sorted(marks), f"the time marks of {line['key']} are not in their order")
        before = last.get(line["ring_epoch"])
        if before is not None:
            need(line["ring_sequence"] == before[0] + 1 and line["absolute_slot"] > before[1],
                 f"the record of {line['key']} has the ring sequence {line['ring_sequence']} behind {before[0]}: the "
                 "records of an epoch are published in the order of their slots, one sequence apart")
        last[line["ring_epoch"]] = (line["ring_sequence"], line["absolute_slot"])
    reasons = {}
    for line in lines:
        if line["outcome"] != "published":
            name = f"{line['outcome']} ({line['reason']})"
            reasons[name] = reasons.get(name, 0) + 1
    return {"violations": violations, "members_dispatched": len(members), "lines": len(lines), "outcomes": outcomes,
            "not_published": reasons, "credits": {"taken": pool.get("taken"), "returned": pool.get("returned"),
                                                  "open": pool.get("open")},
            "high_water": {"open_captures": pool.get("high_water"), "records_held": pool.get("held_high_water"),
                           "ring_depth": ring.get("max_depth"), "credits": report.get("credits")},
            "ring": {name: ring.get(name) for name in ("admitted", "published", "dropped", "cancelled", "released",
                                                       "reclaimed", "pending", "epochs", "window_calls", "wakes")},
            "estimates": {"seen": pool.get("estimates"), "unexpected": pool.get("unexpected"),
                          "after_close": pool.get("after_close")},
            "stale_completions": pool.get("stale_completions"), "late_copies": pool.get("late_copies")}


def tail(report):
    """What the scheduler issued behind the close of the ledger, and what became of it: counted, attached to nothing."""
    ledger = report.get("ledger", {})
    scheduler = report.get("scheduler", {})
    return {"grants_after_close": scheduler.get("after_close", ledger.get("after_close")),
            "results_without_a_grant": ledger.get("unknown_completions")}


# ---------------------------------------------------------------- windows
def windows(grants, radio, lines, period_slots, window_slots):
    """The windows of a launch: the window slots of every TDD period, and what became of each.

    A window is complete when every one of its slots has a published record, all in one epoch of
    the ring. Every other window is ineligible, and counted under the reason of its first slot
    that is not published: the scheduler issued no grant for the slot, it gave the slot to a grant
    outside the set, the grant came too late or was not dispatched, or its estimate was not
    captured. The periods are those from the first to the last one in which a member was admitted.
    """
    if type(period_slots) is not int or period_slots < 1 or not window_slots \
            or any(type(slot) is not int or not 0 <= slot < period_slots for slot in window_slots) \
            or list(window_slots) != sorted(set(window_slots)):
        raise DuSensingError("a window names rising slots of its period")
    observed = {line["key"]: line for line in lines}
    by_slot = {}
    for line, result in zip(grants, radio):
        by_slot.setdefault(line["absolute_slot"], []).append((line, result))
    admitted = [line["absolute_slot"] // period_slots for line in grants
                if line["admission"] == "admitted" and line["absolute_slot"] % period_slots in window_slots]
    found = {"period_slots": period_slots, "window_slots": list(window_slots), "windows": 0, "complete": 0,
             "ineligible": {name: 0 for name in WINDOW_REASONS}, "complete_triggers": [], "outside_reasons": {},
             "not_captured": {}}
    if not admitted:
        return found
    for period in range(min(admitted), max(admitted) + 1):
        found["windows"] += 1
        reason, epochs, trigger = None, set(), None
        for slot in window_slots:
            absolute = period * period_slots + slot
            trigger = absolute
            why = None
            issued = by_slot.get(absolute, [])
            members = [(line, result) for line, result in issued if line["admission"] == "admitted"]
            if not issued:
                why = "no_grant"
            elif not members:
                line = issued[0][0]
                why = "late" if line["admission"] == "late" else "outside_set"
                if why == "outside_set":
                    found["outside_reasons"][line["reason"]] = found["outside_reasons"].get(line["reason"], 0) + 1
            else:
                line = members[0][0]
                record = observed.get(line["key"])
                if record is None:
                    why = "not_dispatched"
                elif record["outcome"] != "published":
                    why = "not_captured"
                    name = f"{record['outcome']} ({record['reason']})"
                    found["not_captured"][name] = found["not_captured"].get(name, 0) + 1
                else:
                    epochs.add(record["ring_epoch"])
            if why is not None and reason is None:
                reason = why
        if reason is None and len(epochs) != 1:
            reason = "other_epoch"
        if reason is None:
            found["complete"] += 1
            found["complete_triggers"].append(trigger)
        else:
            found["ineligible"][reason] += 1
    return found


# ---------------------------------------------------------------- decisions beside the DU
def load_decisions(sensor_dir, label=LABEL_LOAD_ONLY):
    """The lines of decisions.jsonl of a sensor beside the DU, each with the label of the launch.

    A line whose window ran on the device holds its marks: it is a decision. Every other line is
    an answer without a score: a gap, a window that was overtaken, a record that was refused.
    """
    path = Path(sensor_dir) / "decisions.jsonl"
    try:
        text = path.read_text(encoding="ascii")
    except (OSError, UnicodeError) as error:
        raise DuSensingError(f"cannot read {path}: {error}") from None
    made = []
    for number, text_line in enumerate(text.splitlines()):
        if not text_line.strip():
            continue
        try:
            line = json.loads(text_line)
        except ValueError:
            raise DuSensingError(f"{path}: line {number + 1} is no JSON object") from None
        if not isinstance(line, dict) or "status" not in line:
            raise DuSensingError(f"{path}: line {number + 1} is no line of a sensor")
        made.append(dict(line, label=label))
    return made


def is_decision(line):
    """True for the decision of a complete window: its device work ran, whatever its status."""
    return line.get("marks") is not None and line.get("t_decision_ns") is not None


def detection_count(lines):
    """The decisions that say present, for a sensing count. A line with the label load_only is refused.

    The DU replays the stimulus classes of Sprint 5.1 and not an episode. A decision beside it is
    a measured load: it is in no sensing count, whatever it says.
    """
    for line in lines:
        if line.get("label") == LABEL_LOAD_ONLY:
            raise DuSensingError("a decision with the label load_only reached a detection count: the sensor beside the "
                                 "scheduled DU is a measured load, and its decisions are in no sensing count")
    return sum(1 for line in lines if is_decision(line) and line.get("status") == "ok"
               and (line.get("decision") or {}).get("present"))


def sensor_account(lines, complete_triggers):
    """The decisions of a sensor beside the DU against the complete windows of the launch.

    Returns the count of decisions, the windows with one, those without and those decided twice,
    the statuses, and what the sensor answered for everything else. It reads no score.
    """
    statuses, answers, decided = {}, {}, {}
    for line in lines:
        if is_decision(line):
            statuses[line["status"]] = statuses.get(line["status"], 0) + 1
            slot = (line.get("trigger") or {}).get("absolute_slot")  # the last record of the window, as sense_host names it
            decided[slot] = decided.get(slot, 0) + 1
        else:
            name = f"{line['status']}: {str(line.get('reason'))[:120]}" if line["status"] != "filling" else "filling"
            answers[name] = answers.get(name, 0) + 1
    wanted = set(complete_triggers)
    return {"decisions": sum(statuses.values()), "statuses": statuses, "complete_windows": len(wanted),
            "windows_decided": len(wanted & set(decided)), "windows_without_a_decision": sorted(wanted - set(decided))[:8],
            "decisions_of_no_complete_window": sorted(slot for slot in decided if slot not in wanted)[:8],
            "decided_twice": sorted(slot for slot, count in decided.items() if count > 1)[:8],
            "undecided": len(wanted - set(decided)), "extra": len(set(decided) - wanted),
            "answers": dict(sorted(answers.items(), key=lambda item: -item[1])[:8]), "label": LABEL_LOAD_ONLY}


# ---------------------------------------------------------------- times
def distribution(values_us):
    """A time as its distribution, with its sample count: nearest-rank percentiles, in microseconds."""
    values = sorted(float(value) for value in values_us)
    if not values:
        return {"samples": 0, "median_us": None, "p99_us": None, "longest_us": None, "shortest_us": None}

    def rank(share):
        return values[max(0, math.ceil(share * len(values)) - 1)]

    return {"samples": len(values), "median_us": round(rank(0.5), 1), "p99_us": round(rank(0.99), 1),
            "longest_us": round(values[-1], 1), "shortest_us": round(values[0], 1)}


def radio_times(grants, radio):
    """From the grid of a slot to its result, for the members and for every result of a launch."""
    members, every = [], []
    for line, result in zip(grants, radio):
        if not result["completed"] or not result["t_deliver_ns"]:
            continue
        took = (result["t_complete_ns"] - result["t_deliver_ns"]) / 1000.0
        every.append(took)
        if line["admission"] == "admitted":
            members.append(took)
    return {"grid_to_result_members": distribution(members), "grid_to_result_all": distribution(every)}


def observer_times(lines):
    """The tap inside the decode, the publication behind it, and the export as a whole, per published record."""
    published = [line for line in lines if line["outcome"] == "published"]
    return {"tap": distribution((line["t_submit_ns"] - line["t_tap_ns"]) / 1000.0 for line in published),
            "publication": distribution((line["t_done_ns"] - line["t_resolve_ns"]) / 1000.0 for line in published),
            "tap_to_publication": distribution((line["t_publish_ns"] - line["t_tap_ns"]) / 1000.0 for line in published),
            "polls": distribution(line["polls"] for line in published)}


def sensor_times(lines):
    """The sensor's time from the last record of a window: from its notification, and from its publication."""
    decided = [line for line in lines if is_decision(line)]
    notified = [line for line in decided if (line.get("marks") or {}).get("t_notify_ns")]
    return {"from_notification": distribution((line["t_decision_ns"] - line["marks"]["t_notify_ns"]) / 1000.0
                                              for line in notified),
            "from_publication": distribution((line["t_decision_ns"] - line["t_publish_ns"]) / 1000.0
                                             for line in decided if line.get("t_publish_ns")),
            "boundary": "t_decision minus t_notify of the last record of a window, the cuSense boundary, and t_decision "
                        "minus t_publish of that record"}
