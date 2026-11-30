"""The kpi/v1 record: kinds, states, phases, numbers, settings and the reader of a stream (Sprint 4.4, selector kpi_stream).

One JSON object per line, one line per aggregation window, in one file of a deployment:

  schema, run_id, seq, t_host_ns, window_s   identity, order and the end of the window
  state      "live", "replay" or "stale". "live": every value is measured now or held as
             planned, while the deployment runs. "replay": the same, derived from a finished
             deployment on its recorded times. "stale": something was not planned, and "stale"
             lists what: a held value older than feed_max_age_s, a transition longer than
             transition_max_ms, a visit in flight for longer than visit_max_s, or a sampler
             that stopped
  source     "live" or "replay": which of the two a stale record belongs to
  operation, loop, phase, scenario, visit, next
             where the deployment is: "starting" until the first visit has ended, "running"
             while the launch of a visit is in flight, "transition" between the end of a launch
             and the start of the next, "ended" in the last record of a stream
  radio, sensing, system
             the KPIs. Every value names its kind:
               "live"   sampled in this window
               "visit"  reduced from the files of a finished visit. It names that visit and its
                        age, is shown again at every tick and is never counted again
               "off"    the scenario in effect does not produce it. The value is the one of the
                        newest visit that did, with its scenario and its age
             A value that does not exist is null with a reason, never zero.
  reduced    only in the record of the window in which a visit was reduced: its counts under
             the names of the scorecard, which the check of the visit compares
  visit_ended  only in the record of the window in which a visit got its verdict: whether it is
             counted, and the counts of its loop and of the deployment with it
  evaluator  only with the evaluator view: what needs the truth of the entries, joined after
             the decisions of a finished visit were logged
  ended      only in the last record: how the deployment ended, the verdict of every scenario,
             the faults of the feed and what the aggregator cost

Counts are integers under the dotted names of evaluation/demo.flat_counts(). A name that needs
the truth of an entry is kept apart from the others in every record. Quantiles are nearest rank
in integer arithmetic and carry their sample count. Standard library only.
"""

import json
from pathlib import Path
import re

SCHEMA = "kpi/v1"
SETTINGS_SCHEMA = "kpi-feed/v1"
STREAM_FILE = "kpi.jsonl"
LOG_FILE = "kpi.log"
STATES = ("live", "stale", "replay")
SOURCES = ("live", "replay")
PHASES = ("starting", "running", "transition", "ended")
KINDS = ("live", "visit", "off")
STATUSES = ("proposed", "calibrated")
EVALUATOR_VIEWS = ("finished_visits", "off")
# What makes a record stale. Nothing else does: the end of a visit, a transition and a wrap are planned.
FAULTS = {
    "feed_age": "a value that is held from a finished visit is older than feed_max_age_s",
    "transition": "the schedule of the next visit has not started transition_max_ms after the schedule before it ended",
    "visit_duration": "the visit in flight has no verdict visit_max_s after it started",
    "sampler": "a sampler that delivered before has delivered nothing for stale_timeout_s",
}
QUANTILES = {"p50": 500, "p95": 950, "p99": 990}
BRANCHES = ("cusense_like", "delay_doppler")
STREAMS = ("o2", "o3", "feed")
# The settings of a feed, as the object kpi_stream of the experiment profile declares them.
SETTINGS_FIELDS = ("schema", "status", "aggregator", "cadence_hz", "feed_max_age_s", "stale_timeout_s", "check_timeout_s",
                   "evaluator_view", "gpu_period_s", "mps_period_s")
DEFAULT_SETTINGS = {"schema": SETTINGS_SCHEMA, "status": "proposed", "aggregator": True, "cadence_hz": 2,
                    "feed_max_age_s": 180, "stale_timeout_s": 5, "check_timeout_s": 20,
                    "evaluator_view": "finished_visits", "gpu_period_s": 1.0, "mps_period_s": 1.0}
# A count that needs the truth of an entry: the presence counts by label and the eligible position errors.
LABELED = re.compile(r"^sensing\.[a-z0-9_]+\.((windows|episodes)\.target_(present|absent)\.|position\.)")


class KpiError(ValueError):
    """A stream, a record or the files of a visit are not what this contract documents."""


# ---------------------------------------------------------------- numbers
def nearest_rank(values, permille):
    """The nearest-rank quantile of a list: its smallest value with permille thousandths of the list at or below it."""
    ordered = sorted(values)
    if not ordered:
        return None
    rank = (permille * len(ordered) + 999) // 1000
    return ordered[max(rank, 1) - 1]


def resolves(count, permille):
    """Whether count samples resolve a quantile: one sample at least lies beyond it."""
    return count * (1000 - permille) >= 1000


def summary(values, unit="us"):
    """The sample count, the extremes and the nearest-rank quantiles of some samples.

    Every quantile is stated beside the count it was taken from, and resolved says of each
    whether one sample at least lies beyond it. A list without a sample has no value: it is
    undefined, never zero.
    """
    values = [float(value) for value in values]
    made = {"count": len(values), "unit": unit, "min": None, "max": None, "mean": None, "undefined": None}
    made.update({name: None for name in QUANTILES})
    made["resolved"] = {name: resolves(len(values), permille) for name, permille in QUANTILES.items()}
    if not values:
        made["undefined"] = "no sample"
        return made
    made.update(min=min(values), max=max(values), mean=sum(values) / len(values))
    for name, permille in QUANTILES.items():
        made[name] = nearest_rank(values, permille)
    return made


def ratio(numerator, denominator):
    """A count over its denominator. Without an eligible case the value is undefined, never zero or one."""
    if type(numerator) is not int or type(denominator) is not int or not 0 <= numerator <= denominator:
        raise KpiError(f"{numerator} of {denominator} is no count over its denominator")
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None,
            "undefined": None if denominator else "no eligible case"}


# ---------------------------------------------------------------- files that grow
class Tail:
    """The complete lines of a file that another process appends to.

    A line is complete when its newline is written. The last line of a file that is still being
    written has none and is not parsed: it is read when it is whole. A complete line that is no
    JSON object is counted and left out, and never stops a feed.
    """

    def __init__(self, path):
        self.path, self.offset, self.unparsed, self.lines = Path(path), 0, 0, 0

    def read(self):
        """The objects of the lines that became complete since the last call, in order."""
        try:
            with open(self.path, "rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
        except OSError:
            return []
        end = data.rfind(b"\n")
        if end < 0:
            return []
        self.offset += end + 1
        made = []
        for text in data[:end + 1].split(b"\n"):
            if not text.strip():
                continue
            try:
                found = json.loads(text)
            except ValueError:
                self.unparsed += 1
                continue
            if isinstance(found, dict):
                made.append(found)
            else:
                self.unparsed += 1
        self.lines += len(made)
        return made


def lines_of(path):
    """Every complete line of a file with one JSON object per line. Raises KpiError for a file that cannot be read."""
    path = Path(path)
    if not path.is_file():
        raise KpiError(f"{path} is no file")
    tail = Tail(path)
    made = tail.read()
    if tail.unparsed:
        raise KpiError(f"{path} holds {tail.unparsed} complete line(s) that are no JSON object")
    return made


def object_of(path):
    """One JSON object of a file that is written once. Raises KpiError."""
    try:
        found = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise KpiError(f"{path}: {error}") from None
    if not isinstance(found, dict):
        raise KpiError(f"{path} holds no JSON object")
    return found


# ---------------------------------------------------------------- settings of a feed
def check_settings(settings):
    """The settings of a feed: its cadence, the bounds beyond which it is stale, and its evaluator view."""
    if not isinstance(settings, dict) or set(settings) != set(SETTINGS_FIELDS) or settings["schema"] != SETTINGS_SCHEMA:
        raise KpiError(f"the settings of a feed are a {SETTINGS_SCHEMA} object with exactly: " + ", ".join(SETTINGS_FIELDS))
    if settings["status"] not in STATUSES:
        raise KpiError('the status of the settings of a feed is "proposed" or "calibrated"')
    if type(settings["aggregator"]) is not bool:
        raise KpiError("aggregator is true or false: whether a deployment starts the aggregator beside its visits")
    for name, low, high in (("cadence_hz", 0.1, 50), ("feed_max_age_s", 1, 86400), ("stale_timeout_s", 0.5, 3600),
                            ("check_timeout_s", 1, 3600), ("gpu_period_s", 0.1, 3600), ("mps_period_s", 0.1, 3600)):
        value = settings[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise KpiError(f"{name} is a number from {low:g} to {high:g}")
    if settings["evaluator_view"] not in EVALUATOR_VIEWS:
        raise KpiError("evaluator_view is one of: " + ", ".join(EVALUATOR_VIEWS))
    return settings


def settings_of(profile):
    """The settings of the feed that the experiment profile declares, checked against its page object."""
    try:
        settings, page = profile["kpi_stream"], profile["kpi_page"]
    except (KeyError, TypeError) as error:
        raise KpiError(f"the profile names no {error}: a feed reads kpi_stream and kpi_page of it") from None
    check_settings(settings)
    if page.get("record_schema") != SCHEMA:
        raise KpiError(f"kpi_page.record_schema is {SCHEMA}")
    window = page.get("aggregation_window_s")
    if isinstance(window, bool) or not isinstance(window, (int, float)) or abs(window * settings["cadence_hz"] - 1) > 1e-9:
        raise KpiError("kpi_page.aggregation_window_s is one period of kpi_stream.cadence_hz")
    return settings


def window_ns(settings):
    """The aggregation window of a feed in nanoseconds: one period of its cadence."""
    return int(round(1e9 / settings["cadence_hz"]))


# ---------------------------------------------------------------- counts
def needs_truth(name):
    """Whether a count of the scorecard needs the truth of an entry. Such a count is evaluator-only."""
    return LABELED.match(name) is not None


def split_counts(counts):
    """The counts of a scorecard as (those that need no truth, those that need it)."""
    plain = {name: value for name, value in counts.items() if not needs_truth(name)}
    labeled = {name: value for name, value in counts.items() if needs_truth(name)}
    return plain, labeled


def counts_problems(card_counts, plain, labeled=None):
    """What differs between the counts of a scorecard and those the stream holds of the same visit.

    plain are the counts of the stream that need no truth, labeled those that need it, or None
    when the evaluator view of the feed is off: then only the names that need no truth are
    compared. Every name of the scorecard that is compared must be in the stream with the same
    integer, and the stream must hold no name that the scorecard does not. Returns (problems,
    names compared): an empty list means exact agreement.
    """
    if not isinstance(card_counts, dict) or not isinstance(plain, dict):
        return ["the scorecard or the stream holds no counts of the visit"], 0
    wanted_plain, wanted_labeled = split_counts(card_counts)
    found, compared = [], 0
    for wanted, held, what in ((wanted_plain, plain, "the stream"), (wanted_labeled, labeled, "the evaluator view")):
        if held is None:
            continue
        for name in sorted(set(wanted) | set(held)):
            if name not in held:
                found.append(f"{name}: {wanted[name]} in the scorecard and not in {what}")
            elif name not in wanted:
                found.append(f"{name}: {held[name]} in {what} and not in the scorecard")
            elif type(held[name]) is not int or held[name] != wanted[name]:
                found.append(f"{name}: {held[name]} in {what} against {wanted[name]} in the scorecard")
            else:
                compared += 1
    return found, compared


def add_counts(total, counts):
    """Add the counts of one visit to a running sum, name by name. Returns the sum."""
    for name, value in (counts or {}).items():
        total[name] = total.get(name, 0) + value
    return total


# ---------------------------------------------------------------- values of a record
def value(kind, found, visit=None, scenario=None, age_s=None, reason=None):
    """One value of a record with its kind.

    A value that is held from a finished visit names that visit, its scenario and its age: a
    value without them is never written. A value that does not exist is null with a reason.
    """
    if kind not in KINDS:
        raise KpiError(f"a value is one of the kinds {', '.join(KINDS)}")
    if found is None and not reason:
        raise KpiError("a value that does not exist carries its reason")
    if found is not None and kind != "live" and (visit is None or scenario is None or age_s is None):
        raise KpiError("a value that is held from a finished visit names its visit, its scenario and its age")
    return {"kind": kind, "visit": visit, "scenario": scenario, "age_s": age_s, "value": found,
            "reason": None if found is not None else reason}


def values_of(record):
    """Every value object of a record with its place: [(place, value)]."""
    made = [("radio", record.get("radio"))]
    sensing = record.get("sensing") or {}
    made += [(f"sensing.{name}", sensing.get(name)) for name in sorted(sensing)]
    system = record.get("system") or {}
    made += [(f"system.{name}", item) for name, item in sorted(system.items()) if name != "ring"]
    made += [(f"system.ring.{name}", item) for name, item in sorted((system.get("ring") or {}).items())]
    evaluator = (record.get("evaluator") or {}).get("sensing") or {}
    made += [(f"evaluator.sensing.{name}", item) for name, item in sorted(evaluator.items())]
    return made


def record_problems(record):
    """Why one object is no kpi/v1 record. An empty list: nothing."""
    found = []
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        return [f"the record is no {SCHEMA} object"]
    for name, known in (("state", STATES), ("source", SOURCES), ("phase", PHASES)):
        if record.get(name) not in known:
            found.append(f"{name} is {record.get(name)!r}, not one of {', '.join(known)}")
    for name in ("seq", "t_host_ns"):
        if type(record.get(name)) is not int or record[name] < 0:
            found.append(f"{name} is no count")
    stale = record.get("stale")
    if not isinstance(stale, list) or (record.get("state") == "stale") != bool(stale) \
            or any(item.get("fault") not in FAULTS for item in stale or []):
        found.append("a record is stale exactly when it lists a fault of the feed, one of " + ", ".join(FAULTS))
    if record.get("state") == "replay" and record.get("source") != "replay":
        found.append("the state replay belongs to a replayed stream")
    if record.get("state") == "live" and record.get("source") != "live":
        found.append("the state live belongs to a stream that followed its deployment as it ran")
    for place, item in values_of(record):
        if not isinstance(item, dict) or item.get("kind") not in KINDS:
            found.append(f"{place} is no value with a kind")
            continue
        if item.get("value") is None:
            if not item.get("reason"):
                found.append(f"{place} is null without a reason")
        elif item["kind"] != "live" and (item.get("visit") is None or item.get("age_s") is None
                                         or item.get("scenario") is None):
            found.append(f"{place} is held from a finished visit and names no visit, no scenario or no age")
    if (record.get("phase") == "ended") != ("ended" in record):
        found.append("the record of the phase ended, and no other one, says how the deployment ended")
    return found


# ---------------------------------------------------------------- a stream
class Stream:
    """A kpi.jsonl file as it was read: its records, what each visit was reduced to, and its problems."""

    def __init__(self, path, records, problems):
        self.path, self.records, self.problems = Path(path), records, problems
        self.reduced, self.judged = {}, {}
        for record in records:
            for item in record.get("reduced") or []:
                self.reduced[item["visit"]] = dict(item, seq=record["seq"])
            for item in record.get("visit_ended") or []:
                self.judged[item["visit"]] = dict(item, seq=record["seq"])

    @property
    def last(self):
        return self.records[-1] if self.records else None

    @property
    def ended(self):
        """What the last record says of the end of the deployment, or None for a stream that did not end."""
        return None if not self.records else self.records[-1].get("ended")

    def labeled(self, visit):
        """The counts of one visit that need the truth, or None when the evaluator view was off."""
        for record in self.records:
            for item in (record.get("evaluator") or {}).get("reduced") or []:
                if item["visit"] == visit:
                    return item["counts"]
        return None

    def stale(self):
        return [record for record in self.records if record["state"] == "stale"]

    def complete_from(self, groups):
        """The seq of the first record that holds a value for every named group, or None.

        groups names places of values_of(), for example "radio" and "sensing.cusense_like".
        """
        for record in self.records:
            held = {place: item for place, item in values_of(record)}
            if all(isinstance(held.get(place), dict) and held[place].get("value") is not None for place in groups):
                return record["seq"]
        return None

    def incomplete_after(self, seq, groups):
        """The records behind seq, apart from the last one of the phase ended, that lack a value of a named group."""
        made = []
        for record in self.records:
            if record["seq"] <= seq:
                continue
            held = {place: item for place, item in values_of(record)}
            if any(not isinstance(held.get(place), dict) or held[place].get("value") is None for place in groups):
                made.append(record["seq"])
        return made


def open_stream(path):
    """Read a kpi.jsonl file and say what is wrong with it as a stream. Raises KpiError for no file.

    The problems of a stream: a line that is no record, a seq that is not the position of its
    record, a time that runs backwards, a second deployment, two sources, a record behind the
    one of the phase ended, and a visit that was reduced or given a verdict twice. A last line
    without its newline belongs to a stream that is still being written and is not read.
    """
    path = Path(path)
    if not path.is_file():
        raise KpiError(f"{path} is no file: a deployment writes its stream to {STREAM_FILE}")
    tail = Tail(path)
    records, problems = tail.read(), []
    if tail.unparsed:
        problems.append(f"{tail.unparsed} complete line(s) are no JSON object")
    reduced, judged, before, ended_at = set(), set(), None, None
    for position, record in enumerate(records):
        for problem in record_problems(record):
            problems.append(f"record {position}: {problem}")
        if record.get("schema") != SCHEMA:
            continue
        if record.get("seq") != position:
            problems.append(f"record {position} carries the seq {record.get('seq')}: a stream counts its records from 0 "
                            "without a gap")
        if before is not None:
            if record.get("run_id") != before.get("run_id") or record.get("source") != before.get("source"):
                problems.append(f"record {position} names another deployment or another source than the one before it")
            if type(record.get("t_host_ns")) is int and type(before.get("t_host_ns")) is int \
                    and record["t_host_ns"] < before["t_host_ns"]:
                problems.append(f"record {position} lies before the record ahead of it on the clock of the feed")
        if ended_at is not None:
            problems.append(f"record {position} follows the record of the phase ended: a reader waits for nothing "
                            "behind it")
        if record.get("phase") == "ended":
            ended_at = position
        for item in record.get("reduced") or []:
            if item.get("visit") in reduced:
                problems.append(f"the visit {item.get('visit')} was reduced twice")
            reduced.add(item.get("visit"))
        for item in record.get("visit_ended") or []:
            if item.get("visit") in judged:
                problems.append(f"the visit {item.get('visit')} got its verdict twice: it would be counted twice")
            judged.add(item.get("visit"))
        before = record
    return Stream(path, [record for record in records if record.get("schema") == SCHEMA], problems)


# ---------------------------------------------------------------- one line for a terminal
def _held(item, render):
    if not isinstance(item, dict) or item.get("value") is None:
        return "none (" + str((item or {}).get("reason") or "no value") + ")"
    text = render(item["value"])
    if item["kind"] == "live":
        return text
    mark = "off, " if item["kind"] == "off" else ""
    return f"{text} [{mark}{item['visit']}, {item['age_s']:.1f} s]"


def summary_line(record):
    """One line for a terminal from one record: where the deployment is, and the headline of each panel."""
    scenario = record.get("scenario") or {}
    where = (f"#{record['seq']} {record['state']} {record['phase']}"
             + (f" loop {record['loop']}" if record.get("loop") is not None else "")
             + (f" {scenario.get('name')} ({scenario.get('position', 0) + 1} of {scenario.get('of')})" if scenario else ""))

    def radio(found):
        backend = next(iter(found["backends"].values()), None)
        if backend is None:
            return "no block"
        service = backend["service"]
        return (f"{backend['outcomes']['decoded']} of {backend['scheduled']} decoded, "
                f"{found['jobs']['states']['within_allowance']} of {found['jobs']['offered']} jobs within "
                f"{found['allowance_us']} us, PUSCH {service['p50']} / {service['p99']} us"
                if service["count"] else f"{backend['outcomes']['decoded']} of {backend['scheduled']} decoded")

    def sensing(found):
        whole = found["latency"]["first_sample_to_decision"]
        states = found["windows"]["states"]
        return (f"{states['timely']} timely of {found['windows']['eligible']}"
                + ("" if not whole["count"] else f", {whole['p50']:.1f} us"))

    parts = [where, "radio " + _held(record.get("radio"), radio)]
    for name, item in sorted((record.get("sensing") or {}).items()):
        if name == "live":
            if isinstance(item, dict) and item.get("value") is not None and item["value"].get("last") is not None:
                last = item["value"]["last"]
                parts.append(f"live {item['value']['decisions']} decisions, logit {last['logit']:.3f} "
                             + ("present" if last["present"] else "absent"))
            continue
        parts.append(f"{name} " + _held(item, sensing))
    gpu = (record.get("system") or {}).get("gpu")
    if isinstance(gpu, dict) and gpu.get("value") is not None:
        parts.append("gpu " + ", ".join(f"{key} {gpu['value'][key]}" for key in sorted(gpu["value"])
                                        if gpu["value"][key] is not None))
    if record.get("stale"):
        parts.append("STALE: " + "; ".join(item["fault"] for item in record["stale"]))
    return " | ".join(parts)
