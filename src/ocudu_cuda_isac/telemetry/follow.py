"""The two sources of a feed: a deployment as it grows, and a finished one on its recorded times (Sprint 4.4, selector kpi_stream).

A deployment directory tells what happened by the files that exist in it. Both sources read the
same files and tell the feed the same things:

    loops/<loop>/<scenario>/          the visit started
    <visit>/producer.log              "pilot_ls: schedule start N ns": its schedule was announced.
                                      A producer without a schedule, sense_feed, starts with its log
    <visit>/live/sensor.jsonl         the decisions of the native sensor, as it publishes them
    <visit>/launch.json               the launch ended: every process of the visit has ended
    <visit>/recount.request.json      where the raw files of the visit lie: they are counted now
    visits.jsonl                      the line of the visit: ended with a verdict, or interrupted
    manifest.json                     the deployment ended

Live      follows a directory while its deployment runs. A visit follows the one before it in
          list order, and after the last scenario of a loop the first one of the next loop, so
          one directory is looked for at a time. Every event is told at the tick at which it
          was seen. A file that is still being written is read at a later tick.
Recorded  reads a finished deployment once and tells its events on the times it recorded: the
          start and the end of each visit and the shares of its launch and its reduction from
          visits.jsonl, and its first and its last release, between which the deployment
          measures a transition. Without a manifest the stream ends with the last visit.

A source opens every file of a deployment for reading and writes nothing. Standard library only.
"""

from pathlib import Path
import re

from . import kpi
from . import visit as reduction
from .kpi import KpiError

START_FILE, VISITS_FILE, MANIFEST_FILE, LOOPS_DIR = "deployment.json", "visits.jsonl", "manifest.json", "loops"
LAUNCH_FILE, REQUEST_FILE, LIVE_FILE, PRODUCER_LOG = "launch.json", "recount.request.json", "live/sensor.jsonl", "producer.log"
REMOVED_FILE = "removed.json"
SCHEDULE_MARK = re.compile(r"^pilot_ls: schedule start (\d+) ns", re.MULTILINE)
NO_REQUEST = "the visit left no request of its second reduction: nothing of it was counted"
# What a replay says of a visit whose raw records the declared retention removed: it is counted by no later reader.
PRUNED = "the raw records of the visit were removed by the declared retention"
# How often a request that does not parse is read again before the visit is given up as not reduced.
REQUEST_TRIES = 20


def open_start(directory):
    """The demo-deployment/v1 object of a deployment directory, or None while it is not written."""
    path = Path(directory) / START_FILE
    if not path.is_file():
        return None
    try:
        found = kpi.object_of(path)
    except KpiError:
        return None
    if found.get("schema") != "demo-deployment/v1" or not isinstance(found.get("visited"), list) or not found["visited"]:
        raise KpiError(f"{path} is no demo-deployment/v1 object with a list of scenarios")
    return found


def _reduce(reducer, where, directory):
    """The reduction of one visit from its request: (reduction, problem, unread).

    unread is true when the request itself could not be read as one object: a file that is
    still being written is read again at a later tick. directory is the deployment that is
    read: a request of a deployment that was moved names its files where they were.
    """
    try:
        request = reduction.relocated(reduction.request_of(where / REQUEST_FILE), directory)
    except KpiError as error:
        return None, str(error), True
    try:
        return reducer.reduce(request, directory), None, False
    except KpiError as error:
        return None, str(error), False


class Live:
    """A deployment directory as it grows. advance(feed, now) tells the feed what appeared since the last call."""

    def __init__(self, directory, start, reducer):
        self.directory, self.reducer = Path(directory), reducer
        self.names = list(start["visited"])
        self.arms = {entry["name"]: entry["arm"] for entry in start["scenarios"]["list"]}
        self.verdicts, self.lines = {}, kpi.Tail(self.directory / VISITS_FILE)
        self.expected, self.current, self.ended, self.tries = (0, 0), None, False, 0

    def advance(self, feed, now):
        for line in self.lines.read():
            if isinstance(line.get("visit"), str):
                self.verdicts[line["visit"]] = line
        moved = True
        while moved:
            moved = self._start(feed, now) if self.current is None else self._follow(feed, now)
        if self.current is None and not self.ended and (self.directory / MANIFEST_FILE).is_file():
            try:
                manifest = kpi.object_of(self.directory / MANIFEST_FILE)
            except KpiError:
                return  # still being written: read at the next tick
            feed.deployment_ended(now, manifest)
            self.ended = True

    def _start(self, feed, now):
        loop, position = self.expected
        name = self.names[position]
        where = self.directory / LOOPS_DIR / f"{loop:04d}" / name
        if not where.is_dir():
            return False
        self.current = {"visit": f"{loop:04d}/{name}", "where": where, "schedule": False, "launched": False,
                        "reduced": False, "live": kpi.Tail(where / LIVE_FILE), "arm": self.arms.get(name)}
        self.tries = 0
        feed.visit_started(now, self.current["visit"], loop, position, name)
        return True

    def _schedule(self, found):
        log = found["where"] / PRODUCER_LOG
        if not log.is_file():
            return False
        if found["arm"] == "ai_only":
            return True
        try:
            return SCHEDULE_MARK.search(log.read_text(errors="replace")) is not None
        except OSError:
            return False

    def _count(self, feed, now, found, last):
        """Count the raw files of the visit once its request exists. True when the visit is settled."""
        where = found["where"]
        if not (where / REQUEST_FILE).is_file():
            if last:
                feed.reduced(now, found["visit"], problem=NO_REQUEST)
            return last
        made, problem, unread = _reduce(self.reducer, where, self.directory)
        if unread and not last and self.tries < REQUEST_TRIES:
            self.tries += 1  # the request is still being written: it is read again at the next tick
            return False
        feed.reduced(now, found["visit"], made, problem)
        return True

    def _follow(self, feed, now):
        found = self.current
        visit, where = found["visit"], found["where"]
        if not found["schedule"] and self._schedule(found):
            found["schedule"] = True
            feed.schedule_started(now, visit)
        lines = found["live"].read()
        if lines:
            feed.decisions(now, visit, lines)
        if not found["launched"] and (where / LAUNCH_FILE).is_file():
            found["launched"] = True
            feed.launch_ended(now, visit)
        if found["launched"] and not found["reduced"]:
            found["reduced"] = self._count(feed, now, found, last=False)
        line = self.verdicts.pop(visit, None)
        if line is None:
            return False
        lines = found["live"].read()
        if lines:
            feed.decisions(now, visit, lines)
        if not found["reduced"] and line.get("state") == "ended":
            self._count(feed, now, found, last=True)
        feed.judged(now, visit, line.get("state"), line.get("verdict"), line.get("first_failed"))
        loop, position = self.expected
        self.expected = (loop, position + 1) if position + 1 < len(self.names) else (loop + 1, 0)
        self.current = None
        return True


class Recorded:
    """A finished deployment on its recorded times. advance(feed, t) tells the feed every event up to t."""

    def __init__(self, directory, start, reducer):
        self.directory, self.reducer = Path(directory), reducer
        visits = kpi.lines_of(self.directory / VISITS_FILE) if (self.directory / VISITS_FILE).is_file() else []
        self.manifest = kpi.object_of(self.directory / MANIFEST_FILE) if (self.directory / MANIFEST_FILE).is_file() else None
        self.events, order = [], 0
        names = list(start["visited"])
        for record in visits:
            try:
                visit, name, loop = record["visit"], record["scenario"], record["loop"]
                t_start, t_end = record["t_started_ns"], record["t_ended_ns"]
            except KeyError as error:
                raise KpiError(f"a line of {VISITS_FILE} names no {error}") from None
            if t_end is None or t_end < t_start:
                raise KpiError(f"the visit {visit} names no time at which it ended")
            where = self.directory / record.get("directory", f"{LOOPS_DIR}/{visit}")
            times, phases = record.get("times") or {}, record.get("phases") or {}
            first, last = times.get("t_first_ns"), times.get("t_last_ns")
            # The releases of a visit lie on the clock of the deployment when they lie inside the visit. Where the
            # launcher is a double with a clock of its own they do not, and the times of the visit stand in.
            inside = first is not None and last is not None and t_start <= first <= last <= t_end
            launched = phases.get("launch_s")
            launch_end = t_end if launched is None else min(t_end, t_start + int(round(launched * 1e9)))
            if inside:
                launch_end = max(launch_end, last)
            reduce_s = phases.get("reduce_s") or 0.0
            self._add(t_start, order, "visit_started", visit, loop, record.get("position", names.index(name)), name)
            if first is not None:
                self._add(first if inside else t_start, order, "schedule_started", visit)
            live = where / LIVE_FILE
            for line in kpi.lines_of(live) if live.is_file() else []:
                at = line.get("t_decision_ns")
                at = at if inside and type(at) is int and t_start <= at <= launch_end else launch_end
                self._add(at, order, "decisions", visit, [line])
            self._add(launch_end, order, "launch_ended", visit, last if inside else None)
            if record.get("state") == "ended":
                self._add(min(t_end, launch_end + int(round(reduce_s * 1e9))), order, "count", visit, where)
            self._add(t_end, order, "judged", visit, record.get("state"), record.get("verdict"), record.get("first_failed"))
            order += 1
        last_time = max((event[0] for event in self.events), default=start.get("t_start_ns") or 0)
        ended_at = (self.manifest or {}).get("t_end_ns")
        self.t_end = max(last_time, ended_at) if type(ended_at) is int else last_time
        self.t_begin = min((event[0] for event in self.events), default=self.t_end)
        self.events.sort(key=lambda event: (event[0], event[1], event[2]))
        self.next, self.ended = 0, False

    def _add(self, t, order, name, *arguments):
        self.events.append((t, order, len(self.events), name, arguments))

    def advance(self, feed, t):
        while self.next < len(self.events) and self.events[self.next][0] <= t:
            at, _, _, name, arguments = self.events[self.next]
            self.next += 1
            if name == "count":
                visit, where = arguments
                if (where / REQUEST_FILE).is_file():
                    made, problem, _ = _reduce(self.reducer, where, self.directory)
                    if made is None and (where / REMOVED_FILE).is_file():
                        problem = f"{PRUNED}: it keeps its scorecard and is not counted again ({problem})"
                    feed.reduced(at, visit, made, problem)
                else:
                    feed.reduced(at, visit, problem=NO_REQUEST)
            else:
                getattr(feed, name)(at, *arguments)
        if not self.ended and self.next >= len(self.events) and t >= self.t_end:
            feed.deployment_ended(self.t_end, self.manifest, "manifest" if self.manifest is not None else "no_manifest")
            self.ended = True
