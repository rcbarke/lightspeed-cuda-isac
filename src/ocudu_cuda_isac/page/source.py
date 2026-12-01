"""Where the records of a page come from (Sprint 4.5, selector live_gui).

  Live      kpi.jsonl of a deployment as its aggregator appends to it. A line is a record when
            its newline is written, so a last line that is still being written is read at a later
            poll. The file is read in pieces of bounded size: a server that attaches to a
            deployment of hours holds a piece of its stream at a time, never the stream
  Recorded  the stream of a finished deployment, played at its recorded pace or faster. In the
            operation continuous the recording wraps from its last record to its first, under a
            loop counter of its own and with event IDs that keep counting, so that a showing
            without the hardware always has a picture. In the operation test it plays once, and
            its last record is final
  fixture   the smoke outputs of Sprint 0.3 as a small recorded stream: four scheduled updates
            of the fixture grid, one on time, one late, one dropped and one missing, with every
            time taken from the trace of the fixture. It measures no receiver and no GPU

A source reads and writes nothing. poll(now) returns what is due at the time it is given, as
(record, replay loop, event ID, final), so a unit case moves the clock itself.

The event ID of a record is its seq while a stream is followed or played once. A recording that
wraps counts on: record i of replay loop n has the ID n * (records of the recording) + i.
Standard library only, the record contract of the stream and the fixture of Sprint 0.3.
"""

import json
from pathlib import Path

from .. import replay as smoke
from ..telemetry import kpi
from ..telemetry.kpi import KpiError

OPERATIONS = ("continuous", "test")
CHUNK_BYTES = 4 * 1024 * 1024
FIXTURE_RUN = "fixture-s0.3-smoke"
FIXTURE_BRANCH = "fixture_trace"
FIXTURE_SCENARIO = "smoke_replay"
FIXTURE_LOOPS = 2
FIXTURE_REASON = "fixture: the smoke outputs of Sprint 0.3 hold no such figure"


def stream_path(path):
    """The stream of a deployment directory, or the file that was named."""
    path = Path(path)
    return path if path.suffix == ".jsonl" else path / kpi.STREAM_FILE


def check_records(records, path="the stream"):
    """Records as a page plays them: kpi/v1 objects, numbered from 0 without a gap. Raises KpiError."""
    if not records:
        raise KpiError(f"{path} holds no complete record")
    for position, record in enumerate(records):
        problems = kpi.record_problems(record)
        if problems:
            raise KpiError(f"{path}, record {position}: {problems[0]}")
        if record["seq"] != position:
            raise KpiError(f"{path}, record {position} carries the seq {record['seq']}: a recording is played from its "
                           "first record, without a gap")
    return records


def read_recording(path):
    """Every complete record of a recorded stream, checked. Raises KpiError."""
    path = stream_path(path)
    if not path.is_file():
        raise KpiError(f"{path} is no file. A deployment that ran before the stream existed has none: derive it with "
                       f"python -m ocudu_cuda_isac.telemetry --run-dir DIR --replay --output FILE, and name that file")
    return check_records(kpi.lines_of(path), path)


class Live:
    """kpi.jsonl of a deployment as it grows. poll() returns the records that became complete."""

    mode = "live"

    def __init__(self, path, chunk_bytes=CHUNK_BYTES):
        self.path, self.offset, self.chunk = stream_path(path), 0, chunk_bytes
        self.read, self.rejected, self.done, self.run_id, self.opened = 0, 0, False, None, False

    def describe(self):
        return {"mode": self.mode, "path": str(self.path), "operation": None, "speed": None}

    def waiting_for(self):
        return f"Waiting for the first record of {self.path}: the aggregator of the deployment writes it"

    def poll(self, now=None):
        if self.done:
            return []
        try:
            with open(self.path, "rb") as stream:
                self.opened = True
                stream.seek(self.offset)
                data = stream.read(self.chunk)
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
                record = json.loads(text)
            except ValueError:
                self.rejected += 1
                continue
            if kpi.record_problems(record):
                self.rejected += 1
                continue
            self.read += 1
            self.run_id = record["run_id"]
            final = "ended" in record
            made.append((record, None, record["seq"], final))
            if final:
                self.done = True
                break
        return made


class Recorded:
    """A recorded stream on its own times. poll(now) returns the records that are due, now in nanoseconds."""

    mode = "replay"

    def __init__(self, records, operation="continuous", speed=1.0, path=None):
        if operation not in OPERATIONS:
            raise KpiError("a recording is played in the operation continuous or test")
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not speed > 0:
            raise KpiError("--speed is a number above zero: 1 is the recorded pace")
        self.records, self.operation, self.speed, self.path = check_records(list(records)), operation, float(speed), path
        self.count = len(self.records)
        first = self.records[0]["t_host_ns"]
        self.at = [record["t_host_ns"] - first for record in self.records]
        # A recording that wraps pauses for one window of the stream between its last record and its first.
        steps = sorted(b - a for a, b in zip(self.at, self.at[1:]) if b > a)
        self.pause = steps[len(steps) // 2] if steps else 500_000_000
        self.span = self.at[-1] + self.pause
        self.begun, self.next, self.done, self.read, self.rejected = None, 0, False, 0, 0
        self.run_id = self.records[0]["run_id"]

    def describe(self):
        return {"mode": self.mode, "path": None if self.path is None else str(self.path), "operation": self.operation,
                "speed": self.speed, "records": self.count}

    def waiting_for(self):
        return "The recording starts"

    def poll(self, now):
        if self.done:
            return []
        if self.begun is None:
            self.begun = now
        elapsed = (now - self.begun) * self.speed
        made = []
        while not self.done:
            loop, index = divmod(self.next, self.count)
            if loop * self.span + self.at[index] > elapsed:
                break
            wraps = self.operation == "continuous"
            final = not wraps and index == self.count - 1
            made.append((self.records[index], loop if wraps else None, self.next, final))
            self.read += 1
            self.next += 1
            if final:
                self.done = True
        return made


# ---------------------------------------------------------------- the fixture of Sprint 0.3
def fixture_records(episode, trace, loops=FIXTURE_LOOPS, window_ns=500_000_000):
    """The smoke outputs of Sprint 0.3 as a recorded kpi/v1 stream of one scenario.

    episode and trace are the two objects of the fixture (configs/smoke_replay.json and
    configs/smoke_timing.json). Its ingress records and its timing summary are computed as
    python -m ocudu_cuda_isac computes them. One visit replays the fixture once: its windows are
    the scheduled updates, a window is timely when its update was published by the deadline of
    the trace, and its latency runs from the first symbol of the update to its publication.
    Every time is that of the trace. The stream holds no radio value, no score and no host
    sample, each with its reason.
    """
    ingress, _ = smoke.materialize(episode)
    summary = smoke.join_timing(ingress, trace)
    counts, updates = summary["counts"], summary["updates"]
    eligible = summary["scheduled_updates"]
    latencies = [row["latency_ns"] / 1000.0 for row in updates if "latency_ns" in row]
    by_seq = {row["seq"]: row for row in ingress}
    acquired = [(by_seq[row["seq"]]["symbol_times_ns"][-1] - by_seq[row["seq"]]["symbol_times_ns"][0]) / 1000.0
                for row in updates if "latency_ns" in row]
    behind = [(row["latency_ns"] - (by_seq[row["seq"]]["symbol_times_ns"][-1] - by_seq[row["seq"]]["symbol_times_ns"][0]))
              / 1000.0 for row in updates if "latency_ns" in row]
    states = {"timely": counts["on_time"], "late": counts["late"], "dropped": counts["dropped"], "invalid": 0,
              "missing": counts["missing"]}
    reduced = {f"sensing.{FIXTURE_BRANCH}.lines": eligible - counts["missing"],
               f"sensing.{FIXTURE_BRANCH}.windows.eligible": eligible,
               f"sensing.{FIXTURE_BRANCH}.windows.scored": 0, f"sensing.{FIXTURE_BRANCH}.windows.in_band": 0}
    reduced.update({f"sensing.{FIXTURE_BRANCH}.windows.{name}": count for name, count in states.items()})
    reduced = dict(sorted(reduced.items()))
    branch = {"deadline_us": summary["deadline_ns"] // 1000, "clock_map": summary["clock_domain"], "band_logit": 0.0,
              "windows": {"eligible": eligible, "scored": 0, "states": states, "in_band": 0,
                          "timely": kpi.ratio(states["timely"], eligible)},
              "decisions": {"lines": eligible - counts["missing"], "scored": 0, "present": 0},
              "latency": {"first_sample_to_decision": kpi.summary(latencies), "acquisition": kpi.summary(acquired),
                          "post_window": kpi.summary(behind), "sensor_boundary": kpi.summary([]),
                          "device": kpi.summary([])},
              "last": None}
    whole = branch["latency"]["first_sample_to_decision"]
    headline = {"radio": None, "sensing": {FIXTURE_BRANCH: {
        "timely": [states["timely"], eligible], "missing": states["missing"],
        "latency_us": {key: whole[key] for key in ("count", "p50", "p99")}}}}
    entry = {"name": FIXTURE_SCENARIO, "arm": "fixture", "role": "control",
             "axes": {"gpu_sharing": "none", "sensor_release": "none", "fault": "none",
                      "runtime": {FIXTURE_BRANCH: "fixture"}, "input_stage": {FIXTURE_BRANCH: "fixture"}},
             "produces": [f"decisions.{FIXTURE_BRANCH}"]}
    settings = dict(kpi.DEFAULT_SETTINGS)
    bounds = {"transition_max_ms": 30000.0, "visit_max_s": 120.0, "status": "proposed"}
    axes = {"operation": "continuous", "list_sha256": None, "levels_status": None, "levels": None, "model": None,
            "runtime": None, "engine": None, "profile": None, "registry": None, "rehearsal": None,
            "fixture": {"episode_id": summary["episode_id"], "clock_domain": summary["clock_domain"],
                        "scheduled_updates": eligible, "counts": counts},
            "scenarios": [entry], "bounds": bounds, "feed": settings, "faults": dict(kpi.FAULTS)}
    no_sample = "fixture: the host is not sampled"
    records, tally, total, by_loop = [], dict.fromkeys(("started", "counted", "functions", "fails", "interrupted",
                                                         "not_reduced"), 0), {}, {}
    # One visit takes two windows, and one more passes before the next one starts.
    visit_ns, gap_ns = 2 * window_ns, window_ns
    ended_at, plan = {}, []
    for loop in range(loops):
        start = loop * (visit_ns + gap_ns)
        plan += [(start + window_ns, loop, "running", None), (start + visit_ns, loop, "running", None),
                 (start + visit_ns + gap_ns, loop, "transition", loop)]
    plan.append((loops * (visit_ns + gap_ns) + window_ns, loops - 1, "ended", None))
    newest = None
    for seq, (at, loop, phase, judged) in enumerate(plan):
        visit = f"{loop:04d}/{FIXTURE_SCENARIO}"
        if phase == "running" and seq % 3 == 0:
            tally["started"] += 1
        events = None
        if judged is not None:
            tally["counted"] += 1
            tally["functions"] += 1
            kpi.add_counts(total, reduced)
            kpi.add_counts(by_loop.setdefault(str(loop), {}), reduced)
            newest, ended_at[visit] = visit, at - gap_ns
            events = {"visit": visit, "loop": loop, "position": 0, "scenario": FIXTURE_SCENARIO}
        starting = newest is None
        age = None if starting else (at - ended_at[newest]) / 1e9
        value = kpi.value("visit", None, reason="starting: no visit of this deployment has ended yet") if starting else \
            kpi.value("visit", branch, newest, FIXTURE_SCENARIO, age)
        record = {
            "schema": kpi.SCHEMA, "run_id": FIXTURE_RUN, "seq": seq, "t_host_ns": at, "window_s": window_ns / 1e9,
            "state": "replay", "source": "replay", "stale": [], "operation": "continuous", "loop": loop,
            "phase": "starting" if starting and phase != "ended" else phase,
            "scenario": {"name": FIXTURE_SCENARIO, "position": 0, "of": 1, "role": "control", "arm": "fixture"},
            "visit": visit, "in_flight": phase == "running", "next": FIXTURE_SCENARIO,
            "radio": kpi.value("off", None, reason="the fixture decodes nothing: it holds no receiver and no CRC"),
            "sensing": {FIXTURE_BRANCH: value,
                        "live": kpi.value("live", None, reason="the fixture publishes no decision to a live file")},
            "system": {name: kpi.value("live", None, reason=no_sample)
                       for name in ("gpu", "mps", "cpu", "memory", "thermal", "aggregator")},
            "visits": dict(tally),
            "scenarios": [{"scenario": FIXTURE_SCENARIO, "visits": tally["counted"], "functions": tally["functions"],
                           "fails": 0, "last": None if starting else {
                               "visit": newest, "verdict": "functions", "first_failed": None, "age_s": age,
                               "headline": headline}}],
            "feed": {"faults": 0, "by_fault": dict.fromkeys(kpi.FAULTS, 0), "largest_age_s": age,
                     "largest_transition_s": None if tally["counted"] < 2 else (gap_ns + window_ns) / 1e9,
                     "largest_visit_s": None if starting else (visit_ns + gap_ns) / 1e9}}
        record["system"]["ring"] = {}
        if seq == 0:
            record["axes"] = axes
        if events is not None:
            record["reduced"] = [dict(events, counts=reduced, names=len(reduced), problem=None)]
            record["visit_ended"] = [dict(events, state="ended", verdict="functions", first_failed=None, counted=True,
                                          reduced=True, live_decisions=0,
                                          loop_counts=dict(sorted(by_loop[str(loop)].items())),
                                          deployment_counts=dict(sorted(total.items())))]
        if phase == "ended":
            record["ended"] = {
                "reason": "fixture", "deployment": None,
                "verdicts": [{"scenario": FIXTURE_SCENARIO, "visits": tally["counted"], "functions": tally["functions"],
                              "fails": 0, "verdict": "functions", "first_failed": None}],
                "visits": dict(tally),
                "counts": {"deployment": dict(sorted(total.items())),
                           "loops": {name: dict(sorted(found.items())) for name, found in sorted(by_loop.items())}},
                "labeled": None,
                "feed": {"records": len(plan), "faults": 0, "by_fault": dict.fromkeys(kpi.FAULTS, 0),
                         "largest_age_s": age, "largest_transition_s": record["feed"]["largest_transition_s"],
                         "largest_visit_s": record["feed"]["largest_visit_s"],
                         "bounds": {"feed_max_age_s": settings["feed_max_age_s"],
                                    "transition_max_ms": bounds["transition_max_ms"],
                                    "visit_max_s": bounds["visit_max_s"],
                                    "stale_timeout_s": settings["stale_timeout_s"]}},
                "cost": {"fixture": True, "records": len(plan)}}
        records.append(record)
    return check_records(records, "the fixture")


def fixture(root, operation="continuous", speed=1.0):
    """The fixture of this checkout as a recording that is ready to play."""
    episode = smoke.load_json(Path(root) / "configs" / "smoke_replay.json")
    trace = smoke.load_json(Path(root) / "configs" / "smoke_timing.json")
    try:
        records = fixture_records(episode, trace)
    except smoke.ContractError as error:
        raise KpiError(f"the fixture of Sprint 0.3 is unusable: {error}") from None
    made = Recorded(records, operation, speed)
    made.mode = "fixture"
    return made
