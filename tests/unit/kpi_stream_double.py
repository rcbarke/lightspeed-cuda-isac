#!/usr/bin/env python3
"""Doubles for Sprint 4.4 (selector kpi_stream), on a host without a GPU, an MPS daemon or a receiver.

  deploy()     a recorded deployment: the loop of evaluation/deployment.py on the bench double of
               Sprint 4.3 (tests/unit/advisor_demo_double.py) with records=True, so that every
               visit holds the files a paced launch writes and the scorecard of Sprint 4.2 of
               them, on a clock that only the test moves. A visit takes visit_s for its launch,
               with its first release lead_s after its start and its last one lead_s before the
               end of its launch, and gap_s for its reduction: the transition from the last
               release of a visit to the first release of the next is gap_s + 2 * lead_s.
  Slow         that bench with a delay ahead of chosen visits, so that one transition is longer
  grow()       the files of a finished deployment, written again into a new directory one step
               at a time, as a deployment writes them while it runs: the directory of a visit,
               the log of its producer with the announced schedule, the live file of its sensor,
               the record of its launch, the request of its second reduction, its verdict
  Host         what the samplers ask of a machine, as a test plans it
  Clock        a monotonic clock that the test moves, and a sleep that moves it

It is not a test module: discovery skips it.
"""

import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import advisor_demo_double as double  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402

NATIVE_ONLY = {"cusense_like": "native", "delay_doppler": "off"}
# One transition of the recording: the reduction of a visit and the lead of two schedules.
VISIT_S, LEAD_S, GAP_S = 2.0, 0.25, 1.0
TRANSITION_S = GAP_S + 2 * LEAD_S


def two(status="proposed"):
    """Two scenarios: one with a receiver and the native sensor, and one with the tap off."""
    return {"schema": dep.SCENARIOS_SCHEMA, "status": status, "list": [
        double.scenario("concurrent", "concurrent", "control", runtime=NATIVE_ONLY),
        double.scenario("dsp_only", "dsp_only", "control")]}


class Slow(double.Bench):
    """The bench double with a delay ahead of the launch of chosen visits: {(loop, scenario): seconds}."""

    def __init__(self, clock, delays=None, **options):
        super().__init__(clock, **options)
        self.delays = dict(delays or {})

    def visit(self, ticket):
        self.clock.advance(self.delays.get((ticket["loop"], ticket["scenario"]["name"]), 0.0))
        return super().visit(ticket)


def deploy(directory, operation="continuous", loops=3, scenarios=None, plan=None, delays=None, clock=None, **changes):
    """Run one deployment on the double and leave its files. Returns (manifest, bench, clock)."""
    clock = clock or double.Clock()
    bench = Slow(clock, delays, plan=plan, records=True, visit_s=VISIT_S, lead_s=LEAD_S, gap_s=GAP_S)
    limits = double.bounds(**dict({"transition_max_ms": 2000, "visit_max_s": 30}, **changes))
    made = dep.Deployment(directory, operation, scenarios or two(), limits, bench, clock,
                          loops=loops if operation == "continuous" else None)
    bench.deployment = made
    return made.run(), bench, clock


def decision_lines(where):
    """The lines that sense_host --live would have appended in a visit: its scored decisions, without digests."""
    path = Path(where) / "sensor" / "decisions.jsonl"
    if not path.is_file():
        return []
    lines = [json.loads(text) for text in path.read_text(encoding="ascii").splitlines() if text.strip()]
    return [dict(line, input=None) for line in lines if line["status"] == "ok"]


def add_live_files(directory):
    """Give every visit of a finished deployment the live file of its sensor, where it has one."""
    for record in dep.lines_of(Path(directory) / dep.VISITS_FILE):
        where = Path(directory) / record["directory"]
        lines = decision_lines(where)
        if lines:
            (where / "live").mkdir(exist_ok=True)
            (where / "live" / "sensor.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="ascii")


class Grown:
    """A finished deployment written again, step by step, into a new directory.

    Every step writes what a deployment writes at that point, and the caller polls its source
    between two steps. The request of a visit keeps naming the raw files of the finished
    deployment, which are read and never copied.
    """

    def __init__(self, finished, directory):
        self.finished, self.directory = Path(finished), Path(directory)
        self.directory.mkdir(parents=True)
        self.visits = dep.lines_of(self.finished / dep.VISITS_FILE)

    def start(self):
        shutil.copy(self.finished / dep.START_FILE, self.directory / dep.START_FILE)

    def where(self, record):
        return self.directory / record["directory"]

    def steps(self, record):
        """The steps of one visit, as (name, action) in the order a deployment takes them."""
        source, target = self.finished / record["directory"], self.where(record)
        lines = decision_lines(source)
        text = "".join(json.dumps(line) + "\n" for line in lines)

        def launch():
            (target / "launch.json").write_text(json.dumps({"schema": "m1-launch/v1", "label": record["visit"]}))

        def request():
            if (source / "recount.request.json").is_file():
                shutil.copy(source / "recount.request.json", target / "recount.request.json")
                shutil.copy(source / "scorecard.json", target / "scorecard.json")

        def verdict():
            with open(self.directory / dep.VISITS_FILE, "a", encoding="ascii") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

        def half():
            # One whole line and the first half of the next: the sensor is in the middle of an append.
            first = text.index("\n") + 1
            (target / "live").mkdir()
            (target / "live" / "sensor.jsonl").write_text(text[:first + (len(text) - first) // 8], encoding="ascii")

        made = [("directory", lambda: target.mkdir(parents=True)),
                ("schedule", lambda: (target / "producer.log").write_text(
                    "pilot_ls --plan plan.json\npilot_ls: schedule start 123456789 ns on the host monotonic clock\n"))]
        if lines:
            made += [("half", half), ("whole", lambda: (target / "live" / "sensor.jsonl").write_text(text, encoding="ascii"))]
        return made + [("launch", launch), ("request", request), ("verdict", verdict)]

    def end(self):
        shutil.copy(self.finished / dep.MANIFEST_FILE, self.directory / dep.MANIFEST_FILE)


class Clock(double.Clock):
    """A clock that a sleep moves: the loop of an aggregator runs on it without waiting."""

    def sleep(self, seconds):
        self.advance(max(seconds, 0.0))


class Line:
    """What nvidia-smi prints, one planned batch of lines per reading, and whether it has ended."""

    def __init__(self, batches, status=None):
        self.batches, self.ended, self.closed = list(batches), status, False

    def lines(self):
        return self.batches.pop(0) if self.batches else []

    def status(self):
        return self.ended if not self.batches else None

    def close(self):
        self.closed = True


class Host:
    """A machine as a test plans it: which tools it has, what they print, and which files it holds."""

    def __init__(self, tools=(), files=None, smi=None, control=None, zones=()):
        self.tools, self.files, self.smi, self.control = set(tools), dict(files or {}), smi, dict(control or {})
        self.thermal, self.commands, self.started = list(zones), [], []

    def read(self, path):
        found = self.files.get(str(path))
        return found.pop(0) if isinstance(found, list) and len(found) > 1 else found[0] if isinstance(found, list) else found

    def zones(self):
        return self.thermal

    def which(self, name):
        return f"/usr/bin/{name}" if name in self.tools else None

    def run(self, command, text="", env=None, timeout=2.0):
        self.commands.append((command[0], text.strip(), dict(env or {})))
        return self.control.get(text.strip(), (0, ""))

    def stream(self, command, env=None):
        self.started.append(command)
        return self.smi

    def times(self):
        return 0.25

    def affinity(self):
        return [0, 1]


def stat(busy, idle, cpus=(5, 6)):
    """A /proc/stat with the given busy and idle ticks on each named CPU."""
    return "cpu  1 0 1 1 0 0 0 0\n" + "".join(f"cpu{cpu} {busy} 0 0 {idle} 0 0 0 0 0 0\n" for cpu in cpus)
