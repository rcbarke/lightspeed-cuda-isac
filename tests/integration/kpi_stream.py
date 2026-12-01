#!/usr/bin/env python3
"""Sprint 4.4 integration driver (selector kpi_stream). Hardware command, not part of unit discovery.

It deploys the demonstration with scripts/run_demo.py as Sprint 4.3 does, once in the operation
test and then in the operation continuous, and this time the aggregator of the KPI stream runs
beside every visit: python -m ocudu_cuda_isac.telemetry, a process of its own that the runner
starts off the GPU and outside the PHY CPU set. The driver then derives the stream of every
finished deployment again in replay, of the two it ran and of the two that the accepted Sprint
4.3 run archived, and compares three counts of every visit that share no code: the live stream,
the replayed stream and the scorecard of Sprint 4.2. Seven cases, each graded on its own:

  control      the Sprint 4.3 run is ACCEPTED with a closed hardware gate, names the runs behind
               it and holds its two deployments; the profile declares the settings of the feed
  test         one pass beside the aggregator: every scenario once, each functions on all five
               checks, kpi among them from a record of the live stream; the stream ends with one
               record of the phase ended that holds the verdict of every scenario
  continuous   the loops of the configuration beside the aggregator: no record of the feed is
               stale; after the first visit that produced it no record lacks a radio or a
               sensing value, across every wrap; the largest age, the longest transition and the
               longest visit are archived beside their bounds; the counts per visit, per loop
               and since the start are those of the scorecards, and no visit is counted twice
  replay       each of the four deployments is replayed without hardware into a file of its own:
               live stream, replayed stream and scorecard hold the same integers for every
               visit (kpi_parity.json), and no file of a deployment was added, removed or written
  inventory    the aggregator is no client of the MPS daemon and no compute process of the GPU in
               any inventory of any launch; it ran on the CPUs of the tools, without a visible
               device and without a CUDA library; its CPU cost is archived
  impact       short passes of two scenarios in one session, with the aggregator on and off and
               with the live file of the sensor on and off: PUSCH service times, the cuSense
               boundary and the ring accounts of each arm, and each difference of two arms
               beside the most that two passes of one arm differ by; recorded and not graded
  records      kpi_stream.json and kpi_parity.json: the feed of both deployments with its bounds,
               the parity of every visit, the inventory, the cost and the arms, and what is open

    python tests/integration/kpi_stream.py --config configs/integration/kpi_stream.json \\
        --s43-run results/runs/s43-spark-001 --output-dir results/runs/s44-spark-001/kpi_stream

The output directory must be new. The exit status is 0 only when every check of every case
passed. The stream is derived: no latency and no detection rate is graded from it. What the gate
grades is that the stream counts what the scorecard counts and that the feed of a deployment has
no fault. The page that reads the stream is built with Sprint 4.5 and graded by its gate.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_demo  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402
from ocudu_cuda_isac.evaluation.deployment import DeploymentError  # noqa: E402
from ocudu_cuda_isac.telemetry import aggregator  # noqa: E402
from ocudu_cuda_isac.telemetry import follow  # noqa: E402
from ocudu_cuda_isac.telemetry import kpi  # noqa: E402
from ocudu_cuda_isac.telemetry import samplers  # noqa: E402
from ocudu_cuda_isac.telemetry.kpi import KpiError  # noqa: E402

CONFIG_SCHEMA = "integration-config/kpi_stream/v1"
GRADE_SCHEMA = "integration-grade/kpi_stream/v1"
RECORD_SCHEMA = "kpi-stream/v1"
PARITY_SCHEMA = "kpi-parity/v1"
RECORD_FILE, PARITY_FILE = "kpi_stream.json", "kpi_parity.json"
CASES = ("control", "test", "continuous", "replay", "inventory", "impact", "records")
CONFIG_FIELDS = {"schema", "selector", "profile", "control", "continuous", "impact", "expect"}
EXPECT_FIELDS = {"min_loops_after_warmup", "min_wraps", "cadence_hz"}
# What an arm of the impact case passes to the runner.
ARMS = {"feed_on": ("--kpi", "on", "--live", "on"), "feed_off": ("--kpi", "off", "--live", "on"),
        "live_off": ("--kpi", "off", "--live", "off")}
SAMPLERS_ON_HARDWARE = ("gpu", "mps", "cpu", "memory")
OPEN = ("the page attached to a deployment: Sprint 4.5 built it on this stream, and the gate of that sprint attaches "
        "it",
        "the maps of a record (estimate magnitude, location map, delay-Doppler map) and the parity of the two "
        "estimates: the stream carries none, and the page of Sprint 4.5 draws none",
        "calibrated settings of the feed: Sprint 4.6 calibrates feed_max_age_s and the bounds of a deployment on this "
        "deployment",
        "a feed of the radio side inside a visit: it needs a writer beside the paced loop and belongs to the "
        "sustained run of Sprint 5.3")


class ConfigError(ValueError):
    """The configuration or the run setup is unusable. Nothing was graded."""


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Grade:
    """Collects PASS, FAIL and NOTE lines. A case passes only when it has no FAIL line."""

    def __init__(self):
        self.lines, self.results = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self._line(("PASS" if passed else "FAIL") + f"  S4.4 {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, told):
        self._line(f"NOTE  S4.4 {case} {told}")

    def _line(self, line):
        self.lines.append(line)
        print(line, flush=True)


def load_config(path):
    try:
        config = read_json(path)
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the configuration: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != "kpi_stream":
        raise ConfigError(f"the configuration must be a {CONFIG_SCHEMA} object with exactly: "
                          + ", ".join(sorted(CONFIG_FIELDS)))
    try:
        expect, loops, impact = config["expect"], config["continuous"]["loops"], config["impact"]
        if set(config["control"]) != {"advisor_demo"} or set(config["continuous"]) != {"loops"} \
                or set(expect) != EXPECT_FIELDS or set(impact) != {"scenarios", "order"}:
            raise ConfigError("control names the directory of the Sprint 4.3 driver inside its run, continuous the loops "
                              "of the second deployment, impact its scenarios and the order of its arms, and expect: "
                              + ", ".join(sorted(EXPECT_FIELDS)))
        numbers = [loops, expect["min_loops_after_warmup"], expect["min_wraps"]]
        if any(type(value) is not int or value < 0 for value in numbers) or loops < 2:
            raise ConfigError("a count of the configuration is no integer that is not negative, or the continuous "
                              "deployment has no loop after its warm-up")
        if not isinstance(impact["scenarios"], list) or not impact["scenarios"] \
                or any(not isinstance(name, str) for name in impact["scenarios"]):
            raise ConfigError("impact.scenarios lists the scenarios of a short pass by name")
        if not isinstance(impact["order"], list) or any(arm not in ARMS for arm in impact["order"]) \
                or (impact["order"] and set(impact["order"]) != set(ARMS)):
            raise ConfigError("impact.order lists the arms of the short passes in the order they run, each of "
                              + ", ".join(ARMS) + " once at least, or is empty")
        if not isinstance(config["profile"], str):
            raise ConfigError("profile names the experiment profile, relative to the checkout")
    except (KeyError, TypeError) as error:
        raise ConfigError(f"the configuration is incomplete or unusable: {error!r}") from None
    return config


def listing(directory):
    """Every file under a directory with its size and its modification time: what a reader must leave as it was."""
    directory = Path(directory)
    return sorted((str(path.relative_to(directory)), path.stat().st_size, path.stat().st_mtime_ns)
                  for path in directory.rglob("*") if path.is_file())


def telemetry(*arguments, timeout=3600):
    """The aggregator as a user runs it: a process of its own, off the GPU. Returns the finished process."""
    path = os.pathsep.join(part for part in (str(ROOT / "src"), os.environ.get("PYTHONPATH")) if part)
    return subprocess.run([sys.executable, "-m", "ocudu_cuda_isac.telemetry", *[str(item) for item in arguments]],
                          capture_output=True, text=True, timeout=timeout, check=False,
                          env=dict(os.environ, PYTHONPATH=path, CUDA_VISIBLE_DEVICES=""))


class Setup:
    """What every case shares: the configuration, the control, the profile and the deployments of this gate."""

    def __init__(self, config, out, args):
        self.config, self.out, self.args, self.rehearsal = config, Path(out), args, args.rehearsal
        self.profile_path = Path(config["profile"]) if Path(config["profile"]).is_absolute() else ROOT / config["profile"]
        self.profile = self.scenarios = self.bounds = self.settings = None
        self.s43_out = self.s36_run = self.s35_run = None
        self.loops = args.loops or config["continuous"]["loops"]
        self.bundles, self.statuses, self.streams, self.archived = {}, {}, {}, {}
        self.replayed, self.before, self.parity = {}, {}, None

    def names(self):
        return [entry["name"] for entry in self.scenarios["list"]]

    def adopt(self, name, directory):
        """Read a finished deployment of this gate: its bundle and the stream its aggregator wrote."""
        directory = Path(directory)
        self.bundles[name] = dep.open_bundle(directory, run_demo.KNOWN_MODELS, strict=False)
        if (directory / kpi.STREAM_FILE).is_file():
            self.streams[name] = kpi.open_stream(directory / kpi.STREAM_FILE)
        return self.bundles[name]

    def deploy(self, name, extra):
        """One deployment by the runner, in this process. Returns its exit status."""
        where = self.out / name
        where.parent.mkdir(parents=True, exist_ok=True)
        arguments = ["--output-dir", str(where), "--profile", str(self.profile_path), *extra]
        if self.s36_run is not None:
            arguments += ["--s36-run", str(self.s36_run)]
        if self.s35_run is not None:
            arguments += ["--s35-run", str(self.s35_run)]
        if self.args.adapter_build:
            arguments += ["--adapter-build", str(self.args.adapter_build)]
        if self.args.core_build:
            arguments += ["--core-build", str(self.args.core_build)]
        if self.rehearsal:
            arguments.append("--rehearsal")
        print(f"kpi_stream: python scripts/run_demo.py {shlex.join(arguments)}", flush=True)
        try:
            status = run_demo.main(arguments)
        except SystemExit as stop:
            status = stop.code
        self.statuses[name] = status
        if (where / dep.START_FILE).is_file():
            self.adopt(name, where)
        return status


def run_name(path):
    """The name of a run from its directory or from the output directory of its driver inside it."""
    path = Path(str(path))
    return path.parent.name if path.name in ("advisor_demo", "demo_scorecard", "mps_pacing", "sense_core",
                                             "cusense_frontend", "presence_head") else path.name


# ---------------------------------------------------------------- what a stream says, as functions of a stream
def feed_facts(stream):
    """The faults of a feed and its largest figures beside their bounds, from the records of one stream."""
    ended, stale = stream.ended, stream.stale()
    first = None if not stale else {"seq": stale[0]["seq"], "faults": stale[0]["stale"]}
    feed = (ended or {}).get("feed") or (stream.last or {}).get("feed") or {}
    bounds = feed.get("bounds") or {}
    return {"records": len(stream.records), "stale_records": len(stale), "first_stale": first,
            "faults": feed.get("faults"), "by_fault": feed.get("by_fault"),
            "largest_age_s": feed.get("largest_age_s"), "feed_max_age_s": bounds.get("feed_max_age_s"),
            "largest_transition_s": feed.get("largest_transition_s"),
            "transition_max_s": None if bounds.get("transition_max_ms") is None else bounds["transition_max_ms"] / 1000.0,
            "largest_visit_s": feed.get("largest_visit_s"), "visit_max_s": bounds.get("visit_max_s"),
            "stale_timeout_s": bounds.get("stale_timeout_s"), "ended": None if ended is None else ended.get("reason")}


def feed_problems(facts):
    """Why a feed is not clean: a stale record, a counted fault, or a stream that did not end with its deployment."""
    made = []
    if facts["ended"] != "manifest":
        made.append(f"the stream ended by {facts['ended']} and not with the manifest of its deployment")
    if facts["stale_records"]:
        fault = facts["first_stale"]["faults"][0]
        made.append(f"{facts['stale_records']} record(s) are stale, first record {facts['first_stale']['seq']}: "
                    f"{fault['fault']}, {fault['detail']}")
    if facts["faults"]:
        made.append(f"the feed counted {facts['faults']} fault(s): {json.dumps(facts['by_fault'], sort_keys=True)}")
    return made


def groups_of(stream):
    """The radio and the sensing values that a feed shows: the places every record has to fill."""
    record = stream.records[0] if stream.records else {}
    branches = sorted(name for name in (record.get("sensing") or {}) if name != "live")
    radio = ["radio"] if (record.get("radio") or {}).get("kind") != "off" or (record.get("radio") or {}).get("value") else []
    return radio + [f"sensing.{branch}" for branch in branches]


def measurements(stream, warmup_loops):
    """From where on every record holds a radio and a sensing value, and which records behind it lack one."""
    groups = groups_of(stream)
    judged = sorted(item["seq"] for item in stream.judged.values() if item["counted"])
    radio_from = stream.complete_from(("radio",)) if "radio" in groups else None
    complete = stream.complete_from(groups)
    warm = [item["seq"] for item in stream.judged.values() if item["loop"] < max(warmup_loops, 1)]
    wraps = [record["seq"] for before, record in zip(stream.records, stream.records[1:])
             if record["loop"] is not None and before["loop"] is not None and record["loop"] > before["loop"]]
    lacking = [] if complete is None else stream.incomplete_after(complete, groups)
    by_group = {}
    for place in groups:
        first = stream.complete_from((place,))
        visit = None
        if first is not None:
            visit = dict(kpi.values_of(stream.records[first]))[place]["visit"]
        by_group[place] = {"from_seq": first, "first_visit": visit}
    return {"groups": groups, "by_group": by_group, "first_verdict_seq": judged[0] if judged else None,
            "radio_from_seq": radio_from, "complete_from_seq": complete, "end_of_warmup_seq": max(warm) if warm else None,
            "records_behind": 0 if complete is None else len(stream.records) - 1 - complete, "lacking": lacking,
            "wraps": wraps, "wraps_behind": 0 if complete is None else sum(seq > complete for seq in wraps)}


def sampled(stream):
    """How many records hold a value of each sampler, and the reason of the first one that holds none."""
    made = {}
    for name in ("gpu", "mps", "cpu", "memory", "thermal", "aggregator"):
        items = [record["system"][name] for record in stream.records]
        missing = [item["reason"] for item in items if item["value"] is None]
        made[name] = {"records": sum(item["value"] is not None for item in items), "of": len(items),
                      "first_reason": missing[0] if missing else None}
    return made


def kinds(stream, start):
    """What a record shows of a sensing branch while a scenario that does not produce it is in effect."""
    produces = {entry["name"]: set(entry["streams"]["produces"]) for entry in start["scenarios"]["list"]}
    made = {"off_records": 0, "off_held": 0, "off_from": {}, "wrong": []}
    for record in stream.records:
        scenario = (record.get("scenario") or {}).get("name")
        if scenario is None or record["phase"] == "ended":
            continue
        for branch, item in (record.get("sensing") or {}).items():
            if branch == "live":
                continue
            off = f"decisions.{branch}" not in produces[scenario]
            if (item["kind"] == "off") != off:
                made["wrong"].append(f"record {record['seq']}: sensing.{branch} is of the kind {item['kind']} while "
                                     f"{scenario} is in effect")
            if not off:
                continue
            made["off_records"] += 1
            if item["value"] is not None:
                made["off_held"] += 1
                made["off_from"].setdefault(scenario, set()).add(item["scenario"])
                if f"decisions.{branch}" not in produces.get(item["scenario"], ()):
                    made["wrong"].append(f"record {record['seq']}: sensing.{branch} is held from {item['scenario']}, "
                                         "which does not produce it")
    made["off_from"] = {name: sorted(found) for name, found in sorted(made["off_from"].items())}
    return made


def live_lines(bundle, stream):
    """The complete lines of the live file of every visit beside the decisions that the stream read of it.

    A sensor that a fault ended in the middle of an append leaves a last line without its newline:
    it is no decision, the stream does not parse it, and it is counted apart.
    """
    made, wrong = [], []
    for visit in bundle.ended():
        path = bundle.directory / visit["directory"] / "live" / "sensor.jsonl"
        if not path.is_file():
            continue
        whole, _, rest = path.read_bytes().rpartition(b"\n")
        lines = len([text for text in whole.split(b"\n") if text.strip()])
        read = (stream.judged.get(visit["visit"]) or {}).get("live_decisions")
        made.append({"visit": visit["visit"], "scenario": visit["scenario"], "lines": lines, "read": read,
                     "unfinished": bool(rest.strip())})
        if read != lines:
            wrong.append(f"{visit['visit']}: the live file holds {lines} line(s) and the stream read {read}")
    return made, wrong


def sums_problems(directory, stream):
    """Are the counts per loop and since the start the sums of the scorecards, and is every visit in them once?"""
    cards, wrong = aggregator.scorecards_of(directory), []
    ended = stream.ended or {}
    total, by_loop, labeled = {}, {}, {}
    for visit, card in cards.items():
        plain, needs = kpi.split_counts(card)
        kpi.add_counts(total, plain)
        kpi.add_counts(labeled, needs)
        kpi.add_counts(by_loop.setdefault(str(int(visit.split("/")[0])), {}), plain)
    counts = ended.get("counts") or {}
    if counts.get("deployment") != dict(sorted(total.items())):
        wrong.append("the counts since the start of the deployment are not the sum of its scorecards")
    if counts.get("loops") != {loop: dict(sorted(found.items())) for loop, found in sorted(by_loop.items())}:
        wrong.append("the counts of a loop are not the sum of the scorecards of its visits")
    if ended.get("labeled") is not None and ended["labeled"].get("deployment") != dict(sorted(labeled.items())):
        wrong.append("the counts of the evaluator view since the start are not the sum of the scorecards")
    counted = sorted(visit for visit, item in stream.judged.items() if item["counted"])
    if counted != sorted(cards) or sorted(stream.reduced) != sorted(cards):
        wrong.append(f"the stream counted {len(counted)} visit(s) and reduced {len(stream.reduced)}, and the deployment "
                     f"holds {len(cards)} scorecard(s)")
    if len({item["seq"] for item in stream.judged.values()} | set()) == 0 and cards:
        wrong.append("the stream holds no verdict of a visit")
    return wrong, {"visits": len(cards), "names": len(total), "labeled_names": len(labeled),
                   "loops": len(by_loop), "offered_releases": total.get("radio.releases.offered")}


def three_way(name, directory, live, replayed):
    """One entry per visit: the counts of the live stream, of the replayed stream and of the scorecard.

    live or replayed may be None: a deployment that ran before the stream existed has no live
    stream. A visit whose raw records the declared retention removed is counted by no replay:
    its entry says so, and that is no problem. Returns (entries, problems).
    """
    cards, entries, problems = aggregator.scorecards_of(directory), [], []
    for visit, card in cards.items():
        entry = {"deployment": name, "visit": visit, "scenario": visit.split("/", 1)[1], "scorecard": len(card),
                 "live": None, "replay": None, "live_equals_replay": None}
        sides = {}
        for side, stream in (("live", live), ("replay", replayed)):
            if stream is None:
                continue
            found = stream.reduced.get(visit)
            if found is None or found.get("counts") is None:
                pruned = found is not None and str(found.get("problem") or "").startswith(follow.PRUNED)
                entry[side] = {"names": 0, "equal": None if pruned else False, "differing": [], "pruned": pruned,
                               "problem": "the stream holds no counts of the visit" if found is None else found["problem"]}
                if not pruned:
                    problems.append(f"{name} {visit}: the {side} stream holds no counts of the visit"
                                    + ("" if found is None else f": {found['problem']}"))
                continue
            labeled = stream.labeled(visit)
            differing, compared = kpi.counts_problems(card, found["counts"], labeled)
            entry[side] = {"names": compared, "equal": not differing and compared > 0, "differing": differing[:8],
                           "pruned": False, "record": found["seq"], "evaluator_view": labeled is not None}
            sides[side] = (found["counts"], labeled)
            problems += [f"{name} {visit}, {side} stream: {text}" for text in differing[:3]]
        if len(sides) == 2:
            entry["live_equals_replay"] = sides["live"] == sides["replay"]
            if not entry["live_equals_replay"]:
                problems.append(f"{name} {visit}: the live stream and the replayed stream hold other counts")
        # Equal: no side disagrees and one side at least counted the visit. None: no reader could count it.
        told = [entry[side]["equal"] for side in ("live", "replay") if entry[side] is not None]
        entry["equal"] = False if False in told or entry["live_equals_replay"] is False else True if True in told else None
        entries.append(entry)
    return entries, problems


def inventory_of(bundle):
    """Every process identifier that a launch of the deployment saw at the MPS daemon or on the GPU."""
    clients, compute, launched, readings, visits = set(), set(), set(), 0, 0
    for visit in bundle.ended():
        path = bundle.directory / visit["directory"] / "launch.json"
        if not path.is_file():
            continue
        visits += 1
        record = read_json(path)
        launched |= {entry["pid"] for entry in record.get("processes") or [] if type(entry.get("pid")) is int}
        for found in record.get("inventories") or []:
            readings += 1
            for pids in (found.get("clients") or {}).values():
                clients |= {int(pid) for pid in pids}
            for line in found.get("compute_apps") or []:
                word = str(line).split(",")[0].strip()
                if word.isdigit():
                    compute.add(int(word))
    return {"visits": visits, "readings": readings, "clients": sorted(clients), "compute": sorted(compute),
            "launched": sorted(launched)}


def figures_of(card, where=None):
    """What the impact case reads of the scorecard of one visit: counts with their denominators, and medians.

    where is the directory of the visit: the deepest that the ring of the estimates got is in the
    report of that ring and in no scorecard.
    """
    made = {"radio": None, "sensing": None, "ring": None}
    radio = card.get("radio")
    if radio is not None:
        name, backend = sorted(radio["backends"].items())[0]
        made["radio"] = {"backend": name, "service_us": {key: backend["service"][f"{key}_us"] for key in ("p50", "p99")},
                         "service_count": backend["service"]["count"],
                         "decoded": [backend["outcomes"]["decoded"], backend["scheduled"]],
                         "jobs_within_allowance": [radio["jobs"]["within_allowance"]["numerator"],
                                                   radio["jobs"]["within_allowance"]["denominator"]],
                         "skipped": radio["jobs"]["states"]["skipped"]}
    sensing = (card.get("sensing") or {}).get("cusense_like")
    if sensing is not None:
        latency = sensing["latency"]
        made["sensing"] = {"windows": [sensing["windows"]["states"]["timely"], sensing["windows"]["eligible"]],
                           "boundary_us": {key: latency["sensor_boundary"][f"{key}_us"] for key in ("p50", "p99")},
                           "boundary_count": latency["sensor_boundary"]["count"],
                           "post_window_us": {key: latency["post_window"][f"{key}_us"] for key in ("p50", "p99")},
                           "first_sample_us": {key: latency["first_sample_to_decision"][f"{key}_us"]
                                               for key in ("p50", "p99")}}
    account = (card.get("observations") or {}).get("o3")
    if account is not None:
        made["ring"] = {"published": account["ended"]["published"], "dropped": account["ended"]["dropped"],
                        "released": account["after_publication"]["released"],
                        "reclaimed": account["after_publication"]["reclaimed"],
                        "pending": account["after_publication"]["pending"], "max_depth": None}
        report = None if where is None else Path(where) / "native" / "estimate" / "ring.json"
        if report is not None and report.is_file():
            made["ring"]["max_depth"] = (read_json(report).get("counts") or {}).get("max_depth")
    return made


def seconds(value):
    return "none" if value is None else f"{value:.1f} s"


# ---------------------------------------------------------------- cases
def run_control(setup, grader):
    name, config, args = "control", setup.config, setup.args
    s43_run = args.s43_run.resolve()
    out = s43_run / config["control"]["advisor_demo"]
    out = out if (out / "grade.json").is_file() else s43_run
    setup.s43_out = out
    grade, manifest = read_json(out / "grade.json"), read_json(out / "manifest.json")
    summary = (s43_run / "summary.txt").read_text(errors="replace") if (s43_run / "summary.txt").is_file() else None
    passed = grade.get("selector") == "advisor_demo" and grade.get("judgment") == "pass"
    closed = grade.get("hardware_gate") == "closed" and grade.get("rehearsal") is False
    accepted = summary is None or ("Sprint 4.3: ACCEPTED on this DGX Spark" in summary and "\nFAIL  " not in summary)
    held, visits, streamed = {}, 0, 0
    if passed:
        setup.s36_run = None if manifest.get("s36_run") is None else Path(manifest["s36_run"])
        setup.s35_run = None if manifest.get("s35_run") is None else Path(manifest["s35_run"])
        for key, relative in sorted((manifest.get("deployments") or {}).items()):
            where = out / relative
            if (where / dep.START_FILE).is_file() and (where / dep.MANIFEST_FILE).is_file():
                held[key] = where
                visits += len(aggregator.scorecards_of(where))
                streamed += (where / kpi.STREAM_FILE).is_file()
    setup.archived = held
    whole = passed and ((closed and accepted) or setup.rehearsal) and setup.s35_run is not None \
        and (setup.s36_run is not None or setup.rehearsal) and set(held) == {"test", "continuous"}
    grader.check(name, "run", whole,
                 f"the Sprint 4.3 driver graded {s43_run.name} as {grade.get('judgment')}, {grade.get('cases_passed')} of "
                 f"{grade.get('cases')} cases and {grade.get('checks_passed')} of {grade.get('checks')} checks, with its "
                 f"hardware gate {str(grade.get('hardware_gate')).split(':')[0]}"
                 + ("" if summary is None else "; its gate ended ACCEPTED on this DGX Spark" if accepted
                    else "; its gate did not end ACCEPTED on this DGX Spark")
                 + f"; it ran on the engine of {run_name(manifest.get('s36_run'))} and the artifact of "
                 f"{run_name(manifest.get('s35_run'))}, and it archived the deployments {', '.join(sorted(held))} with "
                 f"{visits} scorecards of a visit"
                 + (": they ran before the stream existed, and this gate replays them" if not streamed else
                    f", {streamed} of them beside an aggregator: this gate replays them")
                 + ("; rehearsal: a rehearsed run stands in for an accepted one" if setup.rehearsal and not closed else "")
                 if whole else f"{out} holds no Sprint 4.3 run that is graded pass with a closed gate, or it names no run "
                               "behind it, or it does not hold its two deployments with their manifests")
    if not whole:
        return {}
    try:
        setup.profile = read_json(setup.profile_path)
        _, setup.scenarios, setup.bounds, _ = dep.of_profile(setup.profile)
        setup.settings = kpi.settings_of(setup.profile)
        problem = None
    except (DeploymentError, KpiError, OSError, ValueError, KeyError) as error:
        problem = f"{type(error).__name__}: {error}"
    settings, bounds, expect = setup.settings or {}, setup.bounds or {}, config["expect"]
    after = setup.loops - bounds.get("warmup_loops", 0)
    enough = after >= expect["min_loops_after_warmup"] and setup.loops - 1 >= expect["min_wraps"]
    listed = (setup.scenarios or {}).get("list", [])
    unknown = [item for item in config["impact"]["scenarios"] if item not in [entry["name"] for entry in listed]]
    right = problem is None and settings.get("aggregator") is True and settings.get("cadence_hz") == expect["cadence_hz"] \
        and enough and not unknown
    grader.check(name, "profile", right,
                 f"{setup.profile_path.name} declares the feed of a deployment ({settings.get('status')}): the aggregator "
                 f"runs beside every deployment, appends a record every {1.0 / settings['cadence_hz']:g} s, which is the "
                 f"aggregation window of the page, holds a value of a finished visit for {settings['feed_max_age_s']:g} s "
                 f"at most, calls a sampler that delivered stopped after {settings['stale_timeout_s']:g} s, and joins the "
                 f"counts that need the truth of the entries for {settings['evaluator_view']}; a deployment declares "
                 f"{bounds['transition_max_ms'] / 1000.0:g} s for a transition and {bounds['visit_max_s']:g} s for a visit "
                 f"({bounds['status']}); the list holds {len(listed)} scenarios, and the continuous deployment of this "
                 f"gate runs {setup.loops} loops, {after} after the warm-up" if right else
                 problem or f"the profile turns the aggregator off, declares another cadence than {expect['cadence_hz']} "
                            f"Hz, names no scenario {', '.join(unknown) or 'of the impact case'}, or the continuous "
                            f"deployment has fewer than {expect['min_loops_after_warmup']} loops after its warm-up")
    return {"s43_run": str(s43_run), "s36_run": manifest.get("s36_run"), "s35_run": manifest.get("s35_run"),
            "archived": {key: str(path) for key, path in held.items()}, "archived_visits": visits,
            "archived_streams": streamed,
            "settings": setup.settings, "loops": setup.loops}


def verdicts_check(setup, grader, case, name, status):
    """Every counted visit of a deployment functions, on all five checks, with kpi from the live stream."""
    bundle = setup.bundles[name]
    manifest, visits = bundle.manifest, bundle.ended()
    failed = [item for item in visits if item["verdict"] != "functions"]
    exact = all([check["state"] for check in item["checks"]] == ["passed"] * len(dep.CHECKS) for item in visits)
    live = [item for item in visits
            if "written by the aggregator while the deployment runs" in str(item["checks"][-1]["detail"])]
    whole = not failed and exact and status == 0 and manifest["exit_status"] == 0 and len(live) == len(visits) \
        and bool(visits) and not bundle.problems
    return whole, failed, live, visits


def run_test(setup, grader):
    name = "test"
    status = setup.deploy(name, ["--operation", "test"])
    bundle = setup.bundles.get(name)
    if bundle is None or bundle.manifest is None:
        grader.check(name, "pass", False, f"the runner ended with status {status} and left no deployment: see the lines "
                                          f"of its preparation above ({setup.out / name / run_demo.PREPARE_FILE})")
        return {}
    whole, failed, live, visits = verdicts_check(setup, grader, name, name, status)
    order, names = [item["scenario"] for item in bundle.visits], setup.names()
    once = order == names and bundle.manifest["ended"] == "test"
    grader.check(name, "pass", whole and once,
                 f"python scripts/run_demo.py --operation test launched {len(order)} visits beside the aggregator, every "
                 f"scenario of the list exactly once and in list order, and ended with status 0: each of {len(visits)} "
                 f"scenarios passed the checks {', '.join(dep.CHECKS)}, and the check kpi of each compared its scorecard "
                 f"with a record that the aggregator wrote into {kpi.STREAM_FILE} while the deployment ran"
                 if whole and once else
                 f"{len(failed)} scenario(s) do not function, first {failed[0]['scenario']} at {failed[0]['first_failed']}: "
                 f"{str(failed[0]['detail'])[:500]}" if failed else
                 f"the runner ended with status {status}, the pass launched {', '.join(order) or 'nothing'}, or the check "
                 f"kpi of {len(visits) - len(live)} visit(s) was not made on the live stream")
    stream = setup.streams.get(name)
    if stream is None:
        grader.check(name, "stream", False, f"the pass left no {kpi.STREAM_FILE}: see {kpi.LOG_FILE} of the deployment")
        return {"status": status}
    ended, records = stream.ended or {}, stream.records
    mine = [(row["scenario"], row["verdict"]) for row in ended.get("verdicts") or []]
    theirs = [(row["scenario"], row["verdict"]) for row in bundle.manifest["scenarios"]]
    first = min((item["seq"] for item in stream.judged.values() if item["counted"]), default=len(records))
    early = [record for record in records[:first]
             if record["phase"] != "starting" or record["radio"]["value"] is not None or not record["radio"]["reason"]]
    phases = [record["phase"] for record in records]
    right = not stream.problems and {record["source"] for record in records} == {"live"} and mine == theirs \
        and phases.count("ended") == 1 and phases[-1] == "ended" and ended.get("reason") == "manifest" and not early \
        and first > 0 and {record["operation"] for record in records} == {"test"}
    grader.check(name, "stream", right,
                 f"{kpi.STREAM_FILE} of the pass holds {len(records)} records of the schema {kpi.SCHEMA}, numbered without "
                 f"a gap, each with its operation, its loop, its scenario with its position, its visit and its phase. "
                 f"The {first} record(s) before the first visit ended are of the phase starting, and their radio values "
                 f"are null with that reason. The last record is the only one of the phase ended: it holds the verdict "
                 f"of every scenario, {', '.join(f'{scenario} {verdict}' for scenario, verdict in mine)}, as the manifest "
                 "of the deployment does, and a reader waits for nothing behind it" if right else
                 "; ".join(stream.problems[:3]) or
                 f"the stream of the pass does not end with one record of the phase ended that holds the verdicts of the "
                 f"manifest, or {len(early)} record(s) before the first verdict are not of the phase starting with null "
                 "radio values")
    entries, problems = aggregator.parity(bundle.directory, stream)
    grader.check(name, "parity", not problems and len(entries) == len(visits) and bool(entries),
                 f"for each of {len(entries)} visits the live stream holds every integer count of its scorecard, "
                 f"{min(item['names'] for item in entries)} to {max(item['names'] for item in entries)} names per visit, "
                 "and the counts since the start are the sum of the scorecards" if not problems and entries else
                 "; ".join(problems[:3]) or "the stream holds no visit of the pass")
    return {"status": status, "records": len(records), "first_verdict_seq": first, "feed": feed_facts(stream),
            "verdicts": ended.get("verdicts"), "cost": ended.get("cost")}


def run_continuous(setup, grader):
    name, expect = "continuous", setup.config["expect"]
    status = setup.deploy(name, ["--loops", str(setup.loops)])
    bundle = setup.bundles.get(name)
    if bundle is None or bundle.manifest is None:
        grader.check(name, "loops", False, f"the runner ended with status {status} and left no manifest of a deployment")
        return {}
    whole, failed, live, visits = verdicts_check(setup, grader, name, name, status)
    manifest, names = bundle.manifest, setup.names()
    loops = manifest["loops"]
    after = loops["complete"] - loops["warmup"]
    order = [item["scenario"] for item in bundle.visits]
    looped = order == names * loops["complete"] and after >= expect["min_loops_after_warmup"] \
        and loops["wraps"] >= expect["min_wraps"] and manifest["operation"] == "continuous"
    grader.check(name, "loops", whole and looped,
                 f"python scripts/run_demo.py --loops {setup.loops} ran {len(order)} visits beside the aggregator: every "
                 f"scenario in list order in each of {loops['complete']} loops, {after} after the warm-up, with "
                 f"{loops['wraps']} wrap(s) from the last scenario to the first. Every visit functions on the checks "
                 f"{', '.join(dep.CHECKS)}, kpi from a record of the live stream, and the runner ended with status 0"
                 if whole and looped else
                 f"{len(failed)} visit(s) do not function, first {failed[0]['visit']} at {failed[0]['first_failed']}: "
                 f"{str(failed[0]['detail'])[:500]}" if failed else
                 f"the deployment ran {loops['complete']} loops with {loops['wraps']} wrap(s) and ended with status "
                 f"{status}, or the check kpi of {len(visits) - len(live)} visit(s) was not made on the live stream")
    stream = setup.streams.get(name)
    if stream is None:
        grader.check(name, "feed", False, f"the deployment left no {kpi.STREAM_FILE}: see {kpi.LOG_FILE}")
        return {"status": status}
    # ---- The feed: nothing stale, and the largest figures beside their bounds.
    facts = feed_facts(stream)
    wrong = stream.problems[:2] + feed_problems(facts)
    grader.check(name, "feed", not wrong,
                 f"no record of the feed is stale: {facts['records']} records over {len(visits)} visits, 0 faults. The "
                 f"oldest value that a record held from a finished visit was {seconds(facts['largest_age_s'])} old, "
                 f"against {facts['feed_max_age_s']:g} s declared; the longest transition, from the end of one schedule "
                 f"to the start of the next as the feed saw them, took {seconds(facts['largest_transition_s'])}, against "
                 f"{facts['transition_max_s']:g} s; the longest visit {seconds(facts['largest_visit_s'])}, against "
                 f"{facts['visit_max_s']:g} s; a sampler that delivered never stopped for {facts['stale_timeout_s']:g} s"
                 if not wrong else "; ".join(wrong[:3]))
    # ---- In continuous the feed always shows measurements.
    found = measurements(stream, loops["warmup"])
    samples = sampled(stream)
    silent = [] if setup.rehearsal else [f"{key}: {samples[key]['first_reason']}" for key in SAMPLERS_ON_HARDWARE
                                         if not samples[key]["records"]]
    in_time = found["complete_from_seq"] is not None and found["end_of_warmup_seq"] is not None \
        and found["complete_from_seq"] <= found["end_of_warmup_seq"]
    shows = in_time and not found["lacking"] and found["radio_from_seq"] == found["first_verdict_seq"] \
        and found["wraps_behind"] >= expect["min_wraps"] and not silent
    grader.check(name, "measurements", shows,
                 "from the end of the first visit on every record holds a radio value, and from record "
                 f"{found['complete_from_seq']} on, inside the warm-up loop, every one of {found['records_behind']} records "
                 f"holds a measured value with its sample count for the radio and for every sensing branch of the list ("
                 + "; ".join(f"{place} since {item['first_visit']}" for place, item in found["by_group"].items())
                 + f"), through every transition and through {found['wraps_behind']} wrap(s). A value is that of the "
                 "newest visit that produced it and names that visit and its age. Host samples are in every record: "
                 + ", ".join(f"{key} in {samples[key]['records']} of {samples[key]['of']}" for key in samples)
                 if shows else
                 f"{len(found['lacking'])} record(s) behind record {found['complete_from_seq']} lack a radio or a sensing "
                 f"value, first record {(found['lacking'] or [None])[0]}; or the feed is complete only from record "
                 f"{found['complete_from_seq']}, behind the warm-up loop that ends at record {found['end_of_warmup_seq']}; "
                 f"or a sampler of this host never delivered: {'; '.join(silent) or 'none'}")
    if setup.rehearsal:
        grader.note(name, "rehearsal: this host has no GPU and no MPS daemon, so their samplers are null with a reason "
                          "in every record and nothing is asked of them: "
                          + "; ".join(f"{key}: {samples[key]['first_reason']}" for key in ("gpu", "mps")
                                      if samples[key]["first_reason"]))
    # ---- The counts: per visit, per loop, since the start, and no visit twice.
    entries, problems = aggregator.parity(bundle.directory, stream)
    wrong, sums = sums_problems(bundle.directory, stream)
    grader.check(name, "counts", not problems and not wrong and len(entries) == len(visits),
                 f"the stream counts what the scorecards count: for each of {len(entries)} visits every integer of its "
                 f"scorecard, {min(item['names'] for item in entries)} to {max(item['names'] for item in entries)} names; "
                 f"per loop the sum of the scorecards of its visits, {sums['loops']} loops; since the start the sum of "
                 f"all {sums['visits']} scorecards, {sums['names']} names and {sums['labeled_names']} more in the "
                 f"evaluator view, {sums['offered_releases']} offered releases among them. Every visit has one record "
                 "with its counts and one with its verdict: none is counted twice" if not problems and not wrong and entries
                 else "; ".join((problems + wrong)[:3]) or "the stream holds no visit of the deployment")
    # ---- What a record shows of a stream that the scenario in effect does not produce, and the live file.
    shown = kinds(stream, bundle.start)
    lines, unread = live_lines(bundle, stream)
    faults = [item for item in lines if item["scenario"] in ("consumer_exit", "consumer_restart")]
    grader.check(name, "kinds", not shown["wrong"] and not unread and shown["off_held"] > 0 and bool(lines),
                 f"a record names the kind of each value. In {shown['off_records']} record(s) the scenario in effect does "
                 f"not produce a sensing branch: the value is marked off, and in {shown['off_held']} of them it shows the "
                 "newest visit that produced it with its scenario ("
                 + "; ".join(f"{scenario} shows {', '.join(found)}" for scenario, found in shown["off_from"].items())
                 + f"). The stream read every line of the live file of each of {len(lines)} visits as it was appended, "
                 f"{sum(item['lines'] for item in lines)} decisions"
                 + (f"; the sensor of the {len(faults)} fault visits was ended while the receiver ran, and the "
                    f"{min(item['lines'] for item in faults)} to {max(item['lines'] for item in faults)} decisions it had "
                    "published are in the stream and in no decision file" if faults else "")
                 if not shown["wrong"] and not unread and shown["off_held"] and lines else
                 "; ".join((shown["wrong"] + unread)[:3]) or "no record shows a value that is marked off, or no visit "
                                                             "wrote a live file")
    return {"status": status, "loops": loops["complete"], "wraps": loops["wraps"], "visits": len(visits),
            "feed": facts, "measurements": found, "samplers": samples, "sums": sums,
            "kinds": {key: shown[key] for key in ("off_records", "off_held", "off_from")}, "live_files": lines,
            "cost": (stream.ended or {}).get("cost")}


def run_replay(setup, grader):
    name = "replay"
    out = setup.out / "replay"
    out.mkdir(exist_ok=True)
    targets = [(key, setup.bundles[key].directory, setup.streams.get(key)) for key in ("test", "continuous")
               if key in setup.bundles]
    # A deployment of the Sprint 4.3 run has no stream when it ran before the aggregator existed. One that was
    # run again behind this sprint has one, and it is compared like the streams of this gate.
    targets += [(f"s43-{key}", path, kpi.open_stream(path / kpi.STREAM_FILE) if (path / kpi.STREAM_FILE).is_file()
                 else None) for key, path in sorted(setup.archived.items())]
    without = [key for key, _, live in targets if live is None]
    before = {key: listing(path) for key, path, _ in targets}
    made, wrong = {}, []
    for key, path, _ in targets:
        target = out / f"{key}.jsonl"
        began = time.monotonic()
        done = telemetry("--run-dir", path, "--replay", "--output", target)
        took = time.monotonic() - began
        (out / f"{key}.log").write_text(done.stdout + done.stderr, encoding="ascii", errors="replace")
        if done.returncode != 0 or not target.is_file():
            wrong.append(f"{key}: the replay ended with status {done.returncode}: {done.stderr.strip()[-300:]}")
            continue
        stream = kpi.open_stream(target)
        checked = telemetry("--run-dir", path, "--verify", "--stream", target)
        (out / f"{key}-verify.txt").write_text(checked.stdout + checked.stderr, encoding="ascii", errors="replace")
        made[key] = {"stream": stream, "seconds": took, "verify": checked.returncode}
        if stream.problems or {record["source"] for record in stream.records} != {"replay"} \
                or (stream.ended or {}).get("reason") != "manifest":
            wrong.append(f"{key}: " + ("; ".join(stream.problems[:2]) or "the replayed stream does not end with the "
                                                                         "manifest of its deployment"))
        if checked.returncode != 0:
            wrong.append(f"{key}: python -m ocudu_cuda_isac.telemetry --verify ended with status {checked.returncode}: "
                         + " ".join(line for line in checked.stdout.splitlines() if line.startswith("Problem:"))[:300])
    setup.replayed = {key: item["stream"] for key, item in made.items()}
    grader.check(name, "streams", not wrong and len(made) == len(targets) and bool(targets),
                 f"python -m ocudu_cuda_isac.telemetry --replay derived the stream of each of {len(targets)} finished "
                 f"deployments without hardware, on its recorded times and into a file of its own: "
                 + "; ".join(f"{key} {len(item['stream'].records)} records in {item['seconds']:.1f} s"
                             for key, item in made.items())
                 + ". Each ends with the manifest of its deployment, and --verify compares each with the scorecards and "
                 "ends with status 0"
                 + ("" if not without else f". {', '.join(without)} ran before the stream existed: a replay is the only "
                                           "stream of them")
                 if not wrong and made else "; ".join(wrong[:3]) or "no deployment was replayed")
    # ---- Three counts of every visit that share no code.
    entries, problems = [], []
    for key, path, live in targets:
        if key not in setup.replayed:
            continue
        found, told = three_way(key, path, live, setup.replayed[key])
        entries += found
        problems += told
    mine = [item for item in entries if item["deployment"] in ("test", "continuous")]
    theirs = [item for item in entries if item["deployment"] not in ("test", "continuous")]
    live = [item for item in entries if item["live"] is not None]
    record = {"schema": PARITY_SCHEMA, "run_id": setup.out.name, "rehearsal": setup.rehearsal,
              "rule": "an entry is equal when every integer count of the scorecard of the visit is in the live stream "
                      "and in the replayed stream with the same value, and the two streams hold the same counts; a "
                      "deployment that ran before the stream existed has no live stream; a visit whose raw records the "
                      "declared retention removed is counted by no replay, and an entry that no reader could count "
                      "is null",
              "equal": not problems and bool(entries), "visits": len(entries), "of_this_gate": len(mine),
              "with_live_stream": len(live),
              "deployments": {key: {"directory": str(path), "live_stream": live is not None,
                                    "visits": sum(item["deployment"] == key for item in entries)}
                              for key, path, live in targets},
              "problems": problems[:50], "entries": entries}
    write_json(setup.out / PARITY_FILE, record)
    setup.parity = record
    expected = sum(len(aggregator.scorecards_of(path)) for _, path, _ in targets)
    whole = not problems and len(entries) == expected and bool(mine) and all(item["live"] is not None for item in mine)
    grader.check(name, "parity", whole,
                 f"{PARITY_FILE} has one entry per visit, {len(entries)}: for each of the {len(mine)} visits of this gate "
                 f"the live stream, the replayed stream and the scorecard hold the same integer counts, "
                 f"{min(item['scorecard'] for item in entries)} to {max(item['scorecard'] for item in entries)} names per "
                 f"visit, and for each of the {len(theirs)} visits of the Sprint 4.3 run the replayed stream and the "
                 "scorecard do"
                 + ("" if not any(item["live"] is not None for item in theirs) else
                    f", as the live stream of {sum(item['live'] is not None for item in theirs)} of them does")
                 + ". The stream, the scorecard and the second reduction are three counts that share no code"
                 if whole else
                 "; ".join(problems[:3]) or "no visit was compared")
    # ---- A replay reads: nothing of a deployment was added, removed or written.
    changed = [key for key, path, _ in targets if listing(path) != before[key]]
    extra = {}
    for key in ("test", "continuous"):
        if key in setup.bundles and "test" in setup.archived:
            mine_top = {path.name for path in setup.bundles[key].directory.iterdir()}
            extra[key] = sorted(mine_top - {path.name for path in setup.archived[key].iterdir()})
    feed = {kpi.STREAM_FILE, kpi.LOG_FILE}
    own = all(set(found) <= feed and feed <= {path.name for path in setup.bundles[key].directory.iterdir()}
              for key, found in extra.items())
    grader.check(name, "read_only", not changed and own and bool(extra),
                 f"the {sum(len(found) for found in before.values())} files of the {len(targets)} deployments have the "
                 "names, sizes and modification times they had before the replays: a replay opens a deployment for "
                 "reading and writes the file it was told. A deployment of this gate holds the files of a deployment of "
                 f"Sprint 4.3 and two more at most: {kpi.STREAM_FILE}, the one file of the aggregator, and "
                 f"{kpi.LOG_FILE}, which the runner opens for what the aggregator prints" if not changed and own and extra
                 else
                 f"a file of {', '.join(changed) or 'no deployment'} was added, removed or written by a replay, or a "
                 f"deployment of this gate holds other files than one of Sprint 4.3: {json.dumps(extra, sort_keys=True)}")
    return {"deployments": {key: {"records": len(item["stream"].records), "seconds": item["seconds"],
                                  "feed": feed_facts(item["stream"])} for key, item in made.items()},
            "visits": len(entries), "of_this_gate": len(mine), "with_live_stream": len(live), "equal": record["equal"]}


def run_inventory(setup, grader):
    name, measured = "inventory", {}
    cpus = read_json(ROOT / setup.bounds["launch_config"])["cpus"]
    tools, phy = set(samplers.parse_cpus(cpus["tools"])), set(samplers.parse_cpus(cpus["receiver"]))
    online = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set()
    seen, wrong, placed, costs = {}, [], [], {}
    for key in ("test", "continuous"):
        bundle, stream = setup.bundles.get(key), setup.streams.get(key)
        if bundle is None or stream is None or stream.ended is None:
            wrong.append(f"{key}: the deployment holds no stream that ended")
            continue
        process = ((bundle.start["prepared"].get("kpi") or {}).get("process")) or {}
        cost = stream.ended.get("cost") or {}
        found = inventory_of(bundle)
        pid = process.get("pid")
        sampled_clients = sorted({client for record in stream.records
                                  for client in ((record["system"]["mps"]["value"] or {}).get("clients") or [])})
        seen[key] = dict(found, pid=pid, sampled_clients=sampled_clients)
        if pid is None or cost.get("pid") != pid:
            wrong.append(f"{key}: the stream was written by the process {cost.get('pid')} and the runner started {pid}")
        for label, pids in (("a client of the MPS daemon", found["clients"]), ("a compute process of the GPU",
                            found["compute"]), ("a process of a launch", found["launched"]),
                            ("a client in a list the aggregator sampled", sampled_clients)):
            if pid in pids:
                wrong.append(f"{key}: the aggregator {pid} is {label}")
        applied = set(cost.get("cpus") or [])
        costs[key] = cost
        if not applied or not applied <= tools or applied & phy or cost.get("cuda_visible_devices") != "" \
                or cost.get("maps_cuda") is not False:
            placed.append(f"{key}: the aggregator ran on the CPUs {sorted(applied)}, with CUDA_VISIBLE_DEVICES "
                          f"{cost.get('cuda_visible_devices')!r} and maps_cuda {cost.get('maps_cuda')}")
    readings = sum(item["readings"] for item in seen.values())
    grader.check(name, "process", not wrong and len(seen) == 2 and (readings > 0 or setup.rehearsal),
                 "the aggregator is neither an MPS client nor a GPU compute process: "
                 + "; ".join(f"in the deployment {key} it was the process {item['pid']}, which is in none of the "
                             f"{item['readings']} inventories of {item['visits']} launches, {len(item['clients'])} "
                             f"client(s) of the daemon and {len(item['compute'])} compute process(es) in all, in no client "
                             f"list that it sampled itself, and no process of a launch" for key, item in seen.items())
                 if not wrong and seen else "; ".join(wrong[:3]) or "no deployment holds the inventory of a launch")
    grader.check(name, "placement", not placed and len(costs) == 2,
                 f"the aggregator ran on the CPUs of the tools, {cpus['tools']}, of which this host gave it "
                 + " and ".join(f"{sorted(set(cost.get('cpus') or []))} in {key}" for key, cost in costs.items())
                 + f", and on none of the PHY CPU set {cpus['receiver']}; CUDA_VISIBLE_DEVICES was the empty string for "
                 "it, so no CUDA context can exist in it, and its last record says that it maps no CUDA library"
                 + ("" if len(online) >= 16 else f" (this host has {len(online)} CPUs online)")
                 if not placed and costs else "; ".join(placed[:2]) or "no stream archived the placement of its aggregator")
    priced = [cost for cost in costs.values() if type(cost.get("cpu_s")) in (int, float) and cost.get("wall_s")]
    grader.check(name, "cost", len(priced) == 2,
                 "the CPU cost of the aggregator is archived in the last record of each stream, recorded and not graded: "
                 + "; ".join(f"{key} {cost['cpu_s']:.2f} s of CPU in {cost['wall_s']:.1f} s, {100.0 * cost['cpu_share']:.2f} "
                             f"percent of one CPU, {cost['records']} records, a tick took {cost['tick_ms']['p50']:.2f} ms in "
                             f"the median and {cost['tick_ms']['max']:.2f} ms at most" for key, cost in costs.items())
                 if len(priced) == 2 else "a stream archived no CPU time of its aggregator")
    measured.update(processes=seen, cost=costs, cpus={"tools": cpus["tools"], "phy": cpus["receiver"]})
    return measured


def run_impact(setup, grader):
    name, plan = "impact", setup.config["impact"]
    if not plan["order"]:
        grader.check(name, "arms", True, "the configuration names no arm: no short pass was run, and nothing is compared")
        return {"arms": {}, "order": []}
    selected = [item for pair in (("--scenario", scenario) for scenario in plan["scenarios"]) for item in pair]
    runs, wrong = [], []
    for position, arm in enumerate(plan["order"]):
        key = f"impact/{position:02d}-{arm}"
        status = setup.deploy(key, ["--operation", "test", *selected, *ARMS[arm]])
        bundle = setup.bundles.get(key)
        if bundle is None or bundle.manifest is None or status != 0:
            wrong.append(f"{key}: the pass ended with status {status}")
            continue
        figures = {}
        for visit in bundle.ended():
            card = read_json(bundle.directory / visit["directory"] / dep.CARD_FILE)
            figures[visit["scenario"]] = figures_of(card, bundle.directory / visit["directory"])
            if visit["verdict"] != "functions":
                wrong.append(f"{key}: {visit['scenario']} fails at {visit['first_failed']}")
        prepared = bundle.start["prepared"]
        if bool((prepared.get("kpi") or {}).get("aggregator")) != (arm == "feed_on") \
                or bool(prepared.get("live_decisions")) != (arm != "live_off"):
            wrong.append(f"{key}: the deployment did not run as the arm {arm}")
        runs.append({"arm": arm, "position": position, "directory": key, "figures": figures})
    arms = {}
    for arm in ARMS:
        mine = [run for run in runs if run["arm"] == arm]
        arms[arm] = {"runs": [run["directory"] for run in mine],
                     "by_scenario": {scenario: [run["figures"].get(scenario) for run in mine]
                                     for scenario in plan["scenarios"]}}

    def medians(arm, scenario, group, field):
        return [found[group][field]["p50"] for found in arms[arm]["by_scenario"][scenario]
                if found is not None and found[group] is not None and found[group][field]["p50"] is not None]

    def said(values):
        return " and ".join(f"{value:.1f}" for value in values) or "none"

    compared = []

    def against(scenario, group, field, *pairs):
        """One arm against another in the mean, beside the most that two passes of one arm differ by.

        The median of two passes is no distribution. What the passes can say is whether two arms
        differ by more than one arm differs from itself, so the two figures are recorded side
        by side, and neither is graded. An arm that ran once has no spread.
        """
        values = {arm: medians(arm, scenario, group, field) for arm in ARMS}
        spreads = [max(found) - min(found) for found in values.values() if len(found) > 1]
        parts = []
        for first, second in pairs:
            if not values[first] or not values[second]:
                parts.append(f"{first} against {second} without a figure")
                continue
            compared.append({"scenario": scenario, "figure": f"{group}.{field}.p50", "unit": "us", "arms": [first, second],
                             "difference": sum(values[first]) / len(values[first])
                             - sum(values[second]) / len(values[second]),
                             "spread": max(spreads) if spreads else None})
            parts.append(f"{first} against {second} {compared[-1]['difference']:+.1f} in the mean")
        return ", ".join(parts) + ", and " + (f"two passes of one arm differ by up to {max(spreads):.1f}" if spreads else
                                              "no arm ran twice, so no two passes of one arm are compared")

    grader.check(name, "arms", not wrong and len(runs) == len(plan["order"]),
                 f"{len(runs)} short passes of {', '.join(plan['scenarios'])} ran in one session in the order "
                 f"{', '.join(plan['order'])}, each from the specification of the deployment and each scenario of each "
                 "functions: feed_on runs the aggregator and the live file, feed_off the live file without the "
                 "aggregator, and live_off neither, which is the specification that Sprint 4.1 accepted. With the "
                 "aggregator off the check kpi derives the counts of the stream in the runner, as a replay does"
                 if not wrong and runs else "; ".join(wrong[:3]) or "no short pass ran")
    lines = []
    for scenario in plan["scenarios"]:
        lines.append(f"{scenario}: PUSCH service, median in us, aggregator on "
                     f"{said(medians('feed_on', scenario, 'radio', 'service_us'))}, off "
                     f"{said(medians('feed_off', scenario, 'radio', 'service_us'))}, and without the live file "
                     f"{said(medians('live_off', scenario, 'radio', 'service_us'))}; "
                     f"{against(scenario, 'radio', 'service_us', ('feed_on', 'feed_off'))}")
        if medians("feed_off", scenario, "sensing", "boundary_us") or medians("live_off", scenario, "sensing", "boundary_us"):
            lines.append(f"{scenario}: cuSense boundary, median in us, with the live file "
                         f"{said(medians('feed_off', scenario, 'sensing', 'boundary_us'))} and without it "
                         f"{said(medians('live_off', scenario, 'sensing', 'boundary_us'))}; beside the aggregator "
                         f"{said(medians('feed_on', scenario, 'sensing', 'boundary_us'))}; "
                         f"{against(scenario, 'sensing', 'boundary_us', ('feed_off', 'live_off'), ('feed_on', 'feed_off'))}")
            rings = {arm: [found["ring"] for found in arms[arm]["by_scenario"][scenario]
                           if found is not None and found["ring"] is not None] for arm in ARMS}
            def counted(arm, key):
                return " and ".join(str(ring[key]) for ring in rings[arm] if ring[key] is not None) or "none"

            lines.append(f"{scenario}: the ring of the estimates, with the live file and without it: deepest "
                         f"{counted('feed_off', 'max_depth')} against {counted('live_off', 'max_depth')} records, "
                         f"dropped for lack of a free record {counted('feed_off', 'dropped')} against "
                         f"{counted('live_off', 'dropped')}, reclaimed {counted('feed_off', 'reclaimed')} against "
                         f"{counted('live_off', 'reclaimed')}")
    if runs:
        grader.note(name, f"recorded and not graded, {len(runs) // len(ARMS)} pass(es) per arm, in us and in records: "
                          + ". ".join(lines) + ". A decision line carries "
                          "no time at which the records of its window were released, so the hold of the records after a "
                          "decision is read where the ring counts it: the deepest it got, what it dropped and what it "
                          "reclaimed. Two passes of one arm bound what a session moves by itself: a difference between "
                          "two arms that is no larger is not resolved by these passes")
    return {"order": plan["order"], "scenarios": plan["scenarios"], "arms": arms, "runs": runs, "comparisons": compared}


def run_records(setup, grader, measured):
    name = "records"
    streams = {}
    for key in ("test", "continuous"):
        bundle, stream = setup.bundles.get(key), setup.streams.get(key)
        if bundle is None or stream is None:
            continue
        streams[key] = {"directory": key, "stream": f"{key}/{kpi.STREAM_FILE}", "sha256": digest(stream.path),
                        "records": len(stream.records), "run_id": bundle.start["run_id"],
                        "operation": bundle.start["operation"], "exit_status": setup.statuses.get(key),
                        "visits": (stream.ended or {}).get("visits"), "verdicts": (stream.ended or {}).get("verdicts"),
                        "feed": feed_facts(stream), "cost": (stream.ended or {}).get("cost"),
                        "replayed": None if key not in setup.replayed else f"replay/{key}.jsonl"}
    parity = setup.parity or {}
    record = {
        "schema": RECORD_SCHEMA, "run_id": setup.out.name, "rehearsal": setup.rehearsal, "graded": False,
        "grading": "the stream is derived, and no latency and no detection rate is graded from it. The gate grades that "
                   "the stream counts what the scorecard counts, visit by visit, and that the feed of a deployment has "
                   "no fault. The settings of the feed and the bounds of a deployment carry their status",
        "control": measured.get("control"), "profile": {"path": str(setup.profile_path), "sha256": digest(setup.profile_path)},
        "settings": setup.settings, "record_schema": kpi.SCHEMA, "faults": dict(kpi.FAULTS), "kinds": list(kpi.KINDS),
        "phases": list(kpi.PHASES), "streams": streams,
        "continuous": {key: (measured.get("continuous") or {}).get(key)
                       for key in ("loops", "wraps", "visits", "feed", "measurements", "samplers", "sums", "kinds")},
        "parity": {"file": PARITY_FILE, "equal": parity.get("equal"), "visits": parity.get("visits"),
                   "of_this_gate": parity.get("of_this_gate"), "with_live_stream": parity.get("with_live_stream"),
                   "deployments": parity.get("deployments")},
        "replay": measured.get("replay"), "inventory": measured.get("inventory"), "impact": measured.get("impact"),
        "not_built": {}, "open": list(OPEN), "closes_ticket": True,
        "load": {"scripted": True, "core_network": "none: no UE, no 5GC and no PRACH procedure is attached"}}
    write_json(setup.out / RECORD_FILE, record)
    whole = set(streams) == {"test", "continuous"} and parity.get("equal") is True and (setup.out / PARITY_FILE).is_file()
    grader.check(name, "record", whole,
                 f"{RECORD_FILE} holds the feed of both deployments with its faults and its largest figures beside their "
                 f"bounds, the inventory and the CPU cost of the aggregator and the arms of the impact case, and names "
                 f"the streams: " + ", ".join(f"{item['stream']} ({item['records']} records)" for item in streams.values())
                 + f"; {PARITY_FILE} holds the three counts of {parity.get('visits')} visits. Open: " + "; ".join(OPEN)
                 if whole else f"{RECORD_FILE} lacks the stream of a deployment, or {PARITY_FILE} is not equal")
    return {"streams": sorted(streams), "open": list(OPEN)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory for the run")
    parser.add_argument("--s43-run", required=True, type=Path, help="run directory of the accepted Sprint 4.3 gate")
    parser.add_argument("--loops", type=int, help="loops of the continuous deployment (default: the configuration)")
    parser.add_argument("--adapter-build", type=Path, help="adapter build against the patched receiver")
    parser.add_argument("--core-build", type=Path, help="build of the sensing core")
    parser.add_argument("--rehearsal", action="store_true",
                        help="development host: doubles of the launcher and the host twin of the core; the hardware "
                             "gate stays open")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.exit(2, f"kpi_stream: {args.output_dir} already exists. Evidence is never overwritten.\n")
    try:
        config = load_config(args.config)
        nested = args.s43_run / config["control"]["advisor_demo"]
        if not (args.s43_run / "grade.json").is_file() and not (nested / "grade.json").is_file():
            raise ConfigError(f"{args.s43_run} holds no grade of the Sprint 4.3 driver: name the run directory of "
                              "'make accept-s4.3'")
        if args.loops is not None and args.loops < 2:
            raise ConfigError("--loops names the warm-up loop and one loop after it at least")
        run_demo.readers()
    except (ConfigError, DeploymentError) as error:
        parser.exit(2, f"kpi_stream: {error}\n")
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    setup = Setup(config, out, args)
    grader, measured = Grade(), {}

    def guarded(case, action, default=None):
        before = len(grader.results)
        try:
            return action()
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
            return default
        finally:
            if len(grader.results) == before:
                grader.check(case, "driver", False, "the case produced no check")

    def passed(case):
        return any(item["case"] == case for item in grader.results) \
            and all(item["passed"] for item in grader.results if item["case"] == case)

    def blocked(cases, reason):
        for case in cases:
            grader.check(case, "control", False, reason)

    measured["control"] = guarded("control", lambda: run_control(setup, grader), {})
    if not passed("control"):
        blocked(CASES[1:], "the Sprint 4.3 run, the runs behind it or the profile do not hold what this case builds on")
    else:
        measured["test"] = guarded("test", lambda: run_test(setup, grader), {})
        if not passed("test"):
            # The pass comes first: a list of which one scenario does not function is not looped.
            blocked(CASES[2:], "the pass in the operation test did not show every scenario to function beside the "
                               "aggregator: the continuous deployment is not started")
        else:
            measured["continuous"] = guarded("continuous", lambda: run_continuous(setup, grader), {})
            if "continuous" not in setup.bundles or setup.bundles["continuous"].manifest is None \
                    or "continuous" not in setup.streams:
                blocked(CASES[3:], "the continuous deployment left no manifest or no stream: nothing is compared")
            else:
                measured["replay"] = guarded("replay", lambda: run_replay(setup, grader), {})
                measured["inventory"] = guarded("inventory", lambda: run_inventory(setup, grader), {})
                measured["impact"] = guarded("impact", lambda: run_impact(setup, grader), {})
                measured["records"] = guarded("records", lambda: run_records(setup, grader, measured), {})

    failed = [item for item in grader.results if not item["passed"]]
    passed_cases = [case for case in CASES if passed(case)]
    whole = not failed and len(passed_cases) == len(CASES)
    gate = "closed" if whole and not args.rehearsal else \
        "open: a rehearsal runs no receiver, no kernel on a device and no MPS daemon" if args.rehearsal else "open"
    grade = {"schema": GRADE_SCHEMA, "selector": "kpi_stream", "run_id": out.name, "cases": len(CASES),
             "cases_passed": len(passed_cases), "cases_failed": len(CASES) - len(passed_cases),
             "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
             "judgment": "pass" if whole else "fail", "hardware_gate": gate, "rehearsal": args.rehearsal,
             "reason": "every check of every case passed" if not failed else
                       f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
             "s43_run": args.s43_run.resolve().name, "operations": [key for key in setup.statuses if "/" not in key],
             "exit_statuses": setup.statuses, "loops": setup.loops,
             "feed_status": None if setup.settings is None else setup.settings["status"],
             "graded_latency": "none: the stream is derived, and no latency and no detection rate is graded from it",
             "not_built": {}, "open": list(OPEN), "results": grader.results}
    write_json(out / "grade.json", grade)
    write_json(out / "comparison.json", measured)
    (out / "grade.txt").write_text("\n".join(grader.lines) + "\n", encoding="ascii")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/kpi_stream/v1", "run_id": out.name, "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": shlex.join([sys.executable, *sys.argv]), "config": config, "config_sha256": digest(args.config),
        "s43_run": str(args.s43_run.resolve()), "s43_driver_output": None if setup.s43_out is None else str(setup.s43_out),
        "s36_run": None if setup.s36_run is None else str(setup.s36_run),
        "s35_run": None if setup.s35_run is None else str(setup.s35_run), "rehearsal": args.rehearsal,
        "host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
        "driver_sha256": digest(__file__), "runner_sha256": digest(ROOT / "scripts/run_demo.py"),
        "stream_sha256": {path.name: digest(path) for path in sorted((ROOT / "src/ocudu_cuda_isac/telemetry").glob("*.py"))},
        "profile_sha256": digest(setup.profile_path) if setup.profile_path.is_file() else None,
        "deployments": {key: str(bundle.directory.relative_to(out)) for key, bundle in setup.bundles.items()},
        "axes": {"split": "staged_harness", "receiver_stage": "o3_native_estimate, with o2_pilot_ls beside it",
                 "ue_realization": "replayed channel, no UE", "host_stack": "DeepSig-OCUDU", "placement": "one_spark",
                 "gpu_sharing": "mps_default, with time_slicing as a labeled control", "runtime": "native",
                 "memory_path": "pinned_host_ring", "model": "cusense_cnn", "operation": "test, then continuous"},
        "files": [name for name in (RECORD_FILE, PARITY_FILE, "grade.json", "grade.txt", "comparison.json")
                  if (out / name).is_file()]})
    print(f"kpi_stream: {grade['cases_passed']} of {grade['cases']} cases, {grade['checks_passed']} of "
          f"{grade['checks']} checks, judgment {grade['judgment']}, hardware gate {gate.split(':')[0]} "
          f"({out / 'grade.json'})")
    return 0 if whole else 1


if __name__ == "__main__":
    sys.exit(main())
