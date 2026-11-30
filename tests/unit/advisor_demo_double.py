#!/usr/bin/env python3
"""Doubles for Sprint 4.3 (selector advisor_demo), on a host without an OCUDU build, a GPU or MPS.

Two things stand in here, for two gates.

For the unit gate (tests/unit/test_advisor_demo.py), which needs the standard library only:

  Clock        a monotonic clock that the test moves
  Bench        the object a deployment asks for its work, in place of the one of
               scripts/run_demo.py. A visit takes a fixed time on the clock of the test, and its
               outcome is what the test planned for it: it functions, one of its checks fails,
               it asks the deployment to stop, or it is interrupted. With records=True a visit
               writes what a paced launch writes, in the formats the tools write (releases,
               radio records with their decoded blocks, decisions, a kept record archive), and
               reduces it with the scorecard of Sprint 4.2, so that a replay, a second
               reduction and a removal have real files to read.
  showing()    the synthetic bundle of the card: ten target-present and ten target-absent
               episodes with one window each and one hundred radio jobs, with the limiting
               outcomes as arguments

For the rehearsal of the driver (tests/unit/test_advisor_demo_driver.py):

  launch()     the launcher double of Sprint 4.1 (tests/unit/mps_pacing_double.py) for one
               visit, on a clock that moves by STEP_NS from visit to visit, so that every
               transition has a known answer; then the decisions of the visit on the clock of
               its receiver, by the model of tests/unit/demo_scorecard_double.py; then the live
               file that sense_host --live writes, which the double of the sensor does not
  Mps          the MPS double of Sprint 4.1

ADVISOR_DEMO_FAULT names one fault to inject into a visit, so that each check of a verdict can
be shown to fail: "<scenario>:<fault>", with the fault one of

    no-client       the sensor is no client of the MPS server: the label is refused
    receiver-exit   the receiver ends with status 3
    no-decisions    the sensor leaves no decision file
    other-bytes     one decoded block has other bytes than the original, and the receiver calls it decoded
    extra-release   the receiver's account holds a release that the plan does not offer
    late-start      the clock of the visit starts 60 s late: its transition passes the bound
    signal          SIGINT reaches the runner once while the visit is in flight
    signal-twice    SIGINT reaches the runner a second time behind the first

It is not a test module: discovery skips it.
"""

import hashlib
import json
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import demo  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402

MODEL = {"entry": "cusense_cnn", "artifact_sha256": "ab" * 32}
STEP_NS = 20_000_000_000
OFF = {"cusense_like": "off", "delay_doppler": "off"}
BOTH = {"cusense_like": "native", "delay_doppler": "reference"}


# ---------------------------------------------------------------- lists, bounds and gates for a test
def scenario(name, arm, role, sharing="mps_default", fault="none", runtime=None, replays=None, controls=(),
             group="validation", pairs=1):
    """One scenario entry with the streams its arm produces."""
    runtime = dict(runtime or OFF)
    axes = {"gpu_sharing": sharing, "sensor_release": "immediate", "fault": fault, "runtime": runtime,
            "input_stage": {"cusense_like": "off" if runtime["cusense_like"] == "off" else "o3_executed",
                            "delay_doppler": "off" if runtime["delay_doppler"] == "off" else "o2_pilot_ls"}}
    produces = dep.arm_streams(arm, axes)
    return {"name": name, "arm": arm, "role": role, "axes": axes, "episodes": {"group": group, "pairs": pairs},
            "streams": {"produces": produces, "off": [stream for stream in dep.STREAMS if stream not in produces]},
            "replays": replays, "controls": list(controls)}


def three(status="proposed", group="validation"):
    """A list of three scenarios: two controls and the graded one that names them."""
    return {"schema": dep.SCENARIOS_SCHEMA, "status": status, "list": [
        scenario("dsp_only", "dsp_only", "control", group=group),
        scenario("capture_only", "capture_only", "control", group=group),
        scenario("concurrent", "concurrent", "graded", runtime=BOTH, controls=("dsp_only", "capture_only"), group=group)]}


def bounds(status="proposed", **changes):
    made = {"schema": dep.BOUNDS_SCHEMA, "status": status, "warmup_loops": 1, "graded_loops": 3, "graded_span_min_s": 60,
            "transition_max_ms": 30000, "visit_max_s": 120, "max_consecutive_failed_visits": 3,
            "retention": {"raw_loops": 8, "removes": ["decoded_blocks", "record_archives"]}, "live_decisions": True,
            "launch_config": "configs/integration/mps_pacing.json", "levels_config": "configs/integration/demo_scorecard.json"}
    made.update(changes)
    return made


def gates(status="calibrated", **changes):
    made = {"schema": dep.GATES_SCHEMA, "status": status, "branch": "cusense_like", "scope": "episodes",
            "present_episodes": 10, "absent_episodes": 10, "min_timely_positives": 8, "max_false_alerts": 2,
            "min_jobs_within_allowance": {"numerator": 99, "denominator": 100},
            "absent_missing": "inconclusive_if_unobserved_could_change_the_verdict",
            "band": "inconclusive_if_the_bounds_straddle_the_limit"}
    made.update(changes)
    return made


# ---------------------------------------------------------------- the clock and the bench of the unit gate
class Clock:
    """A monotonic clock in nanoseconds that only the test moves."""

    def __init__(self, start_ns=1_000_000_000_000):
        self.now = start_ns

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += int(round(seconds * 1e9))
        return self.now


def passed(not_built=True):
    """The checks of a visit that functions. The KPI check is not built in this sprint."""
    made = [dep.check_result("passed", name, f"the double passed the check {name}") for name in dep.CHECKS[:-1]]
    made.append(dep.check_result("not_built" if not_built else "passed", "kpi",
                                 "S4.4 builds the KPI stream: this check is reported as not built"))
    return made


def failing(check, detail="the double failed this check"):
    """The checks of a visit whose named check fails: those behind it are not run."""
    made, failed = [], False
    for name in dep.CHECKS:
        if name == check:
            made.append(dep.check_result("failed", name, detail))
            failed = True
        elif failed:
            made.append(dep.check_result("not_run", name, f"not run: the check {check} failed"))
        else:
            made.append(dep.check_result("passed", name, f"the double passed the check {name}"))
    return made


class Bench:
    """The work of a deployment, on the clock of a test.

    plan maps (loop, scenario) or a scenario name to what its visit does: "fail:<check>",
    "stop" (the visit ends, and it asks the deployment to stop), "interrupt" (the visit is
    interrupted in flight) or a callable that is given the ticket and returns a result. The
    launch of a visit takes visit_s on the clock, with its first release lead_s after its start
    and its last one lead_s before its end, and its reduction takes gap_s more: the next visit
    starts when it is done. deployment is set by the caller, so that a visit can ask for a stop.

    A continuous deployment that names no loops ends by a rule: a stop, an interrupt or its
    limit of failed visits. A case of such a rule must fail when the rule does not hold, and not
    loop: the double refuses a visit beyond most.
    """

    def __init__(self, clock, plan=None, visit_s=6.0, lead_s=2.0, gap_s=4.0, records=False, levels=None, showing=None,
                 most=200):
        self.clock, self.plan, self.records, self.levels = clock, dict(plan or {}), records, levels
        self.visit_s, self.lead_s, self.gap_s, self.showing, self.most = visit_s, lead_s, gap_s, showing, most
        self.deployment, self.tickets, self.closed, self.prepared = None, [], 0, 0

    def prepare(self, directory):
        self.prepared += 1
        return {"model": dict(MODEL), "double": True}

    def close(self):
        self.closed += 1
        return {"double": True, "mps": "no daemon was started"}

    def visit(self, ticket):
        if len(self.tickets) >= self.most:
            raise AssertionError(f"the deployment did not end: {len(self.tickets)} visits were launched, and the case "
                                 f"plans fewer than {self.most}")
        self.tickets.append({key: ticket[key] for key in ("loop", "position", "visit", "directory", "warmup",
                                                          "graded_loop", "operation", "of", "next")}
                            | {"scenario": ticket["scenario"]["name"]})
        name, loop = ticket["scenario"]["name"], ticket["loop"]
        action = self.plan.get((loop, name), self.plan.get(name))
        started = self.clock()
        first = self.clock.advance(self.lead_s)
        if action == "interrupt":
            raise dep.Interrupted("the test stopped the visit in flight")
        last = self.clock.advance(self.visit_s - 2 * self.lead_s)
        self.clock.advance(self.lead_s + self.gap_s)
        if action == "stop":
            self.deployment.request_stop("the test asked for a stop")
        if callable(action):
            return action(ticket)
        result = {"checks": passed(), "said": "the double ran", "card": None, "rows": None, "run_id": ticket["deployment"],
                  "artifact_sha256": None, "scorecard_sha256": None, "facts": {"double": True},
                  "figures": None, "phases": {"launch_s": self.visit_s, "reduce_s": self.gap_s, "recount_s": 0.0},
                  "times": {"t_first_ns": first, "t_last_ns": last, "basis": "release", "t_started_ns": started}}
        if isinstance(action, str) and action.startswith("fail:"):
            result["checks"] = failing(action.split(":", 1)[1])
        if self.records:
            made = write_visit(ticket, self.levels or levels(), first, self.showing)
            figures = dep.figures_of(made["card"])
            result.update(card=made["card"], rows=made["rows"], scorecard_sha256=dep.sha256_of(made["card"]),
                          artifact_sha256=made["card"]["identity"].get("artifact_sha256"), figures=figures,
                          said=dep.said_of(figures))
        return result


# ---------------------------------------------------------------- records of a visit, as the tools write them
def levels(status="proposed", allowance_us=500, deadline_us=5000, band=0.05):
    return {"schema": demo.LEVELS_SCHEMA, "status": status, "clock_map": "release_is_slot_end",
            "radio": {"allowance_us": allowance_us},
            "sensing": {"cusense_like": {"deadline_us": deadline_us}, "delay_doppler": {"deadline_us": 50000}},
            "threshold_band": {"logit": band, "rule": "as_published"}}


def showing(timely_positives=8, false_alerts=2, jobs_late=1, absent_missing=0, in_band_present=0, in_band_absent=0,
            start_ns=10_000_000_000):
    """The synthetic bundle of the card: ten and ten episodes of one window each, and one hundred radio jobs.

    Returns (run, changes): a Run of tests/unit/test_demo_scorecard.py and the changes of its
    decisions. Ten realizations p0 to p9 hold a target and ten, a0 to a9, hold none. Every
    realization offers five releases, the three uplink slots of one period and two of the next,
    so that its first period declares one window and its second none. timely_positives of the
    target-present windows are scored above the threshold, false_alerts of the target-absent
    ones as well, jobs_late jobs are done one nanosecond after their release plus the allowance,
    absent_missing target-absent windows have no decision, and in_band_* windows that are scored
    below the threshold lie inside its band.
    """
    import test_demo_scorecard as scorecard_tests
    present, absent = [f"p{k}" for k in range(10)], [f"a{k}" for k in range(10)]
    run = scorecard_tests.Run(realizations=present + absent, periods=2, start_ns=start_ns, lead=5)
    # The sixth release of every realization is not offered: one hundred jobs, and one declared window each.
    gone = {f"rz-{name}.0005" for name in present + absent}
    keep = [position for position, line in enumerate(run.releases) if line["opportunity_id"] not in gone]
    run.releases = [run.releases[position] for position in keep]
    run.records = [run.records[position] for position in keep]
    run.opportunities = [item for item in run.opportunities if item["opportunity_id"] not in gone]
    run.checked = {record["key"]: run.checked[record["key"]] for record in run.records}
    for line in run.releases[10:10 + jobs_late]:
        line["t_done_ns"] = line["t_release_ns"] + 1000 * run.allowance_us + 1
    threshold = scorecard_tests.THRESHOLD
    changes = {(name, 1): {"missing": True} for name in present + absent}
    for position, name in enumerate(present):
        below = threshold - (0.01 if position >= 10 - in_band_present else 3.0)
        changes[(name, 0)] = {"logit": threshold + 9.0 if position < timely_positives else below}
    for position, name in enumerate(absent):
        below = threshold - (0.01 if position >= 10 - absent_missing - in_band_absent else 3.0)
        changes[(name, 0)] = {"logit": threshold + 1.0 if position < false_alerts else below}
    for name in absent[10 - absent_missing:]:
        changes[(name, 0)] = {"missing": True}
    run.present = present
    return run, changes


def card_of(run, changes, plan, label="0001/concurrent", arm="concurrent"):
    """The rows and the scorecard of one visit of a synthetic run: (rows, card)."""
    rows = run.rows(label=label, arm=arm, changes=changes, truth=run.truth(present=getattr(run, "present", ("a",))),
                    plan=plan, identity={"sharing": "mps", "fault": None, "artifact_sha256": MODEL["artifact_sha256"]})
    return rows, demo.scorecard([rows])


def write_visit(ticket, plan, start_ns, show=None):
    """Write what a paced launch of one visit writes, and reduce it. Returns {"rows", "card", "request"}.

    The radio side is written for every arm with a receiver, the decisions for an arm with a
    sensor, and a record archive for the arm that keeps one. The files are those a second
    reduction counts: native/pacing, native/radio with its decoded blocks, sensor/decisions.jsonl.
    """
    import test_demo_scorecard as scorecard_tests
    where, entry = Path(ticket["directory"]), ticket["scenario"]
    if show is not None:
        run, changes = showing(start_ns=start_ns, **show)
    else:
        run, changes = scorecard_tests.Run(realizations=("a", "b"), periods=2, start_ns=start_ns, lead=3), {}
        run.present = ("a",)
    sensing = entry["arm"] in ("concurrent", "concurrent_reference")
    native = where / "native"
    for folder in ("pacing", "radio"):
        (native / folder).mkdir(parents=True)
    dump = lambda path, lines: path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="ascii")  # noqa: E731
    (native / "native.json").write_text(json.dumps({"pacing": run.pacing, "run_id": ticket["deployment"]}), encoding="ascii")
    dump(native / "pacing/releases.jsonl", run.releases)
    dump(native / "pacing/lead_in.jsonl", run.lead_in)
    dump(native / "radio/radio.jsonl", run.records)
    for record in run.records:
        (native / "radio" / record["decoded_file"]).write_bytes(scorecard_tests.BLOCK)
    if entry["arm"] != "dsp_only":
        (native / "estimate").mkdir()
        dump(native / "estimate/captures.jsonl", [{"outcome": "published"}] * len(run.releases))
        (native / "estimate/ring.json").write_text(json.dumps(
            {"counts": {"released": len(run.releases), "reclaimed": 0, "pending": 0}}), encoding="ascii")
    (where / "tb.bin").write_bytes(scorecard_tests.BLOCK)
    (where / "replay-plan.json").write_text(json.dumps({"grants": [{"grant_id": "g", "tb": {"path": str(where / "tb.bin")}}]}))
    (where / "channel-plan.json").write_text(json.dumps({"opportunities": run.opportunities}))
    table = run.truth(present=run.present)
    (where / "truth.json").write_text(json.dumps(table))
    lines = run.decisions(changes) if sensing else []
    if sensing:
        (where / "sensor").mkdir()
        dump(where / "sensor/decisions.jsonl", lines)
    if entry["arm"] == "capture_only":
        (where / "tail-o3").mkdir()
        for position in range(len(run.releases)):
            (where / "tail-o3" / f"{position:06d}.obs").write_bytes(b"record %d" % position)
    rows, card = reduce_visit(where, ticket["visit"], entry["arm"], plan)
    dep.write_new(where / dep.ROWS_FILE, rows)
    dep.write_new(where / dep.CARD_FILE, card)
    request = {"schema": "demo-recount-request/v1", "label": ticket["visit"], "native": str(native),
               "replay_plan": str(where / "replay-plan.json"), "channel_plan": str(where / "channel-plan.json"),
               "feed_log": None, "truth": str(where / "truth.json"),
               "branches": [{"branch": "cusense_like", "decisions": str(where / "sensor/decisions.jsonl"), "scs_khz": 30,
                             "period_slots": 10, "slots_in_period": [7, 8, 9], "periods": 1, "hop": 1,
                             "deadline_us": plan["sensing"]["cusense_like"]["deadline_us"],
                             "clock_map": plan["clock_map"], "band_logit": plan["threshold_band"]["logit"]}]
               if sensing else []}
    (where / "recount.request.json").write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
    return {"rows": rows, "card": card, "request": request}


def reduce_visit(where, label, arm, plan):
    """Reduce the raw files of one synthetic visit, as they are on disk now: (rows, card). No hardware, no reader."""
    where = Path(where)
    load = lambda path: [json.loads(line) for line in path.read_text(encoding="ascii").splitlines() if line.strip()]  # noqa: E731
    native = where / "native"
    pacing = json.loads((native / "native.json").read_text(encoding="ascii"))["pacing"]
    releases, records = load(native / "pacing/releases.jsonl"), load(native / "radio/radio.jsonl")
    lead_in = load(native / "pacing/lead_in.jsonl")
    block = (where / "tb.bin").read_bytes()
    checked = {}
    for record in records:
        found = {"original_bytes": len(block), "original_sha256": hashlib.sha256(block).hexdigest(),
                 "decoded_sha256": None, "equal": None}
        if record["decoded_file"] is not None:
            decoded = (native / "radio" / record["decoded_file"]).read_bytes()
            found.update(decoded_sha256=hashlib.sha256(decoded).hexdigest(), equal=decoded == block)
        checked[record["key"]] = found
    radio = demo.reduce_radio(pacing, releases, records, checked, lead_in)
    sensing, accounts = [], None
    if (where / "sensor/decisions.jsonl").is_file():
        opportunities = json.loads((where / "channel-plan.json").read_text(encoding="ascii"))["opportunities"]
        truth = json.loads((where / "truth.json").read_text(encoding="ascii"))
        declared = demo.declared_windows(opportunities, 30, 10, [7, 8, 9])
        sensing = [demo.reduce_sensing("cusense_like", load(where / "sensor/decisions.jsonl"), declared,
                                       1000 * plan["sensing"]["cusense_like"]["deadline_us"], plan["clock_map"], 30,
                                       radio["jobs"], truth, plan["threshold_band"]["logit"])]
    if (native / "estimate/captures.jsonl").is_file():
        ended = dict.fromkeys(("published", "captured", "dropped", "absent", "refused", "failed"), 0)
        for line in load(native / "estimate/captures.jsonl"):
            ended[line["outcome"]] += 1
        ring = json.loads((native / "estimate/ring.json").read_text(encoding="ascii"))["counts"]
        accounts = {"o3": {"eligible": sum(ended.values()), "ended": ended, "after_publication": dict(ring)}}
    identity = {"sharing": "mps", "fault": None, "artifact_sha256": MODEL["artifact_sha256"] if sensing else None}
    rows = demo.reduce_arm(label, arm, "live" if sensing else "none", plan, radio, accounts, sensing, identity)
    return rows, demo.scorecard([rows])


# ---------------------------------------------------------------- the launcher of a rehearsed visit
VISITS = [0]  # how many visits this process has launched: the clock of the double moves by STEP_NS per visit
LATE_NS = [0]  # what the visits that started late have added to that clock
START_NS = 50_000_000_000


def _argument(command, flag, default=None):
    return command[command.index(flag) + 1] if flag in command else default


def _fault(spec):
    """The fault that ADVISOR_DEMO_FAULT names for the scenario of this launch, or None."""
    named = os.environ.get("ADVISOR_DEMO_FAULT", "")
    scenario_name, _, fault = named.partition(":")
    return fault if fault and spec["label"].split("/")[-1] == scenario_name else None


def launch(spec, directory, host=None, mps=None, base_env=None):
    """One visit by the launcher double of Sprint 4.1, on the clock of its receiver, with its live file."""
    import demo_scorecard_double as reclock
    import mps_pacing_double as inner
    directory, fault = Path(directory), _fault(spec)
    VISITS[0] += 1
    LATE_NS[0] += 60_000_000_000 if fault == "late-start" else 0
    inner.START_NS = START_NS + VISITS[0] * STEP_NS + LATE_NS[0]
    kept = os.environ.pop("MPS_PACING_FAULT", None)
    passed_on = {"no-client": "no-client", "receiver-exit": "receiver-exit"}.get(fault)
    if passed_on:
        os.environ["MPS_PACING_FAULT"] = passed_on
    try:
        record = inner.launch(spec, directory, host, mps, base_env)
    finally:
        os.environ.pop("MPS_PACING_FAULT", None)
        if kept is not None:
            os.environ["MPS_PACING_FAULT"] = kept
    reclock.reclock_launch(directory)
    # A signal at the terminal while the visit is in flight: SIGINT once, or a second time behind it.
    for _ in range({"signal": 1, "signal-twice": 2}.get(fault, 0)):
        signal.raise_signal(signal.SIGINT)
    native = directory / "native"
    if fault == "other-bytes" and (native / "radio" / "radio.jsonl").is_file():
        other_bytes(native)
    if fault == "extra-release" and (native / "pacing" / "releases.jsonl").is_file():
        path = native / "pacing" / "releases.jsonl"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines + [lines[-1]]) + "\n")
    if fault == "no-decisions" and (directory / "sensor" / "decisions.jsonl").is_file():
        (directory / "sensor" / "decisions.jsonl").unlink()
    # What sense_host --live appends: the line of each scored decision, after its publication time. The double of
    # the sensor replays an archive without that flag, so the lines are taken from what it wrote. A sensor that
    # a fault ended published the windows before the fault, and those lines are in its live file.
    ended = {entry["role"]: entry["ended_by"] for entry in record["processes"]}
    for item in spec["consumers"]:
        live = _argument(item["command"], "--live")
        if live is None:
            continue
        source = Path(_argument(item["command"], "--output-dir")) / "decisions.jsonl"
        lines = []
        if source.is_file():
            lines = [text for text in source.read_text(encoding="ascii").splitlines()
                     if text.strip() and json.loads(text)["status"] == "ok"]
        if ended.get(item["role"]) == "fault":
            lines = lines[:max(1, len(lines) // 2)]
        Path(live).write_text("".join(text + "\n" for text in lines), encoding="ascii")
    return record


def other_bytes(native, sequence=3):
    """One decoded block gets another first byte. The receiver's record still calls it decoded, with the new hash."""
    path = native / "radio" / "radio.jsonl"
    records = [json.loads(text) for text in path.read_text(encoding="ascii").splitlines() if text.strip()]
    record = [item for item in records if item["opportunity_sequence"] == sequence][0]
    data = bytearray((native / "radio" / record["decoded_file"]).read_bytes())
    data[0] ^= 0xFF
    (native / "radio" / record["decoded_file"]).write_bytes(bytes(data))
    record["decoded_sha256"] = hashlib.sha256(bytes(data)).hexdigest()
    path.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="ascii")
    report = json.loads((native / "native.json").read_text(encoding="ascii"))
    for decode in report["opportunities"][sequence]["decodes"]:
        if decode["key"] == record["key"] and "decoded_sha256" in decode:
            decode["decoded_sha256"] = record["decoded_sha256"]
    (native / "native.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return record["key"]


def Mps(*arguments, **options):
    import mps_pacing_double as inner
    return inner.Mps(*arguments, **options)
