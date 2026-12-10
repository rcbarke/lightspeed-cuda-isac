#!/usr/bin/env python3
"""Workshop step I-04 integration driver (selector du_soak): the sensor beside the scheduled gNB.

A pass of Sprint 5.3: the ring and the timed path on the DU of Sprint 5.1, and the ledger that
reconciles a launch. No soak. The driver launches du_gnb, the gNB of the pinned source as Sprint
5.1 built and accepted it, fed at the upper-PHY grid behind the dummy radio unit, once per arm on
the declared grant set, at the cell demo_20mhz with one allocation:

  build         the DU build verifies against its receipt and is the binary of the launch profile,
                with the route to the receiver's estimate: the cases of the accepted driver
  grant_set     every member of the declared set has its transmit grid: the accepted driver's case
  stimulus      every stimulus class is applied to every member: the accepted driver's case
  sensor        the consumers of the ring exist on this host: obs_tail of the O3 adapter, sense_host
                of the sensing core with the engine of the accepted Sprint 3.6 run and the artifact
                of the Sprint 3.5 run it was built from, and the MPS daemon answers
  tap_off       du_gnb alone: every offered grant in both record files exactly once, and every
                admitted grant ends as its stimulus class says
  capture_only  the same with the observer on the ring and obs_tail as its consumer: one line of
                the observer per dispatched member, every credit back at shutdown, and the
                consumer read what was published
  concurrent    the same with sense_host as the second MPS client: one decision for every
                complete window, each with the label load_only, and in no detection count
  payloads      the known payloads decode to their bytes with the tap off and on
  record        du_sensing.json: the arms side by side, the times of each as distributions

    python tests/integration/du_soak.py --config configs/integration/du_soak.json --plan
    python tests/integration/du_soak.py --config configs/integration/du_soak.json \\
        --output-dir results/runs/i04-spark-001/du_soak

--plan resolves the configuration, the launch profile, the cell and the inputs by hash, says which
builds and runs of record this host holds, and launches nothing. This is a build acceptance:
every time is recorded as its distribution and none is graded. The decisions of the sensor beside
the DU carry the label load_only: the DU replays the stimulus classes of Sprint 5.1 and no
episode. The accepted driver of Sprint 5.1 is loaded as it is and not edited.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shlex
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.episodes import du_grants as dg  # noqa: E402
from ocudu_cuda_isac.episodes import du_sensing as ds  # noqa: E402
from ocudu_cuda_isac.episodes.du_grants import DuGrantsError  # noqa: E402
from ocudu_cuda_isac.episodes.du_sensing import DuSensingError  # noqa: E402
from ocudu_cuda_isac.replay import ContractError, load_json  # noqa: E402
import native_adapter  # noqa: E402
import native_core  # noqa: E402
import native_du  # noqa: E402
import run_du  # noqa: E402
import run_m1  # noqa: E402

INDEX, SELECTOR = "I-04", "du_soak"
CONFIG_SCHEMA = "integration-config/du_soak/v1"
GRADE_SCHEMA = "integration-grade/du_soak/v1"
CONFIG_FIELDS = ("schema", "selector", "index", "grants_driver", "grants_config", "du_build", "adapter_build", "core_build",
                 "cell", "allocation", "stop_after_grants", "ring", "window", "sensor", "mps", "timeouts", "arms", "expect")
FIXED_CASES = ("build", "grant_set", "stimulus", "sensor")
CLOSING_CASES = ("payloads", "record")
SENSOR_FIELDS = ("s36_run", "sense_core", "cusense_frontend", "wait", "budget_us", "record_bytes")
ATTACH_SEAM = "scheduler_attach"


class ConfigError(ValueError):
    """The configuration or the run setup is unusable. Nothing was graded."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def git_commit():
    return run_m1.Host().run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], timeout=30)[1].strip() or None


class Grade:
    """Collects the checks of the run and prints each as it is made."""

    def __init__(self):
        self.results, self.lines = [], []

    def _line(self, text):
        self.lines.append(text)
        print(text, flush=True)

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self._line(("PASS" if passed else "FAIL") + f"  {INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, text):
        self._line(f"NOTE  {INDEX} {case} {text}")


def load_driver(path):
    """The accepted driver of Sprint 5.1, loaded as it is: its cases prepare the declared set and its stimulus."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"the accepted driver {path} is not a file")
    spec = importlib.util.spec_from_file_location("du_grants_accepted_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("load_config", "run_build", "run_grant_set", "run_stimulus", "class_table", "launch_seconds",
                 "launch_record"):
        if not callable(getattr(module, name, None)):
            raise ConfigError(f"the accepted driver {path.name} has no {name}: this step runs its cases as they are")
    return module


def load_config(path):
    try:
        config = load_json(Path(path))
    except (ContractError, OSError) as error:
        raise ConfigError(f"cannot read the configuration: {error}") from None
    if not isinstance(config, dict) or set(config) != set(CONFIG_FIELDS) or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX:
        raise ConfigError(f"the configuration must be a {CONFIG_SCHEMA} object of {INDEX} for the selector {SELECTOR}")
    arms = config["arms"]
    if not isinstance(arms, list) or sorted(arms) != sorted(ds.ARMS) or arms[0] != "tap_off":
        raise ConfigError("arms names tap_off first, then capture_only and concurrent, each once: the arm without an "
                          "observer is the control of the two with one")
    if type(config["stop_after_grants"]) is not int or config["stop_after_grants"] < 1:
        raise ConfigError("stop_after_grants is a positive integer")
    try:
        ds.check_ring(config["ring"])
        window = config["window"]
        if not isinstance(window, dict) or set(window) != {"period_slots", "slots"}:
            raise DuSensingError("window requires exactly period_slots and slots")
        ds.windows([], [], [], window["period_slots"], window["slots"])
    except DuSensingError as error:
        raise ConfigError(str(error)) from None
    sensor = config["sensor"]
    if not isinstance(sensor, dict) or set(sensor) != set(SENSOR_FIELDS) or sensor["wait"] not in ("spin", "wait") \
            or not isinstance(sensor["budget_us"], list) or len(sensor["budget_us"]) != 4 \
            or type(sensor["record_bytes"]) is not int or sensor["record_bytes"] < 32768:
        raise ConfigError("sensor requires " + ", ".join(SENSOR_FIELDS) + ": four budgets, and record_bytes from 32768")
    mps = config["mps"]
    if not isinstance(mps, dict) or set(mps) != {"pipe_dir", "log_dir", "inventory_period_ms"}:
        raise ConfigError("mps requires exactly pipe_dir, log_dir and inventory_period_ms")
    if not isinstance(config["timeouts"], dict) or set(config["timeouts"]) != set(run_du.TIMEOUT_FIELDS):
        raise ConfigError("timeouts requires exactly " + ", ".join(run_du.TIMEOUT_FIELDS))
    expect = config["expect"]
    if not isinstance(expect, dict) or set(expect) != {"min_admitted", "min_complete_windows"} \
            or any(type(value) is not int or value < 1 for value in expect.values()):
        raise ConfigError("expect requires exactly min_admitted and min_complete_windows, positive integers")
    return config


def resolve(config):
    """The inputs of a run that need no build: the accepted driver with its configuration, the profile and the cell."""
    driver = load_driver(ROOT / config["grants_driver"])
    try:
        grants_config = driver.load_config(ROOT / config["grants_config"])
        profile = dg.load_profile(ROOT / grants_config["profile"])
    except (driver.ConfigError, DuGrantsError) as error:
        raise ConfigError(str(error)) from None
    if profile["cell"] != config["cell"]:
        raise ConfigError(f"the launch profile is of the cell {profile['cell']}, and this step runs at {config['cell']}")
    allocations = {item["name"]: item for item in profile["grant_set"]["allocations"]}
    if config["allocation"] not in allocations:
        raise ConfigError(f"the profile declares no allocation {config['allocation']}: " + ", ".join(sorted(allocations)))
    if config["stop_after_grants"] > grants_config["limits"]["max_grants"]:
        raise ConfigError(f"stop_after_grants lies beyond the {grants_config['limits']['max_grants']} grants that the "
                          "accepted configuration reserves")
    cell = ROOT / "configs" / "cells" / f"{config['cell']}.json"
    if not cell.is_file():
        raise ConfigError(f"the cell {config['cell']} is not registered: {cell} does not exist")
    carrier = profile["carrier"]
    period = config["window"]["period_slots"]
    if carrier["slots_per_frame"] % period or any(slot % carrier["slots_per_frame"] not in carrier["uplink_slots"]
                                                  for slot in config["window"]["slots"]):
        raise ConfigError("the window names uplink slots of a period that divides the frame of the profile")
    return {"driver": driver, "grants_config": grants_config, "profile": profile, "cell_file": cell,
            "allocation": allocations[config["allocation"]]}


def newest_accepted(pattern, sprint):
    """The newest run directory under results/runs with a verdict of a sprint on this DGX Spark, or None."""
    found = None
    for candidate in sorted((ROOT / "results" / "runs").glob(pattern)):
        try:
            text = (candidate / "summary.txt").read_text(errors="replace")
        except OSError:
            continue
        if f"Sprint {sprint}: ACCEPTED on this DGX Spark" in text and "\nFAIL  " not in "\n" + text:
            found = candidate
    return found


def resolve_sensor(config):
    """The sensor of the arm concurrent: the engine of the accepted Sprint 3.6 run and the artifact it was built from."""
    sensor = config["sensor"]
    run = Path(sensor["s36_run"]) if sensor["s36_run"] else newest_accepted("s36-*", "3.6")
    if run is None or not Path(run).is_dir():
        raise ConfigError("this host holds no accepted Sprint 3.6 run under results/runs (s36-*), and the configuration "
                          "names none: the sensor has no engine")
    run = Path(run).resolve()
    out = run / sensor["sense_core"] if (run / sensor["sense_core"] / "grade.json").is_file() else run
    try:
        engine_dir = out / "engine" / "engine"
        engine = json.loads((engine_dir / "engine.json").read_text())
        s35 = Path(json.loads((out / "manifest.json").read_text())["s35_run"])
        s35 = s35 if s35.is_absolute() else ROOT / s35
        front = s35 / sensor["cusense_frontend"] if (s35 / sensor["cusense_frontend"] / "grade.json").is_file() else s35
        recover = json.loads((front / "recover.json").read_text())
        freeze = json.loads((front / recover["freeze"]).read_text())
        artifact_dir, artifact_sha256 = front / recover["artifact"], freeze["artifact"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ConfigError(f"the Sprint 3.6 run {run.name} does not lead to its engine and its artifact: "
                          f"{type(error).__name__}: {error}") from None
    if engine.get("artifact_sha256") != artifact_sha256 or not artifact_dir.is_dir():
        raise ConfigError(f"the engine of {run.name} names the artifact {str(engine.get('artifact_sha256'))[:16]}, and the "
                          f"freeze record of {s35.name} {artifact_sha256[:16]}")
    return {"s36_run": run, "s35_run": s35, "engine_dir": engine_dir, "engine_sha256": engine.get("sha256"),
            "artifact_dir": artifact_dir, "artifact_sha256": artifact_sha256}


def build_state(name, action):
    """For --plan: what this host holds of one build or run of record, in one line. Nothing is built."""
    try:
        return f"  {name}: {action()}"
    except Exception as error:  # every reader has its own error type: whatever one raises is the state
        return f"  {name}: not on this host ({type(error).__name__}: {str(error)[:160]})"


def plan(config, args):
    found = resolve(config)
    profile, grants_config = found["profile"], found["grants_config"]
    allocation = found["allocation"]
    where = ds.place(0, allocation["prb_start"], allocation["prb_count"], profile["carrier"]["grid_size_rb"])
    print(f"{SELECTOR}: {INDEX} at the cell {config['cell']}, allocation {config['allocation']}: blocks "
          f"{allocation['prb_start']} to {allocation['prb_start'] + allocation['prb_count'] - 1} of "
          f"{profile['carrier']['grid_size_rb']}, a record at subcarrier {where['first_subcarrier']} with "
          f"{where['subcarrier_count']} of {where['frame_subcarriers']} subcarriers of the frame")
    for name in (args.config, ROOT / config["grants_driver"], ROOT / config["grants_config"],
                 ROOT / grants_config["profile"], found["cell_file"], ROOT / "scripts" / "run_du.py",
                 ROOT / "src" / "ocudu_cuda_isac" / "episodes" / "du_sensing.py"):
        path = Path(name)
        shown = path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path
        print(f"  {shown}: {digest(path)[:16]}")
    print(f"  profile {profile['profile_id']}: split {profile['split']}, binary {profile['binary']['name']}, timing label "
          f"{profile['timing_label']}")
    for arm in config["arms"]:
        consumer = ds.CONSUMERS[arm]
        ring = "no observer" if consumer is None else \
            f"ring of {config['ring']['credits']} credits read by {consumer}, label {ds.LABEL_LOAD_ONLY}"
        print(f"  arm {arm}: {config['stop_after_grants']} declared grants, tap none, {ring}")
        if consumer is not None:
            ds.check_observer_plan(ds.observer_plan(f"plan-{arm}", arm, ROOT / "obs.sock", config["ring"]))
    print(f"  window: slots {config['window']['slots']} of a period of {config['window']['period_slots']}; registry: arms "
          + ", ".join(ds.ARMS) + "; label " + ds.LABEL_LOAD_ONLY)
    states = [
        build_state("DU build", lambda: "verified, du_gnb " + native_du.verified_receipt(
            args.du_build or ROOT / config["du_build"])["executables"]["du_gnb"]["sha256"][:12]),
        build_state("O3 adapter", lambda: "verified, obs_tail " + native_adapter.verified_receipt(
            ROOT / config["adapter_build"])["executables"]["obs_tail"]["sha256"][:12]),
        build_state("sensing core", lambda: "verified, sense_host " + native_core.verified_receipt(
            ROOT / config["core_build"])["executables"]["sense_host"]["sha256"][:12]),
        build_state("sensor", lambda: (lambda made: f"engine {str(made['engine_sha256'])[:16]} of {made['s36_run'].name}, "
                                       f"artifact {made['artifact_sha256'][:16]} of {made['s35_run'].name}")(
                                           resolve_sensor(config)))]
    for line in states:
        print(line)
    absent = sum("not on this host" in line for line in states)
    print(f"{SELECTOR}: the plan resolves; {absent} of {len(states)} builds and runs of record are not on this host; "
          "nothing was launched or written")
    return 0


# ---------------------------------------------------------------- the consumers
def run_sensor(grader, config, setup):
    name = "sensor"
    adapter = native_adapter.verified_receipt(ROOT / config["adapter_build"])
    core = native_core.verified_receipt(ROOT / config["core_build"])
    setup["tools"] = {"obs_tail": Path(adapter["executables"]["obs_tail"]["path"]),
                      "sense_host": Path(core["executables"]["sense_host"]["path"])}
    grader.check(name, "tools", all(path.is_file() for path in setup["tools"].values()),
                 f"obs_tail {adapter['executables']['obs_tail']['sha256'][:12]} of {adapter['adapter_build']} and "
                 f"sense_host {core['executables']['sense_host']['sha256'][:12]} of {core['build_dir']} verify against "
                 "their receipts: neither is rebuilt or edited by this step")
    made = setup["sensor"] = resolve_sensor(config)
    grader.check(name, "engine", True,
                 f"the engine {str(made['engine_sha256'])[:16]} of the accepted Sprint 3.6 run {made['s36_run'].name} was "
                 f"built from the artifact {made['artifact_sha256'][:16]}, which the freeze record of "
                 f"{made['s35_run'].name} names")
    host = setup["host"] = run_m1.Host()
    mps = setup["mps"] = run_m1.Mps(host, ROOT / config["mps"]["pipe_dir"], ROOT / config["mps"]["log_dir"])
    state = mps.start()
    found = mps.inventory()
    clients = [pid for listed in found["clients"].values() for pid in listed]
    grader.check(name, "mps", found["daemon"]["alive"] and len(found["devices"]) == 1 and not clients,
                 f"the MPS control daemon on {found['daemon']['pipe_directory']} was {state} and answers; it serves "
                 f"{len(found['devices'])} device(s) and has no client before the first arm" if not clients else
                 f"{len(clients)} process(es) are clients of the MPS server before the first arm: {clients}")
    return made


# ---------------------------------------------------------------- one arm
class Arm:
    """One launch: its specification, its record, what the DU and its observer left, and what was counted of them."""

    def __init__(self, name, directory, stop_after_grants):
        self.name, self.directory = name, directory
        self.spec = {"arm": name, "stop_after_grants": stop_after_grants}
        self.plan = self.run = self.account = self.said = self.record = self.observer = None
        self.status, self.stopped, self.row = None, False, {"arm": name, "consumer": ds.CONSUMERS[name]}


def text_counts(counts):
    return ", ".join(f"{count} {name}" for name, count in counts.items() if count) or "none"


def shown(made):
    """One distribution in one phrase."""
    if not made["samples"]:
        return "no sample"
    return f"{made['median_us']:g} us in the median, {made['p99_us']:g} at the 99th percentile, {made['longest_us']:g} at " \
           f"most, over {made['samples']}"


def run_arm(grader, config, setup, members, stores, stimuli, out, name):
    driver, grants_config, profile = setup["driver"], setup["grants_config"], setup["profile"]
    arm = Arm(name, out / "arms" / name, config["stop_after_grants"])
    (arm.directory / "du").mkdir(parents=True)
    consumer_kind = ds.CONSUMERS[name]
    limits = dict(grants_config["limits"], stop_after_grants=config["stop_after_grants"])
    # The audited tap of Sprint 5.1 is off in every arm: the receiver has one tap, and the arms with
    # an observer hold it for the ring.
    arm.plan = dg.du_plan(f"{out.parent.name}-{name}", name, arm.directory / "du", profile, members,
                          [Path(store.directory).resolve() / "tb.bin" for store in stores], stimuli,
                          grants_config["order"], limits, dict(grants_config["tap"], mode="none"))
    write_json(arm.directory / "plan.json", arm.plan)
    (arm.directory / "gnb.yml").write_text(dg.arm_configuration(profile, config["allocation"], arm.directory / "gnb.log",
                                                                grants_config["time_scaling"]), encoding="ascii")
    observer_path = consumer = None
    if consumer_kind is not None:
        (arm.directory / "ring").mkdir()
        socket = arm.directory / "ring" / "o3.sock"
        observer_path = arm.directory / "observer.json"
        write_json(observer_path, ds.check_observer_plan(ds.observer_plan(arm.plan["run_id"], name, socket, config["ring"])))
        count = config["stop_after_grants"] + 64
        (arm.directory / "consumer").mkdir()
        if consumer_kind == "obs_tail":
            consumer = run_du.consumer_spec("obs_tail", run_m1.tail_command(
                setup["tools"]["obs_tail"], socket, arm.directory / "consumer", count, config["sensor"]["wait"],
                config["sensor"]["record_bytes"]), False)
        else:
            sensor = setup["sensor"]
            ready = arm.directory / "consumer.ready"
            consumer = run_du.consumer_spec("sense_host", run_m1.sense_host_command(
                setup["tools"]["sense_host"], socket, sensor["artifact_dir"], arm.directory / "consumer", ready,
                sensor["artifact_sha256"], sensor["engine_dir"], "cuda", "tensorrt", config["sensor"]["wait"], "immediate",
                0, config["sensor"]["budget_us"], 2 * count + 1024, count), True, ready)
    timeouts = dict(config["timeouts"], run_s=min(float(config["timeouts"]["run_s"]),
                                                  driver.launch_seconds(grants_config, arm.spec)))
    spec = run_du.arm_spec(name, setup["facts"]["path"], arm.directory / "gnb.yml", arm.directory / "plan.json",
                           observer_path, consumer, "mps", timeouts, config["mps"]["inventory_period_ms"])
    write_json(arm.directory / "spec.json", spec)
    arm.record = record = run_du.launch(spec, arm.directory, setup["mps"], setup["host"])
    write_json(arm.directory / "launch.json", record)
    statuses = {entry["role"]: entry["status"] for entry in record["processes"]}
    arm.status, arm.stopped = statuses.get("du"), record["stopped_by_the_launcher"]
    log_text = (arm.directory / "du.log").read_text(errors="replace") if (arm.directory / "du.log").is_file() else ""
    try:
        arm.said = dg.check_startup(profile, log_text)
        arm.run = dg.Run(arm.directory / "du")
    except DuGrantsError as error:
        grader.check(name, "launch", False, f"du_gnb ended with status {arm.status}: {error}; "
                                            + ("; ".join(record["problems"][:2]) or "no problem of the launcher")
                                            + f" (arms/{name}/du.log)")
        for line in driver.launch_record(out, arm, grants_config)[-driver.NOTE_END_LINES:]:
            grader.note(name, f"du.log: {line}")
        return arm
    report = arm.run.report
    said = driver.launch_record(out, arm, grants_config)
    observer_said = run_du.observer_said(log_text)
    launched = arm.status == 0 and not arm.stopped and report["closed"] is True and arm.said["tap"] == "none" \
        and report["run_id"] == arm.plan["run_id"] and not record["problems"] \
        and all(status == 0 for status in statuses.values()) \
        and (consumer_kind is None or (observer_said["start"] is not None and observer_said["end"] is not None))
    grader.check(name, "launch", launched,
                 f"du_gnb started as the split {arm.said['split']} with the ingress {arm.said['adapter']}, the audited tap "
                 f"off, closed at its {config['stop_after_grants']} declared grants and ended with status {arm.status}"
                 + ("" if consumer_kind is None else
                    f"; its observer published to a ring of {observer_said['start']['credits']} credits with the label "
                    f"{observer_said['start']['label']}, and its consumer {consumer_kind} was started first"
                    + (f", ready after {record['consumer_ready_s']} s," if record["consumer_ready_s"] is not None else "")
                    + f" and ended with status {statuses.get('consumer')}") if launched else
                 f"du_gnb ended with status {arm.status}" + (", after it had to be stopped" if arm.stopped else "")
                 + f", the consumer with {statuses.get('consumer')}; " + ("; ".join(record["problems"][:3]) or
                                                                         "the observer printed no start or end line")
                 + f" (arms/{name}/du.log, consumer.log)")
    if not launched:
        for line in said[-driver.NOTE_END_LINES:]:
            grader.note(name, f"du.log: {line}")

    # ---- The DU path and the device.
    seams = {item["name"]: item for item in report["seams"]}
    wanted = ["scheduler", "receiver", "ingress"] + ([ds.SEAM_OBSERVER] if consumer_kind else [])
    entered = all(seams.get(seam, {}).get("installed") and seams[seam]["calls"] > 0 for seam in wanted)
    attach = seams.get(ATTACH_SEAM, {})
    arm.row["scheduler_attach"] = attach.get("calls", 0)
    grader.check(name, "scheduler path", entered and attach.get("installed") is True
                 and (consumer_kind is not None or ds.SEAM_OBSERVER not in seams),
                 "; ".join(f"{seam}: {seams[seam]['calls']} calls" for seam in wanted if seam in seams)
                 + f"; the scheduler of the DU notified {report['scheduler']['results']} uplink results and "
                 f"{report['scheduler']['offered']} grants came from them; the correction of the attach order is linked and "
                 f"acted {attach.get('calls', 0)} time(s)"
                 + ("" if consumer_kind else "; no observer was installed"))
    if attach.get("calls", 0):
        grader.note(name, f"the seam scheduler_attach counted {attach['calls']} call(s): the test mode confirmed the "
                          "configuration of the test UE ahead of its contention resolution, and the correction of the "
                          "scheduler served the UE. This launch is recorded in du_sensing.json, as Sprint 5.1 asks")
    sharing = record["sharing"]
    arm.row["sharing"] = {"label": sharing["label"], "verified": sharing["verified"], "proof": sharing["proof"]}
    grader.check(name, "sharing", sharing["verified"],
                 f"one reading of the MPS server names every CUDA process of the arm as its client: du_gnb"
                 + (" and sense_host" if consumer_kind == "sense_host" else "") + f" ({sharing['readings']} reading(s))"
                 if sharing["verified"] else f"the arm may not carry the label MPS: {sharing['reason']}")

    # ---- The account: every offered grant once in both record files, and every admitted grant as its class says.
    arm.account = account = dg.recount(arm.run, arm.plan, [len(member.grant.tb) for member in members])
    write_json(arm.directory / "account.json", account)
    grader.check(name, "accounting", not account["violations"] and account["offered"] == account["keys"]
                 and account["offered"] >= config["stop_after_grants"],
                 f"grants.jsonl and radio.jsonl hold {account['offered']} offered grants, each exactly once under "
                 f"{account['keys']} different keys: {text_counts(account['admissions'])}; ended as "
                 f"{text_counts(account['outcomes'])} (arms/{name}/account.json)" if not account["violations"] else
                 f"{len(account['violations'])} violation(s), first: {account['violations'][0]}")
    order = grants_config["order"]
    tail_from = account["offered"] - grants_config["tail_grants"]
    wrong, open_tail = [], 0
    for line, result in zip(arm.run.grants, arm.run.radio):
        if line["admission"] != "admitted":
            continue
        kind = order[line["admitted_ordinal"] % len(order)]
        if result["outcome"] in ("canceled", "missing") and result["reason"] in ("run_ended", "no_result") \
                and line["sequence"] >= tail_from:
            open_tail += 1
        elif result["outcome"] != dg.STIMULI[kind]["expect"]:
            wrong.append(f"grant {line['sequence']} of {line['member_id']} with the class {kind} ended as "
                         f"{result['outcome']}")
    admitted = account["admissions"]["admitted"]
    decoded, failed = account["outcomes"]["decoded"], account["outcomes"]["crc_fail"]
    grader.check(name, "outcomes", not wrong and decoded > 0 and failed > 0 and admitted >= config["expect"]["min_admitted"],
                 f"{admitted} grants are members of the allocation {config['allocation']}: {decoded} known payloads were "
                 f"decoded to the bytes of their transport blocks and {failed} grants of the CRC failure fixture failed "
                 f"their CRC, by the receiver's own flag below the MAC; {open_tail} grants at the close have no result"
                 if not wrong else f"{len(wrong)} admitted grants did not end as their class says, first: {wrong[0]}")
    times = ds.radio_times(arm.run.grants, arm.run.radio)
    behind = ds.tail(report)
    arm.row.update(status=arm.status, offered=account["offered"], admitted=admitted, outcomes=account["outcomes"],
                   admissions=account["admissions"], times=times, tail=behind,
                   real_time={"late": account["admissions"].get("late", 0), "missing": account["outcomes"].get("missing", 0)})
    grader.note(name, f"recorded, not graded: from the grid of a slot to its result, members: "
                      f"{shown(times['grid_to_result_members'])}; every result: {shown(times['grid_to_result_all'])}; "
                      f"{account['admissions'].get('late', 0)} grants came too late and "
                      f"{account['outcomes'].get('missing', 0)} have no "
                      f"result; {behind['grants_after_close']} grants were issued behind the close and "
                      f"{behind['results_without_a_grant']} results attach to no grant")
    if consumer_kind is None:
        observed = [path.name for path in (arm.directory / "du").iterdir()
                    if path.name in (ds.OBSERVER_LINES_FILE, ds.OBSERVER_REPORT_FILE, "estimates.jsonl")]
        grader.check(name, "no observer", not observed and report["tap"]["mode"] == "none",
                     "with the tap off no capture was opened, no ring exists and no estimate was written")
        return arm

    # ---- The observer: one line per dispatched member, every credit back, the counts of the ring.
    arm.observer = watcher = ds.ObserverRun(arm.directory / "du")
    found = ds.reconcile(watcher.report, watcher.lines, arm.run.grants, arm.run.radio)
    write_json(arm.directory / "reconcile.json", found)
    grader.check(name, "reconcile", not found["violations"] and found["outcomes"]["published"] > 0
                 and watcher.report["label"] == ds.LABEL_LOAD_ONLY and watcher.report["evidence"] == "timed"
                 and watcher.report["digest"] == "none",
                 f"{found['lines']} lines of the observer for {found['members_dispatched']} dispatched members, one each: "
                 f"{text_counts(found['outcomes'])}; {found['credits']['taken']} credits were taken and "
                 f"{found['credits']['returned']} came back, none is open at shutdown; the ring published "
                 f"{found['ring']['published']} records in the timed mode without a digest, each at the blocks of its "
                 f"grant and in the order of its slot, with {found['ring']['window_calls']} system calls between an "
                 f"admission and its publication store (arms/{name}/reconcile.json)" if not found["violations"] else
                 f"{len(found['violations'])} violation(s), first: {found['violations'][0]}")
    if found["not_published"]:
        grader.note(name, "admitted members without a record: " + text_counts(found["not_published"]))
    census = ds.windows(arm.run.grants, arm.run.radio, watcher.lines, config["window"]["period_slots"],
                        config["window"]["slots"])
    triggers = census.pop("complete_triggers")
    eligible = census["windows"] == census["complete"] + sum(census["ineligible"].values())
    grader.check(name, "windows", eligible and census["complete"] >= config["expect"]["min_complete_windows"],
                 f"{census['windows']} windows of the slots {census['window_slots']}: {census['complete']} complete, "
                 f"ineligible and counted: {text_counts(census['ineligible'])}"
                 + (f"; slots given to a grant outside the set: {text_counts(census['outside_reasons'])}"
                    if census["outside_reasons"] else "")
                 + f"; {config['expect']['min_complete_windows']} complete windows are needed")
    observer_times = ds.observer_times(watcher.lines)
    high = found["high_water"]
    arm.row.update(observer={key: found[key] for key in ("members_dispatched", "lines", "outcomes", "not_published",
                                                         "credits", "high_water", "ring", "estimates",
                                                         "stale_completions", "late_copies")},
                   windows=census, observer_times=observer_times)
    grader.note(name, f"recorded, not graded: the tap inside the decode: {shown(observer_times['tap'])}; the publication "
                      f"behind the result: {shown(observer_times['publication'])}; from the tap to the publication "
                      f"store: {shown(observer_times['tap_to_publication'])}; high-water mark of the pool: "
                      f"{high['open_captures']} captures open at once and {high['records_held']} records held, of "
                      f"{high['credits']} credits")

    # ---- The consumer.
    if consumer_kind == "obs_tail":
        try:
            kept = json.loads((arm.directory / "consumer" / "consumer.json").read_text())
            counts = kept.get("counts", {})
        except (OSError, ValueError) as error:
            kept, counts = None, {"error": f"{type(error).__name__}: {error}"}
        published = found["outcomes"]["published"]
        arm.row["consumer_counts"] = counts
        grader.check(name, "consumer", kept is not None and counts.get("read") == published
                     and counts.get("stale", 0) == 0 and found["ring"]["pending"] == 0,
                     f"obs_tail read {counts.get('read')} of {published} published records and released them: "
                     f"{counts.get('stale', 0)} stale, {found['ring']['pending']} pending at the end of the DU, and it "
                     "inferred nothing" if kept is not None else f"obs_tail left no account: {counts['error']}")
        return arm
    lines = ds.load_decisions(arm.directory / "consumer")
    sensed = ds.sensor_account(lines, triggers)
    labeled = all(line["label"] == ds.LABEL_LOAD_ONLY for line in lines)
    try:
        ds.detection_count(lines)
        refused = False
    except DuSensingError:
        refused = True
    sensor_times = ds.sensor_times(lines)
    arm.row.update(decisions=sensed, sensor_times=sensor_times)
    grader.check(name, "decisions", sensed["decisions"] > 0 and sensed["undecided"] == 0 and sensed["extra"] == 0
                 and not sensed["decided_twice"],
                 f"sense_host, the second MPS client, left {sensed['decisions']} decisions for "
                 f"{sensed['complete_windows']} complete windows, one each: statuses {text_counts(sensed['statuses'])}; "
                 f"{sensed['undecided']} complete windows have no decision and {sensed['extra']} decisions are of no "
                 "complete window" + (f"; its other answers: {text_counts(sensed['answers'])}" if sensed["answers"] else ""))
    grader.check(name, "load_only", labeled and refused and bool(lines),
                 f"every one of the {len(lines)} lines of the sensor carries the label {ds.LABEL_LOAD_ONLY}, and a "
                 "detection count refuses them: the DU replays stimulus classes and no episode, so this arm says what "
                 "sensing costs the scheduled gNB and how long the sensor takes there, and nothing about detection")
    statuses_seen = sensed["statuses"]
    if statuses_seen.get("invalid"):
        grader.note(name, f"{statuses_seen['invalid']} decisions have the status invalid: a record of the allocation "
                          f"{config['allocation']} covers a part of the frame the model reads, below the valid share of "
                          "its specification. Ingest, kernels and engine ran for each, which is what this arm measures")
    grader.note(name, f"recorded, not graded: the sensor's time from the last record of a window, by its notification "
                      f"(the cuSense boundary): {shown(sensor_times['from_notification'])}; by its publication: "
                      f"{shown(sensor_times['from_publication'])}")
    return arm


# ---------------------------------------------------------------- tap off against the two arms with an observer
def run_payloads(grader, setup, members, arms):
    name, driver, config = "payloads", setup["driver"], setup["grants_config"]
    by_id = {member.member_id: member for member in members}
    tables = {arm.name: driver.class_table(arm, config) for arm in arms if arm.run is not None}
    off = tables.get("tap_off")
    if off is None or len(tables) != len(ds.ARMS):
        grader.check(name, "arms", False, "an arm left no records: the three arms are compared with each other")
        return None
    measured = {}
    for other in ("capture_only", "concurrent"):
        (table_off, kept_off), (table_on, kept_on) = off, tables[other]
        common = sorted(set(table_off) & set(table_on))
        differing = [f"{member} {kind}" for member, kind in common
                     if table_off[(member, kind)] != table_on[(member, kind)] or len(table_off[(member, kind)]["outcomes"]) != 1]
        both = sorted(set(kept_off) & set(kept_on))
        equal = [member for member in both if kept_off[member] == kept_on[member] == by_id[member].tb_sha256]
        crc = all(cell["crc"] == {dg.STIMULI[kind]["expect"] == "decoded"} and
                  (dg.STIMULI[kind]["expect"] != "decoded" or cell["equal"] == {True})
                  for table in (table_off, table_on) for (_, kind), cell in table.items())
        grader.check(name, other, bool(common) and not differing and bool(both) and len(equal) == len(both) and crc,
                     f"{len(common)} classes of member and stimulus were admitted and decoded with the tap off and in the "
                     f"arm {other}, each with one outcome and one true CRC in both; the decoded bytes of {len(equal)} of "
                     f"{len(both)} members that both arms kept are the same file in both and have the SHA-256 of the "
                     "original transport block, and every other decode of a known payload was compared with its block "
                     "in the DU and is equal" if not differing else
                     f"the arm {other} differs from the arm tap_off in {', '.join(differing[:4])}")
        measured[other] = {"classes": len(common), "kept_members": both, "equal": len(equal)}
    return measured


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="new directory for the run")
    parser.add_argument("--du-build", type=Path, help="DU build (default: the one the configuration names)")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan(config, args)
        setup = resolve(config)
    except (ConfigError, DuSensingError, DuGrantsError, OSError) as error:
        parser.exit(2, f"{SELECTOR}: {error}\n")
    if args.output_dir is None:
        parser.exit(2, f"{SELECTOR}: name a new directory with --output-dir, or ask for --plan\n")
    if args.output_dir.exists():
        parser.exit(2, f"{SELECTOR}: {args.output_dir} already exists. Evidence is never overwritten.\n")
    driver, grants_config, profile = setup["driver"], setup["grants_config"], setup["profile"]
    try:
        receipt = native_du.verified_receipt(args.du_build or ROOT / config["du_build"])
        dg.check_build(profile, receipt)
    except (DuGrantsError, native_adapter.AdapterError) as error:
        parser.exit(2, f"{SELECTOR}: {error}\n")
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    write_json(out / "du-receipt.json", receipt)
    cases = FIXED_CASES + tuple(config["arms"]) + CLOSING_CASES
    grader, arms, measured = Grade(), [], {}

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

    built = guarded("build", lambda: driver.run_build(grader, grants_config, profile, receipt, out))
    members, stores = guarded("grant_set", lambda: driver.run_grant_set(grader, grants_config, profile, receipt, out),
                              (None, None))
    stimuli = guarded("stimulus", lambda: driver.run_stimulus(grader, grants_config, profile, receipt, members, stores,
                                                              out)) if stores else None
    sensor = guarded("sensor", lambda: run_sensor(grader, config, setup))
    if built and stores and stimuli and sensor:
        setup["facts"] = built["facts"]
        for name in config["arms"]:
            arm = guarded(name, lambda name=name: run_arm(grader, config, setup, members, stores, stimuli, out, name))
            if arm is not None:
                arms.append(arm)
        measured["payloads"] = guarded("payloads", lambda: run_payloads(grader, setup, members, arms))
    attached = [arm.name for arm in arms if arm.row.get("scheduler_attach")]
    record = {
        "schema": ds.SENSING_SCHEMA, "run_id": out.parent.name, "index": INDEX, "selector": SELECTOR, "host": platform.node(),
        "cell": config["cell"], "allocation": config["allocation"], "split": profile["split"],
        "binary": profile["binary"]["name"], "timing_label": profile["timing_label"],
        "host_of_record": "the gNB of Sprint 5.1 as it is accepted, behind the dummy radio unit of the pin and fed at the "
                          "upper-PHY grid: its lower PHY does not execute",
        "label": ds.LABEL_LOAD_ONLY, "graded": False,
        "what": "what sensing costs the scheduled gNB and how long the sensor takes there, on the stimulus classes of "
                "Sprint 5.1: no episode is replayed, and no decision is in a sensing count",
        "window": config["window"], "ring": config["ring"], "stop_after_grants": config["stop_after_grants"],
        "scheduler_attach": {"arms_with_a_count_above_zero": attached,
                             "first_launch_on_this_host": f"{out.parent.name}/{attached[0]}" if attached else None},
        "payloads": measured.get("payloads"), "arms": [arm.row for arm in arms]}
    write_json(out / "du_sensing.json", record)
    if len(arms) == len(config["arms"]) and all(arm.run is not None for arm in arms):
        grader.check("record", "du_sensing.json", True,
                     f"the three arms side by side at {config['cell']}, allocation {config['allocation']}, every time as "
                     "its distribution with its sample count and none graded; the first launch with a count of "
                     "scheduler_attach above zero: " + (record["scheduler_attach"]["first_launch_on_this_host"] or
                                                        "none in this run"))
    for case in cases:
        if not any(item["case"] == case for item in grader.results):
            grader.check(case, "prerequisite", False, "an earlier case left nothing to run this one on")

    failed = [item for item in grader.results if not item["passed"]]
    passed_cases = [case for case in cases if all(item["passed"] for item in grader.results if item["case"] == case)]
    complete = not failed and len(passed_cases) == len(cases)
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name, "cases": len(cases),
        "cases_passed": len(passed_cases), "cases_failed": len(cases) - len(passed_cases),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail", "hardware_gate": "closed" if complete else "open",
        "acceptance": "build accepted: every time is recorded as its distribution and none is graded",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results}
    write_json(out / "grade.json", grade)
    lock = {item["name"]: item["commit"] for item in json.loads((ROOT / "ext/lock.json").read_text())["dependencies"]}
    write_json(out / "manifest.json", {
        "run_id": out.parent.name, "selector": SELECTOR, "index": INDEX,
        "purpose": "workshop step I-04: the observer pool with the ring and the timed path on the DU of Sprint 5.1, in the "
                   "arms tap off, capture only and concurrent, with sense_host as the second MPS client",
        "command": shlex.join([sys.executable, *sys.argv]), "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
        "parent_commit": git_commit(), "locked_sources": lock,
        "inputs": {str(args.config): digest(args.config), config["grants_config"]: digest(ROOT / config["grants_config"]),
                   config["grants_driver"]: digest(ROOT / config["grants_driver"]),
                   grants_config["profile"]: digest(ROOT / grants_config["profile"]),
                   str(setup["cell_file"].relative_to(ROOT)): digest(setup["cell_file"])},
        "driver_sha256": digest(__file__), "launcher_sha256": digest(ROOT / "scripts" / "run_du.py"),
        "reader_sha256": digest(ROOT / "src/ocudu_cuda_isac/episodes/du_sensing.py"),
        "binary_sha256": receipt["executables"]["du_gnb"]["sha256"],
        "sensor": None if not sensor else {key: str(value) for key, value in sensor.items()},
        "axes": {"split": profile["split"], "receiver_stage": "o3_native_estimate", "sensing_source": "pusch_dmrs",
                 "ue_realization": "test mode of the pin: one test UE, no UE and no core attached",
                 "placement": "one host, two processes", "sharing": "mps_default",
                 "transport": "obs-ring/v1 in host shared memory", "evidence": "timed, no digest"},
        "arms": [{"arm": arm.name, "status": arm.status, "stopped_by_the_launcher": arm.stopped,
                  "directory": str(arm.directory.relative_to(out))} for arm in arms],
        "environment": {key: os.environ[key] for key in ("VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES") if key in os.environ},
        "judgment": grade["judgment"], "reason": grade["reason"]})
    summary = (f"{SELECTOR}: {grade['cases_passed']} of {grade['cases']} cases passed, "
               f"{grade['checks_passed']} of {grade['checks']} checks")
    (out / "grade.txt").write_text("\n".join(grader.lines + [summary]) + "\n", encoding="ascii")
    print(summary)
    print(f"Run artifacts: {out}")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
