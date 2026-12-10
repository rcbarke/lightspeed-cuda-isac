#!/usr/bin/env python3
"""Launcher of the scheduled gNB and the consumer of its ring (workshop step I-04, selector du_soak).

One launch is one arm of the sensor beside the scheduled gNB:

  tap_off       du_gnb alone on its plan, as Sprint 5.1 launched it: no observer and no ring;
  capture_only  du_gnb publishes the receiver's estimate of every admitted grant to its ring, and
                obs_tail reads and releases every record and infers nothing;
  concurrent    the same, read by sense_host, the second client of the MPS server.

The launcher

  starts the consumer first and, for a sensor, waits until it says it is ready: a sensor loads
  its artifact, creates its CUDA context and warms its engine before the receiver exists;
  starts du_gnb with the plan of the arm in ISAC_DU_PLAN and, for an arm with a ring, its
  observer plan in ISAC_DU_OBSERVER. The DU waits for its consumer before it builds its O-DU low,
  runs until the scheduler has issued its declared grants and stops itself;
  reads the client list of the MPS server while the DU runs, and labels the arm MPS only when one
  reading names every CUDA process of the arm as a client of the one server on the one device;
  asks a DU that does not close to stop as an operator would, and ends a consumer that did not
  end by itself after the DU told it that no record follows;
  records what every process was: its command, what it added to its environment, its status
  and its times.

    python scripts/run_du.py --spec FILE --record FILE [--directory DIR]

The driver of the gate, tests/integration/du_soak.py, builds the specifications and calls
launch() directly. This is a tool of the study and no shared tool of the demonstration: it reads
the MPS control and the command lines of scripts/run_m1.py and changes neither. Workshop step
I-05 adds the sharing controls to these arms, and I-11 launches them at the second cell.
Standard library only. No process of an arm is started with a shell.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import du_sensing as ds  # noqa: E402
from ocudu_cuda_isac.episodes import mps_pacing as mp  # noqa: E402
from ocudu_cuda_isac.episodes.mps_pacing import MpsPacingError  # noqa: E402
import run_m1  # noqa: E402

SPEC_SCHEMA = "du-arm/v1"
LAUNCH_SCHEMA = "du-launch/v1"
PLAN_VARIABLE = "ISAC_DU_PLAN"
SPEC_FIELDS = ("schema", "arm", "binary", "configuration", "plan", "observer", "consumer", "sharing", "timeouts",
               "inventory_period_ms")
CONSUMER_FIELDS = ("kind", "command", "cuda", "ready_file", "env")
TIMEOUT_FIELDS = ("ready_s", "run_s", "stop_s", "grace_s")
SHARINGS = ("mps", "none")
# What du_gnb prints when its observer is ready: the ring, its credits and that its consumer attached.
OBSERVER_LINE = re.compile(r"^du_gnb: observer ring (\S+), timed, (\d+) credits, copy stream (\S+), label (\S+), "
                           r"consumer attached$", re.M)
OBSERVER_END = re.compile(r"^du_gnb: observer published (\d+) of (\d+) admitted grants to the ring, (\d+) without a credit, "
                          r"(\d+) not released by the consumer$", re.M)


class LaunchError(ValueError):
    """A specification cannot be started. The message says why."""


def arm_spec(arm, binary, configuration, plan, observer=None, consumer=None, sharing="mps", timeouts=None,
             inventory_period_ms=100):
    """The specification of one launch, checked."""
    return check_spec({"schema": SPEC_SCHEMA, "arm": arm, "binary": str(binary), "configuration": str(configuration),
                       "plan": str(plan), "observer": None if observer is None else str(observer), "consumer": consumer,
                       "sharing": sharing,
                       "timeouts": dict({"ready_s": 180, "run_s": 120, "stop_s": 30, "grace_s": 60}, **(timeouts or {})),
                       "inventory_period_ms": inventory_period_ms})


def consumer_spec(kind, command, cuda, ready_file=None, env=None):
    """The consumer of the ring of an arm: obs_tail or sense_host."""
    return {"kind": kind, "command": [str(word) for word in command], "cuda": bool(cuda),
            "ready_file": None if ready_file is None else str(ready_file), "env": dict(env or {})}


def check_spec(spec):
    """Apply every rule of a specification. Raises LaunchError before a process exists."""
    if not isinstance(spec, dict) or set(spec) != set(SPEC_FIELDS) or spec["schema"] != SPEC_SCHEMA:
        raise LaunchError(f"a launch is a {SPEC_SCHEMA} object with exactly " + ", ".join(SPEC_FIELDS))
    arm, consumer = spec["arm"], spec["consumer"]
    if arm not in ds.ARMS:
        raise LaunchError(f"unknown arm {arm!r}: " + ", ".join(ds.ARMS))
    wanted = ds.CONSUMERS[arm]
    if wanted is None:
        if consumer is not None or spec["observer"] is not None:
            raise LaunchError(f"the arm {arm} has no observer and no consumer: it is the DU alone")
    else:
        if spec["observer"] is None:
            raise LaunchError(f"the arm {arm} publishes to a ring: it names its observer plan")
        if not isinstance(consumer, dict) or set(consumer) != set(CONSUMER_FIELDS) or consumer["kind"] != wanted:
            raise LaunchError(f"the ring of the arm {arm} is read by {wanted}: its consumer requires "
                              + ", ".join(CONSUMER_FIELDS))
        if not isinstance(consumer["command"], list) or not consumer["command"]:
            raise LaunchError("a consumer names its command as a list of words")
        if wanted == "sense_host" and not consumer["ready_file"]:
            raise LaunchError("a sensor names the file it writes when it is warm: the DU starts behind it")
    if spec["sharing"] not in SHARINGS:
        raise LaunchError("sharing is one of " + ", ".join(SHARINGS))
    timeouts = spec["timeouts"]
    if not isinstance(timeouts, dict) or set(timeouts) != set(TIMEOUT_FIELDS) \
            or any(not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0 for value in timeouts.values()):
        raise LaunchError("timeouts requires positive " + ", ".join(TIMEOUT_FIELDS))
    if type(spec["inventory_period_ms"]) is not int or spec["inventory_period_ms"] < 10:
        raise LaunchError("inventory_period_ms is an integer from 10")
    return spec


def environment(base, spec, mps, extra=None):
    """The environment of one process: the base without a daemon of its own, the daemon of the arm, and what it adds."""
    env = dict(base)
    for name in run_m1.MPS_ENV + run_m1.CLIENT_ENV + (PLAN_VARIABLE, ds.OBSERVER_VARIABLE):
        env.pop(name, None)
    if spec["sharing"] == "mps" and mps is not None:
        env.update(mps.env())
    env.update({key: str(value) for key, value in (extra or {}).items()})
    return env


def observer_said(log_text):
    """What du_gnb printed of its observer: its start line and its end line, or None for each."""
    start, end = OBSERVER_LINE.search(log_text or ""), OBSERVER_END.search(log_text or "")
    return {"start": None if start is None else dict(zip(("socket", "credits", "copy_stream", "label"), start.groups())),
            "end": None if end is None else dict(zip(("published", "offered", "dropped", "unreleased"),
                                                     (int(value) for value in end.groups())))}


def launch(spec, directory, mps=None, host=None, base_env=None):
    """Run one arm and return its du-launch/v1 record. Logs are written into directory.

    The record says what ran and whether the arm may carry the label MPS. It never raises for
    something a process did: a consumer that did not become ready, a DU that had to be stopped
    and a refused label are problems of the record. LaunchError is raised only for a
    specification that cannot be started.
    """
    host = host or run_m1.Host()
    check_spec(spec)
    directory = Path(directory)
    base_env = dict(os.environ if base_env is None else base_env)
    if spec["sharing"] == "mps" and mps is None:
        raise LaunchError("an arm that shares the device by MPS names the daemon it runs on")
    timeouts, consumer = spec["timeouts"], spec["consumer"]
    record = {"schema": LAUNCH_SCHEMA, "arm": spec["arm"],
              "sharing": {"requested": spec["sharing"], "label": None, "verified": False, "reason": None, "proof": None,
                          "readings": 0},
              "processes": [], "problems": [], "stopped_by_the_launcher": False, "consumer_ready_s": None}
    logs = []

    def spawn(role, kind, command, extra, stdin=None):
        log = open(directory / f"{role}.log", "wb")
        logs.append(log)
        log.write((shlex.join(str(word) for word in command) + "\n").encode())
        log.flush()
        process = subprocess.Popen([str(word) for word in command], stdout=log, stderr=subprocess.STDOUT, stdin=stdin,
                                   env=environment(base_env, spec, mps, extra), cwd=directory, start_new_session=True)
        entry = {"role": role, "kind": kind, "command": [str(word) for word in command], "pid": process.pid,
                 "env": {key: str(value) for key, value in (extra or {}).items()}, "log": f"{role}.log", "status": None,
                 "started_ns": host.now_ns(), "ended_ns": None, "ended_by": None}
        record["processes"].append(entry)
        return process, entry

    def reap(process, entry, by=None):
        if entry["status"] is None and process.poll() is not None:
            entry.update(status=process.poll(), ended_ns=host.now_ns(), ended_by=entry["ended_by"] or by or "itself")
        return entry["status"]

    def end(process, entry, by):
        if process.poll() is None:
            entry["ended_by"] = by
            process.kill()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                record["problems"].append(f"the {entry['role']} process {entry['pid']} did not end after it was killed")
        reap(process, entry, by)

    reader = gnb = None
    try:
        # ---- The consumer first. A sensor is warm, and its context exists, before the DU does.
        if consumer is not None:
            reader = spawn("consumer", consumer["kind"], consumer["command"], consumer["env"])
            if consumer["ready_file"]:
                began, deadline = host.now_ns(), host.now_ns() + int(timeouts["ready_s"] * 1e9)
                while not Path(consumer["ready_file"]).is_file():
                    if reap(*reader) is not None:
                        record["problems"].append(f"the consumer {consumer['kind']} ended with status {reader[1]['status']} "
                                                  "before it was ready (consumer.log)")
                        return record
                    if host.now_ns() > deadline:
                        record["problems"].append(f"the consumer {consumer['kind']} was not ready within "
                                                  f"{timeouts['ready_s']:g} s (consumer.log)")
                        return record
                    host.sleep(0.05)
                record["consumer_ready_s"] = round((host.now_ns() - began) / 1e9, 3)
        base = mps.inventory() if spec["sharing"] == "mps" else None
        # ---- The DU. Its standard input is a pipe that stays open and silent: the application
        # watches it, and a closed input would be reported as readable forever.
        extra = {PLAN_VARIABLE: spec["plan"]}
        if spec["observer"] is not None:
            extra[ds.OBSERVER_VARIABLE] = spec["observer"]
        gnb = spawn("du", "du_gnb", [spec["binary"], "-c", spec["configuration"]], extra, stdin=subprocess.PIPE)
        needed = {"du": gnb[1]["pid"]}
        if consumer is not None and consumer["cuda"]:
            needed["consumer"] = reader[1]["pid"]
        deadline = host.now_ns() + int(timeouts["run_s"] * 1e9)
        refusal = None
        while reap(*gnb) is None:
            if host.now_ns() > deadline:
                # The run did not close at its declared grants. It is asked to stop as an operator would.
                record["stopped_by_the_launcher"] = True
                gnb[1]["ended_by"] = "the launcher, by SIGINT"
                gnb[0].send_signal(signal.SIGINT)
                try:
                    gnb[0].wait(timeout=timeouts["stop_s"])
                except subprocess.TimeoutExpired:
                    end(*gnb, "the launcher, killed")
                reap(*gnb)
                break
            if spec["sharing"] == "mps" and not record["sharing"]["verified"]:
                found = mps.clients(base)
                record["sharing"]["readings"] += 1
                try:
                    record["sharing"].update(proof=mp.verify_clients(found, needed), verified=True, label="mps",
                                             reason=None)
                except MpsPacingError as error:
                    refusal = str(error)
            host.sleep(spec["inventory_period_ms"] / 1000.0)
        if spec["sharing"] == "mps" and not record["sharing"]["verified"]:
            record["sharing"]["reason"] = refusal or "the DU ended before a reading of the client list was taken"
            record["problems"].append("the arm may not carry the label MPS: " + record["sharing"]["reason"])
        elif spec["sharing"] == "none":
            record["sharing"]["label"] = "none"
        # ---- The consumer ends by itself, once the DU told it that no record follows.
        if reader is not None:
            deadline = host.now_ns() + int(timeouts["grace_s"] * 1e9)
            while reap(*reader) is None and host.now_ns() < deadline:
                host.sleep(0.05)
            if reap(*reader) is None:
                record["problems"].append(f"the consumer {consumer['kind']} did not end within {timeouts['grace_s']:g} s "
                                          "after the DU had ended, and was killed")
                end(*reader, "the launcher, killed")
        return record
    finally:
        for process, entry in (item for item in (gnb, reader) if item is not None):
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            end(process, entry, "the launcher, at its end")
        for log in logs:
            log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", required=True, type=Path, help="a du-arm/v1 file")
    parser.add_argument("--record", required=True, type=Path, help="where the du-launch/v1 record is written")
    parser.add_argument("--directory", type=Path, help="directory of the logs (default: that of the record)")
    parser.add_argument("--pipe-dir", type=Path, help="pipe directory of the MPS daemon (default: build/mps/pipe)")
    parser.add_argument("--log-dir", type=Path, help="log directory of the MPS daemon (default: build/mps/log)")
    args = parser.parse_args(argv)
    if args.record.exists():
        parser.exit(2, f"run_du: {args.record} already exists. Evidence is never overwritten.\n")
    try:
        spec = check_spec(json.loads(args.spec.read_text(encoding="ascii")))
        host = run_m1.Host()
        mps = run_m1.Mps(host, args.pipe_dir, args.log_dir) if spec["sharing"] == "mps" else None
        if mps is not None:
            mps.start()
        made = launch(spec, args.directory or args.record.parent, mps=mps, host=host)
    except (LaunchError, run_m1.LaunchError, OSError, ValueError) as error:
        parser.exit(2, f"run_du: {error}\n")
    args.record.write_text(json.dumps(made, indent=2, sort_keys=True) + "\n", encoding="ascii")
    for problem in made["problems"]:
        print(f"run_du: {problem}")
    return 0 if not made["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
