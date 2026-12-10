#!/usr/bin/env python3
"""Launcher of an arm under one sharing entry of the sensor's client (workshop step I-05, selector memory_paths).

One launch is one arm of one cell: a receiver, taken by name, and the consumers of its rings,
under one entry of the axis gpu_sharing and one overlap setting. The receiver staged_harness is
launched by scripts/run_m1.py, and du_gnb, the gNB of record of step I-11, by scripts/run_du.py.
Neither launcher is edited: each takes its MPS daemon as an object, and this tool hands it the
daemon of a sharing cell.

An entry is set on the sensor's client and never on the receiver, and it is read back from the
MPS control interface. Both launchers start the sensor first, wait until its CUDA context
exists, read the daemon once, and only then start the receiver. The daemon of a cell uses that
order:

  mps_default     nothing is set. The default active thread percentage and the default client
                  priority are read.
  mps_priority    the default client priority of the daemon is set to below normal and read back
                  before the sensor starts, and set to normal and read back before the receiver
                  starts. The sensor names the same priority in its environment.
  mps_thread_pct  the active thread percentage that a new client is given is set and read back
                  before the sensor starts: the default of the daemon, and that of a server that
                  exists. Before the receiver starts, the server of the sensor is read, set to
                  100 and read back, and so is the default. The sensor names the same limit in
                  its environment. A client keeps the limit it was created with.
  mps_static_sm   the daemon of the cell is started with static partitioning. One partition of
                  the device is created for the sensor and read back from the partition table,
                  the sensor names it in its environment, and the table is read again when the
                  context of the sensor exists and the receiver does not: the partition is in use.
  time_slicing    the daemon of this checkout is stopped, no daemon answers at the default
                  location, and both processes start outside any daemon.

A read that does not give what was set makes the cell a blocked cell with that reason, and it
is no run: the launcher then starts no process. A release of MPS or a device that lacks an entry
is found that way, and never runs under a silent default.

    python scripts/run_sharing.py arm --spec FILE --record FILE     one sharing-arm/v1 launch
    python scripts/run_sharing.py state                              what the daemon reads back now
    python scripts/run_sharing.py restore                            the default state, read back

The driver of the gate, tests/integration/memory_paths.py, builds the specifications and calls
launch() directly. A launch holds the host as rule G5 asks: make check-i05 and make accept-i05
take the lock. This is a tool of the study and no shared tool of the demonstration. Standard
library only. No process is started with a shell.
"""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402
from ocudu_cuda_isac.episodes.gpu_sharing import SharingError  # noqa: E402
import run_du  # noqa: E402
import run_m1  # noqa: E402

SPEC_FIELDS = ("schema", "receiver", "entry", "parameters", "arm", "setting", "launch")
NO_DAEMON = "Cannot find MPS control daemon"
STATIC_FLAG = "-S"
# What the inner specification of a receiver calls a launch outside the daemon.
OUTSIDE = {"staged_harness": "time_slicing", "du_gnb": "none"}
SENSOR_KIND = "sense_host"


class LaunchError(ValueError):
    """A specification cannot be started. The message says why."""


# ---------------------------------------------------------------- the daemon of a sharing cell
class Daemon(run_m1.Mps):
    """The MPS control daemon of the cells of one entry, with everything it was asked and what it answered."""

    def __init__(self, host, pipe_dir=None, log_dir=None, control=run_m1.MPS_CONTROL, visible=None, base_env=None):
        super().__init__(host, pipe_dir, log_dir, control, visible, base_env)
        self.mode = None
        self.cell_steps, self.steps = [], []
        self.partitions = {}
        self.device = None
        self._before_receiver = None

    # ---- exchanges
    def say(self, name, command, parse=None, expect=None, kind="read", cell=False):
        """One command of the control interface, kept with its answer."""
        status, text = self.ask(command)
        value = parse(text) if parse is not None and status == 0 else None
        made = gs.step(name, command, status, text, value, expect, kind)
        (self.cell_steps if cell else self.steps).append(made)
        return made

    def note(self, name, said, value=None, expect=None, cell=False, command=""):
        """Something that was read elsewhere than from the daemon of the cell, kept beside its exchanges."""
        made = gs.step(name, command, 0, said, value, expect)
        (self.cell_steps if cell else self.steps).append(made)
        return made

    def servers(self):
        status, text = self.ask("get_server_list")
        return run_m1.mp.parse_pids(text) if status == 0 else []

    # ---- the state a cell starts from
    def quiet(self, wait_s=20.0):
        """End the daemon of this checkout where one answers, and wait until none does."""
        if not self.alive():
            return False
        self.stop()
        deadline = self.host.now_ns() + int(wait_s * 1e9)
        while self.alive():
            if self.host.now_ns() > deadline:
                raise LaunchError(f"the MPS control daemon on {self.pipe_dir} still answers {wait_s:.0f} s after it was "
                                  "told to quit: a client holds its server")
            self.host.sleep(0.1)
        return True

    def start_static(self, wait_s=10.0):
        """Start the daemon with static partitioning. Returns (True, None), or (False, what the control said)."""
        self.pipe_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        status, text = self.host.run([self.control, "-d", STATIC_FLAG], env=dict(self.base_env, **self.env()), timeout=60)
        if status != 0:
            return False, f"{self.control} -d {STATIC_FLAG} ended with status {status}: {text.strip()[:300]}"
        deadline = self.host.now_ns() + int(wait_s * 1e9)
        while not self.alive():
            if self.host.now_ns() > deadline:
                return False, f"{self.control} -d {STATIC_FLAG} started no daemon that answers within {wait_s:.0f} s: " \
                              f"{text.strip()[:300]}"
            self.host.sleep(0.1)
        return True, None

    def system_daemon(self):
        """Whether a daemon answers at the default location, where a process outside this checkout's daemon looks."""
        env = {key: value for key, value in self.base_env.items() if key not in run_m1.MPS_ENV}
        status, text = self.host.run([self.control], text="get_server_list\n", env=env, timeout=30)
        return status == 0 and NO_DAEMON not in text, text

    def open_cell(self, entry, parameters):
        """Bring the daemon into the state that the cells of an entry start from. Returns the reason of a block, or None.

        Every cell starts from its own state of the daemon: the daemon is ended and started
        again, so that no server, no default and no partition of another cell is left.
        """
        gs.check_entry(entry, parameters)
        self.mode, self.cell_steps, self.steps, self.partitions = gs.DAEMON_MODES[entry], [], [], {}
        self._before_receiver = None
        self.quiet()
        if self.mode == "stopped":
            self.note("daemon_stopped", f"no daemon answers on {self.pipe_dir}", self.alive(), False, cell=True,
                      command="get_default_active_thread_percentage")
            answers, text = self.system_daemon()
            self.note("system_daemon", text, answers, False, cell=True, command="get_server_list, at the default location")
            return gs.verdict(self.cell_steps)[1]
        if self.mode == "static":
            started, refusal = self.start_static()
            if not started:
                self.note("static_start", refusal, False, True, cell=True, command=f"{self.control} -d {STATIC_FLAG}")
                return refusal
            self.note("static_start", "the daemon answers", True, True, cell=True, command=f"{self.control} -d {STATIC_FLAG}")
            return self._partition(parameters)
        self.start()
        self.say("default_percent", "get_default_active_thread_percentage", gs.parse_percentage, 100.0, cell=True)
        self.say("default_priority", "get_default_client_priority", gs.parse_priority,
                 0 if entry == "mps_priority" else None, cell=True)
        return gs.verdict(self.cell_steps)[1]

    def _partition(self, parameters):
        """Create the partition of the sensor, and that of the receiver where the entry names one. Read both back."""
        devices = self.devices()
        if len(devices) != 1 or not devices[0].get("uuid"):
            return f"the daemon serves {len(devices)} devices, and a partition is created on exactly one, by its UUID"
        self.device = devices[0]["uuid"]
        table = self.say("partitions_before", "lspart", gs.parse_lspart, cell=True)
        rows = (table["value"] or {}).get("devices") or []
        if table["status"] != 0 or not rows:
            # A release may list a device only once it holds a partition: one chunk is added, read and removed.
            probe = self.say("partition_probe", f"sm_partition add {self.device} 1", gs.parse_partition, kind="set", cell=True)
            table = self.say("partitions_probed", "lspart", gs.parse_lspart, cell=True)
            rows = (table["value"] or {}).get("devices") or []
            if probe["value"]:
                self.say("partition_probe_removed", f"sm_partition rm {self.device} {probe['value'].partition('/')[2]}",
                         kind="set", cell=True)
            if not rows:
                return ("the partition table of the daemon names no device: the installed release of MPS or this device "
                        f"offers no static partition. lspart answered: {' '.join(table['text'].split())[:220]!r}")
        row = rows[0]
        total = (row["free_chunks"] or 0) + (row["used_chunks"] or 0)
        try:
            chunks = gs.chunks_for(total, parameters["sensor_share_percent"])
        except SharingError as error:
            return str(error)
        wanted = [("sensor", chunks)] + ([("receiver", total - chunks)] if parameters["receiver"] == "complement" else [])
        for role, count in wanted:
            made = self.say(f"{role}_partition_add", f"sm_partition add {self.device} {count}", gs.parse_partition,
                            kind="set", cell=True)
            if not made["value"]:
                return (f"sm_partition add created no partition of {count} of {total} chunks for the {role}: "
                        f"{made['text'][:200]!r}")
            self.partitions[role] = {"id": made["value"], "chunks": count, "of": total}
        table = self.say("partitions", "lspart", gs.parse_lspart, cell=True)
        listed = {item["partition"]: item for item in (table["value"] or {}).get("partitions", [])}
        for role, made in self.partitions.items():
            found = listed.get(made["id"].partition("/")[2])
            made["multiprocessors"] = None if found is None else found["used_sm"]
            name = made["id"].partition("/")[2]
            said = f"the partition {name} is not in the table: {' '.join(table['text'].split())}" if found is None else \
                f"the partition {name} holds {found['used_chunks']} chunks and {found['used_sm']} multiprocessors"
            self.note(f"{role}_partition", said, None if found is None else found["used_chunks"], made["chunks"],
                      cell=True, command="lspart")
        return gs.verdict(self.cell_steps)[1]

    # ---- one launch
    def arm(self, entry, parameters, sensor):
        """What is set before the sensor of a launch starts. Returns the environments of the sensor and the receiver.

        What is restored before the receiver starts is kept for the reading that both launchers
        take once every consumer is ready.
        """
        if self.mode != gs.DAEMON_MODES[entry]:
            raise LaunchError(f"the daemon is in the state {self.mode}, and a cell of {entry} starts from "
                              f"{gs.DAEMON_MODES[entry]}: open the cell first")
        self.steps, self._before_receiver = [], None
        receiver_env = {}
        if entry == "time_slicing":
            self.note("daemon_stopped", f"no daemon answers on {self.pipe_dir}", self.alive(), False,
                      command="get_default_active_thread_percentage")
            return {}, receiver_env
        if entry == "mps_static_sm":
            if "receiver" in self.partitions:
                receiver_env = {gs.PARTITION_VARIABLE: self.partitions["receiver"]["id"]}
            if not sensor:
                return {}, receiver_env
            self._before_receiver = lambda: self.say("partitions_at_sensor", "lspart", gs.parse_lspart)
            return gs.sensor_environment(entry, parameters, self.partitions["sensor"]["id"]), receiver_env
        if entry == "mps_priority" and sensor:
            low, normal = parameters["sensor_priority"], parameters["receiver_priority"]
            self.say("sensor_priority_set", f"set_default_client_priority {low}", kind="set")
            self.say("sensor_priority", "get_default_client_priority", gs.parse_priority, low)

            def restore():
                self.say("receiver_priority_set", f"set_default_client_priority {normal}", kind="set")
                self.say("receiver_priority", "get_default_client_priority", gs.parse_priority, normal)
            self._before_receiver = restore
            return gs.sensor_environment(entry, parameters), receiver_env
        if entry == "mps_thread_pct" and sensor:
            limit, whole = parameters["sensor_percent"], parameters["receiver_percent"]
            for server in self.servers():
                self.say("sensor_percent_server_set", f"set_active_thread_percentage {server} {limit}", kind="set")
                self.say("sensor_percent_server", f"get_active_thread_percentage {server}", gs.parse_percentage, float(limit))
            self.say("sensor_percent_default_set", f"set_default_active_thread_percentage {limit}", kind="set")
            self.say("sensor_percent_default", "get_default_active_thread_percentage", gs.parse_percentage, float(limit))

            def restore():
                servers = self.servers()
                self.note("server_of_the_sensor", f"servers: {servers}", len(servers), 1, command="get_server_list")
                for server in servers:
                    self.say("percent_at_sensor", f"get_active_thread_percentage {server}", gs.parse_percentage, float(limit))
                    self.say("receiver_percent_set", f"set_active_thread_percentage {server} {whole}", kind="set")
                    self.say("receiver_percent", f"get_active_thread_percentage {server}", gs.parse_percentage, float(whole))
                self.say("receiver_percent_default_set", f"set_default_active_thread_percentage {whole}", kind="set")
                self.say("receiver_percent_default", "get_default_active_thread_percentage", gs.parse_percentage,
                         float(whole))
            self._before_receiver = restore
            return gs.sensor_environment(entry, parameters), receiver_env
        # Nothing is set: mps_default, and an arm without a sensor under an entry of the daemon's defaults.
        self.say("default_percent", "get_default_active_thread_percentage", gs.parse_percentage, 100.0)
        self.say("default_priority", "get_default_client_priority", gs.parse_priority,
                 0 if entry == "mps_priority" else None)
        for server in self.servers():
            self.say("server_percent", f"get_active_thread_percentage {server}", gs.parse_percentage, 100.0)
        return {}, receiver_env

    def inventory(self):
        """The reading that a launcher takes once every consumer is ready and before the receiver starts.

        What an entry restores for the receiver is done here, ahead of the reading.
        """
        restore, self._before_receiver = self._before_receiver, None
        if restore is not None:
            restore()
        return super().inventory()

    def close_arm(self, entry, sensor_pid=None):
        """After a launch: what only its record can say, and the verdict of everything that was read."""
        late, self._before_receiver = self._before_receiver, None
        if late is not None:
            # The launch ended before its launcher read the daemon, as when a sensor does not become
            # ready. What the entry set for the sensor is taken back now, and the launch is no run of it.
            late()
            self.note("before_the_receiver", "the launcher took no reading between the sensor and the receiver: what "
                      "was set for the sensor was taken back after the launch", False, True)
        if entry == "mps_static_sm" and sensor_pid is not None:
            table = next((item for item in self.steps if item["step"] == "partitions_at_sensor"), None)
            name = self.partitions["sensor"]["id"].partition("/")[2]
            rows = ((table or {}).get("value") or {}).get("partitions", [])
            mine = next((row for row in rows if row["partition"] == name), None)
            # The table was read when the context of the sensor existed and the receiver did not: the
            # sensor was the one CUDA process of the launch. Its partition is in use where the column
            # of clients holds something else than a dash. Whether the column names the process
            # identifier is kept beside it and decides nothing: the documentation does not say what
            # the column prints.
            text = "the partition table was not read" if table is None else \
                f"the partition {name} is not in the table: {' '.join(table['text'].split())}" if mine is None else \
                f"the partition {name} lists as its clients: {mine['clients_printed']!r}"
            self.note("sensor_in_its_partition", text, mine is not None and mine["in_use"], True, command="lspart")
            self.note("sensor_named_in_its_partition", "" if mine is None else mine["clients_printed"],
                      mine is not None and sensor_pid in mine["clients"], None, command="lspart")
        ok, reason = gs.verdict(self.cell_steps + self.steps)
        return {"ok": ok, "reason": reason}

    def restore_default(self):
        """After a sweep: the daemon of the default state, started again, and its defaults read back."""
        self.mode, self.cell_steps, self.steps, self.partitions, self._before_receiver = "default", [], [], {}, None
        self.quiet()
        self.start()
        self.say("default_percent", "get_default_active_thread_percentage", gs.parse_percentage, 100.0, cell=True)
        self.say("default_priority", "get_default_client_priority", gs.parse_priority, cell=True)
        found = super().inventory()
        clients = [pid for listed in found["clients"].values() for pid in listed]
        self.note("no_client", f"clients: {clients}", len(clients), 0, cell=True, command="get_client_list")
        ok, reason = gs.verdict(self.cell_steps)
        return {"ok": ok, "reason": reason, "steps": list(self.cell_steps)}


# ---------------------------------------------------------------- receivers, by name
def _staged(inner, directory, daemon, host, base_env):
    return run_m1.launch(inner, directory, host, daemon if inner["sharing"] == "mps" else None, base_env)


def _du(inner, directory, daemon, host, base_env):
    return run_du.launch(inner, directory, mps=daemon if inner["sharing"] == "mps" else None, host=host, base_env=base_env)


def _staged_processes(inner):
    return inner["producer"], [item for item in inner["consumers"] if item["kind"] == SENSOR_KIND]


def _du_processes(inner):
    consumer = inner["consumer"]
    return None, [consumer] if consumer is not None and consumer["kind"] == SENSOR_KIND else []


def _staged_pid(record):
    return next((entry["pid"] for entry in record["processes"] if entry["kind"] == SENSOR_KIND), None)


def _du_pid(record):
    return next((entry["pid"] for entry in record["processes"] if entry["kind"] == SENSOR_KIND), None)


# A receiver is taken by name. Each entry: the launcher that is called as it is, how the receiver and the
# sensors of its specification are found, and where the record of a launch names the sensor.
RECEIVERS = {
    "staged_harness": {"launch": _staged, "check": run_m1.check_spec, "processes": _staged_processes, "pid": _staged_pid,
                       "launcher": "scripts/run_m1.py"},
    "du_gnb": {"launch": _du, "check": run_du.check_spec, "processes": _du_processes, "pid": _du_pid,
               "launcher": "scripts/run_du.py"},
}


def option(command, name):
    """The value that a command line gives an option, or None."""
    words = [str(word) for word in command]
    return words[words.index(name) + 1] if name in words[:-1] else None


def arm_spec(receiver, entry, parameters, arm, setting, inner):
    return check_spec({"schema": gs.ARM_SCHEMA, "receiver": receiver, "entry": entry, "parameters": parameters, "arm": arm,
                       "setting": setting, "launch": inner})


def check_spec(spec):
    """Apply every rule of a sharing-arm/v1 specification. Raises LaunchError before anything is asked or started."""
    if not isinstance(spec, dict) or set(spec) != set(SPEC_FIELDS) or spec["schema"] != gs.ARM_SCHEMA:
        raise LaunchError(f"a launch is a {gs.ARM_SCHEMA} object with exactly " + ", ".join(SPEC_FIELDS))
    receiver, entry, arm, inner = spec["receiver"], spec["entry"], spec["arm"], spec["launch"]
    if receiver not in RECEIVERS:
        raise LaunchError(f"unknown receiver {receiver!r}: a receiver is taken by name, " + " or ".join(RECEIVERS))
    if arm not in gs.ARMS:
        raise LaunchError(f"unknown arm {arm!r}: " + ", ".join(gs.ARMS))
    try:
        gs.check_entry(entry, spec["parameters"])
        if spec["setting"] is not None:
            gs.check_setting(spec["setting"], len(gs.PHASES))
        RECEIVERS[receiver]["check"](inner)
    except (SharingError, run_m1.LaunchError, run_du.LaunchError) as error:
        raise LaunchError(str(error)) from None
    producer, sensors = RECEIVERS[receiver]["processes"](inner)
    wanted = arm in gs.SENSOR_ARMS
    if len(sensors) != (1 if wanted else 0) or (spec["setting"] is None) == wanted:
        raise LaunchError(f"the arm {arm} " + ("runs one sensor under an overlap setting" if wanted else
                                               "runs no sensor and names no overlap setting"))
    for item in ([producer] if producer is not None else []) + sensors:
        named = sorted(set(item["env"]) & set(gs.CLIENT_VARIABLES))
        if named:
            raise LaunchError(f"a process of the launch names {', '.join(named)} itself: an entry is set by this "
                              "launcher, on the sensor's client, and read back")
    if wanted:
        command, setting = sensors[0]["command"], spec["setting"]
        if option(command, "--window-phase") != setting["window_phase"] \
                or option(command, "--sensor-load") != str(setting["sensor_load"]):
            raise LaunchError(f"the sensor of the launch is not started with the overlap setting of its cell, "
                              f"--window-phase {setting['window_phase']} --sensor-load {setting['sensor_load']}: a record "
                              "names no setting that its process was not given")
    outside = inner["sharing"] != "mps"
    if outside != (entry == "time_slicing") or (outside and inner["sharing"] != OUTSIDE[receiver]):
        raise LaunchError(f"the entry {entry} and the sharing {inner['sharing']!r} of the launch disagree: only "
                          f"time_slicing starts its processes outside the daemon, as {OUTSIDE[receiver]!r}")
    return spec


def launch(spec, directory, daemon, host=None, base_env=None, receivers=None):
    """Run one arm under its entry and return its sharing-launch/v1 record.

    The daemon is in the state of the cell: Daemon.open_cell was called for the entry. Where
    something that was set does not read back before a process exists, nothing is started and the
    record says why. Where it does not read back between the sensor and the receiver, the launch
    ran, and its record says that it is no run of the entry.
    """
    receivers = receivers or RECEIVERS
    check_spec(spec)
    host = host or run_m1.Host()
    receiver, entry, parameters, arm = receivers[spec["receiver"]], spec["entry"], spec["parameters"], spec["arm"]
    inner = json.loads(json.dumps(spec["launch"]))
    base_env = {key: value for key, value in (os.environ if base_env is None else base_env).items()
                if key not in gs.CLIENT_VARIABLES}
    sensor_env, receiver_env = daemon.arm(entry, parameters, arm in gs.SENSOR_ARMS)
    record = {"schema": gs.LAUNCH_SCHEMA, "receiver": spec["receiver"], "launcher": receiver["launcher"], "entry": entry,
              "parameters": parameters, "arm": arm, "setting": spec["setting"],
              "daemon": {"mode": daemon.mode, "pipe_directory": str(daemon.pipe_dir), "partitions": dict(daemon.partitions),
                         "cell_steps": list(daemon.cell_steps), "steps": daemon.steps},
              "sensor_environment": dict(sensor_env), "receiver_environment": dict(receiver_env),
              "status": None, "readback": None, "launch": None}
    ok, reason = gs.verdict(daemon.cell_steps + daemon.steps)
    if not ok:
        # Nothing was started. What was set before the refusal is taken back.
        undo, daemon._before_receiver = daemon._before_receiver, None
        if undo is not None:
            undo()
        record.update(status="blocked", readback={"ok": False, "reason": reason})
        return record
    producer, sensors = receiver["processes"](inner)
    for item in sensors:
        item["env"].update(sensor_env)
    if receiver_env:
        if producer is None:
            raise LaunchError(f"the receiver {spec['receiver']} takes no setting of its own, and the entry names one")
        producer["env"].update(receiver_env)
    record["launch"] = made = receiver["launch"](inner, directory, daemon, host, base_env)
    record["readback"] = daemon.close_arm(entry, receiver["pid"](made) if arm in gs.SENSOR_ARMS else None)
    record["status"] = "launched" if record["readback"]["ok"] else "not_read_back"
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("arm", help="open the cell of one sharing-arm/v1 specification, run it and write its record")
    one.add_argument("--spec", required=True, type=Path)
    one.add_argument("--record", required=True, type=Path, help="new file for the sharing-launch/v1 record")
    for name, said in (("state", "print what the daemon of this checkout reads back now"),
                       ("restore", "start the daemon of the default state again and read its defaults back")):
        commands.add_parser(name, help=said)
    for command in commands.choices.values():
        command.add_argument("--pipe-dir", type=Path, help=f"default: {run_m1.DEFAULT_MPS_DIR / 'pipe'}")
        command.add_argument("--log-dir", type=Path, help=f"default: {run_m1.DEFAULT_MPS_DIR / 'log'}")
    args = parser.parse_args(argv)
    daemon = Daemon(run_m1.Host(), args.pipe_dir, args.log_dir)
    try:
        if args.command == "state":
            alive = daemon.alive()
            print(json.dumps({"alive": alive, "pipe_directory": str(daemon.pipe_dir),
                              "inventory": run_m1.Mps.inventory(daemon) if alive else None,
                              "system_daemon": daemon.system_daemon()[0]}, indent=2, sort_keys=True))
            return 0
        if args.command == "restore":
            made = daemon.restore_default()
            print(json.dumps(made, indent=2, sort_keys=True))
            return 0 if made["ok"] else 1
        if args.record.exists():
            parser.exit(2, f"run_sharing: {args.record} already exists. Evidence is never overwritten.\n")
        spec = check_spec(json.loads(args.spec.read_text(encoding="ascii")))
        refusal = daemon.open_cell(spec["entry"], spec["parameters"])
        if refusal is not None:
            made = {"schema": gs.LAUNCH_SCHEMA, "entry": spec["entry"], "status": "blocked",
                    "readback": {"ok": False, "reason": refusal}, "daemon": {"cell_steps": daemon.cell_steps}}
        else:
            made = launch(spec, args.record.parent, daemon)
        daemon.restore_default()
    except (LaunchError, SharingError, run_m1.LaunchError, run_du.LaunchError, OSError, ValueError) as error:
        parser.exit(2, f"run_sharing: {error}\n")
    args.record.write_text(json.dumps(made, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"run_sharing: {spec['entry']} {spec['arm']}: {made['status']}"
          + ("" if made["readback"]["ok"] else f": {made['readback']['reason']}") + f" ({args.record})")
    return 0 if made["status"] == "launched" else 1


if __name__ == "__main__":
    sys.exit(main())
