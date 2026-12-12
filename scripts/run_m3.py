#!/usr/bin/env python3
"""Launcher of the cells of the station: the full device and two GPU instances (workshop step I-13, selector mig_bridge).

A pass of Sprints 8.1 and 8.2. The station has two states, and each is one session:

  MIG off   the receiver and the sensor share the full device: under MPS (mps_default) and outside
            every daemon (time_slicing), as on the Spark.
  MIG on    the receiver and the sensor each run in a GPU instance of their own (mig). Each process
            is started outside every MPS daemon with the MIG UUID of the compute instance of its
            role in CUDA_VISIBLE_DEVICES, so that it sees that instance as its one device. The
            ring between the two is the ring of Sprint 3.2, which is host memory.

A change of state is made by the administrator of the station and is a host change under rule G7.
This tool changes no state: it reads the state, runs the cells of the state it finds, and prints
the commands of the declared layout for the administrator.

Nothing of a launch is written again. The cells of a session are launched by the accepted drivers
of I-05 (the staged harness) and of I-11 (the gNB of record, du_gnb), loaded as they are, through
scripts/run_sharing.py and its launchers. This tool hands them the daemon of a cell of the
station: the daemon of I-05, which in the state MIG on reads the inventory before every cell,
refuses a binding that is not the declared one, and gives each worker the UUID of its instance.
No file of an accepted step is edited.

    python scripts/run_m3.py inventory [--record FILE]   the GPU, the state of MIG and every instance, as read
    python scripts/run_m3.py layout                      the declared layout and the commands of the administrator
    python scripts/run_m3.py plan                        the cells of both states and their inputs. Launches nothing
    python scripts/run_m3.py bind                        MIG on: the binding, proven from a probe in each instance
    python scripts/run_m3.py session [--quick] [--only PART] [--again]
                                                         run the cells of the state this host is in
    python scripts/run_m3.py status                      what the sessions of this host hold

A session is a directory, results/runs/i13-<kind>-<state>-<host>, and a later call resumes it: a
part that was executed is not run again, and every attempt of a part is a new directory. --quick
is the quick check beside a session: the same parts at their smallest size, in a directory of its
own, and no row of it is a row of the gate. The gate, make accept-i13, launches nothing and reads
what the two sessions of the station left: tests/integration/mig_bridge.py.

The binding of a worker is proven before a launch. A probe of the sensing core runs in the
environment of each role and names its own device: it must see exactly one, and either the CUDA
runtime gives the UUID of the instance or the driver lists the process in its GPU instance. A
reading that names another instance is a contradiction. A session whose binding is not proven
launches nothing, and its cells are blocked cells with what was read.

The tool holds the host by rule G5 while it launches. This is a tool of the study and no shared
tool of the demonstration. Standard library only. No process is started with a shell. ASCII only.
"""

import argparse
import contextlib
import copy
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402
from ocudu_cuda_isac.episodes import mig_bridge as mb  # noqa: E402
from ocudu_cuda_isac.episodes.mig_bridge import MigError  # noqa: E402
from ocudu_cuda_isac.evaluation import host_chain as hc  # noqa: E402
from ocudu_cuda_isac.evaluation.host_chain import HostChainError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop  # noqa: E402
import host_chain as chain_tool  # noqa: E402
import run_m1  # noqa: E402
import run_sharing  # noqa: E402

RUNS = "results/runs"
SESSION_PREFIX = "i13"
SESSION_FILE, PART_FILE, ROWS_FILE, LINES_FILE = "session.json", "part.json", "source_rows.json", "lines.txt"
CELLS_FILE, PROTOCOL_FILE = "experiments/infocom_ws/cells.jsonl", "experiments/infocom_ws/protocol.json"
# Where scripts/native_core.py probe leaves the probe, inside the build of the core that a configuration names.
PROBE = ("probe", "sense_probe")
# A probe that holds its context while the process table of the driver is read. It is ended once it was read.
HELD_ROUNDS = 4000000
HELD_WAIT_S = 45.0
ENGINE_TIMEOUT_S = 3600
SHORT_STATE = {"mig_off": "off", "mig_on": "on"}
SHORT_CELL = {"demo_20mhz": "20", "ota_100mhz": "100"}
SHORT_RECEIVER = {"staged_harness": "staged", "du_gnb": "gnb"}
_UNSET = object()


class RunError(ValueError):
    """A session cannot be run as it was asked. The message says why."""


# ---------------------------------------------------------------- small things
def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, value, sort_keys=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=sort_keys, default=str) + "\n", encoding="ascii")
    return path


def write_new(path, value, sort_keys=True):
    """A record is never overwritten."""
    if Path(path).exists():
        raise RunError(f"{path} already exists. Evidence is never overwritten.")
    return write_json(path, value, sort_keys)


def read_json(path, what="the file"):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise RunError(f"cannot read {what} {path}: {error}") from None


def shown(path, root=ROOT):
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def load_module(path, name):
    """A driver of an accepted step, loaded as it is: this tool runs its cases and edits none."""
    path = Path(path)
    if not path.is_file():
        raise RunError(f"the accepted driver {path} is not a file")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def last_object(text):
    """The last line of what a tool printed that is a JSON object, or None."""
    for line in reversed((text or "").splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


def tail_of(path, lines=4, width=260):
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return []
    return [line.strip()[:width] for line in text.splitlines() if line.strip()][-lines:]


# ---------------------------------------------------------------- the machine
class Machine:
    """What the tool asks of the host beside the MPS control interface. A unit case answers through a double."""

    def smi(self, words, timeout=120):
        """One call of nvidia-smi. Returns (status, output). A host without the tool has the status 127."""
        return self.run(["nvidia-smi", *words], timeout=timeout)

    def run(self, command, env=None, timeout=120):
        try:
            done = subprocess.run([str(word) for word in command], stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, errors="replace", env=env, timeout=timeout, check=False)
            return done.returncode, done.stdout + done.stderr
        except FileNotFoundError as error:
            return 127, str(error)
        except subprocess.TimeoutExpired:
            return 124, "no answer within %d s" % timeout
        except OSError as error:
            return 126, str(error)

    def start(self, command, env, log):
        """Start one process with its output in a log. Returns it."""
        stream = open(log, "wb")
        try:
            return subprocess.Popen([str(word) for word in command], stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, env=env, start_new_session=True)
        finally:
            stream.close()

    def now(self):
        return utc_now()

    def clock(self):
        return time.monotonic()

    def sleep(self, seconds):
        time.sleep(seconds)


def read_inventory(machine, host):
    """The mig-inventory/v1 record of this host, as nvidia-smi answers now. It changes nothing of the host.

    Three questions are asked of every host. The listing of every instance, with its GPU
    instance and its memory, and the two tables of nvidia-smi mig are asked where a GPU reports
    MIG as enabled or an instance is listed.
    """
    answers = {}
    for name in mb.ALWAYS:
        status, text = machine.smi(mb.QUESTIONS[name])
        answers[name] = {"status": status, "text": text}
    first = mb.inventory_of(answers, host, machine.now())
    if first["state"] == "mig_on" or first["devices"]:
        for name in mb.QUESTIONS:
            if name not in answers:
                status, text = machine.smi(mb.QUESTIONS[name])
                answers[name] = {"status": status, "text": text}
        return mb.inventory_of(answers, host, machine.now())
    return first


def clean_environment(base=None, extra=None):
    """The environment of a process of this tool: no MPS daemon, no setting of an MPS client and no source path."""
    env = dict(os.environ if base is None else base)
    for name in run_m1.MPS_ENV + run_m1.CLIENT_ENV + tuple(gs.CLIENT_VARIABLES) + ("PYTHONPATH",):
        env.pop(name, None)
    env.update(extra or {})
    return env


def probe_once(machine, probe, env, log):
    """What the probe says of its own device in an environment: (its sense-probe/v1 object or None, its status)."""
    status, text = machine.run([probe, "--device", "0"], env=env, timeout=900)
    Path(log).write_text(text, errors="replace")
    return last_object(text), status


def prove(machine, binding, inventory, probe, directory, base_env=None, wait_s=HELD_WAIT_S):
    """The mig-binding-proof/v1 record of a binding: a probe in the environment of each role, and the process table.

    For each role the probe runs once and prints what the CUDA runtime says of the one device it
    sees. It is then started a second time with many rounds, so that its context exists while
    the process table of the driver is read, and is ended when the table named it or the wait is
    over. Nothing here starts a worker of a cell.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    parts = []
    for role in mb.ROLES:
        device = binding[role]
        env = clean_environment(base_env, {mb.VARIABLE: device["uuid"]})
        report, status = probe_once(machine, probe, env, directory / f"probe-{role}.log")
        rows, where, pid, read = None, None, None, 0
        process = machine.start([probe, "--device", "0", "--rounds", str(HELD_ROUNDS)], env,
                                directory / f"probe-{role}-held.log")
        try:
            pid = process.pid
            deadline = machine.clock() + wait_s
            while process.poll() is None and machine.clock() < deadline:
                answered, text = machine.smi(mb.QUESTIONS["query"])
                found, source = mb.processes_of(text if answered == 0 else None, None)
                table = None
                if not any(row["pid"] == pid for row in found):
                    # The listing did not name it: the table of nvidia-smi without an option is read as well.
                    listed, table = machine.smi(())
                    more, other = mb.processes_of(None, table if listed == 0 else None)
                    if any(row["pid"] == pid for row in more) or not found:
                        found, source = more, other
                read += 1
                rows, where = found, source
                (directory / f"process-table-{role}.txt").write_text((text if answered == 0 else "") + (table or ""),
                                                                      errors="replace")
                if any(row["pid"] == pid for row in found):
                    break
                machine.sleep(0.5)
        finally:
            if process.poll() is None:
                process.kill()
            try:
                process.wait(timeout=20)
            except Exception:  # a probe that does not end is left: it holds no cell
                pass
        others = [item["uuid"] for item in inventory["devices"] if item["uuid"] != device["uuid"]]
        part = mb.judge_probe(role, device, binding["gpu"]["uuid"], others, report, rows, pid)
        part.update(probe_status=status, process_table={"read_from": where, "readings": read,
                                                        "rows": [row for row in rows or [] if row["pid"] == pid]})
        parts.append(part)
    return mb.proof_of(binding, parts)


def full_device_reading(machine, inventory, probe, directory, base_env=None):
    """MIG off: whether the CUDA runtime names the GPU by the UUID that nvidia-smi prints. A reading, and no check.

    The comparison of the two forms of a UUID is what the proof of a binding rests on in the
    state MIG on. It is read once on the full device, where nothing depends on it, so that a
    difference of the two forms is known before the state is changed.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    report, status = probe_once(machine, probe, clean_environment(base_env), directory / "probe-full-device.log")
    seen = (report or {}).get("device") or {}
    listed = [gpu["uuid"] for gpu in inventory["gpus"] if gpu["uuid"]]
    same = mb.uuid_hex(seen.get("uuid")) is not None and mb.uuid_hex(seen.get("uuid")) in {mb.uuid_hex(u) for u in listed}
    return {"probe_status": status, "device_seen": seen or None, "gpus": listed, "cuda_names_the_gpu_as_nvidia_smi": same,
            "said": (f"the CUDA runtime names the device {seen.get('name')} as {seen.get('uuid')}, "
                     + ("the digits of the UUID that nvidia-smi prints" if same else
                        f"and nvidia-smi prints {', '.join(listed) or 'no UUID'}: the two forms differ")
                     + f"; the process saw {seen.get('devices')} device(s)") if seen else
            "the probe printed no report of its device (probe-full-device.log)"}


# ---------------------------------------------------------------- the daemon of a cell of the station
class Station(run_sharing.Daemon):
    """The daemon of a sharing cell on the station: the daemon of I-05, with the state of MIG read at every cell.

    With MIG off it is the daemon of I-05, and every cell keeps the state of MIG that was read
    before it. With MIG on a cell is launched in the mode of time_slicing: the daemon of this
    checkout is stopped, none answers at the default location, the inventory is read again and
    must give the binding of the session, and the environment of the launcher names the instance
    of the receiver. Both accepted launchers build the environment of a process from that of the
    launcher and from what the process adds, and a launch adds the instance of the sensor to the
    sensor alone. So the receiver and every other process of an arm see the instance of the
    receiver, and the sensor sees its own. release() takes the name out of the environment again.
    """

    def __init__(self, host, pipe_dir=None, log_dir=None, machine=None, node=None, state="mig_off", binding=None,
                 layout=None, **more):
        super().__init__(host, pipe_dir, log_dir, **more)
        self.machine, self.node, self.state = machine or Machine(), node or platform.node(), state
        self.binding, self.layout = binding, layout
        self._saved = _UNSET
        if (binding is not None) != (state == "mig_on"):
            raise RunError("a daemon of the state MIG on names the binding of its session, and no other does")

    def open_cell(self, entry, parameters):
        self.release()
        if self.binding is not None and entry != "time_slicing":
            raise run_sharing.LaunchError(f"with MIG on a cell is launched outside every MPS daemon, in the mode of "
                                          f"time_slicing, and not as {entry}")
        refusal = super().open_cell(entry, parameters)
        found = read_inventory(self.machine, self.node)
        self.note("mig_state", mb.inventory_said(found)[:500], found["state"], self.state, cell=True,
                  command="nvidia-smi --query-gpu=index,mig.mode.current,mig.mode.pending, and nvidia-smi -L")
        if self.binding is not None:
            stated = {role: self.binding[role]["uuid"] for role in mb.ROLES}
            try:
                said, value = mb.binding_said(mb.check_binding(stated, found, self.layout)), stated
            except MigError as error:
                said, value = str(error), None
            self.note("instances", said, value, stated, cell=True,
                      command="nvidia-smi -L, nvidia-smi -q, nvidia-smi mig -lgi and -lci, against the declared layout")
        refusal = refusal or gs.verdict(self.cell_steps)[1]
        if refusal is None and self.binding is not None:
            self._saved = os.environ.get(mb.VARIABLE)
            os.environ[mb.VARIABLE] = self.binding["receiver"]["uuid"]
        return refusal

    def arm(self, entry, parameters, sensor):
        sensor_env, receiver_env = super().arm(entry, parameters, sensor)
        if self.binding is None:
            return sensor_env, receiver_env
        given = os.environ.get(mb.VARIABLE)
        self.note("receiver_environment",
                  f"the launcher holds {mb.VARIABLE}={given}: the receiver and every process of the arm that names no "
                  "device of its own are started with it", given, self.binding["receiver"]["uuid"],
                  command=f"the environment of the launcher, {mb.VARIABLE}")
        if sensor:
            sensor_env = dict(sensor_env, **{mb.VARIABLE: self.binding["sensor"]["uuid"]})
            self.note("sensor_environment", f"the sensor is started with {mb.VARIABLE}={sensor_env[mb.VARIABLE]}",
                      sensor_env[mb.VARIABLE], self.binding["sensor"]["uuid"],
                      command=f"the environment that the launch adds to the sensor, {mb.VARIABLE}")
        return sensor_env, receiver_env

    def release(self):
        """Take the instance of the receiver out of the environment of the launcher again."""
        if self._saved is _UNSET:
            return
        if self._saved is None:
            os.environ.pop(mb.VARIABLE, None)
        else:
            os.environ[mb.VARIABLE] = self._saved
        self._saved = _UNSET

    def restore_default(self):
        """After a part. MIG off: the default state of I-05, read back. MIG on: no daemon, since none serves an instance."""
        self.release()
        if self.binding is None:
            return dict(super().restore_default(), left="the daemon of this checkout in its default state")
        self.mode, self.cell_steps, self.steps, self.partitions, self._before_receiver = "stopped", [], [], {}, None
        self.quiet()
        self.note("daemon_stopped", f"no daemon answers on {self.pipe_dir}", self.alive(), False, cell=True,
                  command="get_default_active_thread_percentage")
        ok, reason = gs.verdict(self.cell_steps)
        return {"ok": ok, "reason": reason, "steps": list(self.cell_steps), "left": "no MPS daemon of this checkout"}


# ---------------------------------------------------------------- the lines of a part
class Lines:
    """The checks of a part, one PASS or FAIL line each, and NOTE lines that grade nothing.

    The checks of a case that an accepted driver runs are kept one by one and said in one line:
    accepted() folds them. A check that fails is never folded, and the notes that an accepted
    case makes behind a failed check are printed with it.
    """

    def __init__(self, index=mb.INDEX, say=print):
        self.index, self.say = index, say
        self.results, self.lines, self.notes = [], [], []
        self._folded, self._failed = None, False

    def _line(self, kind, said):
        text = f"{kind}  {gs.printable(said)}"
        self.lines.append(text)
        self.say(text)

    def check(self, case, name, passed, detail):
        detail = gs.printable(str(detail))
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        if passed and self._folded is not None:
            self._folded.append(name)
            return True
        self._failed = self._failed or (not passed and self._folded is not None)
        self._line("PASS" if passed else "FAIL", f"{self.index} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, text):
        if self._folded is not None:
            self.notes.append({"case": case, "note": gs.printable(str(text))})
            if not self._failed:
                return
        self._line("NOTE", f"{self.index} {case} {text}")

    @contextlib.contextmanager
    def accepted(self, case, what):
        self._folded, self._failed, before = [], False, len(self.results)
        try:
            yield
        finally:
            names, self._folded, self._failed = self._folded, None, False
            total = len(self.results) - before
            if names:
                said = ", ".join(names)
                self._line("PASS", f"{self.index} {case} accepted case: {len(names)} of {total} checks of {what} passed"
                                   + (f", {said}" if len(said) <= 260 else ""))

    def failed(self):
        return [item for item in self.results if not item["passed"]]


class View:
    """The checks that an accepted driver makes, under the names of this step.

    A case is said under the name of its part, and a launch mode under the entry of the family
    that the mode runs in the state of the session: with MIG on the cases of time_slicing are
    the cases of mig.
    """

    def __init__(self, lines, part, names=None):
        self.lines, self.part, self.names, self.made = lines, part, dict(names or {}), 0
        self._case = None

    def named(self, case):
        return f"{self.part} {self._case or self.names.get(case, case)}"

    def check(self, case, name, passed, detail):
        # Inside under() an accepted driver names its own cases: its checks are checks of the case of this step.
        label = name if self._case is None or self._case == case else f"{case} {name}"
        self.made += 1
        return self.lines.check(self.named(case), label, passed, detail)

    def note(self, case, text):
        self.lines.note(self.named(case), text)

    @contextlib.contextmanager
    def under(self, case, what):
        """Every check that an accepted driver makes inside is a check of one case of this step, folded."""
        self._case = case
        try:
            with self.lines.accepted(f"{self.part} {case}", what):
                yield
        finally:
            self._case = None

    def guarded(self, case, action, directory, default=None):
        """An unexpected fault fails its case and keeps the cases behind it. A case that made no check failed."""
        before = self.made
        try:
            return action()
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            name = f"driver-error-{case}.txt"
            (Path(directory) / name).write_text(traceback.format_exc())
            self.check(case, "driver", False, f"{type(error).__name__}: {error} ({name})")
            return default
        finally:
            if self.made == before:
                self.check(case, "driver", False, "the case produced no check")

    def passed(self, *cases):
        """Whether each of the cases made a check and none of their checks failed."""
        for case in cases:
            mine = [item for item in self.lines.results if item["case"] == self.named(case)]
            if not mine or not all(item["passed"] for item in mine):
                return False
        return True


# ---------------------------------------------------------------- what a part reads, without a build
def overlay_of(listing, named):
    """The overlay that a gate of the short chain gives a frozen configuration: its file and the keys it sets."""
    gate = next((gate for gate in listing["gates"] if gate["id"] == named["gate"]), None)
    for step in (gate or {}).get("steps", []):
        if "overlay" in step and step["overlay"]["name"] == named["name"]:
            return step["overlay"]
    raise RunError(f"the list of the short chain holds no overlay {named['name']} in a gate {named['gate']}: the cells "
                   "of the station take the overlays that I-12 accepted")


def passed_gate(root, host, listing, name):
    """The attempt in which a gate of the short chain passed on this host, as the list defines the gate now."""
    path = chain_tool.chain_directory(root, host) / chain_tool.STATE_FILE
    if not path.is_file():
        raise RunError(f"this host holds no chain of I-12: {shown(path, root)} does not exist. The cells of the station "
                       "are launched behind the short chain: python scripts/host_chain.py status")
    state = hc.load_json(path, "the state of the chain")
    gate = next((gate for gate in listing["gates"] if gate["id"] == name), None)
    found = None if gate is None else hc.passed_attempt(state, gate)
    if found is None:
        raise RunError(f"the gate {name} of the short chain has not passed on this host as the list defines it now: "
                       "python scripts/host_chain.py status")
    return Path(root) / found["directory"]


def resolver(root, profile, listing, lenient=False):
    """What fills a placeholder of an overlay on a host. lenient leaves the attempt of a gate unresolved, for a plan."""
    def value(name, argument):
        if name == "passed":
            try:
                return str(passed_gate(root, profile["host"], listing, argument))
            except (RunError, HostChainError):
                if lenient:
                    return "{passed:%s}" % argument
                raise
        if name == "root":
            return str(root)
        if name == "host":
            return profile["host"]
        if name == "profile":
            return str(hc.profile_value(profile, argument))
        raise HostChainError(f"nothing fills {{{name}}} in a session of {mb.INDEX}")
    return value


def host_config(frozen, overlay, profile, resolve):
    """A frozen configuration with the values of a host: (the configuration, every key that changed).

    The rules are those of the short chain. The profile of the reference host states what the
    frozen files hold, and a rule that names an attempt of the chain is left out there: the
    reference host holds no chain, and its runs of record are found by their verdicts.
    """
    rules = dict(overlay["set"])
    if profile["role"] == "reference":
        rules = {key: value for key, value in rules.items() if not (isinstance(value, str) and "{" in value)}
    if not rules:
        return copy.deepcopy(frozen), []
    return hc.overlay(frozen, rules, profile, lambda word: hc.fill(word, resolve))


def part_cells(study, kind, state, cells, receiver, cell_profile, sharing, slots):
    """The cells of one part: those of both states with their pairs, and those of this state as the driver finds them."""
    every = mb.cells_of(cells, study, cell_profile, receiver, kind)
    pairs = mb.check_pairs(every, study["base"], workshop.check_pair, quick=kind == "quick")
    offered = gs.settings_of(sharing, slots)
    launch, names, mine = {}, {}, []
    for mode, made in mb.launch_of(study, kind, state).items():
        for setting in made["settings"]:
            if gs.check_setting(setting, slots) not in offered:
                raise RunError(f"the study launches {made['entry']} under {gs.setting_name(setting)}, which the sharing "
                               "record does not hold")
        launch[mode], names[mode] = made["settings"], made["entry"]
        mine += [cell for cell in every if cell["run"]["axes"]["gpu_sharing"] == made["entry"]]
    return {"every": every, "pairs": pairs, "launch": launch, "names": names, "cells": mine,
            "views": [mb.launch_view(cell) for cell in mine]}


def staged_inputs(study, kind, state, profile, listing, cells, resolve, scratch=None):
    """What the part of the staged harness reads before a build: the drivers, the configurations and the cells."""
    item = study["receivers"]["staged_harness"]
    if len(item["cells"]) != 1:
        raise RunError("the staged harness is launched at one cell: the one at which I-05 accepted it")
    cell_profile = item["cells"][0]
    try:
        mp = load_module(ROOT / item["driver"], "memory_paths_accepted_driver")
        frozen_path = ROOT / (item["config"] if kind == "session" else item["quick_config"])
        frozen = mp.load_config(frozen_path)
        if frozen["cell"] != cell_profile or frozen["receiver"] != "staged_harness":
            raise RunError(f"{shown(frozen_path)} is the configuration of {frozen['receiver']} at {frozen['cell']}")
        driver = mp.load_driver(ROOT / frozen["pacing_driver"])
        overlay = overlay_of(listing, item["overlay"])
        if overlay["of"] != frozen["pacing_config"]:
            raise RunError(f"the overlay {overlay['name']} of the chain is of {overlay['of']}, and the staged harness "
                           f"reads {frozen['pacing_config']}")
        accepted = read_json(ROOT / frozen["pacing_config"], "the accepted configuration")
        hosted, changes = host_config(accepted, overlay, profile, resolve)
        pacing = mp.merged(hosted, frozen["pacing_overrides"])
        # The configuration of the accepted driver is checked by that driver, from a file.
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(scratch or temporary) / "pacing-config.json"
            write_json(target, pacing, sort_keys=False)
            pacing = driver.load_config(target)
        slots = read_json(ROOT / "configs" / "cells" / f"{cell_profile}.json", "the registered cell")["tdd"]["ul_slots"]
        sharing = gs.load_sharing(ROOT / frozen["sharing"], len(slots))
        made = part_cells(study, kind, state, cells, "staged_harness", cell_profile, sharing, len(slots))
    except (RunError, MigError):
        raise
    except (ValueError, OSError, KeyError) as error:
        raise RunError(f"the inputs of the staged harness do not resolve: {type(error).__name__}: {error}") from None
    made.update(memory_paths=mp, driver=driver, frozen=frozen, frozen_path=frozen_path, pacing=pacing, changes=changes,
                overlay=overlay, sharing=sharing, slots=slots, cell=cell_profile)
    return made


def du_inputs(study, kind, state, profile, listing, cells, protocol, resolve, cell_profile, scratch=None):
    """What a part of the gNB of record reads before a build: the drivers, the profile at its cell and the cells."""
    from ocudu_cuda_isac.episodes import du_grants as dg
    from ocudu_cuda_isac.episodes import split_profiles as sp

    item = study["receivers"]["du_gnb"]
    try:
        spd = load_module(ROOT / item["driver"], "split_profiles_accepted_driver")
        frozen_path = ROOT / (item["config"] if kind == "session" else item["quick_config"])
        frozen = spd.load_config(frozen_path)
        overlay = overlay_of(listing, item["overlay"])
        if overlay["of"] != item["config"]:
            raise RunError(f"the overlay {overlay['name']} of the chain is of {overlay['of']}, and the gNB of record "
                           f"reads {item['config']}")
        config, changes = host_config(frozen, overlay, profile, resolve)
        # The configuration is checked by the accepted driver, from a file that keeps the order of its keys.
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(scratch or temporary) / "split-profiles-config.json"
            write_json(target, config, sort_keys=False)
            config = spd.load_config(target)
        grants = spd.load_driver(ROOT / config["grants_driver"], spd.GRANTS_NAMES, "du_grants")
        soak = spd.load_driver(ROOT / config["soak_driver"], spd.SOAK_NAMES, "du_soak")
        sharing_driver = spd.load_driver(ROOT / config["sharing_driver"], spd.SHARING_NAMES, "memory_paths")
        accepted = dg.load_profile(ROOT / config["accepted_profile"])
        chosen = next((cell for cell in config["cells"] if cell["cell"] == cell_profile), None)
        if chosen is None:
            raise RunError(f"{shown(frozen_path)} holds no cell {cell_profile}")
        cell = dict(chosen, soak_config=spd.soak_config(config, chosen, soak))
        cell["setup"] = setup = soak.resolve(cell["soak_config"])
        launched = setup["profile"]
        cell["record"] = record = spd.read_json(setup["cell_file"], "the registered cell")
        cell["facts"] = sp.check_at_cell(launched, record, accepted)
        sp.check_base_grant(launched, record, spd.read_json(ROOT / launched["grant_set"]["base_grant"], "the base grant"))
        slots = record["tdd"]["ul_slots"]
        if list(config["window"]["slots"]) != list(slots) or config["window"]["period_slots"] != len(record["tdd"]["pattern"]):
            raise RunError(f"the window of the accepted configuration is not the uplink slots of a TDD period of "
                           f"{cell_profile}: {slots} of {len(record['tdd']['pattern'])}")
        sharing = gs.load_sharing(ROOT / config["sharing"], len(slots))
        if sp.RECEIVER not in sharing["receivers"]:
            raise RunError(f"the sharing record does not name the receiver {sp.RECEIVER}")
        made = part_cells(study, kind, state, cells, "du_gnb", cell_profile, sharing, len(slots))
    except (RunError, MigError):
        raise
    except (ValueError, OSError, KeyError) as error:
        raise RunError(f"the inputs of the gNB of record at {cell_profile} do not resolve: {type(error).__name__}: "
                       f"{error}") from None
    cell.update(profile=launched, launch=made["launch"], planned=made["views"], pairs=made["pairs"],
                sharing_record=sharing, tolerant=False)
    made.update(split_profiles=spd, config=config, frozen_path=frozen_path, changes=changes, overlay=overlay,
                sharing=sharing, slots=slots, cell=cell_profile, item=cell,
                state={"grants": grants, "soak": soak, "sharing": sharing_driver, "accepted": accepted,
                       "protocol": protocol, "cells": [cell], "config": config, "only": cell_profile,
                       "known": [entry["cell"] for entry in config["cells"]]})
    return made


# ---------------------------------------------------------------- the engine of a sensor in its instance
def instance_engine(ctx, artifact_dir, artifact_sha256, core_build, log_dir):
    """The engine of an artifact, built in the GPU instance of the sensor. Returns what the row of a cell names of it.

    An engine names the device it was built on, and the core loads it on that device alone. The
    engines of the protocol draft were built on the full device, so the sensor of a GPU instance
    is given an engine that was built there, from the same frozen artifact. It is built once in
    a session and kept in it. A build that does not end with an engine fails the part with the
    end of its log: whether TensorRT refused the instance is read there and assumed nowhere.
    """
    uuid = ctx.binding["sensor"]["uuid"]
    name = f"{artifact_sha256[:16]}-{(mb.uuid_hex(uuid) or 'instance')[:8]}"
    home = ctx.directory / "engines"
    kept = sorted(home.glob(f"{name}.*/engine/engine.json")) if home.is_dir() else []
    for manifest in kept:
        built = read_json(manifest, "the engine record")
        if built.get("artifact_sha256") == artifact_sha256:
            return engine_facts(manifest.parent, built, uuid, reused=True)
    number = 1 + len(list(home.glob(f"{name}.*"))) if home.is_dir() else 1
    out = home / f"{name}.{number}"
    out.mkdir(parents=True)
    log = Path(log_dir) / f"engine-{name}.{number}.log"
    status = ctx.site.run([ctx.site.python(ctx.root), ctx.root / "scripts" / "native_core.py", "engine", "--artifact",
                           artifact_dir, "--output-dir", out, "--build-dir", core_build], log,
                          env=ctx.environment({mb.VARIABLE: uuid}), timeout=ENGINE_TIMEOUT_S, cwd=ctx.root)
    manifest = out / "engine" / "engine.json"
    if status != 0 or not manifest.is_file():
        said = tail_of(out / "sense-engine.log") or tail_of(log)
        raise RunError(f"the engine of the artifact {artifact_sha256[:16]} was not built in the instance of the sensor, "
                       f"{uuid}: scripts/native_core.py engine ended with status {status} ({shown(log, ctx.home)}). "
                       + " | ".join(said))
    built = read_json(manifest, "the engine record")
    if built.get("artifact_sha256") != artifact_sha256:
        raise RunError(f"the engine in {shown(out, ctx.home)} names the artifact {str(built.get('artifact_sha256'))[:16]}")
    return engine_facts(manifest.parent, built, uuid, reused=False)


def engine_facts(engine_dir, built, uuid, reused):
    return {"engine_dir": str(engine_dir), "sha256": built.get("sha256"), "artifact_sha256": built.get("artifact_sha256"),
            "device": built.get("device"), "library": built.get("library"), "precision": built.get("precision"),
            "built_in_instance": uuid, "built_for_this_session": True, "reused_in_this_session": reused}


# ---------------------------------------------------------------- the two receivers
def run_staged(ctx, part, attempt, lines):
    """One attempt of the part of the staged harness: the cases of I-05 on the cells of this state.

    The accepted driver of I-05 is loaded as it is. Its cases build, control and schedule run on
    an overlay of its frozen configuration, and its case of an entry runs for every launch mode
    of the state, with the daemon of the station. No parity case and no entry of another kind.
    """
    import native_adapter
    import native_core

    found = staged_inputs(ctx.study, ctx.kind, ctx.state, ctx.profile, ctx.listing, ctx.cells, ctx.resolve, attempt)
    mp, driver, pacing, frozen = found["memory_paths"], found["driver"], found["pacing"], found["frozen"]
    adapter = native_adapter.verified_receipt(ROOT / pacing["adapter_build"])
    core = native_core.verified_receipt(ROOT / pacing["core_build"])
    if core["device"] != "cuda":
        raise RunError("the build of the core is for the host twin. Build the device: make core-build")
    s36_run = ctx.sense_core_run(lambda: mp.s36_run_of(frozen))
    from ocudu_cuda_isac.episodes import presence_head as split
    from ocudu_cuda_isac.sensing import cusense, obs, presence

    write_json(attempt / "adapter-receipt.json", adapter)
    write_json(attempt / native_core.RECEIPT, core)
    write_json(attempt / "overlay.json", {"of": found["overlay"]["of"], "name": found["overlay"]["name"],
                                          "changes": found["changes"]})
    view = View(lines, part["name"], found["names"])
    rows, engine, restore = [], None, None
    # The driver and its readers stay off the CPUs of the receiver, as in the gate of I-05.
    before = os.sched_getaffinity(0)
    tools = [cpu for cpu in run_m1.parse_cpus(pacing["cpus"]["tools"]) if cpu in before]
    if tools:
        os.sched_setaffinity(0, tools)
    # The accepted driver names a run by the directory it writes its plans into.
    harness = attempt / part["run"]
    harness.mkdir()
    setup = driver.Setup(pacing, harness, adapter, core, False)
    daemon = ctx.daemon(setup.host, ROOT / pacing["mps"]["pipe_dir"], ROOT / pacing["mps"]["log_dir"])
    state = {"driver": driver, "config": frozen, "record": found["sharing"], "daemon": daemon, "launch": found["launch"],
             "cells": found["views"], "pairs": found["pairs"], "window_slots": found["slots"], "daemon_states": {},
             "study_host": None, "readers": {"cusense": cusense, "obs": obs, "presence": presence}}

    def build():
        with view.under("build", "the build case of Sprint 4.1"):
            driver.run_build(setup, view)
        path, said = mp.study_host(core)
        state["study_host"] = path
        view.check("build", "study sensor", said.get("reads_the_device") is True,
                   f"{gs.TOOL} lies beside sense_host in {core['build_dir']}, names the sources "
                   f"{core['sources_sha256'][:16]} of that build and asks the CUDA runtime what its own context sees")

    def control():
        with view.under("control", "the control case of Sprint 4.1"):
            return driver.run_control(setup, view, s36_run, None, cusense, presence, split)

    def sensor():
        made = instance_engine(ctx, setup.artifact_dir, setup.artifact.sha256, ROOT / pacing["core_build"], attempt)
        setup.engine_dir = Path(made["engine_dir"])
        view.check("sensor", "engine", True, engine_said(made))
        return made

    def schedule():
        with view.under("schedule", "the schedule case of Sprint 4.1"):
            return driver.run_schedule(setup, view)

    try:
        view.guarded("build", build, attempt)
        if view.passed("build"):
            view.guarded("control", control, attempt)
        if view.passed("build", "control") and ctx.binding is not None:
            engine = view.guarded("sensor", sensor, attempt)
        ready = view.passed("build", "control") and (ctx.binding is None or view.passed("sensor"))
        if ready:
            view.guarded("schedule", schedule, attempt)
        if ready and view.passed("schedule"):
            (harness / "arms").mkdir()
            for mode in found["launch"]:
                ctx.say_entry(view, mode, found["names"][mode])
                view.guarded(mode, lambda mode=mode: mp.run_entry(view, setup, state, mode, rows), attempt)
    finally:
        restore = ctx.restore(view, daemon, attempt)
        os.sched_setaffinity(0, before)
    return {"rows": rows, "cells": found["cells"], "pairs": found["pairs"], "engine": engine, "restore": restore,
            "launch_root": shown(harness / "arms", attempt), "daemon_states": state["daemon_states"],
            "inputs": {shown(found["frozen_path"]): hc.digest(found["frozen_path"]),
                       frozen["pacing_config"]: hc.digest(ROOT / frozen["pacing_config"]),
                       frozen["sharing"]: hc.digest(ROOT / frozen["sharing"])},
            "control_run": str(s36_run)}


def run_du(ctx, part, attempt, lines):
    """One attempt of a part of the gNB of record: the cases of I-11 that a sharing cell needs, at one cell.

    The accepted driver of I-11 is loaded as it is, with the drivers it loads. Its build case,
    the grant set and the stimulus of the cell, the sensor of the cell and its case of an entry
    run, on an overlay of its frozen configuration and with the daemon of the station. The checks
    of Sprint 5.1, the arms of I-04 and the census are those of the chain and are not repeated.
    """
    import native_adapter
    import native_core
    import native_du
    from ocudu_cuda_isac.episodes import du_grants as dg
    from ocudu_cuda_isac.episodes import split_profiles as sp

    found = du_inputs(ctx.study, ctx.kind, ctx.state, ctx.profile, ctx.listing, ctx.cells, ctx.protocol, ctx.resolve,
                      part["cell"], attempt)
    spd, config, cell, state = found["split_profiles"], found["config"], found["item"], found["state"]
    receipt = native_du.verified_receipt(ROOT / config["du_build"])
    adapter = native_adapter.verified_receipt(ROOT / config["adapter_build"])
    core = native_core.verified_receipt(ROOT / config["core_build"])
    dg.check_build(cell["profile"], receipt)
    write_json(attempt / "du-receipt.json", receipt)
    write_json(attempt / "overlay.json", {"of": found["overlay"]["of"], "name": found["overlay"]["name"],
                                          "changes": found["changes"]})
    host = run_m1.Host()
    daemon = ctx.daemon(host, ROOT / config["mps"]["pipe_dir"], ROOT / config["mps"]["log_dir"])
    state.update(run_id=part["run"], host=host, daemon=daemon, daemon_states={}, tools={})
    cell["short"] = str(cell["facts"]["bandwidth_mhz"])
    cell["out"] = attempt / cell["cell"]
    setup, launched, grants_config = cell["setup"], cell["profile"], cell["setup"]["grants_config"]
    view = View(lines, part["name"], found["names"])
    rows, engine, restore = [], None, None

    def build():
        with view.under("build", "the build case of Sprint 5.1"):
            built = state["grants"].run_build(view, grants_config, launched, receipt, attempt)
        setup["facts"] = dg.check_build(launched, receipt)
        path, said = state["sharing"].study_host(core)
        state["tools"].update(obs_tail=Path(adapter["executables"]["obs_tail"]["path"]),
                              sense_host=Path(core["executables"]["sense_host"]["path"]))
        state["tools"][gs.TOOL] = path
        view.check("build", "tools", all(tool.is_file() for tool in state["tools"].values()) and core["device"] == "cuda",
                   f"du_gnb {built['facts']['sha256'][:12]} is the binary of {launched['profile_id']}; obs_tail "
                   f"{adapter['executables']['obs_tail']['sha256'][:12]}, sense_host "
                   f"{core['executables']['sense_host']['sha256'][:12]} and {gs.TOOL} verify against their receipts, and "
                   f"{gs.TOOL} names the sources {core['sources_sha256'][:16]} of its build")

    def declared():
        with view.under("set", "the grant set and the stimulus of Sprint 5.1"):
            members, stores = state["grants"].run_grant_set(view, grants_config, launched, receipt, cell["out"])
            stimuli = state["grants"].run_stimulus(view, grants_config, launched, receipt, members, stores, cell["out"]) \
                if stores else None
        count = sp.check_grant_set(launched, spd.read_json(cell["out"] / "grant_set.json", "the generated grant set"))
        view.check("set", "at its cell", bool(stores) and bool(stimuli),
                   f"the generated set names the profile {launched['profile_id']} and the cell {cell['cell']}, and its "
                   f"{count} members are the declared set of that profile")
        if stores and stimuli:
            cell.update(members=members, stimuli=stimuli, tb_bytes=[len(member.grant.tb) for member in members],
                        tb_paths=[Path(store.directory).resolve() / "tb.bin" for store in stores])

    def sensor():
        made = spd.resolve_sensor(config, cell, state)
        said = f"the sensor beside the gNB at {cell['cell']} is {made['said']}"
        built = None
        if ctx.binding is not None:
            built = instance_engine(ctx, made["artifact_dir"], made["artifact_sha256"], ROOT / config["core_build"], attempt)
            made = dict(made, engine_dir=Path(built["engine_dir"]), engine_sha256=built["sha256"])
            said += ". " + engine_said(built)
        cell["sensor_made"] = made
        setup.update(tools=state["tools"], sensor=made, host=host, mps=daemon)
        view.check("sensor", "engine", True, said)
        return built

    try:
        view.guarded("build", build, attempt)
        if view.passed("build"):
            cell["out"].mkdir()
            view.guarded("set", declared, attempt)
        if view.passed("build", "set"):
            engine = view.guarded("sensor", sensor, attempt)
        if view.passed("build", "set", "sensor"):
            for mode in cell["launch"]:
                ctx.say_entry(view, mode, found["names"][mode])
                view.guarded(mode, lambda mode=mode: spd.run_entry(view, state, cell, mode, rows), attempt)
    finally:
        restore = ctx.restore(view, daemon, attempt)
    return {"rows": rows, "cells": found["cells"], "pairs": found["pairs"], "engine": engine, "restore": restore,
            "launch_root": shown(cell["out"], attempt), "daemon_states": state["daemon_states"],
            "inputs": {shown(found["frozen_path"]): hc.digest(found["frozen_path"]),
                       config["sharing"]: hc.digest(ROOT / config["sharing"]),
                       shown(ROOT / grants_config["profile"]): hc.digest(ROOT / grants_config["profile"])},
            "control_run": None}


def engine_said(made):
    device = made.get("device") or {}
    return (f"the engine {str(made['sha256'])[:16]} of the artifact {str(made['artifact_sha256'])[:16]} was "
            + ("built earlier in this session" if made["reused_in_this_session"] else "built")
            + f" in the instance of the sensor, {made['built_in_instance']}, on {device.get('name')} as the CUDA "
            f"runtime names it there ({device.get('uuid')}): an engine names the device it was built on")


RUNNERS = {"staged_harness": run_staged, "du_gnb": run_du}


def probe_of(root, study):
    """The probe of the sensing core, in the build of the core that the frozen configurations of the study name.

    No build directory is named here. Each receiver of the study names a frozen configuration, that of
    the staged harness through its pacing configuration, and each of them names the build of the core.
    """
    builds = {}
    for name, item in sorted(study["receivers"].items()):
        config = read_json(Path(root) / item["config"], "the frozen configuration")
        if "pacing_config" in config:
            config = read_json(Path(root) / config["pacing_config"], "the pacing configuration")
        if not config.get("core_build"):
            raise RunError(f"{item['config']} names no build of the core, so the probe of the receiver {name} is not found")
        builds[name] = config["core_build"]
    if len(set(builds.values())) != 1:
        raise RunError("the receivers of the study name other builds of the core, "
                       + ", ".join(f"{name} {build}" for name, build in builds.items())
                       + ": the probe of a binding is that of one build")
    return Path(root).joinpath(next(iter(builds.values())), *PROBE)


# ---------------------------------------------------------------- a session
class Context:
    """What a call of the tool works with: the host, the study, the records of the protocol and the session."""

    def __init__(self, root, site, machine, profile, study, listing, cells, protocol, kind="session", say=print,
                 runners=None, probe=None, home=None, resolve=None, study_path=None):
        self.root, self.site, self.machine, self.profile, self.study = Path(root), site, machine, profile, study
        # The checkout holds the tree and its tools. The sessions are kept under home, which is the checkout
        # unless a unit case keeps them elsewhere.
        self.home = Path(home) if home else self.root
        self.study_path = Path(study_path) if study_path else self.root / mb.STUDY_FILE
        self.listing, self.cells, self.protocol, self.kind, self.say = listing, cells, protocol, kind, say
        self.runners = dict(RUNNERS if runners is None else runners)
        self.probe = Path(probe) if probe else probe_of(self.root, study)
        self.resolve = resolve or resolver(self.root, profile, listing)
        hosts = protocol.get("hosts") or {}
        if profile["protocol_host"] not in hosts:
            raise RunError(f"the protocol draft names no host {profile['protocol_host']}")
        self.placement = hosts[profile["protocol_host"]]["placement"]
        self.state = self.inventory = self.binding = self.directory = None

    def environment(self, extra=None):
        """The environment of a tool that this tool starts: that of the gates, and no source path (rule 45)."""
        env = clean_environment()
        venv = self.root / "isac"
        env.update(VIRTUAL_ENV=str(venv), PATH=str(venv / "bin") + os.pathsep + env.get("PATH", ""))
        env.update(extra or {})
        return env

    def daemon(self, host, pipe_dir, log_dir):
        return Station(host, pipe_dir, log_dir, machine=self.machine, node=self.profile["host"],
                       state=self.inventory["state"], binding=self.binding, layout=self.study["layout"])

    def sense_core_run(self, of_this_host):
        """The run of Sprint 3.6 on this host: its accepted run on the reference host, the attempt of the chain elsewhere."""
        if self.profile["role"] == "reference":
            return Path(of_this_host())
        return passed_gate(self.root, self.profile["host"], self.listing, self.study["chain"]["sense_core_gate"])

    def say_entry(self, view, mode, entry):
        if self.binding is not None:
            view.note(mode, f"the entry {entry} is launched in the mode {mode} of the accepted launcher, outside every "
                            "MPS daemon, with each worker bound to its own GPU instance: " + mb.binding_said(self.binding))

    def restore(self, view, daemon, attempt):
        def action():
            made = daemon.restore_default()
            view.check("restore", "daemon", made["ok"],
                       f"after the part the host is left with {made['left']}, read back: "
                       + "; ".join(f"{item['step']} {item['text'][:60]!r}" for item in made["steps"]) if made["ok"] else
                       f"the state of the daemon does not read back: {made['reason']}")
            return made
        return view.guarded("restore", action, attempt)

    def inputs(self, part, scratch=None):
        if part["receiver"] == "staged_harness":
            return staged_inputs(self.study, self.kind, self.state, self.profile, self.listing, self.cells, self.resolve,
                                 scratch)
        return du_inputs(self.study, self.kind, self.state, self.profile, self.listing, self.cells, self.protocol,
                         self.resolve, part["cell"], scratch)


def parts_of(study):
    """The parts of a session, in their order: one receiver at one cell."""
    return [{"name": f"{receiver}-{cell}", "receiver": receiver, "cell": cell}
            for receiver, item in study["receivers"].items() for cell in item["cells"]]


def session_directory(root, kind, state, host):
    return Path(root) / RUNS / f"{SESSION_PREFIX}-{kind}-{state}-{host}"


def run_name(ctx, part, number):
    """The name of an attempt inside the plans of the accepted drivers: letters, digits and hyphens."""
    return (f"{SESSION_PREFIX}-{ctx.kind}-{SHORT_STATE[ctx.state]}-{SHORT_RECEIVER[part['receiver']]}-"
            f"{SHORT_CELL.get(part['cell'], part['cell'])}-{number}")


def new_session(ctx):
    return {"schema": mb.SESSION_SCHEMA, "index": mb.INDEX, "session": ctx.directory.name, "host": ctx.profile["host"],
            "role": ctx.profile["role"], "model": ctx.profile["model"], "placement": ctx.placement, "state": ctx.state,
            "kind": ctx.kind, "study": {"path": mb.STUDY_FILE, "sha256": hc.digest(ctx.study_path)},
            "calls": [], "parts": {}}


def record_host_state(ctx, call_dir):
    """The host state of rule G7 beside the call, by the tool of Sprint 5.6. A host that it cannot read is said."""
    target = call_dir / "host_state.json"
    status = ctx.site.run([ctx.site.python(ctx.root), ctx.root / "scripts" / "host_state.py", "record", "--output", target,
                           "--phy-cpus", ctx.profile["cpus"]["phy"]], call_dir / "host-state.log",
                          env=ctx.environment(), timeout=300, cwd=ctx.root)
    if status != 0 or not target.is_file():
        return {"recorded": False, "said": f"scripts/host_state.py record ended with status {status} (host-state.log)"}
    try:
        return {"recorded": True, "file": target.name, "state_sha256": read_json(target).get("state_sha256")}
    except RunError as error:
        return {"recorded": False, "said": str(error)}


def prepare_binding(ctx, call, call_dir):
    """MIG on: the binding by the declared layout, proven from a probe in each instance, or the refusal of the call."""
    ctx.binding = None
    built = ctx.probe.is_file()
    if ctx.state != "mig_on":
        call["full_device"] = full_device_reading(ctx.machine, ctx.inventory, ctx.probe, call_dir / "binding",
                                                  ctx.environment()) if built else \
            {"said": f"{shown(ctx.probe, ctx.root)} is not built on this host, so the form of a UUID was not read: make "
                     "core-probe"}
        ctx.say(f"NOTE  {mb.INDEX} full device: {call['full_device']['said']}")
        return
    try:
        binding = mb.bind(ctx.inventory, ctx.study["layout"])
    except MigError as error:
        call["refusal"] = str(error)
        return
    call["binding"] = binding
    write_json(call_dir / "binding.json", binding)
    if not built:
        call["refusal"] = (f"the binding cannot be proven: {shown(ctx.probe, ctx.root)} is not built on this host. Build "
                           "it: make core-probe")
        return
    proof = prove(ctx.machine, binding, ctx.inventory, ctx.probe, call_dir / "binding", ctx.environment())
    call["proof"] = proof
    write_json(call_dir / "proof.json", proof)
    ctx.say(("PASS" if proof["proven"] else "FAIL") + f"  {mb.INDEX} binding: {mb.proof_said(proof)}")
    if proof["proven"]:
        ctx.binding = binding
    else:
        call["refusal"] = mb.proof_said(proof)


def blocked_part(ctx, part, attempt, refusal):
    """A part whose workers are not started: every cell of it is a blocked cell with what the station answered."""
    found = ctx.inputs(part, attempt)
    return {"rows": [{"id": cell["id"], "status": "blocked", "reason": refusal} for cell in found["views"]],
            "cells": found["cells"], "pairs": found["pairs"], "engine": None, "restore": None, "launch_root": None,
            "daemon_states": {}, "inputs": {}, "control_run": None}


def part_record(ctx, call, part, attempt, lines, result, fault, began, seconds):
    """The station-part/v1 record of one attempt: its rows as rows of the station, and whether it is a run."""
    receiver = ctx.study["receivers"][part["receiver"]]
    result = result or {}
    engine = result.get("engine")
    facts = {"host": ctx.profile["host"], "placement": ctx.placement, "state": ctx.state, "receiver": part["receiver"],
             "cell": part["cell"], "session": ctx.directory.name, "attempt": attempt.name,
             "boundary": receiver["boundary"], "control_arm": receiver["control_arm"], "binding": ctx.binding,
             "engine": None if engine is None else {key: engine[key] for key in (
                 "sha256", "artifact_sha256", "device", "library", "precision", "built_in_instance")},
             "window_acquisition_ms": ctx.study["window_acquisition_ms"]}
    failed = lines.failed()
    lost = fault or (f"{failed[0]['case']} {failed[0]['check']}: {failed[0]['detail'][:400]}" if failed else
                     "the accepted driver left no row of this cell")
    by_id = {row["id"]: row for row in result.get("rows", [])}
    rows = []
    for cell in result.get("cells", []):
        source = by_id.get(cell["id"]) or {"id": cell["id"], "status": "failed", "reason": lost}
        try:
            row = mb.station_row(source, cell, facts)
            if row["status"] == "executed" and ctx.binding is not None:
                # What the launches of the cell were given, and what the sensor says it was told, against the binding.
                mb.check_binding(mb.stated_binding(row) or {}, ctx.inventory, ctx.study["layout"])
                if row["sensor_device"]["told"] != ctx.binding["sensor"]["uuid"]:
                    raise MigError(f"the sensor of the cell reports {mb.VARIABLE}={row['sensor_device']['told']!r}, and "
                                   f"its instance is {ctx.binding['sensor']['uuid']}")
        except MigError as error:
            row = mb.station_row({"id": cell["id"], "status": "failed", "reason": str(error),
                                  "launches": source.get("launches")}, cell, facts)
        rows.append(row)
    count = {name: sum(row["status"] == name for row in rows) for name in mb.ROW_STATES}
    status = "failed" if fault or failed or count["failed"] or not rows else \
        "executed" if count["executed"] else "blocked"
    reason = None if status == "executed" else lost if status == "failed" else rows[0]["reason"]
    return {"schema": mb.PART_SCHEMA, "index": mb.INDEX, "session": ctx.directory.name, "attempt": attempt.name,
            "part": part["name"], "run": part["run"], "host": ctx.profile["host"], "role": ctx.profile["role"],
            "placement": ctx.placement, "state": ctx.state, "kind": ctx.kind, "receiver": part["receiver"],
            "cell": part["cell"], "status": status, "reason": reason, "began_utc": began, "seconds": round(seconds, 1),
            "call": call["number"], "commit": call["commit"], "committed": call["committed"],
            "inventory_sha256": ctx.inventory["identity_sha256"], "binding": ctx.binding,
            "proven": None if call["proof"] is None else call["proof"]["proven"], "engine": engine,
            "boundary": receiver["boundary"], "control_arm": receiver["control_arm"],
            "cells": [cell["id"] for cell in result.get("cells", [])],
            "pairs": [list(pair) for pair in result.get("pairs", [])], "rows": rows, "counts": count,
            "launch_root": result.get("launch_root"), "restore": result.get("restore"),
            "daemon_states": result.get("daemon_states"), "inputs": result.get("inputs"),
            "control_run": result.get("control_run"),
            "checks": {"made": len(lines.results), "failed": [f"{item['case']} {item['check']}" for item in failed]}}


def run_part(ctx, record, call, part, again=False):
    """One attempt of one part, in a new directory. A part that was executed is not run again unless it is asked."""
    kept = record["parts"].setdefault(part["name"], {"attempts": []})
    last = kept["attempts"][-1] if kept["attempts"] else None
    if last is not None and last["status"] == "executed" and not again:
        ctx.say(f"NOTE  {mb.INDEX} {part['name']}: executed in attempt {last['number']} ({last['directory']}), and not "
                "run again")
        return None
    number = len(kept["attempts"]) + 1
    attempt = ctx.directory / "parts" / f"{part['name']}.{number}"
    if attempt.exists():
        raise RunError(f"{shown(attempt, ctx.home)} already exists. Evidence is never overwritten.")
    attempt.mkdir(parents=True)
    part = dict(part, run=run_name(ctx, part, number))
    lines = Lines(say=ctx.say)
    began, clock = ctx.machine.now(), ctx.machine.clock()
    result = fault = None
    try:
        if call["refusal"] is not None:
            result = blocked_part(ctx, part, attempt, call["refusal"])
            lines.check(part["name"], "blocked", True,
                        f"BLOCKED CELL: {', '.join(row['id'] for row in result['rows'])}: no worker of this part was "
                        f"started. Reason: {call['refusal'][:420]}")
        else:
            result = ctx.runners[part["receiver"]](ctx, part, attempt, lines)
    except Exception as error:  # an unexpected fault fails its part and keeps the parts behind it
        (attempt / "driver-error.txt").write_text(traceback.format_exc())
        fault = f"{type(error).__name__}: {error} (driver-error.txt)"
        lines.check(part["name"], "driver", False, fault)
    made = part_record(ctx, call, part, attempt, lines, result, fault, began, ctx.machine.clock() - clock)
    write_json(attempt / ROWS_FILE, (result or {}).get("rows", []))
    write_new(attempt / PART_FILE, made)
    (attempt / LINES_FILE).write_text("\n".join(lines.lines) + "\n", encoding="ascii", errors="backslashreplace")
    kept["attempts"].append({"number": number, "directory": shown(attempt, ctx.home), "status": made["status"],
                             "reason": made["reason"], "call": call["number"], "commit": call["commit"],
                             "seconds": made["seconds"], "counts": made["counts"]})
    call["parts"].append({"part": part["name"], "attempt": number, "status": made["status"]})
    ctx.say(f"NOTE  {mb.INDEX} {part['name']}: attempt {number} is {made['status']}: {made['counts']['executed']} cells "
            f"executed, {made['counts']['blocked']} blocked, {made['counts']['failed']} failed, in {made['seconds']:.0f} s "
            f"({shown(attempt, ctx.home)})")
    return made


def run_session(ctx, only=None, again=False):
    """Run the cells of the state this host is in, and keep them in the session of that state. Returns (record, call)."""
    host = ctx.profile["host"]
    inventory = read_inventory(ctx.machine, host)
    if inventory["state"] is None or inventory["problems"]:
        raise RunError("the inventory of this host is not whole, and a session runs in a state that was read: "
                       + "; ".join(inventory["problems"] or ["the driver named no GPU"])
                       + ". See what was read: python scripts/run_m3.py inventory")
    ctx.inventory = inventory
    ctx.state = "mig_on" if inventory["state"] == "mig_on" else "mig_off"
    ctx.directory = directory = session_directory(ctx.home, ctx.kind, ctx.state, host)
    parts = [part for part in parts_of(ctx.study) if only in (None, part["name"])]
    if not parts:
        raise RunError(f"the study names no part {only}: " + ", ".join(part["name"] for part in parts_of(ctx.study)))
    record = read_json(directory / SESSION_FILE, "the record of the session") if (directory / SESSION_FILE).is_file() \
        else new_session(ctx)
    if (record.get("host"), record.get("state"), record.get("kind")) != (host, ctx.state, ctx.kind):
        raise RunError(f"{shown(directory, ctx.home)} holds the session of {record.get('host')} in the state "
                       f"{record.get('state')}, and this call is of {host} in {ctx.state}")
    number = len(record["calls"]) + 1
    call_dir = directory / "calls" / str(number)
    if call_dir.exists():
        raise RunError(f"{shown(call_dir, ctx.home)} already exists. Evidence is never overwritten.")
    call_dir.mkdir(parents=True)
    changed = ctx.site.changed(ctx.root)
    call = {"number": number, "directory": shown(call_dir, ctx.home), "began_utc": ctx.machine.now(), "ended_utc": None,
            "commit": ctx.site.commit(ctx.root), "committed": None if changed is None else not changed,
            "state": inventory["state"], "inventory_sha256": inventory["identity_sha256"], "binding": None, "proof": None,
            "refusal": None, "full_device": None, "host_state": None, "parts": [], "held": False}
    ctx.say(f"NOTE  {mb.INDEX} session {directory.name}, call {number}: {mb.inventory_said(inventory)}")
    try:
        write_json(call_dir / "inventory.json", inventory)
        call["held"] = ctx.site.hold(ctx.root, f"{directory.name}-call-{number}", call_dir / "lock.log")
        if not call["held"]:
            raise RunError("the host is not free: a deployment of the demonstration, an MPS client or another run of the "
                           f"study holds it ({shown(call_dir / 'lock.log', ctx.home)})")
        call["host_state"] = record_host_state(ctx, call_dir)
        prepare_binding(ctx, call, call_dir)
        if call["refusal"] is not None:
            ctx.say(f"FAIL  {mb.INDEX} binding: {call['refusal']}")
        for part in parts:
            run_part(ctx, record, call, part, again)
    finally:
        if call["held"]:
            ctx.site.release(ctx.root, call_dir / "lock.log")
        call["ended_utc"] = ctx.machine.now()
        record["calls"].append(call)
        write_json(directory / SESSION_FILE, record)
    return record, call


def newest(record):
    """The newest attempt of every part of a session: {part: attempt}."""
    return {name: item["attempts"][-1] for name, item in record["parts"].items() if item["attempts"]}


def whole(record, study):
    """Whether every part of a session was executed in its newest attempt: (True or False, what is open)."""
    found, missing = newest(record), []
    for part in parts_of(study):
        last = found.get(part["name"])
        if last is None:
            missing.append(f"{part['name']} was not run")
        elif last["status"] != "executed":
            missing.append(f"{part['name']} is {last['status']} in attempt {last['number']}")
    return not missing, missing


# ---------------------------------------------------------------- the commands
def administrator_lines(study, state):
    layout = study["layout"]
    roles = "; ".join(f"the {role} in device {item['device']}, profile {item['profile']}, at least "
                      f"{item['min_memory_mib']} MiB" for role, item in layout["roles"].items())
    made = [f"The declared layout, on GPU {layout['gpu']}: {roles}.",
            "A change of the state is made by the administrator of the station and is a host change under rule G7. This "
            "tool changes no state.",
            "From MIG off to MIG on, with no client on the GPU:"] + [f"    {line}" for line in layout["create"]] \
        + ["From MIG on to MIG off:"] + [f"    {line}" for line in layout["remove"]]
    made.append(f"This host is now in the state {mb.STATE_WORDS.get(state, 'that was not read')}.")
    return made


def describe(ctx, say=print):
    """The plan of a call: the cells of every state with their inputs. Launches nothing and writes nothing."""
    profile = ctx.profile
    say(f"run_m3: {mb.INDEX} on {profile['host']} ({profile['role']}, {profile['model']}), placement {ctx.placement}; "
        f"kind {ctx.kind}")
    lenient = resolver(ctx.root, profile, ctx.listing, lenient=True)
    launches = 0
    for state in mb.STATES:
        modes = mb.launch_of(ctx.study, ctx.kind, state)
        say(f"  state {mb.STATE_WORDS[state]}: " + "; ".join(
            f"{made['entry']} launched as {mode} under " + ", ".join(mb.setting_name(item) for item in made["settings"])
            for mode, made in modes.items()))
        for part in parts_of(ctx.study):
            if part["receiver"] == "staged_harness":
                found = staged_inputs(ctx.study, ctx.kind, state, profile, ctx.listing, ctx.cells, lenient)
                each = len(ctx.study["receivers"]["staged_harness"]["arms"]) + found["frozen"]["warmup"]
            else:
                found = du_inputs(ctx.study, ctx.kind, state, profile, ctx.listing, ctx.cells, ctx.protocol, lenient,
                                  part["cell"])
                each = len(ctx.study["receivers"]["du_gnb"]["arms"]) + found["config"]["warmup"]
            launches += each * len(found["cells"])
            say(f"    {part['name']}: {len(found['cells'])} cells, {each * len(found['cells'])} launches: "
                + ", ".join(cell["id"] for cell in found["cells"]))
            say(f"      {shown(found['frozen_path'], ctx.root)} {hc.digest(found['frozen_path'])[:16]}; overlay "
                f"{found['overlay']['name']} of the chain: "
                + (", ".join(f"{change['key']} {json.dumps(change['frozen'])} -> {json.dumps(change['host'])}"
                             for change in found["changes"]) or "no value differs"))
            for first, second, key in found["pairs"]:
                if any(cell["id"] == first for cell in found["cells"]):
                    say(f"      pair {first} against {second}: {key}")
    say(f"  {launches} launches over both states, beside one probe per role in the state MIG on")
    return launches


def cmd_inventory(args, machine=None, say=print):
    machine = machine or Machine()
    inventory = read_inventory(machine, platform.node())
    say("run_m3: " + mb.inventory_said(inventory))
    say(f"  read from: " + "; ".join(f"{key} {value or 'not read'}" for key, value in inventory["read"].items()))
    for item in inventory["gpu_instances"]:
        say(f"  GPU instance {item['gpu_instance']} on GPU {item['gpu']}: {item['name']}, profile {item['profile_id']}, "
            f"placement {item['placement']['start']}:{item['placement']['size']}")
    for item in inventory["compute_instances"]:
        say(f"  compute instance {item['compute_instance']} on the GPU instance {item['gpu_instance']} of GPU "
            f"{item['gpu']}: {item['name']}")
    for problem in inventory["problems"]:
        say(f"  not whole: {problem}")
    if args.record:
        write_new(args.record, inventory)
        say(f"  {args.record}: {inventory['identity_sha256'][:16]}")
    return 1 if inventory["problems"] or inventory["state"] is None else 0


def context_of(args, kind="session"):
    site, root = chain_tool.Site(), ROOT
    profile, _ = chain_tool.load_profile(root, site)
    study = mb.load_study(root / mb.STUDY_FILE)
    listing, _ = chain_tool.load_list(root, root / study["chain"]["list"])
    cells = workshop.load_cells(root / CELLS_FILE)
    protocol = workshop.load_json(root / PROTOCOL_FILE)
    if profile["protocol_host"] != study["protocol_host"]:
        print(f"NOTE  {mb.INDEX} this host, {profile['host']}, is the host {profile['protocol_host']} of the protocol, and "
              f"the cells of the family {mb.FAMILY} are those of the host {study['protocol_host']}: what runs here is a "
              "rehearsal of the launcher, and no row of it is a row of the gate", flush=True)
    return Context(root, site, Machine(), profile, study, listing, cells, protocol, kind,
                   say=lambda text: print(text, flush=True))


def cmd_layout(args):
    study = mb.load_study(ROOT / mb.STUDY_FILE)
    inventory = read_inventory(Machine(), platform.node())
    for line in administrator_lines(study, inventory["state"]):
        print(line)
    if inventory["state"] == "mig_on":
        try:
            print("run_m3: " + mb.binding_said(mb.bind(inventory, study["layout"])))
        except MigError as error:
            print(f"run_m3: the layout is not the declared one: {error}")
            return 1
    return 0


def cmd_bind(args):
    ctx = context_of(args)
    ctx.inventory = read_inventory(ctx.machine, ctx.profile["host"])
    print("run_m3: " + mb.inventory_said(ctx.inventory))
    if ctx.inventory["state"] != "mig_on":
        raise RunError(f"this host is in the state {mb.STATE_WORDS.get(ctx.inventory['state'], 'that was not read')}: a "
                       "binding is proven where MIG is enabled. python scripts/run_m3.py layout")
    ctx.state = "mig_on"
    out = ctx.home / RUNS / f"{SESSION_PREFIX}-bind-{ctx.profile['host']}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True)
    call = {"refusal": None, "binding": None, "proof": None}
    if not ctx.site.hold(ctx.root, out.name, out / "lock.log"):
        raise RunError(f"the host is not free ({shown(out / 'lock.log', ctx.home)})")
    try:
        write_json(out / "inventory.json", ctx.inventory)
        prepare_binding(ctx, call, out)
    finally:
        ctx.site.release(ctx.root, out / "lock.log")
    if call["refusal"] is not None and call["proof"] is None:
        print(f"FAIL  {mb.INDEX} binding: {call['refusal']}")
    for role, part in ((call["proof"] or {}).get("roles") or {}).items():
        for note in part["notes"]:
            print(f"NOTE  {mb.INDEX} binding {role}: {note}")
    print(f"run_m3: {shown(out, ctx.home)}")
    return 0 if call["refusal"] is None else 1


def cmd_session(args):
    ctx = context_of(args, "quick" if args.quick else "session")
    record, call = run_session(ctx, args.only, args.again)
    done, missing = whole(record, ctx.study)
    print(f"run_m3: {record['session']}: " + ("every part was executed" if done else "; ".join(missing)))
    if ctx.kind == "quick":
        print("run_m3: a quick session is the quick check of the launcher and no session of the gate. The session: python "
              "scripts/run_m3.py session")
    else:
        other = "mig_on" if ctx.state == "mig_off" else "mig_off"
        there = session_directory(ctx.home, ctx.kind, other, ctx.profile["host"]) / SESSION_FILE
        if done and not there.is_file():
            print(f"run_m3: the session of the state {mb.STATE_WORDS[other]} is not on this host. The administrator "
                  "changes the state (python scripts/run_m3.py layout), and the same command runs its cells")
        elif done:
            print("run_m3: both sessions are on this host. The gate reads them: make accept-i13")
    return 0 if done and call["refusal"] is None else 1


def cmd_status(args):
    ctx = context_of(args)
    host = ctx.profile["host"]
    for kind in mb.KINDS:
        for state in mb.STATES:
            path = session_directory(ctx.home, kind, state, host) / SESSION_FILE
            if not path.is_file():
                print(f"{kind:8s} {mb.STATE_WORDS[state]:8s} no session on this host")
                continue
            record = read_json(path, "the record of the session")
            done, missing = whole(record, ctx.study)
            print(f"{kind:8s} {mb.STATE_WORDS[state]:8s} {len(record['calls'])} call(s); "
                  + ("every part was executed" if done else "; ".join(missing)))
            for name, last in sorted(newest(record).items()):
                print(f"           {name}: attempt {last['number']} {last['status']}, {last['counts']['executed']} "
                      f"executed, {last['counts']['blocked']} blocked, {last['counts']['failed']} failed ({last['directory']})"
                      + (f": {str(last['reason'])[:200]}" if last["reason"] else ""))
    return 0


def cmd_plan(args):
    ctx = context_of(args, "quick" if args.quick else "session")
    describe(ctx, print)
    print("run_m3: the plan resolves; nothing was launched or written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    look = commands.add_parser("inventory", help="the GPU, the state of MIG and every instance, as nvidia-smi answers now")
    look.add_argument("--record", type=Path, help="new file for the mig-inventory/v1 record")
    commands.add_parser("layout", help="the declared layout and the commands of the administrator. Changes nothing")
    plan = commands.add_parser("plan", help="the cells of both states and their inputs. Launches nothing")
    plan.add_argument("--quick", action="store_true", help="the plan of the quick session")
    commands.add_parser("bind", help="MIG on: the binding of the declared layout, proven from a probe in each instance")
    run = commands.add_parser("session", help="run the cells of the state this host is in. A later call resumes")
    run.add_argument("--quick", action="store_true", help="the quick check: every part at its smallest size, apart")
    run.add_argument("--only", help="one part alone, as staged_harness-demo_20mhz")
    run.add_argument("--again", action="store_true", help="run a part again that was executed, in a new attempt")
    commands.add_parser("status", help="what the sessions of this host hold")
    args = parser.parse_args(argv)
    action = {"inventory": cmd_inventory, "layout": cmd_layout, "plan": cmd_plan, "bind": cmd_bind,
              "session": cmd_session, "status": cmd_status}[args.command]
    try:
        return action(args)
    except (RunError, MigError, HostChainError, workshop.WorkshopError, gs.SharingError) as error:
        parser.exit(2, f"run_m3: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
