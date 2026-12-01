#!/usr/bin/env python3
"""Sprint 4.5 integration driver (selector live_gui). Hardware command, not part of unit discovery.

It deploys the demonstration with scripts/run_demo.py as Sprint 4.4 does, once in the operation
test and then in the operation continuous, and this time the server of the live page runs beside
every visit: python -m ocudu_cuda_isac.page, a process of its own that the runner starts off the
GPU and outside the PHY CPU set, that reads kpi.jsonl of the deployment and sends one
gui-frame/v1 object per record to the browsers that are attached. A browser on a second machine
shows the page through an SSH tunnel, and in two arms of the impact case a browser on this host
does. Eight cases, each graded on its own:

  control      the Sprint 4.4 run is ACCEPTED with a closed hardware gate, names the runs behind
               it and holds its two deployments with their streams; the profile declares the
               settings of the page server
  replay       without hardware: each stream of the Sprint 4.4 run is played once through a page
               server and read as a browser reads it, across one reconnect with Last-Event-ID.
               Every frame is that of its record, in order and none twice; no frame behind the
               first visit prints n/a or holds an empty panel; every wrap is marked; the
               recording in the operation continuous wraps with a new event ID; and no file of
               the Sprint 4.4 run was added, removed or written
  test         one pass with the page attached from the second machine: every scenario functions,
               the manifest records the attachment and where the viewer said it is, the frames
               that the server sent are those that kpi.jsonl gives, and the last one is the table
               of verdicts
  continuous   the loops of the configuration with the page attached: after the first visit no
               frame prints n/a and none holds an empty panel, a panel is greyed only where the
               stream says stale, every scenario boundary and every wrap is on the timeline, and
               the frames that the server sent are those that kpi.jsonl gives, at 10 per second
               at most
  inventory    the page server is no client of the MPS daemon and no compute process of the GPU
               in any inventory of any launch; it ran on the CPUs of the tools, without a visible
               device and without a CUDA library, bound to this host; it read the page and the
               stream and wrote no file; its CPU cost is archived
  impact       short deployments of two scenarios in the operation continuous, in one session,
               with the page off, attached from the second machine and attached on this host: for
               each arm the PUSCH service times, the cuSense boundary, the late windows, the
               windows whose last record waited for the consumer, the clients of the GPU and who
               was attached; recorded and not graded (gui_impact.json)
  screens      the page of every scenario of the continuous deployment, of its newest wrap and of
               the table of verdicts of the pass, each as one file with its frame in it and as a
               picture, with the stream and the command that give the same bytes again
  records      live_gui.json and gui_impact.json: the attachments, the frames, the inventory, the
               cost, the arms and the screens, and what is open

    python tests/integration/live_gui.py --config configs/integration/live_gui.json \\
        --s44-run results/runs/s44-spark-001 --output-dir results/runs/s45-spark-001/live_gui

The output directory must be new. The exit status is 0 only when every check of every case
passed. The page is derived from a derived stream: no latency and no detection rate is graded
from it. What the gate grades is that the page shows what the stream holds, that a viewer is
recorded where it said it is, and that the server stays off the GPU, off the PHY CPU set and out
of the deployment. A person opens the browsers: the driver says when, in lines that begin with
"live_gui: HAND". --viewers stand-in puts a reader in place of each browser, for a run without a
person; it leaves the hardware gate open, as --png off does.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_demo  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402
from ocudu_cuda_isac.evaluation.deployment import DeploymentError  # noqa: E402
from ocudu_cuda_isac.page import frame as frames  # noqa: E402
from ocudu_cuda_isac.page import screens  # noqa: E402
from ocudu_cuda_isac.page import server as page_server  # noqa: E402
from ocudu_cuda_isac.page import source as sources  # noqa: E402
from ocudu_cuda_isac.telemetry import aggregator  # noqa: E402
from ocudu_cuda_isac.telemetry import kpi  # noqa: E402
from ocudu_cuda_isac.telemetry import samplers  # noqa: E402
from ocudu_cuda_isac.telemetry.kpi import KpiError  # noqa: E402

CONFIG_SCHEMA = "integration-config/live_gui/v1"
GRADE_SCHEMA = "integration-grade/live_gui/v1"
RECORD_SCHEMA = "live-gui/v1"
IMPACT_SCHEMA = "gui-impact/v1"
RECORD_FILE, IMPACT_FILE = "live_gui.json", "gui_impact.json"
CASES = ("control", "replay", "test", "continuous", "inventory", "impact", "screens", "records")
CONFIG_FIELDS = {"schema", "selector", "profile", "control", "continuous", "viewer", "replay", "impact", "expect"}
EXPECT_FIELDS = {"min_loops_after_warmup", "min_wraps", "display_hz_max"}
IMPACT_FIELDS = {"scenarios", "loops", "gap_us", "order"}
# The viewer that an arm of the impact case takes: none, one on a second machine, or one on this host.
ARMS = {"page_off": None, "page_remote": "remote", "page_local": "local"}
VIEWERS = ("browser", "stand-in")
PICTURES = ("required", "off")
# A viewer that is no browser asks again this often, and a deployment that waits for one asks for this much quiet.
STAND_IN_RETRY_S, STAND_IN_QUIET_S, STAND_IN_WAIT_S = 0.3, 1.5, 60.0
LONG_WAIT_US = 1000.0
OPEN = ("the magnitude of the estimate across the band, the location map, the delay-Doppler map and the parity of the "
        "two estimates: the kpi/v1 stream holds none of them and the page draws none; a later ticket sources them",
        "the share of the channel estimator inside the PUSCH service: the records time the service as one figure, and "
        "the page names it as not split; Sprint 4.6 decides whether a mark inside the receiver times it",
        "calibrated bounds and service levels: Sprint 4.6 calibrates them on this deployment, and until then the page "
        "prints each with the status that the profile declares",
        "the cause of the windows whose last record waited for the consumer: the arms of this gate count them per "
        "visit, and Sprint 4.6 traces the thread of the sensor",
        "the graded showing on the held-out episodes, which closes Sprint 4.3")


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
        self._line(("PASS" if passed else "FAIL") + f"  S4.5 {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, told):
        self._line(f"NOTE  S4.5 {case} {told}")

    def _line(self, line):
        self.lines.append(line)
        print(line, flush=True)


def load_config(path):
    try:
        config = read_json(path)
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the configuration: {error}") from None
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != "live_gui":
        raise ConfigError(f"the configuration must be a {CONFIG_SCHEMA} object with exactly: "
                          + ", ".join(sorted(CONFIG_FIELDS)))
    try:
        expect, loops, impact, viewer = config["expect"], config["continuous"]["loops"], config["impact"], config["viewer"]
        if set(config["control"]) != {"kpi_stream"} or set(config["continuous"]) != {"loops"} \
                or set(expect) != EXPECT_FIELDS or set(impact) != IMPACT_FIELDS or set(viewer) != {"port", "wait_s"} \
                or set(config["replay"]) != {"speed"}:
            raise ConfigError("control names the directory of the Sprint 4.4 driver inside its run, continuous the loops "
                              "of the second deployment, viewer the port of the page server and the seconds a "
                              "deployment waits for a browser, replay the speed of the replays, impact: "
                              + ", ".join(sorted(IMPACT_FIELDS)) + ", and expect: " + ", ".join(sorted(EXPECT_FIELDS)))
        numbers = [loops, expect["min_loops_after_warmup"], expect["min_wraps"], impact["loops"], viewer["port"]]
        if any(type(value) is not int or value < 0 for value in numbers) or loops < 2 or impact["loops"] < 2 \
                or viewer["port"] > 65535:
            raise ConfigError("a count of the configuration is no integer that is not negative, or a deployment has no "
                              "loop after its warm-up")
        for value in (viewer["wait_s"], config["replay"]["speed"], impact["gap_us"], expect["display_hz_max"]):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ConfigError("viewer.wait_s, replay.speed, impact.gap_us and expect.display_hz_max are numbers above "
                                  "zero")
        if not isinstance(impact["scenarios"], list) or not impact["scenarios"] \
                or any(not isinstance(name, str) for name in impact["scenarios"]):
            raise ConfigError("impact.scenarios lists the scenarios of a short deployment by name")
        if not isinstance(impact["order"], list) or any(arm not in ARMS for arm in impact["order"]) \
                or (impact["order"] and set(impact["order"]) != set(ARMS)):
            raise ConfigError("impact.order lists the arms of the short deployments in the order they run, each of "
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


def run_name(path):
    """The name of a run from its directory or from the output directory of its driver inside it."""
    path = Path(str(path))
    return path.parent.name if path.name in ("kpi_stream", "advisor_demo", "demo_scorecard", "mps_pacing", "sense_core",
                                             "cusense_frontend", "presence_head") else path.name


def free_port():
    """A port of this host that nothing listens on now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((page_server.BIND, 0))
        return probe.getsockname()[1]


def serve_gui(*arguments, timeout=1800):
    """scripts/serve_gui.py as a user runs it, for a command that ends by itself. Returns the finished process."""
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "serve_gui.py"), *[str(item) for item in arguments]],
                          capture_output=True, text=True, timeout=timeout, check=False)


class Server:
    """scripts/serve_gui.py as a user starts it on a recording: a process of its own, on a free port."""

    def __init__(self, log, *arguments):
        self.log_path, self.arguments = Path(log), [str(item) for item in arguments]
        self.log = self.process = self.port = self.listening = None

    def __enter__(self):
        self.log = open(self.log_path, "wb")
        self.process = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "serve_gui.py"), *self.arguments,
                                         "--port", "0"], stdout=self.log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + 20
        while True:
            said = page_server.said_of(self.log_path, "listening")
            if said:
                break
            if self.process.poll() is not None or time.monotonic() > deadline:
                status = self.process.poll()
                self.end()
                raise KpiError(f"python scripts/serve_gui.py {shlex.join(self.arguments)} did not start (status {status}): "
                               + self.log_path.read_text(encoding="ascii", errors="replace").strip()[-300:])
            time.sleep(0.05)
        self.listening, self.port = said[0], said[0]["port"]
        return self

    def end(self):
        """End the server. Returns its last word: what it sent, to whom, and what it cost."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.log is not None and not self.log.closed:
            self.log.close()
        said = page_server.said_of(self.log_path, "ended")
        return said[-1] if said else None

    def __exit__(self, *error):
        self.end()


# ---------------------------------------------------------------- who looks at the page
class StandIn(threading.Thread):
    """A reader in place of a browser: it asks for the events of one address, as a tab that is left open does."""

    def __init__(self, port, where):
        super().__init__(daemon=True)
        self.port, self.where, self.stopped = port, where, threading.Event()
        self.frames, self.attached, self.refused, self.last_id = 0, 0, 0, None

    def run(self):
        while not self.stopped.is_set():
            first = True
            try:
                # Like the page, it names the event it holds: the server of a stream that ended sends it nothing,
                # and the server of the next deployment starts it with its newest frame.
                for event_id, _ in page_server.watch(self.port, viewer=self.where, last_id=self.last_id, timeout_s=20.0):
                    self.attached += first
                    first = False
                    self.frames += 1
                    self.last_id = event_id or self.last_id
                    if self.stopped.is_set():
                        break
            except KpiError as error:
                self.refused += "status 409" in str(error)
            self.stopped.wait(STAND_IN_RETRY_S)

    def stop(self):
        self.stopped.set()
        self.join(timeout=5)


class Viewers:
    """Who looks at the page of a deployment of this gate: browsers that a person opens, or stand-ins.

    A deployment takes viewers of one kind and waits for one. A page on this host that is left open
    while a deployment takes pages of the second machine keeps asking and holds that deployment
    up, so it is closed before; a page on the second machine draws nothing on this host and may
    stay open through every deployment.
    """

    def __init__(self, kind, port, local_browser=None, say=None, wait_s=600.0):
        # What is asked of a person is written at once: the gate shows these lines while the rest goes to a log.
        self.say = say or (lambda line: print(line, flush=True))
        self.kind, self.port, self.local_browser, self.wait_s = kind, port, local_browser, wait_s
        self.tabs, self.browser, self.told, self.opener, self.given_up = {}, None, set(), None, threading.Event()

    def address(self, where):
        return f"http://127.0.0.1:{self.port}/?viewer={where}"

    def tunnel(self):
        return f"ssh -N -L {self.port}:127.0.0.1:{self.port} {platform.node()}"

    def describe(self):
        return {"kind": self.kind, "port": self.port, "local_browser": self.local_browser,
                "remote": "a reader in a thread of the driver" if self.kind == "stand-in" else
                          f"a browser on a second machine, through {self.tunnel()}",
                "local": "a reader in a thread of the driver" if self.kind == "stand-in" else
                         "a browser on this host" + ("" if self.local_browser is None else
                                                     f", started by the driver: {self.local_browser}")}

    def _hand(self, key, told):
        if key not in self.told:
            self.say(f"live_gui: HAND  {told}")
        self.told.add(key)

    def want(self, where):
        """Before a deployment: the viewer it takes is there, and no page on this host is left that it refuses."""
        local = where == "local"
        if self.kind == "stand-in":
            for name in ("remote", "local"):
                needed = name == "remote" or local
                if needed and name not in self.tabs:
                    self.tabs[name] = StandIn(self.port, name)
                    self.tabs[name].start()
                elif not needed and name in self.tabs:
                    self.tabs.pop(name).stop()
            return
        if not local:
            self.close_local()
        if where == "remote":
            self._hand("remote", f"on a second machine, keep `{self.tunnel()}` running. When the next deployment says "
                                 f"that it waits for a page, open {self.address('remote')} in a browser there, once. "
                                 "Leave that page open until the gate ends: it attaches by itself to every later "
                                 "deployment that takes it")
        elif local and self.local_browser is not None:
            if self.browser is None or self.browser.poll() is not None:
                self._join_opener()
                self.given_up.clear()
                self.opener = threading.Thread(target=self._open_local, daemon=True)
                self.opener.start()
        elif local:
            self.told.discard("closed")
            self._hand("local", f"the next deployment takes a page on this host, the one that runs the gate. When it says "
                                f"that it waits, open {self.address('local')} in a browser here, and leave it open: the "
                                "driver says when to close it")

    def _open_local(self):
        """Start the browser of this host when the server of its arm answers: a page is loaded from that server."""
        deadline = time.monotonic() + self.wait_s
        while time.monotonic() < deadline and not self.given_up.is_set():
            if "problem" not in page_server.status_of(self.port, timeout=1.0):
                command = shlex.split(self.local_browser) + [self.address("local")]
                self.say(f"live_gui: the browser of this host is started: {shlex.join(command)}")
                self.browser = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                                stderr=subprocess.DEVNULL, start_new_session=True)
                return
            self.given_up.wait(0.25)

    def _join_opener(self):
        if self.opener is not None:
            self.given_up.set()
            self.opener.join(timeout=5)
            self.opener = None

    def close_local(self):
        """After the arms on this host: its browser is closed, by the driver when the driver started it."""
        self._join_opener()
        if self.browser is not None:
            # A command that handed the address to a browser that was running already has ended by now, and that
            # browser is not the driver's to end.
            gone = self.browser.poll() is not None
            try:
                os.killpg(self.browser.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                self.browser.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.browser.pid, signal.SIGKILL)
                except OSError:
                    pass
            self.browser = None
            if gone:
                self.say(f"live_gui: HAND  the command of --local-browser had ended by itself: close the page "
                         f"{self.address('local')} on this host now")
        elif self.kind == "browser" and "local" in self.told:
            self.told.discard("local")
            self._hand("closed", f"now close the page {self.address('local')} on this host, and quit its browser if "
                                 "nothing else needs it: a browser that stays open stays a graphics client of the GPU. The "
                                 "next deployment waits until the page has stopped asking")

    def facts(self):
        return {name: {"attached": tab.attached, "frames": tab.frames, "refused": tab.refused}
                for name, tab in self.tabs.items()}

    def close(self):
        for tab in self.tabs.values():
            tab.stopped.set()
        for tab in self.tabs.values():
            tab.join(timeout=5)
        self.tabs = {}
        self._join_opener()
        if self.browser is not None:
            self.close_local()


def gpu_clients(run=subprocess.run):
    """The clients of the GPU as the driver lists them now: compute and graphics, with their names."""
    try:
        done = run(["nvidia-smi", "-q"], capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"clients": None, "reason": f"nvidia-smi -q did not run: {type(error).__name__}: {error}"}
    if done.returncode != 0:
        return {"clients": None, "reason": f"nvidia-smi -q ended with status {done.returncode}"}
    clients = []
    for line in done.stdout.splitlines():
        key, _, value = (part.strip() for part in line.partition(":"))
        if key == "Process ID":
            clients.append({"pid": value})
        elif clients and key in ("Type", "Name", "Used GPU Memory"):
            clients[-1][key.lower().replace(" ", "_")] = value
    return {"clients": clients, "reason": None}


def graphics_of(reading):
    """The names of the graphics clients of one reading, or None for a host that gave no reading."""
    if reading is None or reading.get("clients") is None:
        return None
    return sorted({Path(str(item.get("name", "?"))).name for item in reading["clients"] if "G" in str(item.get("type", ""))})


def clients_added(runs):
    """The graphics clients that an arm on this host lists and the arm without a page does not, or None without both."""
    listed = {arm: [run["graphics_clients"] for run in runs if run["arm"] == arm and run["graphics_clients"] is not None]
              for arm in ("page_local", "page_off")}
    if not listed["page_local"] or not listed["page_off"]:
        return None
    return sorted({name for found in listed["page_local"] for name in found}
                  - {name for found in listed["page_off"] for name in found})


def clients_said(runs, stand_in):
    """What the readings of the GPU listing say of the arms, in one sentence of the note. Recorded, not graded.

    A reading is what this host answers behind a deployment, whatever the host is: a development
    host has no listing, and a host with a desktop lists its graphics clients in every arm. What
    an arm on this host adds is the difference to the arm without a page.
    """
    if not runs:
        return "the clients of the GPU: no deployment ran"
    drawn = {arm: [run["graphics_clients"] for run in runs if run["arm"] == arm] for arm in ARMS}
    if all(found is None for item in drawn.values() for found in item):
        return "the clients of the GPU: this host gave no reading, " + str((runs[0]["gpu_clients"] or {}).get("reason"))
    added = clients_added(runs)
    return ("the graphics clients of the GPU, as nvidia-smi -q lists them behind each deployment, "
            + ("with a reader in place of the browser of each arm" if stand_in else
               "while the browser of its arm is still open")
            + ": " + "; ".join(f"{arm} " + " and ".join("no reading" if found is None else
                                                         f"{len(found)} ({', '.join(found) or 'none'})" for found in item)
                               for arm, item in drawn.items() if item)
            + ("" if added is None else
               f"; the arm on this host lists {', '.join(added)}, which the arm without a page does not" if added else
               "; the arm on this host lists no client that the arm without a page does not"))


class Setup:
    """What every case shares: the configuration, the control, the profile and the deployments of this gate."""

    def __init__(self, config, out, args):
        self.config, self.out, self.args, self.rehearsal = config, Path(out), args, args.rehearsal
        self.profile_path = Path(config["profile"]) if Path(config["profile"]).is_absolute() else ROOT / config["profile"]
        self.profile = self.scenarios = self.bounds = self.settings = self.feed = None
        self.s44_out = self.s43_run = self.s36_run = self.s35_run = None
        self.loops = args.loops or config["continuous"]["loops"]
        self.stand_in = args.viewers == "stand-in"
        self.port = args.port if args.port is not None else config["viewer"]["port"]
        if self.port == 0 or (self.rehearsal and args.port is None):
            self.port = free_port()
        self.wait_s = args.viewer_wait if args.viewer_wait is not None else \
            STAND_IN_WAIT_S if self.stand_in else config["viewer"]["wait_s"]
        self.viewers = Viewers(args.viewers, self.port, args.local_browser, wait_s=self.wait_s)
        self.bundles, self.statuses, self.streams, self.archived = {}, {}, {}, {}
        self.words, self.shown, self.screens, self.impact = {}, {}, {}, None

    def names(self):
        return [entry["name"] for entry in self.scenarios["list"]]

    def page_arguments(self, where):
        """What a deployment is told of its page: none, or a server that takes viewers of one kind and waits for one."""
        if where is None:
            return ["--gui", "off"]
        made = ["--gui", "on", "--gui-port", str(self.port), "--gui-viewer", where, "--gui-wait", f"{self.wait_s:g}"]
        return made + (["--gui-quiet", f"{STAND_IN_QUIET_S:g}"] if self.stand_in else [])

    def adopt(self, name, directory):
        """Read a finished deployment of this gate: its bundle, its stream and the last word of its page server."""
        directory = Path(directory)
        self.bundles[name] = dep.open_bundle(directory, run_demo.KNOWN_MODELS, strict=False)
        if (directory / kpi.STREAM_FILE).is_file():
            self.streams[name] = kpi.open_stream(directory / kpi.STREAM_FILE)
        said = page_server.said_of(directory / page_server.LOG_FILE, "ended")
        if said:
            self.words[name] = said[-1]
        return self.bundles[name]

    def deploy(self, name, extra, where):
        """One deployment by the runner, in this process, with the viewer it takes. Returns its exit status."""
        target = self.out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        arguments = ["--output-dir", str(target), "--profile", str(self.profile_path), *extra, *self.page_arguments(where)]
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
        self.viewers.want(where)
        print(f"live_gui: python scripts/run_demo.py {shlex.join(arguments)}", flush=True)
        try:
            status = run_demo.main(arguments)
        except SystemExit as stop:
            status = stop.code
        self.statuses[name] = status
        if (target / dep.START_FILE).is_file():
            self.adopt(name, target)
        return status


# ---------------------------------------------------------------- what the frames of a stream show
def first_counted(records):
    """The index of the first record that holds a counted visit: the page shows measurements from there on."""
    return next((index for index, record in enumerate(records) if (record.get("visits") or {}).get("counted")), None)


def picture_facts(records, made):
    """What the frames of one stream show, as the card asks it. Returns (facts, problems)."""
    first, problems = first_counted(records), []
    null, empty, greyed, wrong_grey, wraps, turns, unmarked = [], [], 0, [], 0, 0, []
    before = None
    for index, (record, frame) in enumerate(zip(records, made)):
        if first is not None and index >= first:
            if frames.NULL in frames.texts(frame):
                null.append(record["seq"])
            if frames.empty_panels(frame):
                empty.append(record["seq"])
        grey = sorted(name for name, panel in frame["panels"].items() if panel["stale"])
        greyed += bool(grey)
        if grey and record["state"] != "stale":
            wrong_grey.append(record["seq"])
        if record["state"] == "stale" and not grey:
            wrong_grey.append(record["seq"])
        marks = {(mark["kind"], mark["seq"]) for mark in frame["panels"]["timeline"]["marks"]}
        scenario = (record.get("scenario") or {}).get("name")
        if before is not None:
            if scenario is not None and scenario != before[0]:
                turns += 1
                if ("scenario", record["seq"]) not in marks:
                    unmarked.append(f"record {record['seq']}: the scenario {scenario} begins and the timeline marks none")
            if record.get("loop") is not None and before[1] is not None and record["loop"] > before[1]:
                wraps += 1
                if ("wrap", record["seq"]) not in marks:
                    unmarked.append(f"record {record['seq']}: loop {record['loop']} begins and the timeline marks no wrap")
        before = (scenario if scenario is not None else None if before is None else before[0], record.get("loop"))
    if first is None:
        problems.append("no record of the stream holds a counted visit")
    if null:
        problems.append(f"{len(null)} frame(s) behind the first visit print {frames.NULL}, first that of record {null[0]}")
    if empty:
        problems.append(f"{len(empty)} frame(s) behind the first visit hold an empty panel, first that of record {empty[0]}")
    if wrong_grey:
        problems.append(f"{len(wrong_grey)} frame(s) grey a panel where the stream is not stale, or grey none where it "
                        f"is, first that of record {wrong_grey[0]}")
    problems += unmarked[:2]
    last = made[-1] if made else None
    return {"frames": len(made), "first_visit_seq": None if first is None else records[first]["seq"],
            "behind_first_visit": 0 if first is None else len(records) - first, "null_frames": len(null),
            "empty_frames": len(empty), "greyed_frames": greyed, "stale_records": sum(r["state"] == "stale" for r in records),
            "wraps": wraps, "scenario_boundaries": turns, "unmarked": len(unmarked),
            "final": None if last is None else bool(last["final"]),
            "table_final": None if last is None else bool(last["program"]["table_final"]),
            "largest_frame_bytes": max((len(page_server.encode(frame)) for frame in made), default=0)}, problems


def chain_facts(records, word, evaluator, mode="live", operation=None):
    """Are the frames that a server sent those that the stream gives? Returns (facts, problems).

    The server holds a digest that chains the bytes of every frame it sent. A frame is a function
    of the records up to its own, so the same digest is made again from the stream. A tick sends
    the newest frame only: one that it left unsent is named, and is in neither digest.
    """
    counts, sent, problems = word["records"], word["frames"], []
    unsent = counts.get("coalesced_first") or []
    known = counts["coalesced"] == len(unsent)
    again, count = page_server.digest_of(records, evaluator, mode, operation, unsent) if known else (None, None)
    if counts["read"] != len(records) or counts["rejected"] or counts["framed"] != len(records):
        problems.append(f"the server read {counts['read']} record(s), rejected {counts['rejected']} and made a frame of "
                        f"{counts['framed']}, and the stream holds {len(records)}")
    if sent["emitted"] + counts["coalesced"] != counts["framed"]:
        problems.append(f"the server made {counts['framed']} frame(s), sent {sent['emitted']} and left "
                        f"{counts['coalesced']} unsent")
    if not known:
        problems.append(f"the server left {counts['coalesced']} frame(s) unsent and names {len(unsent)} of them: the "
                        "digest of what it sent cannot be made again")
    elif again != sent["sha256"] or count != sent["emitted"]:
        problems.append(f"the frames that the server sent are not those that the stream gives: its digest is "
                        f"{sent['sha256'][:16]} over {sent['emitted']} frame(s), and the stream gives {str(again)[:16]} "
                        f"over {count}")
    return {"records": len(records), "emitted": sent["emitted"], "coalesced": counts["coalesced"], "unsent": unsent,
            "sha256": sent["sha256"], "regenerated_sha256": again, "equal": known and not problems,
            "last_id": sent["last_id"], "final_id": sent["final_id"]}, problems


def frames_of_deployment(bundle):
    """The records of the stream of a deployment and the frames that its page server makes of them."""
    records = sources.read_recording(bundle.directory / kpi.STREAM_FILE)
    evaluator = bool(((bundle.start["prepared"].get("page") or {}).get("evaluator_overlay")))
    return records, list(page_server.frames_of(records, evaluator, "live")), evaluator


def seen_of(attachments):
    """Who attached to a server, in words, as the manifest holds it: read when the last visit had ended."""
    made = []
    for item in attachments or []:
        observed = item.get("observed") or {}
        owner = "a process that this user cannot inspect" if observed.get("kind") == "unreadable" else \
            f"the process {observed.get('name')}" if observed.get("name") else "an unknown process"
        made.append(f"viewer {item['number']} said {item['declared']}, came from {item['peer']} which {owner} holds on "
                    f"this host, and had taken {item['sent']} frame(s) and lost {item['dropped']} when the last visit ended")
    return "; ".join(made) or "none"


def attachment_problems(page, where, stand_in):
    """Why the page record of a manifest is not that of a deployment that took viewers of one kind."""
    made = []
    if page.get("server") is not True or page.get("attached") is not True:
        return [page.get("problem") or "the manifest records no page server with a viewer attached: "
                + str(page.get("said"))]
    mine = [item for item in page["attachments"] if item["declared"] == where]
    if not mine:
        made.append(f"no viewer that said it is {where} attached")
    other = sorted({item["declared"] for item in page["attachments"]} - {where})
    if other:
        made.append(f"a viewer attached that said it is {', '.join(other)}")
    if page.get("loopback") is not True:
        made.append(f"the server was bound to {page.get('bind')}, which is not this host alone")
    for item in mine:
        kind = (item.get("observed") or {}).get("kind")
        # What the host can see of a connection: a tunnel ends in the SSH daemon, a browser of this host in itself.
        if not stand_in and where == "remote" and kind == "browser":
            made.append(f"viewer {item['number']} said it is remote, and its connection comes from the browser "
                        f"{item['observed']['name']} on this host")
        if not stand_in and where == "local" and kind == "forwarded":
            made.append(f"viewer {item['number']} said it is local, and its connection comes through the SSH daemon")
    return made


def waits_of(where, gap_us):
    """How long the last record of every scored window waited for the consumer of the ring, from the decision lines.

    A decision line carries the time at which the record that completed its window was published
    and the time at which the sensor saw it. The consumer spins, so the wait is a fraction of a
    microsecond in the median, and a window whose record waited longer is a gap.
    """
    for name in ("sensor/decisions.jsonl", "live/sensor.jsonl"):
        path = Path(where) / name
        if not path.is_file():
            continue
        whole, _, _ = path.read_bytes().rpartition(b"\n")
        waits = []
        for text in whole.split(b"\n"):
            if not text.strip():
                continue
            line = json.loads(text)
            seen, published = (line.get("marks") or {}).get("t_notify_ns"), line.get("t_publish_ns")
            if line.get("t_decision_ns") is not None and seen is not None and published is not None:
                waits.append((seen - published) / 1000.0)
        ordered = sorted(waits)
        return {"source": name, "windows": len(waits), "gap_windows": sum(wait > gap_us for wait in waits),
                "over_1_ms": sum(wait > LONG_WAIT_US for wait in waits), "gap_us": gap_us,
                "median_us": ordered[(len(ordered) - 1) // 2] if ordered else None,
                "largest_us": ordered[-1] if ordered else None}
    return None


def figures_of(card, where, gap_us):
    """What the impact case reads of one visit: medians with their counts, late windows, and the waits."""
    made = {"radio": None, "sensing": None, "waits": waits_of(where, gap_us)}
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
        latency, states = sensing["latency"], sensing["windows"]["states"]
        made["sensing"] = {"windows": [states["timely"], sensing["windows"]["eligible"]], "late": states["late"],
                           "boundary_us": {key: latency["sensor_boundary"][f"{key}_us"] for key in ("p50", "p99")},
                           "first_sample_us": {key: latency["first_sample_to_decision"][f"{key}_us"]
                                               for key in ("p50", "p99")}}
    return made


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


# ---------------------------------------------------------------- cases
def run_control(setup, grader):
    name, config, args = "control", setup.config, setup.args
    s44_run = args.s44_run.resolve()
    out = s44_run / config["control"]["kpi_stream"]
    out = out if (out / "grade.json").is_file() else s44_run
    setup.s44_out = out
    grade, manifest = read_json(out / "grade.json"), read_json(out / "manifest.json")
    summary = (s44_run / "summary.txt").read_text(errors="replace") if (s44_run / "summary.txt").is_file() else None
    passed = grade.get("selector") == "kpi_stream" and grade.get("judgment") == "pass"
    closed = grade.get("hardware_gate") == "closed" and grade.get("rehearsal") is False
    accepted = summary is None or ("Sprint 4.4: ACCEPTED on this DGX Spark" in summary and "\nFAIL  " not in summary)
    held, records = {}, 0
    if passed:
        setup.s43_run = manifest.get("s43_run")
        setup.s36_run = None if manifest.get("s36_run") is None else Path(manifest["s36_run"])
        setup.s35_run = None if manifest.get("s35_run") is None else Path(manifest["s35_run"])
        for key in ("test", "continuous"):
            target = out / (manifest.get("deployments") or {}).get(key, key)
            if (target / dep.START_FILE).is_file() and (target / dep.MANIFEST_FILE).is_file() \
                    and (target / kpi.STREAM_FILE).is_file():
                held[key] = target
                records += len(kpi.lines_of(target / kpi.STREAM_FILE))
    setup.archived = held
    whole = passed and ((closed and accepted) or setup.rehearsal) and setup.s35_run is not None \
        and (setup.s36_run is not None or setup.rehearsal) and set(held) == {"test", "continuous"}
    grader.check(name, "run", whole,
                 f"the Sprint 4.4 driver graded {s44_run.name} as {grade.get('judgment')}, {grade.get('cases_passed')} of "
                 f"{grade.get('cases')} cases and {grade.get('checks_passed')} of {grade.get('checks')} checks, with its "
                 f"hardware gate {str(grade.get('hardware_gate')).split(':')[0]}"
                 + ("" if summary is None else "; its gate ended ACCEPTED on this DGX Spark" if accepted
                    else "; its gate did not end ACCEPTED on this DGX Spark")
                 + f"; it ran on the controls of {run_name(manifest.get('s43_run'))}, the engine of "
                 f"{run_name(manifest.get('s36_run'))} and the artifact of {run_name(manifest.get('s35_run'))}, and it "
                 f"archived the deployments {', '.join(sorted(held))} with their streams, {records} records: this gate "
                 "plays them through the page server before it deploys anything"
                 + ("; rehearsal: a rehearsed run stands in for an accepted one" if setup.rehearsal and not closed else "")
                 if whole else f"{out} holds no Sprint 4.4 run that is graded pass with a closed gate, or it names no run "
                               "behind it, or it does not hold its two deployments with their streams")
    if not whole:
        return {}
    try:
        setup.profile = read_json(setup.profile_path)
        _, setup.scenarios, setup.bounds, _ = dep.of_profile(setup.profile)
        setup.feed = kpi.settings_of(setup.profile)
        setup.settings = page_server.settings_of(setup.profile)
        problem = None
    except (DeploymentError, KpiError, OSError, ValueError, KeyError) as error:
        problem = f"{type(error).__name__}: {error}"
    settings, feed, bounds, expect = setup.settings or {}, setup.feed or {}, setup.bounds or {}, config["expect"]
    after = setup.loops - bounds.get("warmup_loops", 0)
    enough = after >= expect["min_loops_after_warmup"] and setup.loops - 1 >= expect["min_wraps"]
    listed = (setup.scenarios or {}).get("list", [])
    unknown = [item for item in config["impact"]["scenarios"] if item not in [entry["name"] for entry in listed]]
    local = str(settings.get("bind", "")).startswith("127.") or settings.get("bind") in ("localhost", "::1")
    right = problem is None and feed.get("aggregator") is True and local and enough and not unknown \
        and settings.get("frame_schema") == frames.SCHEMA \
        and 0 < settings.get("display_hz_max", 0) <= expect["display_hz_max"]
    grader.check(name, "profile", right,
                 f"{setup.profile_path.name} declares the page server of a deployment ({settings.get('status')}): it "
                 f"binds to {settings.get('bind')}, which is this host alone, on port {settings.get('port')}; it sends "
                 f"{settings.get('display_hz_max'):g} frames per second at most, of the schema "
                 f"{settings.get('frame_schema')}; the timeline holds {settings.get('timeline_s'):g} s; the evaluator "
                 f"overlay is {'on' if settings.get('evaluator_overlay') else 'off'}; and a deployment starts it "
                 f"{'by default' if settings.get('start') else 'only when it is told to, with --gui on'}. The aggregator "
                 f"that writes the stream runs beside every deployment, at {feed.get('cadence_hz')} records per second. "
                 f"The page server of this gate listens on port {setup.port}, a deployment waits {setup.wait_s:g} s for "
                 f"its viewer, the list holds {len(listed)} scenarios, and the continuous deployment runs {setup.loops} "
                 f"loops, {after} after the warm-up" if right else
                 problem or f"the profile turns the aggregator off, binds the page server to another host than this one, "
                            f"declares more than {expect['display_hz_max']} frames per second or another frame schema, "
                            f"names no scenario {', '.join(unknown) or 'of the impact case'}, or the continuous "
                            f"deployment has fewer than {expect['min_loops_after_warmup']} loops after its warm-up")
    return {"s44_run": str(s44_run), "s43_run": manifest.get("s43_run"), "s36_run": manifest.get("s36_run"),
            "s35_run": manifest.get("s35_run"), "archived": {key: str(path) for key, path in held.items()},
            "archived_records": records, "settings": setup.settings, "loops": setup.loops, "port": setup.port,
            "wait_s": setup.wait_s, "viewers": setup.viewers.describe()}


def numbers_of(got):
    """The record numbers of the events that a viewer read, and the tokens of their streams."""
    return [int(text.rpartition("-")[2]) for text, _ in got], sorted({text.rpartition("-")[0] for text, _ in got})


def run_replay(setup, grader):
    name, speed = "replay", setup.config["replay"]["speed"]
    out = setup.out / "replay"
    out.mkdir(exist_ok=True)
    before = listing(setup.s44_out)
    made, wrong, shown = {}, [], {}
    for key, path in sorted(setup.archived.items()):
        records = sources.read_recording(path)
        again = list(page_server.frames_of(records, False, "replay"))
        wanted = {frame["id"]: page_server.encode(frame) for frame in again}
        got, cut = [], max(min(len(records) // 3, 6), 1)
        began = time.monotonic()
        with Server(out / f"{key}.log", "--replay", path, "--operation", "test", "--speed", speed) as server:
            first = page_server.watch(server.port, viewer="remote")
            for event_id, frame in first:
                if event_id is not None:
                    got.append((event_id, frame))
                if len(got) >= cut or frame.get("final"):
                    break
            first.close()
            # The viewer went away and comes back with the ID of the last event it holds, as a browser does.
            resumed = len(got)
            if got and not got[-1][1].get("final"):
                got += [(event_id, frame) for event_id, frame in
                        page_server.watch(server.port, viewer="remote", last_id=got[-1][0]) if event_id is not None]
            closed = None
            try:
                closed = [frame for _, frame in page_server.watch(server.port, viewer="remote", last_id=got[-1][0])]
            except KpiError as error:
                closed = "status 204" in str(error)
            word = server.end()
        took = time.monotonic() - began
        numbers, tokens = numbers_of(got)
        told = []
        if word is None:
            wrong.append(f"{key}: the server left no last word")
            continue
        chain, problems = chain_facts(records, word, False, "replay")
        told += problems
        missing = sorted(set(range(numbers[0], len(records))) - set(numbers)) if numbers else []
        if not numbers or numbers != sorted(set(numbers)) or numbers[-1] != len(records) - 1 or len(tokens) != 1 \
                or set(missing) - set(chain["unsent"]):
            told.append(f"a viewer read the IDs {numbers[:4]} to {numbers[-4:]} of a stream of {len(records)} records: "
                        "they are not in order, hold one twice, miss a frame that the server sent, or do not end with "
                        "the last record")
        other = [number for (_, frame), number in zip(got, numbers) if page_server.encode(frame) != wanted.get(number)]
        if other:
            told.append(f"{len(other)} frame(s) that the viewer read are not those of their records, first record {other[0]}")
        if not got or got[-1][1].get("final") is not True or closed is not True:
            told.append("the last frame is not marked as the last one, or a viewer that holds it is not told to stop "
                        "asking")
        facts, problems = picture_facts(records, again)
        told += problems
        if facts["table_final"] is not True:
            told.append("the last frame does not hold the table of verdicts")
        shown[key] = dict(facts, chain=chain, seconds=took, read=len(got), first_read=numbers[0] if numbers else None,
                          resumed_at=resumed, viewer_missed=len(missing), operation=records[0]["operation"],
                          stream_sha256=digest(sources.stream_path(path)))
        made[key] = (records, word)
        wrong += [f"{key}: {text}" for text in told]
    grader.check(name, "frames", not wrong and set(made) == set(setup.archived) and bool(made),
                 f"python scripts/serve_gui.py --replay DIR --operation test --speed {speed:g} played each stream of the "
                 f"Sprint 4.4 run once, without hardware, and a viewer read it as a browser does: "
                 + "; ".join(f"{key}, {item['frames']} records in {item['seconds']:.1f} s, read from record "
                             f"{item['first_read']} on with one reconnect behind {item['resumed_at']} events, which "
                             f"resumed with Last-Event-ID" for key, item in shown.items())
                 + ". The IDs are those of the records behind the token of their stream, in order and none twice; every "
                 "frame that was read has the bytes that the logic of the page gives for its record; the digest that "
                 "each server chained over the frames it sent is the one that the stream gives again ("
                 + ", ".join(f"{key} {item['chain']['emitted']} sent and {item['chain']['coalesced']} left unsent"
                             for key, item in shown.items())
                 + "); the last frame is marked as the last, and a viewer that holds it is told to stop asking"
                 if not wrong and made else "; ".join(wrong[:3]) or "no stream was played")
    whole = bool(shown) and all(not item["null_frames"] and not item["empty_frames"] and not item["unmarked"]
                                and item["table_final"] for item in shown.values())
    loops = shown.get("continuous") or {}
    grader.check(name, "picture", whole and not wrong and loops.get("wraps", 0) >= 1,
                 "on the recorded streams the page shows what the card asks: "
                 + "; ".join(f"{key}: from record {item['first_visit_seq']} on, where the first visit is counted, none "
                             f"of {item['behind_first_visit']} frames prints {frames.NULL} and none holds an empty "
                             f"panel; {item['scenario_boundaries']} scenario boundaries and {item['wraps']} wrap(s) are "
                             f"marked on the timeline of the frame in which they happen; {item['greyed_frames']} frames "
                             f"grey a panel, for {item['stale_records']} stale records; the last frame is the table of "
                             "verdicts" for key, item in shown.items())
                 if whole and not wrong else "; ".join(wrong[:3]) or "a recorded stream shows an empty panel, a null "
                 "value behind the first visit, an unmarked wrap or no table of verdicts")
    # ---- Without a flag a recording wraps: the first record follows the last with a new event ID.
    key = "test" if "test" in made else next(iter(made), None)
    wrap = {"read": 0}
    if key is not None:
        records = made[key][0]
        fast = max(speed, (records[-1]["t_host_ns"] - records[0]["t_host_ns"]) / 1e9 / 3.0)
        with Server(out / "wrap.log", "--replay", setup.archived[key], "--speed", f"{fast:.3f}") as server:
            for event_id, frame in page_server.watch(server.port):
                if event_id is None:
                    continue
                wrap["read"] += 1
                if frame["replay_loop"] == 1 or wrap["read"] > 4 * len(records):
                    wrap.update(id=int(event_id.rpartition("-")[2]), seq=frame["seq"], replay_loop=frame["replay_loop"],
                                badge=frame["header"]["badge"]["text"], final=frame["final"], records=len(records),
                                operation=server.listening["source"]["operation"], speed=fast)
                    break
            server.end()
    wrapped = wrap.get("replay_loop") == 1 and wrap["id"] == wrap["records"] + wrap["seq"] and wrap["final"] is False \
        and wrap["operation"] == "continuous" and wrap["badge"] == "Replay"
    grader.check(name, "wrap", wrapped,
                 f"with no --operation the server takes continuous: the recording of {key}, {wrap.get('records')} records "
                 f"at {wrap.get('speed', 0):.0f} times its pace, wrapped from its last record to its first. The frame of "
                 f"record {wrap.get('seq')} came again with the event ID {wrap.get('id')}, beyond every ID of the first "
                 f"time through, under the label {wrap.get('badge')} with a replay loop of 1, and no frame was marked "
                 "as the last: a showing without the hardware always has a picture" if wrapped else
                 f"a recording that wraps did not send a frame of replay loop 1 with a new event ID: {json.dumps(wrap)}")
    changed = listing(setup.s44_out) != before
    grader.check(name, "read_only", not changed and bool(before),
                 f"the {len(before)} files of the Sprint 4.4 run have the names, sizes and modification times they had "
                 "before the replays: a page server opens the stream for reading and writes no file" if not changed else
                 "a file of the Sprint 4.4 run was added, removed or written while its streams were played")
    setup.shown.update({f"s44-{key}": item for key, item in shown.items()})
    return {"streams": shown, "wrap": wrap, "files": len(before)}


def verdicts_check(setup, name, status):
    """Every counted visit of a deployment functions, on all five checks, with kpi from the live stream."""
    bundle = setup.bundles[name]
    manifest, visits = bundle.manifest, bundle.ended()
    failed = [item for item in visits if item["verdict"] != "functions"]
    exact = all([check["state"] for check in item["checks"]] == ["passed"] * len(dep.CHECKS) for item in visits)
    whole = not failed and exact and status == 0 and manifest["exit_status"] == 0 and bool(visits) and not bundle.problems
    return whole, failed, visits


def page_checks(setup, grader, name, where):
    """The two checks that the pass and the loops share: who was attached, and what the server sent."""
    bundle = setup.bundles[name]
    page = (bundle.manifest.get("bench") or {}).get("page") or {}
    prepared = bundle.start["prepared"].get("page") or {}
    wrong = attachment_problems(page, where, setup.stand_in)
    waited = prepared.get("waited") or {}
    process = prepared.get("process") or {}
    grader.check(name, "attached", not wrong and bool(waited),
                 f"the manifest of the deployment records its page under bench.page: a server ran beside it, the process "
                 f"{page.get('pid')} on {page.get('bind')}:{page.get('port')}, and took viewers that say they are "
                 f"{page.get('expect')}. The deployment waited {waited.get('s', 0):.1f} s for one before its first visit, "
                 f"and {len(page.get('attachments') or [])} attached: {seen_of(page.get('attachments'))}. Viewers that "
                 f"said something else were refused {sum((page.get('refused') or {}).values())} time(s)"
                 + ("; these viewers are stand-ins and no browser" if setup.stand_in else
                    f". The address was {process.get('url')}, from the second machine through {process.get('tunnel')}")
                 if not wrong and waited else "; ".join(wrong[:3]) or "the deployment did not wait for its viewer")
    word = setup.words.get(name)
    if word is None:
        grader.check(name, "frames", False, f"the page server left no last word in {page_server.LOG_FILE} of the deployment")
        return {"page": page}
    records, made, evaluator = frames_of_deployment(bundle)
    chain, problems = chain_facts(records, word, evaluator)
    facts, told = picture_facts(records, made)
    if word.get("ended") is not True:
        problems.append("the server ended before it sent the last frame of the stream")
    cost, rate = word["process"], None
    if cost.get("wall_s"):
        rate = chain["emitted"] / cost["wall_s"]
    if rate is None or rate > setup.config["expect"]["display_hz_max"]:
        problems.append(f"the server sent {rate} frames per second in the mean, above the bound")
    lost = sum(item["dropped"] for item in word.get("attachments") or [])
    grader.check(name, "frames", not problems,
                 f"the server read {chain['records']} records of {kpi.STREAM_FILE} as the aggregator appended them and "
                 f"sent {chain['emitted']} frames, {chain['coalesced']} left unsent because a newer one was due at the "
                 f"same tick. The digest that it chained over the bytes of every frame it sent, {chain['sha256'][:16]}, "
                 f"is the one that the logic of the page gives again from {kpi.STREAM_FILE}: every number that a viewer "
                 f"was sent can be made again from the stream. It sent {rate:.2f} frames per second in the mean against "
                 f"{word['display_hz_max']:g} at most, the largest of {facts['largest_frame_bytes']} bytes, the last "
                 f"marked as the last; its viewers lost {lost} frame(s) to a full queue"
                 if not problems else "; ".join(problems[:3]))
    setup.shown[name] = dict(facts, chain=chain, evaluator=evaluator, stream_sha256=digest(bundle.directory / kpi.STREAM_FILE))
    return {"page": page, "chain": chain, "picture": facts, "picture_problems": told, "word": word, "rate_hz": rate,
            "viewers_lost": lost}


def run_test(setup, grader):
    name = "test"
    status = setup.deploy(name, ["--operation", "test"], "remote")
    bundle = setup.bundles.get(name)
    if bundle is None or bundle.manifest is None:
        grader.check(name, "pass", False, f"the runner ended with status {status} and left no deployment: see the lines "
                                          f"of its preparation above ({setup.out / name / run_demo.PREPARE_FILE}), and "
                                          f"{page_server.LOG_FILE} for the viewer it waited for")
        return {}
    whole, failed, visits = verdicts_check(setup, name, status)
    order, names = [item["scenario"] for item in bundle.visits], setup.names()
    once = order == names and bundle.manifest["ended"] == "test"
    grader.check(name, "pass", whole and once,
                 f"python scripts/run_demo.py --operation test --gui on launched {len(order)} visits beside the page "
                 f"server, every scenario of the list exactly once and in list order, and ended with status 0: each of "
                 f"{len(visits)} scenarios passed the checks {', '.join(dep.CHECKS)}" if whole and once else
                 f"{len(failed)} scenario(s) do not function, first {failed[0]['scenario']} at {failed[0]['first_failed']}: "
                 f"{str(failed[0]['detail'])[:500]}" if failed else
                 f"the runner ended with status {status}, or the pass launched {', '.join(order) or 'nothing'}")
    measured = page_checks(setup, grader, name, "remote")
    facts = measured.get("picture")
    if facts is None:
        return dict(measured, status=status)
    records, made, _ = frames_of_deployment(bundle)
    last = made[-1]
    mine = [(row["name"], (row["verdict"] or {}).get("text")) for row in last["program"]["rows"]]
    theirs = [(row["scenario"], row["verdict"]) for row in bundle.manifest["scenarios"]]
    starting = [frame for frame in made[:first_counted(records) or 0]]
    waits = sum(frames.NULL in frames.texts(frame) for frame in starting)
    right = last["program"]["table_final"] and last["final"] and mine == theirs and last["phase"] == "ended" \
        and not measured["picture_problems"] and all(row["figures"] for row in last["program"]["rows"])
    grader.check(name, "verdicts", right,
                 f"the page of the pass ends on a table with one row per scenario, {len(mine)}: its verdict, its counts "
                 f"and the first check that failed, "
                 + ", ".join(f"{scenario} {verdict}" for scenario, verdict in mine)
                 + f", as the manifest of the deployment holds them. That frame is marked as the last, and the page "
                 f"closes its connection on it and waits for no further event. Before the first visit was counted, "
                 f"{waits} of {len(starting)} frames print {frames.NULL} for a figure that no visit has measured yet, "
                 f"and none of the {facts['behind_first_visit']} behind it does"
                 if right else "; ".join(measured["picture_problems"][:2]) or
                 "the last frame of the pass is not the table of verdicts of its manifest")
    return dict(measured, status=status, verdicts=mine, frames_before_first_visit=len(starting), null_before=waits)


def run_continuous(setup, grader):
    name, expect = "continuous", setup.config["expect"]
    status = setup.deploy(name, ["--loops", str(setup.loops)], "remote")
    bundle = setup.bundles.get(name)
    if bundle is None or bundle.manifest is None:
        grader.check(name, "loops", False, f"the runner ended with status {status} and left no manifest of a deployment")
        return {}
    whole, failed, visits = verdicts_check(setup, name, status)
    manifest, names = bundle.manifest, setup.names()
    loops = manifest["loops"]
    after = loops["complete"] - loops["warmup"]
    order = [item["scenario"] for item in bundle.visits]
    looped = order == names * loops["complete"] and after >= expect["min_loops_after_warmup"] \
        and loops["wraps"] >= expect["min_wraps"] and manifest["operation"] == "continuous"
    grader.check(name, "loops", whole and looped,
                 f"python scripts/run_demo.py --loops {setup.loops} --gui on ran {len(order)} visits beside the page "
                 f"server: every scenario in list order in each of {loops['complete']} loops, {after} after the warm-up, "
                 f"with {loops['wraps']} wrap(s) from the last scenario to the first. Every visit functions on the checks "
                 f"{', '.join(dep.CHECKS)}, and the runner ended with status 0" if whole and looped else
                 f"{len(failed)} visit(s) do not function, first {failed[0]['visit']} at {failed[0]['first_failed']}: "
                 f"{str(failed[0]['detail'])[:500]}" if failed else
                 f"the deployment ran {loops['complete']} loops with {loops['wraps']} wrap(s) and ended with status {status}")
    measured = page_checks(setup, grader, name, "remote")
    facts = measured.get("picture")
    if facts is None:
        return dict(measured, status=status)
    told = measured["picture_problems"]
    shows = not told and facts["wraps"] == loops["wraps"] and facts["scenario_boundaries"] >= len(order) - 1 \
        and facts["behind_first_visit"] > 0
    grader.check(name, "picture", shows,
                 f"in the operation continuous the page always shows measurements: from record "
                 f"{facts['first_visit_seq']} on, where the first visit is counted, none of {facts['behind_first_visit']} "
                 f"frames prints {frames.NULL} and none holds an empty panel, through every transition and through "
                 f"{facts['wraps']} wrap(s); the three tiles keep the values of the newest visit that measured them. A "
                 f"panel is greyed only where the stream says stale: {facts['greyed_frames']} frames for "
                 f"{facts['stale_records']} stale records. The timeline marks each of {facts['scenario_boundaries']} "
                 f"scenario boundaries and each of {facts['wraps']} wraps in the frame in which it happens"
                 if shows else "; ".join(told[:3]) or
                 f"the timeline marks {facts['wraps']} wrap(s) and {facts['scenario_boundaries']} scenario boundaries, and "
                 f"the deployment had {loops['wraps']} and {len(order) - 1}")
    return dict(measured, status=status, loops=loops["complete"], wraps=loops["wraps"], visits=len(visits))


def run_inventory(setup, grader):
    name, measured = "inventory", {}
    cpus = read_json(ROOT / setup.bounds["launch_config"])["cpus"]
    tools, phy = set(samplers.parse_cpus(cpus["tools"])), set(samplers.parse_cpus(cpus["receiver"]))
    online = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set()
    seen, wrong, placed, costs, files = {}, [], [], {}, []
    for key in ("test", "continuous"):
        bundle, stream, word = setup.bundles.get(key), setup.streams.get(key), setup.words.get(key)
        if bundle is None or stream is None or word is None:
            wrong.append(f"{key}: the deployment holds no stream or no last word of its page server")
            continue
        process = ((bundle.start["prepared"].get("page") or {}).get("process")) or {}
        found, pid = inventory_of(bundle), process.get("pid")
        sampled_clients = sorted({client for record in stream.records
                                  for client in ((record["system"]["mps"]["value"] or {}).get("clients") or [])})
        seen[key] = dict(found, pid=pid, sampled_clients=sampled_clients)
        if pid is None or word.get("pid") != pid:
            wrong.append(f"{key}: the frames were sent by the process {word.get('pid')} and the runner started {pid}")
        for label, pids in (("a client of the MPS daemon", found["clients"]), ("a compute process of the GPU",
                            found["compute"]), ("a process of a launch", found["launched"]),
                            ("a client in a list the aggregator sampled", sampled_clients)):
            if pid in pids:
                wrong.append(f"{key}: the page server {pid} is {label}")
        cost = word["process"]
        applied = set(cost.get("cpus") or [])
        costs[key] = dict(cost, frames=word["frames"]["emitted"], viewers=word["ever"])
        if not applied or not applied <= tools or applied & phy or cost.get("cuda_visible_devices") != "" \
                or cost.get("maps_cuda") is not False or word.get("loopback") is not True:
            placed.append(f"{key}: the page server ran on the CPUs {sorted(applied)}, with CUDA_VISIBLE_DEVICES "
                          f"{cost.get('cuda_visible_devices')!r}, maps_cuda {cost.get('maps_cuda')} and loopback "
                          f"{word.get('loopback')}")
        read = [str(Path(path).resolve()) for path in word.get("files_read") or []]
        if read != [str(page_server.PAGE_FILE.resolve()), str((bundle.directory / kpi.STREAM_FILE).resolve())] \
                or word.get("files_written") != []:
            files.append(f"{key}: the page server read {read} and wrote {word.get('files_written')}")
        mine = {path.name for path in bundle.directory.iterdir()}
        theirs = {path.name for path in setup.archived[key].iterdir()} if key in setup.archived else set()
        if mine - theirs != {page_server.LOG_FILE}:
            files.append(f"{key}: beside the files of a deployment of Sprint 4.4 the directory holds "
                         f"{sorted(mine - theirs)}")
    readings = sum(item["readings"] for item in seen.values())
    grader.check(name, "process", not wrong and len(seen) == 2 and (readings > 0 or setup.rehearsal),
                 "the page server is neither an MPS client nor a GPU compute process: "
                 + "; ".join(f"in the deployment {key} it was the process {item['pid']}, which is in none of the "
                             f"{item['readings']} inventories of {item['visits']} launches, {len(item['clients'])} "
                             f"client(s) of the daemon and {len(item['compute'])} compute process(es) in all, in no client "
                             f"list that the aggregator sampled, and no process of a launch" for key, item in seen.items())
                 if not wrong and seen else "; ".join(wrong[:3]) or "no deployment holds the inventory of a launch")
    grader.check(name, "placement", not placed and len(costs) == 2,
                 f"the page server ran on the CPUs of the tools, {cpus['tools']}, of which this host gave it "
                 + " and ".join(f"{sorted(set(cost.get('cpus') or []))} in {key}" for key, cost in costs.items())
                 + f", and on none of the PHY CPU set {cpus['receiver']}; CUDA_VISIBLE_DEVICES was the empty string for "
                 "it, so no CUDA context can exist in it, and its last word says that it maps no CUDA library; it "
                 "listened on this host alone"
                 + ("" if len(online) >= 16 else f" (this host has {len(online)} CPUs online)")
                 if not placed and costs else "; ".join(placed[:2]) or "no server archived its placement")
    grader.check(name, "files", not files and len(costs) == 2,
                 f"the page server opened two files, both for reading: gui/index.html and {kpi.STREAM_FILE} of its "
                 f"deployment, which the aggregator writes and no timed process does. It wrote none. A deployment of this "
                 f"gate holds the files of a deployment of Sprint 4.4 and one more, {page_server.LOG_FILE}, which the "
                 "runner opens for what the server prints: one line for its start, for every viewer that attached, was "
                 "refused or went away, and for its end" if not files and costs else
                 "; ".join(files[:2]) or "no server archived the files it opened")
    priced = [cost for cost in costs.values() if type(cost.get("cpu_s")) in (int, float) and cost.get("wall_s")]
    grader.check(name, "cost", len(priced) == 2,
                 "the CPU cost of the page server is archived in its last word, recorded and not graded: "
                 + "; ".join(f"{key} {cost['cpu_s']:.2f} s of CPU in {cost['wall_s']:.1f} s, {100.0 * cost['cpu_share']:.2f} "
                             f"percent of one CPU, for {cost['frames']} frames to {cost['viewers']} viewer(s)"
                             for key, cost in costs.items())
                 if len(priced) == 2 else "a server archived no CPU time")
    measured.update(processes=seen, cost=costs, cpus={"tools": cpus["tools"], "phy": cpus["receiver"]})
    return measured


def run_impact(setup, grader):
    name, plan = "impact", setup.config["impact"]
    if not plan["order"]:
        grader.check(name, "arms", True, "the configuration names no arm: no short deployment was run, and nothing is "
                                         "compared")
        return {"arms": {}, "order": []}
    selected = [item for pair in (("--scenario", scenario) for scenario in plan["scenarios"]) for item in pair]
    runs, wrong = [], []
    for position, arm in enumerate(plan["order"]):
        key, where = f"impact/{position:02d}-{arm}", ARMS[arm]
        status = setup.deploy(key, ["--loops", str(plan["loops"]), *selected], where)
        reading = gpu_clients()
        bundle = setup.bundles.get(key)
        if bundle is None or bundle.manifest is None or status != 0:
            wrong.append(f"{key}: the deployment ended with status {status}")
            continue
        visits = []
        for visit in bundle.ended():
            card = read_json(bundle.directory / visit["directory"] / dep.CARD_FILE)
            visits.append(dict(figures_of(card, bundle.directory / visit["directory"], plan["gap_us"]),
                               visit=visit["visit"], scenario=visit["scenario"], loop=visit["loop"],
                               warmup=bool(visit.get("warmup"))))
            if visit["verdict"] != "functions":
                wrong.append(f"{key}: {visit['visit']} fails at {visit['first_failed']}")
        page = (bundle.manifest.get("bench") or {}).get("page") or {}
        if where is None:
            if page.get("server") is not False or (bundle.directory / page_server.LOG_FILE).exists():
                wrong.append(f"{key}: the arm runs no page server, and the deployment records one")
        else:
            wrong += [f"{key}: {text}" for text in attachment_problems(page, where, setup.stand_in)]
        if bundle.manifest["operation"] != "continuous":
            wrong.append(f"{key}: the deployment ran in the operation {bundle.manifest['operation']}")
        word = setup.words.get(key) or {}
        runs.append({"arm": arm, "position": position, "directory": key, "visits": visits,
                     "page": {"server": page.get("server"), "viewers": page.get("viewers"),
                              "attachments": page.get("attachments"), "refused": page.get("refused"),
                              "frames": (word.get("frames") or {}).get("emitted"),
                              "cpu_share": (word.get("process") or {}).get("cpu_share")},
                     "gpu_clients": reading, "graphics_clients": graphics_of(reading),
                     "mps_clients": len(inventory_of(bundle)["clients"])})
    setup.viewers.close_local()
    arms = {arm: {"viewer": ARMS[arm] or "none", "runs": [run["directory"] for run in runs if run["arm"] == arm]}
            for arm in ARMS}

    def graded(arm, scenario):
        """The visits of one scenario in the loops behind the warm-up, over every deployment of one arm."""
        return [visit for run in runs if run["arm"] == arm for visit in run["visits"]
                if visit["scenario"] == scenario and not visit["warmup"]]

    def medians(arm, scenario, group, field):
        return [visit[group][field]["p50"] for visit in graded(arm, scenario)
                if visit[group] is not None and visit[group][field]["p50"] is not None]

    def said(values):
        return " and ".join(f"{value:.1f}" for value in values) or "none"

    compared = []

    def against(scenario, group, field, *pairs):
        """One arm against another in the mean, beside the most that two visits of one arm differ by.

        A few medians are no distribution. What they can say is whether two arms differ by more
        than one arm differs from itself, so both figures are recorded, and neither is graded.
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
        return ", ".join(parts) + ", and " + (f"two visits of one arm differ by up to {max(spreads):.1f}" if spreads else
                                              "no arm has two visits, so no two visits of one arm are compared")

    tails = {}
    for arm in ARMS:
        mine = [visit for run in runs if run["arm"] == arm for visit in run["visits"]]
        waits = [visit["waits"] for visit in mine if visit["waits"] is not None]
        largest = [found["largest_us"] for found in waits if found["largest_us"] is not None]
        tails[arm] = {"visits": len(mine), "visits_with_a_sensor": len(waits),
                      "windows": sum(found["windows"] for found in waits),
                      "gap_windows": sum(found["gap_windows"] for found in waits),
                      "visits_with_a_gap": sum(bool(found["gap_windows"]) for found in waits),
                      "over_1_ms": sum(found["over_1_ms"] for found in waits),
                      "largest_wait_us": max(largest) if largest else None,
                      "late_windows": sum(visit["sensing"]["late"] for visit in mine if visit["sensing"] is not None),
                      "skipped_releases": sum(visit["radio"]["skipped"] for visit in mine if visit["radio"] is not None)}
        arms[arm].update(tails[arm], graphics_clients=[run["graphics_clients"] for run in runs if run["arm"] == arm],
                         service_p50_us={scenario: medians(arm, scenario, "radio", "service_us")
                                         for scenario in plan["scenarios"]},
                         boundary_p50_us={scenario: medians(arm, scenario, "sensing", "boundary_us")
                                          for scenario in plan["scenarios"]})
    grader.check(name, "arms", not wrong and len(runs) == len(plan["order"]),
                 f"{len(runs)} short deployments of {', '.join(plan['scenarios'])} ran in the operation continuous, which "
                 f"is the operation that is shown, {plan['loops']} loops each and in one session, in the order "
                 f"{', '.join(plan['order'])}: page_off starts no page server, page_remote attaches the page from the "
                 "second machine, and page_local attaches it on this host. Every visit of every arm functions, and the "
                 "manifest of each deployment records who was attached: "
                 + "; ".join(f"{run['directory']} {', '.join(run['page']['viewers'] or []) or 'no server'}" for run in runs)
                 + ("; these viewers are stand-ins and no browser" if setup.stand_in else "")
                 if not wrong and runs else "; ".join(wrong[:3]) or "no short deployment ran")
    lines = []
    for scenario in plan["scenarios"]:
        lines.append(f"{scenario}: PUSCH service, median in us, page off "
                     f"{said(medians('page_off', scenario, 'radio', 'service_us'))}, remote "
                     f"{said(medians('page_remote', scenario, 'radio', 'service_us'))}, local "
                     f"{said(medians('page_local', scenario, 'radio', 'service_us'))}; "
                     + against(scenario, "radio", "service_us", ("page_remote", "page_off"), ("page_local", "page_off")))
        if any(medians(arm, scenario, "sensing", "boundary_us") for arm in ARMS):
            lines.append(f"{scenario}: cuSense boundary, median in us, page off "
                         f"{said(medians('page_off', scenario, 'sensing', 'boundary_us'))}, remote "
                         f"{said(medians('page_remote', scenario, 'sensing', 'boundary_us'))}, local "
                         f"{said(medians('page_local', scenario, 'sensing', 'boundary_us'))}; "
                         + against(scenario, "sensing", "boundary_us", ("page_remote", "page_off"),
                                   ("page_local", "page_off")))
    lines.append("the tail, over every visit of an arm with its warm-up loop: "
                 + "; ".join(f"{arm} {item['gap_windows']} of {item['windows']} scored windows whose last record waited "
                             f"more than {plan['gap_us']:g} us for the consumer, in {item['visits_with_a_gap']} of "
                             f"{item['visits_with_a_sensor']} visits, {item['over_1_ms']} of them over 1 ms, the largest "
                             + ("none" if item["largest_wait_us"] is None else f"{item['largest_wait_us']:.1f} us")
                             + f", and {item['late_windows']} late window(s)" for arm, item in tails.items()))
    lines.append(clients_said(runs, setup.stand_in))
    if runs:
        grader.note(name, f"recorded and not graded, {len(runs) // len(ARMS)} deployment(s) per arm, in us: "
                          + ". ".join(lines) + ". Two visits of one arm bound what a session moves by itself: a "
                          "difference between two arms that is no larger is not resolved by these deployments. A wait of "
                          "the last record is the time from its publication on the ring to the moment the sensor saw it, "
                          "from the marks of the decision lines")
    record = {"schema": IMPACT_SCHEMA, "run_id": setup.out.name, "rehearsal": setup.rehearsal, "graded": False,
              "viewers": setup.viewers.describe(), "operation": "continuous", "loops": plan["loops"],
              "scenarios": plan["scenarios"], "order": plan["order"], "gap_us": plan["gap_us"],
              "rule": "an arm is a deployment with its own page server or none. Medians are compared over the visits "
                      "behind the warm-up loop, the tail is counted over every visit. A gap window is a scored window "
                      "whose last record waited more than gap_us from its publication on the ring to the moment the "
                      "sensor saw it (marks.t_notify_ns - t_publish_ns of its decision line); a late window is one that "
                      "the scorecard of its visit counts as late. Nothing of this file is graded",
              "arms": arms, "runs": runs, "comparisons": compared, "graphics_clients_added_on_this_host": clients_added(runs)}
    write_json(setup.out / IMPACT_FILE, record)
    setup.impact = record
    return {"order": plan["order"], "scenarios": plan["scenarios"], "arms": arms, "comparisons": compared,
            "stand_ins": setup.viewers.facts()}


def run_screens(setup, grader):
    name, pictures = "screens", setup.args.png == "required"
    out = setup.out / "screens"
    out.mkdir(exist_ok=True)
    wrong, made = [], {}
    for key in ("continuous", "test"):
        bundle = setup.bundles.get(key)
        if bundle is None:
            wrong.append(f"{key}: no deployment of this gate")
            continue
        evaluator = bool((bundle.start["prepared"].get("page") or {}).get("evaluator_overlay"))
        began = time.monotonic()
        done = serve_gui("--live", bundle.directory, "--screens", out / key, "--png", "on" if pictures else "off",
                         "--evaluator", "on" if evaluator else "off")
        (out / f"{key}.log").write_text(done.stdout + done.stderr, encoding="ascii", errors="replace")
        if done.returncode != 0 or not (out / key / screens.INDEX_FILE).is_file():
            wrong.append(f"{key}: python scripts/serve_gui.py --live DIR --screens OUT ended with status {done.returncode}: "
                         + (done.stderr or done.stdout).strip()[-300:])
            continue
        index = read_json(out / key / screens.INDEX_FILE)
        records = sources.read_recording(bundle.directory / kpi.STREAM_FILE)
        told = screens.problems(index, records, directory=out / key)
        names = [item["name"] for item in index["screens"]]
        if index["stream_sha256"] != digest(bundle.directory / kpi.STREAM_FILE) or index["mode"] != "live":
            told.append("the index does not name the stream of the deployment as it is")
        if pictures and index["pictures"] != len(index["screens"]):
            told.append(f"{len(index['screens']) - index['pictures']} page(s) have no picture: "
                        + str(next(item["png_reason"] for item in index["screens"] if item["png"] is None)))
        for item in index["screens"]:
            if item["png"] is not None and (out / key / item["png"]).read_bytes()[:8] != screens.PNG_MAGIC:
                told.append(f"{item['png']} is no PNG file")
        # The same record through the server of a replay: the label differs, and no figure does.
        again = {frame["seq"]: frame for frame in page_server.frames_of(records, evaluator, "replay")}
        live = {frame["seq"]: frame for frame in page_server.frames_of(records, evaluator, "live")}
        if any(frames.texts(again[item["seq"]]) != frames.texts(live[item["seq"]]) for item in index["screens"]):
            told.append("a replay of the stream prints other figures than the page of the deployment did")
        made[key] = {"directory": f"screens/{key}", "index": f"screens/{key}/{screens.INDEX_FILE}", "names": names,
                     "pictures": index["pictures"], "browser": index["browser"], "seconds": time.monotonic() - began,
                     "stream": f"{key}/{kpi.STREAM_FILE}", "stream_sha256": index["stream_sha256"],
                     "again": f"python scripts/serve_gui.py --live {bundle.directory} --snapshot SEQ --output FILE",
                     "replay": f"python scripts/serve_gui.py --replay {bundle.directory}",
                     "screens": [{key_: item[key_] for key_ in ("name", "seq", "page", "png", "page_sha256", "png_sha256",
                                                              "why")} for item in index["screens"]]}
        wrong += [f"{key}: {text}" for text in told]
    loops, once = made.get("continuous") or {}, made.get("test") or {}
    wanted = [f"{position + 1:02d}-{scenario}" for position, scenario in enumerate(setup.names())]
    whole = not wrong and loops.get("names", [])[:len(wanted)] == wanted and "wrap" in loops.get("names", []) \
        and "verdicts" in once.get("names", [])
    grader.check(name, "pages", whole,
                 f"python scripts/serve_gui.py --live DIR --screens OUT wrote the page of the continuous deployment for "
                 f"every scenario of the list, {len(wanted)}, each at the record in which its newest visit got its "
                 f"verdict, one at the newest wrap from the last scenario to the first, and one at the end; and of the "
                 f"pass the table of verdicts with the page of each scenario: {len(loops.get('names', []))} and "
                 f"{len(once.get('names', []))} pages. A page is one file with the frame of its record in it, which "
                 "opens in any browser without a server. Each was made again from the stream of its deployment and has "
                 "the same bytes, and a replay of that stream prints the same figures under the label Replay: "
                 + f"{screens.INDEX_FILE} of each directory names the stream with its digest, the record of every page "
                 "and the command that writes it again"
                 if whole else "; ".join(wrong[:3]) or
                 f"the pages of the continuous deployment are {loops.get('names')} and those of the pass "
                 f"{once.get('names')}: a scenario, the wrap or the table of verdicts is missing")
    drawn = sum(item["pictures"] for item in made.values())
    if pictures:
        grader.check(name, "pictures", whole and drawn == sum(len(item["names"]) for item in made.values()) and drawn > 0,
                     f"{drawn} pictures, one of every page, drawn by {loops.get('browser')} without a display and without "
                     f"the GPU, {screens.WIDTH} by {screens.HEIGHT} pixels in the light theme, behind the deployments "
                     f"and beside nothing that is timed (screens/continuous, screens/test)" if whole and drawn else
                     "; ".join(wrong[:3]) or "no picture was drawn")
    else:
        grader.note(name, "--png off: the pages are archived and no picture of them was drawn, so the hardware gate stays "
                          "open. A page opens in any browser; python scripts/serve_gui.py --live DIR --screens OUT "
                          "draws the pictures on a host with chromium or firefox")
    setup.screens = made
    return made


def run_records(setup, grader, measured):
    name = "records"
    deployments = {}
    for key in ("test", "continuous"):
        bundle, word = setup.bundles.get(key), setup.words.get(key)
        if bundle is None or word is None:
            continue
        page = (bundle.manifest.get("bench") or {}).get("page") or {}
        deployments[key] = {"directory": key, "stream": f"{key}/{kpi.STREAM_FILE}",
                            "stream_sha256": digest(bundle.directory / kpi.STREAM_FILE),
                            "log": f"{key}/{page_server.LOG_FILE}", "run_id": bundle.start["run_id"],
                            "operation": bundle.start["operation"], "exit_status": setup.statuses.get(key),
                            "page": {field: page.get(field) for field in ("server", "attached", "viewer", "viewers",
                                                                           "expect", "refused", "bind", "port", "loopback",
                                                                           "attachments", "said")},
                            "prepared": bundle.start["prepared"].get("page"), "shown": setup.shown.get(key),
                            "server": {field: word.get(field) for field in ("pid", "frames", "records", "dropped", "ended",
                                                                            "files_read", "files_written", "process",
                                                                            "display_hz_max", "evaluator")}}
    impact = setup.impact or {}
    record = {
        "schema": RECORD_SCHEMA, "run_id": setup.out.name, "rehearsal": setup.rehearsal, "graded": False,
        "grading": "the page is derived from a derived stream, and no latency and no detection rate is graded from it. "
                   "The gate grades that the frames a server sent are those that the stream gives, that a viewer is "
                   "recorded where it said it is, and that the server stays off the GPU, off the PHY CPU set and out of "
                   "the deployment. The settings of the page server carry their status",
        "control": measured.get("control"), "profile": {"path": str(setup.profile_path), "sha256": digest(setup.profile_path)},
        "settings": setup.settings, "frame_schema": frames.SCHEMA, "record_schema": kpi.SCHEMA,
        "panels": list(frames.PANELS), "viewers": setup.viewers.describe(), "pictures": setup.args.png,
        "page": {"file": "gui/index.html", "sha256": digest(page_server.PAGE_FILE),
                 "bytes": page_server.PAGE_FILE.stat().st_size},
        "deployments": deployments, "replayed": {key: item for key, item in setup.shown.items() if key.startswith("s44-")},
        "replay": measured.get("replay"), "inventory": measured.get("inventory"),
        "impact": {"file": IMPACT_FILE, "order": impact.get("order"), "arms": impact.get("arms"),
                   "comparisons": impact.get("comparisons")},
        "screens": setup.screens, "open": list(OPEN), "closes_ticket": True,
        "load": {"scripted": True, "core_network": "none: no UE, no 5GC and no PRACH procedure is attached"}}
    write_json(setup.out / RECORD_FILE, record)
    plan = setup.config["impact"]["order"]
    whole = set(deployments) == {"test", "continuous"} and all(item["shown"] and item["shown"]["chain"]["equal"]
                                                              for item in deployments.values()) \
        and (not plan or (setup.out / IMPACT_FILE).is_file()) and set(setup.screens) == {"continuous", "test"}
    grader.check(name, "record", whole,
                 f"{RECORD_FILE} holds, for the pass and for the loops, who attached to the page and from where, what the "
                 f"server sent with the digest that the stream gives again, its inventory and its CPU cost, and the "
                 f"screens with the stream of each; {IMPACT_FILE} holds the "
                 + (f"{len(impact.get('runs') or [])} deployments of the three arms" if plan else "arms, of which none ran")
                 + ". Open: " + "; ".join(OPEN)
                 if whole else f"{RECORD_FILE} lacks a deployment whose frames are those of its stream, {IMPACT_FILE} or "
                               "the screens")
    return {"deployments": sorted(deployments), "open": list(OPEN)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="new directory for the run")
    parser.add_argument("--s44-run", required=True, type=Path, help="run directory of the accepted Sprint 4.4 gate")
    parser.add_argument("--loops", type=int, help="loops of the continuous deployment (default: the configuration)")
    parser.add_argument("--port", type=int, help="port of the page server (default: the configuration; 0 takes a free one)")
    parser.add_argument("--viewers", choices=VIEWERS, default="browser",
                        help="browser: a person opens the page when the driver says so. stand-in: a reader in place of "
                             "each browser, which leaves the hardware gate open")
    parser.add_argument("--viewer-wait", type=float, metavar="SECONDS",
                        help="how long a deployment waits for its viewer (default: the configuration)")
    parser.add_argument("--local-browser", metavar="COMMAND",
                        help="the driver starts this command with the address of the page for an arm on this host, and "
                             "ends it afterwards (default: a person opens and closes the page)")
    parser.add_argument("--png", choices=PICTURES, default="required",
                        help="required: every screen is drawn as a picture by a browser of this host without a display. "
                             "off: the pages alone, which leaves the hardware gate open")
    parser.add_argument("--adapter-build", type=Path, help="adapter build against the patched receiver")
    parser.add_argument("--core-build", type=Path, help="build of the sensing core")
    parser.add_argument("--rehearsal", action="store_true",
                        help="development host: doubles of the launcher, the host twin of the core and stand-ins for the "
                             "browsers; the hardware gate stays open")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.exit(2, f"live_gui: {args.output_dir} already exists. Evidence is never overwritten.\n")
    if args.rehearsal:
        args.viewers = "stand-in"
    try:
        config = load_config(args.config)
        nested = args.s44_run / config["control"]["kpi_stream"]
        if not (args.s44_run / "grade.json").is_file() and not (nested / "grade.json").is_file():
            raise ConfigError(f"{args.s44_run} holds no grade of the Sprint 4.4 driver: name the run directory of "
                              "'make accept-s4.4'")
        if args.loops is not None and args.loops < 2:
            raise ConfigError("--loops names the warm-up loop and one loop after it at least")
        if args.viewer_wait is not None and not args.viewer_wait > 0:
            raise ConfigError("--viewer-wait is a number of seconds above zero")
        if args.png == "required" and screens.find_browser()[0] is None:
            raise ConfigError(f"no picture can be drawn: {screens.find_browser()[1]}. --png off archives the pages alone "
                              "and leaves the hardware gate open")
        run_demo.readers()
    except (ConfigError, DeploymentError) as error:
        parser.exit(2, f"live_gui: {error}\n")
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

    try:
        measured["control"] = guarded("control", lambda: run_control(setup, grader), {})
        if not passed("control"):
            blocked(CASES[1:], "the Sprint 4.4 run, the runs behind it or the profile do not hold what this case builds on")
        else:
            measured["replay"] = guarded("replay", lambda: run_replay(setup, grader), {})
            if not passed("replay"):
                # A page that does not show a recorded stream as the card asks is attached to no deployment.
                blocked(CASES[2:], "the page server did not show the recorded streams of the Sprint 4.4 run as the card "
                                   "asks: nothing is deployed beside it")
            else:
                measured["test"] = guarded("test", lambda: run_test(setup, grader), {})
                if not passed("test"):
                    blocked(CASES[3:], "the pass in the operation test did not show every scenario to function with the "
                                       "page attached: the continuous deployment is not started")
                else:
                    measured["continuous"] = guarded("continuous", lambda: run_continuous(setup, grader), {})
                    if "continuous" not in setup.bundles or setup.bundles["continuous"].manifest is None \
                            or "continuous" not in setup.words:
                        blocked(CASES[4:], "the continuous deployment left no manifest or no word of its page server: "
                                           "nothing is compared")
                    else:
                        measured["inventory"] = guarded("inventory", lambda: run_inventory(setup, grader), {})
                        measured["impact"] = guarded("impact", lambda: run_impact(setup, grader), {})
                        measured["screens"] = guarded("screens", lambda: run_screens(setup, grader), {})
                        measured["records"] = guarded("records", lambda: run_records(setup, grader, measured), {})
    finally:
        setup.viewers.close()

    failed = [item for item in grader.results if not item["passed"]]
    passed_cases = [case for case in CASES if passed(case)]
    whole = not failed and len(passed_cases) == len(CASES)
    gate = "open: a rehearsal runs no receiver, no kernel on a device, no MPS daemon and no browser" if args.rehearsal else \
        "open: the viewers were stand-ins and no browser" if setup.stand_in else \
        "open: no picture of a screen was drawn" if args.png != "required" else "closed" if whole else "open"
    grade = {"schema": GRADE_SCHEMA, "selector": "live_gui", "run_id": out.name, "cases": len(CASES),
             "cases_passed": len(passed_cases), "cases_failed": len(CASES) - len(passed_cases),
             "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
             "judgment": "pass" if whole else "fail", "hardware_gate": gate, "rehearsal": args.rehearsal,
             "reason": "every check of every case passed" if not failed else
                       f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
             "s44_run": args.s44_run.resolve().name, "operations": [key for key in setup.statuses if "/" not in key],
             "exit_statuses": setup.statuses, "loops": setup.loops, "viewers": args.viewers, "pictures": args.png,
             "page_status": None if setup.settings is None else setup.settings["status"],
             "graded_latency": "none: the page is derived from a derived stream, and no latency and no detection rate is "
                               "graded from it",
             "open": list(OPEN), "results": grader.results}
    write_json(out / "grade.json", grade)
    write_json(out / "comparison.json", measured)
    (out / "grade.txt").write_text("\n".join(grader.lines) + "\n", encoding="ascii")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/live_gui/v1", "run_id": out.name, "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": shlex.join([sys.executable, *sys.argv]), "config": config, "config_sha256": digest(args.config),
        "s44_run": str(args.s44_run.resolve()), "s44_driver_output": None if setup.s44_out is None else str(setup.s44_out),
        "s43_run": setup.s43_run, "s36_run": None if setup.s36_run is None else str(setup.s36_run),
        "s35_run": None if setup.s35_run is None else str(setup.s35_run), "rehearsal": args.rehearsal,
        "viewers": setup.viewers.describe(), "pictures": args.png,
        "host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
        "driver_sha256": digest(__file__), "runner_sha256": digest(ROOT / "scripts/run_demo.py"),
        "page_sha256": dict({path.name: digest(path) for path in sorted((ROOT / "src/ocudu_cuda_isac/page").glob("*.py"))},
                            **{"index.html": digest(page_server.PAGE_FILE)}),
        "profile_sha256": digest(setup.profile_path) if setup.profile_path.is_file() else None,
        "deployments": {key: str(bundle.directory.relative_to(out)) for key, bundle in setup.bundles.items()},
        "axes": {"split": "staged_harness", "receiver_stage": "o3_native_estimate, with o2_pilot_ls beside it",
                 "ue_realization": "replayed channel, no UE", "host_stack": "DeepSig-OCUDU", "placement": "one_spark",
                 "gpu_sharing": "mps_default, with time_slicing as a labeled control", "runtime": "native",
                 "memory_path": "pinned_host_ring", "model": "cusense_cnn", "operation": "test, then continuous"},
        "files": [name for name in (RECORD_FILE, IMPACT_FILE, "grade.json", "grade.txt", "comparison.json")
                  if (out / name).is_file()]})
    print(f"live_gui: {grade['cases_passed']} of {grade['cases']} cases, {grade['checks_passed']} of "
          f"{grade['checks']} checks, judgment {grade['judgment']}, hardware gate {gate.split(':')[0]} "
          f"({out / 'grade.json'})")
    return 0 if whole else 1


if __name__ == "__main__":
    sys.exit(main())
