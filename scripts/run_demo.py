#!/usr/bin/env python3
"""Runner of the demonstration (Sprint 4.3, selector advisor_demo): one deployment of the scenario list.

The demonstration is deployed on the ordered list of scenarios of experiments/demo/profile.json,
in one of two operations:

    python scripts/run_demo.py                          continuous, the default: every scenario in
                                                        list order and after the last one the first
                                                        again, until a signal ends it
    python scripts/run_demo.py --loops 4                the same for four loops: an acquisition
    python scripts/run_demo.py --duration 3600          the same until an hour has passed
    python scripts/run_demo.py --operation test         every scenario exactly once, each with a
                                                        verdict; exit status 0 only when all function
    python scripts/run_demo.py --operation test --scenario capture_only --scenario ai_only
                                                        a part of the list, in list order

Both operations are the one loop of src/ocudu_cuda_isac/evaluation/deployment.py around the one
visit of this file. A visit is one scenario in one loop, in a directory of its own:

  launched     by scripts/run_m1.py, from the specification that the driver of the accepted
               Sprint 4.1 gate builds for its arm (tests/integration/mps_pacing.py), with a paced
               plan and its lead-in. A deployment adds one thing to that specification:
               sense_host --live FILE, so that a decision is on disk when it is published
  reduced      by the scorecard of Sprint 4.2, through the code of its accepted gate
               (tests/integration/demo_scorecard.py): the readers of the sprints that wrote each
               file, the evaluator's own comparison of the decoded bytes, and
               src/ocudu_cuda_isac/evaluation/demo.py
  counted      again from its raw files by evaluation/recount.py, in an interpreter of its own
  judged       launch, streams, reconciled, recount and kpi, in that order. The last one compares
               the counts that the KPI stream of the deployment holds of the visit with those of
               its scorecard (Sprint 4.4)

A deployment starts one more process, once, before its first visit: the aggregator of its KPI
stream, python -m ocudu_cuda_isac.telemetry, which follows the deployment for its lifetime and
appends one kpi/v1 record per aggregation window to kpi.jsonl. It runs on the tool CPUs, with
CUDA_VISIBLE_DEVICES empty, and reads the files of a visit: no process of a visit writes to it.
--kpi off starts none. The check of a visit then derives the counts of the stream in this
process, as a replay derives them, and says so.

With --gui on a deployment starts a second process of that kind, before anything else: the
server of the live page, python -m ocudu_cuda_isac.page, which reads kpi.jsonl and no file that a
process of a visit writes, and sends one frame per record to the browsers that attach to it. It
binds to localhost, runs on the tool CPUs with CUDA_VISIBLE_DEVICES empty and writes no file:
gui.log holds what it prints. --gui-viewer says which viewers it takes, remote or local, and
--gui-wait makes the deployment wait for one before its first visit. What attached, and from
where, is in the manifest of the deployment under bench.page.

Everything that does not depend on the loop is prepared once, before the first visit, by the
first four cases of the Sprint 4.1 gate: the builds against their receipts, the accepted Sprint
3.6 run with its engine and the Sprint 3.5 run with its artifact and its entries, the MPS control
daemon with no client, and the plans with their hashes. The truth of the entries is read for the
evaluator only and is given to no process of a visit.

A first signal lets the visit in flight end and starts no other one. A second signal interrupts
it: its processes are ended, and it is in no count. The reduction of a visit runs between two
visits, when no process of a visit exists, so no timed interval contains it. It is a part of the
transition, and every visit states its share.

The deployment directory must be new. It holds deployment.json (what was frozen before the first
visit), prepare.txt, plans/, evaluation/, loops/<loop>/<scenario>/ per visit, visits.jsonl and
loops.jsonl as they ended, kpi.jsonl with kpi.log, gui.log of a page server, manifest.json and
report.txt. Nothing is graded
under proposed service levels, and no held-out episode is read. scripts/show_demo.py reports a
deployment and replays it.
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
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_m1  # noqa: E402
from ocudu_cuda_isac.evaluation import demo  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402
from ocudu_cuda_isac.evaluation.deployment import DeploymentError  # noqa: E402
from ocudu_cuda_isac.page import server as page_server  # noqa: E402
from ocudu_cuda_isac.telemetry import aggregator as stream_aggregator  # noqa: E402
from ocudu_cuda_isac.telemetry import kpi  # noqa: E402
from ocudu_cuda_isac.telemetry import visit as stream_visit  # noqa: E402

PROFILE = ROOT / "experiments" / "demo" / "profile.json"
RECOUNT = ROOT / "src" / "ocudu_cuda_isac" / "evaluation" / "recount.py"
# The two accepted gates whose code a visit runs. They are loaded by path, as their own rehearsals load them.
DRIVERS = {"launch": ROOT / "tests" / "integration" / "mps_pacing.py",
           "reduction": ROOT / "tests" / "integration" / "demo_scorecard.py"}
PLAN_FILES = {"channel": "channel-plan.json", "replay": "replay-plan.json", "tap": "plan-tap.json", "dsp": "plan-dsp.json"}
EVALUATION_DIR, TRUTH_FILE, SPECS_FILE = "evaluation", "truth.json", "specs.json"
LIVE_FILE = "live/sensor.jsonl"
REQUEST_FILE, RECOUNT_FILE, PREPARE_FILE, REPORT_FILE = "recount.request.json", "recount.json", "prepare.txt", "report.txt"
KNOWN_MODELS = ("cusense_cnn",)
TELEMETRY = ROOT / "src" / "ocudu_cuda_isac" / "telemetry"
# How long the runner waits for the aggregator to write its last record once the manifest exists.
FEED_END_S = 30.0
PAGE = ROOT / "src" / "ocudu_cuda_isac" / "page"
# How long the runner waits for the page server to listen, for it to send the last frame of a deployment, and
# how long no viewer of another kind may have knocked before a deployment that waits for a viewer starts.
PAGE_START_S, PAGE_END_S, PAGE_QUIET_S = 15.0, 10.0, 8.0
PAGE_VIEWERS = ("any", "remote", "local")
_LOADED = {}


def driver(name):
    """One of the two accepted gates, as a module. Loaded once, by path."""
    if name not in _LOADED:
        spec = importlib.util.spec_from_file_location(f"{DRIVERS[name].stem}_driver", DRIVERS[name])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _LOADED[name] = module
    return _LOADED[name]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def readers():
    """The readers of the sprints that wrote the files of a visit. They need NumPy and PyTorch."""
    try:
        from ocudu_cuda_isac.episodes import cusense_frontend as frontend
        from ocudu_cuda_isac.episodes import presence_head as split
        from ocudu_cuda_isac.sensing import cusense, features, obs, presence
    except ImportError as error:
        raise DeploymentError(f"a deployment needs NumPy and PyTorch in this interpreter: {error}") from None
    return {"cusense": cusense, "presence": presence, "frontend": frontend, "split": split, "obs": obs,
            "features": features}


class Lines:
    """The lines of the preparation, in the form of a gate: PASS, FAIL and NOTE. It stands in for a grader."""

    def __init__(self, say=print):
        self.lines, self.results, self.say = [], [], say

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        self._line(("PASS" if passed else "FAIL") + f"  S4.3 prepare {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, said):
        self._line(f"NOTE  S4.3 prepare {case} {said}")

    def failed(self):
        return [item for item in self.results if not item["passed"]]

    def _line(self, line):
        self.lines.append(line)
        self.say(line)


def newest_accepted(pattern, sprint, needed):
    """The newest run directory under results/runs that holds a verdict of a sprint on this DGX Spark, or None."""
    found = None
    for candidate in sorted((ROOT / "results" / "runs").glob(pattern)):
        summary = candidate / "summary.txt"
        try:
            text = summary.read_text(errors="replace")
        except OSError:
            continue
        if f"Sprint {sprint}: ACCEPTED on this DGX Spark" in text and "\nFAIL  " not in "\n" + text \
                and all((candidate / name).is_file() for name in needed):
            found = candidate
    return found


# ---------------------------------------------------------------- the reduction of one visit
class Reducer:
    """One visit reduced from its raw files: the code of the accepted Sprint 4.2 gate on the plans of a deployment.

    The same object reduces a visit when it ends and replays it afterwards. It holds the plans
    of the deployment, the original transport blocks they bind, the service levels, the
    specification of each branch and the truth of the entries, and no process.
    """

    def __init__(self, directory, levels, cold_without, rehearsal, tools):
        from ocudu_cuda_isac.episodes import grid_apply as replay
        from ocudu_cuda_isac.episodes import replay_pusch as rp
        self.gate, self.directory = driver("reduction"), Path(directory)
        out = self.directory / EVALUATION_DIR
        setup = self.setup = self.gate.Setup({"service_levels": demo.check_levels(levels)}, out, rehearsal)
        setup.readers = tools
        setup.plans = {key: self.directory / "plans" / name for key, name in PLAN_FILES.items()}
        setup.channel, setup.replay = replay.load_plan(setup.plans["channel"]), rp.load_plan(setup.plans["replay"])
        for grant in setup.replay["grants"]:
            block = Path(grant["tb"]["path"]).read_bytes()
            setup.originals[grant["grant_id"]] = {"bytes": block, "sha256": hashlib.sha256(block).hexdigest()}
        setup.opportunities = len(setup.channel["opportunities"])
        setup.record = {"cold_start": {"measured_without_lead_in": cold_without}}
        # What a visit is reduced with is what a replay reads back: both take the two files of evaluation/.
        setup.truth, setup.specs = read_json(out / TRUTH_FILE), read_json(out / SPECS_FILE)

    @classmethod
    def of(cls, directory):
        """The reducer of a finished deployment, from its own files: what a replay without hardware needs."""
        prepared = read_json(Path(directory) / dep.START_FILE)["prepared"]
        return cls(directory, prepared["levels"], prepared["cold_start_without_lead_in"], prepared["rehearsal"], readers())

    def blocks_hold(self):
        return all(self.setup.originals[grant["grant_id"]]["sha256"] == grant["tb"]["sha256"]
                   for grant in self.setup.replay["grants"])

    def open(self, where, label, asked):
        """Read what the launch of one visit wrote, with the readers of the sprints that wrote it."""
        item = self.gate.Launch({"label": label, "arm": asked["arm"], "control": asked["control"], "fault": asked["fault"],
                                 "sharing": asked["sharing"], "warmup": False, "problems": []}, Path(where))
        return self.gate.open_launch(self.setup, item)

    def reduce(self, item):
        """Reduce an opened visit to its rows, its scorecard and the request of its second reduction."""
        return self.gate.reduce_launch(self.setup, item)

    def card_of(self, where, label, asked):
        return self.reduce(self.open(where, label, asked)).card


def recount(request_file, python=None):
    """The second reduction of one visit, in an interpreter of its own. Returns (counts or None, what went wrong).

    It runs in a session of its own, as the processes of a launch do: a Ctrl-C at the terminal
    reaches the runner alone, which lets the visit in flight end with its second reduction.
    """
    done = subprocess.run([python or sys.executable, "-I", str(RECOUNT), "--request", str(request_file)],
                          capture_output=True, text=True, timeout=1800, check=False, start_new_session=True)
    if done.returncode != 0:
        return None, f"status {done.returncode}: {done.stderr.strip()[-300:]}"
    return json.loads(done.stdout), done.stdout


# ---------------------------------------------------------------- the bench
class Bench:
    """What a deployment asks of this host: the preparation, one visit, and the release of the MPS daemon."""

    def __init__(self, profile_path=PROFILE, s36_run=None, s35_run=None, adapter_build=None, core_build=None,
                 rehearsal=False, live=None, say=print, feed=None, page=None, page_port=None, page_viewer="any",
                 page_wait_s=0.0, page_evaluator=None, page_quiet_s=None):
        self.profile_path, self.rehearsal, self.say = Path(profile_path), rehearsal, say
        # The live page: whether its server runs beside the visits, where it listens, which viewers it takes and
        # how long a deployment waits for one, its settings, its process and what the runner knows of it.
        self.page, self.page_port, self.page_viewer, self.page_wait_s = page, page_port, page_viewer, page_wait_s
        self.page_evaluator, self.page_settings, self.page_process, self.page_facts = page_evaluator, None, None, None
        self.page_quiet_s = PAGE_QUIET_S if page_quiet_s is None else page_quiet_s
        # The KPI stream: whether an aggregator runs beside the visits, its settings, its process and what the
        # runner has read of its stream so far.
        self.feed, self.feed_settings, self.aggregator, self.feed_facts = feed, None, None, None
        self.stream_tail, self.stream_reduced, self.stream_labeled, self.stream_reducer = None, {}, {}, None
        self.s36_run, self.s35_run = s36_run, s35_run
        self.adapter_build, self.core_build, self.live = adapter_build, core_build, live
        self.profile = self.launch_config = self.levels = self.adapter = self.core = None
        self.setup = self.reducer = self.head = self.tools = self.gate = None
        self.operation = self.scenarios = self.bounds = self.gates = None
        self.kept, self.mps_state, self.measured = {}, None, {}

    # ---- before a directory exists
    def load(self):
        """Read and check everything a deployment needs before it creates a directory. Raises DeploymentError."""
        import native_adapter
        import native_core
        self.gate = driver("launch")
        try:
            self.profile = read_json(self.profile_path)
        except (OSError, ValueError) as error:
            raise DeploymentError(f"cannot read the profile {self.profile_path}: {error}") from None
        self.operation, self.scenarios, self.bounds, self.gates = dep.of_profile(self.profile)
        if self.live is None:
            self.live = self.bounds["live_decisions"]
        try:
            self.feed_settings = kpi.settings_of(self.profile)
        except kpi.KpiError as error:
            raise DeploymentError(str(error)) from None
        if self.feed is None:
            self.feed = self.feed_settings["aggregator"]
        try:
            self.page_settings = page_server.settings_of(self.profile)
        except kpi.KpiError as error:
            raise DeploymentError(str(error)) from None
        if self.page is None:
            self.page = self.page_settings["start"]
        if self.page and not self.feed:
            raise DeploymentError("--gui on needs the KPI stream of the deployment: the page reads kpi.jsonl, which the "
                                  "aggregator writes, and --kpi off starts none")
        if self.page_viewer not in PAGE_VIEWERS:
            raise DeploymentError("--gui-viewer is one of: " + ", ".join(PAGE_VIEWERS))
        try:
            self.launch_config = self.gate.load_config(ROOT / self.bounds["launch_config"])
            self.levels = driver("reduction").load_config(ROOT / self.bounds["levels_config"])["service_levels"]
        except ValueError as error:
            raise DeploymentError(str(error)) from None
        dep.check_readable(self.scenarios, self.levels["status"])
        if self.levels["radio"]["allowance_us"] != self.launch_config["pacing"]["allowance_us"]:
            raise DeploymentError(f"the service levels name an allowance of {self.levels['radio']['allowance_us']} us and "
                                  f"the launch configuration paces with {self.launch_config['pacing']['allowance_us']} "
                                  "us: a job is graded against the allowance its run was configured with")
        if self.profile["axes"]["model"] not in KNOWN_MODELS:
            raise DeploymentError(f"unknown model {self.profile['axes']['model']!r}: the registry of a deployment holds "
                                  + ", ".join(KNOWN_MODELS))
        for entry in self.scenarios["list"]:
            if entry["axes"]["sensor_release"] == "after_radio":
                raise DeploymentError(f"the scenario {entry['name']} names the release after_radio, which needs the "
                                      "calibrated remaining service time of Sprint 4.6: a planned entry")
        # Every scenario of a list replays the same entries: they are those of the launch configuration.
        self.launch_config["episodes"] = dict(self.scenarios["list"][0]["episodes"])
        try:
            self.adapter = native_adapter.verified_receipt(self.adapter_build or ROOT / self.launch_config["adapter_build"])
            self.core = native_core.verified_receipt(self.core_build or ROOT / self.launch_config["core_build"])
        except (native_adapter.AdapterError, native_core.CoreError) as error:
            raise DeploymentError(str(error)) from None
        for needed, receipt in ((self.gate.ADAPTER_TOOLS, self.adapter), (self.gate.CORE_TOOLS, self.core)):
            for tool in needed:
                if tool not in receipt["executables"]:
                    raise DeploymentError(f"a build holds no {tool}. Rebuild: make adapter-build-o3, make core-build")
        if not self.rehearsal and self.core["device"] != "cuda":
            raise DeploymentError("the build of the core is for the host twin. Build the device: make core-build")
        if self.s36_run is None and not (self.rehearsal and self.s35_run):
            found = newest_accepted("s36-*", "3.6", ("sense_core/grade.json", "sense_core/engine/engine/engine.json"))
            if found is None:
                raise DeploymentError("no Sprint 3.6 run under results/runs is ACCEPTED on this DGX Spark with its "
                                      "engine: name one with --s36-run. A rehearsal names --s35-run")
            self.s36_run = found
        self.tools = readers()
        return self

    # ---- once, before the first visit
    def prepare(self, directory):
        gate, grader = self.gate, Lines(self.say)
        directory = Path(directory)
        # The page server starts first, so that a viewer can attach while the deployment is prepared.
        self._start_page(directory)
        setup = self.setup = gate.Setup(self.launch_config, directory, self.adapter, self.core, self.rehearsal)
        cases = (("build", lambda: gate.run_build(setup, grader)),
                 ("control", lambda: gate.run_control(setup, grader, self.s36_run and Path(self.s36_run).resolve(),
                                                      self.s35_run and Path(self.s35_run).resolve(), self.tools["cusense"],
                                                      self.tools["presence"], self.tools["split"])),
                 ("mps", lambda: gate.run_mps(setup, grader)),
                 ("schedule", lambda: gate.run_schedule(setup, grader)),
                 ("evaluation", lambda: self._evaluation(directory, grader)))
        measured = self.measured
        for case, action in cases:
            try:
                measured[case] = action()
            except Exception as error:  # what a case cannot survive fails it, with the reason in the line
                grader.check(case, "driver", False, f"{type(error).__name__}: {error}")
            if case == "mps" and setup.mps is not None:
                self.mps_state = (measured.get("mps") or {}).get("state")
            if grader.failed():
                break
        (directory / PREPARE_FILE).write_text("\n".join(grader.lines) + "\n", encoding="ascii")
        if grader.failed():
            first = grader.failed()[0]
            raise DeploymentError(f"the preparation failed at {first['case']} {first['check']}: {first['detail'][:600]} "
                                  f"({directory / PREPARE_FILE})")
        self.head = setup.head
        missing = [entry["name"] for entry in self.scenarios["list"]
                   if entry["axes"]["runtime"]["delay_doppler"] == "reference" and self.head is None]
        if missing:
            raise DeploymentError(f"the scenario {missing[0]} names the delay-Doppler branch on the reference runtime, "
                                  "and this host holds no frozen head of a Sprint 3.4 run")
        artifact, engine = setup.artifact, None
        if setup.engine_dir is not None:
            engine = read_json(Path(setup.engine_dir) / "engine.json")
        self._await_viewer()
        self._start_feed(directory)
        return {
            "rehearsal": self.rehearsal, "host": platform.node(), "machine": platform.machine(),
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "profile": {"path": str(self.profile_path), "sha256": digest(self.profile_path),
                        "status": self.profile["status"], "mode": self.profile["mode"]},
            "launch_config": {"path": self.bounds["launch_config"], "sha256": digest(ROOT / self.bounds["launch_config"]),
                              "episodes": self.launch_config["episodes"], "cpus": self.launch_config["cpus"],
                              "pacing_status": self.launch_config["pacing"]["status"]},
            "levels_config": {"path": self.bounds["levels_config"], "sha256": digest(ROOT / self.bounds["levels_config"])},
            "levels": self.levels, "levels_sha256": demo.levels_sha256(self.levels),
            "model": {"entry": self.profile["axes"]["model"], "artifact_sha256": artifact.sha256,
                      "model_id": artifact.manifest["model_id"], "threshold_logit": artifact.manifest["threshold"]["logit"]},
            "engine": None if engine is None else {"sha256": engine.get("sha256"), "precision": engine.get("precision"),
                                                   "library": engine.get("library")},
            "runtime": {"device": setup.device, "engine": setup.engine},
            "controls": {"s36_run": None if self.s36_run is None else str(self.s36_run),
                         "s35_run": None if setup.s35_out is None else str(setup.s35_out)},
            "tools": {name: digest(path) for name, path in setup.tools.items()},
            "plans": {key: digest(directory / "plans" / name) for key, name in PLAN_FILES.items()},
            "schedule": measured.get("schedule"), "episodes": (measured.get("control") or {}).get("episodes"),
            "mps": measured.get("mps"), "evaluation": measured.get("evaluation"),
            "live_decisions": bool(self.live), "axes": self.profile["axes"], "kpi": self.feed_facts,
            "page": self.page_facts,
            "cold_start_without_lead_in": self.launch_config["pacing"].get("cold_start_without_lead_in"),
            "code": {"runner": digest(__file__), "launcher": digest(ROOT / "scripts" / "run_m1.py"),
                     "launch_gate": digest(DRIVERS["launch"]), "reduction_gate": digest(DRIVERS["reduction"]),
                     "scorecard": digest(ROOT / "src/ocudu_cuda_isac/evaluation/demo.py"), "recount": digest(RECOUNT),
                     "deployment": digest(ROOT / "src/ocudu_cuda_isac/evaluation/deployment.py"),
                     "stream": {path.name: digest(path) for path in sorted(TELEMETRY.glob("*.py"))},
                     "page": dict({path.name: digest(path) for path in sorted(PAGE.glob("*.py"))},
                                  **{"index.html": digest(page_server.PAGE_FILE)})},
            "lines": grader.lines}

    # ---- the live page of the deployment
    def _start_page(self, directory):
        """Start the server of the live page, once, before anything of the deployment. It waits for kpi.jsonl."""
        settings, cpus = self.page_settings, self.launch_config["cpus"]
        evaluator = settings["evaluator_overlay"] if self.page_evaluator is None else bool(self.page_evaluator)
        self.page_facts = {"settings": settings, "server": bool(self.page), "viewer": self.page_viewer,
                           "wait_s": self.page_wait_s, "evaluator_overlay": evaluator, "cpus": cpus["tools"],
                           "reads": kpi.STREAM_FILE, "process": None, "waited": None}
        if not self.page:
            return
        port = settings["port"] if self.page_port is None else self.page_port
        # The server is a process of its own, off the GPU and on the CPUs of the tools. The package of the page
        # starts it: the runner starts no process by itself.
        with open(Path(directory) / page_server.LOG_FILE, "wb") as log:
            self.page_process, command, given = page_server.start_beside(
                directory, cpus["tools"], os.getpid(), log, port, settings["bind"], evaluator, self.page_viewer)
        deadline, said = time.monotonic() + PAGE_START_S, []
        while not said:
            said = page_server.said_of(Path(directory) / page_server.LOG_FILE, "listening")
            if said:
                break
            if self.page_process.poll() is not None or time.monotonic() > deadline:
                status = self.page_process.poll()
                self.finish_page(0.5)
                raise DeploymentError(f"the page server did not start on {settings['bind']}:{port} (status {status}): "
                                      f"see {page_server.LOG_FILE} of the deployment. Another server may hold the port")
            time.sleep(0.05)
        self.page_port = said[0]["port"]
        where = "" if self.page_viewer == "any" else f"?viewer={self.page_viewer}"
        self.page_facts["process"] = {
            "pid": self.page_process.pid, "command": command, "log": page_server.LOG_FILE,
            "env": {"CUDA_VISIBLE_DEVICES": given["CUDA_VISIBLE_DEVICES"]}, "bind": said[0]["bind"],
            "port": self.page_port, "loopback": said[0]["loopback"], "started_ns": time.monotonic_ns(),
            "url": f"http://127.0.0.1:{self.page_port}/{where}",
            "tunnel": f"ssh -N -L {self.page_port}:127.0.0.1:{self.page_port} {platform.node()}"}
        self.say(f"page: {self.page_facts['process']['url']} on this host; from a second machine, "
                 f"{self.page_facts['process']['tunnel']} and the same address there")

    def _await_viewer(self):
        """Wait for a viewer of the kind this deployment takes, when it was told to. Raises DeploymentError."""
        if self.page_process is None or not self.page_wait_s:
            return
        wanted, began = self.page_viewer, time.monotonic()
        self.say(f"page: waiting up to {self.page_wait_s:g} s for a page to attach"
                 + ("" if wanted == "any" else f" that says it is {wanted}, and for every other page to be closed")
                 + f": open {self.page_facts['process']['url']}")
        told = None
        while True:
            status = page_server.status_of(self.page_port)
            attached = [item for item in status.get("attachments") or [] if item["state"] == "attached"
                        and wanted in ("any", item["declared"])]
            # A page of another kind that is still open asks again every few seconds and is refused. The server
            # has to have listened for the quiet time, and no such page may have been refused within it. A page
            # on a second machine that asks a server which takes local pages draws nothing here: it is counted
            # and holds nothing up.
            knocked = [at for kind, at in (status.get("last_refused_ns") or {}).items()
                       if not (wanted == "local" and kind == "remote")]
            listened = (status.get("process") or {}).get("wall_s") or 0.0
            quiet = wanted == "any" or (listened >= self.page_quiet_s and all(
                (status["now_ns"] - at) / 1e9 >= self.page_quiet_s for at in knocked))
            if attached and quiet:
                waited = time.monotonic() - began
                self.page_facts["waited"] = {"s": waited, "attached": len(attached), "refused": status.get("refused")}
                self.say(f"page: {len(attached)} viewer(s) attached after {waited:.1f} s: "
                         + ", ".join(f"{item['declared']} from {item['peer']}" for item in attached))
                return
            if attached and not quiet and told != "close":
                told = "close"
                self.say("page: a page of another kind keeps asking for this server: close it, or the arm is not what "
                         "it says")
            if time.monotonic() - began > self.page_wait_s or self.page_process.poll() is not None:
                problem = status.get("problem") or (
                    "a page of another kind kept asking for the server" if attached else "no such page attached")
                # Nothing is deployed, so nothing of this deployment is left behind: neither the page server nor
                # an MPS daemon that its preparation started.
                self.finish_page(0.5)
                self._stop_mps()
                raise DeploymentError(f"the deployment was told to wait for a viewer, and after {self.page_wait_s:g} s "
                                      f"{problem}: nothing was deployed")
            time.sleep(0.25)

    def page_record(self):
        """What the manifest of a deployment says of its page: whether one was attached, and from where."""
        if self.page_process is None:
            return {"server": False, "attached": False, "viewers": [], "viewer": "none",
                    "said": "no page server ran beside this deployment"}
        status = page_server.status_of(self.page_port)
        if "problem" in status:
            return {"server": True, "attached": None, "viewers": [], "viewer": "unknown", "problem": status["problem"]}
        seen = status.get("attachments") or []
        viewers = sorted({item["declared"] for item in seen})
        return {"server": True, "pid": status["pid"], "bind": status["bind"], "port": status["port"],
                "loopback": status["loopback"], "attached": bool(seen), "viewers": viewers,
                "viewer": "+".join(viewers) or "none", "expect": status["expect"], "refused": status["refused"],
                "attachments": seen, "frames": status["frames"], "records": status["records"],
                "dropped": status["dropped"], "evaluator": status["evaluator"], "files_read": status["files_read"],
                "files_written": status["files_written"], "process": status["process"],
                "said": f"{len(seen)} page(s) attached to the server of this deployment"
                        + ("" if not seen else ", from " + " and ".join(viewers))}

    def finish_page(self, timeout_s=PAGE_END_S):
        """Let the page server send the last frame of the deployment, then end it. Returns what became of it."""
        if self.page_process is None:
            return None
        deadline, last = time.monotonic() + timeout_s, None
        while self.page_process.poll() is None and time.monotonic() < deadline:
            last = page_server.status_of(self.page_port)
            if last.get("ended") or "problem" in last:
                break
            time.sleep(0.1)
        by = "itself"
        if self.page_process.poll() is None:
            by = "the runner"
            self.page_process.terminate()
            try:
                self.page_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.page_process.kill()
                self.page_process.wait()
        made = {"pid": self.page_process.pid, "status": self.page_process.returncode, "ended_by": by,
                "sent_the_last_frame": bool((last or {}).get("ended")),
                "attached": None if last is None or "problem" in last else last.get("attached"),
                "viewers": None if last is None or "problem" in last else last.get("declared")}
        self.page_process = None
        return made

    # ---- the KPI stream of the deployment
    def _start_feed(self, directory):
        """Start the aggregator of the deployment, once, before its first visit. It waits for deployment.json."""
        cpus, mps = self.launch_config["cpus"], self.launch_config.get("mps") or {}
        self.feed_facts = {
            "settings": self.feed_settings, "aggregator": bool(self.feed), "stream": kpi.STREAM_FILE,
            "evaluator_view": self.feed_settings["evaluator_view"], "cpus": cpus["tools"], "phy_cpus": cpus["receiver"],
            "mps_pipe_dir": None if not mps.get("pipe_dir") else str(ROOT / mps["pipe_dir"]),
            "mps_log_dir": None if not mps.get("log_dir") else str(ROOT / mps["log_dir"]), "process": None}
        self.stream_reducer = stream_visit.Reducer(self.feed_settings["evaluator_view"] == "finished_visits")
        if not self.feed:
            return
        # The aggregator is a process of its own, off the GPU and on the CPUs of the tools. The runner starts no
        # process of a visit and none of the feed by itself: the package of the stream starts its aggregator.
        with open(Path(directory) / kpi.LOG_FILE, "wb") as log:
            self.aggregator, command, given = stream_aggregator.start_beside(directory, cpus["tools"], os.getpid(), log)
        self.stream_tail = kpi.Tail(Path(directory) / kpi.STREAM_FILE)
        self.feed_facts["process"] = {"pid": self.aggregator.pid, "command": command, "log": kpi.LOG_FILE,
                                      "env": {"CUDA_VISIBLE_DEVICES": given["CUDA_VISIBLE_DEVICES"]},
                                      "started_ns": time.monotonic_ns()}

    def _stream_of(self, visit):
        """What the stream holds of one visit so far: (counts, labeled counts, record number), or None."""
        for record in self.stream_tail.read():
            for item in record.get("reduced") or []:
                self.stream_reduced[item["visit"]] = dict(item, seq=record["seq"])
            for item in (record.get("evaluator") or {}).get("reduced") or []:
                self.stream_labeled[item["visit"]] = item["counts"]
        found = self.stream_reduced.get(visit)
        return None if found is None else (found, self.stream_labeled.get(visit))

    def kpi_check(self, ticket, card, where):
        """Does the KPI stream of the deployment hold the counts of the scorecard of this visit?"""
        visit, labeled, seq = ticket["visit"], None, None
        if self.aggregator is None:
            # No aggregator runs beside this deployment: the counts of the stream are derived here, by its own
            # reduction of the raw files, as a replay of the deployment derives them.
            try:
                made = self.stream_reducer.reduce(stream_visit.request_of(where / REQUEST_FILE))
            except kpi.KpiError as error:
                return dep.check_result("failed", "kpi", f"the reduction of the stream cannot count the visit: {error}")
            plain, labeled = made["counts"], made["labeled"]
            how = ("derived in this process from the files of the visit, as a replay derives them: the aggregator of "
                   "this deployment is off")
        else:
            deadline = time.monotonic() + self.feed_settings["check_timeout_s"]
            found = self._stream_of(visit)
            while found is None:
                status = self.aggregator.poll()
                if status is not None:
                    return dep.check_result("failed", "kpi", f"the aggregator ended with status {status} before it held "
                                            f"the visit: see {kpi.LOG_FILE} of the deployment")
                if time.monotonic() > deadline:
                    return dep.check_result("failed", "kpi", f"{kpi.STREAM_FILE} holds no record of the visit "
                                            f"{self.feed_settings['check_timeout_s']:g} s after its files were named")
                time.sleep(0.02)
                found = self._stream_of(visit)
            (item, labeled), seq = found, found[0]["seq"]
            if item["counts"] is None:
                return dep.check_result("failed", "kpi", f"the stream could not count the visit: {item['problem']}")
            plain = item["counts"]
            how = f"in record {seq} of {kpi.STREAM_FILE}, written by the aggregator while the deployment runs"
            self.stream_reduced.pop(visit, None)
            self.stream_labeled.pop(visit, None)
        differing, compared = kpi.counts_problems(card["counts"], plain, labeled)
        return dep.check_result(
            "failed" if differing or not compared else "passed", "kpi",
            "; ".join(differing[:4]) or f"the KPI stream holds the {compared} integer counts of the scorecard of this "
                                        f"visit and agrees on every one, {how}; "
            + (f"{len(labeled)} of them need the truth of the entries and lie in its evaluator view"
               if labeled is not None else "the evaluator view of the feed is off, so the counts that need the truth of "
                                           "the entries are not in the stream and are not compared"))

    def finish_feed(self, timeout_s=FEED_END_S):
        """Wait for the aggregator to write its last record, once the manifest exists. Returns what became of it."""
        if self.aggregator is None:
            return None
        by = "itself"
        try:
            status = self.aggregator.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            by = "the runner"
            self.aggregator.terminate()
            try:
                status = self.aggregator.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.aggregator.kill()
                status = self.aggregator.wait()
        made = {"pid": self.aggregator.pid, "status": status, "ended_by": by}
        self.aggregator = None
        return made

    def _evaluation(self, directory, grader):
        """The side of the evaluator: the truth of the entries, the specification of each branch, the levels."""
        from ocudu_cuda_isac.episodes import grid_apply as replay
        setup, tools, name = self.setup, self.tools, "evaluation"
        out = directory / EVALUATION_DIR
        out.mkdir()
        channel = replay.load_plan(directory / "plans" / PLAN_FILES["channel"])
        lookup, positions = tools["split"].by_key(setup.table), tools["frontend"].positions(channel)
        truth, groups, wrong = {}, {}, []
        for key, found in positions.items():
            known = lookup.get(key)
            if known is None or bool(known["label"]) != bool(found["present"]):
                wrong.append(key)
                continue
            groups[known["split"]] = groups.get(known["split"], 0) + 1
            truth[key] = {"label": int(found["present"]), "pair": known["pair"], "split": known["split"],
                          "positions": {opportunity: place["position_m"]
                                        for opportunity, place in found["opportunities"].items()}}
        write_json(out / TRUTH_FILE, truth)
        specs = {"cusense_like": setup.artifact.manifest["input"]["spec"]}
        if setup.head is not None:
            specs["delay_doppler"] = tools["features"].load_spec(setup.head["spec"])
        write_json(out / SPECS_FILE, specs)
        held = groups.get("held_out", 0)
        allowed = held == 0 or self.levels["status"] == "calibrated"
        grader.check(name, "truth", bool(truth) and not wrong and allowed,
                     f"the truth of {len(truth)} realizations of the set {setup.table['set_id']} is joined by episode "
                     f"key, {sum(item['label'] for item in truth.values())} with a target and "
                     f"{sum(1 - item['label'] for item in truth.values())} without, from "
                     + ", ".join(f"{count} {group}" for group, count in sorted(groups.items())) + " realizations. It is "
                     "evaluator-only: it lies in evaluation/truth.json and is named in no command of a visit; "
                     + ("no held-out entry is read while the levels are proposed" if held == 0 else
                        f"{held} held-out realizations are read under calibrated levels")
                     if truth and not wrong and allowed else
                     f"{len(wrong)} realization(s) of the plan are not in the split table of the Sprint 3.5 run, or "
                     f"{held} held-out realization(s) would be read while the service levels are proposed")
        self.reducer = Reducer(directory, self.levels, self.launch_config["pacing"].get("cold_start_without_lead_in"),
                               self.rehearsal, tools)
        pacing = setup.plans["tap"]["plan"]["pacing"]
        same = self.levels["radio"]["allowance_us"] == pacing["allowance_us"] and self.reducer.blocks_hold()
        grader.check(name, "levels", same,
                     f"the service levels {demo.levels_sha256(self.levels)[:16]} are {self.levels['status']}: a radio "
                     f"job is graded against its release plus the {pacing['allowance_us']} us the plans pace with, a "
                     "window of a branch against "
                     + ", ".join(f"{self.levels['sensing'][branch]['deadline_us']} us for {branch}"
                                 for branch in sorted(self.levels["sensing"]))
                     + f" from its first contributing sample under the clock map {self.levels['clock_map']}; the "
                     f"{len(self.reducer.setup.originals)} original transport block(s) have the hashes the replay plan "
                     "binds. Nothing is graded while the levels are proposed" if same else
                     "the plans pace with another allowance than the levels name, or an original transport block "
                     "changed after the plan was built")
        return {"realizations": len(truth), "groups": groups, "truth_sha256": digest(out / TRUTH_FILE),
                "specs_sha256": digest(out / SPECS_FILE), "branches": sorted(specs)}

    # ---- one visit
    def _spec(self, item, entry, feed, where):
        """The specification of the launch of one visit: that of the accepted gate, and the live file of a deployment."""
        setup = self.setup
        setup.head = self.head if entry["axes"]["runtime"]["delay_doppler"] == "reference" else None
        try:
            spec = self.gate.build_spec(setup, item, feed)
        finally:
            setup.head = self.head
        if self.live:
            for process in spec["consumers"]:
                if process["kind"] == "sense_host":
                    process["command"] += ["--live", str(where / LIVE_FILE)]
        return run_m1.check_spec(spec)

    def visit(self, ticket):
        entry, where, label = ticket["scenario"], Path(ticket["directory"]), ticket["visit"]
        asked = dep.launch_arguments(entry)
        checks, began = {}, time.monotonic()
        result = {"said": None, "card": None, "rows": None, "run_id": None, "artifact_sha256": None,
                  "scorecard_sha256": None, "figures": None, "facts": {"arm": asked["arm"], "asked": asked},
                  "times": None, "phases": {"launch_s": None, "reduce_s": None, "recount_s": None, "kpi_s": None}}

        def judged():
            result["checks"] = [checks.get(name) or dep.check_result(
                "not_run", name, "not run: an earlier check left nothing to read") for name in dep.CHECKS]
            return result

        # ---- The launch. A second signal raises here: the launcher ends its processes, and the visit is in no count.
        item = self.gate.Arm(asked["arm"], label, where, control=asked["control"], fault=asked["fault"],
                             sharing=asked["sharing"])
        self.kept = {key: path for key, path in self.kept.items() if key[0] >= ticket["loop"]}
        feed, launch, spec = None, None, None
        try:
            if entry["replays"] is not None:
                feed = self.kept.get((ticket["loop"], entry["replays"]))
                if feed is None:
                    raise run_m1.LaunchError(f"the scenario {entry['replays']} kept no records of the O3 ring in this "
                                             "loop: nothing is replayed")
            spec = self._spec(item, entry, feed, where)
            for process in spec["consumers"]:
                if "--output-dir" in process["command"]:
                    Path(process["command"][process["command"].index("--output-dir") + 1]).mkdir(parents=True)
            if asked["arm"] != "ai_only":
                (where / "native").mkdir()
            if spec["fault"] and spec["fault"]["restart"]:
                (where / "tail-takeover").mkdir()
            if self.live:
                (where / LIVE_FILE).parent.mkdir()
            write_json(where / "spec.json", spec)
            launch = run_m1.launch(spec, where, self.setup.host, self.setup.mps if asked["sharing"] == "mps" else None)
            write_json(where / "launch.json", launch)
        except (run_m1.LaunchError, ValueError, OSError) as error:
            checks["launch"] = dep.check_result("failed", "launch", f"the visit was not launched: {error}")
        result["phases"]["launch_s"] = time.monotonic() - began
        if launch is None:
            return judged()
        wrong, said = launch_check(entry, launch, self.rehearsal)
        checks["launch"] = dep.check_result("failed" if wrong else "passed", "launch", "; ".join(wrong[:3]) or said)
        producer = [process for process in launch["processes"] if process["role"] == "producer"][0]
        result["times"] = {"t_first_ns": producer["started_ns"], "t_last_ns": producer["ended_ns"], "basis": "process"}
        result["facts"].update(sharing=launch["sharing"]["label"], verified=launch["sharing"]["verified"],
                               proof=(launch["sharing"]["proof"] or {}).get("roles"), fault=launch["fault"],
                               processes={process["role"]: {"kind": process["kind"], "pid": process["pid"],
                                                            "status": process["status"], "ended_by": process["ended_by"],
                                                            "cpus": process["cpus"]["applied"]}
                                          for process in launch["processes"]})

        # ---- The outputs, read once, with the readers of the sprints that wrote them.
        mark = time.monotonic()
        try:
            opened = self.reducer.open(where, label, asked)
        except Exception as error:  # every reader has its own error type: whatever one raises fails the streams
            checks["streams"] = dep.check_result("failed", "streams", f"an output does not verify: "
                                                 f"{type(error).__name__}: {error}")
            result["phases"]["reduce_s"] = time.monotonic() - mark
            return judged()
        if opened.output is not None:
            result["run_id"] = opened.output.run_id
            releases = [line["t_release_ns"] for line in opened.output.releases]
            if releases:
                result["times"] = {"t_first_ns": releases[0], "t_last_ns": releases[-1], "basis": "release"}
        wrong, said, facts = self.streams_check(entry, opened, where, ticket)
        result["facts"].update(facts)
        checks["streams"] = dep.check_result("failed" if wrong else "passed", "streams", "; ".join(wrong[:3]) or said)

        # ---- The scorecard of Sprint 4.2 on this one launch.
        try:
            self.reducer.reduce(opened)
        except Exception as error:  # a join that is not possible as documented: a key twice, a time before its cause
            checks["reconciled"] = dep.check_result("failed", "reconciled", f"{type(error).__name__}: {error}")
            result["phases"]["reduce_s"] = time.monotonic() - mark
            return judged()
        card, rows = opened.card, opened.rows
        write_json(where / dep.ROWS_FILE, rows)
        write_json(where / dep.CARD_FILE, card)
        figures = dep.figures_of(card)
        result.update(card=card, rows=rows, figures=figures, said=dep.said_of(figures),
                      scorecard_sha256=dep.sha256_of(card), artifact_sha256=card["identity"].get("artifact_sha256"))
        wrong, said = reconciled_check(card, self.reducer.setup.opportunities)
        checks["reconciled"] = dep.check_result("failed" if wrong else "passed", "reconciled", "; ".join(wrong[:3]) or said)
        result["phases"]["reduce_s"] = time.monotonic() - mark

        # ---- The second reduction, from the raw files, in an interpreter of its own.
        mark = time.monotonic()
        write_json(where / REQUEST_FILE, opened.request)
        found, text = recount(where / REQUEST_FILE)
        if found is None:
            checks["recount"] = dep.check_result("failed", "recount", f"evaluation/recount.py ended with {text}")
        else:
            (where / RECOUNT_FILE).write_text(text, encoding="ascii")
            mine, theirs = card["counts"], found["counts"]
            differing = demo.compare_counts(mine, theirs, sorted(set(mine) | set(theirs)))
            checks["recount"] = dep.check_result(
                "failed" if differing or not mine else "passed", "recount",
                "; ".join(differing[:4]) or f"the second reduction names the same {len(set(mine) & set(theirs))} integer "
                                            "counts as the scorecard and agrees on every one")
        result["phases"]["recount_s"] = time.monotonic() - mark
        # ---- The KPI stream of the deployment: its counts of this visit against the scorecard.
        if checks["recount"]["state"] == "passed":
            mark = time.monotonic()
            checks["kpi"] = self.kpi_check(ticket, card, where)
            result["phases"]["kpi_s"] = time.monotonic() - mark
        return judged()

    def streams_check(self, entry, opened, where, ticket):
        """Did the visit produce each stream its entry declares and none it turns off? (problems, said, facts)."""
        accounts = self.reducer.gate.accounts_of(opened)
        produced, wrong, facts = set(), [], {}
        if opened.output is not None and opened.output.records:
            produced.add("radio")
            plan = self.setup.plans["dsp" if entry["arm"] == "dsp_only" else "tap"]["plan"]
            wrong += self.gate.mp.offered_matches(opened.output, plan)
        produced.update(stream for stream in ("o2", "o3", "feed") if stream in accounts)
        if opened.sensor is not None:
            produced.add("decisions.cusense_like")
            runtime = opened.sensor.report["runtime"]
            facts["runtime"] = {"entry": runtime["entry"], "engine": runtime.get("engine_backend"),
                                "device": runtime.get("device")}
            wanted = entry["axes"]["runtime"]["cusense_like"]
            if runtime["entry"] != wanted:
                wrong.append(f"the sensor ran the runtime {runtime['entry']} and the entry names {wanted}")
            elif wanted == "native" and not self.rehearsal and not (runtime.get("engine_backend") == "tensorrt"
                                                                    and runtime.get("timing_valid")):
                wrong.append(f"the native sensor ran the backend {runtime.get('engine_backend')} without valid timing: "
                             "the showing needs the TensorRT engine")
        if opened.dd is not None:
            produced.add("decisions.delay_doppler")
        declared = set(entry["streams"]["produces"])
        if produced != declared:
            lacking, extra = sorted(declared - produced), sorted(produced - declared)
            wrong.append("the visit " + " and ".join(
                part for part in ((f"did not produce {', '.join(lacking)}" if lacking else ""),
                                  (f"produced {', '.join(extra)}, which its entry turns off" if extra else "")) if part))
        said = f"produced {', '.join(stream for stream in dep.STREAMS if stream in produced) or 'nothing'} and nothing else"
        # The records that the capture-only scenario keeps are what the scenario that replays them is fed.
        if entry["arm"] == "capture_only":
            archive = where / "tail-o3"
            kept = len(list(archive.glob("*.obs"))) if archive.is_dir() else 0
            published = (accounts.get("o3") or {}).get("ended", {}).get("published")
            facts["kept_o3"] = kept
            if kept == 0 or (not self.rehearsal and kept != published):
                wrong.append(f"obs_tail kept {kept} records of the O3 ring, and {published} were published")
            else:
                self.kept[(ticket["loop"], entry["name"])] = archive
                said += f"; obs_tail kept {kept} records of the O3 ring"
        # The live file of a deployment: one line per decision, appended after its publication time.
        live = where / LIVE_FILE
        if self.live and dep.expected_processes(entry).get("sensor") == "sense_host":
            lines = len(live.read_text(encoding="ascii").splitlines()) if live.is_file() else None
            facts["live_lines"] = lines
            scored = None if opened.sensor is None else len(opened.sensor.scored)
            if lines is None:
                wrong.append(f"sense_host wrote no live file {LIVE_FILE}")
            elif scored is not None and lines != scored:
                wrong.append(f"the live file holds {lines} decisions and the sensor scored {scored} windows")
            else:
                said += (f"; the live file holds the {lines} scored decisions" if scored is not None else
                         f"; the live file keeps the {lines} decisions that the sensor published before it was ended")
        return wrong, said, facts

    def close(self):
        """End the MPS control daemon when this deployment started it. One that answered before is left as it was."""
        made = {"mps": self.mps_state, "mps_stopped": None,
                "kpi": None if self.aggregator is None else {"pid": self.aggregator.pid,
                                                             "alive": self.aggregator.poll() is None},
                "page": self.page_record()}
        stopped, text = self._stop_mps()
        if text is not None:
            made.update(mps_stopped=stopped, mps_said=text)
        return made

    def _stop_mps(self):
        """End the MPS daemon that this deployment started: (stopped, what it said), or (None, None) for one it did not."""
        if self.mps_state == "started" and self.setup is not None and self.setup.mps is not None:
            stopped, text = self.setup.mps.stop()
            return stopped, text[:200]
        return None, None


def launch_check(entry, launch, rehearsal):
    """Did the visit launch with the processes and the labels its entry names? (problems, said)."""
    wrong = list(launch["problems"])
    by_role = {process["role"]: process for process in launch["processes"]}
    fault = entry["axes"]["fault"]
    for role, process in by_role.items():
        if process["status"] != 0 and not (fault != "none" and role == "sensor"):
            wrong.append(f"the {role} process ended with status {process['status']} ({process['log']})")
    found, wanted = {role: process["kind"] for role, process in by_role.items()}, dep.expected_processes(entry)
    if found != wanted:
        wrong.append("the launch names the processes " + ", ".join(f"{role} {kind}" for role, kind in sorted(found.items()))
                     + " and the entry " + ", ".join(f"{role} {kind}" for role, kind in sorted(wanted.items())))
    sharing, label = launch["sharing"], dep.expected_label(entry)
    proof = sharing["proof"] or {}
    if sharing["label"] != label:
        wrong.append(f"the launch carries the label {sharing['label']} and the entry names {label}: {sharing['reason']}")
    elif label == "mps" and not (sharing["verified"] or rehearsal):
        wrong.append(f"the label MPS is not proven by a reading of the client list: {sharing['reason']}")
    said = (f"{len(by_role)} process(es) as the entry names them: "
            + ", ".join(f"{role} {kind}" for role, kind in sorted(found.items())) + f"; label {sharing['label']}"
            + (f" on one reading of the client list that names {' and '.join(sorted(proof.get('roles') or []))} as "
               f"client(s) of the server {proof.get('server')}" if sharing["verified"] else
               ", a labeled control outside the daemon" if label == "time_slicing" else ""))
    if label == "mps" and wanted.get("sensor") == "sense_host" and wanted["producer"] == "pilot_ls":
        order = [(event["event"], event["role"]) for event in launch["order"]]
        first = ("ready", "sensor") in order and ("started", "producer") in order \
            and order.index(("ready", "sensor")) < order.index(("started", "producer"))
        if not first or sharing["context_before_receiver"] is False:
            wrong.append("the sensor was not ready, or its context was no client of the server, before the receiver "
                         "was started")
        elif by_role["sensor"]["maps_python"]:
            wrong.append("the warm sense_host maps a Python library")
        else:
            said += "; the sensor was warm and a client before the receiver started"
    if fault != "none":
        note = launch["fault"]
        if note is None or note["kind"] != fault or not note["producer_alive_after"] \
                or note.get("clock") != "schedule_start" or by_role["producer"]["ended_by"] != "itself":
            wrong.append(f"the fault {fault} was not applied as planned: the sensor is ended at a time after the start "
                         "of the offered schedule, and the receiver is never signalled")
        else:
            said += (f"; the sensor was ended {note['after_ms']} ms after the start of the offered schedule and the "
                     "receiver ended by itself")
    return wrong, said


def reconciled_check(card, opportunities):
    """Does every declared opportunity of the visit reconcile once in its scorecard? (problems, said)."""
    wrong = list(card["reconciliation"]["problems"])
    radio = card["radio"]
    said = f"{len(card['reconciliation']['identities'])} relations between the counts hold"
    if radio is not None:
        jobs = radio["jobs"]
        if jobs["offered"] != opportunities:
            wrong.append(f"{jobs['offered']} releases were offered for {opportunities} opportunities of the plan")
        for name, backend in radio["backends"].items():
            if backend["correctness_failures"] or backend["inconsistent_records"]:
                wrong.append(f"{backend['correctness_failures']} block(s) of the {name} processor passed their CRC with "
                             f"other bytes than the original, and {backend['inconsistent_records']} radio record(s) "
                             "contradict the evaluator's comparison")
        said += f"; {jobs['offered']} offered releases, each in one state"
    windows = sum(sensing["windows"]["eligible"] for sensing in card["sensing"].values())
    if card["sensing"]:
        said += f"; {windows} declared windows, each in one state"
    return wrong, said


# ---------------------------------------------------------------- command line
def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--operation", choices=dep.OPERATIONS,
                        help=f"default: the operation of the profile, {dep.DEFAULT_OPERATION}")
    parser.add_argument("--scenario", action="append", metavar="NAME",
                        help="run this scenario of the list; may be repeated; the list order is kept")
    parser.add_argument("--loops", type=int, help="continuous: end after this many loops, the warm-up loop included")
    parser.add_argument("--duration", type=float, metavar="SECONDS",
                        help="continuous: start no visit after this many seconds")
    parser.add_argument("--output-dir", type=Path, help="new directory of the deployment (default: results/runs/demo-...)")
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--live", choices=("on", "off"),
                        help="pass --live to sense_host with a file per visit (default: live_decisions of the profile)")
    parser.add_argument("--kpi", choices=("on", "off"),
                        help="start the aggregator of the KPI stream beside the visits (default: aggregator of "
                             "kpi_stream in the profile)")
    parser.add_argument("--gui", choices=("on", "off"),
                        help="start the server of the live page beside the visits (default: start of kpi_page.server "
                             "in the profile)")
    parser.add_argument("--gui-port", type=int, help="port of the page server (default: the profile; 0 takes a free one)")
    parser.add_argument("--gui-viewer", choices=PAGE_VIEWERS, default="any",
                        help="take only pages that say where they are, with ?viewer=remote or ?viewer=local")
    parser.add_argument("--gui-wait", type=float, default=0.0, metavar="SECONDS",
                        help="before the first visit, wait this long for such a page to attach, and deploy nothing "
                             "without one")
    parser.add_argument("--gui-quiet", type=float, metavar="SECONDS",
                        help=f"with --gui-wait: how long no page of another kind may have asked (default {PAGE_QUIET_S:g})")
    parser.add_argument("--gui-evaluator", choices=("on", "off"),
                        help="send the evaluator overlay to the page (default: the profile)")
    parser.add_argument("--s36-run", type=Path, help="run directory of the accepted Sprint 3.6 gate (default: the newest)")
    parser.add_argument("--s35-run", type=Path, help="run directory of the accepted Sprint 3.5 gate (default: the one "
                                                     "the Sprint 3.6 run names)")
    parser.add_argument("--adapter-build", type=Path, help="adapter build against the patched receiver")
    parser.add_argument("--core-build", type=Path, help="build of the sensing core")
    parser.add_argument("--rehearsal", action="store_true",
                        help="development host: the host twin of the core and no GPU; nothing of it is a showing")
    return parser


def main(argv=None, bench=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    say = lambda line: print(line if line.startswith(("PASS", "FAIL", "NOTE")) else f"run_demo: {line}", flush=True)  # noqa: E731
    out = args.output_dir or ROOT / "results" / "runs" / (
        f"demo-{platform.node()}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    if out.exists():
        parser.exit(2, f"run_demo: {out} already exists. Evidence is never overwritten.\n")
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    previous = {}
    try:
        bench = bench or Bench(args.profile, args.s36_run, args.s35_run, args.adapter_build, args.core_build,
                               args.rehearsal, None if args.live is None else args.live == "on", say,
                               None if args.kpi is None else args.kpi == "on",
                               None if args.gui is None else args.gui == "on", args.gui_port, args.gui_viewer,
                               args.gui_wait, None if args.gui_evaluator is None else args.gui_evaluator == "on",
                               args.gui_quiet).load()
        deployment = dep.Deployment(
            out.resolve(), args.operation or bench.operation, bench.scenarios, bench.bounds, bench, time.monotonic_ns,
            levels_status=bench.levels["status"], gates=bench.gates, selected=args.scenario, loops=args.loops,
            duration_s=args.duration, announce=say,
            context={"command": shlex.join([sys.executable, *sys.argv]), "python": platform.python_version(),
                     "runner": "scripts/run_demo.py"})
        # The runner and its readers stay off the CPUs of the receiver.
        if affinity is not None and bench.launch_config is not None:
            tools = [cpu for cpu in run_m1.parse_cpus(bench.launch_config["cpus"]["tools"]) if cpu in affinity]
            if tools:
                os.sched_setaffinity(0, tools)

        def stop(number, frame):
            name = signal.Signals(number).name
            if deployment.stop_reason is not None:
                raise KeyboardInterrupt(f"{name}, a second time")
            deployment.request_stop(f"signal {name}")
            say(f"{name}: the visit in flight ends and no other one starts. A second signal interrupts it.")

        try:
            previous = {number: signal.signal(number, stop) for number in (signal.SIGINT, signal.SIGTERM)}
        except ValueError:  # not the main thread: the caller stops the deployment through request_stop()
            previous = {}
        manifest = deployment.run()
    except DeploymentError as error:
        parser.exit(2, f"run_demo: {error}\n")
    finally:
        # The aggregator ends by itself when it has seen the manifest. One that is left without one is ended.
        finish = getattr(bench, "finish_feed", None)
        ended = finish() if finish is not None and out.exists() and (out / dep.MANIFEST_FILE).is_file() else \
            finish(0.5) if finish is not None else None
        # The page server sends the last frame of the stream, which the aggregator has just written, and is ended.
        finish = getattr(bench, "finish_page", None)
        shown = None if finish is None else finish() if ended is not None else finish(0.5)
        for number, handler in previous.items():
            signal.signal(number, handler)
        if affinity is not None:
            os.sched_setaffinity(0, affinity)
    bundle = dep.open_bundle(out.resolve(), KNOWN_MODELS, strict=False)
    lines = dep.report_lines(bundle)
    (out.resolve() / REPORT_FILE).write_text("\n".join(lines) + "\n", encoding="ascii")
    print("\n".join(lines), flush=True)
    if ended is not None:
        say(f"KPI stream: {out.resolve() / kpi.STREAM_FILE}; its aggregator ended by {ended['ended_by']} with status "
            f"{ended['status']} (python -m ocudu_cuda_isac.telemetry --run-dir {out} --verify)")
    if shown is not None:
        page = (manifest.get("bench") or {}).get("page") or {}
        say(f"page: its server ended by {shown['ended_by']} with status {shown['status']}, "
            + ("after it sent the last frame of the stream" if shown["sent_the_last_frame"] else
               "before it sent the last frame of the stream")
            + f"; {page.get('said', 'the manifest holds no record of it')} (python scripts/serve_gui.py --replay {out})")
    say(f"evidence: {out.resolve()} (python scripts/show_demo.py {out})")
    return manifest["exit_status"]


if __name__ == "__main__":
    sys.exit(main())
