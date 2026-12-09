"""Check build-demo.sh, start-demo.sh and stop-demo.sh on doubles of what they wrap.

The three scripts wrap targets of the Makefile. Here the Makefile of the checkout runs in a
scratch checkout whose scripts are doubles: an environment, three builders that write receipts,
and a runner that prints the lines of scripts/run_demo.py and takes its two signals. No compiler,
NumPy or GPU is needed, and no port is opened.
"""

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ("build-demo.sh", "start-demo.sh", "stop-demo.sh")
NEEDED = ("bash", "make", "setsid", "pgrep", "pkill", "ps")
S36, S35, EPISODES = "s36-spark-ecf8-20261122T194723Z", "s35-spark-ecf8-20261122T155753Z", "demo-set-20261122T022210Z"
ROWS = ("environment", "sources", "torch", "onnx", "receiver", "adapter", "sensing core", "inputs")

BOOTSTRAP = """#!/usr/bin/env bash
# Double of scripts/bootstrap_env.sh: an environment whose interpreter answers the two import questions.
set -euo pipefail
echo "bootstrap_env $*" >> calls.log
mkdir -p isac/bin
touch isac/pyvenv.cfg
cat > isac/bin/python <<'EOF'
#!/bin/sh
if [ "$1" = "-c" ]; then
    case "$2" in
        "import numpy, torch") [ -f isac/.torch ]; exit ;;
        "import onnx, onnxruntime, pybind11") [ -f isac/.onnx ]; exit ;;
    esac
fi
if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
    echo "pip $*" >> calls.log
    touch isac/.onnx
    exit 0
fi
exec "@PYTHON@" "$@"
EOF
chmod +x isac/bin/python
if [[ $1 == full ]]; then
    echo "constraint ${PIP_CONSTRAINT-unset}" >> calls.log
    touch isac/.torch
fi
"""

GIT = """#!/bin/sh
# Double of git: the submodules of the checkout are fetched.
echo "git $*" >> calls.log
[ "$1" = submodule ] && touch ext/.hydrated
exit 0
"""

PINS = """import sys
from pathlib import Path
sys.exit(0 if "--worktrees" not in sys.argv or Path("ext/.hydrated").exists() else 1)
"""

OCUDU = """import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "calls.log", "a") as log:
    log.write("native_ocudu " + " ".join(sys.argv[1:]) + "\\n")
if sys.argv[1:3] != ["build", "--patched"]:
    sys.exit("the double builds the patched receiver only")
build = ROOT / "build/ocudu-spark-o3"
build.mkdir(parents=True, exist_ok=True)
(build / "isac-native.json").write_text(json.dumps(
    {"series": (ROOT / "patches/series").read_text(), "stamp": time.time_ns()}))
"""

ADAPTER = """import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OCUDU_O3 = ROOT / "build/ocudu-spark-o3"
BUILD = ROOT / "build/ocudu-adapter-o3"


class AdapterError(ValueError):
    pass


def patched_receiver(ocudu_build):
    try:
        receipt = json.loads((Path(ocudu_build) / "isac-native.json").read_text())
    except (OSError, ValueError):
        raise AdapterError("it is not a build of the patched receiver") from None
    if receipt["series"] != (ROOT / "patches/series").read_text():
        raise AdapterError("it was built with another patch series than patches/ocudu/ holds now")
    return receipt


def main():
    with open(ROOT / "calls.log", "a") as log:
        log.write("native_adapter " + " ".join(sys.argv[1:]) + "\\n")
    try:
        if sys.argv[1:] == ["build", "--o3"]:
            if os.environ.get("DOUBLE_FAIL") == "adapter":
                raise AdapterError("the adapter build step exited with status 2")
            BUILD.mkdir(parents=True, exist_ok=True)
            (BUILD / "isac-adapter.json").write_text(json.dumps(
                {"receiver": patched_receiver(DEFAULT_OCUDU_O3)["stamp"], "o3_route": {"compiled": True}}))
            return 0
        if sys.argv[1:] == ["verify", "--o3"]:
            try:
                receipt = json.loads((BUILD / "isac-adapter.json").read_text())
            except OSError:
                raise AdapterError("no adapter receipt") from None
            if receipt["receiver"] != patched_receiver(DEFAULT_OCUDU_O3)["stamp"]:
                raise AdapterError("the OCUDU build was rebuilt after the adapter. Rebuild the adapter.")
            print(json.dumps(receipt, indent=2, sort_keys=True))
            return 0
        raise AdapterError("the double takes: build --o3, verify --o3")
    except AdapterError as error:
        print(f"native_adapter: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
"""

CORE = """import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "calls.log", "a") as log:
    log.write("native_core " + " ".join(sys.argv[1:]) + "\\n")
receipt = ROOT / "build/sense-core/isac-core.json"
if sys.argv[1:2] == ["build"]:
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps({"device": os.environ.get("DOUBLE_DEVICE", "cuda"),
                                   "backends": {"tensorrt": "on" in sys.argv, "host_reference": True}}))
elif sys.argv[1:] == ["verify", "--build-dir", "build/sense-core"] and receipt.is_file():
    print(json.dumps(json.loads(receipt.read_text()), indent=2, sort_keys=True))
else:
    sys.exit("native_core: build/sense-core holds no receipt of a core build")
"""

M1 = """import sys
from pathlib import Path
with open(Path(__file__).resolve().parents[1] / "calls.log", "a") as log:
    log.write("run_m1 " + " ".join(sys.argv[1:]) + "\\n")
print("run_m1: the MPS control daemon on build/mps/pipe ended")
"""

RUNNER = '''"""Double of scripts/run_demo.py: its lines and its two signals, and no deployment."""
import argparse
import json
import os
from pathlib import Path
import platform
import signal
import sys
import time

NAMES = ["dsp_only", "capture_only", "ai_only", "concurrent", "reference_runtime", "time_slicing", "consumer_exit",
         "consumer_restart"]


def say(line):
    print(line if line.startswith(("PASS", "FAIL", "NOTE")) else f"run_demo: {line}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", default="continuous")
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--loops", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gui", default="off")
    parser.add_argument("--gui-port", type=int, default=8765)
    parser.add_argument("--gui-viewer", default="any")
    parser.add_argument("--gui-wait", type=float, default=0.0)
    parser.add_argument("--s36-run")
    args = parser.parse_args()
    out, port = args.output_dir, args.gui_port
    if os.environ.get("DOUBLE_RUNNER") == "refuses":
        parser.exit(2, "run_demo: the page server did not start on 127.0.0.1:8765 (status 1): see gui.log of the "
                       "deployment. Another server may hold the port\\n")
    out.mkdir(parents=True)
    (out / "argv.json").write_text(json.dumps(sys.argv[1:]))
    (out / "signals.json").write_text(json.dumps({"sigint_ignored": signal.getsignal(signal.SIGINT) == signal.SIG_IGN}))
    asked = []

    def stop(number, frame):
        name = signal.Signals(number).name
        if asked:
            raise KeyboardInterrupt(f"{name}, a second time")
        asked.append(f"signal {name}")
        say(f"{name}: the visit in flight ends and no other one starts. A second signal interrupts it.")

    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, signal.SIG_IGN if os.environ.get("DOUBLE_RUNNER") == "deaf" else stop)
    url = f"http://127.0.0.1:{port}/" + ("" if args.gui_viewer == "any" else f"?viewer={args.gui_viewer}")
    say(f"page: {url} on this host; from a second machine, ssh -N -L {port}:127.0.0.1:{port} {platform.node()} "
        "and the same address there")
    say("PASS  S4.3 prepare mps daemon: the MPS control daemon on build/mps/pipe was started and answers; it serves "
        "one device")
    if os.environ.get("DOUBLE_RUNNER") == "unprepared":
        say("FAIL  S4.3 prepare evaluation transmit grids: a grid of the plan differs from the one of the entry")
        parser.exit(2, "run_demo: the preparation failed at evaluation transmit grids: a grid differs\\n")
    if args.gui_wait:
        # As in the runner: the wait for a page does not look at the first signal.
        say(f"page: waiting up to {args.gui_wait:g} s for a page to attach that says it is {args.gui_viewer}, and "
            f"for every other page to be closed: open {url}")
        began = time.monotonic()
        while not Path("attach").exists():
            if time.monotonic() - began > args.gui_wait:
                parser.exit(2, f"run_demo: the deployment was told to wait for a viewer, and after "
                               f"{args.gui_wait:g} s no such page attached: nothing was deployed\\n")
            time.sleep(0.05)
        say(f"page: 1 viewer(s) attached after {time.monotonic() - began:.1f} s: {args.gui_viewer} from 127.0.0.1")
    names = args.scenario or NAMES
    loops = 1 if args.operation == "test" else args.loops
    say(f"deployment {out.name}: operation {args.operation}, {len(names)} scenario(s) per loop ({', '.join(names)}), "
        + ("one pass" if args.operation == "test" else "loops until it is stopped"))
    visit_s, counted, ended, loop = float(os.environ.get("DOUBLE_VISIT_S", "0.2")), 0, None, 0
    try:
        while ended is None:
            if loops is not None and loop >= loops:
                ended = "the list was visited"
                break
            for position, name in enumerate(names):
                if asked:
                    ended = "it was stopped"
                    break
                try:
                    until = time.monotonic() + visit_s
                    while time.monotonic() < until:
                        time.sleep(0.02)
                except KeyboardInterrupt:
                    say(f"{loop:04d}/{name}  {position + 1} of {len(names)}  interrupted: it is in no count")
                    ended = "it was interrupted"
                    break
                counted += 1
                say(f"{loop:04d}/{name}  {position + 1} of {len(names)}  functions")
            else:
                loop += 1
    except KeyboardInterrupt:
        ended = "it was interrupted"
    (out / "manifest.json").write_text(json.dumps({"ended_because": ended, "stop_reason": (asked or [None])[0],
                                                   "counted": counted, "exit_status": 0}))
    say(f"deployment {out.name} ended: {ended}; {counted} visit(s) counted, 0 failed")
    say(f"evidence: {out.resolve()} (python scripts/show_demo.py {out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


@unittest.skipUnless(all(shutil.which(tool) for tool in NEEDED), "needs " + ", ".join(NEEDED))
class DemoScriptTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        # The scripts compare the working directory of a runner with their own, which is the physical one.
        self.root = Path(scratch.name).resolve() / "checkout"
        for name in ("scripts", "bin", "ext", "patches", ".git"):
            (self.root / name).mkdir(parents=True)
        for name in SCRIPTS:
            shutil.copy(ROOT / name, self.root / name)
            (self.root / name).chmod(0o755)
        shutil.copy(ROOT / "Makefile", self.root / "Makefile")
        shutil.copy(ROOT / "scripts/checkout_path.py", self.root / "scripts/checkout_path.py")
        doubles = {"scripts/bootstrap_env.sh": BOOTSTRAP.replace("@PYTHON@", sys.executable), "bin/git": GIT,
                   "scripts/check_pins.py": PINS, "scripts/native_ocudu.py": OCUDU, "scripts/native_adapter.py": ADAPTER,
                   "scripts/native_core.py": CORE, "scripts/run_m1.py": M1, "scripts/run_demo.py": RUNNER,
                   "patches/series": "0001\n"}
        for name, text in doubles.items():
            (self.root / name).write_text(text)
        (self.root / "bin/git").chmod(0o755)
        self.env = {key: value for key, value in os.environ.items()
                    if key not in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "PIP_CONSTRAINT", "DEMO_SSH", "PYTHONPATH")}
        self.env.update(PATH=f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}", PYTHON=sys.executable)
        self.addCleanup(self.end_what_runs)

    # ---- helpers
    def end_what_runs(self):
        """A test that fails leaves no runner behind: the make of a deployment leads its process group."""
        state = self.root / "build/demo/current"
        for line in state.read_text().splitlines() if state.is_file() else ():
            if line.startswith("pid="):
                try:
                    os.killpg(int(line[4:]), signal.SIGKILL)
                except (OSError, ValueError):
                    pass

    def run_script(self, name, *arguments, **given):
        return subprocess.run(["bash", str(self.root / name), *arguments], capture_output=True, text=True, timeout=120,
                              env=dict(self.env, **given), stdin=subprocess.DEVNULL)

    def calls(self, word=None):
        log = self.root / "calls.log"
        lines = log.read_text().splitlines() if log.is_file() else []
        return [line for line in lines if word is None or word in line.split()]

    def builds(self):
        """What was installed and built, in the order of the calls."""
        return [line for line in self.calls() if line.split()[0] in ("bootstrap_env", "pip") or "build" in line.split()]

    def rows(self, text):
        """The rows of a table that build-demo.sh printed: {name: state}."""
        found = {}
        for line in text.splitlines():
            for name in ROWS:
                if line.startswith("build-demo:   ") and line[23:].startswith(name + " "):
                    found[name] = line.split()[1]
        return found

    def inputs(self, verdict="Sprint 3.6: ACCEPTED on this DGX Spark. The native sensing core\n", engine=True,
               s35=True, episodes=True, name=S36):
        runs = self.root / "results/runs"
        out = runs / name / "sense_core"
        (out / "engine/engine").mkdir(parents=True)
        (runs / name / "summary.txt").write_text("PASS  committed tree\n" + verdict)
        (out / "grade.json").write_text("{}\n")
        (out / "manifest.json").write_text(json.dumps({"schema": "x", "s35_run": str(runs / S35)}, indent=2) + "\n")
        if engine:
            (out / "engine/engine/engine.json").write_text("{}\n")
        entry = self.root / "data/episodes" / EPISODES / "episodes/tr-0001"
        if s35:
            (runs / S35 / "cusense_frontend").mkdir(parents=True, exist_ok=True)
            (runs / S35 / "cusense_frontend/split.json").write_text(json.dumps(
                {"schema": "presence-split/v1", "episodes": [{"episode_id": "tr-0001", "directory": str(entry)}]},
                indent=2) + "\n")
        if episodes:
            entry.mkdir(parents=True, exist_ok=True)

    def built(self):
        """A checkout in which the demonstration is built and its recorded inputs lie."""
        self.inputs()
        done = self.run_script("build-demo.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        (self.root / "calls.log").unlink()

    def state(self):
        text = (self.root / "build/demo/current").read_text()
        return dict(line.split("=", 1) for line in text.splitlines())

    def wait_for(self, said, where, seconds=20.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if where.is_file() and said in where.read_text():
                return
            time.sleep(0.05)
        self.fail(f"{where} never said {said!r}: {where.read_text() if where.is_file() else 'no file'}")

    def gone(self, pid, seconds=10.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if subprocess.run(["ps", "-p", str(pid)], capture_output=True).returncode:
                return True
            time.sleep(0.05)
        return False

    # ---- the files
    def test_the_scripts_are_ascii_executable_and_name_no_gate_as_a_step(self):
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for relative in SCRIPTS + ("tests/test_demo_scripts.py", "summarize_all_results.py"):
            data = (ROOT / relative).read_bytes()
            self.assertTrue(data.isascii(), relative)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), relative)
        for relative in SCRIPTS:
            self.assertTrue(os.access(ROOT / relative, os.X_OK), relative)
            text = (ROOT / relative).read_text(encoding="ascii")
            self.assertTrue(text.startswith("#!/usr/bin/env bash\n"), relative)
            self.assertIn("set -euo pipefail\n", text, relative)
            # A gate is named in what a script says, and never in what it runs. The unpatched receiver, whose
            # receipt the gates read, is not built here either.
            for line in text.splitlines():
                if "accept-s" in line:
                    self.assertTrue(line.lstrip().startswith("say "), (relative, line))
                self.assertNotRegex(line, r"make native-build( |$)", relative)
                self.assertNotIn("build_ocudu.sh", line, relative)
        # What the scripts ask of the builders is there under these names.
        adapter = (ROOT / "scripts/native_adapter.py").read_text(encoding="ascii")
        for word in ("def patched_receiver(ocudu_build):", 'DEFAULT_OCUDU_O3 = ROOT / "build/ocudu-spark-o3"'):
            self.assertIn(word, adapter)
        core = (ROOT / "scripts/native_core.py").read_text(encoding="ascii")
        for word in ('"device": config["device"]', 'receipt["backends"] = {"tensorrt": bool(config["tensorrt"])'):
            self.assertIn(word, core)
        runner = (ROOT / "scripts/run_demo.py").read_text(encoding="ascii")
        for word in ('self.say(f"page: {self.page_facts[\'process\'][\'url\']} on this host; from a second machine, "',
                     'self.say(f"page: waiting up to {self.page_wait_s:g} s for a page to attach"',
                     'self.say(f"page: {len(attached)} viewer(s) attached after {waited:.1f} s: "',
                     "for number in (signal.SIGINT, signal.SIGTERM)"):
            self.assertIn(word, runner)
        self.assertIn("was {state} and answers", (ROOT / "tests/integration/mps_pacing.py").read_text(encoding="ascii"))
        self.assertIn('self.announce(f"deployment {self.run_id} ended: ',
                      (ROOT / "src/ocudu_cuda_isac/evaluation/deployment.py").read_text(encoding="ascii"))

    def test_usage(self):
        words = {"build-demo.sh": ("--check", "--force", "--jobs N", "make env", "make hydrate", "make env-full",
                                   "make core-env", "make native-build-o3", "make adapter-build-o3", "make core-build",
                                   "runs no gate", "PIP_CONSTRAINT", "3 everything is built and a recorded input"),
                 "start-demo.sh": ("[remote|local]", "--test", "--loops N", "--wait SECONDS", "--port N",
                                   "--ssh USER@ADDRESS", "--follow", "-- RUNNER OPTIONS", "make demo-page",
                                   "DEMO_SSH", "results/runs/demo-<host>-<UTC time>"),
                 "stop-demo.sh": ("--now", "--timeout SECONDS", "one Ctrl-C of 'make demo'", "the MPS control",
                                  "still waits for its page")}
        refused = {"build-demo.sh": (("--unknown",), ("--jobs",), ("--jobs", "many"), ("--check", "--force")),
                   "start-demo.sh": (("--unknown",), ("both",), ("--loops", "four"), ("--wait",), ("--port", "http"),
                                     ("--ssh",), ("--", "--output-dir", "x")),
                   "stop-demo.sh": (("--unknown",), ("--timeout",), ("--timeout", "soon"))}
        for name in SCRIPTS:
            done = self.run_script(name, "--help")
            self.assertEqual(done.returncode, 0, name)
            for word in words[name]:
                self.assertIn(word, done.stdout, name)
            for arguments in refused[name]:
                done = self.run_script(name, *arguments)
                self.assertEqual(done.returncode, 2, (name, arguments, done.stdout, done.stderr))
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.root / "build").exists())

    # ---- build-demo.sh
    def test_a_fresh_checkout_is_built_in_order_and_a_built_one_is_left_alone(self):
        done = self.run_script("build-demo.sh", "--check")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertEqual(self.rows(done.stdout), dict.fromkeys(ROWS, "missing"))
        self.assertIn("not built. Build what is missing: ./build-demo.sh", done.stdout)
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.root / "isac").exists())

        # Every build, in the order of the Makefile, and no gate: the inputs that only a gate measures are named.
        done = self.run_script("build-demo.sh")
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        self.assertEqual(self.builds(), ["bootstrap_env core", "bootstrap_env full",
                                         "pip -m pip install onnx onnxruntime pybind11", "native_ocudu build --patched",
                                         "native_adapter build --o3", "native_core build --tensorrt on"])
        self.assertEqual(self.calls("git"), ["git submodule update --init --checkout"])
        self.assertEqual(self.calls("constraint"), [f"constraint {self.root}/environments/full-constraints.txt"])
        self.assertEqual(self.rows(done.stdout), dict(dict.fromkeys(ROWS[:-1], "built"), inputs="missing"))
        for word in ("make env\n", f"make hydrate PYTHON={self.root}/isac/bin/python\n",
                     f"env PIP_CONSTRAINT={self.root}/environments/full-constraints.txt make env-full\n",
                     f"env PIP_CONSTRAINT={self.root}/environments/sense-core-constraints.txt make core-env\n",
                     f"make native-build-o3 PYTHON={self.root}/isac/bin/python\n",
                     f"make adapter-build-o3 PYTHON={self.root}/isac/bin/python\n",
                     f"make core-build PYTHON={self.root}/isac/bin/python TENSORRT=on\n",
                     "no accepted Sprint 3.6 run with its engine under results/runs",
                     "which this script does not run", "make accept-s3.5", "make accept-s3.6",
                     "docs/dev/DEVELOPMENT_DEMO.md"):
            self.assertIn(word, done.stdout)
        self.assertNotIn("ready", done.stdout)

        # With the inputs on the host a second call builds nothing.
        self.inputs()
        before = self.builds()
        done = self.run_script("build-demo.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.rows(done.stdout), dict.fromkeys(ROWS, "ok"))
        self.assertIn(f"{S36}, {S35} and the episode set {EPISODES}", done.stdout)
        self.assertIn("ready. Nothing was built.", done.stdout)
        self.assertIn("./start-demo.sh remote", done.stdout)
        self.assertEqual(self.builds(), before)
        done = self.run_script("build-demo.sh", "--check")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.rows(done.stdout), dict.fromkeys(ROWS, "ok"))
        self.assertEqual(self.builds(), before)

    def test_a_checkout_that_was_renamed_is_refused_until_its_former_path_is_linked(self):
        self.inputs()
        self.assertEqual(self.run_script("build-demo.sh").returncode, 0)
        before = self.builds()
        # The environment says where it was made, as venv writes it, and the checkout is renamed.
        (self.root / "isac/pyvenv.cfg").write_text(f"command = {sys.executable} -m venv --prompt isac {self.root}/isac\n")
        self.assertEqual(self.run_script("build-demo.sh", "--check").returncode, 0)
        made, self.root = self.root, self.root.with_name("renamed")
        made.rename(self.root)
        self.env["PATH"] = f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}"
        for arguments in (("--check",), (), ("--force",)):
            done = self.run_script("build-demo.sh", *arguments)
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            self.assertIn(f"this checkout was made at {made} and is now at {self.root}", done.stderr)
            self.assertIn("nothing was checked or built. After 'make relink', run this script again.", done.stderr)
            self.assertEqual(self.rows(done.stdout), {})
        done = self.run_script("start-demo.sh", "local")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("make relink", done.stderr)
        self.assertIn("nothing was deployed", done.stderr)
        self.assertEqual(self.builds(), before)
        # One link, and what was built is found as it is: nothing is built again.
        done = subprocess.run(["make", "relink"], cwd=self.root, capture_output=True, text=True, timeout=60, env=self.env)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(made.resolve(), self.root)
        done = self.run_script("build-demo.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.rows(done.stdout), dict.fromkeys(ROWS, "ok"))
        self.assertEqual(self.builds(), before)

    def test_force_rebuilds_the_adapter_and_the_core_and_never_the_receiver(self):
        self.built()
        receiver = (self.root / "build/ocudu-spark-o3/isac-native.json").read_text()
        done = self.run_script("build-demo.sh", "--force", "--jobs", "3")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.builds(), ["native_adapter build --o3", "native_core build --tensorrt on --jobs 3"])
        self.assertEqual((self.root / "build/ocudu-spark-o3/isac-native.json").read_text(), receiver)
        rows = self.rows(done.stdout)
        self.assertEqual((rows["receiver"], rows["adapter"], rows["sensing core"]), ("ok", "built", "built"))
        self.assertIn("ready. Built: adapter,sensing core.", done.stdout)

    def test_a_step_that_fails_stops_the_build_and_the_next_call_resumes(self):
        # An archive of the repository has no submodules to fetch, and the script says so before it asks Git.
        (self.root / ".git").rmdir()
        done = self.run_script("build-demo.sh")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("this checkout is no Git clone", done.stderr)
        self.assertEqual(self.calls("git"), [])
        (self.root / ".git").mkdir()
        done = self.run_script("build-demo.sh", DOUBLE_FAIL="adapter")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("the step 'adapter' failed", done.stderr)
        self.assertIn("the steps that are done are skipped", done.stderr)
        self.assertEqual(self.calls("native_core"), [])
        (self.root / "calls.log").unlink()
        self.inputs()
        done = self.run_script("build-demo.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.builds(), ["native_adapter build --o3", "native_core build --tensorrt on"])
        # A core for the host twin is no core of a deployment, and the step says where TensorRT comes from.
        (self.root / "build/sense-core/isac-core.json").unlink()
        done = self.run_script("build-demo.sh", DOUBLE_DEVICE="cpu")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("the step 'sensing core' ended with status 0 and its product does not verify", done.stderr)
        (self.root / "scripts/native_core.py").write_text("import sys\nsys.exit('native_core: no TensorRT')\n")
        done = self.run_script("build-demo.sh")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("make core-env-tensorrt", done.stderr)
        self.assertIn("the step 'sensing core' failed", done.stderr)

    def test_a_receiver_of_another_patch_series_is_rebuilt_with_its_adapter(self):
        self.built()
        (self.root / "patches/series").write_text("0001\n0002\n")
        done = self.run_script("build-demo.sh", "--check")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        rows = self.rows(done.stdout)
        self.assertEqual((rows["receiver"], rows["adapter"], rows["sensing core"]), ("missing", "missing", "ok"))
        done = self.run_script("build-demo.sh", "--jobs", "12")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.builds(), ["native_ocudu build --patched --jobs 12", "native_adapter build --o3"])

    def test_the_recorded_inputs_are_found_as_the_runner_finds_them(self):
        self.built()
        shutil.rmtree(self.root / "results")
        shutil.rmtree(self.root / "data")
        cases = (({"verdict": "Sprint 3.6: NOT ACCEPTED on this host\n"}, "no accepted Sprint 3.6 run with its engine"),
                 ({"verdict": "FAIL  S3.6 a check\nSprint 3.6: ACCEPTED on this DGX Spark\n"}, "no accepted Sprint 3.6"),
                 ({"engine": False}, "no accepted Sprint 3.6 run with its engine"),
                 ({"s35": False}, f"{S36} names the Sprint 3.5 run '{self.root}/results/runs/{S35}', which is not on"),
                 ({"episodes": False}, f"{S35} names the episodes of '{self.root}/data/episodes/{EPISODES}/episodes/"
                                       "tr-0001', which are not on this host"))
        for given, said in cases:
            self.inputs(**given)
            for arguments in ((), ("--check",)):
                done = self.run_script("build-demo.sh", *arguments)
                self.assertEqual(done.returncode, 3, (given, done.stdout, done.stderr))
                self.assertIn(said, done.stdout, given)
                self.assertIn("make accept-s3.6", done.stdout, given)
            shutil.rmtree(self.root / "results")
            shutil.rmtree(self.root / "data", ignore_errors=True)
        # The newest accepted run is the one that is named.
        self.inputs()
        self.inputs(name="s36-spark-ecf8-20261123T010000Z")
        done = self.run_script("build-demo.sh", "--check")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("s36-spark-ecf8-20261123T010000Z, ", done.stdout)
        self.assertEqual(self.builds(), [])

    # ---- start-demo.sh and stop-demo.sh
    def test_nothing_is_deployed_on_a_checkout_that_is_not_built(self):
        done = self.run_script("start-demo.sh", "remote")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("missing  adapter", done.stderr)
        self.assertIn("nothing was deployed. Build first: ./build-demo.sh", done.stderr)
        self.inputs()
        self.assertEqual(self.run_script("build-demo.sh").returncode, 0)
        shutil.rmtree(self.root / "results")
        done = self.run_script("start-demo.sh", "remote")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("make accept-s3.6", done.stderr)
        self.assertFalse((self.root / "build/demo").exists())
        self.assertFalse((self.root / "results").exists())
        done = self.run_script("stop-demo.sh")
        self.assertEqual((done.returncode, done.stdout), (0, "stop-demo: no deployment runs.\n"))
        # Inputs that the command line names are the runner's to judge: only what is not built holds a start back.
        done = self.run_script("start-demo.sh", "remote", "--wait", "0", "--", "--s36-run", "/elsewhere/s36-run")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(json.loads((self.root / self.state()["run"] / "argv.json").read_text())[-2:],
                         ["--s36-run", "/elsewhere/s36-run"])
        self.assertEqual(self.run_script("stop-demo.sh", "--now").returncode, 0)
        shutil.rmtree(self.root / "build/sense-core")
        done = self.run_script("start-demo.sh", "remote", "--", "--s36-run", "/elsewhere/s36-run")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("missing  sensing core", done.stderr)

    def test_a_remote_deployment_is_started_once_and_stopped_as_one_ctrl_c_stops_it(self):
        self.built()
        done = self.run_script("start-demo.sh", "remote", "--ssh", "cuda-isac@130.127.199.11", "--",
                               "--scenario", "concurrent", "--scenario", "dsp_only")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        state = self.state()
        run, log = self.root / state["run"], self.root / state["log"]
        self.assertRegex(state["run"], r"^results/runs/demo-\S+-\d{8}T\d{6}Z$")
        self.assertEqual(state["log"], f"build/demo/{run.name}.log")
        self.assertEqual((state["mode"], state["ssh"], state["url"]),
                         ("remote", "cuda-isac@130.127.199.11", "http://127.0.0.1:8765/?viewer=remote"))
        for word in (f"start-demo: deploying {state['run']}\n",
                     f"with: make demo-page DEMO=\"--gui-viewer remote --gui-wait 300 --output-dir {state['run']} "
                     f"--scenario concurrent --scenario dsp_only\"   (in the background, pid {state['pid']}, ",
                     "It waits up to 300 s for the page below, then loops through the scenarios until ./stop-demo.sh.",
                     "  1. On the second machine, open a tunnel to this host and leave it open:\n"
                     "         ssh -N -L 8765:127.0.0.1:8765 cuda-isac@130.127.199.11\n",
                     "  2. In a browser on that machine, open:\n         http://127.0.0.1:8765/?viewer=remote\n",
                     f"Follow it: tail -f {state['log']}\n", "End it:    ./stop-demo.sh\n"):
            self.assertIn(word, done.stdout)
        self.assertNotIn("xdg-open", done.stdout)
        # The runner got the target of the Makefile and the options of the script, in a session of its own.
        self.assertEqual(json.loads((run / "argv.json").read_text()),
                         ["--gui", "on", "--gui-viewer", "remote", "--gui-wait", "300", "--output-dir", state["run"],
                          "--scenario", "concurrent", "--scenario", "dsp_only"])
        pid = int(state["pid"])
        shown = subprocess.run(["ps", "-o", "sid=,args=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
        self.assertEqual(shown[:3], [str(pid), "make", "demo-page"])
        # It is no job of a shell: the runner has the signals of a make at a terminal, as this process has them.
        self.assertEqual(json.loads((run / "signals.json").read_text()),
                         {"sigint_ignored": signal.getsignal(signal.SIGINT) == signal.SIG_IGN})

        # One deployment at a time: the second call starts nothing and says again how the page is opened.
        again = self.run_script("start-demo.sh", "local")
        self.assertEqual(again.returncode, 1, again.stdout + again.stderr)
        self.assertIn(f"a deployment runs already: {state['run']}", again.stdout)
        self.assertIn("ssh -N -L 8765:127.0.0.1:8765 cuda-isac@130.127.199.11", again.stdout)
        self.assertEqual(len(list((self.root / "results/runs").glob("demo-*"))), 1)

        # A page attaches and the list is visited. One stop lets the visit in flight end.
        (self.root / "attach").write_text("")
        self.wait_for("1 of 2  functions", log)
        done = self.run_script("stop-demo.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        manifest = json.loads((run / "manifest.json").read_text())
        self.assertEqual((manifest["ended_because"], manifest["stop_reason"]), ("it was stopped", "signal SIGTERM"))
        self.assertGreaterEqual(manifest["counted"], 1)
        text = log.read_text()
        self.assertEqual(text.count("SIGTERM: the visit in flight ends"), 1)
        self.assertNotIn("interrupted", text)
        for word in (f"stop-demo: ending {state['run']}\n", "The visit in flight ends and no other one starts",
                     f"stop-demo: deployment {run.name} ended: it was stopped; {manifest['counted']} visit(s) counted",
                     f"stop-demo: Evidence: {state['run']}\n", f"stop-demo: Read it:  make demo-show RUN={state['run']}\n"):
            self.assertIn(word, done.stdout)
        # The runner closed its deployment, so the daemon it started is its own to end.
        self.assertEqual(self.calls("run_m1"), [])
        self.assertTrue(self.gone(pid))
        self.assertFalse((self.root / "build/demo/current").exists())
        done = self.run_script("stop-demo.sh")
        self.assertEqual((done.returncode, done.stdout), (0, "stop-demo: no deployment runs.\n"))

    def test_a_local_pass_ends_by_itself_and_the_next_deployment_starts(self):
        self.built()
        done = self.run_script("start-demo.sh", "local", "--test", "--wait", "0", "--port", "8799", DOUBLE_VISIT_S="0.05")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        state = self.state()
        run, log = self.root / state["run"], self.root / state["log"]
        for word in ("It runs one pass through the scenarios and ends by itself, and takes the page below when it comes.",
                     "  In a browser on the desktop of this host, open:\n         http://127.0.0.1:8799/?viewer=local\n",
                     "xdg-open 'http://127.0.0.1:8799/?viewer=local'"):
            self.assertIn(word, done.stdout)
        self.assertNotIn("ssh -N", done.stdout)
        self.assertEqual(json.loads((run / "argv.json").read_text()),
                         ["--gui", "on", "--gui-viewer", "local", "--gui-wait", "0", "--output-dir", state["run"],
                          "--operation", "test", "--gui-port", "8799"])
        self.wait_for("ended: the list was visited; 8 visit(s) counted", log)
        self.assertTrue(self.gone(int(state["pid"])))
        done = self.run_script("stop-demo.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for word in ("the deployment has ended by itself.", "ended: the list was visited; 8 visit(s) counted",
                     f"Evidence: {state['run']}"):
            self.assertIn(word, done.stdout)
        self.assertFalse((self.root / "build/demo/current").exists())
        # A state that names a deployment which ended is no deployment that runs. The address of the tunnel is
        # this account at an address of the host, or what DEMO_SSH names.
        time.sleep(1.1)
        done = self.run_script("start-demo.sh", "--loops", "2", "--wait", "0", DEMO_SSH="someone@spark")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("ssh -N -L 8765:127.0.0.1:8765 someone@spark\n", done.stdout)
        self.assertIn("http://127.0.0.1:8765/?viewer=remote", done.stdout)
        self.assertNotEqual(self.state()["run"], state["run"])
        done = self.run_script("stop-demo.sh", "--now")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_nothing_is_deployed_while_a_run_of_the_study_holds_the_host(self):
        # Rule G5 of the plan of the study: one deployment or one experiment. A launcher of the study leaves the
        # process that holds the host and its start in build/study/current (scripts/demo_guard.py lock --hold).
        self.built()
        text = Path(f"/proc/{os.getpid()}/stat").read_text() if Path(f"/proc/{os.getpid()}/stat").is_file() else None
        if text is None:
            self.skipTest("needs /proc")
        began = text.rsplit(") ", 1)[1].split()[19]
        (self.root / "build/study").mkdir(parents=True)
        held = self.root / "build/study/current"
        held.write_text(f"schema=host-hold/v1\nrun=s51-spark-ecf8-20261210T101500Z\npid={os.getpid()}\nstart={began}\n"
                        "since=2026-12-10T10:15:00Z\n")
        done = self.run_script("start-demo.sh", "remote", "--wait", "0")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn(f"start-demo: a run of the study holds this host: s51-spark-ecf8-20261210T101500Z (process "
                      f"{os.getpid()}, since 2026-12-10T10:15:00Z). A deployment and a run of the study share the GPU: "
                      "nothing was deployed. Start again when it has ended.", done.stderr)
        self.assertFalse((self.root / "build/demo").exists())
        self.assertEqual(list((self.root / "results/runs").glob("demo-*")), [])
        self.assertEqual(self.calls(), [])
        # The run ended and its number went to a later process, or to none: nothing holds the host, the state
        # of the run is left as it lies, and the deployment starts.
        for text in (f"run=s51-spark-ecf8-20261210T101500Z\npid={os.getpid()}\nstart=1\n",
                     "run=s51-spark-ecf8-20261210T101500Z\npid=4194399\nstart=77\n", "run=a state without a process\n"):
            held.write_text(text)
            done = self.run_script("start-demo.sh", "remote", "--wait", "0")
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertEqual(held.read_text(), text)
            self.assertEqual(self.run_script("stop-demo.sh", "--now").returncode, 0)
            time.sleep(1.1)
        done = self.run_script("start-demo.sh", "--help")
        self.assertEqual(done.returncode, 0)
        self.assertIn("none while a run of\nthe study holds this host", done.stdout)

    def test_a_deployment_that_waits_for_its_page_is_ended_at_once_with_the_daemon_it_started(self):
        self.built()
        done = self.run_script("start-demo.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"ssh -N -L 8765:127\.0\.0\.1:8765 \S+@\S+\n")
        state = self.state()
        run, log = self.root / state["run"], self.root / state["log"]
        self.wait_for("page: waiting up to 300 s", log)
        began = time.monotonic()
        done = self.run_script("stop-demo.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertLess(time.monotonic() - began, 15.0)
        for word in ("It still waited for its page: nothing was deployed.",
                     "Ended the MPS control daemon that the deployment had started.",
                     f"It left {state['run']} without a manifest: nothing of it is counted. Its log: {state['log']}"):
            self.assertIn(word, done.stdout)
        self.assertNotIn("The visit in flight ends", done.stdout)
        self.assertEqual(self.calls("run_m1"), ["run_m1 mps stop"])
        self.assertFalse((run / "manifest.json").exists())
        self.assertTrue(self.gone(int(state["pid"])))
        self.assertFalse((self.root / "build/demo/current").exists())

    def test_now_interrupts_the_visit_in_flight(self):
        self.built()
        done = self.run_script("start-demo.sh", "remote", "--wait", "0", DOUBLE_VISIT_S="60")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        state = self.state()
        run, log = self.root / state["run"], self.root / state["log"]
        self.wait_for("loops until it is stopped", log)
        began = time.monotonic()
        done = self.run_script("stop-demo.sh", "--now")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertLess(time.monotonic() - began, 15.0)
        self.assertIn("Interrupting the visit in flight.", done.stdout)
        manifest = json.loads((run / "manifest.json").read_text())
        self.assertEqual((manifest["ended_because"], manifest["counted"]), ("it was interrupted", 0))
        self.assertIn("0000/dsp_only  1 of 8  interrupted: it is in no count", log.read_text())
        self.assertIn("ended: it was interrupted; 0 visit(s) counted", done.stdout)
        self.assertEqual(self.calls("run_m1"), [])

    def test_a_runner_that_ends_before_its_page_and_one_that_was_started_elsewhere(self):
        self.built()
        done = self.run_script("start-demo.sh", "remote", DOUBLE_RUNNER="refuses")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("Another server may hold the port", done.stderr)
        self.assertIn("the deployment ended before its page server listened", done.stderr)
        self.assertFalse((self.root / "build/demo/current").exists())
        # A check of the preparation that fails is said here, and not only in the log.
        time.sleep(1.1)
        done = self.run_script("start-demo.sh", "remote", DOUBLE_RUNNER="unprepared")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("FAIL  S4.3 prepare evaluation transmit grids", done.stderr)
        self.assertIn("the preparation of the deployment failed and nothing was deployed", done.stderr)
        self.assertNotIn("ssh -N", done.stdout)
        self.assertFalse((self.root / "build/demo/current").exists())
        self.assertEqual(self.calls("run_m1"), ["run_m1 mps stop"])
        time.sleep(1.1)
        # A deployment of this checkout that another terminal started is neither doubled nor ended here.
        other = subprocess.Popen(["make", "demo-page", "DEMO=--output-dir results/runs/demo-elsewhere"], cwd=self.root,
                                 env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(other.wait)
        self.addCleanup(lambda: os.killpg(other.pid, signal.SIGKILL) if other.poll() is None else None)
        self.wait_for("--output-dir", self.root / "results/runs/demo-elsewhere/argv.json")
        done = self.run_script("start-demo.sh", "remote")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stderr, r"a deployment of this checkout runs that these scripts did not start \(process \d+\)")
        done = self.run_script("stop-demo.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"no deployment of \./start-demo\.sh runs\. Process \d+ is a deployment of this")
        self.assertIsNone(other.poll())


if __name__ == "__main__":
    unittest.main()
