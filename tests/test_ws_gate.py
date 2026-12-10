"""Check the lean gate of a step of the workshop paper against tool doubles. No environment, run of record or GPU is needed.

scripts/ws_gate.sh is built once, by implementation index I-01, and every later step calls it
with a file that names its unit modules, its build and its driver. Checked here, on a copy of
the script in a scratch tree whose interpreter is a double:

  * the gate of I-01 runs the static check of the guard, the unit modules of the step alone
    with the tests of the plan documents, and its driver, in that order; it takes no host,
    builds nothing, runs neither suite and deploys nothing, and it writes summary.txt, gate.txt
    and gate.json;
  * the sort of what the static check named is the step of the gate of Sprint 5.1, byte for
    byte. What it decides is said, and the demonstration suite is run by no gate that was not
    asked to: with --demo-check, which make accept-i<NN>-d passes, the gate runs the suite where
    the sort says it is owed and fails where it fails;
  * the lines of a driver's grade are shown whatever bytes the file holds;
  * a step that adds a native file holds the host, builds, has the guard check the builds
    and deploy the demonstration, in the order of the lean gate;
  * the quick check resolves the plan of the driver before its launch and accepts nothing;
  * a summary is at most 80 lines, keeps every FAIL line and counts what did not fit;
  * a step without a gate file, a gate file that names a module the tree does not hold, a
    skipped unit case, a failed grade and a run directory that exists are each refused.
"""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/ws_gate.sh"
EARLIER = ROOT / "scripts/accept_s5_1.sh"
GATE = ROOT / "experiments/infocom_ws/gates/i01.json"
STATIC = "PASS  S4.7 static frozen: the 10 files that rule G2 freezes have the bytes of the baseline\n" \
         "PASS  S4.7 static shared: the files that a deployment runs have the bytes of the baseline\n" \
         "NOTE  S4.7 static demonstration suite: said by the guard"
GRADE = """PASS  I-01 records protocol: protocol W version 1 is a draft of 11 families
PASS  I-01 tables table_ii: 23 numbers in 2 rows
NOTE  I-01 preflight no report of the station was given
ws_protocol: 5 of 5 cases passed, 2 of 2 checks"""
GRADE_JSON = {"judgment": "pass", "hardware_gate": "closed", "cases": 5, "cases_passed": 5, "checks": 2,
              "checks_passed": 2, "checks_failed": 0}
ADDED = ["native/ocudu_adapter/du/grant_core.cpp", "native/ocudu_adapter/du/pin/0001.patch"]
HELD = "native/ocudu_adapter/observer/pilot_ls.cpp"
BASELINE = {"native": {"files": [HELD], "wirable": {}}}
UNIT = "Ran 42 tests in 1.500s\n\nOK"
# A step that adds a native file: it holds the host, builds, and asks for the two checks of the guard behind it.
NATIVE_STEP = {
    "schema": "ws-gate/v1", "index": "I-04", "selector": "du_soak", "title": "a step that adds a native file",
    "unit": ["tests/unit/test_du_soak.py"], "documents": False,
    "build": [{"label": "the adapters whose receipts bind the tree", "log": "adapter-build",
               "command": ["{python}", "scripts/native_adapter.py", "build", "--run-dir", "{run_dir}/adapter-build"]}],
    "driver": {"script": "tests/integration/du_soak.py", "config": "configs/integration/du_soak.json",
               "check_config": "configs/integration/du_soak_check.json", "output": "du_soak", "holds_host": True},
    "built": True, "deployed": True, "accepts": "BUILD ACCEPTED", "closes": "The sensor ran beside the scheduled gNB."}
# The interpreter double answers each call of the gate from FAKE_* variables and logs it. Inline programs of the
# gate are run by the real interpreter and are not logged.
PYTHON_DOUBLE = """#!/bin/sh
root={root}
if [ "$1" = "-c" ]; then exec {real} "$@"; fi
echo "$*" >> "$root/calls.log"
answer() {{ printf '%s\\n' "$1"; exit "${{2:-0}}"; }}
case "$*" in
    "scripts/demo_guard.py static --record "*) printf '%s' "$FAKE_STATIC_RECORD" > "$4"
        answer "$FAKE_STATIC" "${{FAKE_STATIC_STATUS:-0}}" ;;
    "scripts/demo_guard.py built "*) answer "PASS  S4.7 built adapter: the tools have the bytes of the baseline" \\
        "${{FAKE_BUILT_STATUS:-0}}" ;;
    "scripts/demo_guard.py deployed "*) answer "PASS  S4.7 deployed loop: eight of eight scenarios function" ;;
    "scripts/demo_guard.py lock --hold "*) answer "PASS  S4.7 lock host: no deployment, no client, no run of the study" \\
        "${{FAKE_LOCK_STATUS:-0}}" ;;
    "scripts/demo_guard.py lock --release "*) answer "demo_guard: the hold of the host was removed" ;;
    "scripts/run_tests.py --suite demo") answer "${{FAKE_DEMO:-$FAKE_UNIT}}" ;;
    "scripts/run_tests.py --suite twin --module "*) answer "$FAKE_UNIT" ;;
    "scripts/native_adapter.py build --run-dir "*) answer "adapter built" "${{FAKE_BUILD_STATUS:-0}}" ;;
    "tests/integration/"*" --plan"*) answer "PLAN  the configuration resolves" "${{FAKE_PLAN_STATUS:-0}}" ;;
    "tests/integration/"*" --output-dir "*) cp -r "$root/driver-output" "$5"; exit "${{FAKE_DRIVER_STATUS:-0}}" ;;
    *) echo "python double: unexpected call: $*" >&2; exit 97 ;;
esac
"""


def static_record(owed=False, changed=()):
    return json.dumps({"findings": [{"name": "frozen", "state": "pass"},
                                    {"name": "demonstration suite", "state": "note" if owed else "pass", "owed": owed,
                                     "changed": list(changed), "documents": ["Makefile", "README.md"]}]})


def sort_of(path):
    """The inline program by which a gate sorts what the static check named: the text between its two marks."""
    text = Path(path).read_text(encoding="ascii")
    start = text.index("owed=$(\"$python\" -c '") + len("owed=$(\"$python\" -c '")
    return text[start:text.index("' \"$run_dir/static.json\" experiments/demo/baseline.json", start)]


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "scripts").mkdir()
        shutil.copy(SCRIPT, self.root / "scripts/ws_gate.sh")
        (self.root / "isac/bin").mkdir(parents=True)
        python = self.root / "isac/bin/python"
        python.write_text(PYTHON_DOUBLE.format(root=shlex.quote(str(self.root)), real=shlex.quote(sys.executable)))
        python.chmod(0o755)
        (self.root / "experiments/demo").mkdir(parents=True)
        (self.root / "experiments/demo/baseline.json").write_text(json.dumps(BASELINE))
        self.gate = json.loads(GATE.read_text(encoding="ascii"))
        self.place("i01", self.gate)
        self.driver_output()
        self.environment = dict(os.environ, FAKE_STATIC=STATIC, FAKE_STATIC_RECORD=static_record(), FAKE_UNIT=UNIT)

    def place(self, step, gate):
        """A gate file in the scratch tree, with an empty file for every module, driver and configuration it names."""
        path = self.root / f"experiments/infocom_ws/gates/{step}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(gate))
        driver = gate.get("driver") or {}
        for name in list(gate.get("unit") or []) + [driver.get(key) for key in ("script", "config", "check_config")]:
            if name:
                (self.root / name).parent.mkdir(parents=True, exist_ok=True)
                (self.root / name).write_text("")

    def driver_output(self, grade=GRADE, grade_json=None):
        out = self.root / "driver-output"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir()
        (out / "grade.txt").write_text(grade + "\n")
        (out / "grade.json").write_text(json.dumps(grade_json or GRADE_JSON))

    def run_gate(self, *arguments, step="i01", **changes):
        for name in ("run", "calls.log"):
            path = self.root / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
        done = subprocess.run(["bash", str(self.root / "scripts/ws_gate.sh"), "--step", step, "--run-dir",
                               str(self.root / "run"), *arguments], capture_output=True, text=True,
                              env=dict(self.environment, **changes), check=False)
        summary = (self.root / "run/summary.txt").read_text() if (self.root / "run/summary.txt").is_file() else ""
        calls = (self.root / "calls.log").read_text().splitlines() if (self.root / "calls.log").is_file() else []
        return done, summary, calls

    def place_of(self, calls, start):
        return next(index for index, call in enumerate(calls) if call.startswith(start))

    def test_the_gate_of_i01_runs_static_its_unit_modules_and_its_driver_and_nothing_else(self):
        done, summary, calls = self.run_gate()
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-2000:])
        self.assertNotIn("FAIL  ", summary)
        lines = summary.splitlines()
        self.assertTrue(lines[0].startswith("Workshop step I-01 acceptance on "), lines[0])
        self.assertIn("the scaffold: the lean gate, the draft of protocol W", lines[0])
        self.assertIn("Workshop step I-01: ACCEPTED on this host. The draft of protocol W validates", lines[-1])
        self.assertIn("No receiver was launched and nothing is graded", lines[-1])
        modules = self.gate["unit"] + ["tests/test_plan_documents.py"]
        for text in ("PASS  S4.7 static frozen", "PASS  I-01 demonstration suite: not owed",
                     f"PASS  I-01 unit modules, {len(modules)} of the twin suite: {' '.join(modules)} (42 ran, 0 skipped)",
                     "PASS  I-01 records protocol", "NOTE  I-01 preflight no report of the station was given",
                     "PASS  I-01 integration grade: 5 of 5 cases, 2 of 2 checks, judgment pass, hardware gate closed "
                     "(ws_protocol/grade.json)", f"Send back: {self.root / 'run/summary.txt'}"):
            self.assertIn(text, summary)
        # The unit modules of the step alone, in one run of the twin suite: no suite is run whole.
        wanted = "scripts/run_tests.py --suite twin " + " ".join(f"--module {name}" for name in modules)
        self.assertEqual(calls, ["scripts/demo_guard.py static --record " + str(self.root / "run/static.json"), wanted,
                                 "tests/integration/ws_protocol.py --config configs/integration/ws_protocol.json "
                                 f"--output-dir {self.root / 'run/ws_protocol'}"])
        # It took no host, checked no build and deployed nothing: the patch of this step adds no native file.
        for name in ("lock.log", "built.txt", "deployed.txt", "demo-suite.log", "plan.log"):
            self.assertFalse((self.root / "run" / name).exists(), name)
        record = json.loads((self.root / "run/gate.json").read_text())
        self.assertEqual((record["schema"], record["step"], record["mode"], record["verdict"]),
                         ("ws-gate-run/v1", "I-01", "accept", "ACCEPTED"))
        self.assertEqual(record["counts"]["FAIL"], 0)
        self.assertIn("PASS  I-01 tables table_ii: 23 numbers in 2 rows", record["lines"])
        self.assertEqual((self.root / "run/gate.txt").read_text().splitlines()[0], lines[0])
        self.assertTrue((self.root / "run/ws_protocol/grade.json").is_file())
        # Further arguments reach the driver as words.
        done, _, calls = self.run_gate("--driver-args", "--station-preflight /a/report.json")
        self.assertEqual(done.returncode, 0)
        self.assertTrue(calls[-1].endswith("/run/ws_protocol --station-preflight /a/report.json"), calls[-1])

    def test_the_sort_is_that_of_the_gate_of_sprint_5_1_and_the_suite_runs_only_where_it_is_asked_for(self):
        self.assertEqual(sort_of(SCRIPT), sort_of(EARLIER))
        # Files that the study added under native/: the suite is not run, asked for or not, and this step rebuilds nothing.
        for arguments in ((), ("--demo-check",)):
            done, summary, calls = self.run_gate(*arguments, FAKE_STATIC_RECORD=static_record(True, ADDED))
            self.assertEqual(done.returncode, 0, done.stdout[-2000:])
            self.assertIn("NOTE  I-01 demonstration suite: not run by this gate: 2 file(s) changed since its last pass on "
                          f"this host, each one added by the study under native/ or a build list or README that gained "
                          f"lines ({ADDED[0]}, {ADDED[1]})", summary)
            self.assertIn("NOTE  I-01 adds no file to a native tree: the files named above were rebuilt and checked by the "
                          "gate of the step that added them", summary)
            self.assertNotIn("scripts/run_tests.py --suite demo", calls)
        failing = "Ran 975 tests in 1564.730s\n\nFAILED (failures=1)"
        # A shared tool, a native source of the baseline or a module of the suite owes the suite. The gate says so and
        # does not run it: 25 minutes are spent where they are asked for, and a step is accepted on its own lines.
        for changed in (["scripts/run_m1.py"], ADDED + [HELD], ["tests/test_accept_s4_5.py"]):
            done, summary, calls = self.run_gate(FAKE_STATIC_RECORD=static_record(True, changed), FAKE_DEMO=failing)
            self.assertEqual(done.returncode, 0, done.stdout[-2000:])
            self.assertNotIn("scripts/run_tests.py --suite demo", calls)
            self.assertFalse((self.root / "run/demo-suite.log").exists())
            self.assertIn(f"NOTE  I-01 demonstration suite: owed: {changed[-1]} has other bytes than at its last pass on "
                          "this host, and a deployment runs them or the suite tests them. This gate does not run it, and "
                          "it stays owed in the words of the guard: 25 minutes without a GPU, where it is asked for, with "
                          "make accept-i01-d or make test-demo", summary)
            self.assertNotIn("FAIL  ", summary)
            self.assertIn("Workshop step I-01: ACCEPTED on this host.", summary)
            # Asked for, it runs here, before the unit modules of the step, and its pass is a line of the gate.
            done, summary, calls = self.run_gate("--demo-check", FAKE_STATIC_RECORD=static_record(True, changed))
            self.assertEqual(done.returncode, 0, done.stdout[-2000:])
            self.assertLess(calls.index("scripts/run_tests.py --suite demo"),
                            self.place_of(calls, "scripts/run_tests.py --suite twin --module"))
            self.assertIn(f"The demonstration suite is owed: {changed[-1]} has other bytes than at its last pass",
                          (self.root / "run/gate.txt").read_text())
            self.assertIn("Running it, as --demo-check asks: about 25 minutes, without a GPU.",
                          (self.root / "run/gate.txt").read_text())
            self.assertIn("PASS  I-01 demonstration suite, owed and run here: make test-demo (42 ran, 0 skipped)", summary)
        # Asked for, a suite that fails fails the gate, and the lines of the step are still run and shown.
        done, summary, calls = self.run_gate("--demo-check", FAKE_STATIC_RECORD=static_record(True, [HELD]), FAKE_DEMO=failing)
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  I-01 demonstration suite, owed and run here: make test-demo (975 ran; see demo-suite.log)",
                      summary)
        self.assertIn("PASS  I-01 integration grade: 5 of 5 cases, 2 of 2 checks", summary)
        self.assertIn("Workshop step I-01: NOT ACCEPTED on this host", summary)
        # A host without a pass of the suite: said, and run where it is asked for.
        done, summary, calls = self.run_gate(FAKE_STATIC_RECORD=static_record(True))
        self.assertEqual(done.returncode, 0, done.stdout[-2000:])
        self.assertIn("NOTE  I-01 demonstration suite: owed: this host holds no pass of it. This gate does not run it",
                      summary)
        self.assertNotIn("scripts/run_tests.py --suite demo", calls)
        done, summary, calls = self.run_gate("--demo-check", FAKE_STATIC_RECORD=static_record(True))
        self.assertEqual(done.returncode, 0, done.stdout[-2000:])
        self.assertIn("scripts/run_tests.py --suite demo", calls)
        # A suite that is not owed is run by neither.
        done, summary, calls = self.run_gate("--demo-check")
        self.assertEqual(done.returncode, 0, done.stdout[-2000:])
        self.assertIn("PASS  I-01 demonstration suite: not owed", summary)
        self.assertNotIn("scripts/run_tests.py --suite demo", calls)
        # A record of the static check that names no state of the suite is a fault of the gate, asked or not.
        done, summary, _ = self.run_gate(FAKE_STATIC_RECORD="{}")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  I-01 demonstration suite: the record of the static check names no state", summary)
        # A frozen file that changed fails the static check, and with it the gate.
        done, summary, _ = self.run_gate(FAKE_STATIC="FAIL  S4.7 static frozen: gui/index.html changed", FAKE_STATIC_STATUS="1")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S4.7 static frozen: gui/index.html changed", summary)
        # A quick check runs no suite, so it takes no --demo-check. The switch of the first gates, which left the suite
        # out and failed while it was owed, is gone with the default it switched off.
        for arguments, words in ((["--check", "--demo-check"], "--demo-check belongs to an acceptance: a quick check runs "
                                                               "no suite. Run: make accept-i<NN>-d"),
                                 (["--no-demo-suite"], "Usage: bash scripts/ws_gate.sh --step i<NN> [--check] [--demo-check]")):
            refused = subprocess.run(["bash", str(self.root / "scripts/ws_gate.sh"), "--step", "i01", "--run-dir",
                                      str(self.root / "refused"), *arguments], capture_output=True, text=True,
                                     env=self.environment, check=False)
            self.assertEqual(refused.returncode, 2, arguments)
            self.assertIn(words, refused.stderr)
            self.assertFalse((self.root / "refused").exists())

    def test_the_lines_of_a_grade_are_shown_whatever_bytes_it_holds(self):
        # The grade of the gate of I-05, run i05-spark-ecf8-20261210T194045Z: nvidia-cuda-mps-control answered an option
        # it does not know with a NUL byte and its usage text, and the driver of that day wrote the answer into one
        # line. grep read the file as binary: the gate counted its lines, passed the grade and showed none of them.
        # The bytes of that line are copied from the returned grade.txt, cut behind the first words of the usage.
        blocked = ("PASS  I-05 mps_static_sm blocked: BLOCKED CELL: f7-20-mps_static_sm-third-x1, "
                   "f7-20-mps_static_sm-first-x4: the entry mps_static_sm is no run on this host and no default stands in "
                   "its place. Reason: nvidia-cuda-mps-control -d -S started no daemon that answers within 10 s: "
                   "Unrecognized option \x00\nCUDA MPS Control for Linux/Unix/QNX.\nCopyright (C) 2003 - 2025 NVIDIA "
                   "Corporation.\n\n  This program allows multiple CUDA processes to share a single GPU context.")
        before = "PASS  I-05 mps_thread_pct cell first-x4: beside the receiver 112 of 112 windows in 448 submissions"
        after = "PASS  I-05 time_slicing cell first-x4: beside the receiver 109 of 112 windows in 436 submissions"
        self.driver_output("\n".join([before, blocked, after, "memory_paths: 12 of 12 cases passed, 34 of 34 checks"]),
                           dict(GRADE_JSON, cases=12, cases_passed=12, checks=34, checks_passed=34))
        done, summary, _ = self.run_gate()
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-2000:])
        lines = summary.splitlines()
        for line in (before, after, blocked.split("\x00")[0].rstrip()):
            self.assertTrue(any(shown.startswith(line) for shown in lines), line)
        self.assertIn("NOTE  I-01 the grade of the driver holds 1 byte(s) that are no printable text: they are left out of "
                      "the lines above (ws_protocol/grade.txt)", lines)
        for name in ("summary.txt", "gate.txt"):
            data = (self.root / "run" / name).read_bytes()
            self.assertNotIn(b"\x00", data, name)
            self.assertTrue(data.isascii(), name)
        self.assertIn("PASS  I-01 integration grade: 12 of 12 cases, 34 of 34 checks", summary)
        record = json.loads((self.root / "run/gate.json").read_text())
        self.assertIn(before, record["lines"])
        self.assertIn(after, record["lines"])
        # A grade of printable lines draws no such note.
        self.driver_output()
        done, summary, _ = self.run_gate()
        self.assertEqual(done.returncode, 0)
        self.assertNotIn("no printable text", summary)

    def test_a_step_that_adds_a_native_file_holds_the_host_builds_and_asks_the_guard_twice(self):
        self.place("i04", NATIVE_STEP)
        done, summary, calls = self.run_gate(step="i04")
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-2000:])
        order = [self.place_of(calls, start) for start in (
            "scripts/demo_guard.py static", "scripts/run_tests.py --suite twin --module tests/unit/test_du_soak.py",
            "scripts/demo_guard.py lock --hold run", "scripts/native_adapter.py build --run-dir",
            "scripts/demo_guard.py built", "tests/integration/du_soak.py --config configs/integration/du_soak.json "
            "--output-dir", "scripts/demo_guard.py lock --release", "scripts/demo_guard.py deployed")]
        self.assertEqual(order, sorted(order))
        self.assertEqual(len(calls), len(order))   # and nothing else: the plan documents were not touched
        for text in ("PASS  I-04 host: free, and held by run while it builds and launches",
                     "PASS  I-04 build: the adapters whose receipts bind the tree (adapter-build.log)",
                     "PASS  S4.7 built adapter", "PASS  S4.7 deployed loop",
                     "Workshop step I-04: BUILD ACCEPTED on this host. The sensor ran beside the scheduled gNB."):
            self.assertIn(text, summary)
        self.assertIn(f"--run-dir {self.root / 'run/adapter-build'}", calls[order[3]])
        # A build that fails launches nothing and gives the host back. A host that is not free builds nothing.
        done, summary, calls = self.run_gate(step="i04", FAKE_BUILD_STATUS="1")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  I-04 build: the adapters whose receipts bind the tree (see adapter-build.log)", summary)
        self.assertIn("SKIP  I-04 driver: a build failed or the host is not free", summary)
        self.assertFalse([call for call in calls if call.startswith(("tests/integration/", "scripts/demo_guard.py built"))])
        self.assertTrue([call for call in calls if call.startswith("scripts/demo_guard.py lock --release")])
        done, summary, calls = self.run_gate(step="i04", FAKE_LOCK_STATUS="1")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  I-04 host: not free", summary)
        self.assertFalse([call for call in calls if call.startswith(("scripts/native_", "tests/integration/"))])
        self.assertFalse([call for call in calls if call.startswith("scripts/demo_guard.py lock --release")])
        done, summary, _ = self.run_gate(step="i04", FAKE_BUILT_STATUS="1")
        self.assertEqual(done.returncode, 1)

    def test_a_quick_check_resolves_the_plan_before_the_launch_and_accepts_nothing(self):
        self.place("i04", NATIVE_STEP)
        done, summary, calls = self.run_gate("--check", step="i04", FAKE_STATIC_RECORD=static_record(True, [HELD]))
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-2000:])
        self.assertTrue(summary.splitlines()[0].startswith("Workshop step I-04 quick check on "))
        for text in ("NOTE  This is no acceptance", "SKIP  I-04 demonstration suite: not run by a quick check",
                     "SKIP  I-04 the guard's check of the builds: not run by a quick check",
                     "PASS  I-04 driver plan: tests/integration/du_soak.py --plan resolved",
                     "SKIP  I-04 the guard's deployment of the demonstration: not run by a quick check",
                     "Workshop step I-04 quick check: passed without a failure. NOT AN ACCEPTANCE: run make accept-i04"):
            self.assertIn(text, summary)
        self.assertNotIn("BUILD ACCEPTED on this host", summary)
        # The plan comes first, on the configuration of the quick check, and the launch reads the same one.
        plan = self.place_of(calls, "tests/integration/du_soak.py --config configs/integration/du_soak_check.json --plan")
        launch = self.place_of(calls, "tests/integration/du_soak.py --config configs/integration/du_soak_check.json "
                                      "--output-dir")
        self.assertLess(plan, launch)
        self.assertFalse([call for call in calls if call.startswith(("scripts/run_tests.py --suite demo",
                                                                     "scripts/demo_guard.py built",
                                                                     "scripts/demo_guard.py deployed"))])
        self.assertEqual(json.loads((self.root / "run/gate.json").read_text())["mode"], "check")
        # A plan that does not resolve launches nothing.
        done, summary, calls = self.run_gate("--check", step="i04", FAKE_PLAN_STATUS="1")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  I-04 driver plan", summary)
        self.assertIn("Workshop step I-04 quick check: FAILED", summary)
        self.assertFalse([call for call in calls if " --output-dir " in call])
        # Without --run-dir the evidence of a quick check is named apart from that of an acceptance.
        plain = subprocess.run(["bash", str(self.root / "scripts/ws_gate.sh"), "--step", "I-01", "--check"],
                               capture_output=True, text=True, env=self.environment, check=False)
        self.assertEqual(plain.returncode, 0, plain.stdout[-2000:] + plain.stderr[-2000:])
        made = [path.name for path in (self.root / "results/runs").iterdir()]
        self.assertEqual(len(made), 1)
        self.assertTrue(made[0].startswith("i01-check-"), made)

    def test_a_summary_is_at_most_80_lines_and_keeps_every_failure(self):
        grade = "\n".join([f"PASS  I-01 case check {number}: a count with its denominator, {number} of 200"
                           for number in range(150)]
                          + ["FAIL  I-01 tables table_ii: blocked: the run is not on this host. It is not made from another "
                             "run", "NOTE  I-01 preflight a note " + "x" * 900,
                             "ws_protocol: 4 of 5 cases passed, 150 of 151 checks"])
        self.driver_output(grade, dict(GRADE_JSON, judgment="fail", hardware_gate="open", cases_passed=4, checks=151,
                                       checks_passed=150, checks_failed=1))
        done, summary, _ = self.run_gate(FAKE_DRIVER_STATUS="1")
        self.assertEqual(done.returncode, 1)
        lines = summary.splitlines()
        self.assertEqual(len(lines), 80)
        self.assertIn("FAIL  I-01 tables table_ii: blocked: the run is not on this host. It is not made from another run",
                      lines)
        self.assertIn("FAIL  I-01 integration grade: 4 of 5 cases, 150 of 151 checks, judgment fail, hardware gate open, "
                      "driver exit status 1 (ws_protocol/grade.json)", lines)
        self.assertTrue(any(line.startswith("NOTE  ") and "more line(s) of this gate did not fit the 80 lines" in line
                            for line in lines))
        self.assertEqual(lines[-1], "Workshop step I-01: NOT ACCEPTED on this host")
        self.assertTrue(all(len(line) <= 600 for line in lines))
        # Every line is still in gate.txt and in gate.json, in full.
        whole = (self.root / "run/gate.txt").read_text().splitlines()
        self.assertEqual(sum(line.startswith("PASS  I-01 case check ") for line in whole), 150)
        self.assertEqual(json.loads((self.root / "run/gate.json").read_text())["counts"]["FAIL"], 2)

    def test_what_cannot_close_a_step_is_refused(self):
        done, summary, _ = self.run_gate(FAKE_UNIT="Ran 42 tests in 1.500s\n\nOK (skipped=2)")
        self.assertEqual(done.returncode, 1)
        self.assertIn("(42 ran, 2 skipped: a unit module of a step skips nothing on the host that accepts it", summary)
        done, summary, _ = self.run_gate(FAKE_UNIT="Ran 0 tests in 0.000s\n\nOK")
        self.assertEqual(done.returncode, 1)
        self.assertIn("(none ran)", summary)
        self.driver_output("ws_protocol: 0 of 5 cases passed, 0 of 0 checks")
        done, summary, _ = self.run_gate()
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  I-01 integration driver produced no graded checks", summary)
        self.driver_output(grade_json=dict(GRADE_JSON, hardware_gate="open: this host answered no GPU"))
        done, summary, _ = self.run_gate()
        self.assertEqual(done.returncode, 1)
        self.assertIn("hardware gate open: this host answered no GPU", summary)
        # Evidence is never overwritten, and a step without a gate file is not built.
        self.driver_output()
        self.run_gate()
        again = subprocess.run(["bash", str(self.root / "scripts/ws_gate.sh"), "--step", "i01", "--run-dir",
                                str(self.root / "run")], capture_output=True, text=True, env=self.environment, check=False)
        self.assertEqual(again.returncode, 2)
        self.assertIn("already exists. Evidence is never overwritten.", again.stderr)
        for arguments, words in ((["--step", "i05"], "the step I-05 has no gate: experiments/infocom_ws/gates/i05.json"),
                                 (["--step", "s5.1"], "name the step with --step i<NN>"), ([], "name the step with"),
                                 (["--step", "i01", "--jobs", "none"], "Usage: bash scripts/ws_gate.sh")):
            refused = subprocess.run(["bash", str(self.root / "scripts/ws_gate.sh"), *arguments], capture_output=True,
                                     text=True, env=self.environment, check=False)
            self.assertEqual(refused.returncode, 2, arguments)
            self.assertIn(words, refused.stderr)
        # A gate file is read before anything is written: a module, a driver or a field that is not there closes nothing.
        for change, words in (({"unit": ["tests/unit/test_absent.py"]}, "the unit module tests/unit/test_absent.py is not in"),
                              ({"index": "I-02"}, "it is no ws-gate/v1 object of the step I-01"),
                              ({"accepts": "GRADED"}, "a step is ACCEPTED or BUILD ACCEPTED"),
                              ({"built": True}, "a step that asks for the checks built or deployed builds or launches"),
                              ({"driver": dict(self.gate["driver"], script="tests/integration/absent.py")},
                               "the script of the driver")):
            path = self.root / "experiments/infocom_ws/gates/i01.json"
            path.write_text(json.dumps(dict(self.gate, **change)))
            refused = subprocess.run(["bash", str(self.root / "scripts/ws_gate.sh"), "--step", "i01", "--run-dir",
                                      str(self.root / "refused")], capture_output=True, text=True, env=self.environment,
                                     check=False)
            self.assertEqual(refused.returncode, 2, change)
            self.assertIn(words, refused.stderr)
            self.assertFalse((self.root / "refused").exists())
        shown = subprocess.run(["bash", str(self.root / "scripts/ws_gate.sh"), "--help"], capture_output=True, text=True,
                               check=False)
        self.assertEqual(shown.returncode, 0)
        self.assertIn("make accept-i<NN>", shown.stdout)
        (self.root / "isac/bin/python").unlink()
        missing = subprocess.run(["bash", str(self.root / "scripts/ws_gate.sh"), "--step", "i01"], capture_output=True,
                                 text=True, check=False)
        self.assertEqual(missing.returncode, 2)
        self.assertIn("Run 'make env' first.", missing.stderr)

    def test_the_gate_file_of_i01_names_files_of_this_tree_and_the_makefile_calls_the_gate(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["index"], gate["selector"], gate["built"], gate["deployed"], gate["build"]),
                         ("I-01", "ws_protocol", False, False, []))
        for name in gate["unit"] + [gate["driver"]["script"], gate["driver"]["config"]]:
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertIn("tests/test_ws_gate.py", gate["unit"])
        self.assertTrue(os.access(SCRIPT, os.X_OK))
        self.assertTrue(SCRIPT.read_bytes().isascii())
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn("accept-i%:\n\tbash scripts/ws_gate.sh --step i$*", makefile)
        self.assertIn("check-i%:\n\tbash scripts/ws_gate.sh --step i$* --check", makefile)
        # The gate with the demonstration suite is a target of its own: the gate of a step never runs the suite.
        self.assertIn("accept-i%-d:\n\tbash scripts/ws_gate.sh --step i$* --demo-check", makefile)
        self.assertNotIn("--demo-check", makefile.split("accept-i%:\n")[1].split("\n")[0])
        if shutil.which("make"):
            for target, wanted in (("accept-i01", "bash scripts/ws_gate.sh --step i01"),
                                   ("check-i07", "bash scripts/ws_gate.sh --step i07 --check"),
                                   ("accept-i05-d", "bash scripts/ws_gate.sh --step i05 --demo-check")):
                said = subprocess.run(["make", "-n", "-C", str(ROOT), target], capture_output=True, text=True, check=False)
                self.assertEqual(said.returncode, 0, said.stderr)
                self.assertIn(wanted, said.stdout)
            for target in ("accept-i01", "accept-i05", "check-i05"):
                said = subprocess.run(["make", "-n", "-C", str(ROOT), target], capture_output=True, text=True, check=False)
                self.assertNotIn("--demo-check", said.stdout, target)
            said = subprocess.run(["make", "-n", "-C", str(ROOT), "accept-i01", "JOBS=8", "DRIVER=--station-preflight x.json"],
                                  capture_output=True, text=True, check=False)
            self.assertIn('--jobs 8 --driver-args "--station-preflight x.json"', said.stdout)


if __name__ == "__main__":
    unittest.main()
