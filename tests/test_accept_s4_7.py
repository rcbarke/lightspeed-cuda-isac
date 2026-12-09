"""Check the Sprint 4.7 gate runner: what it decides before anything is deployed, and what it does with a grade.

No compiler, NumPy or GPU is needed. Where the gate is run to its end, an interpreter stands in
for every command that it runs: the two suites, the two receipts, the driver and the guard. The
readers of the gate, which it runs with the standard library alone, are taken from the script and
run as the gate runs them, by the interpreter of this test.

This module is of the twin suite: it runs with every patch of the study.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/accept_s4_7.sh"
BASELINE = "experiments/demo/baseline.json"
SOURCE = "native/sense_core/host/sense_host.cpp"
PROFILE = "experiments/demo/profile.json"
CAUGHT = {"source": ["static", "built"], "profile": ["static"], "client": ["lock"]}
CURRENT = ("run_tests: the demonstration suite is not run again: it passed on the bytes of this tree on "
           "2026-12-08T10:00:00Z: 971 tests, 0 skipped, 912.4 s (build/demo/suite.json)")
OWED = ("run_tests: the demonstration suite is owed: scripts/run_demo.py has other bytes than at its last pass on this "
        "host (2026-12-07T10:00:00Z)")

# What stands in for isac/bin/python where the gate is run to its end. It reads what it is to do from stand-in.json
# beside it, appends every command to commands.txt, and gives -c and -m pip to the interpreter of this test.
STAND_IN = r'''
import hashlib, json, os, sys
from pathlib import Path

here = Path(__file__).resolve().parent
plan = json.loads((here / "stand-in.json").read_text())
arguments = sys.argv[1:]
with open(here / "commands.txt", "a") as log:
    log.write(" ".join(arguments[:1] if arguments[:1] == ["-c"] else arguments) + "\n")
if arguments[:1] == ["-c"]:
    os.execv(plan["python"], [plan["python"]] + arguments)
if arguments[:2] == ["-m", "pip"]:
    sys.exit(0)


def unittest_said(ran, skipped=0, lines=()):
    for line in lines:
        print(line, file=sys.stderr)
    print("Ran %d tests in 1.000s\n\nOK" % ran + (" (skipped=%d)" % skipped if skipped else ""), file=sys.stderr)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


name = arguments[0]
if name == "scripts/run_tests.py":
    if "--current" in arguments:
        print(plan["receipt"])
        sys.exit(0 if "not run again" in plan["receipt"] else 1)
    if arguments[1:] == ["--suite", "twin"]:
        unittest_said(61, 1)
    else:
        unittest_said(971, plan["suite_skipped"],
                      ["test_%d (unit.test_demo_guard_driver.DriverTests.test_%d) ... ok" % (case, case) for case in (1, 2, 3)]
                      + ["test_other (unit.test_live_gui.TreeTests.test_other) ... ok"])
        write(Path("build/demo/suite.json"), {"schema": "demo-suite-receipt/v1"})
    sys.exit(0)
if name == "tests/unit/test_demo_guard_driver.py":
    unittest_said(5)
    sys.exit(0)
if name == "tests/unit/test_demo_guard.py":
    unittest_said(34, plan["unit_skipped"])
    sys.exit(0)
if name in ("scripts/native_adapter.py", "scripts/native_core.py", "scripts/check_pins.py"):
    print("{}")
    sys.exit(0 if plan["builds"] else 1)
if name == "scripts/run_m1.py":
    print(json.dumps({"daemon": {"alive": False}}))
    sys.exit(0)
if name == "scripts/demo_guard.py":
    print("PASS  S4.7 static frozen: the 10 files that rule G2 freezes have the bytes of the baseline")
    sys.exit(plan["static"])
if name == "tests/integration/demo_guard.py":
    out = Path(arguments[arguments.index("--output-dir") + 1])
    out.mkdir(parents=True)
    held = Path("experiments/demo/baseline.json")
    print("demo_guard: python scripts/run_demo.py --loops 2 --kpi on --gui off --output-dir %s/write/deployment" % out)
    print("run_demo: deployment %s: the operation continuous" % out.name)
    print("PASS  S4.3 prepare build adapter: a line of the runner, which the gate keeps in its log")
    reference = Path("results/runs/s47-reference/demo_guard/write/reference/records")
    if not reference.is_dir():
        reference.mkdir(parents=True)
        (reference / "consumer.json").write_text("{}\n")
        for number in range(3):
            (reference / ("0001-%08d.obs" % number)).write_bytes(b"record %d" % number)
    if held.is_file():
        text = held.read_text()
    else:
        windows = [{"cell": [12, 7], "id": "1/aa/%d" % number, "input_sha256": "%064x" % number, "logit": -7.5 + number}
                   for number in range(plan["windows"])]
        text = json.dumps({"schema": "demo-baseline/v1", "version": 1,
                           "hardware": {"reference": {"directory": str(reference), "files": 4, "run": "s47-reference",
                                                      "sha256": "0" * 64, "windows": windows}}},
                          indent=2, sort_keys=True) + "\n"
        (out / "baseline.json").write_text(text)
    sha256 = hashlib.sha256(text.encode()).hexdigest()
    for file in ("native/sense_core/host/sense_host.cpp", "experiments/demo/profile.json"):
        copy = out / "faults/tree" / file
        copy.parent.mkdir(parents=True)
        copy.write_bytes(Path(file).read_bytes() + (b"// left behind\n" if plan["left_behind"] else b""))
    medians = {"cusense_boundary": 131.5, "first_sample_to_decision": 1764.2, "pusch_service": 177.8}
    lines = ["pass frozen: the files have the bytes of the baseline"]
    write(out / "demo_guard.json", {
        "schema": "demo-guard/v1", "rehearsal": plan["rehearsal"], "graded": False,
        "baseline": {"version": 1, "sha256": sha256, "written_by_this_gate": not held.is_file()},
        "checks": {case: {"passed": case not in plan["failed_checks"], "lines": lines}
                   for case in ("static", "built", "deployed", "again")},
        "faults": [{"fault": fault, "caught_by": by} for fault, by in plan["caught"].items()],
        "reference": {"directory": str(reference), "files": 4, "run": "s47-reference", "sha256": "0" * 64,
                      "visit": "0001/capture_only", "windows": 3},
        "medians_us": {"scenario": "concurrent", "baseline": medians, "deployed": medians,
                       "again": dict(medians, pusch_service=None)},
        "tag": {"name": "demo-baseline-1"}})
    whole = not plan["failed_checks"] and not plan["rehearsal"]
    write(out / "grade.json", {
        "judgment": "pass" if whole else "fail", "cases": 8, "cases_passed": 8 if whole else 5, "checks": 30,
        "checks_passed": 30 if whole else 27, "checks_failed": 0 if whole else 3,
        "hardware_gate": "closed" if whole else "open", "rehearsal": plan["rehearsal"],
        "baseline": {"version": 1, "sha256": sha256, "written_by_this_gate": not held.is_file()}})
    (out / "grade.txt").write_text(
        "PASS  S4.7 lock free: this host is free for a deployment of the guard\n"
        + ("FAIL  S4.7 deployed counts: concurrent: radio.tb.cuda.scheduled is 959 and the baseline holds 960\n"
           if "deployed" in plan["failed_checks"] else
           "PASS  S4.7 deployed counts: the counts that the schedule fixes are those of the baseline\n")
        + "NOTE  S4.7 deployed medians: recorded and not graded\n")
    sys.exit(0 if whole else 1)
sys.exit("the stand-in interpreter was not told what %s does" % name)
'''


def snippet(text, opening, closing):
    """The code that the gate passes on between two marks of the script."""
    first = text.index(opening) + len(opening)
    return text[first:text.index(closing, first)]


def records():
    """The grade and the record of the shape that the driver writes, as a gate on the DGX Spark reads them."""
    medians = {"cusense_boundary": 131.5, "first_sample_to_decision": 1764.2, "pusch_service": 177.8}
    baseline = {"version": 1, "sha256": "ab" * 32, "written_by_this_gate": True}
    grade = {"judgment": "pass", "cases": 8, "cases_passed": 8, "checks": 30, "checks_passed": 30, "checks_failed": 0,
             "hardware_gate": "closed", "rehearsal": False, "baseline": dict(baseline)}
    record = {"schema": "demo-guard/v1", "rehearsal": False, "graded": False, "baseline": dict(baseline),
              "checks": {"static": {"passed": True, "lines": ["pass frozen: a", "pass native: b", "note tag: c"]},
                         "built": {"passed": True, "lines": ["pass check: a", "pass adapter: b"]},
                         "deployed": {"passed": True, "lines": ["pass loops: a", "pass replay: b", "note medians: c"]},
                         "again": {"passed": True, "lines": ["pass loops: a", "pass replay: b"]}},
              "faults": [{"fault": fault, "caught_by": list(by)} for fault, by in CAUGHT.items()],
              "reference": {"directory": "results/runs/s47-spark-001/demo_guard/write/reference/records", "files": 961,
                            "run": "results/runs/s47-spark-001/demo_guard/write", "sha256": "cd" * 32,
                            "visit": "0001/capture_only", "windows": 320},
              "medians_us": {"scenario": "concurrent", "baseline": dict(medians),
                             "deployed": dict(medians, pusch_service=179.1),
                             "again": dict(medians, cusense_boundary=None)},
              "tag": {"name": "demo-baseline-1"}}
    return grade, record


class AcceptS47Tests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve() / "checkout"
        (self.root / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPT, self.root / "scripts/accept_s4_7.sh")

    def run_gate(self, *arguments, tools=False):
        environment = dict(os.environ)
        if tools:
            environment["PATH"] = f"{self.root / 'tools'}{os.pathsep}{environment['PATH']}"
        return subprocess.run(["bash", str(self.root / "scripts/accept_s4_7.sh"), *arguments], capture_output=True,
                              text=True, timeout=300, env=environment)

    def interpreter(self):
        """An interpreter that fails every command: no test runs, no build verifies and no driver writes a grade."""
        (self.root / "isac/bin").mkdir(parents=True)
        (self.root / "isac/bin/python").write_text("#!/bin/sh\nexit 1\n")
        (self.root / "isac/bin/python").chmod(0o755)

    def stand_in(self, **plan):
        """A checkout in which the gate runs to its end: the stand-in interpreter and the two tools of the driver."""
        made = {"python": sys.executable, "receipt": CURRENT, "suite_skipped": 0, "unit_skipped": 0, "builds": True,
                "static": 0, "rehearsal": False, "failed_checks": [], "caught": CAUGHT, "windows": 3,
                "left_behind": False}
        made.update(plan)
        (self.root / "isac/bin").mkdir(parents=True, exist_ok=True)
        (self.root / "isac/stand_in.py").write_text(STAND_IN)
        (self.root / "isac/stand-in.json").write_text(json.dumps(made))
        (self.root / "isac/bin/python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "{self.root}/isac/stand_in.py" "$@"\n')
        (self.root / "isac/bin/python").chmod(0o755)
        (self.root / "tools").mkdir(exist_ok=True)
        for tool in ("nvidia-cuda-mps-control", "nvidia-smi"):
            (self.root / "tools" / tool).write_text("#!/bin/sh\nexit 0\n")
            (self.root / "tools" / tool).chmod(0o755)
        for name, text in ((SOURCE, "// The sensor process.\nint main() { return 0; }\n"),
                           (PROFILE, '{"kpi_stream": {"cadence_hz": 2}}\n')):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)

    def commands(self):
        path = self.root / "isac/commands.txt"
        return path.read_text().splitlines() if path.is_file() else []

    def summary(self, name):
        return (self.root / name / "summary.txt").read_text()

    def test_usage(self):
        done = self.run_gate("--help")
        self.assertEqual(done.returncode, 0)
        for word in ("--run-dir", "--core-build", "make accept-s4.5", "./build-demo.sh --check", "make adapter-build-o3",
                     "make core-build", "make env-full", "make core-env", "nvidia-cuda-mps-control and nvidia-smi",
                     "./stop-demo.sh", "./start-demo.sh", "make test-demo PYTHON=isac/bin/python",
                     "build/demo/suite.json", "experiments/demo/baseline.json", "about five minutes"):
            self.assertIn(word, done.stdout)
        for arguments in (("--unknown",), ("--run-dir",), ("--core-build",), ("--loops", "4"), ("--rehearsal",)):
            done = self.run_gate(*arguments)
            self.assertEqual(done.returncode, 2, arguments)
            self.assertIn("Usage:", done.stderr)

    def test_without_the_environment_nothing_runs_and_evidence_is_never_overwritten(self):
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 2)
        self.assertIn("Run 'make env' first", done.stderr)
        self.assertFalse((self.root / "run").exists())
        self.interpreter()
        (self.root / "run").mkdir()
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 2)
        self.assertIn("Evidence is never overwritten", done.stderr)

    def test_a_host_without_suites_and_builds_is_not_accepted_and_nothing_is_deployed_or_recorded(self):
        self.interpreter()
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 1)
        said = self.summary("run")
        for line in ("source export without Git metadata",
                     "FAIL  twin suite: python scripts/run_tests.py --suite twin (0 ran; see twin-suite.log)",
                     "NOTE  S4.7 the demonstration suite runs now, about 15 minutes:",
                     "FAIL  demonstration suite: python scripts/run_tests.py --suite demo (0 ran; see demo-suite.log)",
                     "FAIL  S4.7 driver on stand-in controls, run directly: python tests/unit/test_demo_guard_driver.py "
                     "(0 ran; see demo-guard-driver.log)",
                     "FAIL  S4.7 adapter: build/ocudu-adapter-o3 does not verify against its receipt and the tree. Build "
                     "it as Sprint 4.1 did: make adapter-build-o3",
                     "does not verify against its receipt and the tree. Build it as Sprint 3.6 did: make core-build",
                     "SKIP  S4.7 integration driver, record and third reader: no adapter, no core or no MPS control "
                     "interface",
                     "FAIL  S4.7 sources at the locked revisions after the runs (sources-after.txt)"):
            self.assertIn(line, said)
        self.assertTrue(said.rstrip().endswith("Sprint 4.7: NOT ACCEPTED on this host"))
        self.assertNotIn("Sprint 4.7: ACCEPTED", said)
        self.assertNotIn("Next, by hand", said)
        self.assertFalse((self.root / "run/demo_guard").exists())
        self.assertFalse((self.root / BASELINE).exists())

    def test_an_accepted_gate_puts_the_record_into_the_tree_and_a_later_one_finds_it_in_force(self):
        self.stand_in()
        done = self.run_gate("--run-dir", str(self.root / "first"), tools=True)
        said = self.summary("first")
        self.assertEqual(done.returncode, 0, said + done.stderr)
        # What a person sees while the driver runs is what is deployed: the other lines are in the log of the driver.
        self.assertIn("demo_guard: python scripts/run_demo.py --loops 2 --kpi on --gui off", done.stdout)
        self.assertIn("run_demo: deployment demo_guard: the operation continuous", done.stdout)
        self.assertNotIn("S4.3 prepare build adapter", done.stdout)
        self.assertIn("S4.3 prepare build adapter", (self.root / "first/demo-guard.log").read_text())
        candidate = (self.root / "first/demo_guard/baseline.json").read_bytes()
        sha256 = hashlib.sha256(candidate).hexdigest()
        for line in ("PASS  twin suite: python scripts/run_tests.py --suite twin (61 ran, 1 skipped)",
                     # The receipt shows a pass without a skip on these bytes: the suite is not run a second time.
                     "PASS  demonstration suite: not run again: it passed on the bytes of this tree on "
                     "2026-12-08T10:00:00Z: 971 tests, 0 skipped, 912.4 s (build/demo/suite.json)",
                     "PASS  S4.7 driver on stand-in controls, run directly: python tests/unit/test_demo_guard_driver.py "
                     "(5 ran, 0 skipped)",
                     "PASS  S4.7 adapter: build/ocudu-adapter-o3 verifies against its receipt and the tree as it was "
                     "built; nothing was built (adapter-receipt.json)",
                     "verifies against its receipt and the tree as it was built; nothing was built (isac-core.json)",
                     "The guard on the tree it guards, with configs/integration/demo_guard.json: three deployments of two "
                     "loops",
                     "PASS  S4.7 lock free: this host is free for a deployment of the guard",
                     "PASS  S4.7 deployed counts: the counts that the schedule fixes are those of the baseline",
                     "NOTE  S4.7 deployed medians: recorded and not graded",
                     "PASS  S4.7 integration grade: 8 of 8 cases, 30 of 30 checks, judgment pass, hardware gate closed, "
                     f"baseline version 1 {sha256[:16]} (demo_guard/grade.json)",
                     f"PASS  S4.7 record: demo_guard.json holds the baseline, version 1, {sha256[:16]}, written by this "
                     "gate; the lines of static, built and deployed on the unchanged tree and of deployed once more, 4 "
                     "lines, all passed; the three seeded faults, each caught by the check that the card names",
                     "medians of concurrent in us, recorded and not graded, baseline / deployed / again: PUSCH service "
                     "177.8 / 177.8 / none, cuSense boundary 131.5 / 131.5 / 131.5, first sample to decision 1764.2 / "
                     "1764.2 / 1764.2; the tree takes the tag demo-baseline-1 once the record is committed",
                     "PASS  S4.7 a third reader, with sha256sum, grep, find, wc and cmp: the baseline in force has the "
                     f"hash {sha256[:16]}, which demo_guard.json names; it holds 3 reference windows with the digest of "
                     "their input, as the record says; the reference records lie under "
                     "results/runs/s47-reference/demo_guard/write/reference/records, 4 files, 3 of them records of the "
                     "ring; and the two files that held a seeded fault are, in the copy, the bytes of the tree again",
                     "PASS  S4.7 sources at the locked revisions after the runs (sources-after.txt)",
                     f"PASS  S4.7 baseline in the tree: {BASELINE} is the record of this gate, version 1, {sha256[:16]}",
                     "PASS  S4.7 unit gate, run directly on the baseline in the tree: python tests/unit/test_demo_guard.py "
                     "(34 ran, 0 skipped)",
                     "PASS  S4.7 static, as every later gate runs it first: python scripts/demo_guard.py static "
                     "(static.txt)",
                     "Sprint 4.7: ACCEPTED on this DGX Spark. The demonstration that Sprints 0 to 4.5 and 5.2 accepted is "
                     f"defined by one record, {BASELINE} (demo-baseline/v1)",
                     "Next, by hand: commit the record with the acceptance of this sprint, and tag its tree",
                     f"    git add {BASELINE} && git commit -m \"Record the baseline of the accepted demonstration "
                     "(Sprint 4.7)\"",
                     "    git tag -a demo-baseline-1 -m \"Baseline 1 of the accepted demonstration\"",
                     "From here on every gate of the study runs 'python scripts/demo_guard.py static' first, 'built' "
                     "after its builds and 'deployed' last. Next: stage T1, S5.1."):
            self.assertIn(line, said)
        self.assertNotIn("FAIL  ", said)
        self.assertNotIn("SKIP  ", said)
        # The record in the tree is the candidate of the gate, byte for byte.
        self.assertEqual((self.root / BASELINE).read_bytes(), candidate)
        ran = self.commands()
        self.assertEqual([line for line in ran if line.startswith("scripts/run_tests.py")],
                         ["scripts/run_tests.py --suite twin", "scripts/run_tests.py --suite demo --current --complete"])
        self.assertIn("tests/integration/demo_guard.py --config configs/integration/demo_guard.json --core-build "
                      f"{self.root}/build/sense-core --output-dir {self.root}/first/demo_guard", ran)
        self.assertIn(f"scripts/demo_guard.py static --record {self.root}/first/static.json", ran)
        # The unit gate and the check static read the record in the tree: they run behind it, and last.
        self.assertEqual(ran[-2:], ["tests/unit/test_demo_guard.py -v",
                                    f"scripts/demo_guard.py static --record {self.root}/first/static.json"])
        # ---- A later gate: the tree holds a baseline. It is in force, and nothing is written into the tree.
        self.stand_in(receipt=OWED)
        done = self.run_gate("--run-dir", str(self.root / "second"), tools=True)
        said = self.summary("second")
        self.assertEqual(done.returncode, 0, said + done.stderr)
        for line in (f"NOTE  S4.7 the tree holds a baseline, {BASELINE}, {sha256[:16]}: it is in force, the gate writes "
                     "none and checks the tree against it",
                     # The suite is owed on these bytes: it runs in the gate, and the rehearsal of the driver with it.
                     "NOTE  S4.7 the demonstration suite runs now, about 15 minutes: scripts/run_demo.py has other bytes "
                     "than at its last pass on this host (2026-12-07T10:00:00Z)",
                     "PASS  demonstration suite: python scripts/run_tests.py --suite demo (971 ran, 0 skipped)",
                     "PASS  S4.7 driver on stand-in controls: its 3 cases ran with the demonstration suite, none skipped "
                     "(demo-suite.log)",
                     f"PASS  S4.7 record: demo_guard.json holds the baseline, version 1, {sha256[:16]}, in force before "
                     "this gate",
                     f"the baseline in force has the hash {sha256[:16]}, which demo_guard.json names",
                     "Sprint 4.7: ACCEPTED on this DGX Spark."):
            self.assertIn(line, said)
        for line in ("FAIL  ", "S4.7 baseline in the tree", "Next, by hand", "git tag -a", "run directly: python "
                     "tests/unit/test_demo_guard_driver.py"):
            self.assertNotIn(line, said)
        self.assertEqual((self.root / BASELINE).read_bytes(), candidate)
        self.assertFalse((self.root / "second/demo_guard/baseline.json").exists())

    def test_a_gate_that_is_not_accepted_leaves_no_record_in_the_tree(self):
        cases = (
            # The unchanged tree did not pass a check: the guard has no control.
            ({"failed_checks": ["deployed"]},
             ("FAIL  S4.7 deployed counts: concurrent: radio.tb.cuda.scheduled is 959 and the baseline holds 960",
              "FAIL  S4.7 integration grade: 5 of 8 cases, 27 of 30 checks, judgment fail, hardware gate open, baseline "
              "version 1",
              "FAIL  S4.7 record: demo_guard.json is missing or that of a rehearsal, a check of the unchanged tree did "
              "not pass, or a seeded fault was not caught by the check that the card names (see record-read.log)",
              "the check deployed did not pass on the unchanged tree, or left no line")),
            # A seeded fault that only one of its two checks caught.
            ({"caught": dict(CAUGHT, source=["static"])},
             ("the seeded fault source was caught by ['static'], and the card names static and built",)),
            # A rehearsal closes nothing, whatever it graded.
            ({"rehearsal": True},
             ("FAIL  S4.7 integration grade: 5 of 8 cases, 27 of 30 checks, judgment fail, hardware gate open",
              "the record is that of a rehearsal, or it says that something was graded")),
            # A fault that was left in the copy of the tree.
            ({"left_behind": True},
             ("FAIL  S4.7 a third reader: the hash of the baseline is named 1 time(s) by demo_guard.json, it holds 3 "
              "reference windows where the record says 3",
              "or a file that held a seeded fault was not reverted in the copy")),
            # The record says another number of reference windows than the baseline holds.
            ({"windows": 2}, ("it holds 2 reference windows where the record says 3",)),
            # The demonstration suite skipped a test: a gate needs every test to run.
            ({"receipt": OWED, "suite_skipped": 4},
             ("FAIL  demonstration suite: python scripts/run_tests.py --suite demo (971 ran, 4 skipped: the gate needs "
              "cmake, a C++17 compiler, NumPy and PyTorch in isac, 'make env-full', and pybind11, 'make core-env'; see "
              "demo-suite.log)",
              # Its rehearsal of the driver is then not taken from its log: it runs directly.
              "PASS  S4.7 driver on stand-in controls, run directly: python tests/unit/test_demo_guard_driver.py (5 ran, "
              "0 skipped)")),
            # A build that does not verify: nothing is deployed.
            ({"builds": False},
             ("FAIL  S4.7 adapter: build/ocudu-adapter-o3 does not verify against its receipt and the tree",
              "SKIP  S4.7 integration driver, record and third reader: no adapter, no core or no MPS control interface")))
        for number, (plan, lines) in enumerate(cases):
            with self.subTest(plan=plan):
                self.stand_in(**plan)
                done = self.run_gate("--run-dir", str(self.root / f"run-{number}"), tools=True)
                said = self.summary(f"run-{number}")
                self.assertEqual(done.returncode, 1, said)
                for line in lines:
                    self.assertIn(line, said)
                self.assertTrue(said.rstrip().endswith("Sprint 4.7: NOT ACCEPTED on this host"))
                self.assertNotIn("Sprint 4.7: ACCEPTED", said)
                self.assertNotIn("S4.7 baseline in the tree", said)
                self.assertNotIn("Next, by hand", said)
                self.assertFalse((self.root / BASELINE).exists())
        # ---- A record that does not hold for the tree it was written at is taken out of the tree again.
        for number, plan in enumerate(({"static": 1}, {"unit_skipped": 1})):
            with self.subTest(plan=plan):
                self.stand_in(**plan)
                done = self.run_gate("--run-dir", str(self.root / f"last-{number}"), tools=True)
                said = self.summary(f"last-{number}")
                self.assertEqual(done.returncode, 1, said)
                self.assertIn(f"PASS  S4.7 baseline in the tree: {BASELINE} is the record of this gate", said)
                self.assertIn("FAIL  S4.7 static, as every later gate runs it first" if "static" in plan else
                              "FAIL  S4.7 unit gate, run directly on the baseline in the tree: python "
                              "tests/unit/test_demo_guard.py (34 ran, 1 skipped", said)
                self.assertIn(f"NOTE  S4.7 {BASELINE} was removed again: the checks on it did not pass", said)
                self.assertTrue(said.rstrip().endswith("Sprint 4.7: NOT ACCEPTED on this host"))
                self.assertFalse((self.root / BASELINE).exists())

    @unittest.skipIf(shutil.which("git") is None, "this host has no git")
    def test_the_gate_asks_for_a_committed_tree_and_writes_no_tracked_file(self):
        self.stand_in()

        def git(*arguments):
            done = subprocess.run(["git", "-c", "user.name=A Person", "-c", "user.email=person@example.org", *arguments],
                                  cwd=self.root, capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            return done.stdout

        (self.root / ".gitignore").write_text("/isac/\n/build/\n/results/\n/tools/\n/first/\n/second/\n/third/\n")
        git("init", "-q")
        git("add", "-A")
        git("commit", "-q", "-m", "the tree")
        done = self.run_gate("--run-dir", str(self.root / "first"), tools=True)
        said = self.summary("first")
        self.assertEqual(done.returncode, 0, said)
        self.assertIn("commit " + git("rev-parse", "HEAD").strip(), said)
        self.assertIn("PASS  committed tree", said)
        self.assertIn("PASS  S4.7 no tracked file was written: git status says after the three deployments and the seeded "
                      "faults what it said before them (git-status.txt, git-status-after.txt)", said)
        # The one file that the gate leaves in the tree is the record, behind its acceptance, for a person to commit.
        self.assertEqual(git("status", "--short").strip(), f"?? {BASELINE}")
        # Until it is committed the tree is not a committed tree: a gate that runs again says what to do.
        done = self.run_gate("--run-dir", str(self.root / "second"), tools=True)
        said = self.summary("second")
        self.assertEqual(done.returncode, 1, said)
        self.assertIn("FAIL  committed tree (uncommitted changes are listed in git-status.txt). A baseline that an earlier "
                      "run of this gate left in the tree is committed before the gate runs again: it is then the one in "
                      "force", said)
        self.assertEqual((self.root / "second/git-status.txt").read_text().strip(), f"?? {BASELINE}")
        git("add", BASELINE)
        git("commit", "-q", "-m", "Record the baseline of the accepted demonstration (Sprint 4.7)")
        done = self.run_gate("--run-dir", str(self.root / "third"), tools=True)
        said = self.summary("third")
        self.assertEqual(done.returncode, 0, said)
        self.assertIn("PASS  committed tree", said)
        self.assertIn("it is in force, the gate writes none and checks the tree against it", said)
        self.assertEqual(git("status", "--short").strip(), "")

    def test_the_gate_runs_what_the_plan_names(self):
        text = SCRIPT.read_text(encoding="ascii")
        for needed in ('env PYTHONPATH=src "$python" scripts/run_tests.py --suite twin',
                       'env PYTHONPATH=src "$python" scripts/run_tests.py --suite demo --current --complete',
                       'env PYTHONPATH=src "$python" scripts/run_tests.py --suite demo; then',
                       '"$python" tests/unit/test_demo_guard_driver.py -v', '"$python" tests/unit/test_demo_guard.py -v',
                       '"$python" tests/integration/demo_guard.py --config configs/integration/demo_guard.json '
                       '--core-build "$core_dir"', '--output-dir "$out" 2>&1', 'out="$run_dir/demo_guard"',
                       "scripts/native_adapter.py verify --o3", "scripts/native_core.py verify --build-dir",
                       "scripts/run_m1.py mps status", "scripts/check_pins.py --worktrees",
                       '"$python" scripts/demo_guard.py static --record "$run_dir/static.json"',
                       'baseline="experiments/demo/baseline.json"',
                       '(set -o noclobber; cat -- "$out/baseline.json" > "$baseline") 2> /dev/null',
                       'sha256sum "$in_force"', "grade.json", "demo_guard.json", "git-status-after.txt"):
            self.assertIn(needed, text)
        # This sprint changes no native source: the gate verifies the builds and builds nothing. It has no
        # rehearsal mode, starts no daemon, and runs the suites by their runner and never by discovery.
        for refused in ("native_adapter.py build", "native_core.py build", "native_ocudu.py", "make_episodes",
                        "--rehearsal", "mps start", "unittest discover", "git add -A", "git push", "--author", "--signoff",
                        "demo_guard.py write", "demo_guard.py amend"):
            self.assertNotIn(refused, text)
        # The gate commits nothing and tags nothing: it says what a person does, in lines of its summary.
        for line in text.splitlines():
            if "git commit" in line or "git tag" in line or "git add" in line:
                self.assertTrue(line.startswith('    note "    git ') or line.lstrip().startswith(("#", 'note "Next')), line)
        # A rehearsal cannot close the gate, and neither can a grade without a baseline in force.
        self.assertIn('and grade["checks_failed"] == 0 and grade["hardware_gate"] == "closed" and grade["rehearsal"] is '
                      'False \\\n    and grade["baseline"] is not None', text)
        self.assertIn('if record["rehearsal"] is not False or record["graded"] is not False:', text)
        self.assertIn('wanted = {"source": ["static", "built"], "profile": ["static"], "client": ["lock"]}', text)
        self.assertIn("if (( failed || ! grade_ok || ! record_ok )); then", text)
        # The driver runs only behind the builds and the control interface of MPS, and the record goes into the tree
        # only behind every line of the gate, where the tree holds none.
        self.assertIn("if (( adapter_ok && core_ok && mps_ok )); then", text)
        self.assertIn("if (( ! failed && grade_ok && record_ok && ! held )); then", text)
        self.assertIn("| tee \"$run_dir/demo-guard.log\" | grep --line-buffered -E '^(demo_guard: python|run_demo: "
                      "deployment )'", text)
        self.assertIn("status=${PIPESTATUS[0]}", text)
        # The verdict says what is graded and what is not, and names what follows.
        self.assertIn("\"graded is function: the tree deploys what was accepted, and the same input gives the same logit. "
                      "No latency is\" \\\n", text)
        self.assertIn("graded: the medians are recorded beside those of the record.\"", text)
        self.assertIn("Next: stage T1, S5.1.\"", text)
        make = (ROOT / "Makefile").read_text(encoding="ascii")
        self.assertIn("accept-s4.7:\n\tbash scripts/accept_s4_7.sh\n", make)
        config = json.loads((ROOT / "configs/integration/demo_guard.json").read_text(encoding="ascii"))
        self.assertEqual((config["schema"], config["selector"], config["baseline"], config["loops"], config["expect"]),
                         ("integration-config/demo_guard/v1", "demo_guard", BASELINE, 2,
                          {"scenarios": 8, "min_reference_windows": 150}))
        self.assertEqual(config["faults"]["source"]["file"], SOURCE)

    def test_the_grade_closes_the_gate_only_on_the_hardware_with_a_baseline_in_force(self):
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "counts=$(\"$python\" -c '", "' \"$out/grade.json\"")
        self.assertNotIn("'", code)
        grade, _ = records()
        path = self.root / "grade.json"

        def read(**changes):
            path.write_text(json.dumps(dict(grade, **changes)), encoding="ascii")
            return subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=60)

        done = read()
        self.assertEqual((done.returncode, done.stdout.strip()),
                         (0, "8 of 8 cases, 30 of 30 checks, judgment pass, hardware gate closed, baseline version 1 "
                             "abababababababab"))
        for changes in ({"hardware_gate": "open: a rehearsal runs no receiver, no kernel on a device and no MPS daemon",
                         "rehearsal": True}, {"rehearsal": True}, {"hardware_gate": "open"},
                        {"checks_failed": 1, "judgment": "fail"}, {"judgment": "fail"}, {"cases_passed": 7},
                        {"cases": 7, "cases_passed": 7}, {"baseline": None}):
            done = read(**changes)
            self.assertEqual(done.returncode, 1, changes)
            self.assertNotIn("Traceback", done.stderr)
        # A grade that names no baseline still prints its counts: the line of the gate says what was graded.
        self.assertIn("baseline version None", read(baseline=None).stdout)

    def test_the_record_is_read_with_the_check_that_caught_each_fault(self):
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "record=$(\"$python\" -c '", "' \"$out\" \\\n        2>")
        self.assertNotIn("'", code)

        def read(record):
            where = Path(tempfile.mkdtemp(dir=self.root))
            if record is not None:
                (where / "demo_guard.json").write_text(json.dumps(record), encoding="ascii")
            return subprocess.run([sys.executable, "-c", code, str(where)], capture_output=True, text=True, timeout=60)

        done = read(records()[1])
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(done.stdout.strip(),
                         "demo_guard.json holds the baseline, version 1, abababababababab, written by this gate; the lines "
                         "of static, built and deployed on the unchanged tree and of deployed once more, 10 lines, all "
                         "passed; the three seeded faults, each caught by the check that the card names: a changed "
                         "comment of a native source by static and built, another cadence in the profile by static, a "
                         "second CUDA process by lock; the reference of 961 files and 320 windows of 0001/capture_only; "
                         "medians of concurrent in us, recorded and not graded, baseline / deployed / again: PUSCH "
                         "service 177.8 / 179.1 / 177.8, cuSense boundary 131.5 / 131.5 / none, first sample to decision "
                         "1764.2 / 1764.2 / 1764.2; the tree takes the tag demo-baseline-1 once the record is committed")
        # A baseline that was in force before the gate is said to be.
        held = copy.deepcopy(records()[1])
        held["baseline"]["written_by_this_gate"] = False
        self.assertIn("version 1, abababababababab, in force before this gate;", read(held).stdout)

        def broken(change, message):
            record = copy.deepcopy(records()[1])
            change(record)
            done = read(record)
            self.assertEqual((done.returncode, done.stdout), (1, ""), message)
            self.assertIn(message, done.stderr)
            self.assertNotIn("Traceback", done.stderr)

        broken(lambda record: record.update(rehearsal=True), "the record is that of a rehearsal")
        broken(lambda record: record.update(graded=True), "or it says that something was graded")
        for name in ("static", "built", "deployed", "again"):
            broken(lambda record, name=name: record["checks"][name].update(passed=False),
                   f"the check {name} did not pass on the unchanged tree, or left no line")
            broken(lambda record, name=name: record["checks"][name].update(lines=[]),
                   f"the check {name} did not pass on the unchanged tree, or left no line")
            broken(lambda record, name=name: record["checks"].pop(name),
                   f"the check {name} did not pass on the unchanged tree, or left no line")
        # Each fault with the check that the card names for it, and no other.
        broken(lambda record: record["faults"][0].update(caught_by=["static"]),
               "the seeded fault source was caught by ['static'], and the card names static and built")
        broken(lambda record: record["faults"][0].update(caught_by=[]),
               "the seeded fault source was caught by [], and the card names static and built")
        broken(lambda record: record["faults"][1].update(caught_by=["built"]),
               "the seeded fault profile was caught by ['built'], and the card names static")
        broken(lambda record: record["faults"].pop(),
               "the seeded fault client was caught by None, and the card names lock")
        # A driver that failed a case before its last one wrote no record: the gate says so, in one sentence.
        done = read(None)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("demo_guard.json was not written. The driver writes it in its last case, records, which runs only "
                      "behind the control of the unchanged tree", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_a_third_reader_finds_the_record_the_reference_and_the_copy_with_other_tools(self):
        # What the gate runs with sha256sum, grep, find, wc and cmp, taken from the script and run as the gate runs it.
        text = SCRIPT.read_text(encoding="ascii")
        block = textwrap.dedent(snippet(text, "    # wc and cmp, on the record in force, on the reference and on the copy "
                                              "that held the faults.\n",
                                        "\n    # No tracked file is written by this gate"))
        self.assertTrue(block.startswith('in_force="$out/baseline.json"\n'), block[:80])
        sys.path.insert(0, str(ROOT / "src"))
        from ocudu_cuda_isac.evaluation import baseline as bl
        out, reference = self.root / "run/demo_guard", self.root / "results/runs/s47-spark-001/reference/records"
        for name, data in ((SOURCE, b"int main() { return 0; }\n"), (PROFILE, b'{"cadence_hz": 2}\n')):
            for where in (self.root, out / "faults/tree"):
                (where / name).parent.mkdir(parents=True, exist_ok=True)
                (where / name).write_bytes(data)
        reference.mkdir(parents=True)
        (reference / "consumer.json").write_text("{}\n")
        for number in range(5):
            (reference / f"0001-{number:08d}.obs").write_bytes(b"record")
        windows = [{"cell": [12, 7], "id": f"1/aa/{number}", "input_sha256": f"{number:064x}", "logit": -7.5}
                   for number in range(4)]
        hardware = {"reference": {"directory": reference.relative_to(self.root).as_posix(), "files": 6,
                                  "run": "results/runs/s47-spark-001", "scenario": "capture_only", "sha256": "cd" * 32,
                                  "visit": "0001/capture_only", "windows": windows},
                    # A launch specification names directories too: the reader takes the one of the reference.
                    "launch": {"concurrent": {"spec": {"directory": "@visit"}}}}
        static = {"frozen": {}, "native": {"files": {}, "wirable": {}}, "suite": {"files": {}, "modules": {}, "cases": 0},
                  "shared": {}, "recipes": {"targets": {}, "variables": {}, "names": []}, "schemas": {},
                  "launch": {"order": [], "scenarios": {}}}
        record = bl.new_record(static, hardware, "the accepted tree", {"utc": "2026-12-08T10:00:00Z", "host": "spark"})
        # Both files as the guard and the driver write them: the reader depends on how they are laid out.
        sha256 = bl.write_record(out / "baseline.json", record)
        (out / "demo_guard.json").write_text(json.dumps({
            "baseline": {"sha256": sha256, "version": 1},
            "reference": {"directory": hardware["reference"]["directory"], "files": 6, "visit": "0001/capture_only",
                          "windows": 4}}, indent=2, sort_keys=True) + "\n", encoding="ascii")

        def read(held=0):
            script = ("set -uo pipefail\npass() { echo \"PASS  $*\"; }\nfail() { echo \"FAIL  $*\"; }\ndetail() { :; }\n"
                      f"run_dir={self.root / 'run'}\nout={out}\nbaseline={BASELINE}\nheld={held}\n" + block + "\n")
            done = subprocess.run(["bash", "-c", script], cwd=self.root, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.stderr, "")
            return done.stdout.strip()

        passed = ("PASS  S4.7 a third reader, with sha256sum, grep, find, wc and cmp: the baseline in force has the hash "
                  f"{sha256[:16]}, which demo_guard.json names; it holds 4 reference windows with the digest of their "
                  "input, as the record says; the reference records lie under "
                  "results/runs/s47-spark-001/reference/records, 6 files, 5 of them records of the ring; and the two "
                  "files that held a seeded fault are, in the copy, the bytes of the tree again")
        self.assertEqual(read(), passed)
        # Where the tree holds the baseline, that file is the one in force and the one that is read.
        (self.root / BASELINE).write_bytes((out / "baseline.json").read_bytes())
        (out / "baseline.json").unlink()
        self.assertEqual(read(held=1), passed)
        # A fault that is still in the copy, a reference that is gone and a record of another baseline all fail.
        (out / "faults/tree" / SOURCE).write_bytes(b"int main() { return 0; }\n// A changed comment.\n")
        self.assertIn("or a file that held a seeded fault was not reverted in the copy", read(held=1))
        (out / "faults/tree" / SOURCE).write_bytes(b"int main() { return 0; }\n")
        shutil.rmtree(reference)
        self.assertIn("the reference holds 0 files under 'results/runs/s47-spark-001/reference/records'", read(held=1))
        reference.mkdir()
        (reference / "0001-00000000.obs").write_bytes(b"record")
        self.assertEqual(read(held=1), passed.replace("6 files, 5 of them", "1 files, 1 of them"))
        (self.root / BASELINE).write_text((self.root / BASELINE).read_text() + "\n")
        self.assertIn("FAIL  S4.7 a third reader: the hash of the baseline is named 0 time(s) by demo_guard.json",
                      read(held=1))
        (self.root / BASELINE).unlink()
        self.assertEqual(read(held=1), "FAIL  S4.7 a third reader: the driver left no baseline in force or no "
                                       "demo_guard.json")


if __name__ == "__main__":
    unittest.main()
