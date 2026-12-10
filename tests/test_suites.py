"""Check the two unit suites of the checkout and the runner that tells them apart, scripts/run_tests.py.

Since Sprint 4.7 the test modules under tests/ are of two suites. tests/suites.json lists the
modules of the demonstration suite, which rule G9 of the plan of the study freezes, and every
other module is of the twin suite, which runs with every patch. Three things can go wrong and
are checked here: a module runs in no suite or in both, a run of one suite imports or runs a
module of the other, and a pass of the demonstration suite is taken for one on other bytes than
it ran on. The runner is exercised on a scratch checkout with four small modules, so that this
module, which is of the twin suite, starts no suite of this checkout. No compiler, NumPy or GPU
is needed.

Since 2026-12-10 a fourth thing is checked: a test of the demonstration suite that a later tree
outgrew is deferred in tests/suites.json and not edited. The runner leaves it out of a run and
names it, as no skip and no failure, and refuses the entry once the baseline it was deferred
under is no longer the one in force, so that the amendment brings the test back.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.evaluation import baseline as bl  # noqa: E402

RUNNER = "scripts/run_tests.py"
COPIED = (RUNNER, "src/ocudu_cuda_isac/__init__.py", "src/ocudu_cuda_isac/evaluation/__init__.py",
          "src/ocudu_cuda_isac/evaluation/baseline.py")
PASSES = "import unittest\n\n\nclass {name}(unittest.TestCase):\n    def test_first(self):\n        self.assertTrue(True)\n\n" \
         "    def test_second(self):\n        self.assertTrue(True)\n"
MODULES = {
    "tests/test_radio.py": PASSES.format(name="Radio"),
    "tests/unit/__init__.py": "",
    "tests/unit/test_sensor.py": "import sys\nfrom pathlib import Path\nimport unittest\n\n"
                                 "sys.path.insert(0, str(Path(__file__).resolve().parent))\nimport sensor_double  # noqa: E402\n\n\n"
                                 "class Sensor(unittest.TestCase):\n    def test_double(self):\n"
                                 "        self.assertEqual(sensor_double.VALUE, 3)\n\n"
                                 "    def test_name(self):\n        self.assertEqual(__name__, 'unit.test_sensor')\n",
    "tests/unit/sensor_double.py": "VALUE = 3\n",
    "tests/test_study.py": PASSES.format(name="Study"),
    "tests/unit/test_ledger.py": "import os\nimport unittest\n\n\nclass Ledger(unittest.TestCase):\n    def test_path(self):\n"
                                 "        self.assertEqual(os.environ['PYTHONPATH'].split(os.pathsep)[0], 'src')\n",
    "tests/suites.json": json.dumps({"schema": bl.SUITES_SCHEMA,
                                     "demonstration": ["tests/test_radio.py", "tests/unit/test_sensor.py"]}) + "\n",
}


class SuiteListTests(unittest.TestCase):
    def test_every_test_module_is_of_one_suite_and_the_list_names_no_other_file(self):
        suites = bl.load_suites(ROOT)
        listed, found = suites["demonstration"], bl.test_modules(ROOT)
        self.assertEqual(listed, sorted(set(listed)))
        self.assertEqual(sorted(set(listed) - set(found)), [])
        split = bl.suites_of(ROOT)
        self.assertEqual(sorted(split["demo"] + split["twin"]), sorted(found))
        self.assertEqual(set(split["demo"]) & set(split["twin"]), set())
        # Discovery finds a module at the top of tests/ and in its packages, as unittest does, and nowhere else.
        self.assertEqual(sorted(found),
                         sorted(path.relative_to(ROOT).as_posix() for folder in ("tests", "tests/unit", "tests/audit")
                                for path in (ROOT / folder).glob("test*.py")))
        self.assertFalse(any(name.startswith(("tests/integration/", "tests/hardware/")) for name in found))
        # The demonstration suite is what Sprints 0 to 4.5 and 5.2 left, with the rehearsal of its guard: the gate
        # runner test of every accepted sprint, and the unit gate and the driver rehearsal of every selector.
        for name in ("tests/test_accept_s0.py", "tests/test_accept_s4_5.py", "tests/test_accept_s5_2.py",
                     "tests/test_demo_scripts.py", "tests/unit/test_live_gui.py", "tests/unit/test_live_gui_driver.py",
                     "tests/audit/test_native_baseline.py", "tests/unit/test_demo_guard_driver.py"):
            self.assertIn(name, split["demo"])
        # What runs with every patch: this module, the plan, and the gates of the guard without hardware.
        for name in ("tests/test_suites.py", "tests/test_plan_documents.py", "tests/unit/test_demo_guard.py",
                     "tests/test_accept_s4_7.py"):
            self.assertIn(name, split["twin"])
        self.assertEqual((suites["schema"], suites["decided"]), ("test-suites/v1", "2026-12-08"))

    def test_a_test_that_this_tree_defers_is_of_the_demonstration_suite_under_the_baseline_in_force(self):
        suites, split = bl.load_suites(ROOT), bl.suites_of(ROOT)
        listed = suites.get("deferred", [])
        # The runner reads the list as every run of the demonstration suite does. It refuses an entry that names no
        # test function of a frozen module, and one under another version of the baseline than the one in force: the
        # check that fails here, on any host, once an amendment has left a deferred test behind.
        done = subprocess.run([sys.executable, str(ROOT / RUNNER), "--list"], capture_output=True, text=True, timeout=120,
                              env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"})
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual("run_tests: deferred until the baseline is amended" in done.stdout, bool(listed))
        for entry in listed:
            self.assertIn(f"        {entry['test']} (version {entry['baseline']} of the baseline, {entry['decided']})\n",
                          done.stdout)
            self.assertIn(entry["module"], split["demo"])
            self.assertGreater(len(entry["reason"].split()), 12, "a deferral says why the test fails on a later tree")
        if listed:
            # What brings a deferred test back is written beside the list, and the list needs a baseline to name.
            for needed in ("is deferred and not edited", "No amendment is made for a deferred test alone",
                           "The next amendment under rule G4, whichever ticket makes it, brings every deferred test back"):
                self.assertIn(needed, suites["deferral"])
            self.assertEqual({entry["baseline"] for entry in listed}, {bl.load_record(ROOT / bl.BASELINE_FILE)[0]["version"]})

    def test_the_makefile_the_gate_and_the_hosted_workflow_run_the_suites_by_the_runner(self):
        make = (ROOT / "Makefile").read_text(encoding="ascii")
        for line in ("test:\n\tPYTHONPATH=src $(PYTHON) scripts/run_tests.py --suite twin\n",
                     "test-demo:\n\tPYTHONPATH=src $(PYTHON) scripts/run_tests.py --suite demo\n",
                     "test-all:\n\tPYTHONPATH=src $(PYTHON) scripts/run_tests.py --suite all\n", "check: pins test smoke\n"):
            self.assertIn(line, make)
        # The gates of Sprints 0 to 4.5 and 5.2 run every module under tests/, as they did when they were accepted.
        # A gate that runs the guard of the demonstration is a gate of Sprint 4.7 or of the study: it runs the
        # suites by the runner, so that a pass of the demonstration suite leaves its receipt.
        guarded = []
        for path in sorted((ROOT / "scripts").glob("accept_s*.sh")):
            text = path.read_text(encoding="ascii")
            if "scripts/demo_guard.py" in text:
                guarded.append(path.name)
                self.assertIn('"$python" scripts/run_tests.py --suite twin', text, path.name)
                self.assertIn('"$python" scripts/run_tests.py --suite demo', text, path.name)
                self.assertNotIn("unittest discover", text, path.name)
            else:
                self.assertIn('"$python" -m unittest discover -s tests -v', text, path.name)
        self.assertIn("accept_s4_7.sh", guarded)
        self.assertNotIn("accept_s5_2.sh", guarded)
        # The hosted workflow loses nothing: one job checks with the twin suite, another runs the demonstration suite.
        workflow = (ROOT / ".github/workflows/portable.yml").read_text(encoding="ascii")
        for needed in ("make check\n", "make test-demo\n"):
            self.assertIn(needed, workflow)


@unittest.skipUnless(shutil.which("make"), "needs make")
class RunnerTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve() / "checkout"
        for name in COPIED:
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, self.root / name)
        for name, text in MODULES.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        self.env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}

    def run_suite(self, *arguments, cwd=None):
        return subprocess.run([sys.executable, str(self.root / RUNNER), *arguments], capture_output=True, text=True,
                              timeout=300, cwd=cwd or self.root.parent, env=self.env)

    def ran(self, done):
        return [line.split(" ")[0] for line in done.stderr.splitlines() if " ... " in line]

    def receipt(self):
        path = self.root / bl.RECEIPT_FILE
        return json.loads(path.read_text()) if path.is_file() else None

    def baseline(self, version=1):
        """Put a baseline of the scratch tree in force, of the version asked for."""
        if not (self.root / bl.PROFILE).is_file():
            (self.root / bl.PROFILE).parent.mkdir(parents=True)
            (self.root / bl.PROFILE).write_text("{}\n")
            shutil.copy(ROOT / "Makefile", self.root / "Makefile")
        before = None if version == 1 else {"version": version - 1, "sha256": "0" * 64, "tag": f"demo-baseline-{version - 1}"}
        record = bl.new_record(bl.collect(self.root, strict=False), None, "a scratch tree",
                               {"utc": "2026-12-10T12:00:00Z", "host": "scratch", "commit": None}, version, before)
        (self.root / bl.BASELINE_FILE).write_text(bl.record_text(record), encoding="ascii")

    def defer(self, *entries, **other):
        """Write the suite list of the scratch tree with these deferred tests."""
        suites = dict(json.loads(MODULES["tests/suites.json"]), deferred=list(entries))
        (self.root / "tests/suites.json").write_text(json.dumps(dict(suites, **other)))

    def test_each_suite_runs_its_modules_and_no_other_under_the_names_of_discovery(self):
        done = self.run_suite("--list")
        self.assertEqual((done.returncode, done.stdout),
                         (0, "run_tests: suite demo: 2 modules, 4 test functions\n     2  tests/test_radio.py\n"
                             "     2  tests/unit/test_sensor.py\nrun_tests: suite twin: 2 modules, 3 test functions\n"
                             "     2  tests/test_study.py\n     1  tests/unit/test_ledger.py\n"))
        # The twin suite is the default. It runs from any directory, with the package of the checkout on the path
        # of the tests and of every interpreter they start, and writes no receipt.
        done = self.run_suite()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(sorted(self.ran(done)), ["test_first", "test_path", "test_second"])
        for needed in ("run_tests: suite twin: 2 modules, 3 tests", "(test_study.Study.test_first) ... ok",
                       "(unit.test_ledger.Ledger.test_path) ... ok", "\nRan 3 tests in ", "\nOK\n",
                       "run_tests: the modules that took longest: "):
            self.assertIn(needed, done.stderr)
        self.assertNotIn("Radio", done.stderr)
        self.assertNotIn("Sensor", done.stderr)
        self.assertIsNone(self.receipt())
        # The demonstration suite: a module of a package is loaded under the name that discovery gives it, and
        # finds the double beside it.
        done = self.run_suite("--suite", "demo", "--quiet", cwd=self.root)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("\nRan 4 tests in ", done.stderr)
        self.assertNotIn("Study", done.stderr)
        done = self.run_suite("--suite", "all")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("run_tests: suite all: 4 modules, 7 tests", done.stderr)
        self.assertIn("\nRan 7 tests in ", done.stderr)

    def test_a_run_of_one_suite_imports_no_module_of_the_other(self):
        (self.root / "tests/test_radio.py").write_text("raise SystemExit('the demonstration suite was imported')\n")
        done = self.run_suite()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("\nRan 3 tests in ", done.stderr)
        # A module that cannot be imported fails the suite that it is of.
        done = self.run_suite("--suite", "demo")
        self.assertNotEqual(done.returncode, 0)
        self.assertIsNone(self.receipt())

    def test_a_part_of_a_suite_runs_alone_and_a_module_of_the_other_suite_is_refused(self):
        done = self.run_suite("--suite", "demo", "--module", "tests/unit/test_sensor.py")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(sorted(self.ran(done)), ["test_double", "test_name"])
        self.assertIsNone(self.receipt())  # a part is no pass of the suite
        done = self.run_suite("--suite", "demo", "--module", str(self.root / "tests/test_radio.py"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("\nRan 2 tests in ", done.stderr)
        done = self.run_suite("--module", "tests/test_radio.py")
        self.assertEqual(done.returncode, 2)
        self.assertIn("tests/test_radio.py is no test module of the suite twin", done.stderr)
        done = self.run_suite("--suite", "none")
        self.assertEqual(done.returncode, 2)

    def test_a_suite_that_fails_or_runs_nothing_ends_with_status_1_and_leaves_no_receipt(self):
        (self.root / "tests/test_radio.py").write_text(PASSES.format(name="Radio").replace("assertTrue(True)",
                                                                                              "assertTrue(False)", 1))
        done = self.run_suite("--suite", "demo")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAILED (failures=1)", done.stderr)
        self.assertIsNone(self.receipt())
        # An empty run closes nothing.
        (self.root / "tests/suites.json").write_text(json.dumps({"schema": bl.SUITES_SCHEMA, "demonstration": [
            "tests/test_radio.py", "tests/unit/test_sensor.py", "tests/test_study.py", "tests/unit/test_ledger.py"]}))
        done = self.run_suite()
        self.assertEqual(done.returncode, 1)
        self.assertIn("run_tests: the suite twin ran no test: an empty run closes nothing", done.stderr)
        # A list that names a module which is gone is refused before anything runs.
        (self.root / "tests/test_study.py").unlink()
        done = self.run_suite("--suite", "demo")
        self.assertEqual(done.returncode, 2)
        self.assertIn("tests/suites.json names tests/test_study.py, which is no test module of this checkout", done.stderr)

    def test_a_pass_of_the_demonstration_suite_is_one_on_the_bytes_it_ran_on(self):
        done = self.run_suite("--suite", "demo", "--current")
        self.assertEqual((done.returncode, done.stdout),
                         (1, "run_tests: the demonstration suite is owed: build/demo/suite.json holds no pass of the "
                             "demonstration suite on this host\n"))
        done = self.run_suite("--suite", "demo")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("run_tests: the demonstration suite passed on the bytes of this tree: 4 tests, 0 skipped", done.stderr)
        receipt = self.receipt()
        self.assertEqual((receipt["schema"], receipt["suite"], receipt["ran"], receipt["skipped"], receipt["modules"]),
                         ("demo-suite-receipt/v1", "demo", 4, 0, 2))
        self.assertEqual(sorted(receipt["files"]),
                         ["scripts/run_tests.py", "src/ocudu_cuda_isac/__init__.py", "src/ocudu_cuda_isac/evaluation/__init__.py",
                          "src/ocudu_cuda_isac/evaluation/baseline.py", "tests/test_radio.py", "tests/test_study.py",
                          "tests/unit/__init__.py", "tests/unit/sensor_double.py", "tests/unit/test_ledger.py",
                          "tests/unit/test_sensor.py"])
        done = self.run_suite("--suite", "demo", "--current", "--complete")
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertRegex(done.stdout, r"^run_tests: the demonstration suite is not run again: it passed on the bytes of this "
                                      r"tree on \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ: 4 tests, 0 skipped, [0-9.]+ s "
                                      r"\(build/demo/suite\.json\)\n$")
        # One byte of a file that the suite reads: owed, with the file. No baseline is written in this tree, so
        # every file of a watched tree counts.
        (self.root / "tests/unit/sensor_double.py").write_text("VALUE = 3  \n")
        done = self.run_suite("--suite", "demo", "--current")
        self.assertEqual(done.returncode, 1)
        self.assertIn("is owed: tests/unit/sensor_double.py has other bytes than at its last pass on this host", done.stdout)
        # A pass that skipped a test is a pass, and none for a gate.
        (self.root / "tests/unit/sensor_double.py").write_text("VALUE = 3\n")
        (self.root / "tests/test_radio.py").write_text(PASSES.format(name="Radio").replace(
            "    def test_first", "    @unittest.skip('needs a GPU')\n    def test_first"))
        self.assertEqual(self.run_suite("--suite", "demo").returncode, 0)
        self.assertEqual(self.receipt()["skipped"], 1)
        self.assertEqual(self.run_suite("--suite", "demo", "--current").returncode, 0)
        done = self.run_suite("--suite", "demo", "--current", "--complete")
        self.assertEqual(done.returncode, 1)
        self.assertIn("skipped 1 of 4 tests: a gate needs a pass without a skip", done.stdout)
        done = self.run_suite("--current")
        self.assertEqual(done.returncode, 2)
        self.assertIn("--current reads the receipt of the whole demonstration suite", done.stderr)
        # ---- A run of both suites leaves the receipt of the demonstration suite: a test of the twin is not
        # counted in it, and one that the twin skipped does not keep a gate from taking the pass.
        (self.root / "tests/test_radio.py").write_text(PASSES.format(name="Radio"))
        twin = self.root / "tests/unit/test_ledger.py"
        twin.write_text(twin.read_text() + "\n    @unittest.skip('the record is not written yet')\n"
                                           "    def test_record(self):\n        pass\n")
        done = self.run_suite("--suite", "all")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("OK (skipped=1)", done.stderr)
        self.assertIn("run_tests: the demonstration suite passed on the bytes of this tree: 4 tests, 0 skipped", done.stderr)
        self.assertEqual((self.receipt()["ran"], self.receipt()["skipped"]), (4, 0))
        self.assertEqual(self.run_suite("--suite", "demo", "--current", "--complete").returncode, 0)

    def test_with_a_baseline_only_the_files_it_lists_are_read_for_the_receipt(self):
        (self.root / "experiments/demo").mkdir(parents=True)
        (self.root / bl.PROFILE).write_text("{}\n")
        shutil.copy(ROOT / "Makefile", self.root / "Makefile")
        self.assertEqual(self.run_suite("--suite", "demo").returncode, 0)
        record = bl.new_record(bl.collect(self.root, strict=False), None, "a scratch tree",
                               {"utc": "2026-12-08T12:00:00Z", "host": "scratch", "commit": None})
        bl.write_record(self.root / bl.BASELINE_FILE, record)
        self.assertEqual(self.run_suite("--suite", "demo", "--current").returncode, 0)
        # A test of the twin that changed, and a new file of the study, owe nothing.
        (self.root / "tests/test_study.py").write_text(PASSES.format(name="Study") + "\n")
        (self.root / "src/ocudu_cuda_isac/evaluation/ledger.py").write_text("NEW = 1\n")
        self.assertEqual(self.run_suite("--suite", "demo", "--current").returncode, 0)
        # The runner itself is a shared tool: a change of it owes the suite.
        with open(self.root / RUNNER, "a") as stream:
            stream.write("# changed\n")
        done = self.run_suite("--suite", "demo", "--current")
        self.assertEqual(done.returncode, 1)
        self.assertIn("is owed: scripts/run_tests.py has other bytes", done.stdout)

    def test_a_deferred_test_is_not_run_is_named_and_comes_back_with_the_next_baseline(self):
        # A later tree outgrew one test of a frozen module: it fails, and no file of the demonstration changed.
        (self.root / "tests/test_radio.py").write_text(PASSES.format(name="Radio").replace("assertTrue(True)",
                                                                                              "assertTrue(False)", 1))
        self.baseline()
        self.assertEqual(self.run_suite("--suite", "demo").returncode, 1)
        entry = {"test": "test_radio.Radio.test_first", "module": "tests/test_radio.py", "baseline": 1,
                 "decided": "2026-12-10", "reason": "a later tree holds a file beside those that the test lists"}
        self.defer(entry)
        done = self.run_suite("--suite", "demo")
        self.assertEqual(done.returncode, 0, done.stderr)
        for needed in ("run_tests: suite demo: 2 modules, 3 tests and 1 deferred (",
                       "run_tests: deferred until the baseline is amended, and not run: test_radio.Radio.test_first "
                       "(tests/suites.json, under version 1 of the baseline)\n",
                       "(test_radio.Radio.test_second) ... ok", "\nRan 3 tests in ", "\nOK\n",
                       "run_tests: the demonstration suite passed on the bytes of this tree: 3 tests, 0 skipped, 1 deferred, "):
            self.assertIn(needed, done.stderr)
        self.assertEqual(sorted(self.ran(done)), ["test_double", "test_name", "test_second"])
        # It is no skip, so a gate that needs a pass without one takes this pass. The receipt names what was left out.
        receipt = self.receipt()
        self.assertEqual((receipt["ran"], receipt["skipped"], receipt["deferred"]), (3, 0, ["test_radio.Radio.test_first"]))
        done = self.run_suite("--suite", "demo", "--current", "--complete")
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertIn(": 3 tests, 0 skipped, ", done.stdout)
        self.assertTrue(done.stdout.endswith("(build/demo/suite.json); 1 deferred until the baseline is amended\n"), done.stdout)
        # The list, a run of both suites and a part of the suite say the same. The twin suite reads no deferral.
        done = self.run_suite("--list")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(done.stdout.endswith(
            "run_tests: deferred until the baseline is amended: 1 of the test functions of the suite demo\n"
            "        test_radio.Radio.test_first (version 1 of the baseline, 2026-12-10)\n"), done.stdout)
        done = self.run_suite("--suite", "all")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("run_tests: suite all: 4 modules, 6 tests and 1 deferred (", done.stderr)
        self.assertIn("\nRan 6 tests in ", done.stderr)
        done = self.run_suite("--suite", "demo", "--module", "tests/test_radio.py")
        self.assertEqual((done.returncode, self.ran(done)), (0, ["test_second"]), done.stderr)
        done = self.run_suite("--suite", "demo", "--module", "tests/unit/test_sensor.py")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("deferred", done.stderr)
        done = self.run_suite()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("deferred", done.stderr)
        # A test of a module in a package is named as discovery names it.
        self.defer(entry, dict(entry, test="unit.test_sensor.Sensor.test_name", module="tests/unit/test_sensor.py"))
        done = self.run_suite("--suite", "demo")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("run_tests: suite demo: 2 modules, 2 tests and 2 deferred (", done.stderr)
        self.assertEqual(sorted(self.ran(done)), ["test_double", "test_second"])
        # An entry that is removed brings its test back at once: the last pass is none for it, and the test that
        # still fails fails the suite.
        self.defer()
        done = self.run_suite("--suite", "demo", "--current")
        self.assertEqual(done.returncode, 1)
        self.assertIn("is owed: test_radio.Radio.test_first was deferred at its last pass on this host", done.stdout)
        self.assertIn("and is deferred no longer: it has not run", done.stdout)
        done = self.run_suite("--suite", "demo")
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAILED (failures=1)", done.stderr)
        # ---- The amendment. Version 2 of the baseline is in force, and the entry of version 1 was left behind: it
        # is refused wherever the demonstration suite is run, listed or asked for. The twin suite runs.
        self.defer(entry)
        self.baseline(2)
        for arguments in (("--suite", "demo"), ("--suite", "all"), ("--list",), ("--suite", "demo", "--current")):
            done = self.run_suite(*arguments)
            self.assertEqual(done.returncode, 2, arguments)
            self.assertIn("run_tests: the list deferred of tests/suites.json defers test_radio.Radio.test_first under "
                          "version 1 of the baseline, and the baseline in force is version 2: an amendment brings every "
                          "deferred test back. Amend the test, remove its entry and run the suite whole\n", done.stderr)
            self.assertNotIn(" ... ", done.stderr)
        self.assertEqual(self.run_suite().returncode, 0)
        # The amendment amended the test and removed the entry: the suite runs whole and names nothing.
        (self.root / "tests/test_radio.py").write_text(PASSES.format(name="Radio"))
        self.defer()
        done = self.run_suite("--suite", "demo")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("\nRan 4 tests in ", done.stderr)
        self.assertNotIn("deferred", done.stderr)
        self.assertNotIn("deferred", self.receipt())

    def test_an_entry_that_defers_nothing_is_refused_before_a_test_runs(self):
        self.baseline()
        entry = {"test": "test_radio.Radio.test_first", "module": "tests/test_radio.py", "baseline": 1,
                 "decided": "2026-12-10", "reason": "a later tree holds a file beside those that the test lists"}
        fields = "holds the fields test, module, baseline, decided, reason and no other"
        for changed, said in (
                (dict(entry, test="test_radio.Radio.test_third"), "and tests/test_radio.py defines no such test function"),
                (dict(entry, test="Radio.test_first"),
                 "a deferral names its test as discovery does, test_radio.Class.test_function"),
                (dict(entry, test="test_radio.Radio.test_first.again"), "defines no such test function"),
                (dict(entry, test="test_sensor.Sensor.test_name", module="tests/unit/test_sensor.py"),
                 "names its test as discovery does, unit.test_sensor.Class.test_function"),
                (dict(entry, test="test_study.Study.test_first", module="tests/test_study.py"),
                 "which is no module of the demonstration suite: a test of the twin suite is edited, not deferred"),
                (dict(entry, baseline=0), "under the version of a baseline, an integer from 1"),
                (dict(entry, baseline=True), "under the version of a baseline, an integer from 1"),
                (dict(entry, reason=" "), "names its test, its module, its day and its reason, each as a text"),
                ({key: value for key, value in entry.items() if key != "reason"}, fields),
                (dict(entry, until="never"), fields), ("test_radio.Radio.test_first", fields)):
            self.defer(changed)
            done = self.run_suite("--suite", "demo")
            self.assertEqual(done.returncode, 2, changed)
            self.assertIn(said, done.stderr, changed)
            self.assertNotIn(" ... ", done.stderr)
        self.defer(entry, entry)
        self.assertIn("names test_radio.Radio.test_first twice", self.run_suite("--suite", "demo").stderr)
        self.defer(deferred={"test": entry})
        self.assertIn("the list deferred of tests/suites.json is a list of entries", self.run_suite("--suite", "demo").stderr)
        # A test is deferred until the baseline in force is amended: without a baseline there is nothing to defer.
        (self.root / bl.BASELINE_FILE).unlink()
        self.defer(entry)
        done = self.run_suite("--suite", "demo")
        self.assertEqual(done.returncode, 2)
        self.assertIn("under version 1 of the baseline, and this tree holds no baseline", done.stderr)
        self.assertIsNone(self.receipt())

    def test_make_runs_the_runner(self):
        shutil.copy(ROOT / "Makefile", self.root / "Makefile")
        for target, said in (("test", "Ran 3 tests in "), ("test-demo", "Ran 4 tests in "), ("test-all", "Ran 7 tests in ")):
            done = subprocess.run(["make", target, f"PYTHON={sys.executable}"], capture_output=True, text=True, timeout=300,
                                  cwd=self.root, env={key: value for key, value in self.env.items()
                                                      if key not in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL")})
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn(said, done.stderr, target)

    def test_an_interpreter_that_make_names_by_a_relative_path_is_found_from_any_directory(self):
        # make puts a variable of its command line into the environment of a recipe as it was typed. A test of
        # the demonstration starts scripts/run_smoke.sh in a scratch directory, and that script starts the
        # interpreter that PYTHON names: with PYTHON=isac/bin/python it found none there and ended with status
        # 127, on the first "make test-demo PYTHON=isac/bin/python" of the DGX Spark. The runner makes such a
        # name absolute. Here a module of the suite does what that test does.
        (self.root / "isac/bin").mkdir(parents=True)
        (self.root / "isac/bin/python").symlink_to(sys.executable)
        (self.root / "scripts/entry.sh").write_text('#!/usr/bin/env sh\nset -eu\nexec "${PYTHON:-python3}" -c "print(6 * 7)"\n')
        (self.root / "scripts/entry.sh").chmod(0o755)
        (self.root / "tests/test_radio.py").write_text(
            "import os\nfrom pathlib import Path\nimport subprocess\nimport tempfile\nimport unittest\n\n"
            "ROOT = Path(__file__).resolve().parents[1]\n\n\nclass Radio(unittest.TestCase):\n"
            "    def test_entry_point(self):\n        with tempfile.TemporaryDirectory() as temp:\n"
            "            done = subprocess.run([str(ROOT / 'scripts/entry.sh')], cwd=temp, check=True, capture_output=True,\n"
            "                                  text=True)\n        self.assertEqual(done.stdout, '42\\n')\n\n"
            "    def test_name(self):\n        print('PYTHON=' + os.environ.get('PYTHON', 'unset'))\n")
        shutil.copy(ROOT / "Makefile", self.root / "Makefile")
        env = {key: value for key, value in self.env.items() if key not in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "PYTHON")}
        done = subprocess.run(["make", "test-demo", "PYTHON=isac/bin/python"], capture_output=True, text=True, timeout=300,
                              cwd=self.root, env=env)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("Ran 4 tests in ", done.stderr)
        # The name that the tests see is the file in the checkout and not what it links to: an environment
        # is entered through its link.
        self.assertIn(f"PYTHON={self.root}/isac/bin/python\n", done.stdout)
        self.assertTrue(os.path.islink(self.root / "isac/bin/python"))

        def named(value, cwd):
            done = subprocess.run([sys.executable, str(self.root / RUNNER), "--suite", "demo", "--module",
                                   "tests/test_radio.py"], capture_output=True, text=True, timeout=300, cwd=cwd,
                                  env=dict(env, PYTHON=value) if value is not None else env)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            return [line for line in done.stdout.splitlines() if line.startswith("PYTHON=")]

        # Relative to the directory that the runner was started in, wherever that is.
        self.assertEqual(named("checkout/isac/bin/python", self.root.parent), [f"PYTHON={self.root}/isac/bin/python"])
        self.assertEqual(named("./python", self.root / "isac/bin"), [f"PYTHON={self.root}/isac/bin/python"])
        # An absolute name, a bare name, which is looked up on PATH, and no name are left as they are.
        self.assertEqual(named(sys.executable, self.root), [f"PYTHON={sys.executable}"])
        bare = dict(env, PATH=f"{self.root / 'isac/bin'}{os.pathsep}{env['PATH']}")
        done = subprocess.run([sys.executable, str(self.root / RUNNER), "--suite", "demo", "--module", "tests/test_radio.py"],
                              capture_output=True, text=True, timeout=300, cwd=self.root, env=dict(bare, PYTHON="python"))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("PYTHON=python\n", done.stdout)
        self.assertEqual(named(None, self.root), ["PYTHON=unset"])


if __name__ == "__main__":
    unittest.main()
