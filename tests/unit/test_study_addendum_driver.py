#!/usr/bin/env python3
"""Implementation index I-20 unit gate, the driver (selector study_metrics):
python tests/unit/test_study_addendum_driver.py -v

The driver of the step, tests/integration/study_addendum.py, on the tree of
tests/unit/ws_addendum_double.py, which says what it stands in for and what it turns off. The
driver launches nothing, so nothing of it is stood in for: its quick check reads the tree
before the freeze, and its gate reads what the freeze, the run, the reduction, the notes and the
indexes of the tools themselves left.

  the tree       the plan of both configurations resolves on this tree and launches nothing; a
                 configuration that is not of the step is refused
  the quick check  says what a freeze would hold and writes no record; a step of R1 that is not
                 accepted fails it by name
  the gate       passes behind the act of the step, with the seal of version 1 and the files that
                 version 1 holds by hash as lines of their own; a reduction of the tree that is
                 not the one of the host, a unit without its summary and an index that is not
                 held by the files fail their case and no other
"""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "integration"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
import study_addendum as driver  # noqa: E402
import ws_addendum as tool  # noqa: E402
import ws_addendum_reduce as reduce_tool  # noqa: E402

if np is not None:
    import ws_addendum_double as double  # noqa: E402

CONFIG = ROOT / "configs/integration/study_addendum.json"
CHECK_CONFIG = ROOT / "configs/integration/study_addendum_check.json"


def run_driver(arguments, **named):
    """The driver in this process: (status, what it printed)."""
    said = io.StringIO()
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        try:
            status = driver.main([str(word) for word in arguments], **named)
        except SystemExit as stop:
            status = stop.code
    return status, said.getvalue()


class Tree(unittest.TestCase):
    def test_the_plan_mode_resolves_both_configurations_of_the_tree_and_launches_nothing(self):
        before = (ROOT / tool.RECORD_FILE).exists(), (ROOT / cp.RESULTS_ROOT / tool.STAGE).exists()
        for path, mode in ((CHECK_CONFIG, "ready"), (CONFIG, "addendum")):
            status, said = run_driver(["--config", path, "--plan"])
            self.assertEqual(status, 0, said)
            self.assertIn(f"the plan resolves in the mode {mode}: 2 unit(s) on 48 cells", said)
            self.assertIn("nothing was launched or written", said)
            self.assertIn("the seal of version 1, bbea9c4d8c3cad00", said)
        self.assertEqual(((ROOT / tool.RECORD_FILE).exists(), (ROOT / cp.RESULTS_ROOT / tool.STAGE).exists()), before)

    def test_a_configuration_that_is_not_of_the_step_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            config = json.loads(CONFIG.read_text(encoding="ascii"))
            for change, said in ((dict(index="I-17"), "is no integration-config/study_addendum/v1 object of I-20"),
                                 (dict(mode="reduced"), "with the mode ready or addendum"),
                                 (dict(expect={"units": 2}), "expect names")):
                path = Path(scratch) / "config.json"
                path.write_text(json.dumps(dict(config, **change)), encoding="ascii")
                status, text = run_driver(["--config", path, "--plan"])
                self.assertEqual(status, 2)
                self.assertIn(said, text)
            status, text = run_driver(["--config", CONFIG])
            self.assertEqual(status, 2)
            self.assertIn("name a new directory with --output-dir, or ask for --plan", text)

    def test_the_two_configurations_differ_in_their_mode_alone(self):
        one, two = (json.loads(path.read_text(encoding="ascii")) for path in (CHECK_CONFIG, CONFIG))
        self.assertEqual((one["mode"], two["mode"]), ("ready", "addendum"))
        self.assertEqual(dict(one, mode=None), dict(two, mode=None))
        self.assertEqual(sorted(driver.MODES), ["addendum", "ready"])


@unittest.skipIf(np is None, "the doubles of the job of I-19 need NumPy")
class Gate(unittest.TestCase):
    """The quick check before the freeze, and the gate behind the act of the step."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="i20-driver-")
        cls.out = Path(cls.temporary.name) / "runs"
        cls.world = world = double.World(Path(cls.temporary.name) / "tree")
        cls.places = {"data": world.data, "host": double.HOST}
        try:
            double.gates(world.root, world.study, failed=("I-18",))
            cls.not_ready = cls.drive(CHECK_CONFIG, "not-ready")
            double.gates(world.root, world.study)
            cls.ready = cls.drive(CHECK_CONFIG, "ready")
            cls.written_by_the_check = (world.root / tool.RECORD_FILE).exists()
            cls.early = cls.drive(CONFIG, "early")
            world.freeze()
            world.collect_suppressor()
            world.run()
            for command in ("reduce", "notes", "index"):
                status = reduce_tool.main(["--data", str(world.data), command], root=world.root, say=lambda text: None)
                assert status == 0, command
            cls.frozen_check = cls.drive(CHECK_CONFIG, "frozen-check")
            cls.gate = cls.drive(CONFIG, "gate")
        except Exception:
            world.close()
            cls.temporary.cleanup()
            raise

    @classmethod
    def drive(cls, config, name):
        status, said = run_driver(["--config", config, "--output-dir", cls.out / name / driver.OUTPUT], root=cls.world.root,
                                  places=cls.places)
        grade = cls.out / name / driver.OUTPUT / "grade.json"
        return status, said, json.loads(grade.read_text(encoding="ascii")) if grade.is_file() else None

    @classmethod
    def tearDownClass(cls):
        cls.world.close()
        cls.temporary.cleanup()

    def test_the_quick_check_says_what_a_freeze_would_hold_and_writes_no_record(self):
        status, said, grade = self.ready
        self.assertEqual(status, 0, said)
        self.assertFalse(self.written_by_the_check)
        self.assertEqual((grade["mode"], grade["judgment"], grade["cases"], grade["cases_passed"]), ("ready", "pass", 2, 2))
        self.assertIn("the quick check: it accepts nothing", grade["acceptance"])
        for text in ("PASS  I-20 tree seal_of_version_1: the seal of the protocol, formed again from the records of the "
                     "tree, is bbea9c4d8c3cad00", "PASS  I-20 tree files_of_version_1:",
                     "PASS  I-20 ready steps_accepted: I-18: BUILD ACCEPTED", "PASS  I-20 ready entries: 4 entries",
                     "PASS  I-20 ready points_of_version_1:", "PASS  I-20 ready comparisons: 20 comparisons would be frozen",
                     "PASS  I-20 ready probe: the probe of the map ran", "NOTE  I-20 ready nothing was written",
                     "PASS  I-20 tree study: the declared study passes its checker with 11 expectations",
                     "NOTE  I-20 ready the probe, as_shipped, with no detector, on validation entries: as_estimated: the "
                     "area under the curve is 1.000 before the network and 1.000 behind it, a difference of +0.000 "
                     "[+0.000, +0.000] over 2 entries"):
            self.assertIn(text, said)

    def test_a_step_that_is_not_accepted_fails_the_quick_check_by_name(self):
        status, said, grade = self.not_ready
        self.assertEqual(status, 1)
        self.assertIn("FAIL  I-20 ready driver: the step I-18 is not accepted on this host", said)
        self.assertEqual(grade["checks_failed"], 1)

    def test_the_gate_before_the_freeze_fails_at_the_record_and_reads_nothing_behind_it(self):
        status, said, grade = self.early
        self.assertEqual(status, 1)
        self.assertIn("FAIL  I-20 record driver: the addendum is not frozen", said)
        self.assertEqual(said.count("the case reads nothing"), 4)
        self.assertEqual(grade["hardware_gate"], "open: a check of the addendum failed")

    def test_the_quick_check_behind_the_freeze_forms_no_second_record(self):
        status, said, _ = self.frozen_check
        self.assertEqual(status, 0, said)
        self.assertIn("the addendum is frozen already", said)

    def test_the_gate_passes_behind_the_act_of_the_step(self):
        status, said, grade = self.gate
        self.assertEqual(status, 0, said)
        self.assertEqual((grade["mode"], grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks_failed"]),
                         ("addendum", "pass", 6, 6, 0))
        self.assertEqual(grade["hardware_gate"], "closed")
        self.assertEqual(grade["stated_and_no_condition"], "every number of a row")
        for text in ("PASS  I-20 tree seal_of_version_1:", "PASS  I-20 tree files_of_version_1: 5 of 5 files",
                     "PASS  I-20 record seal:", f"PASS  I-20 collection {double.UNIT}: 1 executed and 0 blocked of 1",
                     f"PASS  I-20 collection {double.SUPPRESSOR_UNIT}: 1 executed and 0 blocked of 1",
                     f"PASS  I-20 collection {double.UNIT}_summary: 4 entries on the captures",
                     "PASS  I-20 collection parity: the validation scores of 4 of 4 entries",
                     "PASS  I-20 reduction same_bytes:", "PASS  I-20 reduction comparisons: 20 of 20 frozen comparisons",
                     "PASS  I-20 reduction expectations: e1-filter-radio", "PASS  I-20 notes files: 2 files",
                     "PASS  I-20 archives records:", "PASS  I-20 archives set:", "NOTE  I-20 archives nothing was packed",
                     f"PASS  I-20 collection {double.SUPPRESSOR_UNIT}_map: the map behind the network was read on the "
                     "held-out traces of the unit: as_shipped: 8 outside_the_evaluated_band of 8 decided intervals",
                     "NOTE  I-20 reduction the map behind the network, as_shipped, with no detector, on held-out entries: "
                     "as_estimated: the area under the curve is 1.000 before the network and 1.000 behind it",
                     "e9-detector-window confirmed"):
            self.assertIn(text, said)
        manifest = json.loads((self.out / "gate" / driver.OUTPUT / "manifest.json").read_text(encoding="ascii"))
        self.assertIn("nothing: no unit of the lists", manifest["launched"])
        self.assertIn("grade.txt", manifest["files"])

    def test_a_fault_fails_its_case_and_no_other(self):
        world = self.world
        metrics = world.root / reduce_tool.REDUCTION_DIR / reduce_tool.METRICS_FILE
        summary = world.host_dir() / "units" / double.SUPPRESSOR_UNIT / tool.SUMMARY_FILE
        stray = world.host_dir() / "units" / double.UNIT / "job" / "stray.json"
        kept = metrics.read_bytes(), summary.read_bytes()
        metrics.write_bytes(kept[0].replace(b'"graded": false', b'"graded": true', 1))
        summary.unlink()
        stray.write_text("{}\n", encoding="ascii")
        try:
            status, said, grade = self.drive(CONFIG, "faults")
        finally:
            metrics.write_bytes(kept[0])
            summary.write_bytes(kept[1])
            stray.unlink()
        self.assertEqual(status, 1)
        failed = sorted((item["case"], item["check"]) for item in grade["results"] if not item["passed"])
        self.assertEqual(failed, [("archives", "records"), ("collection", f"{double.SUPPRESSOR_UNIT}_summary"),
                                  ("reduction", "same_bytes")])
        self.assertIn("python scripts/ws_addendum_reduce.py reduce, and commit it", said)
        self.assertIn("stray.json lies in the directory of an archive and the index holds no line of it", said)
        self.assertEqual(self.drive(CONFIG, "again")[0], 0)


if __name__ == "__main__":
    unittest.main()
