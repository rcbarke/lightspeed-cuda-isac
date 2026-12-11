#!/usr/bin/env python3
"""Implementation index I-07 unit gate, the driver (selector channel_sources):
python tests/unit/test_channel_sources_driver.py -v

The driver of the step in both modes, on small SRS sets of the tracer double of I-03 and behind
the double of the native tool: the quick check, which runs the quick job and writes its cost;
the hand-over of that cost to the job; and the gate, which reads what the job left. Then the
faults of a host, each of which fails its own check: a job that is not complete, an estimate
that the device dropped, a changed bit of a stored grid, and a study that executes on the host.
Beside them the plan mode on the configurations of the tree, which launches nothing, and the
gate file of the step. No simulator, no OCUDU build and no GPU.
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
from ocudu_cuda_isac.evaluation import channel_sources as cs  # noqa: E402
import channel_sources as driver  # noqa: E402
import source_stage as tool  # noqa: E402

if np is not None:
    import channel_sources_double as double  # noqa: E402

GATE = ROOT / "experiments/infocom_ws/gates/i07.json"
CONFIG = ROOT / "configs/integration/channel_sources.json"
CHECK_CONFIG = ROOT / "configs/integration/channel_sources_check.json"
NEW_FILES = (
    "src/ocudu_cuda_isac/sensing/sources/srs.py", "src/ocudu_cuda_isac/episodes/channel_sources.py",
    "src/ocudu_cuda_isac/evaluation/channel_sources.py", "scripts/source_stage.py",
    "tests/integration/channel_sources.py", "tests/unit/channel_sources_double.py", "tests/unit/test_srs_source.py",
    "tests/unit/test_channel_sources.py", "tests/unit/test_channel_sources_driver.py",
    "native/ocudu_adapter/srs/CMakeLists.txt", "native/ocudu_adapter/srs/srs_core.h",
    "native/ocudu_adapter/srs/srs_core.cpp", "native/ocudu_adapter/srs/srs_stage.cpp",
    "native/ocudu_adapter/srs/tests/srs_core_test.cpp", "experiments/infocom_ws/sources/sources.json",
    "experiments/infocom_ws/gates/i07.json", "configs/integration/channel_sources.json",
    "configs/integration/channel_sources_check.json", "docs/interfaces/CHANNEL_SOURCES.md")


def run_driver(arguments):
    """The driver in this process: (status, what it printed)."""
    said = io.StringIO()
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        try:
            status = driver.main([str(word) for word in arguments])
        except SystemExit as stop:
            status = stop.code
    return status, said.getvalue()


def lines_of(out):
    return (Path(out) / "grade.txt").read_text(encoding="ascii").splitlines()


class TreeTests(unittest.TestCase):
    def test_the_figures_of_the_card_follow_from_the_two_profiles(self):
        config = driver.load_config(CONFIG)
        plan, _, _ = tool.resolve()
        for cell in cs.CELL_SHORT:
            self.assertEqual(driver.card_of(plan["cells"][cell]), config["expect"]["card"][cell])
            self.assertEqual(driver.both_of(plan["cells"][cell]), config["expect"]["card"]["both"])
        self.assertEqual((config["expect"]["window_negatives"], config["expect"]["interval_negatives"]), (512, 128))
        self.assertEqual((config["expect"]["executing_backend"], config["expect"]["sets_of_protocol"]), ("cuda", True))

    def test_the_plan_mode_resolves_both_configurations_of_the_tree_and_launches_nothing(self):
        # The job directory of the tree is the owner's once the job has run: the case holds that --plan leaves
        # it as it found it, present or absent, and not that it is absent.
        job = ROOT / "results" / "runs" / f"i07-sources-{tool.resolve()[0]['sha256'][:16]}"

        def state():
            if not job.exists():
                return None
            return sorted((str(item.relative_to(job)), item.stat().st_mtime_ns, item.stat().st_size)
                          for item in [job, *job.rglob("*")] if item.is_dir() or item.is_file())

        before = state()
        for path, mode in ((CHECK_CONFIG, "probe"), (CONFIG, "sources")):
            status, said = run_driver(["--config", path, "--plan"])
            self.assertEqual(status, 0, said)
            self.assertIn(f"the plan resolves in the mode {mode}", said)
            self.assertIn("nothing was launched or written", said)
            self.assertIn("2 planned cells name I-07 with the source srs: f3-100-srs, f3-20-srs", said)
        self.assertEqual(state(), before)

    def test_a_configuration_of_another_step_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            config = json.loads(CONFIG.read_text(encoding="ascii"))
            config["index"] = "I-06"
            path = Path(temp) / "config.json"
            path.write_text(json.dumps(config), encoding="ascii")
            status, said = run_driver(["--config", path, "--plan"])
        self.assertEqual(status, 2)
        self.assertIn("is no integration-config/channel_sources/v1 object", said)

    def test_the_gate_file_names_files_of_this_tree_rebuilds_the_three_builds_and_asks_the_guard_twice(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["schema"], gate["index"], gate["selector"], gate["tickets"]),
                         ("ws-gate/v1", "I-07", "channel_sources", ["S6.9"]))
        for module in gate["unit"]:
            self.assertTrue((ROOT / module).is_file(), module)
        self.assertEqual([build["command"][1:3] for build in gate["build"]],
                         [["scripts/native_adapter.py", "build"], ["scripts/native_adapter.py", "build"],
                          ["scripts/native_du.py", "build"]])
        self.assertIn("--o3", gate["build"][1]["command"])
        self.assertEqual((gate["built"], gate["deployed"], gate["documents"], gate["accepts"]),
                         (True, True, True, "BUILD ACCEPTED"))
        made = gate["driver"]
        self.assertEqual((made["script"], made["config"], made["check_config"], made["output"], made["holds_host"]),
                         ("tests/integration/channel_sources.py", "configs/integration/channel_sources.json",
                          "configs/integration/channel_sources_check.json", "channel_sources", True))
        self.assertNotIn("demonstration suite", gate["closes"])

    def test_every_file_of_the_step_is_ascii_and_names_no_coauthor(self):
        for name in NEW_FILES:
            data = (ROOT / name).read_bytes()
            self.assertTrue(data.isascii(), name)
            self.assertNotIn(b"Co-authored" + b"-by", data, name)

    def test_the_step_edits_no_shared_tool_and_no_file_of_the_demonstration_registry(self):
        baseline = json.loads((ROOT / "experiments/demo/baseline.json").read_text(encoding="ascii"))
        self.assertFalse(set(NEW_FILES) & set(baseline["shared"]))
        self.assertFalse(set(NEW_FILES) & set(baseline["frozen"]))
        self.assertFalse(set(NEW_FILES) & set(baseline["native"]["files"]))
        suites = json.loads((ROOT / "tests/suites.json").read_text(encoding="ascii"))
        self.assertNotIn("test_channel_sources", json.dumps(suites))


@unittest.skipIf(np is None, "the driver needs NumPy")
class DriverTests(unittest.TestCase):
    """Both modes of the driver, behind the doubles."""

    @classmethod
    def setUpClass(cls):
        cls.sets = double.shared_sets()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.saved = (tool.launch, tool.find_tool)
        tool.launch, tool.find_tool = double.launch, double.find_tool
        cls.study_path, _ = double.study_of(cls.root, data=cls.sets)
        cls.configs = {mode: cls.config(mode, cls.study_path) for mode in driver.MODES}
        cls.check_out = cls.root / "check" / "channel_sources"
        cls.check_status, cls.check_said = run_driver(["--config", cls.configs["probe"], "--output-dir", cls.check_out])
        cls.plan, cls.study, cls.protocol = tool.resolve(cls.study_path)
        cls.job = cls.root / "job"
        cls.job_status = None
        if (cls.check_out / "cost.json").is_file():
            cls.job_status = tool.run(cls.plan, cls.study, cls.protocol, cls.job,
                                      cost=tool.read_json(cls.check_out / "cost.json"), say=lambda text: None)
        cls.gate_out = cls.root / "gate" / "channel_sources"
        cls.gate_status, cls.gate_said = run_driver(["--config", cls.configs["sources"], "--output-dir", cls.gate_out,
                                                     "--job", cls.job])

    @classmethod
    def tearDownClass(cls):
        tool.launch, tool.find_tool = cls.saved
        double.DROP.clear()
        double.FLIP.clear()
        cls.temporary.cleanup()

    @classmethod
    def config(cls, mode, study_path, name=None):
        """The configuration of the tree for the sets of the double: their counts, and no hash of the protocol."""
        config = json.loads(CONFIG.read_text(encoding="ascii"))
        config.update(mode=mode, study=str(study_path))
        config["expect"].update(sets_of_protocol=False, window_negatives=6, interval_negatives=3, conditions=3)
        config["expect"]["card"]["both"].update(interval_occasions=16, interval_span_ms=80.0, interval_doppler_bin_hz=12.5)
        path = cls.root / f"config-{name or mode}.json"
        path.write_text(json.dumps(config), encoding="ascii")
        return path

    def test_the_quick_check_runs_the_quick_job_and_writes_what_the_job_costs(self):
        self.assertEqual(self.check_status, 0, self.check_said)
        grade = tool.read_json(self.check_out / "grade.json")
        self.assertEqual((grade["mode"], grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks_failed"],
                          grade["hardware_gate"]), ("probe", "pass", 5, 5, 0, "closed"))
        self.assertIn("no acceptance", grade["acceptance"])
        cost = tool.read_json(self.check_out / "cost.json")
        self.assertEqual(cost["job"]["plan_sha256"], self.plan["sha256"])
        self.assertTrue((self.check_out / "job" / tool.MATRIX_FILE).is_file())
        text = "\n".join(lines_of(self.check_out))
        self.assertIn("python scripts/source_stage.py run --cost", text)
        self.assertIn("eligible counts of the quick job, no expectation", text)

    def test_the_gate_reads_the_job_that_started_with_that_cost(self):
        self.assertEqual(self.job_status, 0)
        self.assertEqual(self.gate_status, 0, self.gate_said)
        grade = tool.read_json(self.gate_out / "grade.json")
        self.assertEqual((grade["mode"], grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks_failed"]),
                         ("sources", "pass", 4, 4, 0))
        self.assertIn("build accepted", grade["acceptance"])
        for name in (tool.MATRIX_FILE, "source_row_20.json", "source_row_100.json", "manifest.json"):
            self.assertTrue((self.gate_out / name).is_file(), name)
        self.assertEqual(tool.read_json(self.gate_out / tool.MATRIX_FILE), tool.read_json(self.job / tool.MATRIX_FILE))
        self.assertFalse((self.gate_out / "refusals").exists())

    def test_a_line_states_what_it_counted_and_a_note_grades_nothing(self):
        lines = lines_of(self.gate_out)
        self.assertTrue(all(line.isascii() and line.isprintable() for line in lines))
        by_check = {line.split(": ")[0]: line for line in lines if line.startswith(("PASS", "FAIL"))}
        control = by_check["PASS  I-07 records ota_100mhz control"]
        self.assertIn("differs on 0 of 2515968 elements", control)
        self.assertIn("on 0 of 1253376", control)
        processor = by_check["PASS  I-07 records ota_100mhz processor"]
        self.assertIn("192 of 192 occasions estimated and 0 dropped", processor)
        self.assertIn("beside it host: 192 estimated and 0 dropped", processor)
        self.assertIn("0 of 192 occasions beyond the tolerance", by_check["PASS  I-07 records demo_20mhz wideband"])
        self.assertIn("6 validation negatives resolve 0.8333, not 0.01", by_check["PASS  I-07 records demo_20mhz eligible"])
        self.assertIn("7 of 7 seeded rows are refused", by_check["PASS  I-07 refusals rows"])
        self.assertIn("frequency_hopping: B_SRS is 1", by_check["PASS  I-07 refusals entries"])
        notes = [line for line in lines if line.startswith("NOTE")]
        self.assertTrue(any("recorded, and no condition" in line for line in notes))
        self.assertTrue(any("no latency of a deployment" in line for line in notes))
        self.assertTrue(any("described and not graded" in line for line in notes))
        self.assertFalse(any("NOTE" in line and "FAIL" in line for line in lines))

    def test_a_job_that_is_not_complete_fails_one_check_that_says_how_to_run_it(self):
        out = self.root / "absent" / "channel_sources"
        status, _ = run_driver(["--config", self.configs["sources"], "--output-dir", out, "--job", self.root / "no-job"])
        self.assertEqual(status, 1)
        failed = [line for line in lines_of(out) if line.startswith("FAIL")]
        self.assertIn("python scripts/source_stage.py run --cost", failed[0])
        self.assertTrue(all("the case job did not pass" in line for line in failed[1:]))
        self.assertEqual(tool.read_json(out / "grade.json")["hardware_gate"],
                         "open: the job of this host is not complete or a record is refused")

    def test_an_estimate_that_the_device_dropped_fails_the_processor_of_its_cell(self):
        double.DROP["cuda"] = {2}
        try:
            job = self.root / "dropped"
            tool.run(self.plan, self.study, self.protocol, job, cost=tool.read_json(self.check_out / "cost.json"),
                     say=lambda text: None)
        finally:
            double.DROP.clear()
        out = self.root / "dropped-gate" / "channel_sources"
        status, _ = run_driver(["--config", self.configs["sources"], "--output-dir", out, "--job", job])
        self.assertEqual(status, 1)
        failed = sorted(line.split(": ")[0] for line in lines_of(out) if line.startswith("FAIL"))
        self.assertEqual(failed, ["FAIL  I-07 records demo_20mhz eligible", "FAIL  I-07 records demo_20mhz processor",
                                  "FAIL  I-07 records ota_100mhz eligible", "FAIL  I-07 records ota_100mhz processor"])
        self.assertTrue(any("occasions of training were replayed and estimated" in line or "dropped" in line
                            for line in lines_of(out) if line.startswith("FAIL")))

    def test_a_changed_bit_of_a_stored_grid_fails_the_control_of_its_cell_alone(self):
        double.FLIP.add(1)
        try:
            job = self.root / "flipped"
            tool.run(self.plan, self.study, self.protocol, job, cost=tool.read_json(self.check_out / "cost.json"),
                     say=lambda text: None)
        finally:
            double.FLIP.clear()
        out = self.root / "flipped-gate" / "channel_sources"
        status, _ = run_driver(["--config", self.configs["sources"], "--output-dir", out, "--job", job])
        self.assertEqual(status, 1)
        failed = sorted(line.split(": ")[0] for line in lines_of(out) if line.startswith("FAIL"))
        self.assertEqual(failed, ["FAIL  I-07 records demo_20mhz control", "FAIL  I-07 records ota_100mhz control"])

    def test_a_row_that_was_executed_on_the_host_alone_is_no_row_of_the_step(self):
        root = self.root / "host-only"
        root.mkdir()
        path, _ = double.study_of(root, backends=("host",), data=self.sets)
        config = self.config("probe", path, "host-only")
        out = root / "check" / "channel_sources"
        status, _ = run_driver(["--config", config, "--output-dir", out])
        self.assertEqual(status, 1)
        failed = [line for line in lines_of(out) if line.startswith("FAIL")]
        self.assertEqual(sorted(line.split(": ")[0] for line in failed),
                         ["FAIL  I-07 records demo_20mhz processor", "FAIL  I-07 records ota_100mhz processor"])
        self.assertIn("the step stages the source on cuda", failed[0])

    def test_evidence_is_never_overwritten(self):
        status, said = run_driver(["--config", self.configs["sources"], "--output-dir", self.gate_out, "--job", self.job])
        self.assertEqual(status, 2)
        self.assertIn("already exists. Evidence is never overwritten.", said)


if __name__ == "__main__":
    unittest.main()
