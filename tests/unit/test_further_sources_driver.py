#!/usr/bin/env python3
"""Implementation index I-09 unit gate, the driver (selector channel_sources, the six further sources):
python tests/unit/test_further_sources_driver.py -v

The driver of the step on small sets of the tracer double of I-03 and behind the double of the
native tool: the quick check, which runs the quick job, forms the table of the family and writes
its cost; a source that the pin cannot supply, which is a NOTE and a blocked row and fails
nothing; the kept rows of I-06.5 and of I-08, read from stand-ins of their jobs in the shape of
their records; and the gate on a host without the job, which fails on its own line. Beside them
the plan mode on the configurations of the tree, which launches nothing, and the gate file of
the step. No simulator, no OCUDU build and no GPU.

The gate on a whole job needs twenty training windows of each class and five validation
negatives, which the small sets do not hold: it was rehearsed before delivery on a larger
stand-in, with the tool itself built against the pinned source, and the acceptance on the host
is its first run on the sets of the study.
"""

import contextlib
import copy
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

try:
    import numpy as np
    import torch  # noqa: F401 - the trainer that Sprint 3.4 accepted fits the head of the chain with it
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the plan and the job of the step form the windows of the chain, with NumPy and the trainer of Sprint 3.4"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "integration"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import further_sources as fs  # noqa: E402
import further_sources as driver  # noqa: E402
import further_stage as tool  # noqa: E402

if np is not None:
    import further_sources_double as double  # noqa: E402

GATE = ROOT / "experiments/infocom_ws/gates/i09.json"
CONFIG = ROOT / "configs/integration/further_sources.json"
CHECK_CONFIG = ROOT / "configs/integration/further_sources_check.json"
NEW_FILES = (
    "src/ocudu_cuda_isac/sensing/sources/further.py", "src/ocudu_cuda_isac/episodes/further_sources.py",
    "src/ocudu_cuda_isac/evaluation/further_sources.py", "scripts/further_stage.py",
    "tests/integration/further_sources.py", "tests/unit/further_sources_double.py",
    "tests/unit/test_further_sources.py", "tests/unit/test_further_sources_driver.py",
    "native/ocudu_adapter/sources/CMakeLists.txt", "native/ocudu_adapter/sources/source_fixture.cpp",
    "experiments/infocom_ws/sources/further.json", "experiments/infocom_ws/gates/i09.json",
    "configs/integration/further_sources.json", "configs/integration/further_sources_check.json",
    "docs/interfaces/FURTHER_SOURCES.md")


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
    @unittest.skipIf(np is None, NEEDS)
    def test_the_figures_of_the_card_follow_from_the_two_profiles(self):
        config = driver.load_config(CONFIG)
        plan, _, _ = tool.resolve()
        for source in fs.SOURCES:
            for cell in fs.CELL_SHORT:
                self.assertEqual(driver.card_of(plan["cells"][cell]["sources"][source]),
                                 config["expect"]["card"][source][cell], (source, cell))
        expect = config["expect"]
        self.assertEqual((expect["window_negatives"], expect["conditions"], expect["sets_of_protocol"]), (144, 9, True))
        # 90 training and 36 validation entries of 32 periods, both members of each pair.
        self.assertEqual(expect["occasions"], {"training": 90 * 2 * 32, "validation": 36 * 2 * 32})
        self.assertEqual(expect["window_negatives"], 36 * 32 // 8)

    @unittest.skipIf(np is None, NEEDS)
    def test_the_plan_mode_resolves_both_configurations_of_the_tree_and_launches_nothing(self):
        # The job directory of the tree is the owner's once the job has run: the case holds that --plan leaves
        # it as it found it, present or absent, and not that it is absent (rule 24 of the testing page).
        job = tool.default_job(tool.resolve()[0])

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
            self.assertIn("12 planned cells of F3 name I-09", said)
        self.assertEqual(state(), before)

    def test_a_configuration_of_another_step_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            config = json.loads(CONFIG.read_text(encoding="ascii"))
            config["index"] = "I-07"
            path = Path(temp) / "config.json"
            path.write_text(json.dumps(config), encoding="ascii")
            status, said = run_driver(["--config", path, "--plan"])
        self.assertEqual(status, 2)
        self.assertIn("is no integration-config/further_sources/v1 object", said)

    def test_the_gate_file_names_files_of_this_tree_rebuilds_the_three_builds_and_asks_the_guard_twice(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["index"], gate["selector"], gate["tickets"]), ("I-09", "channel_sources", ["S6.9"]))
        for path in gate["unit"] + [gate["driver"]["script"], gate["driver"]["config"], gate["driver"]["check_config"]]:
            self.assertTrue((ROOT / path).is_file(), path)
        # The step adds a directory to the adapter tree, which three receipts bind: each is rebuilt, and the guard
        # is asked for built and for deployed. No line of the gate names the demonstration suite.
        self.assertEqual([item["log"] for item in gate["build"]], ["adapter-build", "o3-adapter-build", "du-build"])
        self.assertEqual((gate["built"], gate["deployed"], gate["driver"]["holds_host"]), (True, True, True))
        self.assertNotIn("test-demo", json.dumps(gate))
        self.assertNotIn("suite demo", json.dumps(gate))

    def test_the_files_of_the_step_are_in_the_tree_and_ascii(self):
        for name in NEW_FILES:
            path = ROOT / name
            self.assertTrue(path.is_file(), name)
            self.assertTrue(path.read_bytes().isascii(), name)
        adapter = (ROOT / "native/ocudu_adapter/CMakeLists.txt").read_text(encoding="ascii")
        self.assertIn("add_subdirectory(sources)", adapter)
        self.assertLess(adapter.index("add_subdirectory(srs)"), adapter.index("add_subdirectory(sources)"))


@unittest.skipIf(np is None, NEEDS)
class DriverTests(unittest.TestCase):
    """The quick check behind the doubles, once for the class."""

    @classmethod
    def setUpClass(cls):
        cls.temp = Path(tempfile.mkdtemp(prefix="i09-driver-"))
        cls.addClassCleanup(shutil.rmtree, cls.temp, ignore_errors=True)
        cls.data = double.shared_sets()
        cls.saved = (tool.launch, tool.find_tool)
        tool.launch, tool.find_tool = double.launch, double.find_tool
        cls.addClassCleanup(lambda: setattr(tool, "launch", cls.saved[0]) or setattr(tool, "find_tool", cls.saved[1]))
        cls.study_path, cls.study = double.study_of(cls.temp, data=cls.data)
        cls.out = cls.temp / "check" / "further_sources"
        cls.out.parent.mkdir()
        cls.status, cls.said = run_driver(["--config", cls.config("probe"), "--output-dir", cls.out])

    @classmethod
    def config(cls, mode, study=None, name=None):
        config = json.loads(CONFIG.read_text(encoding="ascii"))
        config.update(mode=mode, study=str(study or cls.study_path))
        config["expect"]["sets_of_protocol"] = False
        path = cls.temp / (name or f"config-{mode}.json")
        path.write_text(json.dumps(config), encoding="ascii")
        return path

    def test_a_set_is_held_against_the_protocol_by_the_hash_of_its_manifest_file(self):
        plan = {"cells": {"demo_20mhz": {"set": "ws_sources_20", "set_manifest_sha256": "a" * 64},
                          "ota_100mhz": {"set": "ws_sources_100", "set_manifest_sha256": "b" * 64}}}
        held = {"sets": {"ws_sources_20": {"sha256": "a" * 64}, "ws_sources_100": {"sha256": "b" * 64}}}
        self.assertEqual(driver.sets_not_of_protocol(plan, held), [])
        held["sets"]["ws_sources_100"]["sha256"] = "c" * 64
        said = driver.sets_not_of_protocol(plan, held)
        self.assertEqual(len(said), 1)
        self.assertIn("ws_sources_100 is " + "b" * 16, said[0])
        del held["sets"]["ws_sources_20"]
        self.assertEqual(len(driver.sets_not_of_protocol(plan, held)), 2)

    def test_the_quick_check_passes_every_case_and_writes_the_rows_the_table_and_the_cost(self):
        self.assertEqual(self.status, 0, self.said)
        grade = json.loads((self.out / "grade.json").read_text(encoding="ascii"))
        self.assertEqual((grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks_failed"]),
                         ("pass", 6, 6, 0))
        self.assertEqual(grade["hardware_gate"], "closed")
        self.assertIn("no acceptance", grade["acceptance"])
        for name in ("source_matrix.json", "source_chains.json", "registry.json", "source_family.json", "cost.json",
                     "job.log", "manifest.json"):
            self.assertTrue((self.out / name).is_file(), name)
        lines = lines_of(self.out)
        self.assertTrue(all(line.isascii() and line.isprintable() for line in lines))
        self.assertFalse([line for line in lines if line.startswith("FAIL")])
        said = "\n".join(lines)
        for words in ("study masks: 22 mask vectors of the card hold at both cells",
                      "demo_20mhz masks: 6 of 6 sources are staged", "ota_100mhz masks: 6 of 6 sources are staged",
                      "0 values of O1 and 0 of O2 differ", "pucch proof: on the unity channel",
                      "11 seeded faults of a row, a record or an entry are each refused",
                      "a reference of zero power is refused", "the table pairs nothing and ranks nothing"):
            self.assertIn(words, said)
        # A count of the quick job is no result, and the lines say so.
        notes = [line for line in lines if line.startswith("NOTE  I-09 records") and "pdsch_dmrs" in line]
        self.assertEqual(len(notes), 2)
        self.assertTrue(all("(simulated reception)" in line and "on validation entries, no result" in line for line in notes))

    def test_the_cost_binds_the_study_and_hands_the_job_over(self):
        cost = json.loads((self.out / "cost.json").read_text(encoding="ascii"))
        whole, _, _ = tool.resolve(self.study_path, probe=False)
        self.assertEqual(tool.check_cost(whole, cost), cost)
        self.assertEqual(set(cost["cells"]), set(fs.CELL_SHORT))
        self.assertEqual(set(cost["cells"]["demo_20mhz"]["sources"]), set(fs.SOURCES))
        self.assertIn("python scripts/further_stage.py run --cost", "\n".join(lines_of(self.out)))

    def test_the_table_of_the_family_states_the_entries_of_earlier_steps_as_not_read_where_their_jobs_are_absent(self):
        record = json.loads((self.out / "source_family.json").read_text(encoding="ascii"))
        self.assertEqual([table["cell"] for table in record["tables"]], list(fs.CELL_SHORT))
        for table in record["tables"]:
            self.assertEqual([entry["source"] for entry in table["entries"]], list(fs.ENTRIES))
            states = {entry["source"]: entry["state"] for entry in table["entries"]}
            self.assertEqual({states[source] for source in fs.SOURCES}, {"decided"})
            for source in (fs.CONTROL_SOURCE, fs.SRS_SOURCE):
                # The kept jobs are the owner's: on a host that holds them the table reads them.
                self.assertIn(states[source], ("not_read", "decided"))

    def test_the_kept_rows_of_the_earlier_steps_are_read_in_the_shape_of_their_records(self):
        kept = self.temp / "kept"
        scored = {"target_present": {"of": 144, "scored": 144, "detected": 143, "missed": 1, "missing": 0},
                  "target_absent": {"of": 144, "scored": 144, "alerts": 5, "quiet": 139, "missing": 0},
                  "area_under_curve": 0.99}
        tally = {"target_present": {"of": 512, "eligible": 512, "skipped": 0, "detected": 480, "missed": 32},
                 "target_absent": {"of": 512, "eligible": 512, "skipped": 0, "alerts": 17, "quiet": 495}}
        for cell, short in fs.CELL_SHORT.items():
            (kept / "controls" / cell).mkdir(parents=True)
            (kept / "baseline" / cell).mkdir(parents=True)
            (kept / "controls" / cell / "stage_controls.json").write_text(json.dumps({"rows": [
                {"id": f"{short}-dd-p8-o2-on-o2", "set": "ws_pusch", "acquisition": {"periods": 8, "window_ms": 36.35},
                 "operating_point": {"common": {"alerts": 5, "of": 144, "allowed": 5}},
                 "seeds": [{"common": {"detection": scored}, "detection": scored}]},
                {"id": f"{short}-dd-p1-o2-on-o2"}]}), encoding="ascii")
            (kept / "baseline" / cell / "rows.json").write_text(json.dumps({"rows": [
                {"id": f"f3-{short}-srs", "set": "ws_srs", "acquisition": {"occasions": 8, "window_ms": 35.03},
                 "made_of": {"area_under_curve": 0.96},
                 "operating_point": {"common": {"alerts": 5, "of": 144, "allowed": 17, "detection": tally}}}]}),
                encoding="ascii")
        study = copy.deepcopy(self.study)
        study["control"]["pusch_dmrs"]["job"] = str(kept / "controls")
        study["control"]["srs"]["job"] = str(kept / "baseline")
        setup = {"study": study, "out": self.temp / "family", "job": self.out / "job", "config": {"mode": "probe"},
                 "plan": tool.resolve(self.study_path, probe=True)[0]}
        setup["out"].mkdir()
        grader = driver.Grader()
        self.assertTrue(driver.run_family(setup, grader), grader.lines)
        self.assertIn("4 kept row(s) of pusch_dmrs and srs read", grader.lines[0])
        record = json.loads((setup["out"] / "source_family.json").read_text(encoding="ascii"))
        first = {entry["source"]: entry for entry in record["tables"][0]["entries"]}
        self.assertEqual(first["pusch_dmrs"]["at_the_common_target"]["detected"], 143)
        self.assertEqual(first["srs"]["at_the_common_target"],
                         {"detected": 480, "target_present": 512, "alerts": 17, "target_absent": 512, "allowed": 17})
        # A kept job that is on the host and does not hold the row fails the case: the table does not guess.
        (kept / "baseline" / "demo_20mhz" / "rows.json").write_text(json.dumps({"rows": []}), encoding="ascii")
        setup["out"] = self.temp / "family-2"
        setup["out"].mkdir()
        grader = driver.Grader()
        self.assertFalse(driver.run_family(setup, grader))
        self.assertIn("FAIL  I-09 family table: a kept job is on this host and its row is not read", grader.lines[0])

    def test_a_source_that_the_pin_cannot_supply_is_a_note_and_a_blocked_row_and_fails_nothing(self):
        out = self.temp / "blocked" / "further_sources"
        out.parent.mkdir()
        double.REFUSE["prs"] = "the validator of the pin refuses it: seeded"
        try:
            status, said = run_driver(["--config", self.config("probe"), "--output-dir", out])
        finally:
            double.REFUSE.clear()
        self.assertEqual(status, 0, said)
        lines = lines_of(out)
        blocked = [line for line in lines if line.startswith("NOTE  I-09 records") and "prs: blocked" in line]
        self.assertEqual(len(blocked), 2)
        self.assertTrue(all("the generator of the pin did not supply it" in line and "seeded" in line for line in blocked))
        self.assertIn("demo_20mhz masks: 5 of 6 sources are staged", "\n".join(lines))
        matrix = json.loads((out / "source_matrix.json").read_text(encoding="ascii"))
        self.assertEqual(sum(row["state"] == "blocked" for row in matrix["rows"]), 2)
        table = json.loads((out / "source_family.json").read_text(encoding="ascii"))["tables"][0]
        self.assertEqual({entry["source"]: entry["state"] for entry in table["entries"]}["prs"], "blocked")

    def test_the_gate_on_a_host_without_the_job_fails_on_its_own_line_and_runs_no_later_case(self):
        out = self.temp / "gate" / "further_sources"
        out.parent.mkdir()
        status, said = run_driver(["--config", self.config("sources"), "--output-dir", out, "--job", self.temp / "no-job"])
        self.assertEqual(status, 1)
        lines = lines_of(out)
        self.assertIn("holds no job of the plan", "\n".join(line for line in lines if line.startswith("FAIL  I-09 job")))
        self.assertIn("FAIL  I-09 records blocked: the case job did not pass: the case was not run", lines)
        grade = json.loads((out / "grade.json").read_text(encoding="ascii"))
        self.assertEqual(grade["judgment"], "fail")
        self.assertTrue(grade["hardware_gate"].startswith("open"))
        self.assertFalse((self.temp / "no-job").exists())

    def test_an_output_directory_that_exists_is_refused(self):
        status, said = run_driver(["--config", self.config("probe"), "--output-dir", self.out])
        self.assertEqual(status, 2)
        self.assertIn("Evidence is never overwritten", said)


if __name__ == "__main__":
    unittest.main()
