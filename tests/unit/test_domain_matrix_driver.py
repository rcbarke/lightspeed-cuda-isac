#!/usr/bin/env python3
"""Unit tests of the job and of the driver of implementation index I-06 (selector domain_matrix).

The configuration, the gate file and the mode --plan are read as they are. The job is run on the
stand-in of tests/unit/domain_matrix_double.py: the receiver is a model there, and everything
after its records is the code of the step, with the accepted tools: the windows of every arm,
scripts/train_cusense.py and scripts/train_presence.py as processes, the scoring of the whole
matrix, and the checks of the driver on what the job left. The stages replay and export of the
tool launch the patched receiver and the native core, and are run by the gate on the hardware.

    python tests/unit/test_domain_matrix_driver.py -v
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import numpy as np
    import torch  # noqa: F401
except ImportError:  # the gate of the step runs where both are
    np = None

from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402

NEEDS = "the job needs NumPy and PyTorch"
CONFIG = ROOT / "configs/integration/domain_matrix.json"
CHECK = ROOT / "configs/integration/domain_matrix_check.json"
GATE = ROOT / "experiments/infocom_ws/gates/i06.json"


def load_driver():
    spec = importlib.util.spec_from_file_location("domain_matrix_driver", ROOT / "tests/integration/domain_matrix.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(np is None, NEEDS)
class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.driver = load_driver()

    def test_the_two_configurations_differ_in_their_mode_alone(self):
        full, check = self.driver.load_config(CONFIG), self.driver.load_config(CHECK)
        self.assertEqual((full["mode"], check["mode"]), ("matrix", "probe"))
        self.assertEqual({key: value for key, value in full.items() if key != "mode"},
                         {key: value for key, value in check.items() if key != "mode"})
        expect = dict(full["expect"])
        half = expect.pop("controls")
        self.assertEqual(expect, {"cells": list(dm.CELL_SHORT), "rows": 33, "pairs": {"F1": 6, "F2": 2}})
        # The same gate closes the half step I-06.5: its study, and the rows and the pairs of one of its cells.
        self.assertEqual(full["controls"], {"study": "experiments/infocom_ws/matrix/controls.json"})
        self.assertEqual((half["rows"], sum(half["by_role"].values()), half["pairs"]),
                         (38, 38, {"F1": 2, "F13": 12, "F14": 9}))

    def test_a_configuration_of_another_step_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            for change in ({"index": "I-05"}, {"mode": "held_out"}, {"expect": {"cells": ["demo_20mhz"]}},
                           {"controls": {"study": "a", "job": "b"}}):
                path.write_text(json.dumps(dict(json.loads(CONFIG.read_text()), **change)))
                with self.assertRaises(self.driver.ConfigError):
                    self.driver.load_config(path)

    def test_the_plan_resolves_in_both_modes_and_launches_nothing(self):
        for path, word in ((CHECK, "mode probe"), (CONFIG, "mode matrix")):
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                status = self.driver.main(["--config", str(path), "--plan"])
            text = said.getvalue()
            self.assertEqual(status, 0, text)
            self.assertIn(word, text)
            # The rows of the delay-Doppler chain realize no cell of I-06 any more: the half step replaces them.
            self.assertIn("20 planned cells name I-06, 20 are realized by the matrix", text)
            self.assertIn("54 planned cells name I-06.5, 54 are realized by its rows", text)
            self.assertIn("nothing was launched or written", text)

    def test_the_plan_of_the_quick_job_is_another_plan_than_that_of_the_job(self):
        tool = self.driver.tool
        full, study, _ = tool.resolve()
        probe, _, _ = tool.resolve(probe=True)
        self.assertNotEqual(full["sha256"], probe["sha256"])
        self.assertEqual((full["seeds"], probe["seeds"]), (study["seeds"], [study["seed_of_record"]]))
        self.assertEqual(full["budget"]["cusense_like"]["optimizer"]["epochs"], 100)
        self.assertEqual(probe["budget"]["cusense_like"]["optimizer"]["epochs"], study["probe"]["epochs"])
        self.assertEqual(tool.default_job(full).name, f"i06-matrix-{full['sha256'][:16]}")
        self.assertEqual(tool.resolve()[0]["sha256"], full["sha256"])
        for cell, item in full["cells"].items():
            shapes = {arm: spec["support"]["subcarriers"] for arm, spec in item["specs"]["cusense_like"].items()}
            self.assertEqual(shapes["o3-deployed"], 2 * shapes["o0"])
            self.assertEqual(len(set(item["spec_sha256"]["cusense_like"].values())), 5)
            self.assertEqual({spec["input"]["entry"] for arm, spec in item["specs"]["cusense_like"].items()
                              if arm != "o3-deployed"}, {"o2_comb"})

    def test_the_gate_file_names_this_step(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["index"], gate["selector"], gate["tickets"]),
                         ("I-06", "domain_matrix", ["S6.7", "S6.5", "S6.2"]))
        for name in gate["unit"] + [gate["driver"]["script"], gate["driver"]["config"], gate["driver"]["check_config"]]:
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertEqual((gate["build"], gate["built"], gate["deployed"], gate["driver"]["holds_host"]),
                         ([], False, False, True))

    def test_a_record_of_the_job_is_never_overwritten_and_an_interrupted_stage_is_set_aside(self):
        tool = self.driver.tool
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cell" / "replay.json"
            tool.write_once(path, {"a": 1})
            with self.assertRaisesRegex(tool.JobError, "never overwritten"):
                tool.write_once(path, {"a": 2})
            self.assertEqual(json.loads(path.read_text()), {"a": 1})
            for number in (1, 2):
                (Path(temporary) / "fits").mkdir()
                self.assertEqual(tool.set_aside(Path(temporary) / "fits").name, f"fits.interrupted-{number}")
            self.assertIsNone(tool.set_aside(Path(temporary) / "fits"))


@unittest.skipIf(np is None, NEEDS)
class ToolDebtTests(unittest.TestCase):
    """What I-06 owed its own tool, paid with I-06.5: the recorded approval, the cost rule and the parity line."""

    @classmethod
    def setUpClass(cls):
        cls.driver = load_driver()
        cls.tool = cls.driver.tool
        cls.plan, cls.study, cls.protocol = cls.tool.resolve()

    def cost_of(self, plan):
        return {"schema": self.tool.COST_SCHEMA, "host": "unit", "hours": 2.1, "bytes": 16 * 10**9, "rule": "a rule",
                "job": {"mode": "matrix", "plan_sha256": plan["sha256"], "binding_sha256": self.tool.binding_of(plan)},
                "cells": {name: {"hours": 1.05, "bytes": 8 * 10**9} for name in plan["cells"]}}

    def test_an_approval_binds_the_study_and_nothing_that_a_host_measured(self):
        tool, plan = self.tool, self.plan
        approval = tool.approval_of(plan, self.cost_of(plan), "Ryan Barker", "reviewed")
        self.assertEqual((approval["schema"], approval["binding_sha256"], approval["cost"]["hours"]),
                         (tool.APPROVAL_SCHEMA, tool.binding_of(plan), 2.1))
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(tool.JobError, "is not approved"):
                tool.check_approval(plan, temporary)
            path = Path(temporary) / tool.APPROVAL
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(approval))
            self.assertEqual(tool.check_approval(plan, temporary)["approved_by"], "Ryan Barker")
            # A set that is traced or not, and where it lies, is a fact of a host: the approval holds on both.
            moved = json.loads(json.dumps(plan))
            for item in moved["cells"].values():
                item.update(set_dir="/elsewhere", set_manifest_sha256="5" * 64)
            tool.check_approval(moved, temporary)
            # A changed budget is another job, and it is approved again.
            changed = json.loads(json.dumps(plan))
            changed["budget_sha256"]["cusense_like"] = "0" * 64
            with self.assertRaisesRegex(tool.JobError, "approved again"):
                tool.check_approval(changed, temporary)
        probe = tool.resolve(probe=True)[0]
        with self.assertRaisesRegex(tool.JobError, "a quick job measures the cost"):
            tool.approval_of(probe, self.cost_of(probe), "Ryan Barker")
        with self.assertRaisesRegex(tool.JobError, "write the cost of this tree first"):
            tool.approval_of(plan, self.cost_of(probe), "Ryan Barker")
        with self.assertRaisesRegex(tool.JobError, "domain-matrix-cost/v2"):
            tool.approval_of(plan, dict(self.cost_of(plan), schema="domain-matrix-cost/v1"), "Ryan Barker")
        with self.assertRaisesRegex(tool.JobError, "names who approved"):
            tool.approval_of(plan, self.cost_of(plan), " ")

    def test_a_start_that_no_approval_covers_launches_nothing_and_leaves_no_directory(self):
        # A study that no record approves: the plan of the tree with another budget.
        plan = json.loads(json.dumps(self.plan))
        plan["budget_sha256"]["cusense_like"] = "0" * 64
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            with self.assertRaisesRegex(self.tool.JobError, "approv"):
                self.tool.run(plan, self.study, self.protocol, job, host_held=True, say=lambda text: None)
            self.assertFalse(job.exists())

    def test_a_cost_is_scaled_from_what_grows(self):
        driver = self.driver
        # Two runs of different size separate the start of a run from its content.
        start, rate = driver.line_of([(144, 14.0), (96, 10.0)])
        self.assertAlmostEqual(start, 2.0)
        self.assertAlmostEqual(rate, 4.0 / 48.0)
        seconds, how = driver.runs_cost([(144, 14.0), (96, 10.0)], [1200] * 20)
        self.assertEqual(how, "two_sizes")
        self.assertAlmostEqual(seconds, 20 * 2.0 + 24000 * 4.0 / 48.0)
        # Runs of one size do not: the whole is scaled, and the figure says that it is an upper estimate.
        seconds, how = driver.runs_cost([(120, 12.0), (120, 12.0)], [1200] * 20)
        self.assertEqual((how, seconds), ("proportional_upper", 2400.0))
        self.assertIsNone(driver.line_of([(144, 10.0), (96, 14.0)]))
        self.assertIsNone(driver.line_of([(144, 10.0)]))
        # A fit of three seconds whose loop took half a second, for 20 times the windows and 33 times the epochs:
        # the loop is scaled and the start of the process is paid once, where the first rule scaled all of it.
        seconds, how = driver.fit_cost(3.0, 0.5, 20.0, 33.0)
        self.assertEqual((how, seconds), ("loop", 2.5 + 0.5 * 660.0))
        self.assertEqual(driver.fit_cost(3.0, None, 20.0, 33.0), (1980.0, "proportional_upper"))
        self.assertEqual(driver.fit_cost(3.0, 4.0, 20.0, 33.0)[1], "proportional_upper")


@unittest.skipIf(np is None, NEEDS)
class JobTests(unittest.TestCase):
    """The stages of the job after the receiver, on the stand-in, and the checks of the driver on what they left."""

    @classmethod
    def setUpClass(cls):
        import domain_matrix_double as double
        cls.double, cls.driver = double, load_driver()
        cls.tool = cls.driver.tool
        cls.root = Path(tempfile.mkdtemp(prefix="i06-unit-"))
        cls.addClassCleanup(shutil.rmtree, cls.root, True)
        cls.job = cls.root / "job"
        cls.cell = double.build_cell(cls.job)
        cls.tool.stage_fit(cls.cell)
        double.stand_in_export(cls.cell)
        cls.matrix = cls.tool.stage_score(cls.cell)
        cls.replay = cls.tool.read_json(cls.cell.record("replay"))

    def setup_of(self, job=None):
        out = Path(tempfile.mkdtemp(prefix="out-", dir=self.root))
        return {"plan": self.cell.plan, "study": self.cell.study, "job": job or self.job, "out": out,
                "config": self.driver.load_config(CONFIG)}

    def graded(self, job=None):
        grader, setup = self.driver.Grader(), self.setup_of(job)
        self.driver.check_cell(setup, grader, self.double.CELL)
        return grader, setup

    def copy_of_job(self):
        where = Path(tempfile.mkdtemp(prefix="job-", dir=self.root)) / "job"
        shutil.copytree(self.job, where)
        return where

    def test_the_control_holds_on_every_opportunity_bit_for_bit(self):
        found = self.replay["control"]["found"]
        self.assertEqual(found["opportunities"], 2 * sum(self.double.PAIRS.values()) * self.double.PERIODS * 3)
        self.assertEqual((found["bit_identical"], found["beyond_tolerance"], found["validity_differs"]),
                         (found["elements"], 0, 0))
        self.assertEqual(self.replay["exports"]["grid_over_comb"], 7)

    def test_every_arm_holds_every_window_of_both_groups(self):
        self.assertTrue(self.replay["same_windows"])
        for role, pairs in self.double.PAIRS.items():
            wanted = 2 * pairs * self.double.PERIODS
            self.assertEqual(self.replay["windows"][role], {"expected": wanted, "complete": wanted})
            for chain, arms in self.replay["samples"].items():
                self.assertEqual(len(arms), 5 if chain == "cusense_like" else 4)
                for entry in arms.values():
                    self.assertEqual((entry[role]["windows"], entry[role]["target_present"]), (wanted, wanted // 2))
        self.assertFalse((self.cell.directory / "parts").exists())
        self.assertEqual(self.replay["producer_steps"]["o0"], [])

    def test_the_fits_are_one_per_arm_and_seed_on_one_budget_and_one_target(self):
        fits = self.tool.read_json(self.cell.record("fit"))
        self.assertEqual(len(fits["fits"]), 9)
        point = fits["operating_point"]
        self.assertEqual((point["negatives"], point["ranked_at_target"]), (6, False))
        self.assertAlmostEqual(point["target"], 5 / 6)
        for fit in fits["fits"]:
            self.assertEqual(fit["threshold"]["target_false_alarm"], point["target"])
            self.assertEqual(fit["budget_sha256"], self.cell.plan["budget_sha256"][fit["chain"]])
            self.assertTrue((self.cell.directory / fit["directory"] / "freeze.json").is_file())
        self.assertEqual(len({fit["artifact_sha256"] for fit in fits["fits"]}), 9)

    def test_the_matrix_is_whole_and_its_pairs_are_covered(self):
        counts = self.matrix["counts"]
        self.assertEqual((counts["rows"], counts["by_family"]), (33, {"F1": 6, "F2": 2}))
        self.assertEqual(counts["by_role"], {"F1": 8, "F2": 2, "exploratory": 22, "deployed_entry": 1})
        self.assertEqual(len(counts["cells_realized"]), 15)
        for pair in self.matrix["pairs"]:
            self.assertEqual((pair["coverage"]["paired"], pair["coverage"]["of"]), (12, 12))
        for row in self.matrix["rows"]:
            if row["trained_on"] == row["tested_on"]:
                self.assertLessEqual(abs(row["seeds"][0]["frozen_minus_recomputed"]), 1e-4, row["id"])
            self.assertEqual(row["group"], "validation")
        deployed = [row for row in self.matrix["rows"] if row["role"] == "deployed_entry"]
        self.assertEqual(deployed[0]["cells"], ["f5-20-native", "f5-20-reference"])
        self.assertTrue(deployed[0]["predictor"]["deployed"])
        registry = self.tool.read_json(self.cell.directory / self.tool.REGISTRY_FILE)
        self.assertEqual(registry["counts"]["artifacts"], 9)
        self.assertEqual([item["id"] for item in registry["artifacts"] if item.get("engine")],
                         [f"ws-20-cnn-o3-deployed-s{self.double.SEED}"])

    def test_a_complete_job_is_resumed_without_a_launch(self):
        said = []
        status = self.tool.run(self.cell.plan, self.cell.study, self.cell.protocol, self.job, host_held=True,
                               say=said.append)
        self.assertEqual(status, 0)
        self.assertEqual(len(said), 4)
        self.assertTrue(all(": done (" in line for line in said), said)
        other = dict(self.cell.plan, sha256="0" * 64)
        with self.assertRaisesRegex(self.tool.JobError, "a directory of its own"):
            self.tool.run(other, self.cell.study, self.cell.protocol, self.job, host_held=True, say=said.append)

    def test_the_driver_passes_every_check_of_the_cell_and_copies_its_records(self):
        grader, setup = self.graded()
        self.assertEqual([line for line in grader.lines if line.startswith("FAIL")], [])
        self.assertEqual(len(grader.results), 10)
        self.assertEqual(sorted(path.name for path in (setup["out"] / self.double.CELL).iterdir()),
                         sorted(self.driver.COPIED))

    def test_the_seeded_faults_of_the_card_are_refused_on_the_rows_of_the_run(self):
        grader, setup = self.driver.Grader(), self.setup_of()
        setup["matrices"] = {self.double.CELL: self.matrix}
        self.driver.run_refusals(setup, grader)
        self.assertEqual([line for line in grader.lines if line.startswith("FAIL")], [])
        self.assertEqual(len(grader.results), 9)
        text = "\n".join(grader.lines)
        for word in ("shares its noise", "shares its grant", "slot alone", "derived from o0_reference", "'held_out'",
                     "backend that produced it", "2 of 3"):
            self.assertIn(word, text)

    def test_a_changed_logit_fails_the_recount(self):
        job = self.copy_of_job()
        path = job / self.double.CELL / "scores" / "cusense_like" / "o2" / f"seed-{self.double.SEED}.json"
        scores = json.loads(path.read_text())
        scores["tested"]["o3"]["logits"][0] += 50.0
        path.write_text(json.dumps(scores))
        grader, _ = self.graded(job)
        failed = [item["check"] for item in grader.failed()]
        self.assertEqual(failed, [f"{self.double.CELL} recount"])

    def test_a_changed_sample_file_and_a_changed_artifact_fail_the_fits(self):
        job = self.copy_of_job()
        where = job / self.double.CELL
        with (where / "samples" / "delay_doppler" / "o1" / "validation.jsonl").open("a") as stream:
            stream.write("\n")
        weights = next((where / "fits" / "cusense_like" / "o0").glob("seed-*/artifact/weights.f32"))
        data = bytearray(weights.read_bytes())
        data[0] ^= 1
        weights.write_bytes(bytes(data))
        grader, _ = self.graded(job)
        failed = {item["check"]: item["detail"] for item in grader.failed()}
        self.assertEqual(list(failed), [f"{self.double.CELL} fits"])
        self.assertIn("2 problems", failed[f"{self.double.CELL} fits"])

    def test_the_parity_line_states_the_decisions_it_compared_and_those_that_differ(self):
        job = self.copy_of_job()
        path = job / self.double.CELL / "runtime_parity.json"
        parity = json.loads(path.read_text())
        parity["captures"]["validation-00"] = {
            "problems": [], "decisions": {"compared": 2304, "agree": 2303, "flips": 1},
            "flips": [{"window": "1/00/7", "margin": 0.0, "within_tolerance": True}]}
        path.write_text(json.dumps(parity))
        grader, _ = self.graded(job)
        self.assertEqual(grader.failed(), [])
        line = next(line for line in grader.lines if f"{self.double.CELL} parity" in line)
        self.assertIn("2304 decisions compared, 1 of them differ between the two runtimes, 1 of those at the threshold",
                      line)

    def test_a_control_beyond_its_tolerance_and_a_missing_latency_fail_their_checks(self):
        job = self.copy_of_job()
        where = job / self.double.CELL
        replay = json.loads((where / "replay.json").read_text())
        replay["control"]["found"]["beyond_tolerance"] = 3
        (where / "replay.json").write_text(json.dumps(replay))
        parity = json.loads((where / "runtime_parity.json").read_text())
        parity["latency"]["problem"] = "the sensor was not warm in time"
        parity["problems"] = 1
        parity["captures"]["validation-00"]["problems"] = ["a decision flipped"]
        (where / "runtime_parity.json").write_text(json.dumps(parity))
        grader, _ = self.graded(job)
        self.assertEqual([item["check"] for item in grader.failed()],
                         [f"{self.double.CELL} {name}" for name in ("control", "parity", "recorded")])


if __name__ == "__main__":
    unittest.main()
