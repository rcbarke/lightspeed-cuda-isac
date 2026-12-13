#!/usr/bin/env python3
"""Unit tests of the job and of the driver of implementation index I-14 (selector causal_encoders).

The configuration, the gate file and the mode --plan are read as they are. The job is run on the
stand-in of tests/unit/causal_encoders_double.py: the fixture adapter and the receiver are models
there, and everything around them is the code of the step: the grants of every block range, the
history stream on every record, scripts/train_context.py as a process, the export, the scoring,
and the checks of the driver on what the job left. The stages grants, replay and function of
the tool launch the adapter and the patched receiver, and are run by the gate on the hardware.

No case of this module depends on the job of the tree, on the kept job of an earlier step or on
the approval: each holds before the job ran and after it, on a host that holds those and on one
that does not. A case that needs one of them names a directory of its own.

    python tests/unit/test_causal_encoders_driver.py -v
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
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

from ocudu_cuda_isac.evaluation import context_matrix as cm  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402

NEEDS = "the job needs NumPy and PyTorch"
CONFIG = ROOT / "configs/integration/causal_encoders.json"
CHECK = ROOT / "configs/integration/causal_encoders_check.json"
GATE = ROOT / "experiments/infocom_ws/gates/i14.json"


def load_driver():
    spec = importlib.util.spec_from_file_location("causal_encoders_driver", ROOT / "tests/integration/causal_encoders.py")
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
        self.assertEqual((full["mode"], check["mode"]), ("context", "probe"))
        self.assertEqual({key: value for key, value in full.items() if key != "mode"},
                         {key: value for key, value in check.items() if key != "mode"})
        expect = full["expect"]
        self.assertEqual((expect["rows"], expect["by_role"], expect["pairs"], expect["fits"]),
                         (15, {"F12": 10, "reference": 5}, 5, 7))
        self.assertEqual(expect["cells"], list(cm.CELL_SHORT))
        # The probe runs every case of the gate and one more, which writes the cost.
        self.assertEqual(self.driver.CASES["context"], ("study", "job", "records", "refusals"))
        self.assertEqual(self.driver.CASES["probe"], self.driver.CASES["context"] + ("cost",))
        with tempfile.TemporaryDirectory() as scratch:
            wrong = Path(scratch) / "wrong.json"
            wrong.write_text(json.dumps(dict(full, mode="matrix")))
            with self.assertRaises(self.driver.ConfigError):
                self.driver.load_config(wrong)
            wrong.write_text(json.dumps(dict(full, expect=dict(expect, cells=["demo_20mhz"]))))
            with self.assertRaises(self.driver.ConfigError):
                self.driver.load_config(wrong)

    def test_the_gate_file_names_the_modules_the_driver_and_the_tickets_of_the_step(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["schema"], gate["index"], gate["selector"]), ("ws-gate/v1", "I-14", "causal_encoders"))
        self.assertEqual(gate["tickets"], ["S6.5", "S6.4", "S6.7"])
        self.assertEqual(gate["accepts"], "BUILD ACCEPTED")
        self.assertIn("tests/unit/test_causal_encoders_driver.py", gate["unit"])
        self.assertIn("tests/unit/test_ws_protocol.py", gate["unit"])
        # The step adds modules to the sensing package, so its gate runs the module that holds the import rule of
        # that package on every host: the frozen test of the rule answers only on a host without the libraries.
        self.assertIn("tests/unit/test_template_control.py", gate["unit"])
        for name in gate["unit"] + [gate["driver"]["script"], gate["driver"]["config"], gate["driver"]["check_config"]]:
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertEqual((gate["driver"]["output"], gate["driver"]["holds_host"], gate["build"]),
                         ("causal_encoders", True, []))
        self.assertEqual((gate["documents"], gate["built"], gate["deployed"]), (True, False, False))
        for text in (gate["title"], gate["closes"]):
            self.assertTrue(text.isascii() and "\n" not in text)

    def test_the_mode_plan_resolves_both_configurations_and_launches_nothing(self):
        for path, mode in ((CHECK, "probe"), (CONFIG, "context")):
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                status = self.driver.main(["--config", str(path), "--plan"])
            text = said.getvalue()
            self.assertEqual(status, 0, text)
            self.assertIn(f"causal_encoders: the plan resolves in the mode {mode}", text)
            self.assertIn("nothing was launched or written", text)
            self.assertIn("cell list: 12 planned cells name I-14, 6 are realized by the rows of a build", text)
            self.assertIn("inner blocks 10 to 33, 288 subcarriers from 120, 144 pilots per DM-RS symbol", text)
            self.assertIn("seen: full, inner, full_inner, full_skip2; held out: low_high, narrow, inner_skip1, random", text)
            self.assertTrue(text.isascii())
        # Without an output directory the driver runs nothing.
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
            self.driver.main(["--config", str(CONFIG)])
        self.assertEqual(caught.exception.code, 2)

    def test_a_run_of_several_sizes_costs_a_start_and_a_rate(self):
        driver = self.driver
        self.assertEqual(driver.line_of([(100, 12.0), (300, 32.0)]), (2.0, 0.1))
        self.assertIsNone(driver.line_of([(100, 12.0), (100, 13.0)]))
        self.assertIsNone(driver.line_of([(100, 12.0)]))
        seconds, how = driver.runs_cost([(100, 12.0), (300, 32.0)], [1000, 1000, 500])
        self.assertEqual((round(seconds, 6), how), (3 * 2.0 + 0.1 * 2500, "two_sizes"))
        seconds, how = driver.runs_cost([(100, 12.0), (100, 12.0)], [1000])
        self.assertEqual((round(seconds, 6), how), (120.0, "proportional_upper"))
        self.assertEqual(driver.fit_cost(10.0, 4.0, 5.0, 2.0), (6.0 + 4.0 * 10.0, "loop"))
        self.assertEqual(driver.fit_cost(10.0, None, 5.0, 2.0), (100.0, "proportional_upper"))
        # A fit that states its parts: 2 s paid once, 3 s that grow with the histories, a loop of 100 epochs of
        # 10 steps at 0.01 s where it was steady, and 4 s of scoring that grow with the validation histories.
        fit = {"seconds": 12.0, "windows": {"training": 256, "validation": 192},
               "phases": {"read": 1.0, "frames": 2.0, "fit": 3.0, "score": 2.5, "reload": 1.5},
               "fit": {"seconds": 2.9, "epochs": 12, "steady": {"seconds_per_step": 0.01}}}
        seconds, how = driver.job_fit_cost(fit, {"training": 10.0, "validation": 5.0}, 100, 256)
        both = (2560 + 960) / (256 + 192)
        self.assertEqual(how, "steady_rate")
        self.assertAlmostEqual(seconds, 2.0 + 3.0 * both + 100 * 10 * 0.01 + 4.0 * 5.0)
        self.assertEqual(driver.job_fit_cost(dict(fit, phases=None), {"training": 10.0, "validation": 5.0}, 120, 256)[1],
                         "loop")


@unittest.skipIf(np is None, NEEDS)
class ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import context_matrix as tool

        cls.tool = tool
        cls.plan, cls.study, cls.protocol = tool.resolve()
        cls.probe = tool.resolve(probe=True)[0]

    def test_the_plan_names_the_patterns_the_window_of_i06_and_seven_fits_per_cell(self):
        tool, plan = self.tool, self.plan
        self.assertEqual((plan["schema"], plan["index"], plan["mode"]), ("ws-context-job/v1", "I-14", "context"))
        self.assertEqual(plan["seeds"], [20261213, 20261214, 20261215])
        self.assertEqual(list(plan["patterns"]), list(cm.PATTERNS))
        self.assertEqual(plan["patterns"], {name: record["sha256"] for name, record in cm.patterns_of(self.study).items()})
        self.assertEqual(plan["sha256"], dm.sha256_of({key: value for key, value in plan.items() if key != "sha256"}))
        for cell, item in plan["cells"].items():
            self.assertEqual(item["pairs"], {"training": 360, "validation": 144, "held_out": 72, "reserve": 36})
            self.assertEqual((item["history"], len(item["conditioning"]["names"])), (3, 11))
            self.assertEqual(item["spec"]["spec_id"], f"ws-{item['short']}-cnn-o3-deployed")
            self.assertEqual(item["spec"]["support"]["subcarriers"], item["subcarriers"])
        self.assertEqual(plan["cells"]["demo_20mhz"]["ranges"]["inner"],
                         {"first_block": 10, "blocks": 24, "first_subcarrier": 120, "subcarriers": 288,
                          "pilots_per_dmrs_symbol": 144})
        jobs = tool.fit_jobs(plan, "20")
        self.assertEqual(len(jobs), 7)
        self.assertEqual([job[4] for job in jobs if job[3] == "spread"], ["ws-20-gru-mask_time_state-s20261213-again"])
        self.assertEqual(sorted({(job[1], job[2]) for job in jobs if job[3] == "arm"}),
                         sorted((entry, seed) for entry in cm.ENTRIES for seed in plan["seeds"]))
        # Each entry is replayed under the four seen patterns: 176 granted opportunities where I-06 replayed 48.
        self.assertEqual(tool.opportunities_of(plan, "demo_20mhz", 1), 176)
        self.assertEqual(tool.default_job(plan).name, f"i14-context-{plan['sha256'][:16]}")

    def test_a_quick_job_is_one_seed_a_few_entries_and_a_few_epochs_of_the_same_study(self):
        probe, plan = self.probe, self.plan
        self.assertEqual((probe["mode"], probe["seeds"], probe["seed_of_record"]), ("probe", [20261213], 20261213))
        self.assertEqual(probe["take"], self.study["probe"]["entries"])
        self.assertEqual(probe["budget"]["optimizer"]["epochs"], self.study["probe"]["epochs"])
        self.assertEqual(probe["budget"]["model"], plan["budget"]["model"])
        self.assertEqual((probe["patterns"], probe["study"]), (plan["patterns"], plan["study"]))
        self.assertEqual(len(self.tool.fit_jobs(probe, "20")), 3)
        self.assertNotEqual(self.tool.binding_of(probe), self.tool.binding_of(plan))

    def test_a_stage_of_the_job_is_launched_under_a_recorded_approval_of_its_cost(self):
        tool, plan = self.tool, self.plan
        cost = {"schema": tool.COST_SCHEMA, "host": "unit", "hours": 9.5, "bytes": 40_000_000_000, "rule": "a unit cost",
                "job": {"binding_sha256": tool.binding_of(plan)},
                "cells": {cell: {"hours": 4.75, "bytes": 20_000_000_000} for cell in plan["cells"]}}
        approval = tool.approval_of(plan, cost, "Ryan Barker")
        self.assertEqual((approval["schema"], approval["approved_by"], approval["binding_sha256"]),
                         (tool.APPROVAL_SCHEMA, "Ryan Barker", tool.binding_of(plan)))
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            with self.assertRaises(tool.JobError) as caught:
                tool.check_approval(plan, root)
            self.assertIn("the cost of this job is not approved", str(caught.exception))
            (root / tool.APPROVAL).parent.mkdir(parents=True)
            (root / tool.APPROVAL).write_text(json.dumps(approval))
            self.assertEqual(tool.check_approval(plan, root)["approved_by"], "Ryan Barker")
            # A changed study is approved again: the approval binds the study, its budget, its patterns and its sets.
            changed = dict(plan, patterns=dict(plan["patterns"], random="0" * 64))
            with self.assertRaises(tool.JobError) as caught:
                tool.check_approval(changed, root)
            self.assertIn("A changed job is reviewed and approved again", str(caught.exception))
            # The state of a set on a disk and a measured time change no approval.
            moved = json.loads(json.dumps(plan))
            moved["cells"]["demo_20mhz"]["set_manifest_sha256"] = "5" * 64
            self.assertEqual(tool.binding_of(moved), tool.binding_of(plan))
            # A start that no approval covers launches nothing and leaves no directory behind.
            with self.assertRaises(tool.JobError):
                tool.run(dict(plan, budget_sha256="0" * 64), self.study, self.protocol, root / "job", host_held=True)
            self.assertFalse((root / "job").exists())
        for wrong, words in ((dict(cost, schema="other"), "an approval names a"),
                             (dict(cost, job={"binding_sha256": "0" * 64}), "write the cost of this tree first")):
            with self.assertRaises(tool.JobError) as caught:
                tool.approval_of(plan, wrong, "Ryan Barker")
            self.assertIn(words, str(caught.exception))
        with self.assertRaises(tool.JobError) as caught:
            tool.approval_of(self.probe, cost, "Ryan Barker")
        self.assertIn("a quick job measures the cost and is not approved", str(caught.exception))

    def test_the_pattern_records_of_the_tree_are_written_once_from_the_study(self):
        tool = self.tool
        self.assertEqual(tool.write_patterns(self.study, check=True), [(name, "unchanged") for name in cm.PATTERNS])
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            self.assertEqual(tool.write_patterns(self.study, root, check=True), [(name, "missing") for name in cm.PATTERNS])
            self.assertEqual(tool.write_patterns(self.study, root), [(name, "written") for name in cm.PATTERNS])
            self.assertEqual(tool.write_patterns(self.study, root), [(name, "unchanged") for name in cm.PATTERNS])
            self.assertEqual(tool.patterns_of(self.study, root), cm.patterns_of(self.study))
            # A changed study does not overwrite a record, and the plan of a tree with another record is refused.
            other = json.loads(json.dumps(self.study))
            other["patterns"]["random"]["rule"]["seed"] += 1
            self.assertEqual(dict(tool.write_patterns(other, root))["random"], "differs")
            with self.assertRaises(tool.JobError) as caught:
                tool.patterns_of(other, root)
            self.assertIn("a changed pattern is another record", str(caught.exception))
            tool.pattern_path("narrow", root).unlink()
            with self.assertRaises(tool.JobError) as caught:
                tool.patterns_of(self.study, root)
            self.assertIn("python scripts/context_matrix.py patterns", str(caught.exception))

    def test_the_reference_entry_is_read_from_the_accepted_job_of_i06_and_no_other(self):
        tool = self.tool
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            self.assertEqual(tool.source_of(self.study, root / "absent"), (root / "absent", None))
            (root / "job.json").write_text(json.dumps({"plan": {"mode": "matrix", "sha256": "0" * 64}}))
            with self.assertRaises(tool.JobError) as caught:
                tool.source_of(self.study, root)
            self.assertIn("does not hold the accepted job of I-06 of the plan dc4bc8fc82e64f67", str(caught.exception))
            changed = json.loads(json.dumps(self.study))
            changed["job_of"]["study_sha256"] = "1" * 64
            with self.assertRaises(tool.JobError) as caught:
                tool.source_of(changed, root / "absent")
            self.assertIn("it is not edited", str(caught.exception))
            # A stage runs after the stages before it, and a job in another directory is another job.
            with self.assertRaises(tool.JobError) as caught:
                tool.run(self.probe, self.study, self.protocol, root / "job", host_held=True, only_stages=["score"],
                         source=root / "absent", only_cells=["demo_20mhz"])
            self.assertIn("the stage score needs the record of the stage grants first", str(caught.exception))
            with self.assertRaises(tool.JobError) as caught:
                tool.run(dict(self.probe, sha256="2" * 64), self.study, self.protocol, root / "job", host_held=True,
                         only_stages=["score"], source=root / "absent")
            self.assertIn("a changed study runs in a directory of its own", str(caught.exception))


@unittest.skipIf(np is None, NEEDS)
class JobTests(unittest.TestCase):
    """The stages fit, export and score on the stand-in of one cell, and the checks of the driver on what they leave."""

    @classmethod
    def setUpClass(cls):
        import causal_encoders_double as double
        import context_matrix as tool

        cls.tool, cls.double, cls.driver = tool, double, load_driver()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.said = []
        cls.cell = double.build_cell(cls.root, say=cls.said.append)
        for stage in ("fit", "export", "score"):
            tool.RUNNERS[stage](cls.cell)
        cls.where = cls.root / "job" / double.CELL

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setup_of(self, name):
        out = self.root / name
        out.mkdir()
        return {"config": self.driver.load_config(CHECK), "out": out, "plan": self.cell.plan, "study": self.cell.study,
                "protocol": self.cell.protocol, "job": self.root / "job"}

    def graded(self, name):
        setup, grader = self.setup_of(name), self.driver.Grader()
        self.driver.check_cell(setup, grader, self.double.CELL)
        return setup, grader

    def test_every_stage_leaves_its_record_and_the_checks_of_the_driver_pass_on_them(self):
        tool = self.tool
        for stage in tool.STAGES:
            self.assertTrue(self.cell.record(stage).is_file(), stage)
        setup, grader = self.graded("pass")
        self.assertEqual(grader.failed(), [], "\n".join(grader.lines))
        checks = [item["check"] for item in grader.results]
        self.assertEqual(checks, [f"demo_20mhz {name}" for name in (
            "grants", "decodes", "placement", "histories", "samples", "held-out patterns", "fits", "thresholds", "export",
            "rows", "recount", "registry")])
        text = "\n".join(grader.lines)
        self.assertTrue(text.isascii())
        self.assertTrue(all("\n" not in line for line in grader.lines))
        self.assertIn("24 grants: the ranges inner, low, high, narrow in the slots [7, 8, 9, 17, 18, 19]", text)
        self.assertIn("transport blocks of 4992 bits (high), 4608 bits (inner), 4736 bits (low), 2280 bits (narrow)", text)
        self.assertIn("under full_skip2 every window holds two records 1.0 ms apart, where a whole burst holds three at "
                      "[0.5] ms", text)
        self.assertIn("15 rows through their checker: 10 of family F12", text)
        self.assertIn("5 pairs that each vary conditioning and nothing else", text)
        self.assertIn("A quick check reads a few entries and holds no arm to its floor", text)
        self.assertIn("the background-alone row is 20-control-template_delay-o3-deployed of I-06.5", text)
        self.assertIn("each arm alone on the Python reference", text)
        self.assertIn("It is no latency of the native core and is not graded", text)
        for name in self.driver.COPIED:
            self.assertTrue((setup["out"] / f"demo_20mhz.{name}").is_file(), name)
        # The unit vectors of the card, seeded into the rows of this run, are each refused.
        refusals = self.driver.Grader()
        self.assertTrue(self.driver.run_refusals(setup, refusals), "\n".join(refusals.lines))
        self.assertEqual(len(refusals.results), 12)
        said = "\n".join(refusals.lines)
        for words in ("under the pattern low_high", "were fitted on different seeds", "were fitted on different budgets",
                      "read different histories", "were not formed from the same split", "it is an arm of no pair",
                      "is no input of this decision", "admission is by time mark"):
            self.assertIn(words, said)

    def test_the_matrix_of_the_cell_states_its_patterns_its_counts_its_rows_and_its_reference(self):
        tool = self.tool
        matrix = tool.read_json(self.cell.record("score"))
        self.assertEqual((matrix["schema"], matrix["index"], matrix["graded"], matrix["held_out_entries_read"]),
                         (cm.MATRIX_SCHEMA, "I-14", False, 0))
        self.assertEqual(set(matrix["patterns"]), set(cm.PATTERNS))
        for name, item in matrix["patterns"].items():
            self.assertEqual(item["sha256"], self.cell.plan["patterns"][name])
            self.assertEqual(set(item["eligible"]), {"training", "validation", "held_out", "reserve"})
            self.assertEqual(list(item["replayed"]), [cm.FIXTURE_GROUP] if name in cm.HELD_OUT else ["training",
                                                                                                    "validation"])
        full = matrix["patterns"]["full"]["eligible"]
        self.assertEqual((full["validation"]["windows"], full["held_out"]["target_absent"]),
                         ({"of": 2304, "eligible": 2304, "without_a_grant": 0}, {"of": 576, "eligible": 576}))
        by_id = {row["id"]: row for row in matrix["rows"]}
        self.assertEqual(len(by_id), 15)
        arm, control, reference = (by_id[f"f12-20-{name}-seen"] for name in ("mask_time_state", "none", "reference"))
        self.assertEqual((arm["model"], arm["conditioning"], arm["cells"]), ("gru", "mask_time_state",
                                                                             ["f12-20-mask_time_state-seen"]))
        self.assertEqual((arm["history"], arm["inputs"], arm["budget"], arm["operating_point"]),
                         (control["history"], control["inputs"], control["budget"], control["operating_point"]))
        self.assertEqual(arm["history"]["spec_sha256"], self.cell.item["spec_sha256"])
        # 3 validation pairs, both members, 8 periods, 4 seen patterns: 192 windows, half of them target-present.
        seed = arm["seeds"][0]
        self.assertEqual((seed["detection"]["target_present"]["of"], seed["detection"]["target_absent"]["of"]), (96, 96))
        self.assertEqual(seed["threshold"]["negatives"], 96)
        self.assertAlmostEqual(seed["frozen_minus_recomputed"], 0.0, places=6)
        self.assertEqual(sorted(seed["by_records"]), ["2", "3"])
        self.assertEqual(sum(tally[1] + tally[3] for tally in seed["by_records"].values()), 192)
        self.assertEqual(sorted(seed["by_condition"]["snr_db"]), ["20.0", "30.0"])
        self.assertEqual(by_id["f12-20-none-full_skip2"]["seeds"][0]["detection"]["target_present"]["of"], 24)
        self.assertEqual(by_id["f12-20-none-full_skip2"]["cells"], [])
        # The reference row is the CNN of the kept job at its frozen threshold, and its own stream answers only
        # the windows that hold every slot on a frame that is filled.
        self.assertEqual((reference["role"], reference["chain"], reference["model"], reference["conditioning"],
                          reference["floor"], reference["labels"]),
                         ("reference", "cusense_like", "cusense_cnn", None, None, ["reference"]))
        self.assertEqual([item["seed"] for item in reference["seeds"]], list(self.double.REFERENCE_SEEDS))
        answers = reference["seeds"][0]["accepted_stream"]["answers"]
        self.assertEqual({name: found["target_present"] + found["target_absent"] for name, found in answers.items()},
                         {"ok": 96, "gap": 48, "invalid": 48})
        skipped = by_id["f12-20-reference-full_skip2"]["seeds"][0]["accepted_stream"]
        self.assertEqual((skipped["detection"]["target_present"]["scored"], skipped["detection"]["target_present"]["missing"]),
                         (0, 24))
        self.assertEqual(matrix["reference"]["artifacts"], {str(item["seed"]): item["artifact_sha256"]
                                                            for item in reference["seeds"]})
        self.assertEqual(matrix["background_alone"]["statistic"], "template_delay")
        # One pair per scope, each with its paired difference by seed and the spread of two fits of one seed.
        self.assertEqual([pair["scope"] for pair in matrix["pairs"]], [cm.SEEN_SCOPE] + list(cm.SEEN))
        for pair in matrix["pairs"]:
            self.assertEqual((pair["family"], pair["varies"], len(pair["differences"])), ("F12", "conditioning", 1))
            self.assertEqual(pair["coverage"]["paired"], pair["coverage"]["of"])
            self.assertIsInstance(pair["exceeds_spread"], bool)
        # Two fits of one seed on the CPU of one host are the same fit: their spread is zero, and no difference exceeds
        # a spread that was not measured larger.
        self.assertTrue(matrix["spread"][cm.SEEN_SCOPE]["weights_equal"])
        self.assertEqual(matrix["spread"][cm.SEEN_SCOPE]["decisions_that_differ"], 0)

    def test_both_arms_are_exported_once_and_what_refused_an_engine_is_listed(self):
        tool = self.tool
        export = tool.read_json(self.cell.record("export"))
        registry = tool.read_json(self.where / tool.REGISTRY_FILE)
        self.assertEqual(sorted(export["arms"]), sorted(cm.ENTRIES))
        for entry, facts in export["arms"].items():
            path = self.where / facts["directory"] / "model.onnx"
            self.assertEqual(tool.digest(path), facts["onnx"]["sha256"])
            self.assertEqual(facts["onnx"]["inputs"], {"frames": [1, 3, 4, 612], "mask": [1, 3, 612],
                                                       "context": [1, 3, 11], "present": [1, 3]})
            self.assertIsNone(facts["onnx_runtime"]["problem"])
            self.assertLessEqual(facts["onnx_runtime"]["largest_logit_difference"], 1e-4)
            self.assertEqual(facts["native_core"]["route"], "sense_engine of Sprint 3.6")
            self.assertTrue(facts["native_core"]["built"] or facts["native_core"]["said"])
            self.assertTrue(facts["tensorrt"]["built"] or facts["tensorrt"]["problem"])
            self.assertIs(facts["accuracy_alone"], not facts["native_core"]["built"])
            # Each arm is timed alone on the reference runtime, under the label that a latency of that runtime carries.
            alone = facts["alone"]
            self.assertEqual((alone["problem"], alone["runtime"], alone["label"]), (None, "reference", "reference_runtime"))
            self.assertEqual((alone["histories"], alone["infer_us"]["count"], alone["frontend_us"]["count"]), (48, 48, 48))
            self.assertGreater(alone["infer_us"]["p50"], 0)
        self.assertEqual(sorted((item["conditioning"], item["role"]) for item in registry["artifacts"]),
                         [("mask_time_state", "arm"), ("mask_time_state", "spread"), ("none", "arm")])
        self.assertEqual(sum("export" in item for item in registry["artifacts"]), 2)
        self.assertEqual(cm.check_registry(registry)["by_arm"], {"mask_time_state": 1, "none": 1})

    def test_a_record_that_was_altered_fails_the_check_that_reads_it(self):
        tool = self.tool

        def failing(name, path, edit):
            """The checks that fail after one edit of one file, which is restored."""
            before = path.read_bytes()
            try:
                edit(path)
                _, grader = self.graded(name)
            finally:
                path.write_bytes(before)
            return [item["check"] for item in grader.failed()]

        def flip(path):
            data = bytearray(path.read_bytes())
            data[len(data) // 2] ^= 1
            path.write_bytes(bytes(data))

        def rewrite(change):
            def edit(path):
                record = json.loads(path.read_text())
                change(record)
                path.write_text(json.dumps(record))
            return edit

        def fewer_detected(record):
            record["rows"][0]["seeds"][0]["detection"]["target_present"]["detected"] -= 1

        def misplaced(record):
            record["placement"].update(faults=1, at_offset=record["placement"]["at_offset"] - 1)

        def undecoded(record):
            record["patterns"]["narrow"]["decodes"]["decoded"] -= 1

        def one_arm(record):
            record["artifacts"] = [item for item in record["artifacts"] if item["conditioning"] != "none"]

        self.assertEqual(failing("flip", self.where / "samples" / "validation" / "full.values.c64", flip),
                         ["demo_20mhz samples"])
        self.assertEqual(failing("recount", self.cell.record("score"), rewrite(fewer_detected)), ["demo_20mhz recount"])
        self.assertEqual(failing("placement", self.cell.record("replay"), rewrite(misplaced)), ["demo_20mhz placement"])
        self.assertEqual(failing("function", self.cell.record("function"), rewrite(undecoded)),
                         ["demo_20mhz held-out patterns"])
        self.assertEqual(failing("registry", self.where / tool.REGISTRY_FILE, rewrite(one_arm)), ["demo_20mhz registry"])
        store = Path(tool.read_json(self.cell.record("grants"))["grants"][0]["store"]) / "x.npy"
        self.assertEqual(failing("grants", store, flip), ["demo_20mhz grants"])
        # In the mode of the gate the floor of rule 14 is a condition of an arm.
        setup, grader = self.setup_of("floor"), self.driver.Grader()
        setup["plan"] = dict(self.cell.plan, mode="context")
        self.driver.check_cell(setup, grader, self.double.CELL)
        self.assertIn("demo_20mhz floors", [item["check"] for item in grader.results])
        self.assertNotIn("demo_20mhz floors", [item["check"] for item in grader.failed()])

    def test_the_cost_of_the_job_is_written_from_what_a_quick_job_measured_and_binds_its_approval(self):
        from ocudu_cuda_isac.episodes import context_matrix as evaluator

        tool, double = self.tool, self.double
        setup, grader = self.setup_of("cost"), self.driver.Grader()
        setup["plan"] = dict(self.cell.plan, cells={double.CELL: self.cell.plan["cells"][double.CELL]})
        # The estimate is held against the kept job of I-06, and without a named directory the driver looks where a host
        # keeps that job: a host that ran I-06 holds it and a development host does not. The case names the stand-in
        # of that job, which holds no replay, so that it reads no job of the tree (rules 24 and 43 of the testing page).
        setup["source_arg"] = self.cell.source[0]
        original = evaluator.table_of
        # The set of the job is not traced on a development host: its split is stood in for, by its counts.
        evaluator.table_of = lambda *unused: (double.table_of({"training": 360, "validation": 144}), None)
        try:
            self.assertTrue(self.driver.run_cost(setup, grader), "\n".join(grader.lines))
        finally:
            evaluator.table_of = original
        cost = tool.read_json(setup["out"] / "cost.json")
        full = tool.resolve()[0]
        self.assertEqual((cost["schema"], cost["job"]["mode"], cost["job"]["binding_sha256"]),
                         (tool.COST_SCHEMA, "context", tool.binding_of(full)))
        found = cost["cells"][double.CELL]
        # 504 pairs under the four seen patterns, both members: 176 granted opportunities for each pair.
        self.assertEqual(found["opportunities"], {"probe": 1232, "job": 504 * 176})
        self.assertEqual(found["runs"]["probe"], 12)
        self.assertEqual(sorted(found["seconds"]), ["fits", "function", "grants", "histories", "replay", "score"])
        self.assertEqual((found["scaled_by"]["replay"], found["scaled_by"]["grants"]), ("two_sizes", "once"))
        # A fit is scaled part by part: its loop by the steps of the job at the rate of a steady step.
        self.assertEqual(found["scaled_by"]["fits"], "steady_rate")
        self.assertIsNone(found["accepted_replay_of_i06"])   # the stand-in of that job holds no replay to compare with
        self.assertIn("is not on this host to hold the estimate against", grader.lines[0])
        self.assertGreater(cost["hours"], 0)
        self.assertGreater(found["bytes"], found["probe_bytes"])
        self.assertIn("python scripts/context_matrix.py approve --cost FILE --by NAME", grader.lines[0])
        approval = tool.approval_of(full, cost, "Ryan Barker", "a unit approval")
        self.assertEqual((approval["cost"]["hours"], approval["binding_sha256"]), (cost["hours"], tool.binding_of(full)))

    def test_the_estimate_is_held_against_the_replay_of_the_kept_job_where_a_directory_holds_one(self):
        from ocudu_cuda_isac.episodes import context_matrix as evaluator

        tool, double, driver = self.tool, self.double, self.driver
        kept = self.root / "kept-i06"
        # A directory that holds no job gives nothing to compare with, and raises nothing.
        self.assertIsNone(driver.accepted_replay(self.cell.study, kept, double.CELL))
        (kept / double.CELL).mkdir(parents=True)
        (kept / double.CELL / tool.matrix.RECORDS["replay"]).write_text(json.dumps({
            "host": "unit", "captures": [{"opportunities": 96}, {"opportunities": 48}], "seconds": {"replay": 7.2}}))
        setup, grader = self.setup_of("cost-kept"), driver.Grader()
        setup["plan"] = dict(self.cell.plan, cells={double.CELL: self.cell.plan["cells"][double.CELL]})
        setup["source_arg"] = kept
        table_of, source_of = evaluator.table_of, tool.source_of
        evaluator.table_of = lambda *unused: (double.table_of({"training": 360, "validation": 144}), None)
        # The plan of a kept job cannot be written by a test: the named directory is taken as the job that the study
        # names. A call that names none is the tool resolving its plan, and is answered as before.
        tool.source_of = lambda study, source=None: (source_of(study) if source is None
                                                     else (Path(source), {"sha256": "0" * 64}))
        try:
            found = driver.accepted_replay(self.cell.study, kept, double.CELL)
            # A cell of which the kept job holds no replay gives nothing.
            self.assertIsNone(driver.accepted_replay(self.cell.study, kept, "ota_100mhz"))
            self.assertTrue(driver.run_cost(setup, grader), "\n".join(grader.lines))
        finally:
            evaluator.table_of, tool.source_of = table_of, source_of
        self.assertEqual((found["opportunities"], found["runs"], found["host"]), (144, 2, "unit"))
        self.assertAlmostEqual(found["seconds_per_opportunity"], 0.05)
        written = tool.read_json(setup["out"] / "cost.json")["cells"][double.CELL]["accepted_replay_of_i06"]
        # 88,704 granted opportunities of the job at 50 ms each: the figure that stands beside the estimate.
        self.assertAlmostEqual(written["this_replay_at_that_rate_hours"], 504 * 176 * 0.05 / 3600)
        self.assertIn("the replay of the accepted job of I-06 took 50.0 ms per opportunity, at which this replay takes "
                      "1.2 h", grader.lines[0])
        self.assertNotIn("is not on this host to hold the estimate against", grader.lines[0])

    def test_the_case_study_passes_on_the_tree_and_the_case_job_reads_a_directory_and_launches_nothing(self):
        setup, grader = self.setup_of("study"), self.driver.Grader()
        setup["config"] = self.driver.load_config(CONFIG)
        self.assertTrue(self.driver.run_study(setup, grader))
        self.assertEqual(grader.failed(), [], "\n".join(grader.lines))
        self.assertEqual([item["check"] for item in grader.results],
                         ["declared", "patterns", "ranges", "eligible counts", "cell list", "rule 1"])
        text = "\n".join(grader.lines)
        self.assertIn("the range inner holds 288 subcarriers from subcarrier 120 and 144 pilots per DM-RS symbol, where "
                      "the full allocation holds 306", text)
        self.assertIn("demo_20mhz full_skip2: training 5760 of 5760, validation 2304 of 2304, held_out 1152 of 1152", text)
        self.assertIn("is refused with its name", text)
        # In the mode of the gate the job is read where it lies: a directory without one fails the case.
        setup.update(job_arg=self.root / "no-job")
        self.assertFalse(self.driver.run_job(setup, grader))
        self.assertIn("holds no complete job of the plan", grader.lines[-1])
        self.assertIn("Run it: python scripts/context_matrix.py run", grader.lines[-1])
        self.assertFalse((self.root / "no-job").exists())

    def test_a_stage_that_has_its_record_is_not_run_again(self):
        tool = self.tool
        said = []
        original = tool.source_of
        tool.source_of = lambda study, source=None: self.cell.source
        try:
            status = tool.run(self.cell.plan, self.cell.study, self.cell.protocol, self.root / "job", host_held=True,
                              only_cells=[self.double.CELL], say=said.append, controls=self.root / "i065")
        finally:
            tool.source_of = original
        self.assertEqual(status, 1)   # the other cell of the plan was not built by this stand-in
        self.assertEqual([line.split(": ")[1] for line in said if " done " in line or line.endswith(")")],
                         [f"{self.double.CELL} {stage}" for stage in tool.STAGES])
        with self.assertRaises(tool.JobError) as caught:
            tool.stage_fit(self.cell)
        self.assertIn("A record of the job is never overwritten", str(caught.exception))
        self.assertEqual(tool.state(self.cell.plan, self.root / "job")["ota_100mhz"], dict.fromkeys(tool.STAGES))


if __name__ == "__main__":
    unittest.main()
