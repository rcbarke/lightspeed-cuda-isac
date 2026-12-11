#!/usr/bin/env python3
"""Unit tests of the job of implementation index I-06.5 and of the cases of the driver that read it (selector domain_matrix).

The job is run on the stand-in of tests/unit/stage_controls_double.py: a job of I-06 for one cell
on a small grid, built by the stages of scripts/stage_matrix.py behind a model of the receiver,
and on it the six stages of scripts/stage_controls.py as they are. The records that the stages
left are then read by the cases of tests/integration/domain_matrix.py that close the half step,
and each seeded fault must fail its own check and no other.

Nothing here depends on how well a chain of the stand-in detects: a floor is seeded where a test
needs a row under it.

    python tests/unit/test_stage_controls_driver.py -v
"""

import contextlib
import copy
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
from ocudu_cuda_isac.evaluation import stage_controls as sc  # noqa: E402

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
class JobTests(unittest.TestCase):
    """The six stages of the job on the stand-in, and the checks of the driver on what they left."""

    @classmethod
    def setUpClass(cls):
        import stage_controls_double as double
        cls.double, cls.driver = double, load_driver()
        cls.controls = cls.driver.controls
        cls.made = double.build()
        cls.addClassCleanup(shutil.rmtree, cls.made.root, True)
        cls.root = Path(tempfile.mkdtemp(prefix="i065-driver-"))
        cls.addClassCleanup(shutil.rmtree, cls.root, True)
        cls.cell = double.CELL
        cls.records = cls.made.records
        cls.record = cls.records["rows"]
        cls.rows = {row["id"]: row for row in cls.record["rows"]}
        cls.pairs = 2 * sum(double.PAIRS.values()) // 2 * len(double.CLUTTER) * len(double.LEVELS)
        cls.members = {group: 2 * count * len(double.CLUTTER) * len(double.LEVELS) for group, count in double.PAIRS.items()}

    def setup_of(self, job=None, plan=None, study=None):
        out = Path(tempfile.mkdtemp(prefix="out-", dir=self.root))
        return {"config": self.driver.load_config(CONFIG), "out": out, "job": self.made.source_job,
                "controls_job": job or self.made.job, "controls_plan": plan or self.made.plan,
                "controls_study": study or self.made.study}

    def graded(self, job=None, plan=None, study=None):
        grader, setup = self.driver.Grader(), self.setup_of(job, plan, study)
        setup["controls"] = {self.cell: self.driver.check_controls_cell(setup, grader, self.cell)}
        return grader, setup

    def copy_of_job(self):
        where = Path(tempfile.mkdtemp(prefix="job-", dir=self.root)) / "controls"
        shutil.copytree(self.made.job, where)
        return where

    def failed(self, grader):
        return [item["check"] for item in grader.failed()]

    # ---------------------------------------------------------------- the stages
    def test_the_windows_of_the_job_are_formed_again_as_it_wrote_them_on_all_four_stages(self):
        found = self.records["scan"]["reproduced"]
        self.assertEqual(list(found), ["o0", "o1", "o2", "o3"])
        for arm, roles in found.items():
            for role, item in roles.items():
                wanted = self.members[role] * self.double.PERIODS
                self.assertEqual(item, {"formed": wanted, "of_the_job": wanted, "identical": wanted}, f"{arm} {role}")
        self.assertEqual(len(self.records["scan"]["captures"]), 3)
        self.assertEqual(self.records["scan"]["source"]["plan_sha256"], self.made.source.plan["sha256"])

    def test_a_changed_sample_time_fails_the_comparison_with_the_job_and_names_the_window(self):
        controls, made = self.controls, self.made
        _, archives, _ = made.captures["validation-00"]
        record = archives["o2"].records[10]
        executed = archives["o3"].by_opportunity[record.header["opportunity"]]
        kept = (record.header["absolute_slot"], executed.header["absolute_slot"])
        cell = controls.Cell(made.plan, made.study, self.cell, Path(tempfile.mkdtemp(prefix="scan-", dir=self.root)),
                             made.source_job, lambda text: None)
        record.header["absolute_slot"], executed.header["absolute_slot"] = kept[0] + 1, kept[1] + 1
        try:
            with self.double.captures_of(made.captures):
                with self.assertRaises(controls.JobError) as caught:
                    controls.stage_scan(cell)
        finally:
            record.header["absolute_slot"], executed.header["absolute_slot"] = kept
        said = str(caught.exception)
        self.assertIn("the windows of I-06 formed again on o0 are not those that the job wrote", said)
        self.assertRegex(said, r"the first that differs is the window \d+/[0-9a-f]{16}/\d+\.")
        self.assertIn("No window of this step is kept", said)
        self.assertFalse(cell.record("scan").exists())
        self.assertFalse((cell.directory / "samples").exists())

    def test_every_window_of_every_entry_closes_and_has_the_acquisition_time_of_its_numerology(self):
        scan, periods = self.records["scan"], self.double.PERIODS
        for tag, window in self.made.study["windows"].items():
            for role in ("training", "validation"):
                wanted = self.members[role] * periods // window["periods"]
                self.assertEqual(scan["windows"][tag][role], {"expected": wanted, "closed": wanted}, f"{tag} {role}")
            item = scan["acquisition"][tag]
            self.assertEqual(len(item["measured_us"]), 1, tag)
            self.assertAlmostEqual(item["measured_us"][0] / 1000.0, item["planned_ms"], places=3)
        self.assertEqual({tag: item["samples"] for tag, item in scan["acquisition"].items()},
                         {"p1": 6, "p2": 12, "p4": 24, "p8": 48, "p8s1": 8})
        self.assertEqual({tag: round(item["planned_ms"], 2) for tag, item in scan["acquisition"].items()},
                         {"p1": 1.35, "p2": 6.35, "p4": 16.35, "p8": 36.35, "p8s1": 35.03})
        # Every arm of an entry holds the same windows, and nothing is fitted on the stored channel.
        for tag, arms in scan["samples"].items():
            self.assertEqual(len({(roles["training"]["windows"], roles["validation"]["windows"])
                                  for arm, roles in arms.items() if arm != "o0"}), 1, tag)
            self.assertEqual((arms["o0"]["training"]["file"], arms["o0"]["validation"]["file"]), (None, None))
            self.assertFalse((self.made.job / self.cell / "samples" / "delay_doppler" / tag / "o0").exists())

    def test_the_head_is_fitted_on_three_stages_of_every_window_on_one_budget(self):
        heads = self.records["fit"]
        self.assertEqual(sorted((fit["window"], fit["trained_on"]) for fit in heads["fits"]),
                         sorted((tag, stage) for tag in sc.ENTRIES for stage in sc.FITTED))
        self.assertEqual(len({fit["artifact_sha256"] for fit in heads["fits"]}), 15)
        self.assertEqual({fit["budget_sha256"] for fit in heads["fits"]}, {self.made.plan["budget_sha256"]})
        for fit in heads["fits"]:
            point = heads["operating_points"][fit["window"]]
            self.assertEqual((fit["threshold"]["target_false_alarm"], fit["threshold"]["negatives"]),
                             (point["target"], point["negatives"]))
            self.assertTrue((self.made.job / self.cell / fit["directory"] / "freeze.json").is_file())
        # The windows of an entry are fewer the longer it is, and each resolves its own target.
        negatives = {tag: point["negatives"] for tag, point in heads["operating_points"].items()}
        self.assertEqual(negatives, {tag: self.members["validation"] // 2 * self.double.PERIODS // window["periods"]
                                     for tag, window in self.made.study["windows"].items()})
        # o1_grid holds the bytes of o2_pilot_ls: the head, which is deterministic, is the same on both.
        by = {(fit["window"], fit["arm"]): fit for fit in heads["fits"]}
        for tag in sc.ENTRIES:
            self.assertEqual(by[(tag, "o1")]["weights_sha256"], by[(tag, "o2")]["weights_sha256"], tag)

    def test_the_rows_are_those_of_the_three_families_with_an_oracle_row_for_every_entry(self):
        counts = self.record["counts"]
        self.assertEqual((counts["rows"], counts["by_role"]),
                         (38, {"F1": 3, "F13": 12, "F14": 12, "exploratory": 6, "oracle": 5}))
        self.assertEqual(counts["by_family"], {"F1": 2, "F13": 12, "F14": 9})
        self.assertEqual(counts["cells_realized"],
                         sorted(key for key, place in sc.realized_cells().items() if place[0] == self.cell))
        self.assertEqual((self.record["group"], self.record["graded"], self.record["window_of_record"]),
                         ("validation", False, "p8"))
        for row in self.record["rows"]:
            self.assertEqual(row["group"], "validation", row["id"])
            self.assertEqual(row["acquisition"]["entry"], sc.ENTRIES[row["acquisition"]["tag"]])
            self.assertGreater(row["acquisition"]["window_ms"], 1.0)
            self.assertEqual(len(row["by_condition"]), len(row["seeds"]))
        # The matrix of the window of record is whole on the three fitted stages, and its diagonal is F1.
        record = {(row["trained_on"], row["tested_on"]): row for row in self.record["rows"]
                  if row["chain"] == "delay_doppler" and row["role"] != "oracle" and row["acquisition"]["tag"] == "p8"}
        self.assertEqual(sorted(record), sorted((first, second) for first in sc.FITTED for second in sc.FITTED))
        self.assertEqual(record[("o2_pilot_ls", "o2_pilot_ls")]["cells"], ["f1-20-dd-o2", "f3-20-pusch_dmrs", "f13-20-p8-o2"])
        self.assertEqual(record[("o2_pilot_ls", "o3_executed")]["role"], "exploratory")
        # A diagonal row carries the threshold that its fit froze beside the one counted here.
        for (trained, tested), row in record.items():
            self.assertEqual("frozen_minus_recomputed" in row["seeds"][0], trained == tested)
            if trained == tested:
                self.assertLessEqual(abs(row["seeds"][0]["frozen_minus_recomputed"]), 1e-4)

    def test_the_stored_channel_is_an_oracle_row_that_counts_quiet_windows_and_never_missing_ones(self):
        oracle = [row for row in self.record["rows"] if row["role"] == "oracle"]
        self.assertEqual([row["acquisition"]["tag"] for row in oracle], list(sc.ENTRIES))
        for row in oracle:
            seed, tag = row["seeds"][0], row["acquisition"]["tag"]
            half = self.records["scan"]["windows"][tag]["validation"]["expected"] // 2
            # The accepted stream gives no vector for a window of a static channel: quiet, and counted.
            self.assertEqual(seed["detection"]["target_absent"],
                             {"of": half, "scored": half, "alerts": 0, "quiet": half, "missing": 0}, tag)
            self.assertEqual((seed["detection"]["target_present"]["of"], seed["detection"]["target_present"]["missing"]),
                             (half, 0), tag)
            self.assertEqual(seed["detection"]["other_answers"], {})
            self.assertEqual((row["trained_on"], row["tested_on"], row["operating_point"], seed["threshold"],
                              row["predictor"]["fitted"]), ("o0_reference", "o0_reference", None, None, False))
            self.assertEqual(row["cells"], ["f1-20-dd-o0"] if tag == "p8" else [])
        statuses = self.records["scan"]["statuses"]["p8"]["o0"]
        self.assertEqual(statuses.get("invalid/absent"), self.members["validation"] // 2 + self.members["training"] // 2)
        self.assertNotIn("invalid/present", statuses)

    def test_every_row_states_its_counts_by_noise_level_and_clutter_state(self):
        levels = sorted(str(level) for level in self.double.LEVELS)
        for row in self.record["rows"]:
            for seed, by in zip(row["seeds"], row["by_condition"]):
                names = ["oracle"] if row["role"] == "oracle" else ["rule_2", "common"]
                for name in names:
                    found = by[name]
                    self.assertEqual(sorted(found["snr_db"]), levels, row["id"])
                    self.assertEqual(sorted(found["clutter"]), sorted(self.double.CLUTTER), row["id"])
                    for group in ("snr_db", "clutter"):
                        self.assertEqual([sum(tally[index] for tally in found[group].values()) for index in range(4)],
                                         found["all"], row["id"])
                if row["role"] != "oracle":
                    detection = seed["detection"]
                    self.assertEqual(by["rule_2"]["all"], [detection["target_present"]["detected"],
                                                           detection["target_present"]["of"],
                                                           detection["target_absent"]["alerts"],
                                                           detection["target_absent"]["of"]], row["id"])
        # Every row of the matrix of I-06 is stated by condition as well, from the scores that its job kept.
        matrix = self.record["matrix_by_condition"]
        self.assertEqual(len(matrix), 33)
        self.assertEqual({item["chain"] for item in matrix}, {"cusense_like", "delay_doppler"})

    def test_the_control_reads_the_tensors_of_the_cnn_and_templates_of_the_training_group(self):
        control = self.records["control"]
        self.assertEqual(list(control["arms"]), ["o2", "o3", "o3-deployed"])
        self.assertEqual(sorted(control["statistics"]), sorted(sc.STATISTICS))
        absent = self.members["training"] // 2 * self.double.PERIODS
        for arm, item in control["arms"].items():
            self.assertEqual(item["states"], sorted(self.double.CLUTTER))
            self.assertEqual((item["calibration"]["group"], item["calibration"]["label"], item["calibration"]["windows"]),
                             ("training", 0, absent))
            self.assertEqual(item["artifacts_with_the_pooled_template"], {"same": 1, "of": 1})
            self.assertEqual((item["delay"]["bound_ns"], item["delay"]["bins_read"]), (200.0, item["delay"]["bin"] + 1))
            self.assertEqual(item["nearest_is_the_own_state"]["windows"], item["validation"]["windows"])
            self.assertTrue((self.made.job / self.cell / item["directory"] / "templates.json").is_file())
        self.assertEqual((control["same_bytes"]["arm"], control["same_bytes"]["of"]), ("o1", "o2"))
        for item in control["same_bytes"]["windows"].values():
            self.assertEqual(item["equal_by_hash"], item["windows"])
        # A row of F14 is the CNN or a statistic on one arm, one window and one set of calibration windows.
        for arm in control["arms"]:
            cnn = self.rows[f"20-f14-cnn-{arm}"]
            self.assertEqual((cnn["background"]["set"], cnn["background"]["templates"], cnn["background"]["states_from"]),
                             ("pooled", 1, None))
            for statistic in sc.STATISTICS:
                row = self.rows[f"20-f14-{statistic}-{arm}"]
                self.assertEqual(row["background"]["calibration"], cnn["background"]["calibration"])
                self.assertEqual((row["acquisition"], row["operating_point"]), (cnn["acquisition"], cnn["operating_point"]))
                self.assertEqual((row["predictor"]["statistic"], row["predictor"]["fitted"]), (statistic, False))
                self.assertEqual(row["background"]["set"], sc.TEMPLATE_SETS[statistic])
        # With a template for each clutter state the delay statistic separates the walker of the stand-in, and the
        # energy against the one pooled template does not reach it: the room between its states is in that energy.
        area = {statistic: self.rows[f"20-f14-{statistic}-o2"]["seeds"][0]["detection"]["area_under_curve"]
                for statistic in sc.STATISTICS}
        self.assertGreaterEqual(area["template_delay"], 0.95)
        self.assertGreater(area["template_energy_nearest"], area["template_energy"])

    def test_the_position_is_read_per_window_and_once_per_member_after_eight_maps(self):
        position = self.records["position"]
        self.assertEqual([(row["arm"], row["seed"]) for row in position["rows"]],
                         [(arm, self.double.SEED) for arm in ("o0", "o1", "o2", "o3", "o3-deployed")])
        present = self.members["validation"] // 2
        for row in position["rows"]:
            last = row["last_window_of_each_member"]
            self.assertEqual((row["per_window"]["count"], last["members"], last["maps"]),
                             (present * self.double.PERIODS, present, {"least": 8, "most": 8}))
            self.assertEqual((last["mean_of_the_maps"]["count"], last["mean_of_the_maps_and_kalman"]["count"]),
                             (present, present))
            self.assertEqual(sorted(row["per_window"]["within"]), ["0.5", "1", "2"])
            # The job kept logits and errors and no map: the maps formed again give the logits it wrote.
            self.assertLessEqual(row["formed_again"]["largest_logit_difference"], position["tolerance"]["map_logit"])
            self.assertEqual(row["formed_again"]["windows"], present * self.double.PERIODS)
            self.assertEqual(row["per_window"], row["per_window_of_the_job"])
        self.assertEqual(sorted(position["predictors"]), ["centre_of_the_area", "mean_training_position"])
        area = position["area"]
        self.assertEqual(position["predictors"]["centre_of_the_area"]["point_m"],
                         [sum(area["x_m"]) / 2.0, sum(area["y_m"]) / 2.0])
        self.assertEqual(position["predictors"]["centre_of_the_area"]["last_window_of_each_member"]["count"], present)

    def test_the_stages_are_measured_against_the_stored_channel_and_a_fit_against_itself(self):
        fidelity = json.loads((self.made.job / self.cell / self.controls.FIDELITY_FILE).read_text())
        names = ["all"] + [f"snr_db={level}" for level in self.double.LEVELS] + [f"clutter={state}" for state in
                                                                               self.double.CLUTTER]
        for name in names:
            found = fidelity["by"][name]
            for stage in ("o2_pilot_ls", "o3_executed"):
                self.assertLess(found[stage]["error_db"], 0.0, f"{name} {stage}")
                self.assertAlmostEqual(found[stage]["factor"]["magnitude"], 1.0, delta=0.1)
        opportunities = sum(self.members.values()) * self.double.PERIODS * len(self.double.SLOTS)
        self.assertEqual(fidelity["by"]["all"]["opportunities"], opportunities)
        # The pilot least squares is noisier where the noise is: 10 dB of noise are 10 dB of its error.
        low, high = (fidelity["by"][f"snr_db={level}"]["o2_pilot_ls"]["error_db"] for level in self.double.LEVELS)
        self.assertAlmostEqual(low - high, self.double.LEVELS[1] - self.double.LEVELS[0], delta=1.0)
        # A member without a target does not move, and a walker moves more across eight periods than inside one.
        motion = fidelity["motion"]
        self.assertEqual((motion["target_absent"]["members"], motion["target_absent"]["across_the_periods_of_an_entry"]["most"]),
                         (sum(self.members.values()) // 2, 0.0))
        walker = motion["target_present"]
        self.assertGreater(walker["across_the_periods_of_an_entry"]["median"], walker["inside_one_period"]["median"])
        self.assertGreater(walker["inside_one_period"]["least"], 0.0)
        spread = json.loads((self.made.job / self.cell / self.controls.SPREAD_FILE).read_text())
        self.assertEqual([(item["seed"], item["tested"], item["fits"]) for item in spread["cusense_like"]],
                         [(self.double.SEED, tested, ["o1", "o2"]) for tested in ("o2", "o3")])
        for item in spread["cusense_like"]:
            self.assertEqual(item["windows"], self.members["validation"] * self.double.PERIODS)
            self.assertEqual(item["paired"]["seed"], self.made.plan["protocol"]["resampling"]["seed"])
        self.assertEqual([item["window"] for item in spread["delay_doppler"]], list(sc.ENTRIES))
        self.assertTrue(all(item["same_weights"] and item["threshold_difference"] == 0.0 for item in spread["delay_doppler"]))

    def test_a_quick_job_writes_its_floors_and_holds_no_row_to_them(self):
        record = self.record
        self.assertEqual((record["floors_checked"], record["blocked"]), (False, []))
        kinds = {item["row"]: item["kind"] for item in record["floors"]}
        self.assertEqual(len(kinds), 38 - 5 + 2)  # every row but the oracle rows, and the two CNN rows that I-06 holds
        self.assertEqual(sum(kind == "arm_of_a_pair" for kind in kinds.values()), 12)
        self.assertEqual({item["row"] for item in record["floors"] if item.get("of") == "I-06"},
                         {"20-cnn-o0-on-o0", "20-cnn-o1-on-o1"})
        for item in record["floors"]:
            self.assertIsNotNone(item["area_under_curve"], item["row"])
        # Outside a quick check a record that blocks no row under its floor is refused by its checker.
        raised = copy.deepcopy(record)
        for item in raised["floors"]:
            item.update(floor=1.5, passes=False)
        raised["floors_checked"] = True
        with self.assertRaisesRegex(sc.DomainError, "the blocked rows of the record are not the rows under a floor"):
            sc.check_controls(raised)

    def test_the_registry_holds_every_head_and_every_template_set(self):
        registry = json.loads((self.made.job / self.cell / self.controls.REGISTRY_FILE).read_text())
        self.assertEqual(registry["counts"], {"heads": 15, "templates": 3})
        self.assertEqual([item["id"] for item in registry["templates"]],
                         [f"ws-20-templates-{arm}" for arm in sc.CONTROL_ARMS])
        self.assertEqual(sorted(item["id"] for item in registry["heads"]),
                         sorted(f"ws-20-dd-{tag}-{dm.SHORT[stage]}" for tag in sc.ENTRIES for stage in sc.FITTED))

    def test_a_complete_job_is_resumed_without_a_stage_and_a_changed_study_runs_elsewhere(self):
        controls, made, said = self.controls, self.made, []
        self.assertTrue(controls.complete(made.plan, made.job))
        status = controls.run(made.plan, made.study, made.job, made.source_job, say=said.append)
        self.assertEqual(status, 0)
        self.assertEqual(len(said), len(controls.STAGES))
        self.assertTrue(all(": done (" in line for line in said), said)
        other = dict(made.plan, sha256="0" * 64)
        with self.assertRaisesRegex(controls.JobError, "a directory of its own"):
            controls.run(other, made.study, made.job, made.source_job, say=said.append)
        # A stage is never run before the stage whose record it reads.
        with tempfile.TemporaryDirectory(dir=self.root) as temporary:
            with self.assertRaisesRegex(controls.JobError, "needs the record of the stage scan first"):
                controls.run(made.plan, made.study, Path(temporary) / "job", made.source_job, only_stages=["fit"],
                             say=said.append)

    def test_a_kept_file_that_changed_is_refused_before_it_is_read(self):
        controls, made = self.controls, self.made
        replay = json.loads((made.source_job / self.cell / "replay.json").read_text())
        cell = controls.Cell(made.plan, made.study, self.cell, self.root / "unused", made.source_job, lambda text: None)
        path, entry = controls.kept_samples(cell, replay, "cusense_like", "o2", "validation")
        self.assertTrue(path.is_file())
        entry = copy.deepcopy(entry)
        name = sorted(entry["files"])[0]
        entry["files"][name] = "0" * 64
        with self.assertRaisesRegex(controls.JobError, "does not have the hash that the job of I-06 recorded"):
            controls.verified(path, entry["files"], "the samples")

    # ---------------------------------------------------------------- the cases of the driver
    def test_the_driver_passes_every_check_of_the_cell_and_copies_its_records(self):
        grader, setup = self.graded()
        self.assertEqual([line for line in grader.lines if line.startswith("FAIL")], [])
        self.assertEqual([item["check"] for item in grader.results],
                         [f"{self.cell} {name}" for name in ("reproduced", "windows", "heads", "templates", "rows", "recount",
                                                             "pairs", "floors", "registry", "recorded")])
        self.assertTrue(all(line.split()[1] == "I-06.5" for line in grader.lines), grader.lines[:2])
        self.assertEqual(sorted(path.name for path in (setup["out"] / self.cell).iterdir()),
                         sorted(self.controls.COPIED))
        text = "\n".join(grader.lines)
        for words in ("288 of 288 per stage", "p8 24 training and 12 validation windows of 48 samples in 36.35 ms",
                      "counted in integers", "F13, which varies window_periods: 12 of 12 pairs",
                      "holds no row to them"):
            self.assertIn(words, text)

    def test_the_unit_vectors_of_the_card_are_refused_on_the_rows_and_the_templates_of_the_run(self):
        grader, setup = self.graded()
        before = len(grader.results)
        self.driver.run_controls_refusals(setup, grader)
        self.assertEqual([line for line in grader.lines if line.startswith("FAIL")], [])
        self.assertEqual(len(grader.results) - before, 16)
        text = "\n".join(grader.lines)
        for words in ("differ in their stage", "read two windows", "two sets of calibration windows",
                      "different operating points", "(rule 13)", "is a blocked row", "is an oracle row",
                      "fitted on windows of the group 'validation'", "with the label 1", "is never an input",
                      "'held_out'", "(rule 1)", "allow [5, 10, 20, 40]", "has the energy 0;"):
            self.assertIn(words, text)

    def test_a_changed_score_fails_the_recount_and_the_hash_of_its_file(self):
        job = self.copy_of_job()
        path = job / self.cell / "scores" / "delay_doppler" / "p8" / "o2.json"
        scores = json.loads(path.read_text())
        scores["tested"]["o2"]["logits"][0] += 50.0
        path.write_text(json.dumps(scores))
        grader, _ = self.graded(job)
        self.assertEqual(self.failed(grader), [f"{self.cell} heads", f"{self.cell} recount"])
        detail = next(item["detail"] for item in grader.failed() if item["check"].endswith("recount"))
        self.assertIn("20-dd-p8-o2-on-o2", detail)

    def test_a_changed_head_and_a_changed_template_fail_their_own_checks(self):
        job = self.copy_of_job()
        where = job / self.cell
        for path in (where / "fits" / "p4" / "o3" / "head" / "artifact" / "weights.f32", where / "templates" / "o3" / "pooled.c64"):
            data = bytearray(path.read_bytes())
            data[0] ^= 1
            path.write_bytes(bytes(data))
        grader, _ = self.graded(job)
        self.assertEqual(self.failed(grader), [f"{self.cell} heads", f"{self.cell} templates"])
        failed = {item["check"]: item["detail"] for item in grader.failed()}
        self.assertIn("ws-20-dd-p4-o3", failed[f"{self.cell} heads"])
        self.assertIn("the background was altered", failed[f"{self.cell} templates"])

    def test_a_window_that_was_not_reproduced_and_a_record_beside_the_rows_that_changed_fail_their_checks(self):
        job = self.copy_of_job()
        where = job / self.cell
        scan = json.loads((where / "scan.json").read_text())
        scan["reproduced"]["o3"]["validation"]["identical"] -= 1
        (where / "scan.json").write_text(json.dumps(scan))
        with (where / "position.json").open("a") as stream:
            stream.write("\n")
        grader, _ = self.graded(job)
        self.assertEqual(self.failed(grader), [f"{self.cell} reproduced", f"{self.cell} rows"])
        self.assertIn("o3 validation 95 of 96", grader.failed()[0]["detail"])

    def test_a_row_under_its_floor_is_a_blocked_row_with_which_the_step_is_not_accepted(self):
        # The job of the step itself, and not a quick check: a floor that no row of the stand-in passes is declared,
        # and the record is written as the stage rows writes it then, with its blocked rows out of every pair.
        job = self.copy_of_job()
        path = job / self.cell / "stage_controls.json"
        record = json.loads(path.read_text())
        study = copy.deepcopy(self.made.study)
        study["floors"]["value"] = 1.5
        for item in record["floors"]:
            item.update(floor=1.5, passes=False)
        record["blocked"] = sc.blocked_of(record["floors"])
        names = {item["row"] for item in record["blocked"]}
        record["pairs"] = [pair for pair in record["pairs"] if not {pair["row"], pair["control"]} & names]
        record["floors_checked"] = True
        path.write_text(json.dumps(record))
        self.assertEqual(len(names), 12)
        self.assertEqual(sc.check_controls(record)["by_family"], {"F1": 0, "F13": 4, "F14": 0})
        grader, _ = self.graded(job, dict(self.made.plan, mode="matrix"), study)
        self.assertEqual(self.failed(grader), [f"{self.cell} floors"])
        detail = grader.failed()[0]["detail"]
        self.assertIn("12 row(s) lie under a floor that is a condition of them and are blocked rows", detail)
        self.assertIn("(rule 14)", detail)
        pairs = next(line for line in grader.lines if f"{self.cell} pairs" in line)
        self.assertIn("19 pair(s) hold a blocked row and are not formed", pairs)
        # The same record with its rows left in their pairs is refused by the checker of the rows.
        record["pairs"] = self.record["pairs"]
        path.write_text(json.dumps(record))
        grader, _ = self.graded(job, dict(self.made.plan, mode="matrix"), study)
        self.assertIn(f"{self.cell} rows", self.failed(grader))

    def test_the_case_of_the_job_runs_the_quick_job_on_the_quick_job_of_i06(self):
        driver, made = self.driver, self.made
        config = driver.load_config(CHECK)
        out = Path(tempfile.mkdtemp(prefix="out-", dir=self.root))
        setup, grader = {"config": config, "out": out, "job": made.source_job}, driver.Grader()
        with self.double.captures_of(made.captures):
            passed = driver.run_controls_job(setup, grader)
        self.assertTrue(passed, grader.lines)
        self.assertEqual([(item["check"], item["passed"]) for item in grader.results],
                         [("declared", True), ("cell list", True), ("probe", True)])
        self.assertEqual(setup["controls_job"], out / "controls")
        self.assertTrue(self.controls.complete(setup["controls_plan"], out / "controls"))
        self.assertIn("finished in", (out / "controls.log").read_text())
        # The plan of that job reads the plan that the kept job records, and is no plan of the job itself.
        plan = setup["controls_plan"]
        self.assertEqual((plan["mode"], plan["source"]["plan_sha256"]), ("probe", made.source.plan["sha256"]))
        self.assertIn("54 planned cells that name I-06.5", grader.lines[1])
        # A directory without a job of I-06 closes nothing.
        setup, grader = {"config": config, "out": out, "job": self.root / "nothing"}, driver.Grader()
        self.assertFalse(driver.run_controls_job(setup, grader))
        self.assertEqual([item["passed"] for item in grader.results], [False, True])


class GateTests(unittest.TestCase):
    def test_the_gate_of_i06_closes_the_half_step(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        for name in ("tests/unit/test_stage_controls.py", "tests/unit/test_template_control.py",
                     "tests/unit/test_stage_controls_driver.py"):
            self.assertIn(name, gate["unit"])
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertEqual((gate["index"], gate["build"], gate["built"], gate["deployed"]), ("I-06", [], False, False))
        self.assertIn("I-06.5", gate["title"])
        self.assertIn("With the half step I-06.5", gate["closes"])
        self.assertIn("S6.2", gate["tickets"])

    @unittest.skipIf(np is None, NEEDS)
    def test_the_cases_of_the_half_step_run_in_both_modes_and_need_the_job_of_i06(self):
        driver = load_driver()
        for mode in driver.MODES:
            self.assertEqual([case for case in driver.CASES[mode] if case in driver.HALF_CASES], list(driver.HALF_CASES))
        self.assertEqual(driver.CASES["probe"][-1], "cost")
        self.assertNotIn("cost", driver.CASES["matrix"])
        self.assertEqual(driver.NEEDS["controls_job"], ("study", "job"))
        self.assertEqual(driver.Grader.index_of("controls_records"), "I-06.5")
        self.assertEqual(driver.Grader.index_of("records"), "I-06")
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            status = driver.main(["--config", str(CHECK), "--plan"])
        self.assertEqual(status, 0, said.getvalue())
        self.assertIn("I-06.5: plan", said.getvalue())


if __name__ == "__main__":
    unittest.main()
