#!/usr/bin/env python3
"""Unit tests of the rows of the stage matrix and of their checker (implementation index I-06, selector domain_matrix).

Standard library only: the checker reads records and starts nothing. The unit vectors of the card
are here, each as a refusal with its rule: a pair whose noise seed or allocation changed, two
scene pairs that hold the same slot, a deployed predictor with a field derived from o0_reference,
a threshold chosen on held_out, a row of o3_executed without the backend that produced it, and a
comparison of three rows of which two are paired.

    python tests/unit/test_domain_matrix.py -v
"""

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.episodes import cell as cells  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.evaluation.domain_matrix import DomainError  # noqa: E402

STUDY = ROOT / "experiments/infocom_ws/matrix/matrix.json"
NEW_FILES = ("src/ocudu_cuda_isac/evaluation/domain_matrix.py", "src/ocudu_cuda_isac/episodes/domain_matrix.py",
             "src/ocudu_cuda_isac/episodes/stage_views.py", "scripts/stage_matrix.py", "tests/integration/domain_matrix.py",
             "tests/unit/domain_matrix_double.py", "tests/unit/test_domain_matrix.py", "tests/unit/test_stage_views.py",
             "tests/unit/test_domain_matrix_driver.py", "configs/integration/domain_matrix.json",
             "configs/integration/domain_matrix_check.json", "experiments/infocom_ws/matrix/matrix.json",
             "experiments/infocom_ws/gates/i06.json", "docs/interfaces/DOMAIN_MATRIX.md")
SEEDS = (11, 12, 13)


def inputs_of(group, seed=7, grant="a" * 64, manifest="b" * 64):
    return dm.inputs_record("unit-set", "c" * 64, "d" * 64, group, [
        {"episode": f"ep-{index}", "manifest_sha256": manifest, "noise_seed": seed + index, "snr_db": 20.0,
         "grants": {"g7": grant}} for index in range(2)])


RECORDS = {record["sha256"]: record for record in (inputs_of("training"), inputs_of("validation"))}
INPUTS = {record["group"]: record["sha256"] for record in RECORDS.values()}


def threshold_of(logit=0.0, group="validation", target=0.01):
    return {"logit": logit, "target_false_alarm": target, "negatives": 600, "allowed": 6, "exceeding": 6, "group": group}


def make_row(trained="o3_executed", tested="o3_executed", chain="cusense_like", support=dm.PAIRED_SUPPORT, cell="demo_20mhz"):
    seeds = [{"seed": seed, "artifact_sha256": "e" * 64, "threshold": threshold_of(),
              "detection": {"target_present": {"of": 4, "scored": 4, "detected": 3, "missed": 1, "missing": 0},
                            "target_absent": {"of": 600, "scored": 600, "alerts": 6, "quiet": 594, "missing": 0},
                            "area_under_curve": 0.9}, "position": None}
             for seed in (SEEDS if dm.CHAINS[chain]["seeded"] else (None,))]
    return {"schema": dm.ROW_SCHEMA, "id": f"{chain}-{dm.arm_name(trained, support)}-on-{dm.arm_name(tested, support)}",
            "role": dm.role_of(trained, tested, support, chain), "cell": cell, "set": "unit-set", "group": "validation",
            "chain": chain, "support": support, "trained_on": trained, "tested_on": tested,
            "training_domain": dm.TRAINING_DOMAINS.get(trained), "inputs": dict(INPUTS), "budget": {"sha256": "f" * 64},
            "operating_point": {"group": "validation", "target": 0.01, "negatives": 600},
            "producer": {"backend": "cuda", "path": "cuda", "steps": ["pilot_ls", "frequency_interpolation"]}
            if dm.EXECUTED_STAGE in (trained, tested) else None,
            "predictor": dm.predictor_record(trained, tested, [("weights", trained), ("threshold", tested)]),
            "seeds": seeds, "summary": dm.summary_of(seeds), "cells": dm.cell_ids(cell, chain, trained, tested, support),
            "runs": ["validation-00"]}


def whole_matrix():
    rows = [make_row(trained, tested, chain) for chain in dm.CHAINS for trained in dm.STAGES for tested in dm.STAGES]
    rows.append(make_row(support=dm.DEPLOYED_SUPPORT))
    return {"schema": dm.MATRIX_SCHEMA, "inputs": RECORDS, "rows": rows}


class ArmTests(unittest.TestCase):
    def test_the_arms_of_a_cell_are_four_stages_on_the_pilots_and_the_deployed_entry(self):
        self.assertEqual([dm.arm_name(stage, support) for stage, support in dm.arms()],
                         ["o0", "o1", "o2", "o3", "o3-deployed"])
        with self.assertRaisesRegex(DomainError, "pilots alone"):
            dm.check_arm("o2_pilot_ls", dm.DEPLOYED_SUPPORT)

    def test_the_diagonal_is_f1_and_the_executed_column_of_the_cnn_is_f2(self):
        self.assertEqual(dm.role_of("o1_grid", "o1_grid"), "F1")
        self.assertEqual(dm.role_of("o0_reference", "o3_executed"), "F2")
        self.assertEqual(dm.role_of("o2_pilot_ls", "o3_executed"), "F2")
        self.assertEqual(dm.role_of("o1_grid", "o3_executed"), "exploratory")
        self.assertEqual(dm.role_of("o0_reference", "o3_executed", chain="delay_doppler"), "exploratory")
        self.assertEqual(dm.role_of("o3_executed", "o0_reference"), "exploratory")
        self.assertEqual(dm.role_of("o3_executed", "o3_executed", dm.DEPLOYED_SUPPORT), "deployed_entry")

    def test_every_planned_cell_of_the_step_is_one_position_of_the_matrix(self):
        planned, replaced = set(), set()
        for text in (ROOT / "experiments/infocom_ws" / ws.CELLS_FILE).read_text(encoding="ascii").splitlines():
            cell = json.loads(text)
            if dm.INDEX in cell.get("built_in", []) and cell["id"].startswith(dm.REALIZED):
                planned.add(cell["id"])
            elif "I-06.5" in cell.get("built_in", []) and cell["id"].startswith(("f1-", "f3-")):
                replaced.add(cell["id"])
        realized = set()
        for cell in dm.CELL_SHORT:
            for chain in dm.CHAINS:
                for trained in dm.STAGES:
                    for tested in dm.STAGES:
                        realized.update(dm.cell_ids(cell, chain, trained, tested))
            realized.update(dm.cell_ids(cell, "cusense_like", dm.EXECUTED_STAGE, dm.EXECUTED_STAGE, dm.DEPLOYED_SUPPORT))
        # The positions of the delay-Doppler chain realized ten cells until the half step I-06.5 replaced their rows:
        # those cells name that step since, and the matrix realizes the others.
        self.assertEqual(replaced, {name for cell in dm.CELL_SHORT for stage in dm.STAGES
                                    for name in dm.cell_ids(cell, "delay_doppler", stage, stage)})
        self.assertEqual(realized - replaced, planned)
        self.assertEqual(realized & replaced, replaced)
        self.assertEqual(dm.cell_ids("ota_100mhz", "cusense_like", "o0_reference", "o3_executed"), ["f2-100-ideal"])
        self.assertEqual(dm.cell_ids("demo_20mhz", "cusense_like", "o3_executed", "o3_executed"),
                         ["f1-20-cnn-o3", "f2-20-executed", "f10-20"])

    def test_an_ingress_tap_exports_seven_times_the_bytes_of_the_pilot_stage_at_both_cells(self):
        for name in cells.CELLS:
            made = dm.stage_exports(cells.derived(cells.load(name)))
            self.assertEqual(made["grid_over_comb"], 7)
            self.assertEqual(made["o1_grid"]["bytes_per_opportunity"], 7 * made["o2_pilot_ls"]["bytes_per_opportunity"])
            self.assertIsNone(made[dm.TRUTH_STAGE]["bytes_per_opportunity"])


class InputTests(unittest.TestCase):
    def test_a_changed_noise_seed_fails_the_pair(self):
        with self.assertRaisesRegex(DomainError, "noise seed 7 .* and 8 .*shares its noise"):
            dm.check_inputs(inputs_of("validation"), inputs_of("validation", seed=8))

    def test_a_changed_allocation_fails_the_pair(self):
        with self.assertRaisesRegex(DomainError, "another allocation .* grant g7"):
            dm.check_inputs(inputs_of("validation"), inputs_of("validation", grant="9" * 64))

    def test_another_channel_fails_the_pair(self):
        with self.assertRaisesRegex(DomainError, "shares H and W"):
            dm.check_inputs(inputs_of("validation"), inputs_of("validation", manifest="1" * 64))

    def test_a_record_with_a_wrong_hash_is_refused(self):
        record = dict(inputs_of("validation"), group="training")
        with self.assertRaisesRegex(DomainError, "with the hash it carries"):
            dm.check_inputs(record, inputs_of("validation"))

    def test_a_pair_names_the_episode_that_differs(self):
        first, control = make_row("o2_pilot_ls", "o2_pilot_ls"), make_row()
        other = inputs_of("validation", seed=8)
        first["inputs"]["validation"] = other["sha256"]
        with self.assertRaisesRegex(DomainError, "episode ep-0 carries the noise seed"):
            dm.check_pair(first, control, "F1", dict(RECORDS, **{other["sha256"]: other}))
        with self.assertRaisesRegex(DomainError, "not formed from the same inputs"):
            dm.check_pair(first, control, "F1")


class WindowTests(unittest.TestCase):
    LINES = [{"set": "s", "episode": f"ep-{index}", "case": "a", "period": 0, "slot": 7} for index in range(3)]

    def test_two_scene_pairs_with_the_same_slot_never_merge(self):
        with self.assertRaisesRegex(DomainError, "slot alone joins nothing"):
            dm.join_windows([{"slot": 7}], [{"slot": 7}])
        joined = dm.join_windows(self.LINES[:2], self.LINES[:2])
        self.assertEqual([key for key, _, _ in joined], [("s", "ep-0", "a", 0), ("s", "ep-1", "a", 0)])
        with self.assertRaisesRegex(DomainError, "never merge"):
            dm.join_windows(self.LINES[:1] * 2, self.LINES)

    def test_three_rows_with_two_paired_report_coverage_two_of_three(self):
        expected = [("s", f"ep-{index}", "a", 0) for index in range(3)]
        found = dm.coverage(self.LINES, self.LINES[:2], expected)
        self.assertEqual((found["paired"], found["of"], found["first_only"], found["second_only"], found["neither"]),
                         (2, 3, 1, 0, 0))
        self.assertAlmostEqual(found["fraction"], 2 / 3)
        with self.assertRaisesRegex(DomainError, "no window of the set"):
            dm.coverage(self.LINES, self.LINES, expected[:2])


class ThresholdTests(unittest.TestCase):
    def test_the_threshold_is_the_negative_that_ranks_allowed_plus_one(self):
        logits = [float(value) for value in range(200)] + [500.0, -5.0]
        labels = [0] * 200 + [1, 1]
        found = dm.threshold_of(logits, labels, 0.01)
        self.assertEqual((found["allowed"], found["logit"], found["exceeding"], found["negatives"]), (2, 197.0, 2, 200))
        self.assertEqual(found["group"], "validation")
        made = dm.detection(logits, labels, found, {"present": 3, "absent": 200})
        self.assertEqual(made["target_present"], {"of": 3, "scored": 2, "detected": 1, "missed": 1, "missing": 1})
        self.assertEqual(made["target_absent"]["alerts"], 2)
        with self.assertRaisesRegex(DomainError, "there is none"):
            dm.threshold_of([1.0], [1], 0.01)

    def test_a_threshold_chosen_on_held_out_is_refused(self):
        with self.assertRaisesRegex(DomainError, "chosen on the group 'held_out'"):
            dm.check_threshold(threshold_of(group="held_out"))
        row = make_row()
        row["seeds"][0]["threshold"]["group"] = "held_out"
        with self.assertRaisesRegex(DomainError, "a held-out entry never selects one"):
            dm.check_row(row)

    def test_the_target_is_what_the_validation_negatives_resolve(self):
        self.assertEqual(dm.target_of(1152)["resolved_target"], 0.01)
        self.assertAlmostEqual(dm.target_of(144)["resolved_target"], 5 / 144)
        self.assertFalse(dm.target_of(144)["ranked_at_target"])
        with self.assertRaisesRegex(DomainError, "resolve no false-alarm target"):
            dm.target_of(3)

    def test_the_area_under_the_curve_counts_ties_as_one_half(self):
        self.assertEqual(dm.area_under_curve([1.0, 2.0, 2.0, 3.0], [0, 0, 1, 1]), 0.875)
        self.assertIsNone(dm.area_under_curve([1.0], [1]))


class RowTests(unittest.TestCase):
    def test_a_row_of_the_matrix_passes(self):
        for trained in dm.STAGES:
            for tested in dm.STAGES:
                dm.check_row(make_row(trained, tested))

    def test_a_deployed_predictor_with_a_field_derived_from_the_truth_is_refused(self):
        row = make_row("o0_reference", "o3_executed")
        dm.check_row(row)
        row["predictor"]["deployed"] = True
        with self.assertRaisesRegex(DomainError, "holds the field 'weights' derived from o0_reference"):
            dm.check_row(row)
        reads = dm.predictor_record("o3_executed", "o0_reference", [("weights", "o3_executed")], deployed=True)
        with self.assertRaisesRegex(DomainError, "reads o0_reference"):
            dm.check_predictor(reads)

    def test_a_row_of_the_executed_stage_names_the_backend_that_produced_it(self):
        for trained, tested in (("o3_executed", "o3_executed"), ("o0_reference", "o3_executed"), ("o3_executed", "o1_grid")):
            row = make_row(trained, tested)
            row["producer"] = None
            with self.assertRaisesRegex(DomainError, "does not name the backend that produced it"):
                dm.check_row(row)
        row = make_row("o1_grid", "o2_pilot_ls")
        self.assertIsNone(row["producer"])
        dm.check_row(row)

    def test_a_row_states_its_role_its_domain_and_an_open_group(self):
        for change, word in (({"role": "F2"}, "is F1"), ({"training_domain": "ideal"}, "receiver_executed"),
                             ({"group": "held_out"}, "rule 1"), ({"inputs": {"training": "0" * 64}}, "by their hashes"),
                             ({"runs": []}, "the runs behind it")):
            with self.assertRaisesRegex(DomainError, word):
                dm.check_row(dict(make_row(), **change))
        with self.assertRaisesRegex(DomainError, "lacks the field seeds"):
            dm.check_row({key: value for key, value in make_row().items() if key != "seeds"})


class PairTests(unittest.TestCase):
    def test_the_pairs_of_both_families(self):
        self.assertEqual(dm.check_pair(make_row("o1_grid", "o1_grid"), make_row(), "F1", RECORDS), "stage")
        self.assertEqual(dm.check_pair(make_row("o0_reference", "o3_executed"), make_row(), "F2", RECORDS),
                         "training_domain")
        with self.assertRaisesRegex(DomainError, "no pair of the family F1"):
            dm.check_pair(make_row("o0_reference", "o3_executed"), make_row(), "F1", RECORDS)
        with self.assertRaisesRegex(DomainError, "no pair of the family F2"):
            dm.check_pair(make_row("o1_grid", "o3_executed"), make_row(), "F2", RECORDS)

    def test_a_pair_shares_its_budget_its_seeds_its_rule_and_its_cell(self):
        control = make_row()
        for edit, word in ((lambda row: row.update(budget={"sha256": "0" * 64}), "different budgets"),
                           (lambda row: row["seeds"].pop(), "different seeds"),
                           (lambda row: row.update(cell="ota_100mhz"), "differ in cell")):
            row = make_row("o2_pilot_ls", "o2_pilot_ls")
            edit(row)
            with self.assertRaisesRegex(DomainError, word):
                dm.check_pair(row, control, "F1", RECORDS)
        row = make_row("o2_pilot_ls", "o2_pilot_ls")
        row["operating_point"]["target"] = 0.035
        for item in row["seeds"]:
            item["threshold"]["target_false_alarm"] = 0.035
        with self.assertRaisesRegex(DomainError, "different operating points"):
            dm.check_pair(row, control, "F1", RECORDS)

    def test_the_whole_matrix_and_its_pairs(self):
        matrix = whole_matrix()
        found = dm.check_matrix(matrix)
        self.assertEqual((found["rows"], found["matrices"], found["pairs"]), (33, 2, 8))
        self.assertEqual(found["by_family"], {"F1": 6, "F2": 2})
        self.assertEqual(found["by_role"], {"F1": 8, "F2": 2, "exploratory": 22, "deployed_entry": 1})
        self.assertEqual(len(found["cells_realized"]), 15)
        lacking = copy.deepcopy(matrix)
        lacking["rows"] = [row for row in lacking["rows"] if (row["trained_on"], row["tested_on"]) != ("o1_grid", "o0_reference")
                           or row["chain"] != "delay_doppler"]
        with self.assertRaisesRegex(DomainError, "delay_doppler at demo_20mhz is not whole: .* o1_grid and tested on o0_reference"):
            dm.check_matrix(lacking)
        twice = copy.deepcopy(matrix)
        twice["rows"].append(copy.deepcopy(twice["rows"][0]))
        with self.assertRaisesRegex(DomainError, "twice"):
            dm.check_matrix(twice)


class RegistryTests(unittest.TestCase):
    def item(self, **fields):
        made = {"id": "ws-20-cnn-o3-deployed-s11", "cell": "demo_20mhz", "chain": "cusense_like",
                "trained_on": "o3_executed", "support": dm.DEPLOYED_SUPPORT, "seed": 11, "artifact_sha256": "e" * 64,
                "threshold": {key: value for key, value in threshold_of().items() if key != "group"},
                "budget_sha256": "f" * 64, "samples": {}, "settings_sha256": "1" * 64, "directory": "fits/x",
                "engine": {"sha256": "2" * 64, "onnx_sha256": "3" * 64, "library": {}, "device": {}, "precision": "fp32",
                           "artifact_sha256": "e" * 64}}
        made.update(fields)
        return made

    def test_the_registry_names_every_artifact_and_the_engine_of_the_deployed_entry(self):
        found = dm.check_registry({"schema": dm.REGISTRY_SCHEMA, "artifacts": [self.item()]})
        self.assertEqual((found["artifacts"], found["engines"]), (1, 1))
        for change, word in (({"support": dm.PAIRED_SUPPORT}, "no deployed entry"),
                             ({"artifact_sha256": "4" * 64}, "names another artifact"),
                             ({"trained_on": "o2_pilot_ls"}, "pilots alone")):
            with self.assertRaisesRegex(DomainError, word):
                dm.check_registry({"schema": dm.REGISTRY_SCHEMA, "artifacts": [self.item(**change)]})
        with self.assertRaisesRegex(DomainError, "twice"):
            dm.check_registry({"schema": dm.REGISTRY_SCHEMA, "artifacts": [self.item(), self.item()]})


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.study = json.loads(STUDY.read_text(encoding="ascii"))

    def test_the_declared_study_passes_and_declares_one_budget_and_three_seeds(self):
        study = dm.check_study(self.study)
        self.assertEqual(len(set(study["seeds"])), 3)
        self.assertIn(study["seed_of_record"], study["seeds"])
        self.assertEqual(study["operating_point"], {"target": 0.01, "expected_alerts": 5, "group": "validation"})
        self.assertEqual({entry["set"] for entry in study["cells"].values()}, {"ws_pusch_20", "ws_pusch_100"})
        self.assertNotEqual(dm.budget_sha256(study, "cusense_like"), dm.budget_sha256(study, "delay_doppler"))
        for entry in study["cells"].values():
            self.assertTrue((ROOT / entry["config"]).is_file())

    def test_a_study_that_changes_the_rule_is_refused(self):
        for edit, word in ((lambda study: study["seeds"].pop(), "three different seeds"),
                           (lambda study: study.update(seed_of_record=1), "one of the three"),
                           (lambda study: study["operating_point"].update(target=0.05), "rule 2"),
                           (lambda study: study["operating_point"].update(group="held_out"), "rule 2"),
                           (lambda study: study["budget"].pop("delay_doppler"), "per chain"),
                           (lambda study: study["cells"].pop("ota_100mhz"), "both cells"),
                           (lambda study: study.pop("readings"), "lacks the field readings")):
            study = copy.deepcopy(self.study)
            edit(study)
            with self.assertRaisesRegex(DomainError, word):
                dm.check_study(study)


class TreeTests(unittest.TestCase):
    def test_the_files_of_the_step_are_ascii(self):
        for name in NEW_FILES:
            data = (ROOT / name).read_bytes()
            self.assertTrue(data.isascii(), f"{name} holds a byte that is not ASCII")

    def test_the_checker_imports_the_standard_library_alone(self):
        text = (ROOT / NEW_FILES[0]).read_text(encoding="ascii")
        self.assertNotIn("import numpy", text)
        self.assertNotIn("import torch", text)


if __name__ == "__main__":
    unittest.main()
