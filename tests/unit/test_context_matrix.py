#!/usr/bin/env python3
"""Unit gate of implementation index I-14 for what needs no array: python tests/unit/test_context_matrix.py -v

The allocation patterns, their records, the counts that follow from them, and the checker of the
rows of family F12 (ocudu_cuda_isac.evaluation.context_matrix). Every value is one that can be
worked out by hand: the region inner of the cell demo_20mhz is blocks 10 to 33, 288 subcarriers
from subcarrier 120 with 144 pilots on a DM-RS symbol where the whole carrier holds 306; a
pattern that leaves out the second slot of every burst grants 16 of 24 opportunities; 144 pairs
hold 2,304 windows. A held-out pattern in a training or a validation entry is refused with its
name, and a pair whose arms differ in seed, budget, history or split is refused.

Standard library only.
"""

import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import context_matrix as cm  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.evaluation.domain_matrix import DomainError  # noqa: E402

STUDY = ROOT / "experiments/infocom_ws/allocation/context.json"
PATTERNS = ROOT / "experiments/infocom_ws/allocation/patterns"
RECORDS = ROOT / "experiments/infocom_ws"
DRAFT = {"protocol": "W", "version": 1, "status": "draft"}


def study_of():
    return json.loads(STUDY.read_text(encoding="ascii"))


def refusal(case, action):
    with case.assertRaises(DomainError) as caught:
        action()
    return str(caught.exception)


def threshold(logit=0.5, negatives=96, allowed=5):
    return {"logit": logit, "target_false_alarm": 5 / 96, "negatives": negatives, "allowed": allowed, "exceeding": allowed,
            "group": "validation", "rule": "a unit threshold"}


def seed_of(seed, area=0.9, detected=40):
    return {"seed": seed, "artifact_sha256": f"{seed % 10}" * 64, "threshold": threshold(),
            "detection": {"target_present": {"of": 96, "scored": 96, "detected": detected, "missed": 96 - detected,
                                             "missing": 0},
                          "target_absent": {"of": 96, "scored": 96, "alerts": 5, "quiet": 91, "missing": 0},
                          "area_under_curve": area}}


def row_of(arm="none", scope=cm.SEEN_SCOPE, cell="demo_20mhz", seeds=(1, 2, 3), area=0.9, study=None):
    """One row of the context matrix as the job writes it, with the fields that its checker reads."""
    study = study or study_of()
    patterns = cm.patterns_of(study)
    names = list(cm.SEEN) if scope == cm.SEEN_SCOPE else [scope]
    reference = arm == cm.REFERENCE_LABEL
    row = {"schema": cm.ROW_SCHEMA, "id": cm.row_id(cm.CELL_SHORT[cell], arm, scope),
           "role": cm.REFERENCE_LABEL if reference else cm.FAMILY, "cell": cell, "set": "ws_pusch_20",
           "group": "validation", "stage": cm.STAGE, "support": cm.SUPPORT,
           "chain": cm.REFERENCE_CHAIN if reference else cm.CHAIN,
           "model": cm.REFERENCE_MODEL if reference else cm.MODEL, "conditioning": None if reference else arm,
           "patterns": {"scope": scope, "names": names, "digests": {name: patterns[name]["sha256"] for name in names},
                        "held_out": False},
           "history": {"entry": "cusense_window", "spec_sha256": "a" * 64, "slots": 3, "least": 1},
           "inputs": {"training": "b" * 64, "validation": "c" * 64}, "budget": {"sha256": "d" * 64},
           "operating_point": {"group": "validation", "target": 5 / 96, "negatives": 96, "needed": 500,
                               "ranked_at_target": False},
           "producer": {"backend": "cuda", "path": "resident", "steps": ["pilot_ls", "frequency_interpolation"]},
           "predictor": dm.predictor_record(cm.STAGE, cm.STAGE, [("weights", cm.STAGE), ("threshold", cm.STAGE)], True),
           "seeds": [seed_of(seed, area) for seed in seeds], "summary": {}, "floor": None,
           "cells": cm.cell_ids(cell, arm, scope), "runs": ["validation-00-full"],
           "labels": [cm.REFERENCE_LABEL] if reference else []}
    row["floor"] = cm.floor_record(row, study["floor"])
    return row


class RangeTests(unittest.TestCase):
    def test_the_region_inner_of_demo_20mhz_is_288_subcarriers_from_subcarrier_120_with_144_pilots(self):
        ranges = study_of()["ranges"]["demo_20mhz"]
        inner, full = cm.placement(ranges["inner"]), cm.placement(ranges["full"])
        self.assertEqual((inner["first_block"], inner["first_block"] + inner["blocks"] - 1), (10, 33))
        self.assertEqual((inner["first_subcarrier"], inner["subcarriers"], inner["pilots_per_dmrs_symbol"]), (120, 288, 144))
        self.assertEqual((full["first_subcarrier"], full["subcarriers"], full["pilots_per_dmrs_symbol"]), (0, 612, 306))

    def test_the_ranges_of_both_cells_are_the_whole_carrier_its_two_halves_a_region_and_twelve_blocks(self):
        study = study_of()
        self.assertEqual(study["ranges"]["demo_20mhz"], cm.default_ranges(51, {"first_block": 10, "blocks": 24}))
        self.assertEqual(study["ranges"]["ota_100mhz"], cm.default_ranges(273, {"first_block": 10, "blocks": 128}))
        wide = study["ranges"]["ota_100mhz"]
        self.assertEqual((wide["low"], wide["high"]), ({"first_block": 0, "blocks": 136}, {"first_block": 136, "blocks": 137}))
        self.assertEqual(wide["narrow"], {"first_block": 130, "blocks": 12})
        self.assertEqual(cm.placement(wide["inner"])["subcarriers"], 1536)
        for name, blocks in (("demo_20mhz", 51), ("ota_100mhz", 273)):
            cm.check_ranges(study["ranges"][name], blocks, name)

    def test_a_range_outside_the_carrier_or_halves_that_overlap_are_refused(self):
        ranges = cm.default_ranges(51, {"first_block": 10, "blocks": 24})
        beyond = dict(ranges, inner={"first_block": 40, "blocks": 24})
        self.assertIn("inside the 51 blocks", refusal(self, lambda: cm.check_ranges(beyond, 51, "demo_20mhz")))
        halves = dict(ranges, high={"first_block": 24, "blocks": 27})
        self.assertIn("share no block", refusal(self, lambda: cm.check_ranges(halves, 51, "demo_20mhz")))
        wide = dict(ranges, narrow={"first_block": 19, "blocks": 13})
        self.assertIn("twelve blocks in the middle", refusal(self, lambda: cm.check_ranges(wide, 51, "demo_20mhz")))
        self.assertIn("the whole carrier", refusal(self, lambda: cm.check_ranges(ranges, 52, "demo_20mhz")))


class PatternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = study_of()
        cls.patterns = cm.patterns_of(cls.study)

    def test_four_patterns_are_seen_and_four_are_held_out(self):
        self.assertEqual(tuple(self.patterns), cm.SEEN + cm.HELD_OUT)
        self.assertEqual([name for name, record in self.patterns.items() if record["held_out"]], list(cm.HELD_OUT))
        self.assertEqual(cm.SEEN, ("full", "inner", "full_inner", "full_skip2"))
        self.assertEqual(cm.HELD_OUT, ("low_high", "narrow", "inner_skip1", "random"))

    def test_each_rule_gives_the_ranges_that_its_words_state(self):
        given = {name: [item["range"] for item in record["opportunities"]] for name, record in self.patterns.items()}
        self.assertEqual(given["full"], ["full"] * 24)
        self.assertEqual(given["inner"], ["inner"] * 24)
        self.assertEqual(given["full_inner"], ["full", "inner"] * 12)
        self.assertEqual(given["full_skip2"], ["full", None, "full"] * 8)
        self.assertEqual(given["low_high"], ["low", "high"] * 12)
        self.assertEqual(given["narrow"], ["narrow"] * 24)
        self.assertEqual(given["inner_skip1"], [None, "inner", "inner"] * 8)
        counts = {name: (record["counts"]["granted"], record["counts"]["eligible_windows"])
                  for name, record in self.patterns.items()}
        self.assertEqual(counts["full_skip2"], (16, 8))
        self.assertEqual(counts["inner_skip1"], (16, 8))
        self.assertEqual(counts["full"], (24, 8))
        # The slots that a window holds under a pattern, in order.
        self.assertEqual(cm.window_slots(self.patterns["full_skip2"], 3), [0, 2])
        self.assertEqual(cm.window_slots(self.patterns["inner_skip1"], 0), [1, 2])

    def test_the_seeded_draw_is_one_realization_that_depends_on_its_seed_its_name_and_the_index_alone(self):
        record = self.patterns["random"]
        given = [item["range"] for item in record["opportunities"]]
        self.assertEqual(given[:9], ["high", "narrow", "high", "high", "narrow", "narrow", "inner", "full", None])
        self.assertEqual((record["counts"]["granted"], record["counts"]["not_granted"]), (23, 1))
        self.assertEqual(set(given), {"full", "inner", "low", "high", "narrow", None})
        rule = self.study["patterns"]["random"]["rule"]
        # A longer episode holds the same draws at the same indices, and another seed gives another realization.
        self.assertEqual(cm.realize("random", rule, 16, 3)[:24], given)
        self.assertNotEqual(cm.realize("random", dict(rule, seed=rule["seed"] + 1), 8, 3), given)
        self.assertEqual(cm.draw(20261212, "random", 0, 6), cm.draw(20261212, "random", 0, 6))

    def test_the_records_of_the_tree_are_those_that_the_study_declares(self):
        for name, record in self.patterns.items():
            held = json.loads((PATTERNS / f"{name}.json").read_text(encoding="ascii"))
            self.assertEqual(held, record, name)
            self.assertEqual(cm.check_pattern(held)["sha256"], record["sha256"])
        self.assertEqual(sorted(path.stem for path in PATTERNS.glob("*.json")), sorted(cm.PATTERNS))

    def test_a_changed_pattern_is_another_record(self):
        record = copy.deepcopy(self.patterns["full_skip2"])
        record["opportunities"][1]["range"] = "full"
        self.assertIn("does not have the hash it names", refusal(self, lambda: cm.check_pattern(record)))
        record["sha256"] = dm.sha256_of({key: value for key, value in record.items() if key != "sha256"})
        self.assertIn("are not those that its rule gives", refusal(self, lambda: cm.check_pattern(record)))
        relabeled = copy.deepcopy(self.patterns["low_high"])
        relabeled["held_out"] = False
        self.assertIn("are held out", refusal(self, lambda: cm.check_pattern(relabeled)))
        declared = dict(self.study["patterns"]["narrow"], held_out=False)
        self.assertIn("is held out where it is one of", refusal(self, lambda: cm.pattern_record(
            "narrow", declared, self.study["ranges"], 8, 3)))
        self.assertIn("leaves out the slot 3", refusal(self, lambda: cm.realize(
            "x", {"kind": "skip", "range": "full", "burst_slot": 3}, 8, 3)))

    def test_what_an_opportunity_is_given_at_a_cell(self):
        mixed = self.patterns["full_inner"]
        self.assertEqual(cm.allocation_of(mixed, "demo_20mhz", 1),
                         {"first_block": 10, "blocks": 24, "first_subcarrier": 120, "subcarriers": 288,
                          "pilots_per_dmrs_symbol": 144, "range": "inner"})
        self.assertEqual(cm.allocation_of(mixed, "ota_100mhz", 0)["subcarriers"], 3276)
        self.assertIsNone(cm.allocation_of(self.patterns["full_skip2"], "demo_20mhz", 4))
        self.assertIn("holds no opportunity 24", refusal(self, lambda: cm.allocation_of(mixed, "demo_20mhz", 24)))

    def test_a_held_out_pattern_in_a_training_or_a_validation_entry_is_refused_with_its_name(self):
        for name in cm.HELD_OUT:
            for group in ws.OPEN_GROUPS:
                said = refusal(self, lambda: cm.check_use(self.patterns[name], group, DRAFT))
                self.assertIn(f"the pattern {name} is held out", said)
                self.assertIn(f"a {group} entry was named under it", said)
            # The reference pair of I-02 is read by no model and may be replayed under any pattern.
            cm.check_use(self.patterns[name], cm.FIXTURE_GROUP, DRAFT)
        for name in cm.SEEN:
            for group in ws.OPEN_GROUPS:
                cm.check_use(self.patterns[name], group, DRAFT)
        # A held-out entry is read under the frozen protocol alone, and a reserve entry by no run of version 1.
        self.assertIn("an entry of held_out under the pattern low_high",
                      refusal(self, lambda: cm.check_use(self.patterns["low_high"], "held_out", DRAFT)))
        self.assertIn("an entry of reserve", refusal(self, lambda: cm.check_use(self.patterns["full"], "reserve", DRAFT)))
        self.assertIn("is no group of a set", refusal(self, lambda: cm.check_use(self.patterns["full"], "test", DRAFT)))

    def test_the_eligible_counts_follow_from_the_pattern_and_the_split_with_their_denominators(self):
        full = cm.eligible_counts(self.patterns["full"], 144)
        self.assertEqual(full["windows"], {"of": 2304, "eligible": 2304, "without_a_grant": 0})
        self.assertEqual(full["target_absent"], {"of": 1152, "eligible": 1152})
        self.assertEqual(full["records"], {"of": 6912, "granted": 6912})
        skip = cm.eligible_counts(self.patterns["full_skip2"], 144)
        self.assertEqual((skip["windows"]["eligible"], skip["records"]), (2304, {"of": 6912, "granted": 4608}))
        # The four seen patterns together hold the negatives that a threshold of this step is frozen on.
        self.assertEqual(sum(cm.eligible_counts(self.patterns[name], 144)["target_absent"]["eligible"] for name in cm.SEEN),
                         4608)
        self.assertEqual(cm.eligible_counts(self.patterns["random"], 72)["records"], {"of": 3456, "granted": 3312})
        # A period without a grant holds no record, and nothing decides on it.
        none = cm.pattern_record("random", {"held_out": True, "states": "a draw of no grant and one range",
                                            "rule": {"kind": "draw", "choices": [None, "full"], "seed": 3}},
                                 self.study["ranges"], 8, 1)
        empty = none["counts"]["windows"] - none["counts"]["eligible_windows"]
        self.assertGreater(empty, 0)
        self.assertEqual(cm.eligible_counts(none, 10)["windows"]["without_a_grant"], 20 * empty)


class StudyTests(unittest.TestCase):
    def test_the_study_of_the_tree_is_declared_whole(self):
        study = cm.check_study(study_of())
        self.assertEqual((study["index"], study["selector"], study["families"]), ("I-14", "causal_encoders", ["F12"]))
        self.assertEqual(study["seeds"], [20261213, 20261214, 20261215])
        self.assertEqual((study["model"]["entry"], study["model"]["heads"]), ("gru", ["presence"]))
        self.assertEqual(study["conditioning"]["entries"], ["none", "mask_time_state"])
        self.assertEqual(study["episode"], {"periods": 8, "burst_slots": 3})
        self.assertEqual((study["floor"]["value"], study["floor"]["rule"]), (0.75, 14))
        self.assertEqual(study["reference"], {"chain": "cusense_like", "arm": "o3-deployed", "label": "reference"})
        self.assertGreaterEqual(len(study["readings"]), 8)
        self.assertEqual((study["probe"]["entries"], study["probe"]["entries_per_run"], study["probe"]["epochs"]),
                         ({"training": 4, "validation": 3}, 3, 12))
        self.assertEqual(sorted(study["probe"]["rates"]), ["fit", "runs"])
        # The budget of the fit is that of I-06: Adam, the same rate, batch and epochs, and the same seeds.
        accepted = json.loads((ROOT / study["job_of"]["study"]).read_text(encoding="ascii"))
        self.assertEqual(study["budget"]["optimizer"], accepted["budget"]["cusense_like"]["optimizer"])
        self.assertEqual((study["seeds"], study["seed_of_record"]), (accepted["seeds"], accepted["seed_of_record"]))
        self.assertEqual(study["operating_point"], accepted["operating_point"])

    def test_a_study_that_changes_what_the_card_fixes_is_refused(self):
        def changed(edit):
            study = study_of()
            edit(study)
            return refusal(self, lambda: cm.check_study(study))

        self.assertIn("the entry gru on the head presence", changed(lambda s: s["model"].update(entry="transformer")))
        self.assertIn("the entry gru on the head presence",
                      changed(lambda s: s["model"].update(heads=["presence", "position"])))
        self.assertIn("none is the control", changed(lambda s: s["conditioning"].update(entries=["none", "mask"])))
        self.assertIn("the three seeds of I-06", changed(lambda s: s.update(seeds=s["seeds"][:2])))
        self.assertIn("a second time, on the first seed", changed(lambda s: s["spread"].update(seed=s["seeds"][1])))
        self.assertIn("rule 2", changed(lambda s: s["operating_point"].update(target=0.05)))
        self.assertIn("the floor of rule 14", changed(lambda s: s["floor"].update(rule=2)))
        self.assertIn("is held out where it is one of", changed(lambda s: s["patterns"]["random"].update(held_out=False)))
        self.assertIn("the stage o3_executed", changed(lambda s: s.update(stage="o2_pilot_ls")))
        self.assertIn("under the label reference", changed(lambda s: s["reference"].update(arm="o2")))
        self.assertIn("lacks the field readings", changed(lambda s: s.pop("readings")))
        # A quick check that gives a cost holds runs of two sizes and a loop long enough to reach its rate (rule 23).
        self.assertIn("runs of two sizes", changed(lambda s: s["probe"].update(entries={"training": 6, "validation": 3})))
        self.assertIn("runs of two sizes", changed(lambda s: s["probe"].update(entries_per_run=5)))
        self.assertIn("a fit of eight epochs or more", changed(lambda s: s["probe"].update(epochs=3)))
        self.assertIn("the rates it measures", changed(lambda s: s["probe"].pop("rates")))
        self.assertIn("holds a field it does not define", changed(lambda s: s.update(transformer={})))

    def test_the_planned_cells_of_the_cell_list_are_those_of_the_step(self):
        cells = [json.loads(text) for text in (RECORDS / ws.CELLS_FILE).read_text(encoding="ascii").splitlines() if text]
        mine = {cell["id"]: cell for cell in cells if "I-14" in cell["built_in"]}
        self.assertEqual(sorted(mine), sorted(cm.planned_ids()))
        self.assertEqual(len(mine), 12)
        for name, cell in mine.items():
            self.assertEqual((cell["family"], cell["claim"], cell["group"]), ("F12", "C1", "held_out"), name)
            arm = name.split("-")[2]
            self.assertEqual(cell["run"]["axes"].get("conditioning"), None if arm == "reference" else arm)
            self.assertEqual(cell["run"]["axes"]["model"], "cusense_cnn" if arm == "reference" else "gru")
            self.assertEqual(cell["paired_with"], name.replace("mask_time_state", "none") if arm == "mask_time_state"
                             else None)
        # The row of an arm under the seen patterns together is the build of its planned cell, and no other row is.
        self.assertEqual(cm.cell_ids("demo_20mhz", "none", cm.SEEN_SCOPE), ["f12-20-none-seen"])
        self.assertEqual(cm.cell_ids("ota_100mhz", cm.REFERENCE_LABEL, cm.SEEN_SCOPE), ["f12-100-reference-seen"])
        self.assertEqual(cm.cell_ids("demo_20mhz", "none", "full"), [])
        self.assertIn("conditioning", ws.AXES)


class RowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = study_of()
        cls.arm = row_of("mask_time_state", study=cls.study)
        cls.control = row_of("none", study=cls.study)
        cls.reference = row_of(cm.REFERENCE_LABEL, study=cls.study)

    def changed(self, row, **fields):
        made = copy.deepcopy(row)
        made.update(copy.deepcopy(fields))
        return made

    def test_the_rows_of_a_build_pass_their_checker_and_one_pair_varies_the_conditioning(self):
        for row in (self.arm, self.control, self.reference):
            cm.check_row(row)
        self.assertEqual(cm.check_pair(self.arm, self.control), "conditioning")
        self.assertEqual(cm.pairs_of([self.arm, self.control, self.reference]),
                         [("f12-20-mask_time_state-seen", "f12-20-none-seen", "conditioning")])

    def test_arms_that_differ_in_seed_budget_history_or_split_are_no_pair(self):
        seeds = copy.deepcopy(self.arm["seeds"])
        seeds[0]["seed"] = 99
        cases = {
            "fitted on different seeds": self.changed(self.arm, seeds=seeds),
            "fitted on different budgets": self.changed(self.arm, budget={"sha256": "e" * 64}),
            "read different histories": self.changed(self.arm, history=dict(self.arm["history"], spec_sha256="f" * 64)),
            "were not formed from the same split": self.changed(self.arm, inputs=dict(self.arm["inputs"],
                                                                                    validation="0" * 64)),
            "are at different operating points": self.changed(self.arm, operating_point=dict(
                self.arm["operating_point"], target=0.01)),
            "differ in cell": self.changed(self.arm, cell="ota_100mhz"),
            "were formed under different patterns": row_of("mask_time_state", "full", study=self.study),
        }
        for words, other in cases.items():
            self.assertIn(words, refusal(self, lambda other=other: cm.check_pair(other, self.control)), words)
        # A history of another length is another history as well.
        shorter = self.changed(self.arm, history=dict(self.arm["history"], slots=2))
        self.assertIn("read different histories", refusal(self, lambda: cm.check_pair(shorter, self.control)))

    def test_the_control_is_the_arm_none_and_the_reference_row_is_an_arm_of_no_pair(self):
        self.assertIn("the control is the arm none", refusal(self, lambda: cm.check_pair(self.control, self.arm)))
        said = refusal(self, lambda: cm.check_pair(self.reference, self.control))
        self.assertIn("carries the label reference", said)
        self.assertIn("an arm of no pair", said)
        self.assertEqual(cm.pairs_of([self.control, self.reference]), [])

    def test_a_row_under_a_held_out_pattern_or_on_a_held_out_group_is_refused(self):
        wrong = "narrow"
        patterns = cm.patterns_of(self.study)
        held = self.changed(self.arm, patterns={"scope": wrong, "names": [wrong],
                                                "digests": {wrong: patterns[wrong]["sha256"]}, "held_out": True})
        said = refusal(self, lambda: cm.check_row(held))
        self.assertIn("under the pattern narrow", said)
        self.assertIn("no training and no validation entry holds a held-out pattern", said)
        self.assertIn("held_out is read under the frozen protocol alone",
                      refusal(self, lambda: cm.check_row(self.changed(self.arm, group="held_out"))))
        mixed = self.changed(self.arm, patterns=dict(self.arm["patterns"], names=["full", "inner"],
                                                     digests={name: patterns[name]["sha256"] for name in ("full", "inner")}))
        self.assertIn("other patterns than that scope holds", refusal(self, lambda: cm.check_row(mixed)))

    def test_a_threshold_is_frozen_on_validation_negatives_and_a_field_outside_the_record_is_refused(self):
        seeds = copy.deepcopy(self.arm["seeds"])
        seeds[0]["threshold"]["group"] = "held_out"
        self.assertIn("frozen on the validation negatives of its own arm",
                      refusal(self, lambda: cm.check_row(self.changed(self.arm, seeds=seeds))))
        self.assertIn("holds the field truth", refusal(self, lambda: cm.check_row(self.changed(self.arm, truth=1))))
        self.assertIn("lacks the field history", refusal(self, lambda: cm.check_row(
            {key: value for key, value in self.arm.items() if key != "history"})))
        self.assertIn("does not name the backend that produced it", refusal(self, lambda: cm.check_row(
            self.changed(self.arm, producer={}))))
        self.assertIn("reads no conditioning input", refusal(self, lambda: cm.check_row(
            self.changed(self.reference, conditioning="none"))))
        self.assertIn("the model gru under one of", refusal(self, lambda: cm.check_row(
            self.changed(self.arm, conditioning="mask"))))

    def test_an_arm_under_its_floor_is_blocked_under_every_pattern_and_is_in_no_pair(self):
        low = row_of("mask_time_state", area=0.6, study=self.study)
        part = row_of("mask_time_state", "inner", area=0.95, study=self.study)
        self.assertEqual((low["floor"]["kind"], low["floor"]["passes"]), ("arm_of_a_pair", False))
        self.assertEqual((part["floor"]["kind"], part["floor"]["passes"]), ("reported", True))
        blocked = cm.blocked_of([low, part, self.control, self.reference])
        self.assertEqual([item["row"] for item in blocked], [low["id"], part["id"]])
        self.assertIn("under the declared floor of 0.75", blocked[0]["reason"])
        barred = [item["row"] for item in blocked]
        self.assertIn("is under its floor and is a blocked row", refusal(self, lambda: cm.check_pair(low, self.control, barred)))
        self.assertEqual(cm.pairs_of([low, part, self.control, row_of("none", "inner", study=self.study)], barred), [])
        self.assertIsNone(self.reference["floor"])
        self.assertEqual(cm.area_of(low), 0.6)

    def test_a_difference_is_larger_than_the_spread_of_a_fit_only_in_every_seed(self):
        differences = [{"difference": 0.05}, {"difference": -0.04}, {"difference": 0.06}]
        self.assertTrue(cm.exceeds_spread(differences, 0.01))
        self.assertFalse(cm.exceeds_spread(differences, 0.045))
        # A value that is no number exceeds nothing (rule 38 of the testing page).
        self.assertFalse(cm.exceeds_spread(differences, None))
        self.assertFalse(cm.exceeds_spread(differences, float("nan")))
        self.assertFalse(cm.exceeds_spread(differences + [{"difference": None}], 0.01))
        self.assertFalse(cm.exceeds_spread(differences + [{"difference": float("nan")}], 0.01))
        self.assertFalse(cm.exceeds_spread([], 0.01))


class MatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = study_of()
        patterns = cm.patterns_of(cls.study)
        pairs = {"training": 360, "validation": 144, "held_out": 72, "reserve": 36}
        rows = [row_of(arm, scope, study=cls.study) for arm in cm.ENTRIES + (cm.REFERENCE_LABEL,)
                for scope in (cm.SEEN_SCOPE,) + cm.SEEN]
        cls.matrix = {"schema": cm.MATRIX_SCHEMA, "rows": rows, "blocked": [],
                      "patterns": {name: {"record": record, "sha256": record["sha256"],
                                          "eligible": {group: cm.eligible_counts(record, count)
                                                       for group, count in pairs.items()}}
                                   for name, record in patterns.items()}}

    def test_the_matrix_of_a_cell_holds_fifteen_rows_five_pairs_and_every_pattern(self):
        counts = cm.check_matrix(self.matrix)
        self.assertEqual((counts["rows"], counts["pairs"], counts["blocked"]), (15, 5, 0))
        self.assertEqual(counts["by_role"], {"F12": 10, "reference": 5})
        self.assertEqual(counts["cells_realized"], ["f12-20-mask_time_state-seen", "f12-20-none-seen",
                                                    "f12-20-reference-seen"])
        # The order of the keys of a record that was written and read again does not matter.
        again = json.loads(json.dumps(self.matrix, sort_keys=True))
        self.assertEqual(cm.check_matrix(again), counts)

    def test_a_matrix_that_lacks_a_pattern_or_names_another_record_of_one_is_refused(self):
        lacking = copy.deepcopy(self.matrix)
        del lacking["patterns"]["random"]
        self.assertIn("every pattern of the step", refusal(self, lambda: cm.check_matrix(lacking)))
        other = copy.deepcopy(self.matrix)
        other["rows"][0]["patterns"]["digests"]["full"] = "9" * 64
        self.assertIn("names another record of the pattern full", refusal(self, lambda: cm.check_matrix(other)))
        twice = copy.deepcopy(self.matrix)
        twice["rows"].append(copy.deepcopy(twice["rows"][0]))
        self.assertIn("a row is in the matrix twice", refusal(self, lambda: cm.check_matrix(twice)))
        counts = copy.deepcopy(self.matrix)
        del counts["patterns"]["full"]["eligible"]["reserve"]
        self.assertIn("for every group, with their denominators", refusal(self, lambda: cm.check_matrix(counts)))

    def registry(self, **changes):
        def artifact(entry, seed, role="arm"):
            return dict({"id": f"ws-20-gru-{entry}-s{seed}" + ("-again" if role == "spread" else ""), "cell": "demo_20mhz",
                         "chain": cm.CHAIN, "model": cm.MODEL, "conditioning": entry, "role": role,
                         "trained_on": cm.STAGE, "support": cm.SUPPORT, "seed": seed, "artifact_sha256": "1" * 64,
                         "threshold": {"logit": 0.1, "negatives": 96, "allowed": 5, "exceeding": 5},
                         "budget_sha256": "2" * 64, "samples": {}, "settings_sha256": "3" * 64, "directory": "fits",
                         "patterns": sorted(cm.SEEN)}, **changes)
        items = [artifact(entry, seed) for entry in cm.ENTRIES for seed in (1, 2, 3)]
        items.append(artifact("mask_time_state", 1, "spread"))
        return {"schema": dm.REGISTRY_SCHEMA, "artifacts": items}

    def test_the_registry_holds_both_arms_on_the_same_seeds_and_the_second_fit_of_one(self):
        counts = cm.check_registry(self.registry())
        self.assertEqual((counts["artifacts"], counts["by_arm"], counts["spread"]),
                         (7, {"mask_time_state": 3, "none": 3}, 1))
        held = self.registry(patterns=["full", "narrow"])
        self.assertIn("no training and no validation entry holds a held-out pattern",
                      refusal(self, lambda: cm.check_registry(held)))
        one = self.registry()
        one["artifacts"] = [item for item in one["artifacts"] if item["conditioning"] == "none"]
        self.assertIn("both arms on the same seeds", refusal(self, lambda: cm.check_registry(one)))
        uneven = self.registry()
        uneven["artifacts"] = uneven["artifacts"][1:]
        self.assertIn("both arms on the same seeds", refusal(self, lambda: cm.check_registry(uneven)))
        self.assertIn("is no arm of F12", refusal(self, lambda: cm.check_registry(self.registry(model="cusense_cnn"))))


if __name__ == "__main__":
    unittest.main()
