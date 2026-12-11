#!/usr/bin/env python3
"""Unit tests of the controls of the stage matrix (implementation index I-06.5, selector domain_matrix).

The declared study as the tree holds it, and the vectors of its card that need no job: the two
targets in exact arithmetic, the threshold of a count of alerts, the counts by condition, the
families and the cells that a row realizes against the cell list, the background that a row may
name, the floors, the paired statistic of rule 5 and the spread of two fits. Then the windows of
the family F13 from the plan of the tool: their sample times, their acquisition times and what a
moving return keeps behind their window mean.

The rows, the pairs and the records of a job are tested in tests/unit/test_stage_controls_driver.py,
on a job that the stages of the tool wrote.

    python tests/unit/test_stage_controls.py -v
"""

import cmath
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import numpy as np
except ImportError:  # the gate of the step runs where NumPy is
    np = None
try:  # the evaluator of the windows imports the accepted front end, which imports PyTorch
    import torch  # noqa: F401
except ImportError:
    torch = None

from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import stage_controls as sc  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

NEEDS = "the windows of the step need NumPy and PyTorch"
STUDY = ROOT / "experiments/infocom_ws/matrix/controls.json"
RECORDS = ROOT / "experiments/infocom_ws"
COMMON = {"alerts": 5, "of": 144}


def refusal(test, action):
    with test.assertRaises(sc.DomainError) as caught:
        action()
    return str(caught.exception)


def study():
    return json.loads(STUDY.read_text(encoding="ascii"))


class StudyTests(unittest.TestCase):
    def test_the_study_of_the_tree_names_the_accepted_job_and_declares_what_the_card_asks(self):
        found = sc.check_study(study())
        job = found["job_of"]
        # The job that this step reads is named by its plan, and its study file by the bytes that the tree holds.
        self.assertEqual((job["index"], job["plan_sha256_16"]), ("I-06", "dc4bc8fc82e64f67"))
        self.assertEqual(hashlib.sha256((ROOT / job["study"]).read_bytes()).hexdigest(), job["study_sha256"])
        self.assertEqual(found["families"], ["F1", "F13", "F14"])
        self.assertEqual({tag: (window["periods"], window["doppler"]) for tag, window in found["windows"].items()},
                         {"p1": (1, "ndft"), "p2": (2, "ndft"), "p4": (4, "ndft"), "p8": (8, "ndft"), "p8s1": (8, "fft")})
        self.assertEqual([found["windows"][tag]["doppler_grid"] for tag in ("p1", "p2", "p4", "p8", "p8s1")],
                         [{"bins": 5, "step_hz": 360.0}, {"bins": 5, "step_hz": 50.0}, {"bins": 5, "step_hz": 50.0},
                          {"bins": 9, "step_hz": 25.0}, None])
        self.assertEqual((found["window_of_record"], found["static"], found["oracle_stage"]),
                         ("p8", "window_mean", "o0_reference"))
        self.assertEqual(found["targets"], {"rule_2": {"target": 0.01, "expected_alerts": 5}, "common": COMMON})
        self.assertEqual((found["control"]["delay_bound_ns"], found["control"]["same_bytes"]), (200.0, {"o1": "o2"}))
        self.assertEqual((found["floors"]["value"], found["floors"]["arms"]["statistics"],
                          found["floors"]["arms"]["delay_doppler"]),
                         (0.75, ["template_delay"], {"windows": ["p8", "p8s1"], "stages": ["o2_pilot_ls", "o3_executed"]}))
        self.assertEqual(found["position"]["within_m"], [0.5, 1.0, 2.0])
        self.assertGreaterEqual(len(found["readings"]), 8)
        self.assertTrue(STUDY.read_bytes().isascii())

    def test_a_study_that_declares_something_else_is_refused(self):
        changes = (
            ("another index", lambda item: item.update(index="I-06"), "is no ws-stage-controls/v1 object of I-06.5"),
            ("a field of its own", lambda item: item.update(window="p4"), "holds a field it does not define"),
            ("no floors", lambda item: item.pop("floors"), "lacks the field floors"),
            ("its windows in another order",
             lambda item: item.update(windows=dict(reversed(list(item["windows"].items())))), "in order: p1, p2, p4, p8, p8s1"),
            ("a window of record of four periods", lambda item: item["windows"]["p8"].update(periods=4), "eight periods"),
            ("an ndft without its grid", lambda item: item["windows"]["p2"].update(doppler_grid=None), "declares its Doppler grid"),
            ("the demonstration on every symbol", lambda item: item["windows"]["p8s1"].update(reference_symbols="every"),
             "reads one symbol of one slot"),
            ("no static removal", lambda item: item.update(static="none"), "the static step is window_mean"),
            ("a fit on the stored channel",
             lambda item: item.update(fitted_stages=["o0_reference"] + item["fitted_stages"]), "is an oracle row"),
            ("a common target above one", lambda item: item["targets"].update(common={"alerts": 200, "of": 144}),
             "two targets"),
            ("another target of rule 2", lambda item: item["targets"]["rule_2"].update(target=0.05), "two targets"),
            ("a floor at chance", lambda item: item["floors"].update(value=0.5), "above 0.5 and below 1"),
            ("a floor on training windows", lambda item: item["floors"].update(group="training"), "on validation windows"),
            ("a statistic of its own", lambda item: item["control"].update(statistics=["template_energy"]),
             "declares its statistics"),
            ("a job without its hash", lambda item: item["job_of"].update(plan_sha256_16="dc4b"), "job_of names the accepted job"),
        )
        for what, change, words in changes:
            wrong = study()
            change(wrong)
            self.assertIn(words, refusal(self, lambda wrong=wrong: sc.check_study(wrong)), what)


class OperatingPointTests(unittest.TestCase):
    def test_5_of_144_allows_5_10_20_and_40_alerts_in_exact_arithmetic(self):
        self.assertEqual([sc.common_allowed(count, COMMON) for count in (144, 288, 576, 1152)], [5, 10, 20, 40])
        # Counts that are no multiple of 144 are floored, in integers: no product of a float decides one.
        self.assertEqual([sc.common_allowed(count, COMMON) for count in (0, 28, 29, 143, 145, 1151)], [0, 0, 1, 4, 5, 39])
        for count in range(1, 3000):
            self.assertEqual(sc.common_allowed(count, COMMON), (5 * count) // 144)
        self.assertIn("a whole number", refusal(self, lambda: sc.common_allowed(1.5, COMMON)))

    def test_each_window_resolves_its_own_target_by_rule_2(self):
        # The windows of 1, 2, 4 and 8 periods hold 1,152, 576, 288 and 144 validation negatives.
        found = {count: sc.operating_point(count, COMMON) for count in (1152, 576, 288, 144)}
        self.assertEqual({count: (point["target"], point["allowed"], point["ranked_at_target"], point["common"]["allowed"])
                          for count, point in found.items()},
                         {1152: (0.01, 11, True, 40), 576: (0.01, 5, True, 20), 288: (5 / 288, 5, False, 10),
                          144: (5 / 144, 5, False, 5)})
        for point in found.values():
            self.assertEqual((point["group"], point["needed"], point["resolved"]), ("validation", 500, True))
        # Fewer negatives than expected alerts resolve nothing: refused, but for a quick check, which says so.
        self.assertIn("resolve no false-alarm target", refusal(self, lambda: sc.operating_point(4, COMMON)))
        quick = sc.operating_point(4, COMMON, quick=True)
        self.assertEqual((quick["resolved"], quick["target"], quick["allowed"], quick["common"]["allowed"]),
                         (False, 0.0, 0, 0))

    def test_a_threshold_lets_a_count_of_its_negatives_through_and_reads_no_positive(self):
        scores = [9.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0, 8.0]
        labels = [1, 0, 0, 0, 0, 0, 0, 1]
        found = sc.threshold_at(scores, labels, 2, 2 / 6)
        self.assertEqual((found["logit"], found["negatives"], found["allowed"], found["exceeding"], found["group"]),
                         (3.0, 6, 2, 2, "validation"))
        moved = sc.threshold_at([-50.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0, 50.0], labels, 2, 2 / 6)
        self.assertEqual(moved["logit"], found["logit"])
        self.assertEqual(sc.threshold_at(scores, labels, 0, 0.0)["logit"], 5.0)
        self.assertEqual(sc.threshold_at(scores, labels, 99, 0.9)["logit"], 0.0)
        # Ties at the threshold are not alerts: no more negatives lie above it than the count allows.
        tied = sc.threshold_at([1.0, 1.0, 1.0, 0.0], [0, 0, 0, 0], 1, 0.25)
        self.assertEqual((tied["logit"], tied["exceeding"]), (1.0, 0))
        self.assertIn("there is none", refusal(self, lambda: sc.threshold_at([1.0], [1], 0, 0.0)))
        self.assertIn("a whole number", refusal(self, lambda: sc.threshold_at(scores, labels, 0.5, 0.1)))

    def test_a_seed_states_its_decisions_at_both_targets(self):
        scores = [float(value) for value in range(288)] + [float(value) + 200.5 for value in range(288)]
        labels = [0] * 288 + [1] * 288
        point = sc.operating_point(288, COMMON)
        entry = sc.seed_entry(None, "a" * 64, scores, labels, point, {"present": 288, "absent": 288}, frozen=282.0)
        self.assertEqual((entry["threshold"]["allowed"], entry["threshold"]["logit"]), (5, 282.0))
        self.assertEqual((entry["common"]["threshold"]["allowed"], entry["common"]["threshold"]["logit"]), (10, 277.0))
        self.assertEqual(entry["detection"]["target_absent"]["alerts"], 5)
        self.assertEqual(entry["common"]["detection"]["target_absent"]["alerts"], 10)
        self.assertEqual(entry["detection"]["target_present"]["detected"], 288 - 82)
        self.assertEqual(entry["common"]["detection"]["target_present"]["detected"], 288 - 77)
        self.assertEqual((entry["frozen_logit"], entry["frozen_minus_recomputed"]), (282.0, 0.0))

    def test_the_counts_by_condition_keep_every_denominator(self):
        conditions = {"e1": {"snr_db": 10.0, "clutter": "c0_empty"}, "e2": {"snr_db": 30.0, "clutter": "c1_cabinet"}}
        scores = [2.0, 0.0, 2.0, None, 2.0, 0.0]
        labels = [1, 1, 0, 0, 1, 0]
        pairs = ["e1", "e1", "e1", "e1", "e2", "e2"]
        found = sc.by_condition(scores, labels, pairs, conditions, 1.0)
        self.assertEqual(found["all"], [2, 3, 1, 3])
        self.assertEqual(found["snr_db"], {"10.0": [1, 2, 1, 2], "30.0": [1, 1, 0, 1]})
        self.assertEqual(found["clutter"], {"c0_empty": [1, 2, 1, 2], "c1_cabinet": [1, 1, 0, 1]})
        # The conditions of a pair are those of its entry of the split table, and of nothing else.
        table = {"episodes": [{"episode_id": "e1", "snr_db": 20.0, "condition": {"clutter": "c2_cabinet_panel"}},
                              {"episode_id": "e2", "snr_db": 10.0}]}
        self.assertEqual(sc.conditions_of(table), {"e1": {"clutter": "c2_cabinet_panel", "snr_db": 20.0},
                                                   "e2": {"clutter": "none", "snr_db": 10.0}})


class RowTests(unittest.TestCase):
    def test_a_row_belongs_to_the_family_of_its_chain_and_its_window(self):
        self.assertEqual(sc.role_of("delay_doppler", "p8", "o2_pilot_ls", "o2_pilot_ls"), "F1")
        self.assertEqual(sc.role_of("delay_doppler", "p8", "o2_pilot_ls", "o3_executed"), "exploratory")
        for tag in ("p1", "p2", "p4", "p8s1"):
            self.assertEqual(sc.role_of("delay_doppler", tag, "o3_executed", "o3_executed"), "F13")
        self.assertEqual(sc.role_of("delay_doppler", "p8", "o0_reference", "o0_reference", oracle=True), "oracle")
        self.assertEqual(sc.role_of("cusense_like", "p1", "o2_pilot_ls", "o2_pilot_ls"), "F14")
        self.assertEqual(sc.role_of("template_control", "p1", "o3_executed", "o3_executed"), "F14")
        self.assertIn("is not of this step", refusal(self, lambda: sc.role_of("delay_doppler", "p3", "o1_grid", "o1_grid")))
        self.assertEqual(sc.row_id("20", "delay_doppler", "p8", "o2_pilot_ls", "o3_executed"), "20-dd-p8-o2-on-o3")
        self.assertEqual(sc.row_id("100", "delay_doppler", "p8", "o0_reference", "o0_reference", oracle=True),
                         "100-dd-p8-oracle-o0")
        self.assertEqual(sc.row_id("20", "template_control", "p1", "o3_executed", "o3_executed", dm.DEPLOYED_SUPPORT,
                                   "template_delay"), "20-f14-template_delay-o3-deployed")
        self.assertEqual(sc.row_id("20", "cusense_like", "p1", "o2_pilot_ls", "o2_pilot_ls"), "20-f14-cnn-o2")

    def test_the_rows_of_the_step_realize_the_cells_that_the_cell_list_plans_for_it(self):
        # The window of record on the pilot least squares is three cells: of F1, of F3 and the control of F13.
        self.assertEqual(sc.cell_ids("demo_20mhz", "delay_doppler", "p8", "o2_pilot_ls", "o2_pilot_ls"),
                         ["f1-20-dd-o2", "f3-20-pusch_dmrs", "f13-20-p8-o2"])
        self.assertEqual(sc.cell_ids("ota_100mhz", "delay_doppler", "p8", "o1_grid", "o1_grid"), ["f1-100-dd-o1"])
        self.assertEqual(sc.cell_ids("demo_20mhz", "delay_doppler", "p2", "o1_grid", "o1_grid"), [])
        self.assertEqual(sc.cell_ids("demo_20mhz", "delay_doppler", "p8", "o2_pilot_ls", "o3_executed"), [])
        self.assertEqual(sc.cell_ids("demo_20mhz", "delay_doppler", "p8", "o0_reference", "o0_reference", oracle=True),
                         ["f1-20-dd-o0"])
        self.assertEqual(sc.cell_ids("demo_20mhz", "delay_doppler", "p4", "o0_reference", "o0_reference", oracle=True), [])
        realized = sc.realized_cells()
        cells = {cell["id"]: cell for cell in ws.load_cells(RECORDS / ws.CELLS_FILE)}
        planned = {name for name, cell in cells.items() if sc.INDEX in cell["built_in"]}
        self.assertEqual(set(realized), planned)
        self.assertEqual(len(realized), 54)
        # What this step replaces of I-06 are the cells of its delay-Doppler chain, which name this step now.
        replaced = sc.replaced_cells()
        self.assertEqual(len(replaced), 10)
        self.assertLessEqual(replaced, planned)
        self.assertFalse([name for name in replaced if "I-06" in cells[name]["built_in"]])
        # The oracle row is an arm of no pair, and the other rows of the chain keep the executed stage as control.
        for short in dm.CELL_SHORT.values():
            self.assertIsNone(cells[f"f1-{short}-dd-o0"]["paired_with"])
            self.assertEqual(cells[f"f1-{short}-dd-o2"]["paired_with"], f"f1-{short}-dd-o3")
            self.assertEqual(cells[f"f13-{short}-p1-o2"]["paired_with"], f"f13-{short}-p8-o2")
            self.assertEqual(cells[f"f13-{short}-p1-o2"]["run"]["axes"]["window_periods"], "1")
            self.assertEqual(cells[f"f14-{short}-template_delay-o3"]["paired_with"], f"f14-{short}-cnn-o3")
            self.assertEqual(cells[f"f14-{short}-cnn-o3"]["shares_run_with"], f"f1-{short}-cnn-o3")
        # The rows of the second receiver are planned cells of the step that forms them.
        framework = [cell for cell in cells.values() if cell["family"] in ("F13", "F14")
                     and cell["run"]["axes"]["host"] == "aerial_framework"]
        self.assertEqual((len(framework), {tuple(cell["built_in"]) for cell in framework},
                          {cell["cell_profile"] for cell in framework}), (72, {("I-10",)}, {"ota_100mhz"}))
        self.assertEqual(sum(cell["run"]["axes"]["placement"] == "gb300_instances" for cell in framework), 36)

    def test_a_background_is_fitted_on_target_absent_training_windows_and_reads_no_state_of_a_scored_window(self):
        calibration = {"group": "training", "label": 0, "windows": 2880, "sha256": "a" * 64}
        none = sc.background_record("none", what="the window mean is removed")
        pooled = sc.background_record("template", 1, "pooled", calibration)
        states = sc.background_record("template", 3, "per_clutter_state", calibration, "training")
        for background in (none, pooled, states):
            self.assertIs(sc.check_background(background), background)
        for what, wrong, words in (
                ("a validation window", dict(pooled, calibration=dict(calibration, group="validation")), "'validation'"),
                ("a held-out window", dict(pooled, calibration=dict(calibration, group="held_out")), "'held_out'"),
                ("a target-present window", dict(pooled, calibration=dict(calibration, label=1)), "with the label 1"),
                ("no hash of its windows", dict(pooled, calibration=dict(calibration, sha256="none")), "named by the hash"),
                ("the state of a validation window", dict(states, states_from="validation"), "is never an input"),
                ("the state of a held-out window", dict(states, states_from="held_out"), "is never an input"),
                ("states without their source", dict(states, states_from=None), "is never an input"),
                ("a state for the pooled template", dict(pooled, states_from="training"), "is never an input"),
                ("a template without a count", dict(pooled, templates=0), "names no template"),
                ("a template for a chain that reads motion", dict(none, templates=1), "reads no background"),
                ("another entry", dict(none, entry="recursive"), "none or template")):
            self.assertIn(words, refusal(self, lambda wrong=wrong: sc.check_background(wrong, "the row 'r'")), what)

    def test_the_floor_is_a_condition_of_an_arm_of_a_pair_and_a_figure_beside_the_other_rows(self):
        floors = sc.check_study(study())["floors"]

        def row(chain, tag, stage, role, statistic=None, area=0.9, name="r"):
            return {"id": name, "role": role, "chain": chain, "trained_on": stage, "tested_on": stage,
                    "acquisition": {"tag": tag}, "predictor": {"statistic": statistic},
                    "seeds": [{"detection": {"area_under_curve": area}}, {"detection": {"area_under_curve": area + 0.05}}]}

        cases = ((row("cusense_like", "p1", "o2_pilot_ls", "F14"), "arm_of_a_pair"),
                 (row("template_control", "p1", "o2_pilot_ls", "F14", "template_delay"), "arm_of_a_pair"),
                 (row("template_control", "p1", "o2_pilot_ls", "F14", "template_energy"), "reported"),
                 (row("template_control", "p1", "o2_pilot_ls", "F14", "template_energy_nearest"), "reported"),
                 (row("delay_doppler", "p8", "o2_pilot_ls", "F1"), "arm_of_a_pair"),
                 (row("delay_doppler", "p8", "o3_executed", "F1"), "arm_of_a_pair"),
                 (row("delay_doppler", "p8s1", "o3_executed", "F13"), "arm_of_a_pair"),
                 (row("delay_doppler", "p8", "o1_grid", "F1"), "reported"),
                 (row("delay_doppler", "p1", "o2_pilot_ls", "F13"), "reported"),
                 (row("delay_doppler", "p4", "o3_executed", "F13"), "reported"),
                 (row("delay_doppler", "p8", "o0_reference", "oracle"), None))
        for item, wanted in cases:
            self.assertEqual(sc.floor_kind(item, floors), wanted, item)
        off = row("delay_doppler", "p8", "o2_pilot_ls", "exploratory")
        off["tested_on"] = "o3_executed"
        self.assertEqual(sc.floor_kind(off, floors), "reported")
        # The area of a row is the least of its seeds. A chain at chance on a row its floor is a condition of is a
        # blocked row with that reason; the entry of one period at the same figure is reported and no blocked row.
        low = [row("delay_doppler", "p8", "o2_pilot_ls", "F1", area=0.52, name="at-chance"),
               row("delay_doppler", "p1", "o2_pilot_ls", "F13", area=0.52, name="one-period"),
               row("cusense_like", "p1", "o2_pilot_ls", "F14", area=0.75, name="at-the-floor"),
               row("delay_doppler", "p8", "o0_reference", "oracle", name="oracle")]
        found = sc.floors_of(low, floors)
        self.assertEqual([(item["row"], item["kind"], item["area_under_curve"], item["passes"]) for item in found],
                         [("at-chance", "arm_of_a_pair", 0.52, False), ("one-period", "reported", 0.52, False),
                          ("at-the-floor", "arm_of_a_pair", 0.75, True)])
        blocked = sc.blocked_of(found)
        self.assertEqual([item["row"] for item in blocked], ["at-chance"])
        self.assertIn("0.5200, under the declared floor of 0.75", blocked[0]["reason"])
        self.assertIn("rule 14", blocked[0]["reason"])
        unknown = sc.floors_of([dict(low[0], seeds=[{"detection": {"area_under_curve": None}}])], floors)
        self.assertIn("unknown", sc.blocked_of(unknown)[0]["reason"])

    def test_two_entries_of_f13_are_joined_by_member(self):
        expected = [("s", "e1", "a"), ("s", "e1", "b"), ("s", "e2", "a"), ("s", "e2", "b")]
        one = [{"set": "s", "episode": "e1", "case": case, "period": period, "window": "w"}
               for case in "ab" for period in range(8)] + [{"set": "s", "episode": "e2", "case": "a", "period": 0}]
        eight = [{"set": "s", "episode": "e1", "case": case, "period": 0} for case in "ab"]
        found = sc.member_coverage(one, eight, expected)
        self.assertEqual((found["unit"], found["paired"], found["of"], found["first_only"], found["second_only"],
                          found["neither"]), ("member", 2, 4, 1, 0, 1))
        self.assertIn("is no member of the set", refusal(self, lambda: sc.member_coverage(
            one + [{"set": "s", "episode": "e9", "case": "a"}], eight, expected)))
        self.assertIn("one of them is empty", refusal(self, lambda: sc.member_key({"set": "s", "episode": None, "case": "a"})))

    def test_the_registry_names_every_head_and_every_template_set_by_its_hash(self):
        head = {"id": "ws-20-dd-p8-o2", "cell": "demo_20mhz", "window": "p8", "trained_on": "o2_pilot_ls",
                "artifact_sha256": "a" * 64, "threshold": {"logit": 0.0}, "budget_sha256": "b" * 64, "samples": {},
                "settings_sha256": "c" * 64, "directory": "fits/p8/o2/head", "spec_sha256": "d" * 64}
        templates = {"id": "ws-20-templates-o2", "cell": "demo_20mhz", "arm": "o2", "sha256": "e" * 64,
                     "directory": "templates/o2", "templates": ["c0_empty", "pooled"],
                     "calibration": {"group": "training", "label": 0}, "delay": {"bin": 4}}
        record = {"schema": sc.REGISTRY_SCHEMA, "heads": [head], "templates": [templates]}
        self.assertEqual(sc.check_registry(record), {"heads": 1, "templates": 1})
        for what, change, words in (
                ("a head twice", lambda item: item["heads"].append(dict(head)), "is in the registry twice"),
                ("a head without its hash", lambda item: item["heads"][0].update(artifact_sha256="none"), "names no hash"),
                ("a head on the stored channel", lambda item: item["heads"][0].update(trained_on="o0_reference"),
                 "a stage that is not of this step"),
                ("a head without its threshold", lambda item: item["heads"][0].pop("threshold"), "lacks the field threshold"),
                ("templates of a validation window",
                 lambda item: item["templates"][0].update(calibration={"group": "validation", "label": 0}),
                 "were not fitted on target-absent training windows"),
                ("templates of another arm", lambda item: item["templates"][0].update(arm="o0"), "of no arm of the control")):
            wrong = copy.deepcopy(record)
            change(wrong)
            self.assertIn(words, refusal(self, lambda wrong=wrong: sc.check_registry(wrong)), what)


class SpreadTests(unittest.TestCase):
    def test_the_paired_statistic_is_resampled_over_episodes_from_the_seed_of_the_protocol(self):
        first = {f"e{index}": (8, 8) for index in range(12)}
        second = {f"e{index}": (8 if index % 3 else 4, 8) for index in range(12)}
        found = sc.paired_difference(first, second, 20261209, 400)
        self.assertEqual((found["episodes"], found["seed"], found["count"]), (12, 20261209, 400))
        self.assertAlmostEqual(found["difference"], 16 / 96)
        low, high = found["interval"]
        self.assertTrue(0.0 < low <= found["difference"] <= high, found["interval"])
        self.assertTrue(found["excludes_zero"])
        self.assertEqual(sc.paired_difference(first, second, 20261209, 400), found)
        same = sc.paired_difference(first, first, 20261209, 400)
        self.assertEqual((same["difference"], same["interval"], same["excludes_zero"]), (0.0, [0.0, 0.0], False))
        self.assertIsNone(sc.paired_difference(first, {}, 1, 10)["difference"])
        self.assertIn("the same target-present windows", refusal(self, lambda: sc.paired_difference(
            first, dict(second, e0=(4, 6)), 1, 10)))

    def test_the_spread_of_two_fits_is_stated_in_detections_and_in_decisions_that_differ(self):
        pairs = ["e1", "e1", "e1", "e1", "e2", "e2", "e2", "e2"]
        labels = [1, 1, 0, 0, 1, 1, 0, 0]
        first = {"logits": [2.0, 0.5, 0.0, 1.5, 2.0, 2.0, 0.0, 0.0], "threshold": 1.0}
        second = {"logits": [2.0, 2.5, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0], "threshold": 1.0}
        found = sc.spread_of_two(first, second, pairs, labels, 7, 50)
        # Each detects three of four, and three decisions differ: counts that are equal hide decisions that are not.
        self.assertEqual((found["windows"], found["target_present"], found["detected"], found["detections_that_differ"],
                          found["decisions_that_differ"]), (8, 4, [3, 3], 0, 3))
        self.assertEqual(found["logit_gap"]["largest"], 2.0)
        self.assertEqual(found["paired"]["difference"], 0.0)
        self.assertIn("one list of windows", refusal(self, lambda: sc.spread_of_two(first, second, pairs[:-1], labels, 7, 50)))

    def test_the_position_error_is_stated_with_its_percentiles_and_its_shares(self):
        found = sc.error_facts([0.4, 0.6, 0.9, 1.1, 1.9, 2.5, None, 3.0, 0.1, 0.2, 5.0], [0.5, 1.0, 2.0])
        self.assertEqual((found["count"], found["p50_m"], found["p90_m"], found["p95_m"], found["max_m"]),
                         (10, 0.9, 3.0, 5.0, 5.0))
        self.assertEqual(found["within"], {"0.5": 0.3, "1": 0.5, "2": 0.7})
        self.assertAlmostEqual(found["mean_m"], 1.57)
        self.assertIsNone(sc.error_facts([None], [0.5]))


@unittest.skipIf(np is None or torch is None, NEEDS)
class WindowTests(unittest.TestCase):
    """The windows of F13 as the plan of the tool resolves them, at both cells."""

    @classmethod
    def setUpClass(cls):
        import stage_controls as controls
        from ocudu_cuda_isac.episodes import stage_controls as evaluator
        cls.controls, cls.evaluator = controls, evaluator
        cls.plan, cls.study, _, cls.source, _ = controls.resolve()

    def test_the_plan_resolves_from_the_study_and_the_plan_of_the_job_it_reads(self):
        controls, plan = self.controls, self.plan
        self.assertEqual((plan["index"], plan["mode"], plan["source"]["index"]), ("I-06.5", "matrix", "I-06"))
        self.assertEqual(controls.default_job(plan).name, f"i06-controls-{plan['sha256'][:16]}")
        self.assertEqual(controls.resolve()[0]["sha256"], plan["sha256"])
        self.assertEqual(list(plan["cells"]), list(dm.CELL_SHORT))
        self.assertEqual(plan["targets"]["common"], COMMON)
        # A draft that is frozen later is the same study: the plan names the protocol and not its status.
        self.assertEqual(sorted(plan["protocol"]), ["protocol", "resampling", "version"])
        # The quick job reads a quick job of I-06 and is another plan, with the fit of a few entries.
        quick = controls.resolve(probe=True)[0]
        self.assertEqual((quick["mode"], quick["budget"]["min_per_class"]), ("probe", self.study["probe"]["min_per_class"]))
        self.assertNotEqual(quick["sha256"], plan["sha256"])
        for item in plan["cells"].values():
            self.assertEqual(sorted(item["specs"]), sorted(sc.ENTRIES))
            self.assertEqual(len({value for arms in item["spec_sha256"].values() for value in arms.values()}), 20)
            for tag, arms in item["specs"].items():
                for arm, spec in arms.items():
                    window = self.study["windows"][tag]
                    self.assertEqual((spec["window"]["periods"], spec["window"]["hop_periods"]),
                                     (window["periods"], window["periods"]), "the windows do not overlap")
                    self.assertEqual((spec["steps"]["static"], spec["steps"]["doppler"], spec["view"]["doppler_grid"]),
                                     ("window_mean", window["doppler"], window["doppler_grid"]))
                    self.assertEqual(spec["spec_id"], f"ws-{item['short']}-dd-{tag}-{arm}")
            every, first = item["specs"]["p8"]["o2"]["sequence"], item["specs"]["p8s1"]["o2"]["sequence"]
            self.assertEqual((len(every["slots_in_period"]), len(every["reference_symbols"])), (3, 2))
            self.assertEqual((first["slots_in_period"], first["reference_symbols"]),
                             (every["slots_in_period"][:1], every["reference_symbols"][:1]))

    def test_a_study_that_names_another_file_of_the_job_is_refused(self):
        controls = self.controls
        wrong = study()
        wrong["job_of"]["study_sha256"] = "0" * 64
        with self.assertRaisesRegex(controls.JobError, "it is not edited"):
            controls.source_of(wrong)

    def test_the_six_samples_of_a_period_and_the_acquisition_time_of_each_window(self):
        for item in self.plan["cells"].values():
            times, acquisition = self.evaluator.sample_times_ms(item["specs"]["p1"]["o2"], item["dmrs_symbols"])
            self.assertEqual([round(value, 3) for value in times], [0.0, 0.321, 0.5, 0.821, 1.0, 1.321])
            self.assertAlmostEqual(acquisition, item["acquisition_ms"]["p1"])
            self.assertEqual({tag: round(value, 2) for tag, value in item["acquisition_ms"].items()},
                             {"p1": 1.35, "p2": 6.35, "p4": 16.35, "p8": 36.35, "p8s1": 35.03})
            for tag, count in (("p1", 6), ("p2", 12), ("p4", 24), ("p8", 48), ("p8s1", 8)):
                times, _ = self.evaluator.sample_times_ms(item["specs"][tag]["o2"], item["dmrs_symbols"])
                self.assertEqual(len(times), count, tag)
                self.assertEqual(times, sorted(times))

    def test_what_a_moving_return_keeps_behind_the_window_mean(self):
        # A return of unit power whose path changes by 3 m/s at 3.5 GHz turns at 35.0 Hz, and at 1 m/s at 11.67 Hz.
        self.assertAlmostEqual(3.0 * 3.5e9 / 299792458.0, 35.0, places=1)
        wanted = {35.0: {"p1": 0.93, "p2": 28.0, "p4": 85.2, "p8": 94.9},
                  35.0 / 3: {"p1": 0.10, "p2": 3.4, "p4": 15.8, "p8": 53.5}}
        item = self.plan["cells"]["demo_20mhz"]

        def left_behind(doppler, tag):
            """The share of the power of a return of one Doppler that is not its mean over the samples of a window."""
            times, _ = self.evaluator.sample_times_ms(item["specs"][tag]["o2"], item["dmrs_symbols"])
            samples = [cmath.exp(2j * math.pi * doppler * value / 1000.0) for value in times]
            mean = sum(samples) / len(samples)
            return 100.0 * sum(abs(sample - mean) ** 2 for sample in samples) / len(samples)

        for doppler, kept in wanted.items():
            for tag, percent in kept.items():
                self.assertAlmostEqual(left_behind(doppler, tag), percent, delta=0.06 if percent > 1 else 0.006,
                                       msg=f"{doppler:.2f} Hz, {tag}")
        # A static return has no power behind its window mean, at any length.
        for tag in ("p1", "p8"):
            self.assertEqual(left_behind(0.0, tag), 0.0)

    def test_a_truth_in_the_corner_lies_6_07_m_from_the_centre_of_the_area(self):
        errors = self.evaluator.predictor_errors([[0.0, 0.0], [6.78, 10.06], [3.39, 5.03]], [6.78 / 2, 10.06 / 2])
        self.assertEqual([round(value, 2) for value in errors], [6.07, 6.07, 0.0])

    def test_the_oracle_row_counts_a_window_without_moving_power_as_quiet_and_never_as_missing(self):
        evaluator = self.evaluator
        windows = [{"window": f"b{index}", "label": 1, "pair": "e", "answer": "moving"} for index in range(3)] \
            + [{"window": f"a{index}", "label": 0, "pair": "e", "answer": sc.QUIET} for index in range(3)]
        found = evaluator.oracle_counts(windows, {"present": 3, "absent": 3})
        self.assertEqual(found["target_present"], {"of": 3, "scored": 3, "detected": 3, "missed": 0, "missing": 0})
        self.assertEqual(found["target_absent"], {"of": 3, "scored": 3, "alerts": 0, "quiet": 3, "missing": 0})
        # A window that did not close, or closed for another reason, is missing and says why.
        windows[0]["answer"] = "invalid: too few valid samples"
        found = evaluator.oracle_counts(windows[:5], {"present": 3, "absent": 3})
        self.assertEqual((found["target_present"]["missing"], found["target_absent"]["missing"]), (1, 1))
        self.assertEqual(found["other_answers"], {"invalid: too few valid samples": 1})
        with self.assertRaisesRegex(evaluator.StageControlsError, "more windows closed than the set holds"):
            evaluator.oracle_counts(windows, {"present": 1, "absent": 3})

    def test_a_window_of_the_job_that_was_not_formed_again_as_it_was_written_is_named(self):
        evaluator = self.evaluator
        theirs = [{"window": f"1/ab/{index}", "values": [0.5, float(index)], "names": ["a", "b"], "label": index % 2,
                   "pair": "e"} for index in range(4)]
        mine = copy.deepcopy(theirs)
        self.assertEqual(evaluator.compare_as_built(mine, theirs),
                         {"formed": 4, "of_the_job": 4, "identical": 4, "first_that_differs": None})
        mine[2]["values"][0] = 0.5000001
        self.assertEqual(evaluator.compare_as_built(mine, theirs),
                         {"formed": 4, "of_the_job": 4, "identical": 3, "first_that_differs": "1/ab/2"})
        labelled = copy.deepcopy(theirs)
        labelled[1]["label"] = 0
        self.assertEqual(evaluator.compare_as_built(labelled, theirs)["first_that_differs"], "1/ab/1")
        self.assertEqual(evaluator.compare_as_built(theirs[:3], theirs),
                         {"formed": 3, "of_the_job": 4, "identical": 3, "first_that_differs": "1/ab/3"})


if __name__ == "__main__":
    unittest.main()
