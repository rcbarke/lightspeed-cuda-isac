"""Unit gate of implementation index I-01 (selector ws_protocol): python tests/unit/test_ws_protocol.py

The validator and the pair checker of protocol W (src/ocudu_cuda_isac/evaluation/workshop.py) on
hand-checkable vectors, the draft records of experiments/infocom_ws against them, the axes of
the validator against the registry page, and the plan mode of the driver, which resolves its
configuration, its registry entries and its inputs and launches nothing. No environment beyond
the standard library, no run of record and no GPU is needed.

The vectors are those of the Unit field of the step:

  * two cells that differ in stage and in cell are refused as a pair, and both keys are named;
  * a cell with the stage o0_reference and a path other than twin_only is refused, and so is a
    cell without a path;
  * a run that names held_out without the hash of a frozen protocol is refused, and one that
    names reserve under version 1 is refused;
  * at 30 kHz d_slot is 500 us and d_period 5,000 us after the last sample;
  * a level whose status is proposed grades nothing;
  * with a target of 0.01, 499 validation negatives are refused for that target with the count
    the rule needs, and 100 negatives resolve 0.05;
  * a table number without a run is refused.
"""

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

RECORDS = ROOT / "experiments/infocom_ws"
DRIVER = ROOT / "tests/integration/ws_protocol.py"
CONFIG = ROOT / "configs/integration/ws_protocol.json"
BASE = {"source": "pusch_dmrs", "cell": "demo_20mhz", "ue": "replayed_cfr", "stage": "o3_executed",
        "clutter": "background_magnitude", "detector": "frozen_threshold", "angle": "none", "model": "cusense_cnn",
        "heads": ["presence", "location_grid"], "training_domain": "receiver_executed", "memory_path": "pinned_host_ring",
        "gpu_sharing": "mps_default", "placement": "one_spark", "split": "staged_harness", "host": "deepsig_ocudu",
        "runtime": "native", "chain": "project"}
FAMILIES = {"F1": {"id": "F1", "claim": "C1", "vary": ["stage"]},
            "F7": {"id": "F7", "claim": "C2", "vary": ["gpu_sharing", "factor.sensor_load"]},
            "F4": {"id": "F4", "claim": "C1", "vary": ["chain"]},
            "F9": {"id": "F9", "claim": "C3", "vary": ["host", "host.channel_filter"]},
            "F12": {"id": "F12", "claim": "C1", "vary": ["conditioning"]},
            "F13": {"id": "F13", "claim": "C1", "vary": ["window_periods", "host", "placement"]},
            "F14": {"id": "F14", "claim": "C1", "vary": ["detector", "host", "placement"]}}


def cell(ident, family="F1", claim="C1", paired=None, drop=(), **changes):
    """A planned cell of the demonstration cell with some entries changed: the smallest record that validates."""
    axes = dict(BASE)
    extra = {key: changes.pop(key) for key in list(changes) if key not in ws.AXES}
    axes.update(changes)
    for key in drop:
        axes.pop(key)
    made = {"schema": ws.CELL_SCHEMA, "id": ident, "family": family, "claim": claim,
            "run": {"schema": ws.RUN_SCHEMA, "axes": axes}, "cell_profile": axes["cell"],
            "set": "ws_pusch_20" if axes["cell"] == "demo_20mhz" else "ws_pusch_100", "group": "held_out",
            "arms": ["replay"], "repetitions": 1, "duration": {"of": "every entry of the group, once", "seconds": None},
            "paired_with": paired, "ota_path": ["twin_only"], "ota_reason": "an Aerial host runs the cell ota_100mhz",
            "status": "planned", "reason": None, "reports": ["detection"], "built_in": ["I-06"]}
    silent = {key: "the reason it names none" for key in drop}
    if "window_periods" not in axes:  # the factor of F13 alone: every other cell says which window its chain reads
        silent["window_periods"] = "the observation time is the factor of F13, and this cell reads the window of its chain"
    if "conditioning" not in axes:  # the factor of F12 alone: every other chain reads no conditioning input
        silent["conditioning"] = "the conditioning input is the factor of F12, and the chain of this cell reads none"
    made["not_named"] = silent
    made.update(extra)
    return made


def refusal(test, action):
    with test.assertRaises(ws.WorkshopError) as caught:
        action()
    return str(caught.exception)


def load_driver():
    spec = importlib.util.spec_from_file_location("ws_protocol_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PairTests(unittest.TestCase):
    def test_two_cells_that_differ_in_stage_and_in_cell_are_refused_and_both_keys_are_named(self):
        control = cell("a")
        other = cell("b", stage="o2_pilot_ls", cell="ota_100mhz")
        self.assertEqual(ws.differences(control, other), ["cell", "stage"])
        said = refusal(self, lambda: ws.check_pair(other, control, ["stage"]))
        self.assertIn("the cells b and a differ in cell and stage", said)
        self.assertIn("a comparison changes one axis", said)
        # One key is a pair, and it is the key that the family varies.
        self.assertEqual(ws.check_pair(cell("c", stage="o2_pilot_ls"), control, ["stage"]), "stage")
        self.assertIn("differ in cell, and their family varies stage",
                      refusal(self, lambda: ws.check_pair(cell("d", cell="ota_100mhz"), control, ["stage"])))
        self.assertIn("differ in no key", refusal(self, lambda: ws.check_pair(cell("e"), control)))

    def test_a_factor_of_a_step_and_a_setting_of_one_host_are_keys_of_a_pair(self):
        control = cell("a", "F7", "C2", factors={"sensor_load": 1})
        loaded = cell("b", "F7", "C2", factors={"sensor_load": 4})
        self.assertEqual(ws.check_pair(loaded, control, FAMILIES["F7"]["vary"]), "factor.sensor_load")
        both = cell("c", "F7", "C2", gpu_sharing="mps_priority", factors={"sensor_load": 4})
        self.assertIn("differ in factor.sensor_load and gpu_sharing", refusal(self, lambda: ws.check_pair(both, control)))
        # A setting that belongs to a host is part of that entry where the hosts differ, and a key where they do not.
        ours = cell("d", "F9", "C3", cell="ota_100mhz")
        theirs = cell("e", "F9", "C3", cell="ota_100mhz", host="aerial_framework", host_settings={"channel_filter": "identity"})
        again = cell("f", "F9", "C3", cell="ota_100mhz", host="aerial_framework", host_settings={"channel_filter": "free"})
        self.assertEqual(ws.check_pair(theirs, ours, FAMILIES["F9"]["vary"]), "host")
        self.assertEqual(ws.check_pair(again, theirs, FAMILIES["F9"]["vary"]), "host.channel_filter")

    def test_the_axes_that_an_external_chain_owns_are_not_compared_across_chains(self):
        owned = ("clutter", "detector", "angle", "model", "heads", "runtime")
        ours = cell("a", "F4", "C1", source="srs", stage="o1_grid", model="linear", clutter="none", heads=["presence"],
                    runtime="reference", drop=("training_domain",))
        sdk = cell("b", "F4", "C1", source="srs", stage="o1_grid", chain="aerial_isac_sdk", drop=owned + ("training_domain",),
                   chain_settings={"arm": "at_point"})
        ws.check_cell(sdk, FAMILIES)
        self.assertEqual(ws.check_pair(sdk, ours, ["chain"]), "chain")
        # Two arms of the released chain differ in a setting of that chain.
        shipped = copy.deepcopy(sdk)
        shipped.update(id="c", chain_settings={"arm": "as_shipped"})
        self.assertEqual(ws.check_pair(shipped, sdk), "chain.arm")
        # The SDK reads SRS, and it names no entry of its own axes.
        on_pusch = cell("d", "F4", "C1", stage="o1_grid", chain="aerial_isac_sdk", drop=owned + ("training_domain",))
        self.assertIn("the SDK reads srs", refusal(self, lambda: ws.check_cell(on_pusch, FAMILIES)))
        named = cell("e", "F4", "C1", source="srs", chain="aerial_isac_sdk", drop=("training_domain",))
        self.assertIn("names an entry on clutter", refusal(self, lambda: ws.check_cell(named, FAMILIES)))


class CellTests(unittest.TestCase):
    def test_a_statistic_names_no_model_and_is_paired_with_the_detector_that_has_one(self):
        vary = FAMILIES["F14"]["vary"]
        common = {"stage": "o2_pilot_ls", "runtime": "reference"}
        cnn = cell("a", "F14", "C1", drop=("training_domain",), **common)
        delay = cell("b", "F14", "C1", detector="template_delay", drop=("training_domain", "model", "heads"), **common)
        energy = cell("c", "F14", "C1", detector="template_energy", drop=("training_domain", "model", "heads"), **common)
        for one in (cnn, delay, energy):
            ws.check_cell(one, FAMILIES)
        # The detector is the one key of the pair: a statistic has no model and no head, and that is part of its entry.
        self.assertEqual(ws.differences(delay, cnn), ["detector"])
        self.assertEqual(ws.check_pair(delay, cnn, vary), "detector")
        self.assertEqual(ws.check_pair(energy, delay, vary), "detector")
        # A statistic that names a model is refused, and so is a pair that also differs in its stage.
        named = cell("d", "F14", "C1", detector="template_delay", drop=("training_domain",), **common)
        self.assertIn("a statistic fits no model", refusal(self, lambda: ws.check_cell(named, FAMILIES)))
        moved = cell("e", "F14", "C1", detector="template_delay", stage="o3_executed", runtime="reference",
                     drop=("training_domain", "model", "heads"))
        self.assertIn("differ in detector and stage", refusal(self, lambda: ws.check_pair(moved, cnn, vary)))
        # Between two detectors that both have a model, the model is compared as before.
        cfar = cell("f", "F14", "C1", detector="cfar_ca", model="linear", drop=("training_domain",), **common)
        self.assertIn("differ in detector and model", refusal(self, lambda: ws.check_pair(cfar, cnn, vary)))
        # A row of the second receiver is paired with the row of the first, and a row of the station with the Spark's.
        framework = cell("g", "F14", "C1", detector="template_delay", host="aerial_framework",
                         drop=("training_domain", "model", "heads"), **common)
        station = cell("h", "F14", "C1", detector="template_delay", host="aerial_framework", placement="gb300_instances",
                       drop=("training_domain", "model", "heads"), **common)
        self.assertEqual((ws.check_pair(framework, delay, vary), ws.check_pair(station, framework, vary)),
                         ("host", "placement"))

    def test_the_observation_time_is_an_axis_and_a_half_step_builds_a_cell(self):
        vary = FAMILIES["F13"]["vary"]
        dd = {"model": "linear", "clutter": "none", "heads": ["presence"], "runtime": "reference", "stage": "o2_pilot_ls"}
        one = cell("a", "F13", "C1", window_periods="1", drop=("training_domain",), built_in=["I-06.5"], **dd)
        eight = cell("b", "F13", "C1", window_periods="8", drop=("training_domain",), built_in=["I-06.5"], **dd)
        for item in (one, eight):
            ws.check_cell(item, FAMILIES)
            self.assertNotIn("window_periods", item["not_named"])
        self.assertEqual(ws.check_pair(one, eight, vary), "window_periods")
        self.assertEqual(ws.AXES["window_periods"], ("8_one_symbol", "8", "4", "2", "1"))
        # A pair of the family on two stages differs in two keys.
        other = cell("c", "F13", "C1", window_periods="1", drop=("training_domain",), **dict(dd, stage="o3_executed"))
        self.assertIn("differ in stage and window_periods", refusal(self, lambda: ws.check_pair(other, eight, vary)))
        # A cell that names no window says so, and an entry that the registry does not hold is refused by name.
        silent = cell("d", "F13", "C1", drop=("training_domain",), **dd)
        del silent["not_named"]["window_periods"]
        self.assertIn("names no entry on the axis window_periods and does not say why",
                      refusal(self, lambda: ws.check_cell(silent, FAMILIES)))
        wrong = cell("e", "F13", "C1", window_periods="3", drop=("training_domain",), **dd)
        self.assertIn("names the entry '3' on the axis window_periods", refusal(self, lambda: ws.check_cell(wrong, FAMILIES)))
        # A half step is named as the step it stands behind, and nothing else is a step.
        for steps in (["I-06.4"], ["I-6.5"], ["I-06.50"], ["DT-06"]):
            bad = cell("f", "F13", "C1", window_periods="1", drop=("training_domain",), built_in=steps, **dd)
            self.assertIn("I-<nn>.5 for a half step", refusal(self, lambda bad=bad: ws.check_cell(bad, FAMILIES)))

    def test_the_conditioning_of_a_model_is_an_axis_and_family_f12_varies_it_alone(self):
        vary = FAMILIES["F12"]["vary"]
        encoder = {"model": "gru", "heads": ["presence"], "runtime": "reference"}
        without = cell("a", "F12", "C1", conditioning="none", drop=("training_domain",), built_in=["I-14"], **encoder)
        told = cell("b", "F12", "C1", conditioning="mask_time_state", drop=("training_domain",), built_in=["I-14"],
                    **encoder)
        for item in (without, told):
            ws.check_cell(item, FAMILIES)
            self.assertNotIn("conditioning", item["not_named"])
        self.assertEqual(ws.check_pair(told, without, vary), "conditioning")
        self.assertEqual(ws.AXES["conditioning"], ("none", "mask_time_state"))
        self.assertEqual(list(ws.AXES)[-1], "conditioning")
        # The reference row reads no conditioning input and says so: against an arm it differs in more than one key.
        reference = cell("c", "F12", "C1", drop=("training_domain",), runtime="reference", labels=["reference"])
        ws.check_cell(reference, FAMILIES)
        self.assertIn("conditioning", reference["not_named"])
        self.assertIn("a comparison changes one axis", refusal(self, lambda: ws.check_pair(reference, without, vary)))
        # A single input of the registry page is no entry of the validator yet, and a pair on two stages is refused.
        single = cell("d", "F12", "C1", conditioning="mask", drop=("training_domain",), **encoder)
        self.assertIn("names the entry 'mask' on the axis conditioning", refusal(self, lambda: ws.check_cell(single, FAMILIES)))
        other = cell("e", "F12", "C1", conditioning="mask_time_state", drop=("training_domain",),
                     **dict(encoder, stage="o2_pilot_ls"))
        self.assertIn("differ in conditioning and stage", refusal(self, lambda: ws.check_pair(other, without, vary)))
        # A cell that names no entry on the axis says why.
        silent = cell("f", "F12", "C1", drop=("training_domain",), **encoder)
        del silent["not_named"]["conditioning"]
        self.assertIn("names no entry on the axis conditioning and does not say why",
                      refusal(self, lambda: ws.check_cell(silent, FAMILIES)))

    def test_truth_takes_no_path_but_twin_only_and_a_cell_without_a_path_is_refused(self):
        truth = cell("a", stage="o0_reference")
        ws.check_cell(truth, FAMILIES)
        truth.update(ota_path=["acar_replay"], ota_reason=None)
        said = refusal(self, lambda: ws.check_cell(truth, FAMILIES))
        self.assertIn("reads the stage o0_reference and names the path acar_replay", said)
        self.assertIn("its only path is twin_only", said)
        without = cell("b")
        del without["ota_path"]
        self.assertIn("lacks the field ota_path", refusal(self, lambda: ws.check_cell(without, FAMILIES)))
        for paths, words in (([], "names no path over the air"), (["by_air"], "a path is one of"),
                             (["twin_only", "ota"], "it stands alone")):
            wrong = cell("c", ota_path=paths)
            self.assertIn(words, refusal(self, lambda wrong=wrong: ws.check_cell(wrong, FAMILIES)))
        no_reason = cell("d")
        del no_reason["ota_reason"]
        self.assertIn("carries its reason", refusal(self, lambda: ws.check_cell(no_reason, FAMILIES)))
        moved = cell("e", cell="ota_100mhz", ota_path=["acar_replay", "ota"], ota_reason=None)
        ws.check_cell(moved, FAMILIES)

    def test_a_cell_names_one_registered_entry_per_axis_and_one_cell_profile(self):
        ws.check_cell(cell("a"), FAMILIES)
        for change, words in (({"stage": "o4_future"}, "names the entry 'o4_future' on the axis stage"),
                              ({"heads": "presence"}, "a list of different entries"),
                              ({"gpu_sharing": "mps"}, "which holds: mps_default")):
            wrong = cell("b", **change)
            self.assertIn(words, refusal(self, lambda wrong=wrong: ws.check_cell(wrong, FAMILIES)))
        unknown = cell("c")
        unknown["run"]["axes"]["weather"] = "rain"
        self.assertIn("names the axis 'weather'", refusal(self, lambda: ws.check_cell(unknown, FAMILIES)))
        silent = cell("d")
        del silent["run"]["axes"]["training_domain"]
        self.assertIn("names no entry on the axis training_domain and does not say why",
                      refusal(self, lambda: ws.check_cell(silent, FAMILIES)))
        ws.check_cell(cell("e", drop=("training_domain",)), FAMILIES)
        profile = cell("f")
        profile["cell_profile"] = "ota_100mhz"
        self.assertIn("a result names one cell", refusal(self, lambda: ws.check_cell(profile, FAMILIES)))
        claim = cell("g", claim="C2")
        self.assertIn("supports the claim C2, and its family F1 the claim C1",
                      refusal(self, lambda: ws.check_cell(claim, FAMILIES)))

    def test_a_blocked_cell_carries_its_reason_and_a_latency_needs_the_native_core(self):
        blocked = cell("a", status="blocked", reason="the station was not ready on decision day")
        ws.check_cell(blocked, FAMILIES)
        self.assertIn("a blocked cell carries its reason",
                      refusal(self, lambda: ws.check_cell(cell("b", status="blocked"), FAMILIES)))
        self.assertIn("a blocked cell carries its reason",
                      refusal(self, lambda: ws.check_cell(cell("c", reason="said of a planned cell"), FAMILIES)))
        # Rule 7: the delay-Doppler chain has no native unit and reports accuracy.
        ws.check_cell(cell("d", reports=["detection", "radio", "latency"]), FAMILIES)
        slow = cell("e", runtime="reference", reports=["latency"])
        self.assertIn("a latency is stated from a run of the native core", refusal(self, lambda: ws.check_cell(slow, FAMILIES)))
        ws.check_cell(cell("f", runtime="reference", reports=["latency"], labels=["reference_runtime"]), FAMILIES)
        linear = cell("g", model="linear", reports=["latency"])
        self.assertIn("rule 7", refusal(self, lambda: ws.check_cell(linear, FAMILIES)))
        # A cell replays a set and a group, or names a stimulus that is no episode.
        du = cell("h", split="monolithic", reports=["radio"])
        du.update(set=None, group=None)
        self.assertIn("it names its stimulus and no group", refusal(self, lambda: ws.check_cell(du, FAMILIES)))
        du["stimulus"] = "the declared grant set of the scheduled DU"
        ws.check_cell(du, FAMILIES)


class EntryTests(unittest.TestCase):
    def setUp(self):
        self.draft = {"schema": ws.PROTOCOL_SCHEMA, "protocol": "W", "version": 1, "status": "draft", "seal": None,
                      "families": []}
        self.frozen = dict(self.draft, status="frozen")
        self.frozen["seal"] = {"sha256": ws.protocol_sha256(self.frozen), "utc": "2026-12-14T17:00:00Z",
                               "tag": "ws-protocol-1"}

    def test_held_out_needs_the_hash_of_a_frozen_protocol_and_reserve_is_read_by_no_run_of_version_1(self):
        for group in ("training", "validation"):
            ws.check_read(group, self.draft)
        said = refusal(self, lambda: ws.check_read("held_out", self.draft, ws.protocol_sha256(self.draft)))
        self.assertIn("read only under the frozen protocol, and protocol W version 1 is 'draft'", said)
        seal = self.frozen["seal"]["sha256"]
        self.assertEqual(ws.frozen_sha256(self.frozen), seal)
        ws.check_read("held_out", self.frozen, seal)
        for named in (None, "0" * 64):
            self.assertIn("names the frozen protocol by its hash",
                          refusal(self, lambda named=named: ws.check_read("held_out", self.frozen, named)))
        self.assertIn("read by no run of protocol version 1",
                      refusal(self, lambda: ws.check_read("reserve", self.frozen, seal)))
        self.assertIn("is no group of a set", refusal(self, lambda: ws.check_read("test", self.frozen, seal)))

    def test_a_changed_rule_is_another_protocol_and_a_later_version_reads_the_reserve(self):
        seal = self.frozen["seal"]["sha256"]
        changed = dict(self.frozen, families=[{"id": "F1"}])
        self.assertIsNone(ws.frozen_sha256(changed))   # the seal no longer holds
        self.assertIn("a seal that does not hold", refusal(self, lambda: ws.check_read("held_out", changed, seal)))
        second = dict(self.draft, version=2, status="frozen")
        second["seal"] = {"sha256": ws.protocol_sha256(second)}
        self.assertNotEqual(second["seal"]["sha256"], seal)
        ws.check_read("reserve", second, second["seal"]["sha256"])


class LevelTests(unittest.TestCase):
    def test_at_30_khz_d_slot_is_500_us_and_d_period_5000_us_after_the_last_sample(self):
        self.assertEqual(ws.deadlines(30, 10), {"slot_us": 500, "radio_allowance_us": 500, "d_slot_us": 500,
                                                "d_period_us": 5000})
        self.assertEqual(ws.deadlines(15, 10)["d_period_us"], 10000)
        self.assertEqual(ws.deadlines(120, 10), {"slot_us": 125, "radio_allowance_us": 125, "d_slot_us": 125,
                                                 "d_period_us": 1250})
        self.assertIn("is no subcarrier spacing", refusal(self, lambda: ws.deadlines(45, 10)))
        self.assertIn("one slot or more", refusal(self, lambda: ws.deadlines(30, 0)))

    def test_a_level_whose_status_is_proposed_grades_nothing(self):
        levels = json.loads((RECORDS / ws.LEVELS_FILE).read_text(encoding="ascii"))
        found = ws.check_levels(levels)
        self.assertEqual((found["status"], found["grades"]), ("declared", True))
        self.assertEqual((found["radio_allowance_us"], found["d_slot_us"], found["d_period_us"]), (500, 500, 5000))
        proposed = dict(levels, status="proposed")
        self.assertFalse(ws.grades(proposed))
        self.assertFalse(ws.check_levels(proposed)["grades"])
        self.assertIn("the calibrated levels of S4.6 are the twin's",
                      refusal(self, lambda: ws.check_levels(dict(levels, status="calibrated"))))
        # A level that does not follow from the numerology is refused with the value that does.
        wrong = copy.deepcopy(levels)
        wrong["sensing_deadlines"]["d_slot"]["us"] = 1000
        self.assertIn("the air interface fixes 500 us from the last_sample", refusal(self, lambda: ws.check_levels(wrong)))
        wrong = copy.deepcopy(levels)
        wrong["false_alarm"]["needs_validation_negatives"] = 100
        self.assertIn("needs 500 validation negatives", refusal(self, lambda: ws.check_levels(wrong)))

    def test_499_validation_negatives_are_refused_for_0_01_and_100_resolve_0_05(self):
        said = refusal(self, lambda: ws.require_target(499, 0.01))
        self.assertIn("499 eligible validation negatives do not resolve the target 0.01: the rule needs 500 of them", said)
        self.assertTrue(ws.require_target(500, 0.01)["meets"])
        coarse = ws.operating_point(100, 0.01)
        self.assertEqual((coarse["resolved_target"], coarse["needed"], coarse["meets"], coarse["ranked_at_target"]),
                         (0.05, 500, False, False))
        self.assertAlmostEqual(ws.operating_point(499)["resolved_target"], 5 / 499)
        self.assertIsNone(ws.operating_point(4)["resolved_target"])   # fewer negatives than expected alerts
        self.assertEqual(ws.operating_point(100, 0.05)["meets"], True)


class TableTests(unittest.TestCase):
    def table(self, **changes):
        number = {"name": "gpu_mean_us", "value": 239.6, "unit": "us", "run": "s12-host-20261120T144154Z",
                  "file": "paper/table-ii.json", "sha256": "ab" * 32, "pointer": "/service_time_us/gpu/mean"}
        made = {"id": "table_ii", "title": "a table", "ticket": "S1.2", "status": "made", "reason": None,
                "label": ws.TABLE_LABEL, "runs": ["s12-host-20261120T144154Z"], "numbers": [number], "rows": [["GPU", "239.6"]],
                "columns": ["Path", "Mean"]}
        made.update(changes)
        return {"schema": ws.TABLES_SCHEMA, "label": ws.TABLE_LABEL, "graded": False, "tables": [made]}

    def test_a_table_number_without_a_run_is_refused(self):
        self.assertEqual(ws.check_tables(self.table()), {"tables": 1, "made": 1, "blocked": 0, "numbers": 1})
        for change, words in (({"run": ""}, "names no run: a number without its run is refused"),
                              ({"sha256": "abc"}, "names no file or no hash of it"),
                              ({"run": "another-run"}, "which the table does not list"),
                              ({"value": None}, "holds no value")):
            record = self.table()
            record["tables"][0]["numbers"][0].update(change)
            self.assertIn(words, refusal(self, lambda record=record: ws.check_tables(record)))

    def test_a_blocked_table_carries_its_reason_and_the_label_says_what_a_table_is(self):
        blocked = self.table(status="blocked", reason="the run is not on this host", numbers=[], runs=[], rows=[])
        self.assertEqual(ws.check_tables(blocked)["blocked"], 1)
        self.assertIn("it carries its reason and no number",
                      refusal(self, lambda: ws.check_tables(self.table(status="blocked", reason="said"))))
        self.assertIn("under the label", refusal(self, lambda: ws.check_tables(self.table(label="graded showing"))))
        graded = self.table()
        graded["graded"] = True
        self.assertIn("grade nothing", refusal(self, lambda: ws.check_tables(graded)))


class RecordTests(unittest.TestCase):
    """The records of the tree, as a later step finds them: a draft until I-15 freezes them."""

    @classmethod
    def setUpClass(cls):
        cls.records = ws.Records(RECORDS)
        cls.facts = ws.check_records(cls.records)

    def test_the_records_of_the_tree_validate_with_every_family_and_every_pair(self):
        protocol, cells = self.records.protocol, self.records.cells
        self.assertEqual(protocol["protocol"], "W")
        # F1 to F11 are those of I-01; I-06.5 added F13 and F14, and I-14 adds F12.
        self.assertEqual([family["id"] for family in protocol["families"]], [f"F{n}" for n in range(1, 15)])
        self.assertEqual(self.facts["cells"]["cells"], len(cells))
        self.assertGreaterEqual(self.facts["cells"]["pairs"], 1)
        for name, count in self.facts["cells"]["by_family"].items():
            self.assertGreaterEqual(count["cells"], 1, name)
        # Every cell names a registered entry on every axis it names, its cell profile and its path.
        for item in cells:
            self.assertEqual(item["cell_profile"], item["run"]["axes"]["cell"])
            self.assertTrue(item["ota_path"])
        self.assertEqual(self.facts["claims"]["families_by_claim"]["C1"], ["F1", "F2", "F3", "F4", "F12", "F13", "F14"])
        self.assertEqual(sorted(self.facts["claims"]["families_by_claim"]), ["C1", "C2", "C3", "E"])
        self.assertEqual(self.facts["levels"]["grades"], True)
        # The families that no cut may remove are those the plan names.
        required = [family["id"] for family in protocol["families"] if family["required"]]
        self.assertEqual(required, ["F1", "F4", "F7", "F9"])

    def test_a_seeded_fault_in_a_record_of_the_tree_is_refused(self):
        protocol, cells = self.records.protocol, self.records.cells
        twice = cells + [copy.deepcopy(cells[0])]
        self.assertIn("is in the list twice", refusal(self, lambda: ws.check_cells(twice, protocol)))
        paired = next(index for index, item in enumerate(cells) if item["paired_with"])
        lost = copy.deepcopy(cells)
        lost[paired]["paired_with"] = "no-such-cell"
        self.assertIn("which is no cell of the list", refusal(self, lambda: ws.check_cells(lost, protocol)))
        moved = copy.deepcopy(cells)
        moved[paired]["set"] = next(name for name, entry in protocol["sets"].items()
                                    if entry["cell_profile"] != moved[paired]["cell_profile"])
        self.assertIn("a set names its cell and is refused on another", refusal(self, lambda: ws.check_cells(moved, protocol)))
        # F9 is planned at one cell: the rows of the Framework are at ota_100mhz alone. F8 was planned at one cell
        # until I-11 stated the scheduled gNB at both.
        elsewhere = copy.deepcopy(cells)
        place = next(index for index, item in enumerate(elsewhere) if item["family"] == "F9" and item["set"])
        elsewhere[place].update(cell_profile="demo_20mhz", set="ws_pusch_20")
        elsewhere[place]["run"]["axes"]["cell"] = "demo_20mhz"
        self.assertIn("and its family F9 is planned at ota_100mhz", refusal(self, lambda: ws.check_cells(elsewhere, protocol)))
        self.assertEqual(ws.families_of(protocol)["F8"]["at"], ["demo_20mhz", "ota_100mhz"])
        without = [item for item in cells if item["family"] != "F9"]
        self.assertIn("the family F9 has no cell", refusal(self, lambda: ws.check_cells(without, protocol)))
        shared = next(index for index, item in enumerate(cells) if item.get("shares_run_with"))
        other = copy.deepcopy(cells)
        other[shared]["run"]["axes"]["gpu_sharing"] = "mps_priority" \
            if other[shared]["run"]["axes"]["gpu_sharing"] != "mps_priority" else "mps_default"
        self.assertIn("shares the run of", refusal(self, lambda: ws.check_cells(other, protocol)))
        claims = copy.deepcopy(self.records.claims)
        claims["claims"][1]["families"].append("F1")
        self.assertIn("the family F1 supports the claims C1 and C2", refusal(self, lambda: ws.check_claims(claims, protocol)))
        claims = copy.deepcopy(self.records.claims)
        claims["entries"][0].update(state="bound", runs=[])
        self.assertIn("is bound and names no run", refusal(self, lambda: ws.check_claims(claims, protocol)))

    def test_a_frozen_protocol_holds_every_hash_and_a_seal_and_a_draft_holds_no_seal(self):
        protocol = copy.deepcopy(self.records.protocol)
        if protocol["status"] != "draft":
            self.skipTest("the protocol of the tree is frozen: the vectors of its draft are those of I-01")
        self.assertIn("a draft carries no seal",
                      refusal(self, lambda: ws.check_protocol(dict(protocol, seal={"sha256": "0" * 64}))))
        self.assertIn("has an empty slot in a frozen protocol",
                      refusal(self, lambda: ws.check_protocol(dict(protocol, status="frozen"))))
        # A record beside the protocol with other bytes than its slot holds is a new version.
        with tempfile.TemporaryDirectory() as scratch:
            for name in (ws.CELLS_FILE, ws.LEVELS_FILE, ws.CLAIMS_FILE):
                (Path(scratch) / name).write_bytes((RECORDS / name).read_bytes())
            protocol["records"]["levels"]["sha256"] = "0" * 64
            self.assertIn("a changed record is a new version", refusal(self, lambda: ws.check_protocol(protocol, scratch)))
            protocol["records"]["levels"]["sha256"] = ws.file_sha256(Path(scratch) / ws.LEVELS_FILE)
            ws.check_protocol(protocol, scratch)
        wrong = copy.deepcopy(self.records.protocol)
        wrong["resampling"]["count"] = 0
        self.assertIn("with its seed and its count in the protocol", refusal(self, lambda: ws.check_protocol(wrong)))
        wrong = copy.deepcopy(self.records.protocol)
        wrong["families"][0]["vary"] = ["weather"]
        self.assertIn("an axis of the registry, a factor.<name>", refusal(self, lambda: ws.check_protocol(wrong)))

    def test_the_two_families_of_the_half_step_state_their_common_target_and_their_slots(self):
        protocol = self.records.protocol
        families = ws.families_of(protocol)
        self.assertEqual((families["F13"]["vary"][0], families["F14"]["vary"][0]), ("window_periods", "detector"))
        for name in ("F13", "F14"):
            self.assertEqual((families[name]["common_target"], families[name]["built_in"], families[name]["required"]),
                             ({"alerts": 5, "of": 144}, ["I-06.5", "I-10"], False))
        for common in ({"alerts": 144, "of": 5}, {"alerts": 5}, {"alerts": 0, "of": 144}, 0.0347):
            wrong = copy.deepcopy(protocol)
            wrong["families"][-1]["common_target"] = common
            self.assertIn("states its common target", refusal(self, lambda wrong=wrong: ws.check_protocol(wrong)))
        # The heads and the templates of the half step have a slot each. Its acceptance filled them from the registry
        # of the accepted run: a hash for each, and for a head the hash of its budget and its frozen threshold.
        mine = [item for item in protocol["artifacts"] if item["built_in"] == "I-06.5"]
        self.assertEqual((len(mine), sum(item["chain"] == "delay_doppler" for item in mine),
                          sum(item["chain"] == "template_control" for item in mine)), (36, 30, 6))
        negatives = {"p1": 1152, "p2": 576, "p4": 288, "p8": 144, "p8s1": 144}
        for item in mine:
            self.assertRegex(item["sha256"], r"^[0-9a-f]{64}$", item["id"])
            if item["chain"] != "delay_doppler":
                continue
            self.assertRegex(item["budget_sha256"], r"^[0-9a-f]{64}$", item["id"])
            point = item["threshold"]
            # Rule 2 where the negatives resolve 0.01, and 5 alerts of its own negatives where they do not.
            self.assertEqual((point["group"], point["negatives"]), ("validation", negatives[item["window"]]), item["id"])
            self.assertEqual(point["allowed"], 11 if point["negatives"] == 1152 else 5, item["id"])
            target = 0.01 if point["negatives"] >= 500 else 5 / point["negatives"]
            self.assertEqual(point["target_false_alarm"], target, item["id"])
        self.assertEqual(len({item["budget_sha256"] for item in mine if item["chain"] == "delay_doppler"}), 1)
        self.assertEqual(len({item["id"] for item in protocol["artifacts"]}), len(protocol["artifacts"]))
        self.assertEqual(sum(item["built_in"] == "I-06" for item in protocol["artifacts"]), 30)
        # Every cell of the list names the new axis or says which window its chain reads, and only F13 names it.
        named = {item["family"] for item in self.records.cells if "window_periods" in item["run"]["axes"]}
        self.assertEqual(named, {"F13"})
        counts = self.facts["cells"]["by_family"]
        self.assertEqual((counts["F13"]["cells"], counts["F14"]["cells"]), (60, 56))
        self.assertEqual((self.facts["cells"]["varied"]["window_periods"], self.facts["cells"]["varied"]["detector"]),
                         (16, 18))

    def test_the_axes_of_the_validator_are_registered_on_the_registry_page(self):
        driver = load_driver()
        self.assertEqual(driver.registry_problems(ROOT / ws.REGISTRY_PAGE), [])
        listed = driver.registry_of(ROOT / ws.REGISTRY_PAGE)
        self.assertEqual([axis for axis in listed if axis in ws.AXES], list(ws.AXES))
        self.assertEqual(listed["cell"], ["demo_20mhz", "ota_100mhz"])
        self.assertEqual(self.records.protocol["registry"]["axes"], list(ws.AXES))

    def test_a_registry_page_may_run_ahead_of_the_draft_and_never_behind_it(self):
        driver = load_driver()
        rows = "".join("| `%s` | %s | S0 | a note |\n" % (axis, " \u00b7 ".join("`%s`" % entry for entry in entries))
                       for axis, entries in ws.AXES.items())
        head = "# A page\n\n## Axes and entries\n\n| Axis | Entries | Ticket | Notes |\n|---|---|---|---|\n"
        tail = "\n## A run names its entries\n\n| `not_an_axis` | `x` | S0 | a row of another table |\n"
        with tempfile.TemporaryDirectory() as scratch:
            page = Path(scratch) / "page.md"

            def state(text):
                page.write_text(head + text + tail, encoding="utf-8")
                return driver.registry_problems(page), driver.registry_ahead(page)

            self.assertEqual(state(rows), ([], []))
            # A patch of the plan added an axis and an entry: the draft still resolves, and the axis is named.
            more = rows.replace("`demo_20mhz` \u00b7 `ota_100mhz`", "`demo_20mhz` \u00b7 `ota_100mhz` \u00b7 `a_third_cell`")
            self.assertNotEqual(more, rows)
            self.assertEqual(state(more + "| `encoder_depth` | `1` \u00b7 `2` | S6.5 | a later pass |\n"),
                             ([], ["encoder_depth"]))
            self.assertIn("encoder_depth", driver.ahead_note(["encoder_depth"], "the page"))
            # The page lacks an axis, or an entry, that the validator names: that is refused.
            problems, _ = state("".join(line + "\n" for line in rows.splitlines() if not line.startswith("| `stage`")))
            self.assertEqual(problems, ["the page does not list the axis stage, which the validator names"])
            problems, _ = state(rows.replace("`o0_reference`", "`o0_truth`"))
            self.assertEqual(problems, ["the page does not name o0_reference on the axis stage"])
            # The first entry of an axis is the one the demonstration uses.
            problems, _ = state(rows.replace("`demo_20mhz` \u00b7 `ota_100mhz`", "`ota_100mhz` \u00b7 `demo_20mhz`"))
            self.assertEqual(len(problems), 1)
            self.assertIn("the first entry of the axis cell is ota_100mhz on the page and demo_20mhz in the validator",
                          problems[0])

    def test_the_plan_of_the_driver_resolves_its_records_and_inputs_and_launches_nothing(self):
        driver = load_driver()
        with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()) as said:
            status = driver.main(["--config", str(CONFIG), "--plan", "--runs", str(Path(scratch) / "runs")])
            self.assertEqual(list(Path(scratch).iterdir()), [])   # nothing was written
        lines = said.getvalue().splitlines()
        self.assertEqual(status, 0, lines[-3:])
        self.assertIn("the plan resolves", lines[-1])
        self.assertIn("nothing was launched or written", lines[-1])
        self.assertTrue(any(line.startswith(f"PLAN  record experiments/infocom_ws/{ws.CELLS_FILE}: ") for line in lines))
        self.assertTrue(any("paper/table-ii.json: absent" in line for line in lines))
        # The driver refuses an output directory that exists and a configuration it cannot read.
        with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit) as stop:
                driver.main(["--config", str(CONFIG), "--output-dir", scratch])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("Evidence is never overwritten", errors.getvalue())
            bad = Path(scratch) / "config.json"
            bad.write_text(json.dumps({"schema": "another"}))
            with self.assertRaises(SystemExit) as stop:
                driver.main(["--config", str(bad), "--plan"])
            self.assertEqual(stop.exception.code, 2)

    def test_the_command_of_the_validator_says_what_it_checked(self):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            status = ws.main(["validate", str(RECORDS)])
        self.assertEqual(status, 0, said.getvalue())
        self.assertEqual([line[:4] for line in said.getvalue().splitlines()], ["PASS"] * 4)
        with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()) as said:
            for name in (ws.PROTOCOL_FILE, ws.LEVELS_FILE, ws.CLAIMS_FILE):
                (Path(scratch) / name).write_bytes((RECORDS / name).read_bytes())
            (Path(scratch) / ws.CELLS_FILE).write_text(json.dumps(cell("only")) + "\n")
            self.assertEqual(ws.main(["validate", scratch]), 1)
            self.assertTrue(said.getvalue().startswith("FAIL  "))


if __name__ == "__main__":
    unittest.main()
