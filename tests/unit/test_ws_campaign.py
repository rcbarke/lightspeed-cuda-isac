"""Unit gate of implementation index I-15 (selector ws_protocol): python tests/unit/test_ws_campaign.py

The records of the campaign (src/ocudu_cuda_isac/evaluation/campaign.py) on hand-checkable
vectors, and the lists of the tree against the cell list beside them. No process is started
and no host is read: standard library only.

The vectors are those of the Unit field of the step that need no runner:

  * six cells with three repetitions give 18 attempts in the same seeded order on two hosts;
  * 1,000 samples from 1 to 1,000 us give 990 us for a 99th percentile by nearest rank, and
    five samples are refused for that quantile with the count it needs;
  * a derived level whose input holds a held-out entry is refused, and so is one whose rule
    was written after the rehearsal began;
  * a cell whose episode hash changed is refused with the entry named;
  * a row that depends on the reading of a tie by more than one window is reported by its
    area under the curve, and a spread of zero supports no claim;
  * the freeze of the draft would declare 20 statements of the comparisons of F12.
"""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import ws_campaign_double as double  # noqa: E402

RECORDS = ROOT / "experiments/infocom_ws"
RULE = {"quantile": 0.99, "rank": "nearest", "margin": 1.25, "least_count": 100, "written_utc": "2026-12-13T06:00:00Z",
        "basis": "the unit vector of the step"}


def units(count=6, repetitions=3):
    return [{"id": f"cell-{index}", "list": "timed", "repetitions": repetitions} for index in range(count)]


class Order(unittest.TestCase):
    def test_six_cells_three_repetitions_one_order_on_two_hosts(self):
        first, second = cp.attempts_of(units(), 20261209), cp.attempts_of(list(reversed(units())), 20261209)
        samples = [item for item in first if item["sample"]]
        self.assertEqual(len(samples), 18)
        self.assertEqual([(item["unit"], item["repetition"]) for item in first],
                         [(item["unit"], item["repetition"]) for item in second])
        self.assertEqual(sorted((item["unit"], item["repetition"]) for item in samples),
                         sorted((f"cell-{index}", repetition) for index in range(6) for repetition in (1, 2, 3)))

    def test_the_order_is_seeded_and_not_the_order_of_the_list(self):
        listed = [(f"cell-{index}", repetition) for index in range(6) for repetition in (1, 2, 3)]
        found = [(item["unit"], item["repetition"]) for item in cp.attempts_of(units(), 20261209) if item["sample"]]
        other = [(item["unit"], item["repetition"]) for item in cp.attempts_of(units(), 7) if item["sample"]]
        self.assertNotEqual(found, listed)
        self.assertNotEqual(found, other)

    def test_one_warmup_first_and_it_is_no_sample(self):
        order = cp.attempts_of(units(), 20261209)
        self.assertEqual((order[0]["repetition"], order[0]["sample"]), (0, False))
        self.assertEqual(order[0]["unit"], order[1]["unit"])
        self.assertEqual(sum(1 for item in order if not item["sample"]), 1)
        self.assertEqual([item["order"] for item in order], list(range(1, 20)))

    def test_the_dataset_comes_first_in_the_order_of_the_list_and_a_rehearsal_runs_each_unit_once(self):
        mixed = [{"id": "data-b", "list": "dataset", "repetitions": 1}] + units(2) \
            + [{"id": "data-a", "list": "dataset", "repetitions": 1}]
        order = cp.attempts_of(mixed, 1, rehearsal=True)
        self.assertEqual([item["unit"] for item in order[:2]], ["data-b", "data-a"])
        self.assertEqual(sum(1 for item in order if item["list"] == "timed" and item["sample"]), 2)

    def test_a_resumed_session_warms_up_again(self):
        order = cp.attempts_of(units(), 20261209)
        left = cp.with_warmup(order[8:], order)
        self.assertEqual((left[0]["repetition"], left[0]["sample"]), (0, False))
        self.assertEqual(len([item for item in left if item["sample"]]), 11)
        self.assertEqual(cp.with_warmup(order, order), order)
        self.assertEqual(cp.with_warmup([], order), [])


class Levels(unittest.TestCase):
    def test_a_thousand_samples_give_990_us_by_nearest_rank(self):
        samples = [float(value) for value in range(1, 1001)]
        self.assertEqual(cp.nearest_rank(samples, 0.99), 990.0)
        found = cp.derive(list(reversed(samples)), RULE)
        self.assertEqual((found["quantile_us"], found["us"], found["samples"]), (990.0, 990.0 * 1.25, 1000))

    def test_five_samples_are_refused_with_the_count_the_quantile_needs(self):
        with self.assertRaisesRegex(cp.CampaignError, "5 samples are refused for the quantile 0.99: it needs 100"):
            cp.nearest_rank([1.0, 2.0, 3.0, 4.0, 5.0], 0.99)
        self.assertEqual(cp.least_count(0.99), 100)
        self.assertEqual(cp.least_count(0.5), 2)

    def test_a_rule_that_declares_fewer_samples_than_its_quantile_needs_is_refused(self):
        with self.assertRaisesRegex(cp.CampaignError, "needs 100 samples"):
            cp.check_derivation(dict(RULE, least_count=50))

    def test_a_held_out_input_of_a_level_is_refused(self):
        cp.check_derived_inputs(RULE, "2026-12-14T00:00:00Z", "validation", ws.OPEN_GROUPS)
        with self.assertRaisesRegex(cp.CampaignError, "a held-out entry is no input of a level"):
            cp.check_derived_inputs(RULE, "2026-12-14T00:00:00Z", "held_out", ws.OPEN_GROUPS)
        with self.assertRaisesRegex(cp.CampaignError, "'held_out'"):
            cp.check_derived_inputs(RULE, "2026-12-14T00:00:00Z", "validation", ("validation", "held_out"))

    def test_a_rule_written_after_the_rehearsal_began_is_refused(self):
        with self.assertRaisesRegex(cp.CampaignError, "written before the rehearsal starts"):
            cp.check_derived_inputs(dict(RULE, written_utc="2026-12-14T00:00:01Z"), "2026-12-14T00:00:00Z", "validation",
                                    ws.OPEN_GROUPS)

    def test_a_reader_takes_a_field_a_difference_and_a_filter(self):
        reader = {"level": "radio_allowance", "receiver": "staged_harness", "units": ["u"], "glob": "**/radio.jsonl",
                  "value": "timing.service_us", "where": {"backend": "cuda", "timing.first_use": False},
                  "scale_to_us": 1.0, "boundary": "b", "path_has": ["memory_paths/"]}
        cp.check_reader(reader)
        text = "\n".join(json.dumps(line) for line in (
            {"backend": "cuda", "timing": {"service_us": 210.0, "first_use": False}},
            {"backend": "cuda", "timing": {"service_us": 9000.0, "first_use": True}},
            {"backend": "host", "timing": {"service_us": 400.0, "first_use": False}})) + "\nno json\n"
        self.assertEqual(cp.samples_of(reader, [text]), ([210.0], 4, 3))
        difference = dict(reader, value="t_complete_ns", minus="t_deliver_ns", scale_to_us=0.001, where={})
        self.assertEqual(cp.samples_of(difference, ['{"t_complete_ns": 5000, "t_deliver_ns": 2000}'])[0], [3.0])
        self.assertTrue(cp.reads(reader, "memory_paths/run/radio/radio.jsonl"))
        self.assertFalse(cp.reads(reader, "split_profiles/run/radio.jsonl"))

    def test_a_derived_levels_file_grades_nothing(self):
        declared = cp.load_json(RECORDS / ws.LEVELS_FILE)
        found = cp.derive([float(value) for value in range(1, 1001)], RULE)
        record = cp.derived_levels(declared, RULE, {"unit-a:full_device:staged_harness": {
            "demo_20mhz": {"radio_allowance": dict(found, state="derived")}}}, "2026-12-14T03:00:00Z")
        self.assertEqual(record["status"], "derived")
        self.assertFalse(ws.grades(record))
        with self.assertRaises(cp.CampaignError):
            cp.check_derived(dict(record, status="declared"))


class Decisions(unittest.TestCase):
    def test_a_score_equal_to_its_threshold_is_no_alert(self):
        found = cp.decisions_of([0.5, 1.0, 1.0, 2.0, None], [0, 0, 1, 1, 1], 1.0)
        self.assertEqual((found["strict"], found["inclusive"], found["ties"], found["depends"]), (1, 3, 2, 2))
        self.assertEqual((found["detected"], found["false_alarms"], found["without_a_score"]), (1, 0, 1))
        self.assertEqual((found["target_present"], found["target_absent"], found["windows"]), (3, 2, 5))

    def test_a_row_that_depends_on_a_tie_by_more_than_one_window_is_reported_by_its_area(self):
        self.assertEqual(cp.decisions_of([1.0, 2.0], [0, 1], 1.0)["reported_by"], "count")
        self.assertEqual(cp.decisions_of([1.0, 1.0, 2.0], [0, 0, 1], 1.0)["reported_by"], "area_under_curve")
        self.assertEqual(cp.reported_by(cp.ties_of([1.0, 1.0, 1.0], 1.0), allowed=3), "count")

    def test_parity_joins_the_windows_by_name(self):
        same = cp.parity_of("a", "o2", ["w1", "w2"], [1.0, 2.0], ["w2", "w1"], [2.0005, 1.0], 0.001)
        self.assertTrue(same["within"])
        self.assertAlmostEqual(same["largest_difference"], 0.0005)
        self.assertFalse(cp.parity_of("a", "o2", ["w1", "w2"], [1.0, 2.0], ["w1", "w2"], [1.0, 2.5], 0.001)["within"])
        other = cp.parity_of("a", "o2", ["w1", "w3"], [1.0, 2.0], ["w1", "w2"], [1.0, 2.0], 0.001)
        self.assertEqual((other["within"], other["held_by_one_side"]), (False, 2))

    def test_a_difference_is_claimed_beyond_the_spread_in_every_seed_and_a_zero_spread_claims_nothing(self):
        claimed = cp.claims_difference([0.05, 0.06, 0.07], [(0.01, 0.09)] * 3, 0.02)
        self.assertTrue(claimed["claimed"])
        self.assertFalse(cp.claims_difference([0.05, 0.01, 0.07], [(0.01, 0.09)] * 3, 0.02)["claimed"])
        self.assertFalse(cp.claims_difference([0.05, 0.06, 0.07], [(0.01, 0.09), (-0.01, 0.09), (0.01, 0.09)], 0.02)["claimed"])
        self.assertFalse(cp.claims_difference([0.05, -0.06, 0.07], [(0.01, 0.09), (-0.09, -0.01), (0.01, 0.09)], 0.02)["claimed"])
        zero = cp.claims_difference([0.05, 0.06, 0.07], [(0.01, 0.09)] * 3, 0.0)
        self.assertFalse(zero["claimed"])
        self.assertIn("supports no claim", zero["why_not"])


class Inputs(unittest.TestCase):
    def test_a_changed_episode_is_refused_with_the_entry_named(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory, held = double.write_set(scratch)
            self.assertEqual(cp.check_set(directory, held, double.SET), held)
            entry = directory / "episodes" / "ep-001" / "manifest.json"
            entry.write_text(entry.read_text() + " ")
            with self.assertRaisesRegex(cp.CampaignError, "the entry ep-001 of the set ws_pusch_20 no longer has the hash"):
                cp.check_set(directory, held, double.SET)

    def test_a_changed_set_manifest_and_a_set_without_a_hash_are_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory, held = double.write_set(scratch)
            with self.assertRaisesRegex(cp.CampaignError, "a changed set is a new version"):
                cp.check_set(directory, "0" * 64, double.SET)
            with self.assertRaisesRegex(cp.CampaignError, "holds no hash"):
                cp.check_set(directory, None, double.SET)
            with self.assertRaisesRegex(cp.CampaignError, "not traced on this host"):
                cp.check_set(Path(scratch) / "absent", held, double.SET)

    def test_the_inputs_that_changed_since_an_executed_attempt_are_named(self):
        self.assertEqual(cp.changed_inputs({"set:a": "1", "file:b": "2"}, {"set:a": "1", "file:b": "3"}), ["file:b"])
        self.assertEqual(cp.changed_inputs({"set:a": "1"}, {"set:a": "1"}), [])

    def test_a_copy_is_verified_against_the_record_of_its_files(self):
        with tempfile.TemporaryDirectory() as scratch:
            source = Path(scratch) / "host"
            (source / "units" / "u").mkdir(parents=True)
            (source / "campaign.jsonl").write_text("{}\n")
            (source / "units" / "u" / "radio.jsonl").write_text("{}\n{}\n")
            record = cp.files_record(source, "station", "2026-12-14T00:00:00Z")
            self.assertEqual(sorted(record["files"]), ["campaign.jsonl", "units/u/radio.jsonl"])
            self.assertEqual(cp.verify_files(source, record)["files"], 2)
            (source / "units" / "u" / "radio.jsonl").write_text("{}\n{ }\n")
            with self.assertRaisesRegex(cp.CampaignError, "units/u/radio.jsonl of the copy differs"):
                cp.verify_files(source, record)
            (source / "units" / "u" / "radio.jsonl").unlink()
            with self.assertRaisesRegex(cp.CampaignError, "not in the copy"):
                cp.verify_files(source, record)
            with self.assertRaisesRegex(cp.CampaignError, "with the hash it names"):
                cp.verify_files(source, dict(record, sha256="0" * 64))


class Record(unittest.TestCase):
    def setUp(self):
        self.protocol = ws.draft_of(cp.load_json(RECORDS / ws.PROTOCOL_FILE))
        self.found = cp.check_entries("validation", self.protocol)
        self.session = {"host": "unit-a", "protocol_host": "spark", "state": "full_device", "session": "s-1",
                        "commit": "c0ffee", "committed": True}
        self.unit = {"id": "cell-0", "list": "timed"}

    def line(self, item, outcome="executed", reason=None, attempt=1):
        return cp.line_of(self.found, self.session, item, self.unit, ["f6-20"], attempt, outcome, reason,
                          "2026-12-14T00:00:00Z", "2026-12-14T00:00:09Z", 9.0, "units/cell-0/attempts/r1-a1", {}, [])

    def test_a_line_of_the_rehearsal_is_never_graded(self):
        item = {"unit": "cell-0", "list": "timed", "repetition": 1, "order": 2, "sample": True}
        line = self.line(item)
        self.assertEqual((line["schema"], line["stage"], line["graded"]), ("campaign/v1", "rehearsal", False))
        self.assertEqual(cp.graded_lines([line], line["protocol"]["sha256"]), [])
        with self.assertRaisesRegex(cp.CampaignError, "is no line of the frozen protocol"):
            cp.check_line(dict(line, graded=True))

    def test_an_attempt_that_was_not_executed_says_why_and_stays(self):
        item = {"unit": "cell-0", "list": "timed", "repetition": 1, "order": 2, "sample": True}
        with self.assertRaisesRegex(cp.CampaignError, "says why"):
            self.line(item, "failed", None)
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / cp.CAMPAIGN_FILE
            cp.append_line(path, self.line(item, "failed", "the tool said no"))
            cp.append_line(path, self.line(item, attempt=2))
            lines = cp.read_lines(path)
            self.assertEqual([(line["attempt"], line["outcome"]) for line in lines], [(1, "failed"), (2, "executed")])
            self.assertEqual(cp.next_attempt(lines, "cell-0", 1), 3)
            self.assertEqual(cp.executed(lines), {("cell-0", 1)})
            self.assertEqual(cp.remaining([item, dict(item, repetition=2)], lines), [dict(item, repetition=2)])
            self.assertEqual(cp.summary_of(lines)["units"]["cell-0"]["outcomes"]["failed"], 1)

    def test_the_lines_of_two_hosts_merge_once_each(self):
        item = {"unit": "cell-0", "list": "timed", "repetition": 1, "order": 2, "sample": True}
        with tempfile.TemporaryDirectory() as scratch:
            first, second = Path(scratch) / "a.jsonl", Path(scratch) / "b.jsonl"
            cp.append_line(first, self.line(item))
            self.session["host"] = "unit-b"
            cp.append_line(second, self.line(item))
            cp.append_line(second, self.line(dict(item, repetition=2)))
            self.assertEqual(len(cp.merged([first, second, second])), 3)

    def test_the_entries_of_a_run(self):
        with self.assertRaisesRegex(cp.CampaignError, "a run on held_out entries is refused"):
            cp.check_entries("held_out", self.protocol)
        with self.assertRaisesRegex(cp.CampaignError, "a run on held_out entries is refused"):
            cp.check_entries("held_out", self.protocol, "0" * 64)
        with self.assertRaisesRegex(cp.CampaignError, "are no entries of a run"):
            cp.check_entries("reserve", self.protocol)
        self.assertEqual(self.found["roles"], ("training", "validation"))
        self.assertEqual(cp.entries_of("held_out")["roles"], ("training", "validation", "held_out"))
        self.assertEqual(str(cp.host_directory("r", "validation", self.protocol, "h")), "r/rehearsal/hosts/h")
        self.assertEqual(str(cp.host_directory("r", "held_out", self.protocol, "h")), "r/w1/hosts/h")
        self.assertEqual(str(cp.host_directory("r", "validation", self.protocol, "h", quick=True)), "r/quick/hosts/h")
        with self.assertRaisesRegex(cp.CampaignError, "a quick run reads the open groups alone"):
            cp.host_directory("r", "held_out", self.protocol, "h", quick=True)


class Lists(unittest.TestCase):
    """The lists of the tree against the protocol and the cell list beside them."""

    @classmethod
    def setUpClass(cls):
        cls.records = ws.Records(RECORDS)
        cls.lists = cp.load_json(RECORDS / cp.LISTS_FILE)
        cls.made = cp.check_all(RECORDS)

    def test_the_lists_validate_and_keep_the_data_of_the_campaign_apart(self):
        self.assertEqual(self.lists["results_root"], "results/infocom_ws")
        self.assertEqual(self.made["field"]["results_root"], "results/infocom_ws")
        self.assertFalse(self.lists["results_root"].startswith("results/runs"))
        self.assertEqual(self.made["lists"]["hosts"], {"spark": ["full_device"], "station": ["mig_off", "mig_on"]})

    def test_every_planned_cell_has_a_unit_and_no_rule_is_left_to_write(self):
        cover = self.made["coverage"]
        self.assertEqual(cover["without_a_unit"], [])
        self.assertEqual(cover["to_block"], [])
        self.assertEqual(cover["cells"], len(self.records.cells))
        self.assertEqual(cover["realized"] + cover["blocked"] + cover["withdrawn"] + len(cover["unit_not_built"]),
                         cover["cells"])

    def test_a_unit_that_is_not_built_says_what_is_owed_and_stops_a_freeze(self):
        owing = [unit for unit in self.lists["units"] if not unit["built"]]
        for unit in owing:
            self.assertTrue(unit["owed"].strip(), unit["id"])
            self.assertEqual(unit["steps"], [], unit["id"])
        if owing and self.records.protocol["status"] == "draft":
            with self.assertRaisesRegex(cp.CampaignError, "of a unit that is not built"):
                cp.freeze(self.records, self.lists, [], {}, {}, "0" * 64, "Unit", "2026-12-14T00:00:00Z")

    def test_a_blocked_cell_carries_the_reason_that_a_run_showed(self):
        blocked = [cell for cell in self.records.cells if cell["status"] == "blocked"]
        self.assertTrue(blocked)
        for cell in blocked:
            self.assertTrue(cell["reason"].strip(), cell["id"])
            self.assertNotIn("lack of time", cell["reason"])
        framework = [cell for cell in blocked if cell["run"]["axes"]["host"] == "aerial_framework"
                     and cell["run"]["axes"]["placement"] == "gb300_instances"]
        self.assertTrue(framework)
        self.assertTrue(all("TensorRT" in cell["reason"] for cell in framework))
        planned = [cell["id"] for cell in self.records.cells if cell["status"] == "planned"
                   and cell["run"]["axes"]["host"] == "aerial_framework"
                   and cell["run"]["axes"]["placement"] == "gb300_instances"]
        self.assertEqual(planned, [])

    def test_the_comparisons_of_the_allocation_family_are_stated_twenty_times(self):
        found = self.made["comparisons"]["by_family"]["F12"]
        self.assertEqual(found, {"comparisons": 4, "stated": 20})

    def test_a_timed_comparison_is_stated_at_both_deadlines(self):
        found = cp.comparisons_of(self.records.protocol, self.records.cells, self.lists["comparisons"]["scopes"])
        timed = [item for item in found if item["deadlines"]]
        self.assertTrue(timed)
        self.assertTrue(all(item["deadlines"] == ["d_slot", "d_period"] for item in timed))
        blocked = {cell["id"] for cell in self.records.cells if cell["status"] == "blocked"}
        self.assertFalse([item for item in found if item["row"] in blocked or item["control"] in blocked])

    def test_the_selectors_of_a_unit(self):
        cell = self.records.cells[0]
        axes = cell["run"]["axes"]
        self.assertTrue(cp.selects({"family": [cell["family"]], "axes": {"cell": axes["cell"]}}, cell))
        self.assertFalse(cp.selects({"family": [cell["family"]], "not_axes": {"cell": axes["cell"]}}, cell))
        self.assertTrue(cp.selects({"ids": [cell["id"]]}, cell))
        self.assertFalse(cp.selects({"ids": ["another"]}, cell))

    def test_refusals_of_the_lists(self):
        def changed(edit):
            lists = copy.deepcopy(self.lists)
            edit(lists)
            return lists

        with self.assertRaisesRegex(cp.CampaignError, "apart from the runs of the build steps"):
            cp.check_lists(changed(lambda lists: lists.update(results_root="results/runs")))
        with self.assertRaisesRegex(cp.CampaignError, "says what is owed"):
            cp.check_lists(changed(lambda lists: lists["units"][0].update(owed="something")))
        with self.assertRaisesRegex(cp.CampaignError, "one for a unit of the dataset"):
            cp.check_lists(changed(lambda lists: lists["units"][0].update(repetitions=3)))
        with self.assertRaisesRegex(cp.CampaignError, "selects every cell"):
            cp.check_lists(changed(lambda lists: lists["units"][0].update(covers=[{}])))
        with self.assertRaisesRegex(cp.CampaignError, "is selected by the units"):
            doubled = changed(lambda lists: lists["units"][2].update(covers=lists["units"][0]["covers"]))
            cp.check_lists(doubled)
            cp.coverage(doubled, self.records.cells)

    def test_the_tools_that_the_steps_name_are_in_the_tree(self):
        for unit in self.lists["units"]:
            for step in unit["steps"]:
                if step["kind"] == "process":
                    self.assertTrue((ROOT / step["command"][1]).is_file(), step["command"][1])
            for name in unit["inputs"].get("files") or []:
                self.assertTrue((ROOT / name).is_file(), name)
        for check in self.lists["preflight"]:
            self.assertTrue((ROOT / check["command"][1]).is_file(), check["command"][1])

    def test_the_records_of_the_step_hold_printable_ascii_alone(self):
        for path in (RECORDS / cp.LISTS_FILE, RECORDS / ws.PROTOCOL_FILE, RECORDS / ws.CELLS_FILE):
            data = path.read_bytes()
            self.assertTrue(all(byte in (9, 10) or 32 <= byte < 127 for byte in data), path.name)


class Index(unittest.TestCase):
    def test_the_index_of_the_dataset_names_set_group_cell_stage_and_hash(self):
        unit = {"id": "pusch-20", "records": [{"glob": "demo_20mhz/records/*/consumer-o2/*", "keys": {
            "set": "ws_pusch_20", "cell": "demo_20mhz", "source": "pusch_dmrs", "stage": "o2_pilot_ls",
            "receiver": "deepsig_ocudu", "pattern": "full", "kind": "observation archive"}}]}
        with tempfile.TemporaryDirectory() as scratch:
            job = Path(scratch) / "job"
            for name in ("training-00", "held_out-00"):
                (job / "demo_20mhz" / "records" / name / "consumer-o2").mkdir(parents=True)
                (job / "demo_20mhz" / "records" / name / "consumer-o2" / "records.bin").write_bytes(b"abc")
            (job / "demo_20mhz" / "records" / "training-00" / "capture.json").write_text("{}")
            lines = cp.dataset_lines(unit, job, "results/infocom_ws/w1/hosts/h/units/pusch-20/job", "c0ffee")
        self.assertEqual([line["group"] for line in lines], ["held_out", "training"])
        self.assertEqual({line["stage"] for line in lines}, {"o2_pilot_ls"})
        self.assertEqual(lines[0]["bytes"], 3)
        self.assertTrue(lines[0]["file"].startswith("results/infocom_ws/w1/"))
        self.assertEqual(lines[0]["sha256"], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


if __name__ == "__main__":
    unittest.main()
