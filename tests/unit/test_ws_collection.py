"""Unit gate of implementation index I-16 (selector study_campaign): python tests/unit/test_ws_collection.py

What is said of the collection of protocol W without a process (src/ocudu_cuda_isac/evaluation/
collection.py), and the tool that reads its records (scripts/ws_collection.py). The records of
the protocol are those of the tree, frozen. The lines of a campaign are formed by the function
of the runner that forms them, and the cases of the tool run on the stand-in collection of
tests/unit/ws_collection_double.py: sessions of the runner itself on a tree of their own.
No case reads the results of this checkout, a lock, a GPU, a clock or Git, so that each holds
before the collection ran on a host and after it. Standard library only.

The vectors, from the Accept field of Sprint 9.4 and from the card of the step:

  * every planned cell has its declared repetitions executed, or is blocked with its reason:
    190 planned cells, 47 blocked and 10 withdrawn, with the coverage of each family;
  * two of three repetitions leave the cells of a timed unit; a warm-up and a failed attempt
    are no repetition; a cell that was executed and gave an adverse result is complete;
  * a line of another protocol, host or state is no line of the collection;
  * a timed session ran on a quiet host, with the state of the host and its temperatures at
    its start and at its end; a session of the dataset list needs neither;
  * a summary states denominators, ties and parity, and no count of decisions.
"""

import argparse
import contextlib
import copy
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
sys.path.insert(0, str(ROOT / "tests" / "unit"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import collection as col  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import host_state as hs  # noqa: E402
import ws_collection as tool  # noqa: E402
import ws_collection_double as double  # noqa: E402

RECORDS = ROOT / "experiments/infocom_ws"
HOSTS = {"spark": "unit-spark", "station": "unit-station"}


def records():
    found = ws.Records(RECORDS)
    lists = cp.load_json(RECORDS / cp.LISTS_FILE)
    seal = cp.check_frozen(found.protocol, (RECORDS / ws.CELLS_FILE).read_bytes())
    return found, lists, seal


def line(lists, cells, seal, name, repetition=1, outcome="executed", attempt=1, sample=True, steps=None, **session):
    """One line of the campaign, by the function of the runner that forms it."""
    unit = next(unit for unit in lists["units"] if unit["id"] == name)
    held = {"host": HOSTS[unit["host"]], "protocol_host": unit["host"], "state": unit["states"][0],
            "session": f"campaign-{HOSTS[unit['host']]}-{unit['states'][0]}-1", "commit": "c" * 40, "committed": True}
    held.update(session)
    found = {"protocol": {"protocol": "W", "version": 1, "status": "frozen", "sha256": seal}, "stage": "campaign",
             "entries": "held_out", "graded": True}
    item = {"unit": name, "list": unit["list"], "repetition": repetition, "order": 1, "sample": sample}
    covered = cp.cells_of_units(cp.coverage(lists, cells)).get(name, [])
    return cp.line_of(found, held, item, unit, covered, attempt, outcome,
                      None if outcome == "executed" else "the tool of the unit said no", "2026-12-14T00:00:00Z",
                      "2026-12-14T00:01:00Z", 60.0, f"units/{name}/attempts/r{repetition}-a{attempt}", {}, steps or [])


def whole(lists, cells, seal, without=()):
    made = []
    for unit in lists["units"]:
        for repetition in range(1, col.declared_repetitions(unit, "campaign") + 1):
            if (unit["id"], repetition) not in without and unit["id"] not in without:
                made.append(line(lists, cells, seal, unit["id"], repetition))
    return made


class Completeness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.lists, cls.seal = records()
        cls.cells = cls.records.cells

    def found(self, lines, stage="campaign"):
        return col.completeness(self.lists, self.cells, lines, stage)

    def test_nothing_collected_leaves_every_planned_cell_with_the_units_that_realize_them(self):
        found = self.found([])
        self.assertFalse(found["complete"])
        self.assertEqual((found["cells"]["cells"], found["cells"]["planned"], found["cells"]["complete"]), (247, 190, 0))
        self.assertEqual((found["cells"]["blocked"], found["cells"]["withdrawn"]), (47, 10))
        self.assertEqual(len(found["cells"]["incomplete"]), 190)
        # Sixteen units realize a planned cell. The two SRS units realize none of their own and remain on no cell.
        self.assertEqual(len(found["units_that_remain"]), 16)
        self.assertNotIn("srs-20", found["units_that_remain"])
        self.assertEqual(found["cells"]["without_a_reason"], [])

    def test_a_whole_record_completes_every_planned_cell_with_the_coverage_of_each_family(self):
        found = self.found(whole(self.lists, self.cells, self.seal))
        self.assertTrue(found["complete"])
        self.assertEqual(found["cells"]["complete"], 190)
        self.assertEqual(found["units_that_remain"], [])
        families = found["families"]
        self.assertEqual(list(families), [f"F{number}" for number in range(1, 15)])
        self.assertEqual(sum(item["planned"] for item in families.values()), 190)
        self.assertEqual(sum(item["blocked"] for item in families.values()), 47)
        self.assertEqual(sum(item["withdrawn"] for item in families.values()), 10)
        # A timed family declares three repetitions of each of its cells, and a family of the dataset one.
        self.assertEqual(families["F5"], {"cells": 4, "planned": 4, "complete": 4, "blocked": 0, "withdrawn": 0,
                                          "repetitions": {"declared": 12, "executed": 12}})
        self.assertEqual(families["F1"]["repetitions"], {"declared": 16, "executed": 16})
        self.assertEqual(families["F13"]["blocked"], 20)
        self.assertIn("F7 12 of 12 (4 blocked) (4 withdrawn)", col.said_of_families(families))
        blocked = [entry for entry in found["by_cell"].values() if entry["status"] == "blocked"]
        self.assertTrue(all(entry["reason"] and entry["complete"] is None for entry in blocked))

    def test_two_of_three_repetitions_leave_the_cells_of_a_timed_unit(self):
        found = self.found(whole(self.lists, self.cells, self.seal, without={("spark-runtime", 3)}))
        self.assertFalse(found["complete"])
        self.assertEqual(found["units_that_remain"], ["spark-runtime"])
        self.assertEqual(found["units"]["spark-runtime"]["repetitions"], {"declared": 3, "executed": [1, 2]})
        self.assertEqual(found["families"]["F5"]["complete"], 0)
        self.assertEqual(found["families"]["F5"]["repetitions"], {"declared": 12, "executed": 8})
        self.assertEqual(len(found["cells"]["incomplete"]), 4)
        self.assertEqual(found["cells"]["complete"], 186)

    def test_a_warm_up_and_a_failed_attempt_are_no_repetition_and_stay_in_the_record(self):
        lines = whole(self.lists, self.cells, self.seal, without={"spark-gnb", "srs-100"})
        lines.append(line(self.lists, self.cells, self.seal, "spark-gnb", 0, sample=False))
        lines.append(line(self.lists, self.cells, self.seal, "spark-gnb", 1, "failed"))
        lines.append(line(self.lists, self.cells, self.seal, "spark-gnb", 1, attempt=2))
        lines.append(line(self.lists, self.cells, self.seal, "srs-100", 1, "failed"))
        found = self.found(lines)
        unit = found["units"]["spark-gnb"]
        self.assertEqual(unit["repetitions"]["executed"], [1])
        self.assertEqual((unit["attempts"], unit["warmups"], unit["outcomes"]["failed"]), (3, 1, 1))
        self.assertFalse(unit["complete"])
        self.assertEqual(unit["last_reason"], "the tool of the unit said no")
        # A unit that realizes no cell of its own is still said as it is: its failure refuses the unit that reads it.
        self.assertFalse(found["units"]["srs-100"]["complete"])
        self.assertEqual(found["units_that_remain"], ["spark-gnb"])

    def test_a_cell_that_was_executed_and_gave_an_adverse_result_is_complete(self):
        adverse = [{"step": 1, "kind": "process", "status": 1, "adverse": [
            {"case": "time_slicing first-x4", "check": "window share", "detail": "beside the receiver: 50 of 56 windows were submitted"}]}]
        lines = whole(self.lists, self.cells, self.seal, without={("spark-staged-20", 2)})
        lines.append(line(self.lists, self.cells, self.seal, "spark-staged-20", 2, steps=adverse))
        found = self.found(lines)
        self.assertTrue(found["complete"])
        unit = found["units"]["spark-staged-20"]
        self.assertEqual([(item["repetition"], item["check"]) for item in unit["adverse"]], [(2, "window share")])
        self.assertEqual(len(found["cells"]["complete_with_an_adverse_result"]), unit and 7)

    def test_a_line_of_another_host_state_or_protocol_is_no_line_of_the_collection(self):
        lines = whole(self.lists, self.cells, self.seal, without={"station-mig_on"})
        for repetition in (1, 2, 3):
            lines.append(line(self.lists, self.cells, self.seal, "station-mig_on", repetition, state="mig_off"))
        found = self.found(lines)
        self.assertEqual(found["units"]["station-mig_on"]["repetitions"]["executed"], [])
        self.assertEqual(found["units"]["station-mig_on"]["executed_on_another_host_or_state"], 3)
        self.assertEqual(found["units_that_remain"], ["station-mig_on"])
        other = whole(self.lists, self.cells, "0" * 64)
        mine, alien = col.stage_lines(lines + other, "campaign", self.seal)
        self.assertEqual((len(mine), alien), (len(lines), len(other)))
        self.assertEqual(len(col.began_before(mine, "2026-12-14T00:00:01Z")), len(mine))
        self.assertEqual(col.began_before(mine, "2026-12-13T17:55:11Z"), [])
        with self.assertRaisesRegex(col.CollectionError, "no stage of the campaign"):
            col.stage_lines(lines, "quick")

    def test_a_rehearsal_is_one_repetition_of_every_unit_and_reads_its_last_executed_attempt(self):
        lines = []
        for unit in self.lists["units"]:
            made = line(self.lists, self.cells, self.seal, unit["id"])
            made.update(stage="rehearsal", entries="validation", graded=False)
            lines.append(made)
        again = dict(lines[0], attempt=2, seconds=7.0, directory="units/pusch-20/attempts/r1-a2")
        found = self.found(lines + [again], "rehearsal")
        self.assertTrue(found["complete"])
        self.assertEqual(found["units"]["spark-gnb"]["repetitions"], {"declared": 1, "executed": [1]})
        self.assertEqual(found["units"]["pusch-20"]["seconds"], {"1": 7.0})
        self.assertEqual(found["families"]["F5"]["repetitions"], {"declared": 4, "executed": 4})


def state(quiet=True, utc="2026-12-14T00:00:00Z", zones=(44.5, 51.0), gpu="41 C"):
    made = {"schema": hs.SCHEMA, "recorded_utc": utc, "hostname": "unit",
            "settings": {"governors": {"performance" if quiet else "powersave": "0-19"}, "compute_clients": [],
                         "graphics_clients": [], "desktop_session": []},
            "readings": {"thermal_zones": [{"zone": f"thermal_zone{index}", "celsius": value}
                                           for index, value in enumerate(zones)], "gpu_temperature": gpu}}
    made["state_sha256"] = hs.state_hash(made)
    made["quiet_host"] = hs.quiet_host(made)
    return col.state_facts(made)


class Sessions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        found, cls.lists, cls.seal = records()
        cls.cells = found.cells

    def entry(self, start, end, unit="spark-gnb", ended="2026-12-14T00:10:00Z"):
        lines = [line(self.lists, self.cells, self.seal, unit, repetition) for repetition in (1, 2, 3)]
        record = {"session": "campaign-unit-spark-full_device-2", "state": "full_device", "list": "timed",
                  "entries": "held_out", "began_utc": "2026-12-14T00:00:00Z", "ended_utc": ended, "commit": "c" * 40,
                  "committed": True}
        return col.session_entry("unit-spark", 2, record, start, end, lines)

    def test_a_timed_session_on_a_quiet_host_with_both_states_has_no_problem(self):
        entry = self.entry(state(), state(utc="2026-12-14T00:10:02Z", zones=(46.0, 58.5), gpu="57 C"))
        self.assertEqual(entry["timed_samples"], 3)
        self.assertEqual(entry["host_state"]["end_seconds_behind_the_session"], 2.0)
        self.assertTrue(entry["host_state"]["settings_unchanged"])
        self.assertEqual(entry["host_state"]["end"]["hottest_zone_celsius"], 58.5)
        self.assertEqual(col.session_problems([entry]), ([], []))

    def test_a_timed_session_on_a_host_that_was_not_quiet_is_a_problem_with_its_cause(self):
        problems, _ = col.session_problems([self.entry(state(quiet=False), state(utc="2026-12-14T00:10:02Z"))])
        self.assertEqual(len(problems), 1)
        self.assertIn("on a host that was not quiet at its start: governor", problems[0])

    def test_a_timed_session_without_a_state_at_its_end_names_the_command_that_writes_it(self):
        problems, _ = col.session_problems([self.entry(state(), None)])
        self.assertEqual(len(problems), 1)
        self.assertIn("python scripts/ws_collection.py end --session 2, on unit-spark", problems[0])
        problems, _ = col.session_problems([self.entry(None, state())])
        self.assertIn("the state of the host at its start is not recorded", problems[0])
        problems, _ = col.session_problems([self.entry({"problem": "the settings do not have the hash"}, state())])
        self.assertIn("the settings do not have the hash", problems[0])

    def test_a_state_without_a_temperature_is_a_problem_at_either_end(self):
        bare = state(zones=(), gpu=None)
        self.assertFalse(bare["temperature_recorded"])
        problems, _ = col.session_problems([self.entry(bare, state(utc="2026-12-14T00:10:02Z"))])
        self.assertIn("at its start holds no temperature", problems[0])
        problems, _ = col.session_problems([self.entry(state(), dict(bare, recorded_utc="2026-12-14T00:10:02Z"))])
        self.assertIn("at its end holds no temperature", problems[0])

    def test_a_state_that_was_recorded_late_or_on_another_host_state_is_said_and_stops_nothing(self):
        late = self.entry(state(), state(utc="2026-12-14T07:10:00Z"))
        problems, notes = col.session_problems([late])
        self.assertEqual(problems, [])
        self.assertIn("25200 s behind the end of the session", notes[0])
        loud = self.entry(state(), state(quiet=False, utc="2026-12-14T00:10:02Z"))
        problems, notes = col.session_problems([loud])
        self.assertEqual(problems, [])
        self.assertIn("the host was not quiet when the state at its end was recorded", notes[0])

    def test_a_session_of_the_dataset_list_needs_neither(self):
        entry = self.entry(None, None, unit="pusch-20")
        self.assertEqual(entry["timed_samples"], 0)
        self.assertEqual(col.session_problems([entry]), ([], []))


class Facts(unittest.TestCase):
    SUMMARY = {"unit": "pusch-20", "cell": "demo_20mhz", "adapter": "cnn", "entries": "held_out", "groups": ["validation", "held_out"],
               "protocol_seal": "a" * 64, "label": None, "tags": {},
               "artifacts": [{"id": "fit", "arm": "o3", "role": role, "windows": count, "target_present": count // 2,
                              "target_absent": count // 2, "without_a_score": 0, "ties": ties, "reported_by": told,
                              "detected": 5, "false_alarms": 1, "strict": 6, "inclusive": 7, "depends": ties}
                             for role, count, ties, told in (("validation", 2304, 0, "count"),
                                                             ("held_out", 1152, 3, "area_under_curve"))],
               "parity": {"rows": [{"id": "fit", "arm": "o3", "joined": 2304, "held_by_one_side": 0,
                                    "largest_difference": 0.05, "spread": 9.0, "decisions_that_change": 2}]}}

    def test_what_is_kept_of_a_decide_step_are_denominators_ties_and_parity_and_no_count_of_decisions(self):
        found = col.decide_facts(self.SUMMARY)
        self.assertEqual(found["roles"], ["held_out", "validation"])
        held = found["rows"][0]
        self.assertEqual((held["role"], held["arm"], held["rows"]), ("held_out", "o3", 1))
        self.assertEqual((held["windows"], held["target_present"], held["target_absent"]), ([1152], [576], [576]))
        self.assertEqual((held["ties"], held["reported_by"]), (3, {"count": 0, "area_under_curve": 1}))
        self.assertFalse(col.holds_counts(found))
        self.assertTrue(col.holds_counts(self.SUMMARY))
        self.assertEqual(found["parity"]["decisions_that_change_by_arm"], {"o3": 2})
        self.assertAlmostEqual(found["parity"]["over_spread_by_arm"]["o3"], 0.05 / 9.0)
        ties = col.ties_of({"pusch-20": {"decided": {"demo_20mhz/cnn": found}}})
        self.assertEqual(ties["held_out"]["by_area_under_curve"], 1)
        self.assertEqual(ties["validation"], {"rows": 1, "by_area_under_curve": 0, "where": []})

    def test_a_summary_refuses_a_count_of_decisions_and_holds_its_hash(self):
        content = {"complete": True, "units": {"pusch-20": {"decided": {"demo_20mhz/cnn": col.decide_facts(self.SUMMARY)}}}}
        record = col.summary_record(content, "2026-12-14T00:00:00Z", "unit-spark", "c" * 40)
        self.assertEqual(col.check_summary(record), content)
        with self.assertRaisesRegex(col.CollectionError, "no count of decisions"):
            col.summary_record({"units": {"pusch-20": {"rows": [{"detected": 576}]}}}, "t", "h", "c")
        self.assertEqual(col.strip_counts({"a": [{"false_alarms": 1, "windows": 2}]}), {"a": [{"windows": 2}]})
        changed = copy.deepcopy(record)
        changed["content"]["complete"] = False
        with self.assertRaisesRegex(col.CollectionError, "does not have the hash it names"):
            col.check_summary(changed)
        with self.assertRaisesRegex(col.CollectionError, "is no ws-campaign-summary/v1 object"):
            col.check_summary({"schema": "ws-rehearsal/v1"})

    def test_a_record_of_a_stage_without_a_field_is_not_read_and_says_which(self):
        replay = {"set": {"entries": {"held_out": 72}}, "captures": [{"role": "held_out"}], "decodes": {"decoded": 1, "planned": 1},
                  "windows": {"held_out": {"expected": 576, "complete": 576}}}
        found = col.facts_of("stage_matrix", {"replay": replay}, {})
        self.assertTrue(found["read"])
        self.assertEqual((found["groups"], found["captures"]), (["held_out"], {"held_out": 1}))
        del replay["decodes"]
        found = col.facts_of("stage_matrix", {"replay": replay}, {})
        self.assertEqual(found["read"], False)
        self.assertIn("KeyError: 'decodes'", found["problem"])
        self.assertIn("is not there", col.facts_of("stage_matrix", {"replay": None}, {})["problem"])
        self.assertIn("no adapter that this step reads", col.facts_of("another", {}, {})["problem"])
        self.assertEqual(set(col.STAGE_FACTS), {"stage_matrix", "stage_controls", "source_stage", "further_stage",
                                                "context_matrix", "framework_replay", "baseline", "runtime", "m3_session"})

    def test_the_groups_that_a_step_holds_follow_the_entries_of_its_run(self):
        self.assertEqual(col.groups_expected("stage_matrix", "stage", "held_out"), ["training", "validation", "held_out"])
        self.assertEqual(col.groups_expected("stage_matrix", "stage", "validation"), ["training", "validation"])
        # Nothing is fitted on the second receiver, on the released chain or in a runtime: no training entry is read.
        for adapter in ("framework_replay", "baseline", "runtime"):
            self.assertEqual(col.groups_expected(adapter, "stage", "held_out"), ["validation", "held_out"])
        self.assertEqual(col.groups_expected("cnn", "decide", "held_out"), ["validation", "held_out"])
        self.assertIsNone(col.groups_expected("m3_session", "stage", "held_out"))

    def test_the_index_says_what_it_holds_by_unit_and_lacks_a_unit_or_a_group_by_name(self):
        _, lists, _ = records()

        def entry(unit, group, size=10, kind="sample set"):
            return {"schema": cp.DATASET_SCHEMA, "unit": unit, "file": f"{unit}/{group}", "group": group, "bytes": size,
                    "kind": kind, "sha256": "0" * 64}
        index = dict(col.index_facts([entry("pusch-20", "training"), entry("pusch-20", "held_out", 5),
                                      entry("pusch-100", "training"), entry("pusch-100", "validation")]), present=True)
        self.assertEqual(index["units"]["pusch-20"], {"files": 2, "bytes": 15, "groups": {"held_out": 1, "training": 1},
                                                      "kinds": {"sample set": {"files": 2, "bytes": 15}}})
        units = {name: {"list": "dataset", "repetitions": {"executed": [1]}} for name in ("pusch-20", "pusch-100", "srs-20")}
        units["srs-20"]["repetitions"]["executed"] = []
        units["controls-20"] = {"list": "dataset", "repetitions": {"executed": [1]}}
        problems = col.index_problems(index, units, lists, "held_out")
        self.assertEqual(len(problems), 2)
        self.assertIn("holds no file of the executed unit controls-20", problems[0])
        self.assertIn("pusch-100 holds files of training, validation and none of held_out", problems[1])
        self.assertIn("is not written", col.index_problems({"present": False}, units, lists, "held_out")[0])
        with self.assertRaisesRegex(col.CollectionError, "no ws-dataset/v1 object"):
            col.index_facts([{"schema": "other"}])


class Runner(unittest.TestCase):
    def test_a_file_of_the_runner_holds_the_hash_of_the_freeze_or_of_a_recorded_decision(self):
        frozen = {"scripts/run_workshop.py": "a" * 64, "scripts/ws_stage.py": "b" * 64}
        self.assertEqual(col.runner_problems(dict(frozen), frozen), [])
        found = dict(frozen, **{"scripts/ws_stage.py": "c" * 64})
        self.assertEqual(col.runner_problems(found, frozen), [("scripts/ws_stage.py", "c" * 64, "b" * 64)])
        record = {"schema": col.DECISIONS_SCHEMA, "decisions": [
            {"decided": "2026-12-14", "by": "Ryan Barker", "what": "a repair that the group held_out alone showed",
             "files": {"scripts/ws_stage.py": "c" * 64}}]}
        self.assertEqual(col.runner_problems(found, frozen, col.check_decisions(record)), [])
        self.assertEqual(col.runner_problems({}, frozen)[0][1], None)
        self.assertEqual(col.check_decisions(None), {})
        for bad, said in (({"schema": "other"}, "object with a list of decisions"),
                          ({"schema": col.DECISIONS_SCHEMA, "decisions": [{"decided": "today"}]}, "names its day"),
                          ({"schema": col.DECISIONS_SCHEMA, "decisions": [
                              {"decided": "2026-12-14", "by": "x", "what": "y", "files": {"a": "short"}}]}, "by no SHA-256")):
            with self.assertRaisesRegex(col.CollectionError, said):
                col.check_decisions(bad)

    def test_the_seconds_between_two_stamps_of_a_record(self):
        self.assertEqual(col.seconds_between("2026-12-14T00:00:00Z", "2026-12-14T00:01:30Z"), 90.0)
        self.assertIsNone(col.seconds_between(None, "2026-12-14T00:01:30Z"))


class Tool(unittest.TestCase):
    """The tool on a collection that the runner itself ran on a tree of the double."""

    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.template = double.tree(Path(cls.scratch.name) / "template")
        spark = double.Site(double.SPARK)
        spark.adverse, spark.fail_first, spark.set_aside = {"spark-staged-20": [2]}, {"srs-100": 1}, {"srs-100": 2}
        double.session(cls.template, spark, "dataset")
        double.session(cls.template, spark, "timed")
        double.station(cls.template)

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name) / "tree"
        shutil.copytree(self.template, self.root)
        self.said = []

    def ctx(self, host=double.SPARK, state="full_device"):
        return double.context(self.root, double.Site(host, state), self.said)

    def test_the_sessions_of_the_runner_are_read_whole_with_what_stays_in_the_record(self):
        content, lines = tool.collect(self.ctx())
        self.assertTrue(content["complete"])
        self.assertEqual((content["cells"]["complete"], content["cells"]["planned"]), (190, 190))
        self.assertEqual(sorted(content["record"]["hosts"]), [double.SPARK, double.STATION])
        self.assertEqual(content["record"]["hosts"][double.STATION]["states"], ["mig_off", "mig_on"])
        # Sixteen units and thirteen of them once, three of them three times, behind one warm-up: 23 attempts and
        # one failed attempt that was run again at once. The station: a warm-up and three samples in each state.
        self.assertEqual((content["record"]["lines"], len(lines)), (24 + 8, 32))
        unit = content["units"]["srs-100"]
        self.assertEqual((unit["attempts"], unit["outcomes"]["failed"], unit["repetitions"]["executed"]), (2, 1, [1]))
        self.assertEqual(len(unit["records"]["step:1:source_stage:ota_100mhz"]["launches_set_aside"]), 2)
        staged = content["units"]["spark-staged-20"]
        self.assertEqual([item["repetition"] for item in staged["adverse"]], [2])
        self.assertEqual(staged["evidence"], {"1": True, "2": True, "3": True})
        self.assertEqual(staged["time_marks"]["1"]["staged_harness:demo_20mhz:radio_allowance"], {"files": 1, "samples": 4})
        self.assertEqual(content["units"]["spark-gnb"]["time_marks"]["3"]["gnb_of_record:ota_100mhz:sensing_deadline"],
                         {"files": 1, "samples": 4})
        self.assertEqual(sorted(content["units"]["spark-runtime"]["records"]),
                         [f"step:{step}:runtime:{cell}:r{number}" for step, cell in ((1, "demo_20mhz"), (2, "ota_100mhz"))
                          for number in (1, 2, 3)])
        context = content["units"]["context-20"]
        self.assertEqual(len(context["records"]["step:1:context_matrix:demo_20mhz"]["patterns"]["held_out"]), 8)
        self.assertEqual(len(context["decided"]["demo_20mhz/context"]["patterns"]["held_out"]), 8)
        self.assertEqual(len(content["units"]["framework-100"]["decided"]), 9)
        self.assertFalse(col.holds_counts(content))
        self.assertEqual(tool.problems_of(self.ctx(), content)[0], [])
        timed = [entry for entry in content["sessions"] if entry["timed_samples"]]
        self.assertEqual([(entry["host"], entry["number"], entry["timed_samples"]) for entry in timed],
                         [(double.SPARK, 2, 9), (double.STATION, 1, 3), (double.STATION, 2, 3)])
        self.assertTrue(all(entry["host_state"]["end"]["temperature_recorded"] for entry in content["sessions"]))

    def test_the_state_at_the_end_of_a_session_is_written_once_behind_a_session_that_ended(self):
        ctx = self.ctx()
        directory = ctx.host_dir("held_out") / "sessions"
        with self.assertRaisesRegex(col.CollectionError, "already exists. A record of the host state is never overwritten"):
            tool.end_state(ctx, "held_out")
        (directory / "2" / col.END_STATE_FILE).unlink()
        target, facts, session = tool.end_state(ctx, "held_out")
        self.assertEqual(target, directory / "2" / col.END_STATE_FILE)
        self.assertTrue(facts["quiet"] and facts["temperature_recorded"])
        self.assertEqual(session["list"], "timed")
        # It is the record of the preflight, taken again: one hash where nothing of the host changed.
        self.assertEqual(facts["state_sha256"], tool.state_of(directory / "2" / col.START_STATE_FILE)["state_sha256"])
        with self.assertRaisesRegex(col.CollectionError, "holds no session 7"):
            tool.end_state(ctx, "held_out", 7)
        # A session that is still running, or that was killed, has no record of its end: it is named, or nothing is written.
        (directory / "2" / col.END_STATE_FILE).unlink()
        (directory / "2" / col.SESSION_FILE).unlink()
        with self.assertRaisesRegex(col.CollectionError, "has not ended, or it was killed"):
            tool.end_state(ctx, "held_out")
        self.assertFalse((directory / "2" / col.END_STATE_FILE).exists())
        self.assertEqual(tool.end_state(ctx, "held_out", 2)[2], None)
        with contextlib.redirect_stderr(io.StringIO()) as refused:
            self.assertEqual(tool.main(["end", "--entries", "validation"], site=double.Site(), root=self.root,
                                       say=self.said.append), 2)
        self.assertIn("is recorded for a session of the collection", refused.getvalue())

    def test_a_session_without_its_end_is_a_problem_until_the_state_is_written_late_and_then_a_note(self):
        ctx = self.ctx()
        (ctx.host_dir("held_out") / "sessions" / "2" / col.END_STATE_FILE).unlink()
        content, _ = tool.collect(ctx)
        problems, _ = tool.problems_of(ctx, content)
        self.assertEqual(len(problems), 1)
        self.assertIn("the state of the host at its end is not recorded", problems[0])
        late = double.Site(double.SPARK)
        late.ticks = 7 * 3600
        self.assertEqual(tool.cmd_end(double.context(self.root, late, self.said), argparse.Namespace(entries="held_out", session=2)), 0)
        self.assertIn("no reading at the end of the session any more", self.said[-1])
        content, _ = tool.collect(ctx)
        problems, notes = tool.problems_of(ctx, content)
        self.assertEqual(problems, [])
        self.assertTrue(any("behind the end of the session" in text for text in notes))

    def test_a_summary_of_a_part_stays_out_of_the_tree_and_a_whole_one_is_written_beside_the_index(self):
        ctx = self.ctx()
        stage = tool.stage_dir(ctx, "held_out")
        shutil.rmtree(stage / "hosts" / double.STATION)
        args = argparse.Namespace(entries="held_out", write=True)
        self.assertEqual(tool.cmd_summary(ctx, args), 1)
        self.assertTrue((stage / col.SUMMARY_FILE).is_file())
        self.assertFalse((ctx.records_dir / col.SUMMARY_FILE).exists())
        self.assertTrue(any("nothing was written into the tree: 9 planned cell(s)" in text for text in self.said))
        self.assertTrue(any(text.startswith("FAIL  I-16 the unit station-mig_off has 0 of 3") for text in self.said))

    def test_the_whole_summary_is_what_the_records_give_whenever_it_is_formed(self):
        self.assertEqual(double.closing(self.root), 0)
        ctx = self.ctx()
        record = cp.load_json(ctx.records_dir / col.SUMMARY_FILE)
        content, _ = tool.collect(ctx)
        self.assertEqual(col.check_summary(record), content)
        self.assertEqual(record["sha256"], cp.sha256_of(content))
        self.assertEqual((record["schema"], record["index"], record["written_on"]), (col.SUMMARY_SCHEMA, "I-16", double.SPARK))
        self.assertEqual((ctx.records_dir / col.SUMMARY_FILE).read_bytes(),
                         (tool.stage_dir(ctx, "held_out") / col.SUMMARY_FILE).read_bytes())
        self.assertTrue(content["record"]["merged"]["same"])
        self.assertTrue(content["dataset"]["in_the_tree"]["same"])
        self.assertEqual(sorted(content["dataset"]["units"]), sorted(
            unit["id"] for unit in ctx.lists["units"] if unit["list"] == "dataset"))
        self.assertTrue(all("held_out" in item["groups"] for item in content["dataset"]["units"].values()))
        # Nothing of the tree but the two records of the step is written, and nothing that the freeze holds.
        frozen = ws.Records(ctx.records_dir).protocol["runner"]["files"]
        self.assertEqual({name: cp.file_sha256(self.root / name) for name in frozen}, frozen)
        self.assertEqual(double.seal_of(self.root), content["protocol"]["seal"])

    def test_a_summary_before_the_copy_of_the_station_is_taken_says_which_command_is_owed(self):
        ctx = self.ctx()
        self.assertEqual(tool.cmd_summary(ctx, argparse.Namespace(entries="held_out", write=False)), 1)
        text = "\n".join(self.said)
        self.assertIn("python scripts/run_workshop.py take --host NAME", text)
        self.assertIn("python scripts/run_workshop.py index", text)
        self.assertIn("nothing was written: --write keeps the summary", text)
        self.assertFalse((tool.stage_dir(ctx, "held_out") / col.SUMMARY_FILE).exists())
        with contextlib.redirect_stderr(io.StringIO()) as refused:
            self.assertEqual(tool.main(["summary", "--write", "--entries", "validation"], site=double.Site(),
                                       root=self.root, say=self.said.append), 2)
        self.assertIn("a summary is written of the collection", refused.getvalue())

    def test_the_status_says_what_a_host_still_runs_with_the_seal_and_the_end_of_the_session(self):
        ctx = self.ctx(double.STATION, "mig_off")
        self.assertEqual(tool.cmd_status(ctx, argparse.Namespace(entries="held_out", state=None)), 0)
        self.assertIn("every unit of this host, unit-station in the state mig_off, is collected", self.said[-1])
        stage = tool.stage_dir(ctx, "held_out")
        shutil.rmtree(stage / "hosts" / double.SPARK / "units" / "spark-gnb")
        path = stage / "hosts" / double.SPARK / cp.CAMPAIGN_FILE
        kept = [text for text in path.read_text().splitlines() if '"unit": "spark-gnb"' not in text]
        path.write_text("".join(text + "\n" for text in kept))
        self.said.clear()
        self.assertEqual(tool.cmd_status(self.ctx(), argparse.Namespace(entries="held_out", state=None)), 0)
        text = "\n".join(self.said)
        # The gNB of record realizes fourteen cells, of F6, F7, F8 and F11 at both cells.
        self.assertIn("176 of 190 planned cells are complete", text)
        self.assertIn("spark-gnb            spark    0 of 3 repetition(s)", text)
        self.assertIn(f"python scripts/run_workshop.py run --entries held_out --protocol {double.seal_of(self.root)[:16]} "
                      "--list timed; python scripts/ws_collection.py end", text)
        self.assertNotIn("--list dataset", text)

    def test_what_a_unit_left_is_a_problem_where_a_group_a_pattern_or_the_parity_is_not_that_of_the_run(self):
        ctx = self.ctx()
        job = ctx.host_dir("held_out") / "units"
        replay = job / "pusch-100" / "job" / "ota_100mhz" / "replay.json"
        record = json.loads(replay.read_text())
        record["captures"] = [item for item in record["captures"] if item["role"] != "held_out"]
        replay.write_text(json.dumps(record))
        context = job / "context-20" / "job" / "demo_20mhz" / "replay.json"
        record = json.loads(context.read_text())
        del record["samples"]["held_out"]["narrow"]
        context.write_text(json.dumps(record))
        (job / "sources-20" / "job" / "demo_20mhz" / "decide" / "linear_sources" / "summary.json").unlink()
        scan = job / "controls-20" / "job" / "demo_20mhz" / "scan.json"
        record = json.loads(scan.read_text())
        del record["windows"]
        scan.write_text(json.dumps(record))
        content, _ = tool.collect(ctx)
        problems, _ = col.unit_problems(content["units"], ctx.lists, "held_out", content["protocol"]["seal"],
                                        content["patterns"])
        text = "\n".join(problems)
        self.assertEqual(len(problems), 4, text)
        self.assertIn("pusch-100 step 1 (stage_matrix): its record holds nothing of the group held_out", text)
        self.assertIn("context-20: the entries of held_out were not replayed under the pattern(s) narrow", text)
        self.assertIn("sources-20 step 2 (demo_20mhz/linear_sources): its summary is not there", text)
        self.assertIn("controls-20 step:1:stage_controls:demo_20mhz: the record of the stage is not the one that was read", text)

    def test_a_timed_repetition_without_a_raw_record_holds_no_time_mark(self):
        ctx = self.ctx()
        out = ctx.host_dir("held_out") / "units" / "spark-gnb" / "attempts"
        shutil.rmtree(next(out.glob("r2-a1/out/*/split_profiles/du_gnb-*")))
        content, _ = tool.collect(ctx)
        problems = col.mark_problems(content["units"], ctx.lists)
        self.assertEqual(len(problems), 1)
        self.assertIn("spark-gnb r2: no reader of the levels finds a time mark below its attempt", problems[0])


class Rehearsal(unittest.TestCase):
    def test_the_readers_read_the_rehearsal_that_a_host_holds_behind_the_freeze_and_write_nothing(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = double.tree(Path(scratch) / "tree")
            double.rehearsed(root)
            before = sorted(str(path) for path in root.rglob("*"))
            said = []
            ctx = double.context(root, double.Site(), said)
            content, lines = tool.collect(ctx, "validation")
            self.assertEqual((content["stage"], content["protocol"]["seal"]), ("rehearsal", None))
            mine = {name for name, held in content["units"].items() if held["repetitions"]["executed"]}
            self.assertEqual(len(mine), 16)
            self.assertEqual(content["units"]["pusch-20"]["records"]["step:1:stage_matrix:demo_20mhz"]["groups"],
                             ["training", "validation"])
            self.assertEqual(content["units"]["context-100"]["decided"]["ota_100mhz/context"]["roles"], ["validation"])
            self.assertEqual(col.unit_problems(content["units"], ctx.lists, "validation", None, content["patterns"])[0], [])
            self.assertEqual(tool.cmd_summary(ctx, argparse.Namespace(entries="validation", write=False)), 1)
            self.assertIn("nothing is written of a rehearsal", said[-1])
            self.assertEqual(before, sorted(str(path) for path in root.rglob("*")))


if __name__ == "__main__":
    unittest.main()
