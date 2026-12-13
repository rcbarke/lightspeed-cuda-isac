"""Unit gate of implementation index I-15 (selector ws_protocol): python tests/unit/test_ws_freeze.py

The freeze of protocol W and what holds behind it: the frozen records against the validator
of I-01 as this step amended it, the groups that a run may read under a draft and under the
seal, the command freeze of scripts/run_workshop.py on a tree of the double, and the step
tool scripts/ws_stage.py, which names the groups of a job for the tools of the build steps.
No process is started, and no host, lock or GPU is read. One case traces the small SRS sets
of the double of I-07 and is skipped where NumPy is not installed.

The vectors are those of the Unit field of the step that need a frozen protocol:

  * a cell that names a held-out entry under a protocol that is not frozen is refused;
  * a run that names the seal reads the group held_out, and no run reads the group reserve;
  * the freeze fills every hash but the two slots that say until when they stay open, states
    every timed comparison at both deadlines with neither as the primary one, and says its count;
  * a planned cell without a built and rehearsed unit stops the freeze, with the cell named.
"""

import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import run_workshop as runner  # noqa: E402
import ws_campaign_double as double  # noqa: E402
import ws_stage as stage  # noqa: E402

RECORDS = ROOT / "experiments/infocom_ws"
THREE = ("training", "validation", "held_out")


class Frozen(unittest.TestCase):
    """One freeze of a copy of the tree's records, read by every case of the class."""

    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.root = double.tree(Path(cls.scratch.name) / "tree")
        cls.draft = ws.Records(cls.root / double.RECORDS).protocol
        cls.protocol, cls.cells, cls.record, cls.lists = double.frozen(cls.root)
        cls.seal = cls.record["seal"]
        cls.directory = cls.root / double.RECORDS

    def copy(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        directory = Path(scratch.name) / "records"
        import shutil
        shutil.copytree(self.directory, directory)
        return directory

    def test_the_frozen_records_validate_and_the_seal_reads_back(self):
        records = ws.Records(self.directory)
        facts = ws.check_records(records)
        self.assertEqual(facts["protocol"]["status"], "frozen")
        self.assertEqual(facts["protocol"]["open_slots"], ["reduction"])
        self.assertEqual(ws.frozen_sha256(records.protocol), self.seal)
        self.assertEqual(cp.check_frozen(records.protocol, (self.directory / ws.CELLS_FILE).read_bytes()), self.seal)
        self.assertEqual(self.record["tag"], "ws-protocol-1")
        self.assertEqual(self.protocol["seal"]["by"], "Unit Gate")

    def test_every_hash_is_filled_but_the_two_slots_that_say_until_when_they_stay_open(self):
        protocol = self.protocol
        self.assertEqual(protocol["records"]["cells"]["sha256"], cp.file_sha256(self.directory / ws.CELLS_FILE))
        self.assertEqual(protocol["records"]["levels"]["sha256"], cp.file_sha256(self.directory / ws.LEVELS_FILE))
        self.assertIsNone(protocol["records"]["claims"]["sha256"])
        self.assertIn("I-17", protocol["records"]["claims"]["open_until"])
        self.assertIn("I-17", protocol["reduction"]["open_until"])
        self.assertTrue(protocol["runner"]["sha256"])
        self.assertEqual(protocol["campaign"]["lists"]["sha256"], cp.file_sha256(self.directory / cp.LISTS_FILE))
        self.assertTrue(all(item["sha256"] for item in protocol["artifacts"]))

    def test_neither_deadline_is_primary_and_the_count_of_the_comparisons_is_stated(self):
        endpoint = self.protocol["primary_endpoint"]
        self.assertEqual((endpoint["deadline"], endpoint["stated_at"]), (None, ["d_slot", "d_period"]))
        counted = self.protocol["campaign"]["comparisons"]
        self.assertEqual(counted["comparisons"], len(self.protocol["comparisons"]))
        self.assertEqual(counted, self.record["comparisons"])
        self.assertEqual(counted["by_family"]["F12"], {"comparisons": 4, "stated": 20})
        timed = [item for item in self.protocol["comparisons"] if item["deadlines"]]
        self.assertTrue(timed and all(item["deadlines"] == ["d_slot", "d_period"] for item in timed))

    def test_the_duration_of_a_repetition_is_that_of_the_rehearsal(self):
        planned = [cell for cell in self.cells if cell["status"] == "planned"]
        self.assertTrue(all(cell["duration"]["seconds"] == 60.0 for cell in planned))
        self.assertEqual(self.record["cells"], {"cells": len(self.cells), "planned": len(planned),
                                               "blocked": len(self.cells) - len(planned)})
        self.assertEqual(len(self.record["blocked"]), len(self.cells) - len(planned))

    def test_the_held_out_group_is_read_under_the_seal_and_under_nothing_else(self):
        with self.assertRaises(ws.WorkshopError):
            ws.check_read("held_out", self.draft)
        with self.assertRaises(ws.WorkshopError):
            ws.check_read("held_out", self.protocol)
        with self.assertRaises(ws.WorkshopError):
            ws.check_read("held_out", self.protocol, "0" * 64)
        ws.check_read("held_out", self.protocol, self.seal)
        with self.assertRaises(ws.WorkshopError):
            ws.check_read("reserve", self.protocol, self.seal)
        found = cp.check_entries("held_out", self.protocol, self.seal)
        self.assertEqual((found["roles"], found["graded"], found["protocol"]["sha256"]), (THREE, True, self.seal))
        with self.assertRaisesRegex(cp.CampaignError, "a rehearsal is run before the freeze"):
            cp.check_entries("validation", self.protocol)

    def test_a_process_names_the_protocol_once_and_the_readers_hold_it(self):
        self.addCleanup(ws.name_protocol, None)
        ws.name_protocol(self.seal)
        self.assertEqual(ws.named_protocol(), self.seal)
        ws.check_read("held_out", self.protocol)
        with self.assertRaises(ws.WorkshopError):
            ws.check_read("held_out", self.draft)
        ws.name_protocol(None)
        with self.assertRaises(ws.WorkshopError):
            ws.check_read("held_out", self.protocol)

    def test_the_reduction_is_filled_and_the_claim_map_bound_behind_the_seal(self):
        directory = self.copy()
        protocol = json.loads((directory / ws.PROTOCOL_FILE).read_text())
        protocol["reduction"].update(path="scripts/reduce_workshop.py", sha256="a" * 64)
        (directory / ws.PROTOCOL_FILE).write_text(json.dumps(protocol, indent=2) + "\n")
        claims = json.loads((directory / ws.CLAIMS_FILE).read_text())
        claims["note"] = str(claims.get("note") or "") + " Bound by I-17."
        (directory / ws.CLAIMS_FILE).write_text(json.dumps(claims, indent=2) + "\n")
        records = ws.Records(directory)
        ws.check_records(records)
        self.assertEqual(ws.frozen_sha256(records.protocol), self.seal)

    def test_a_change_behind_the_seal_is_found(self):
        directory = self.copy()
        levels = json.loads((directory / ws.LEVELS_FILE).read_text())
        levels["radio_allowance"]["us"] = levels["radio_allowance"]["us"] + 1
        (directory / ws.LEVELS_FILE).write_text(json.dumps(levels, indent=2) + "\n")
        with self.assertRaises(ws.WorkshopError):
            ws.check_records(ws.Records(directory))
        directory = self.copy()
        protocol = json.loads((directory / ws.PROTOCOL_FILE).read_text())
        protocol["decision_rule"] = dict(protocol["decision_rule"], changed="after the freeze")
        self.assertIsNone(ws.frozen_sha256(protocol))
        with self.assertRaisesRegex(cp.CampaignError, "its seal does not hold"):
            cp.check_frozen(protocol, (directory / ws.CELLS_FILE).read_bytes())
        with self.assertRaisesRegex(cp.CampaignError, "the cell list has the hash"):
            cp.check_frozen(self.protocol, (directory / ws.CELLS_FILE).read_bytes() + b"\n")

    def test_a_frozen_protocol_that_names_one_deadline_without_both_stated_is_refused(self):
        directory = self.copy()
        protocol = json.loads((directory / ws.PROTOCOL_FILE).read_text())
        protocol["primary_endpoint"] = {"deadline": None, "reason": None, "fixed": "at the freeze"}
        (directory / ws.PROTOCOL_FILE).write_text(json.dumps(protocol, indent=2) + "\n")
        with self.assertRaises(ws.WorkshopError):
            ws.check_records(ws.Records(directory))

    def test_it_is_frozen_once(self):
        with self.assertRaisesRegex(cp.CampaignError, "it is frozen once"):
            cp.freeze(ws.Records(self.directory), self.lists, [], {}, {}, "0" * 64, "Unit", "2026-12-15T00:00:00Z")


class Refused(unittest.TestCase):
    """What stops a freeze of the draft, each with its reason."""

    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.records = ws.Records(double.tree(Path(cls.scratch.name) / "tree") / double.RECORDS)
        cls.lists = double.covering_lists(cls.records.cells)
        found = cp.check_entries("validation", cls.records.protocol)
        order = cp.attempts_of(cls.lists["units"], cls.records.protocol["resampling"]["seed"], True)
        session = {"host": "unit-a", "protocol_host": "spark", "state": "full_device", "session": "r", "commit": "c",
                   "committed": True}
        lines = [cp.line_of(found, session, item, cls.lists["units"][0], [], 1, "executed", None,
                            "2026-12-14T00:00:00Z", "2026-12-14T00:01:00Z", 60.0, "d", {}, []) for item in order]
        cls.rehearsal = cp.rehearsal_record(found, session, order, lines, [], "2026-12-14T01:00:00Z")

    def freeze(self, lists=None, rehearsals=None, registries=None, records=None):
        return cp.freeze(records or self.records, lists or self.lists,
                         [self.rehearsal] if rehearsals is None else rehearsals, registries or {},
                         {"scripts/run_workshop.py": "0" * 64}, "1" * 64, "Unit", "2026-12-14T02:00:00Z")

    def test_a_unit_that_no_rehearsal_executed_stops_the_freeze(self):
        with self.assertRaisesRegex(cp.CampaignError, "no rehearsal executed the unit\\(s\\) every-family"):
            self.freeze(rehearsals=[])

    def test_a_planned_cell_without_a_unit_stops_the_freeze_with_the_cell_named(self):
        lists = copy.deepcopy(self.lists)
        lists["units"][0]["covers"] = [{"family": ["F1"]}]
        with self.assertRaisesRegex(cp.CampaignError, "planned cell\\(s\\) are realized by no unit"):
            self.freeze(lists)

    def test_a_cell_that_a_rule_blocks_is_written_as_blocked_first(self):
        lists = copy.deepcopy(self.lists)
        lists["blocked"] = [{"select": {"family": ["F6"]}, "reason": "a run showed that it does not launch",
                             "shown_by": "the run of the unit case", "written_by": "I-15"}]
        with self.assertRaisesRegex(cp.CampaignError, "write the blocked cells first"):
            self.freeze(lists)
        cells, changed = cp.apply_blocked(lists, self.records.cells)
        self.assertTrue(changed)
        self.assertTrue(all(cell["status"] == "blocked" and "a run showed" in cell["reason"]
                            for cell in cells if cell["id"] in changed))

    def test_an_artifact_under_two_hashes_stops_the_freeze_and_a_new_one_is_added_by_hash(self):
        held = self.records.protocol["artifacts"][0]
        with self.assertRaisesRegex(cp.CampaignError, f"the artifact {held['id']} has the hash"):
            self.freeze(registries={"I-06": [{"id": held["id"], "sha256": "f" * 64}]})
        protocol, _, record = self.freeze(registries={"I-14": [{"id": "ws-20-causal-unit", "sha256": "e" * 64},
                                                              {"id": held["id"], "sha256": held["sha256"]}]})
        self.assertEqual(record["artifacts"], len(self.records.protocol["artifacts"]) + 1)
        self.assertIn("ws-20-causal-unit", [item["id"] for item in protocol["artifacts"]])
        with self.assertRaisesRegex(cp.CampaignError, "names no identifier or no hash"):
            self.freeze(registries={"I-14": [{"id": "ws-20-causal-unit"}]})

    def test_a_rehearsal_that_began_before_the_rule_of_a_derived_level_stops_the_freeze(self):
        early = dict(self.rehearsal, began_utc="2026-12-01T00:00:00Z")
        with self.assertRaisesRegex(cp.CampaignError, "written before the rehearsal starts"):
            self.freeze(rehearsals=[early])

    def test_a_rehearsal_whose_scores_left_those_of_the_kept_job_stops_the_freeze_until_the_tolerance_is_set(self):
        entry = {"unit": "pusch-20", "cell": "demo_20mhz", "adapter": "cnn", "compared": 60, "joined": 34560,
                 "held_by_one_side": 0, "largest_difference": 0.0026, "worst": {"id": "ws-20-cnn-o3-s1", "arm": "o3"},
                 "by_arm": {"o2": 0.0, "o3": 0.0026}}
        beyond = dict(self.rehearsal, parity=[entry])
        with self.assertRaisesRegex(cp.CampaignError, "lie up to 0.0026 from those of the kept job"):
            self.freeze(rehearsals=[beyond])
        lists = copy.deepcopy(self.lists)
        lists["tolerances"]["parity_logit_cnn"] = 0.01
        _, _, record = self.freeze(lists, rehearsals=[beyond])
        self.assertTrue(record["seal"])
        apart = dict(self.rehearsal, parity=[dict(entry, held_by_one_side=3, largest_difference=0.0)])
        with self.assertRaisesRegex(cp.CampaignError, "formed windows that its kept job does not hold"):
            self.freeze(lists, rehearsals=[apart])
        older = {key: value for key, value in self.rehearsal.items() if key != "parity"}
        self.assertTrue(self.freeze(rehearsals=[older])[2]["seal"])   # a record written before the field was added

    def test_the_draft_is_left_as_it_was(self):
        before = json.dumps(self.records.protocol, sort_keys=True)
        self.freeze()
        self.assertEqual(json.dumps(self.records.protocol, sort_keys=True), before)
        self.assertEqual(self.records.protocol["status"], "draft")


class Command(unittest.TestCase):
    """The command freeze of the runner on a tree of the double."""

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = double.tree(Path(self.scratch.name) / "tree")
        self.site, self.said = double.Site(), []
        records = ws.Records(self.root / double.RECORDS)
        self.lists = double.covering_lists(records.cells)
        (self.root / double.RECORDS / cp.LISTS_FILE).write_text(json.dumps(self.lists, indent=1) + "\n")

    def main(self, *words):
        return runner.main(list(words), site=self.site, root=self.root, say=self.said.append)

    def rehearse(self):
        self.assertEqual(self.main("run", "--entries", "validation"), 0)
        self.assertEqual(self.main("record"), 0)

    def test_the_freeze_writes_the_records_the_archive_and_the_commands_of_the_tag(self):
        self.rehearse()
        draft = (self.root / double.RECORDS / ws.PROTOCOL_FILE).read_text()
        self.assertEqual(self.main("freeze", "--by", "Unit Gate", "--dry-run"), 0)
        self.assertEqual((self.root / double.RECORDS / ws.PROTOCOL_FILE).read_text(), draft)
        self.assertEqual(self.main("freeze", "--by", "Unit Gate", "--cut", "nothing gave"), 0)
        records = ws.Records(self.root / double.RECORDS)
        ws.check_records(records)
        seal = ws.frozen_sha256(records.protocol)
        self.assertTrue(seal)
        record = json.loads((self.root / double.RECORDS / cp.FREEZE_FILE).read_text())
        self.assertEqual((record["schema"], record["seal"], record["cut"]), ("ws-freeze/v1", seal, ["nothing gave"]))
        archive = self.root / "results" / "infocom_ws" / "w1" / "protocol" / seal[:16]
        self.assertEqual(sorted(path.name for path in archive.iterdir()),
                         ["cells.jsonl", "claims.json", "freeze.json", "levels.json", "lists.json", "protocol.json"])
        self.assertTrue(any("git tag ws-protocol-1" in text for text in self.said))
        self.assertTrue(any(f"--entries held_out --protocol {seal[:16]}" in text for text in self.said))
        commit = next(text for text in self.said if "git commit" in text)
        self.assertRegex(commit.strip(), r'^git add experiments/infocom_ws && git commit -m "[^"]+" && git tag ws-protocol-1$')
        self.assertEqual(self.main("freeze", "--by", "Unit Gate"), 2)
        self.assertEqual(self.main("run", "--entries", "validation"), 2)
        self.assertEqual(self.main("run", "--entries", "held_out", "--protocol", seal[:16]), 0)

    def test_the_freeze_is_refused_without_a_rehearsal_without_a_name_and_on_a_changed_tree(self):
        self.assertEqual(self.main("freeze", "--by", "Unit Gate"), 2)
        self.rehearse()
        self.assertEqual(self.main("freeze"), 2)
        self.site.dirty = [" M experiments/infocom_ws/cells.jsonl"]
        self.assertEqual(self.main("freeze", "--by", "Unit Gate"), 2)
        self.assertEqual(ws.Records(self.root / double.RECORDS).protocol["status"], "draft")


class Stage(unittest.TestCase):
    """The step tool: the groups of a job, the adapters of the lists, and what a decider writes."""

    def test_the_groups_are_set_on_the_modules_of_the_table_and_on_no_other(self):
        tool, evaluator = types.SimpleNamespace(ROLES=ws.OPEN_GROUPS), types.SimpleNamespace(ROLES=ws.OPEN_GROUPS)
        loaded = {"stage_matrix": tool, "ocudu_cuda_isac.episodes.domain_matrix": evaluator}
        named = stage.set_roles("stage_matrix", THREE, loaded.__getitem__)
        self.assertEqual(named, list(stage.SEAMS["stage_matrix"]))
        self.assertEqual((tool.ROLES, evaluator.ROLES), (THREE, THREE))
        self.assertEqual(stage.set_roles("stage_matrix", THREE, loaded.__getitem__), named)

    def test_a_module_whose_constant_moved_stops_the_step(self):
        moved = {"stage_matrix": types.SimpleNamespace(), "ocudu_cuda_isac.episodes.domain_matrix": types.SimpleNamespace()}
        with self.assertRaisesRegex(stage.StageError, "the module stage_matrix holds no constant ROLES"):
            stage.set_roles("stage_matrix", THREE, moved.__getitem__)
        other = {"stage_matrix": types.SimpleNamespace(ROLES=("F1", "F2"))}
        with self.assertRaisesRegex(stage.StageError, "holds no constant ROLES of the open groups"):
            stage.set_roles("stage_matrix", THREE, other.__getitem__)
        with self.assertRaisesRegex(stage.StageError, "is no adapter of a stage"):
            stage.set_roles("unknown", THREE)

    def test_every_module_of_the_table_holds_the_constant_in_the_tree(self):
        for names in stage.SEAMS.values():
            for name in names:
                path = (ROOT / "src" / Path(*name.split("."))).with_suffix(".py") if "." in name \
                    else ROOT / "scripts" / f"{name}.py"
                lines = [line for line in path.read_text().splitlines() if line.startswith("ROLES = ")]
                self.assertEqual(len(lines), 1, name)
                self.assertTrue(lines[0].endswith("OPEN_GROUPS"), name)

    def test_the_tools_of_the_table_load_with_the_open_groups(self):
        for name in ("stage_matrix", "stage_controls", "source_stage", "further_stage"):
            module = importlib.import_module(name)
            self.assertEqual(tuple(module.ROLES), tuple(ws.OPEN_GROUPS), name)
            for stage_name in ("replay",) if name != "stage_controls" else ("scan",):
                self.assertTrue(callable(getattr(module, f"stage_{stage_name}")), name)
        import stage_controls
        self.assertTrue(callable(stage_controls.plan_of))
        self.assertTrue({"fit", "rows", "control"} <= set(stage_controls.RECORDS))
        import further_stage
        self.assertTrue(all(callable(getattr(further_stage, name)) for name in ("stage_fixture", "open_parts", "reference_of")))

    def test_every_adapter_that_a_built_unit_names_is_one_of_the_tool(self):
        lists = cp.load_json(RECORDS / cp.LISTS_FILE)
        for unit in lists["units"]:
            for step in unit["steps"]:
                if step["kind"] == "stage":
                    self.assertIn(step["adapter"], stage.STAGES, unit["id"])
                    self.assertIn(step["adapter"], stage.SEAMS, unit["id"])
                elif step["kind"] == "decide":
                    self.assertIn(step["adapter"], stage.DECIDERS, unit["id"])
                    self.assertIn(step["kept"], lists["kept"], unit["id"])
                    self.assertIn(step["samples_of"], [other["id"] for other in lists["units"]], unit["id"])

    def test_the_plan_of_a_job_names_the_groups_of_its_run(self):
        run = types.SimpleNamespace(roles=THREE, facts=lambda: {"unit": "pusch-20", "groups": list(THREE)})
        plan = {"mode": "probe", "take": {"training": 6, "validation": 4}, "sha256": "old"}
        made = stage.campaign_plan(plan, run, cp.sha256_of)
        self.assertEqual(made["take"], {"training": 6, "validation": 4, "held_out": 4})
        self.assertEqual(made["campaign"]["groups"], list(THREE))
        self.assertEqual(made["sha256"], cp.sha256_of({key: value for key, value in made.items() if key != "sha256"}))
        self.assertNotEqual(made["sha256"], "old")
        self.assertIsNone(stage.campaign_plan({"take": None, "sha256": "old"}, run, cp.sha256_of)["take"])

    def test_a_step_is_refused_before_a_file_of_its_job_is_written(self):
        lists = double.real_lists()
        owing = [unit["id"] for unit in lists["units"] if not unit["built"]]
        started = next(unit["id"] for unit in lists["units"] if unit["steps"] and unit["steps"][0]["kind"] == "process")
        with tempfile.TemporaryDirectory() as scratch:
            root = double.tree(Path(scratch) / "tree", lists=lists)
            quiet = {"say": lambda text: None, "root": root}
            words = ["--job", f"{scratch}/job", "--units", scratch, "--step", "1"]
            self.assertEqual(stage.main(words + ["--unit", "pusch-20", "--entries", "held_out", "--protocol", "0" * 16],
                                        **quiet), 2)
            self.assertEqual(stage.main(words + ["--unit", "pusch-20", "--entries", "held_out", "--quick"], **quiet), 2)
            self.assertEqual(stage.main(words + ["--unit", started, "--entries", "validation"], **quiet), 2)
            self.assertEqual(stage.main(words + ["--unit", "no-unit", "--entries", "validation"], **quiet), 2)
            for name in owing[:1]:
                self.assertEqual(stage.main(words + ["--unit", name, "--entries", "validation"], **quiet), 2)
            self.assertFalse((Path(scratch) / "job").exists())

    def decision(self, scratch, quick=False):
        lists = cp.load_json(RECORDS / cp.LISTS_FILE)
        run = types.SimpleNamespace(job=Path(scratch) / "job", cell="demo_20mhz", lists=lists, unit={"id": "pusch-20"},
                                    entries="validation", found={"graded": False}, seal=None, quick=quick,
                                    decided=("validation",), say=lambda text: None)
        return stage.Decision(run, "cnn")

    def test_a_decider_writes_the_scores_the_ties_and_the_parity_with_the_kept_job(self):
        artifact = {"id": "ws-20-cnn-o2-s1", "sha256": "a" * 64}
        with tempfile.TemporaryDirectory() as scratch:
            made = self.decision(scratch)
            self.assertFalse(made.done())
            made.add("ws-20-cnn-o2-s1", artifact, "o2", "validation", ["w1", "w2", "w3"], [0, 0, 1], ["p1", "p1", "p2"],
                     [1.0, 1.0, 3.0], 1.0, "the threshold that the fit froze on this arm",
                     {"windows": ["w1", "w2", "w3"], "scores": [1.0, 1.0, 3.0]})
            made.close()
            summary = json.loads((made.directory / stage.SUMMARY_FILE).read_text())
            line = summary["artifacts"][0]
            self.assertEqual((line["ties"], line["depends"], line["reported_by"]), (2, 2, "area_under_curve"))
            self.assertEqual((line["detected"], line["false_alarms"]), (1, 0))
            self.assertEqual((summary["parity"]["compared"], summary["parity"]["beyond"]), (1, 0))
            scores = json.loads((made.run.job / line["file"]).read_text())
            self.assertEqual((scores["schema"], scores["graded"], scores["group"]), ("ws-scores/v1", False, "validation"))
            self.assertTrue(self.decision(scratch).done())
            with self.assertRaisesRegex(stage.StageError, "Evidence is never overwritten"):
                made.add("ws-20-cnn-o2-s1", artifact, "o2", "validation", ["w1"], [0], ["p1"], [1.0], 1.0, "t")

    def test_scores_that_left_those_of_the_kept_job_are_recorded_and_held_at_the_freeze(self):
        with tempfile.TemporaryDirectory() as scratch:
            made = self.decision(scratch)
            made.add("a", {"id": "a", "sha256": "a" * 64}, "o3", "validation", ["w1", "w2"], [0, 1], ["p1", "p2"],
                     [0.0, 3.0], 1.0, "t", {"windows": ["w1", "w2"], "scores": [0.0, 3.0026]})
            made.close()   # the step ends: its windows are those of the kept job
            summary = json.loads((made.directory / stage.SUMMARY_FILE).read_text())
            self.assertEqual((summary["parity"]["compared"], summary["parity"]["beyond"]), (1, 1))
            self.assertTrue(self.decision(scratch).done())
            entry = cp.parity_entry("pusch-20", summary)
            self.assertEqual((entry["unit"], entry["adapter"], entry["joined"], entry["held_by_one_side"]),
                             ("pusch-20", "cnn", 2, 0))
            self.assertAlmostEqual(entry["largest_difference"], 0.0026)
            self.assertEqual((entry["worst"], list(entry["by_arm"])), ({"id": "a", "arm": "o3"}, ["o3"]))
            lists = made.run.lists
            self.assertIn("the lists allow 0.001", cp.parity_problem(entry, lists))
            self.assertIn("tolerances.parity_logit_cnn", cp.parity_problem(entry, lists))
            wider = dict(lists, tolerances=dict(lists["tolerances"], parity_logit_cnn=0.01))
            self.assertIsNone(cp.parity_problem(entry, wider))
            self.assertEqual((cp.tolerance_of(wider, "cnn"), cp.tolerance_of(wider, "linear")), (0.01, 0.001))

    def test_windows_that_are_not_those_of_the_kept_job_stop_the_step(self):
        with tempfile.TemporaryDirectory() as scratch:
            made = self.decision(scratch)
            made.add("a", {"id": "a", "sha256": "a" * 64}, "o2", "validation", ["w1", "w3"], [0, 1], ["p1", "p2"],
                     [0.0, 3.0], 1.0, "t", {"windows": ["w1", "w2"], "scores": [0.0, 3.0]})
            with self.assertRaisesRegex(stage.StageError, "are not those of its kept job: 1 are held by both and 2 by one"):
                made.close()
            self.assertTrue((made.directory / stage.SUMMARY_FILE).is_file())
            # A later start does not pass the step by finding its summary.
            with self.assertRaisesRegex(stage.StageError, "are not those of its kept job"):
                self.decision(scratch).done()
            self.assertTrue(self.decision(scratch, quick=True).done())   # a quick run holds a part of the windows
            entry = cp.parity_entry("pusch-20", json.loads((made.directory / stage.SUMMARY_FILE).read_text()))
            self.assertIn("formed windows that its kept job does not hold", cp.parity_problem(entry, made.run.lists))

    def test_an_artifact_is_held_to_the_hash_of_the_protocol(self):
        protocol = ws.Records(RECORDS).protocol
        held = protocol["artifacts"][0]
        run = types.SimpleNamespace(protocol=protocol)
        self.assertEqual(stage.Run.held(run, held["id"], held["sha256"]), held["sha256"])
        self.assertEqual(stage.Run.held(run, "an-artifact-the-protocol-does-not-hold", "b" * 64), "b" * 64)
        with self.assertRaisesRegex(stage.StageError, "a unit decides with the artifacts of the protocol"):
            stage.Run.held(run, held["id"], "b" * 64)


class Groups(unittest.TestCase):
    """The reader of a set under three groups: the held-out entries of the double, under the seal alone."""

    def test_the_srs_evaluator_reads_the_group_held_out_under_the_seal_and_not_before(self):
        try:
            import channel_sources_double as sets
            from ocudu_cuda_isac.episodes import channel_sources as evaluator
        except ImportError as error:
            self.skipTest(f"the evaluator of I-07 does not load here: {error}")
        with tempfile.TemporaryDirectory() as scratch:
            root = double.tree(Path(scratch) / "tree")
            draft = ws.Records(root / double.RECORDS).protocol
            protocol, _, record, _ = double.frozen(root)
            directory = sets.shared_sets()
            set_dir = next(path for path in (Path(directory) / "data").iterdir() if path.name == "ws_srs_20")
            self.addCleanup(setattr, evaluator, "ROLES", evaluator.ROLES)
            self.addCleanup(ws.name_protocol, None)
            open_rows, _ = evaluator.table_of(set_dir, draft)
            self.assertEqual({row["group"] for row in open_rows}, set(ws.OPEN_GROUPS))
            stage.set_roles("source_stage", THREE, lambda name: evaluator if name.endswith("channel_sources") else
                            types.SimpleNamespace(ROLES=ws.OPEN_GROUPS))
            with self.assertRaisesRegex(evaluator.SourceStageError, "held_out"):
                evaluator.table_of(set_dir, draft)
            with self.assertRaisesRegex(evaluator.SourceStageError, "held_out"):
                evaluator.table_of(set_dir, protocol)
            ws.name_protocol(record["seal"])
            rows, _ = evaluator.table_of(set_dir, protocol)
            self.assertEqual({row["group"] for row in rows}, set(THREE))
            self.assertEqual([row for row in rows if row["group"] != "held_out"], open_rows)
            self.assertFalse([row for row in rows if row["group"] == "reserve"])


if __name__ == "__main__":
    unittest.main()
