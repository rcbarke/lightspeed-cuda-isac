"""Unit gate of implementation index I-15 (selector ws_protocol): python tests/unit/test_ws_freeze.py

The freeze of protocol W and what holds behind it: the frozen records against the validator
of I-01 as this step amended it, the groups that a run may read under a draft and under the
seal, the command freeze of scripts/run_workshop.py on a tree of the double, and the step
tool scripts/ws_stage.py, which names the groups of a job for the tools of the build steps.
No process is started, and no host, lock or GPU is read. The cases that trace the small SRS
sets of the double of I-07 and those of the export of I-08 are skipped where NumPy is not
installed.

The vectors are those of the Unit field of the step that need a frozen protocol:

  * a cell that names a held-out entry under a protocol that is not frozen is refused;
  * a run that names the seal reads the group held_out, and no run reads the group reserve;
  * the freeze fills every hash but the two slots that say until when they stay open, states
    every timed comparison at both deadlines with neither as the primary one, and says its count;
  * a planned cell without a built and rehearsed unit stops the freeze, with the cell named.

The unit of family F12 adds three: an entry of an open group is replayed under the four seen
allocation patterns and one of held_out under all eight; a held-out pattern is refused for a
validation entry with its name; and the frozen fits of I-14 decide with the reference row on
the histories of every pattern that a run replayed, a validation score beside its kept one.
"""

import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the evaluator of I-08 is NumPy where it is imported, and the grids of the export are formed with it"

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


class Tree(unittest.TestCase):
    """One freeze of a copy of the tree's records, read by every case of a class."""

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


class Frozen(Tree):
    """The frozen records: what the freeze fills, what stays open, and what holds behind the seal."""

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
        withdrawn = [cell for cell in self.cells if cell["status"] == "withdrawn"]
        self.assertEqual(self.record["cells"], {"cells": len(self.cells), "planned": len(planned),
                                               "blocked": len(self.cells) - len(planned) - len(withdrawn),
                                               "withdrawn": len(withdrawn)})
        self.assertEqual(len(self.record["blocked"]) + len(self.record["withdrawn"]), len(self.cells) - len(planned))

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
        with self.assertRaisesRegex(cp.CampaignError, "write those cells first"):
            self.freeze(lists)
        cells, changed = cp.apply_blocked(lists, self.records.cells)
        self.assertTrue(changed)
        self.assertTrue(all(cell["status"] == "blocked" and "a run showed" in cell["reason"]
                            for cell in cells if cell["id"] in changed))

    def test_a_withdrawn_cell_carries_a_dated_decision_enters_no_comparison_and_is_no_blocked_cell(self):
        lists = copy.deepcopy(self.lists)
        lists["withdrawn"] = [{"select": {"family": ["F8"], "axes": {"split": "monolithic"}}, "decided": "2026-12-13",
                               "reason": "withdrawn from version 1: no step built its driver", "written_by": "I-15"}]
        cp.check_lists(lists)
        with self.assertRaisesRegex(cp.CampaignError, "blocked or withdrawn: write those cells first"):
            self.freeze(lists)
        cells, changed = cp.apply_blocked(lists, self.records.cells)
        mine = [cell for cell in cells if cell["id"] in changed]
        self.assertTrue(mine and all(cell["status"] == "withdrawn" and "decided 2026-12-13" in cell["reason"]
                                     for cell in mine))
        for cell in mine:
            ws.check_cell(cell)
        with self.assertRaisesRegex(ws.WorkshopError, "a withdrawn cell the decision that withdrew it"):
            ws.check_cell(dict(mine[0], reason=None))
        found = cp.coverage(lists, cells)
        self.assertTrue(all(found[name]["unit"] is None and not found[name]["built"] for name in changed))
        named = {name for item in cp.comparisons_of(self.records.protocol, cells) for name in (item["row"], item["control"])}
        self.assertFalse(named & set(changed))
        bad = copy.deepcopy(lists)
        bad["withdrawn"][0]["decided"] = "soon"
        with self.assertRaisesRegex(cp.CampaignError, "the day it was decided"):
            cp.check_lists(bad)

    def test_the_staged_harness_at_the_second_cell_is_withdrawn_from_version_1_and_reported_on_the_gnb(self):
        lists = cp.load_json(RECORDS / cp.LISTS_FILE)
        cells = [json.loads(line) for line in (RECORDS / ws.CELLS_FILE).read_text().splitlines()]
        withdrawn = [cell for cell in cells if cell["status"] == "withdrawn"]
        self.assertEqual(len(withdrawn), 10)
        self.assertTrue(all(cell["run"]["axes"]["cell"] == "ota_100mhz" and cell["run"]["axes"]["split"] == "staged_harness"
                            and cell["family"] in ("F6", "F7", "F8", "F11") for cell in withdrawn))
        self.assertEqual(cp.states_by_rules(lists, cells), {})
        planned = [cell for cell in cells if cell["status"] == "planned" and cell["run"]["axes"]["cell"] == "ota_100mhz"
                   and cell["run"]["axes"]["split"] == "monolithic"]
        self.assertTrue({"F7", "F8", "F11"} <= {cell["family"] for cell in planned})
        self.assertEqual(cp.uncovered(cp.coverage(lists, cells)), ([], []))
        self.assertTrue(all(unit["built"] for unit in lists["units"]))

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
            made.add("a", {"id": "a", "sha256": "a" * 64}, "o2", "validation", ["w1", "w2"], [0, 1], ["p1", "p2"],
                     [0.0, 3.0], 1.0, "t", {"windows": ["w1", "w2"], "scores": [0.0, 3.0026]})
            made.close()   # the step ends: its windows are those of the kept job
            summary = json.loads((made.directory / stage.SUMMARY_FILE).read_text())
            self.assertEqual((summary["parity"]["compared"], summary["parity"]["beyond"]), (1, 1))
            self.assertTrue(self.decision(scratch).done())
            entry = cp.parity_entry("pusch-20", summary)
            self.assertEqual((entry["unit"], entry["adapter"], entry["joined"], entry["held_by_one_side"]),
                             ("pusch-20", "cnn", 2, 0))
            self.assertAlmostEqual(entry["largest_difference"], 0.0026)
            self.assertEqual((entry["worst"], list(entry["by_arm"])), ({"id": "a", "arm": "o2"}, ["o2"]))
            lists = made.run.lists
            # An arm that a replay forms again bit for bit is held to the tolerance of a score, whatever its spread.
            self.assertIn("the lists allow 0.001", cp.parity_problem(entry, lists))
            self.assertIn("bit for bit", cp.parity_problem(entry, lists))
            wider = dict(lists, tolerances=dict(lists["tolerances"], parity_logit_cnn=0.01))
            self.assertIsNone(cp.parity_problem(entry, wider))
            self.assertEqual((cp.tolerance_of(wider, "cnn"), cp.tolerance_of(wider, "linear")), (0.01, 0.001))

    def test_an_arm_of_the_executed_estimate_is_held_against_the_spread_of_its_row(self):
        kept = {"windows": ["w1", "w2", "w3", "w4"], "scores": [-4.0, -1.0, 1.0, 4.0]}

        def entry_of(scores, arm="o3", threshold=1.0):
            with tempfile.TemporaryDirectory() as scratch:
                made = self.decision(scratch)
                made.add("a", {"id": "a", "sha256": "a" * 64}, arm, "validation", kept["windows"], [0, 0, 1, 1],
                         ["p1", "p1", "p2", "p2"], scores, threshold, "t", kept)
                made.close()
                summary = json.loads((made.directory / stage.SUMMARY_FILE).read_text())
                return cp.parity_entry("pusch-20", summary), summary, made.run.lists

        entry, summary, lists = entry_of([-4.0, -1.0, 1.107, 4.0])
        row = summary["parity"]["rows"][0]
        self.assertEqual((row["differ"], row["decisions_that_change"]), (1, 1))     # the kept score sat on the threshold
        self.assertAlmostEqual(row["spread"], cp.spread_of([-4.0, -1.0, 1.107, 4.0]))
        self.assertAlmostEqual(entry["over_spread_by_arm"]["o3"], 0.107 / row["spread"])
        self.assertEqual(entry["decisions_that_change_by_arm"], {"o3": 1})
        self.assertEqual(lists["tolerances"][cp.SHARE_OF_SPREAD], 0.25)
        self.assertIsNone(cp.parity_problem(entry, lists))
        # The same difference on an arm that repeats is a fault to find.
        self.assertIn("bit for bit", cp.parity_problem(entry_of([-4.0, -1.0, 1.107, 4.0], arm="o1")[0], lists))
        # A difference of the size of the scores themselves is no repeat of the estimate.
        far = entry_of([-4.0, -1.0, 3.0, 4.0])[0]
        self.assertIn("of the spread of its row", cp.parity_problem(far, lists))
        self.assertIn("tolerances.parity_share_of_spread", cp.parity_problem(far, lists))
        # A summary that was written before a row held its spread is read with the spreads of its files.
        old = json.loads(json.dumps(summary))
        for name in ("spread", "differ", "decisions_that_change"):
            old["parity"]["rows"][0].pop(name)
        self.assertIn("write the record again", cp.parity_problem(cp.parity_entry("pusch-20", old), lists))
        again = cp.parity_entry("pusch-20", old, [row["spread"]])
        self.assertEqual((again["rows_with_a_spread"], cp.parity_problem(again, lists)), (1, None))
        # Without the share in the lists, the tolerance of a score holds every arm, as it did.
        plain = dict(lists, tolerances={key: value for key, value in lists["tolerances"].items()
                                        if key != cp.SHARE_OF_SPREAD})
        self.assertIn("the lists allow 0.001", cp.parity_problem(entry, plain))

    def test_the_spread_of_a_row_written_before_is_read_from_its_file_of_scores(self):
        with tempfile.TemporaryDirectory() as scratch:
            made = self.decision(scratch)
            kept = {"windows": ["w1", "w2"], "scores": [0.0, 2.0]}
            for name, scores in (("energy", [0.0, 2.0]), ("delay", [0.0, 2000.0])):   # two statistics of one template
                made.add(name, {"id": "templates", "sha256": "a" * 64}, "o3", "validation", ["w1", "w2"], [0, 1],
                         ["p1", "p2"], scores, 1.0, "t", kept)
            made.close()
            path = made.directory / stage.SUMMARY_FILE
            summary = json.loads(path.read_text())
            for row in summary["parity"]["rows"]:
                row.pop("spread")
            self.assertEqual(runner.spreads_of(path, summary), [1.0, 1000.0])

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


class Context(Tree):
    """The unit of family F12: the patterns of each group, and the frozen fits of I-14 deciding on their histories."""

    SEEN = ("full", "inner", "full_inner", "full_skip2")
    HELD = ("low_high", "narrow", "inner_skip1", "random")

    def test_an_open_group_holds_the_seen_patterns_and_held_out_all_eight(self):
        from ocudu_cuda_isac.evaluation import context_matrix as cm
        self.assertEqual((cm.SEEN, cm.HELD_OUT), (self.SEEN, self.HELD))
        held = stage.patterns_by_group(THREE, cm.SEEN, cm.PATTERNS)
        self.assertEqual(held, {"training": list(self.SEEN), "validation": list(self.SEEN),
                                "held_out": list(self.SEEN + self.HELD)})
        self.assertEqual(stage.patterns_by_group(ws.OPEN_GROUPS, cm.SEEN, cm.PATTERNS),
                         {"training": list(self.SEEN), "validation": list(self.SEEN)})

    def test_the_tool_of_i14_replays_a_group_under_the_patterns_named_for_it(self):
        import context_matrix as tool
        self.addCleanup(setattr, tool, "PATTERNS_OF", tool.PATTERNS_OF)
        self.assertEqual(tool.PATTERNS_OF, {})
        for role in THREE:
            self.assertEqual(tool.patterns_for(role), self.SEEN, role)
        tool.PATTERNS_OF = {"held_out": tuple(reversed(self.SEEN + self.HELD))}
        self.assertEqual(tool.patterns_for("held_out"), self.SEEN + self.HELD)
        self.assertEqual(tool.patterns_for("validation"), self.SEEN)
        tool.PATTERNS_OF = {"held_out": ("full", "sideways")}
        with self.assertRaisesRegex(tool.JobError, "'sideways' is no pattern of the study"):
            tool.patterns_for("held_out")

    def test_a_held_out_pattern_is_refused_for_an_open_group_and_read_under_the_seal(self):
        import context_matrix as tool
        from ocudu_cuda_isac.evaluation import context_matrix as cm
        patterns = tool.patterns_of(cm.check_study(json.loads((ROOT / tool.STUDY).read_text())))
        for name in self.HELD:
            for group in ws.OPEN_GROUPS:
                with self.assertRaisesRegex(cm.DomainError, f"the pattern {name} is held out"):
                    cm.check_use(patterns[name], group, self.protocol, self.seal)
            with self.assertRaises(cm.DomainError):
                cm.check_use(patterns[name], "held_out", self.draft)
            with self.assertRaises(cm.DomainError):
                cm.check_use(patterns[name], "held_out", self.protocol, "0" * 64)
            cm.check_use(patterns[name], "held_out", self.protocol, self.seal)
            with self.assertRaises(cm.DomainError):
                cm.check_use(patterns[name], "reserve", self.protocol, self.seal)
        for name in self.SEEN:
            cm.check_use(patterns[name], "validation", self.draft)
            cm.check_use(patterns[name], "held_out", self.protocol, self.seal)

    def test_the_stage_names_the_patterns_on_the_tool_and_in_the_plan_of_its_job(self):
        import context_matrix as tool
        from ocudu_cuda_isac.evaluation import domain_matrix as dm
        seen = {}

        class Cell:
            def __init__(self, plan, study, protocol, name, job, references, say):
                self.name, self.directory = name, Path(job) / name

            def record(self, name):
                return self.directory / f"{name}.json"

        def stage_of(name):
            def runner(cell):
                seen[name] = {role: tool.patterns_for(role) for role in THREE}
                cell.record(name).write_text("{}")
            return runner

        plan = {"mode": "context", "take": None, "cells": {"demo_20mhz": {}}}
        plan["sha256"] = dm.sha256_of(plan)
        for name, value in (("resolve", lambda study, quick: (dict(plan), {}, {})), ("Cell", Cell),
                            ("RUNNERS", {name: stage_of(name) for name in ("grants", "replay")})):
            self.addCleanup(setattr, tool, name, getattr(tool, name))
            setattr(tool, name, value)
        self.addCleanup(setattr, tool, "PATTERNS_OF", tool.PATTERNS_OF)
        with tempfile.TemporaryDirectory() as scratch:
            said = []
            run = types.SimpleNamespace(quick=False, roles=THREE, cell="demo_20mhz", job=Path(scratch) / "job",
                                        step={"stages": ["grants", "replay"]}, say=said.append,
                                        facts=lambda: {"unit": "context-20", "groups": list(THREE)})
            stage.adapt_context_matrix(run)
            every = self.SEEN + self.HELD
            self.assertEqual(seen["replay"], {"training": self.SEEN, "validation": self.SEEN, "held_out": every})
            self.assertEqual(sorted(seen), ["grants", "replay"])
            kept = json.loads((run.job / stage.JOB_FILE).read_text())["plan"]
            self.assertEqual(kept["patterns_by_group"]["held_out"], list(every))
            self.assertEqual(kept["patterns_by_group"]["validation"], list(self.SEEN))
            self.assertEqual(kept["sha256"], dm.sha256_of({key: value for key, value in kept.items() if key != "sha256"}))
            self.assertNotEqual(kept["sha256"], plan["sha256"])
            # A rehearsal replays no entry under a held-out pattern, and its job is another plan than that of the campaign.
            rehearsal = types.SimpleNamespace(quick=False, roles=ws.OPEN_GROUPS, cell="demo_20mhz",
                                              job=Path(scratch) / "rehearsal", step={"stages": ["replay"]},
                                              say=said.append,
                                              facts=lambda: {"unit": "context-20", "groups": list(ws.OPEN_GROUPS)})
            stage.adapt_context_matrix(rehearsal)
            self.assertEqual(tool.PATTERNS_OF, {"training": self.SEEN, "validation": self.SEEN})
            self.assertTrue(all(found == self.SEEN for found in seen["replay"].values()))
            run.roles = ws.OPEN_GROUPS
            with self.assertRaisesRegex(stage.StageError, "holds the job of the plan"):
                stage.adapt_context_matrix(run)

    def context_run(self, scratch, quick=False, decided=("validation", "held_out"), scores=None):
        """A run of the unit context-20 on a job that holds the samples of a replay, beside two kept jobs of files alone."""
        from ocudu_cuda_isac.evaluation import context_matrix as cm
        scratch, cell = Path(scratch), "demo_20mhz"
        kept, source, here = scratch / "i14" / cell, scratch / "i06" / cell, scratch / "units" / "context-20" / "job" / cell
        every = self.SEEN + self.HELD
        scores = scores or (lambda name, pattern, count: [0.25 * index for index in range(count)])
        fits = [{"id": f"ws-20-gru-{entry}-{label}", "directory": f"fits/{entry}/{label}", "artifact_sha256": mark * 64,
                 "conditioning": entry, "label": label, "role": role, "seed": seed, "trained_on": "o3_executed",
                 "threshold": {"logit": 0.5}}
                for entry, label, role, seed, mark in (("none", "seed-1", "arm", 1, "a"),
                                                       ("mask_time_state", "seed-1", "arm", 1, "b"),
                                                       ("mask_time_state", "seed-1-again", "spread", 1, "c"))]
        reference = [{"id": f"ws-20-cnn-s{seed}", "directory": f"fits/cnn/seed-{seed}", "artifact_sha256": mark * 64,
                      "chain": cm.REFERENCE_CHAIN, "arm": arm, "seed": seed, "trained_on": "o3_executed",
                      "threshold": {"logit": 0.75}}
                     for seed, mark, arm in ((9, "e", cm.REFERENCE_ARM), (7, "d", cm.REFERENCE_ARM), (7, "f", "o2-paired"))]
        windows = {name: [f"{name}/w{index}" for index in range(4)] for name in every}
        for path, value in ((kept / "fits.json", {"fits": fits}), (source / "fits.json", {"fits": reference}),
                            (here / "split.json", {"set_id": "ws_pusch_20", "episodes": []}),
                            (here / "replay.json", {"samples": {
                                "training": {name: {"file": f"samples/training/{name}.jsonl"} for name in self.SEEN},
                                "validation": {name: {"file": f"samples/validation/{name}.jsonl"} for name in self.SEEN},
                                "held_out": {name: {"file": f"samples/held_out/{name}.jsonl"} for name in every}}})):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
        for name, fit, is_reference in stage.context_models(fits, reference[:2]):
            path = kept / "scores" / (cm.REFERENCE_LABEL if is_reference else fit["conditioning"]) \
                / (f"seed-{fit['seed']}.json" if is_reference else f"{fit['label']}.json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"threshold": {"logit": 0.5001}, "patterns": {
                pattern: {"windows": windows[pattern], "logits": scores(name, pattern, 4)} for pattern in self.SEEN}}))
        opened = []

        def read_samples(path):
            pattern, role = Path(path).stem, Path(path).parent.name
            opened.append((role, pattern))
            return types.SimpleNamespace(pattern=pattern, rows=[
                {"window": window, "label": index % 2, "pair": f"p{index // 2}", "records": 3, "accepted": "ok",
                 "period": index} for index, window in enumerate(windows[pattern])])

        import context_matrix as tool
        model = lambda artifact, device: types.SimpleNamespace(name=artifact, device=device)  # noqa: E731
        causal = types.SimpleNamespace(read_samples=read_samples, Model=model,
                                       open_artifact=lambda directory, sha256: f"gru:{sha256[:1]}")
        cusense = types.SimpleNamespace(Model=model, open_artifact=lambda directory, sha256: f"cnn:{sha256[:1]}")
        evaluator = types.SimpleNamespace(
            score_arm=lambda model, samples: scores(model.name, samples.pattern, len(samples.rows)),
            score_reference=lambda model, samples: scores(model.name, samples.pattern, len(samples.rows)),
            expected_windows=lambda table, role, pattern: [None] * (6 if pattern["held_out"] else 4))
        held = []
        run = types.SimpleNamespace(
            job=here.parent, cell=cell, lists=cp.load_json(RECORDS / cp.LISTS_FILE), unit={"id": "context-20"},
            entries="held_out" if "held_out" in decided else "validation", found={"graded": "held_out" in decided},
            seal=self.seal if "held_out" in decided else None, quick=quick, decided=decided, say=lambda text: None,
            step={"kept": "i14", "reference": "i06"}, kept=lambda name=None: scratch / (name or "i14"),
            left_by=lambda name=None: here.parent, held=lambda identifier, sha256: held.append(identifier))
        return run, lambda: (tool, evaluator, causal, cusense), opened, held

    def test_the_frozen_fits_of_f12_decide_in_their_order_and_a_quick_step_takes_the_first_of_each(self):
        fits = [{"conditioning": "none", "label": "seed-1"}, {"conditioning": "mask_time_state", "label": "seed-1"}]
        reference = [{"seed": 9}, {"seed": 7}]
        self.assertEqual([name for name, _, _ in stage.context_models(fits, reference)],
                         ["none-seed-1", "mask_time_state-seed-1", "reference-seed-7", "reference-seed-9"])
        self.assertEqual([(name, last) for name, _, last in stage.context_models(fits, reference, True)],
                         [("none-seed-1", False), ("reference-seed-7", True)])
        with self.assertRaisesRegex(stage.StageError, "would write one file of scores: none-seed-1"):
            stage.context_models(fits + fits[:1], reference)

    def test_validation_is_decided_under_the_seen_patterns_and_held_out_under_all_eight(self):
        with tempfile.TemporaryDirectory() as scratch:
            run, tools, opened, held = self.context_run(scratch)
            stage.decide_context(run, tools)
            directory = run.job / run.cell / "decide" / "context"
            summary = json.loads((directory / stage.SUMMARY_FILE).read_text())
            self.assertEqual(len(summary["artifacts"]), 5 * (4 + 8))
            self.assertEqual(summary["patterns"], {"validation": list(self.SEEN), "held_out": list(self.SEEN + self.HELD)})
            self.assertEqual(sorted(set(opened)), sorted([("validation", name) for name in self.SEEN]
                                                         + [("held_out", name) for name in self.SEEN + self.HELD]))
            self.assertFalse(any(role == "training" for role, _ in opened))
            self.assertEqual(len(held), 5)
            self.assertEqual((summary["parity"]["compared"], summary["parity"]["beyond"]), (5 * 4, 0))
            self.assertEqual(summary["parity"]["largest_difference"], 0.0)
            self.assertEqual(summary["expected"]["held_out"]["narrow"], {"eligible_windows": 6, "histories": 4})
            self.assertEqual(summary["expected"]["validation"]["full"], {"eligible_windows": 4, "histories": 4})
            arm = json.loads((directory / "mask_time_state-seed-1-low_high-held_out.json").read_text())
            self.assertEqual((arm["arm"], arm["group"], arm["graded"], arm["pattern_held_out"]),
                             ("low_high", "held_out", True, True))
            self.assertEqual((arm["threshold"], arm["threshold_scored"], arm["eligible_windows"]), (0.5, 0.5001, 6))
            self.assertEqual((arm["artifact"]["conditioning"], arm["artifact"]["role"], arm["protocol_seal"]),
                             ("mask_time_state", "arm", self.seal))
            self.assertEqual(arm["decisions"]["windows"], 4)
            self.assertIn("decisions_scored", arm)
            again = json.loads((directory / "mask_time_state-seed-1-again-full-validation.json").read_text())
            self.assertEqual((again["artifact"]["role"], again["graded"], again["pattern_held_out"]), ("spread", False, False))
            row = json.loads((directory / "reference-seed-7-narrow-held_out.json").read_text())
            self.assertEqual((row["threshold"], row["artifact"]["role"], row["artifact"]["conditioning"]),
                             (0.75, "reference", None))
            self.assertNotIn("threshold_scored", row)
            self.assertEqual((row["accepted"], row["records"]), (["ok"] * 4, [3] * 4))
            self.assertFalse(list(directory.glob("*-training.json")))
            self.assertFalse(list(directory.glob("*-low_high-validation.json")))
            self.assertFalse(list(directory.glob("reference-seed-7-o2*")))
            stage.decide_context(run, lambda: self.fail("a decided step opens nothing again"))

    def test_a_rehearsal_decides_on_validation_alone_and_a_quick_step_with_one_fit_of_each(self):
        with tempfile.TemporaryDirectory() as scratch:
            run, tools, opened, _ = self.context_run(scratch, quick=True, decided=("validation",))
            stage.decide_context(run, tools)
            summary = json.loads((run.job / run.cell / "decide" / "context" / stage.SUMMARY_FILE).read_text())
            self.assertEqual(len(summary["artifacts"]), 2 * 4)
            self.assertEqual({line["role"] for line in summary["artifacts"]}, {"validation"})
            self.assertEqual(sorted(set(opened)), sorted(("validation", name) for name in self.SEEN))
            self.assertFalse(any(line["arm"] in self.HELD for line in summary["artifacts"]))

    def test_a_validation_score_that_left_its_kept_one_is_recorded_by_pattern(self):
        moved = {"count": 0}

        def scores(name, pattern, count):
            # The kept files are written first, five fits on four patterns: what is scored behind them lies 0.01 away.
            moved["count"] += 1
            return [0.25 * index + (0.01 if moved["count"] > 20 and pattern == "inner" else 0.0) for index in range(count)]

        with tempfile.TemporaryDirectory() as scratch:
            run, tools, _, _ = self.context_run(scratch, decided=("validation",), scores=scores)
            stage.decide_context(run, tools)
            summary = json.loads((run.job / run.cell / "decide" / "context" / stage.SUMMARY_FILE).read_text())
            beyond = [row for row in summary["parity"]["rows"] if not row["within"]]
            self.assertEqual((summary["parity"]["compared"], len(beyond)), (20, 5))
            self.assertEqual({row["arm"] for row in beyond}, {"inner"})
            self.assertAlmostEqual(summary["parity"]["largest_difference"], 0.01)


class Framework(unittest.TestCase):
    """The unit of the second receiver: which captures it replays, where its samples lie, and how a decider reads them."""

    FILTERS = ["free_energy_filter", "weighted_threshold_filter", "identity_filter"]

    def test_the_second_receiver_replays_the_captures_that_are_decided_on_and_no_training_entry(self):
        captures = [{"name": f"{role}-{index:02d}", "role": role} for role in THREE for index in range(2)]
        names = [item["name"] for item in stage.framework_captures(captures, ("validation", "held_out"), False)]
        self.assertEqual(names, ["validation-00", "validation-01", "held_out-00", "held_out-01"])
        self.assertEqual([item["name"] for item in stage.framework_captures(captures, ("validation",), True)],
                         ["validation-00"])
        self.assertEqual(stage.framework_captures(captures, ("reserve",), False), [])

    def test_a_decider_reads_the_samples_of_the_second_receiver_below_the_unit_and_on_its_arms(self):
        units = Path("/units")
        step = {"below": "framework/identity_filter", "arms": ["o2", "o3"], "label": "identity_filter",
                "tags": {"receiver": "aerial_framework", "channel_filter": "identity_filter"}}
        theirs = types.SimpleNamespace(cell="ota_100mhz", step=step, left_by=lambda name=None: units / "framework-100" / "job")
        mine = types.SimpleNamespace(cell="ota_100mhz", step={}, left_by=lambda name=None: units / "pusch-100" / "job")
        self.assertEqual(stage.place_of(theirs), units / "framework-100/job/ota_100mhz/framework/identity_filter")
        self.assertEqual(stage.place_of(mine), units / "pusch-100/job/ota_100mhz")
        every = ["o0", "o1", "o2", "o3", "o3-deployed"]
        self.assertEqual((stage.arms_of(theirs, every), stage.arms_of(mine, every)), (["o2", "o3"], every))
        self.assertEqual((stage.of_the_kept_job(theirs), stage.of_the_kept_job(mine)), (False, True))

    def test_its_scores_carry_its_name_and_stand_beside_no_kept_score(self):
        with tempfile.TemporaryDirectory() as scratch:
            lists = cp.load_json(RECORDS / cp.LISTS_FILE)
            step = {"label": "identity_filter", "tags": {"receiver": "aerial_framework", "channel_filter": "identity_filter"}}
            run = types.SimpleNamespace(job=Path(scratch) / "job", cell="ota_100mhz", lists=lists, step=step,
                                        unit={"id": "framework-100"}, entries="validation", found={"graded": False},
                                        seal=None, quick=False, decided=("validation",), say=lambda text: None)
            made = stage.Decision(run, "cnn")
            self.assertEqual(made.directory, run.job / "ota_100mhz" / "decide" / "cnn-identity_filter")
            made.add("ws-100-cnn-o2-s1", {"id": "ws-100-cnn-o2-s1", "sha256": "a" * 64}, "o2", "validation", ["w1", "w2"],
                     [0, 1], ["p1", "p1"], [0.2, 3.0], 1.0, "the threshold that the fit froze on this arm",
                     {"windows": ["w1", "w2"], "scores": [9.0, 9.0]})
            made.close()
            summary = json.loads((made.directory / stage.SUMMARY_FILE).read_text())
            self.assertEqual((summary["parity"]["compared"], summary["label"]), (0, "identity_filter"))
            scores = json.loads((run.job / summary["artifacts"][0]["file"]).read_text())
            self.assertEqual((scores["receiver"], scores["channel_filter"]), ("aerial_framework", "identity_filter"))
            self.assertEqual(cp.parity_entry("framework-100", summary)["compared"], 0)

    def test_a_quick_step_decides_nothing_where_the_quick_stage_formed_no_samples(self):
        # The quick stage of the unit replays the default filter alone. The second run of the Spark failed at step 5,
        # the CNN under the second filter, on a file of samples that no quick stage writes.
        lists = cp.load_json(RECORDS / cp.LISTS_FILE)
        steps = next(unit for unit in lists["units"] if unit["id"] == "framework-100")["steps"]
        self.assertEqual((steps[4]["adapter"], steps[4]["below"]), ("cnn", "framework/weighted_threshold_filter"))
        with tempfile.TemporaryDirectory() as scratch:
            units, said = Path(scratch) / "units", []
            (units / "framework-100" / "job" / "ota_100mhz" / "framework" / "free_energy_filter").mkdir(parents=True)
            words = ["--unit", "framework-100", "--step", "5", "--job", str(units / "framework-100" / "job"), "--units",
                     str(units), "--entries", "validation", "--quick"]
            # A quick run reads the open groups under a draft. The case holds behind the freeze of this tree as well:
            # it runs on a tree of the double, which holds the lists of this one under the draft of its protocol.
            root = double.tree(Path(scratch) / "tree", lists=lists)
            self.assertEqual(stage.main(words, say=said.append, root=root), 0)
            self.assertEqual(len(said), 1)
            self.assertIn("a quick stage formed no samples under framework/weighted_threshold_filter", said[0])
            self.assertFalse((units / "framework-100" / "job" / "ota_100mhz" / "decide").exists())

    def tree(self, scratch, quick=False, decided=("validation",)):
        """A PUSCH unit of files alone, and stand-ins for every tool that the stage of the second receiver calls."""
        from ocudu_cuda_isac.evaluation import domain_matrix as dm
        from ocudu_cuda_isac.evaluation import stage_controls as sc
        scratch, cell = Path(scratch), "ota_100mhz"
        source = scratch / "units" / "pusch-100" / "job"
        plan = {"mode": "probe" if quick else "matrix", "cells": {cell: {"specs": {"cusense_like": {}, "delay_doppler": {}}}}}
        plan["sha256"] = dm.sha256_of(plan)
        captures = [{"name": f"{role}-{index:02d}", "role": role, "episodes": [f"{role}{index}"], "opportunities": 1200}
                    for role in THREE for index in range(2)]
        for path, value in ((source / stage.JOB_FILE, {"plan": plan}),
                            (source / cell / "replay.json", {"captures": captures, "set": {"set_id": "ws_pusch_100"}}),
                            (source / cell / "split.json", {"set_id": "ws_pusch_100"})):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
        for arm in ("o0", "o1", "o2", "o3"):
            (source / cell / "specs").mkdir(exist_ok=True)
            (source / cell / "specs" / f"delay_doppler-{arm}.json").write_text("{}")
        calls = []

        def replay_capture(plan_, held, stimulus_id, where, filters, limit):
            calls.append((Path(where).name, tuple(filters), limit))
            for chosen in filters:
                (Path(where) / "replay" / chosen / "est").mkdir(parents=True)
                (Path(where) / "import" / chosen).mkdir(parents=True)
            (Path(where) / "stimulus" / "grids").mkdir(parents=True)
            records = [None] * (limit or 1200)
            return {chosen: {"o2": types.SimpleNamespace(records=records), "o3": types.SimpleNamespace(records=records)}
                    for chosen in filters}, [{"id": f"{chosen}-o2", "within": True} for chosen in filters], None, None

        def capture_windows(context, archives, specs, table, role, keys, tolerance, directory, arms=None):
            Path(directory).mkdir(parents=True)
            for arm in arms:
                (Path(directory) / f"cusense_like-{arm}.jsonl").write_text(json.dumps({"window": f"{role}/{arm}"}) + "\n")
            return {"windows": {"w1": {}, "w2": {}}, "same_windows": True, "control": {}, "accounts": {}}

        def merge_parts(directories, chain, arm):
            rows = [json.loads(line) for directory in directories
                    for line in (Path(directory) / f"{chain}-{arm}.jsonl").read_text().splitlines()]
            return rows, "means", "counts"

        def write_rows(path, rows, *unused):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows))
            return Path(path)

        tools = (
            types.SimpleNamespace(STUDY=RECORDS / "framework/framework.json", shown=str, digest=lambda path: "0" * 64,
                                  resolve=lambda study: {"study": {"cell": cell, "filters": list(self.FILTERS),
                                                                   "default_filter": self.FILTERS[0],
                                                                   "labels": ["functional"]}},
                                  replay_capture=replay_capture),
            types.SimpleNamespace(STUDY="experiments/infocom_ws/matrix/controls.json", shown=str, digest=lambda path: "1" * 64,
                                  plan_of=lambda *unused: {"cells": {cell: {"specs": {tag: {} for tag in sc.ENTRIES}}}}),
            types.SimpleNamespace(load=lambda name: {"pusch": {"dmrs": {"symbols": [2, 11]}}}),
            types.SimpleNamespace(Replay=lambda channel, plan_: types.SimpleNamespace(close=lambda: None),
                                  capture_windows=capture_windows, merge_parts=merge_parts),
            types.SimpleNamespace(Capture=lambda *paths: types.SimpleNamespace(channel={}, plan={})),
            types.SimpleNamespace(PLAN="plan.json", CHANNEL_PLAN="channel-plan.json", keys_of=lambda channel: ["key"]),
            types.SimpleNamespace(ARMS=("o0", "o1", "o2", "o3"), new_state=dict, fidelity_record=lambda state: {"sums": 1},
                                  scan_capture=lambda context, archives, keys, role, *unused: {
                                      "rows": {tag: {arm: [{"window": f"{role}/{tag}/{arm}"}] if tag != "p8" else []
                                                     for arm in ("o0", "o1", "o2", "o3")} for tag in sc.ENTRIES}}),
            types.SimpleNamespace(write_samples=write_rows, sample_files=lambda path: (Path(path),)),
            types.SimpleNamespace(write_samples=write_rows, read_samples=lambda path: [
                json.loads(line) for line in Path(path).read_text().splitlines()]))
        protocol = {"protocol": "W", "version": 1, "resampling": {"seed": 1, "count": 2}}
        run = types.SimpleNamespace(cell=cell, units=scratch / "units", job=scratch / "units" / "framework-100" / "job",
                                    step={"source_of": "pusch-100", "filters": list(self.FILTERS)}, protocol=protocol,
                                    quick=quick, decided=decided, unit={"id": "framework-100"}, say=lambda text: None,
                                    facts=lambda: {"unit": "framework-100", "groups": list(decided), "quick": quick})
        return run, (lambda: tools), calls

    def test_the_stage_replays_each_capture_under_each_filter_and_leaves_the_samples_of_both_chains(self):
        with tempfile.TemporaryDirectory() as scratch:
            run, tools, calls = self.tree(scratch, decided=("validation", "held_out"))
            stage.adapt_framework_replay(run, tools)
            out = run.job / run.cell
            record = json.loads((out / stage.FRAMEWORK_RECORD).read_text())
            self.assertEqual([name for name, _, _ in calls], ["validation-00", "validation-01", "held_out-00", "held_out-01"])
            self.assertTrue(all(filters == tuple(self.FILTERS) and limit == 0 for _, filters, limit in calls))
            self.assertEqual((record["filters"], record["arms"], record["groups"]),
                             (self.FILTERS, ["o2", "o3"], ["validation", "held_out"]))
            for chosen in self.FILTERS:
                base = out / "framework" / chosen / "samples"
                for arm in ("o2", "o3"):
                    for role in ("validation", "held_out"):
                        rows = (base / "cusense_like" / arm / f"{role}.jsonl").read_text().splitlines()
                        self.assertEqual(len(rows), 2, (chosen, arm, role))
                        first = base / "delay_doppler" / "p1" / arm / f"{role}.jsonl"
                        self.assertEqual(len(first.read_text().splitlines()), 2)
                        self.assertFalse((base / "delay_doppler" / "p8" / arm / f"{role}.jsonl").exists())
                self.assertFalse((base / "cusense_like" / "o0").exists())
                self.assertEqual(record["samples"][chosen]["delay_doppler"]["p8"]["o2"]["validation"]["windows"], 0)
                self.assertFalse((out / "records" / "validation-00" / "replay" / chosen / "est").exists())
                self.assertTrue((out / "records" / "validation-00" / "import" / chosen).is_dir())
            self.assertFalse((out / "records" / "training-00").exists())
            self.assertFalse((out / "parts").exists())
            self.assertEqual(json.loads((run.job / stage.JOB_FILE).read_text())["plan"]["source"]["unit"], "pusch-100")
            stage.adapt_framework_replay(run, tools)
            self.assertEqual(len(calls), 4)

    def test_a_stage_that_was_stopped_goes_on_behind_its_last_whole_capture_and_a_quick_one_is_small(self):
        with tempfile.TemporaryDirectory() as scratch:
            run, tools, calls = self.tree(scratch)
            real = tools()[0].replay_capture

            def stopped(plan_, held, stimulus_id, where, filters, limit):
                if Path(where).name == "validation-01":
                    raise RuntimeError("the container was stopped")
                return real(plan_, held, stimulus_id, where, filters, limit)
            tools()[0].replay_capture = stopped
            with self.assertRaisesRegex(RuntimeError, "the container was stopped"):
                stage.adapt_framework_replay(run, tools)
            out = run.job / run.cell
            self.assertTrue((out / "records" / "validation-00" / "capture.json").is_file())
            self.assertFalse((out / stage.FRAMEWORK_RECORD).exists())
            tools()[0].replay_capture = real
            stage.adapt_framework_replay(run, tools)
            self.assertEqual([name for name, _, _ in calls], ["validation-00", "validation-01"])
            self.assertTrue((out / stage.FRAMEWORK_RECORD).is_file())
        with tempfile.TemporaryDirectory() as scratch:
            run, tools, calls = self.tree(scratch, quick=True)
            stage.adapt_framework_replay(run, tools)
            self.assertEqual(calls, [("validation-00", (self.FILTERS[0],), stage.QUICK_OPPORTUNITIES)])
            run.cell = "demo_20mhz"
            with self.assertRaisesRegex(stage.StageError, "declared at ota_100mhz"):
                stage.adapt_framework_replay(run, tools)


class Baseline(unittest.TestCase):
    """The unit of the released SRS chain: the frozen values of the kept jobs, with nothing searched, for each group."""

    CELL = "ota_100mhz"
    dropped = 0     # the occasions of a group of which the device path of the stand-in produced no estimate
    unestimated = 0     # the occasions of a part of the SRS unit of which its record names no estimate of the device

    @staticmethod
    def hashed(record):
        return dict(record, sha256=cp.sha256_of(record))

    def tree(self, scratch, quick=False, decided=("validation",), met=True, state="decided"):
        scratch, cell = Path(scratch), self.CELL
        kept, swept = scratch / "kept" / "i08", scratch / "kept" / "i085"
        counts = {"target_present": {"detected": 3, "eligible": 4}, "target_absent": {"alerts": 1, "eligible": 4}}
        point = self.hashed({"state": state, "reason": None if state == "decided" else "the rule is not met",
                             "search": {"pfa": "1e-3", "steps": [{"pfa": "1e-4"}]}})
        entry = self.hashed({"state": "decided", "pfa": {"entry": "2e-3", "common": "4e-3"},
                             "operating_points": {"entry": {"met": True}, "common": {"met": met}}})
        head = {"id": "ws-100-dd-srs-i32-abc", "window": "i32", "directory": "chain/fits/i32/head", "occasions": 32,
                "artifact_sha256": "a" * 64, "trained_on": "o1_grid", "threshold": {"logit": 0.5},
                "scores": {"file": "chain/scores/i32.json"}}
        other = dict(head, id="ws-100-dd-srs-i8-def", window="i8", directory="chain/fits/i8/head", occasions=8,
                     thresholds={"entry": {"logit": 0.25}, "common": {"logit": 1.5}}, kept=False,
                     scores={"file": "chain/scores/i8.json"})
        other.pop("threshold")
        kept_scores = {"windows": ["validation/w0", "validation/w1"], "logits": [0.0, 1.0]}
        files = {
            kept / cell / "at_point.json": point,
            kept / cell / "detect.json": {
                "arms": {"at_point": {"detection": counts}}, "points": {"shipped_file": {"detection": counts}},
                "controls": {"ta_none": {"operating_point": {"met": True, "pfa": "5e-3"}, "detection": dict(counts, more=2)},
                             "ta_window_median": {"operating_point": {"met": False, "pfa": None}}}},
            kept / cell / "chain.json": {"heads": [head]},
            kept / cell / "chain/scores/i32.json": kept_scores,
            swept / cell / "point.json": {"entries": {"i8": {"state": "decided", "reason": None,
                                                             "record": {"sha256": entry["sha256"]}},
                                                      "i4": {"state": "blocked", "reason": "the SDK formed no interval",
                                                             "record": {"sha256": "c" * 64}}}},
            swept / cell / "detect.json": {"entries": {"i8": {"targets": {"entry": {"detection": counts}}}}},
            swept / cell / "entries/i8/at_point.json": entry,
            swept / cell / "chain.json": {"heads": [other, dict(head, kept=True)]},
            swept / cell / "chain/scores/i8.json": kept_scores,
            scratch / "units" / "srs-100" / "job" / "job.json": {"plan": {"executing_backend": "cuda"}},
            scratch / "units" / "srs-100" / "job" / cell / "replay.json": {"parts": [
                {"name": f"{role}-{index:03d}", "role": role, "occasions": 1536,
                 "tool_status": 1 if self.unestimated and not index else 0,
                 "backends": {"cuda": {"estimated": 1536 - (0 if index else self.unestimated),
                                       "dropped": 0 if index else self.unestimated},
                              "host": {"estimated": 1536, "dropped": 0}}}
                for role in ("training", "validation", "held_out") for index in (0, 1)]}}
        for path, value in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
        calls = []

        class Cell:
            def __init__(self, plan, study, name, job, source, say):
                self.plan, self.name, self.directory, self.say = plan, name, Path(job) / name, say
                self.item, self.resource, self.region = plan["cells"][name], {"carrier": {"carrier_hz": 3.5e9}}, {}
                self.sdk, self.source_dir = "sdk", Path(source)

            def record(self, stage):
                return self.directory / f"{stage}.json"

            def rows(self, group):
                return [{"group": group}]

            def source(self):
                return "source"

            def exported(self, case):
                return {"members": [case]}, [0]

            def close(self):
                calls.append(("close", self.plan["group"]))

        def stage_of(name):
            def runner(cell):
                calls.append((name, cell.plan["group"], cell.source_dir.parent.name))
                cell.record(name).write_text(json.dumps({
                    "state": "decided", "reason": None, "detection": counts, "interval": {"occasions": 256},
                    "time_of_arrival": {"source": "pin", "backend": "cuda", "from_the_other_backend": {
                        "backend": "host", "occasions": self.dropped, "of": 4096, "first": ["rz-1.0000"]}}}))
            return runner

        def both_cases(cell, group, name, pfa, extra=()):
            calls.append((name, cell.plan["group"], pfa) + ((tuple(extra),) if extra else ()))
            return {"pfa": pfa, "detection": counts if cell.plan["group"] == "validation" else dict(counts, more=1)}

        def decided_at(runs, entry, record, name):
            calls.append((entry["tag"], runs.cell.plan["group"], name, record["pfa"][name], str(runs.capture("negatives"))))
            return [{"alert": True}], ["--pfa", record["pfa"][name]], {
                case: {"status": 0, "seconds": 1.0, "log": "sdk.log", "results": None} for case in ("negatives", "positives")}

        def write_lines(path, lines):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text("".join(json.dumps(line) + "\n" for line in lines))
            return Path(path)

        def windows(source, rows, specs, resource, name, stage_):
            group = rows[0]["group"]
            made = {tag: [{"window": f"{group}/w{index}", "label": index, "pair": "p", "tag": tag} for index in range(2)]
                    for tag in specs}
            return made, {tag: {"windows": 2} for tag in specs}, {}

        plan = {"mode": "probe" if quick else "job", "take": None, "sdk": {"commit": "abc"},
                "cells": {cell: {"set": "ws_srs_100", "specs": {"o1_grid": {"i32": {}, "w8": {}}}}}}
        sweep_plan = {"cells": {cell: {"member": {"occasions": 32}, "entries": {
            "i4": {"tag": "i4", "occasions": 4, "kept": False, "spec": {}},
            "i8": {"tag": "i8", "occasions": 8, "kept": False, "spec": {}},
            "i32": {"tag": "i32", "occasions": 32, "kept": True, "spec": {}}}}}}
        records = {"point": "at_point.json", "detect": "detect.json", "chain": "chain.json"}
        tools = (
            types.SimpleNamespace(resolve=lambda path, probe: (dict(plan), {
                "sdk": {"environment": "isac-sdk"}, "points": {"shipped_file": "the shipped file at the interval"},
                "controls": [{"id": "ta_none", "flags": ["--ta-mode", "none"], "what": "no timing correction"},
                             {"id": "ta_window_median", "flags": ["--ta-mode", "window_median"], "what": "the median"}]}, {}),
                                  Sdk=lambda study: types.SimpleNamespace(python=Path(__file__)), JOB_SCHEMA="ws-baseline-job/v1",
                                  ensure_verified=lambda study, job, say: calls.append(("verify",)), RECORDS=records,
                                  RUNNERS={name: stage_of(name) for name in ("export", "trace", "shipped")}, Cell=Cell,
                                  both_cases=both_cases, __name__="run_srs_baseline"),
            types.SimpleNamespace(resolve=lambda path, source, probe: (sweep_plan, {}, {}, source, True),
                                  RECORDS={"point": "point.json", "detect": "detect.json", "chain": "chain.json"},
                                  ENTRY_FILE="at_point.json", decided_at=decided_at, write_lines=write_lines,
                                  condition_counts=lambda runs, decisions: {"10": [1, 1, 0, 1]}),
            types.SimpleNamespace(windows=windows),
            types.SimpleNamespace(sha256_of=cp.sha256_of, STAGE="o1_grid", CHAIN_PROJECT="delay_doppler"),
            types.SimpleNamespace(TARGETS=("entry", "common"), counts_of=lambda decisions: counts),
            types.SimpleNamespace(write_samples=write_lines, open_artifact=lambda directory, sha256: "head",
                                  read_samples=lambda path: [json.loads(line) for line in Path(path).read_text().splitlines()]),
            types.SimpleNamespace(score_dd=lambda head, samples: [float(row["label"]) for row in samples]))
        lists = cp.load_json(RECORDS / cp.LISTS_FILE)
        run = types.SimpleNamespace(
            cell=cell, units=scratch / "units", job=scratch / "units" / "baseline-100" / "job", quick=quick, lists=lists,
            step={"source_of": "srs-100", "kept": "i08", "sweep": "i085", "samples_of": "baseline-100"}, decided=decided,
            entries="validation", unit={"id": "baseline-100"}, say=lambda text: None, seal=None, found={"graded": False},
            roles=("training",) + tuple(decided), kept=lambda name=None: swept if name == "i085" else kept,
            held=lambda identifier, sha256: sha256, left_by=lambda name=None: scratch / "units" / "baseline-100" / "job",
            facts=lambda: {"unit": "baseline-100", "groups": list(decided), "quick": quick})
        return run, (lambda: tools), calls

    def test_each_group_runs_the_stages_of_i08_and_the_frozen_values_and_nothing_is_searched(self):
        with tempfile.TemporaryDirectory() as scratch:
            import unittest.mock as mock
            run, tools, calls = self.tree(scratch, decided=("validation", "held_out"), met=False)
            with mock.patch.object(stage, "ROOT", Path(scratch)):
                stage.adapt_baseline(run, tools)
            self.assertEqual([call for call in calls if call[0] != "close"], [
                ("verify",),
                ("export", "validation", "srs-100"), ("trace", "validation", "srs-100"), ("shipped", "validation", "srs-100"),
                ("at_point", "validation", "1e-3"), ("shipped_file", "validation", "1e-4"),
                ("ta_none", "validation", "5e-3", ("--ta-mode", "none")),
                ("i8", "validation", "entry", "2e-3", str(run.job / "validation" / self.CELL / "trace/negatives/srs_iq.trace")),
                ("export", "held_out", "srs-100"), ("trace", "held_out", "srs-100"), ("shipped", "held_out", "srs-100"),
                ("at_point", "held_out", "1e-3"), ("shipped_file", "held_out", "1e-4"),
                ("ta_none", "held_out", "5e-3", ("--ta-mode", "none")),
                ("i8", "held_out", "entry", "2e-3", str(run.job / "held_out" / self.CELL / "trace/negatives/srs_iq.trace"))])
            first = json.loads((run.job / "validation" / self.CELL / stage.BASELINE_RECORD).read_text())
            second = json.loads((run.job / "held_out" / self.CELL / stage.BASELINE_RECORD).read_text())
            self.assertEqual((first["searched"], first["group"], second["group"]), (False, "validation", "held_out"))
            self.assertTrue(first["arms"]["at_point"]["kept_counts"]["same"])
            self.assertIsNone(second["arms"]["at_point"]["kept_counts"])
            self.assertEqual(first["intervals"]["i4"]["state"], "blocked")
            self.assertEqual(first["intervals"]["i4"]["reason"], "the SDK formed no interval")
            self.assertIsNone(first["intervals"]["i8"]["targets"]["common"])
            self.assertTrue(first["intervals"]["i8"]["targets"]["entry"]["kept_counts"]["same"])
            self.assertEqual(sorted(first["chain"]), ["i32", "i4", "i8", "w8"])
            self.assertEqual(first["counts_that_differ_from_the_kept_job"], ["ta_none"])
            self.assertTrue(first["points"]["shipped_file"]["kept_counts"]["same"])
            self.assertEqual((first["controls"]["ta_none"]["state"], first["controls"]["ta_none"]["arm_of_a_pair"],
                              first["controls"]["ta_none"]["added_flags"]), ("decided", False, ["--ta-mode", "none"]))
            self.assertEqual(first["controls"]["ta_window_median"]["state"], "blocked")
            self.assertIsNone(second["controls"]["ta_none"]["kept_counts"])
            self.assertEqual(first["intervals"]["i8"]["targets"]["entry"]["by_condition"], {"10": [1, 1, 0, 1]})
            rows = (run.job / "held_out" / self.CELL / "chain/samples/i8/held_out.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 2)
            before = len(calls)
            with mock.patch.object(stage, "ROOT", Path(scratch)):
                stage.adapt_baseline(run, tools)
            self.assertEqual([call for call in calls[before:] if call[0] != "close"], [("verify",)])

    def test_a_record_that_lost_its_hash_stops_the_step_and_a_blocked_arm_stays_blocked(self):
        with tempfile.TemporaryDirectory() as scratch:
            import unittest.mock as mock
            run, tools, calls = self.tree(scratch, state="blocked")
            with mock.patch.object(stage, "ROOT", Path(scratch)):
                stage.adapt_baseline(run, tools)
            record = json.loads((run.job / "validation" / self.CELL / stage.BASELINE_RECORD).read_text())
            self.assertEqual((record["arms"]["at_point"]["state"], record["arms"]["at_point"]["reason"]),
                             ("blocked", "the rule is not met"))
            self.assertNotIn(("at_point", "validation", "1e-3"), calls)
            self.assertIn(("shipped_file", "validation", "1e-4"), calls)
        with tempfile.TemporaryDirectory() as scratch:
            run, tools, calls = self.tree(scratch)
            path = Path(scratch) / "kept" / "i08" / self.CELL / "at_point.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text()), search={"pfa": "9e-1"})))
            with self.assertRaisesRegex(stage.StageError, "does not have the hash it names"):
                stage.adapt_baseline(run, tools)

    def test_the_frozen_heads_decide_at_the_thresholds_of_their_kept_jobs_a_head_of_the_sweep_at_both(self):
        with tempfile.TemporaryDirectory() as scratch:
            import unittest.mock as mock
            run, tools, calls = self.tree(scratch, decided=("validation", "held_out"))
            with mock.patch.object(stage, "ROOT", Path(scratch)):
                stage.adapt_baseline(run, tools)
                stage.decide_linear_srs(run, tools)
            summary = json.loads((run.job / self.CELL / "decide" / "linear_srs" / stage.SUMMARY_FILE).read_text())
            rows = [(Path(line["file"]).name, line["threshold"], line["detected"]) for line in summary["artifacts"]]
            self.assertEqual(rows, [
                ("i32-entry-o2-validation.json", 0.5, 1), ("i32-entry-o2-held_out.json", 0.5, 1),
                ("i8-entry-o2-validation.json", 0.25, 1), ("i8-common-o2-validation.json", 1.5, 0),
                ("i8-entry-o2-held_out.json", 0.25, 1), ("i8-common-o2-held_out.json", 1.5, 0)])
            self.assertEqual((summary["parity"]["compared"], summary["parity"]["beyond"]), (2, 0))
            scores = json.loads((run.job / summary["artifacts"][3]["file"]).read_text())
            self.assertEqual((scores["window"], scores["target"], scores["occasions"]), ("i8", "common", 8))

    def test_an_occasion_that_the_device_dropped_is_filled_counted_and_bounded_by_a_share_of_its_group(self):
        # The second rehearsal of the Spark stopped at the export of baseline-100: the forced device path had produced
        # no estimate of an occasion of the SRS unit, where the kept job of I-07 had dropped none.
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as scratch:
            self.dropped = 3
            said = []
            run, tools, calls = self.tree(scratch)
            run.say = said.append
            with mock.patch.object(stage, "ROOT", Path(scratch)):
                stage.adapt_baseline(run, tools)
            self.assertTrue(tools()[0].TOA_FALLBACK)
            record = json.loads((run.job / "validation" / self.CELL / stage.BASELINE_RECORD).read_text())
            self.assertEqual(record["time_of_arrival"]["from_the_other_backend"]["occasions"], 3)
            self.assertTrue(any("produced no estimate of 3 of 4096 occasions" in text and "backend host" in text
                                for text in said))
        with tempfile.TemporaryDirectory() as scratch:
            self.dropped = 41            # one more than a hundredth of 4,096
            run, tools, calls = self.tree(scratch)
            with mock.patch.object(stage, "ROOT", Path(scratch)):
                with self.assertRaisesRegex(stage.StageError, "41 of 4096 occasions .* more than the share 0.01"):
                    stage.adapt_baseline(run, tools)
            self.assertNotIn(("trace", "validation", "srs-100"), calls)
            self.assertFalse((run.job / "validation" / self.CELL / stage.BASELINE_RECORD).exists())

    def test_an_srs_record_beyond_the_share_exports_nothing_and_names_the_command_that_replays_it(self):
        # The first rehearsal of the Spark: the device estimated nothing in two of six validation parts of srs-100.
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as scratch:
            self.unestimated = 1536
            run, tools, calls = self.tree(scratch)
            self.assertEqual(stage.without_estimate(run.units / "srs-100" / "job", self.CELL, "validation"),
                             ("cuda", 1536, 3072, ["validation-000"]))
            with mock.patch.object(stage, "ROOT", Path(scratch)):
                with self.assertRaisesRegex(stage.StageError, "holds no estimate of the backend cuda for 1536 of 3072 "
                                                              "occasions of this group, in the part.s. validation-000: "
                                                              "more than the share 0.01 .* run --entries validation "
                                                              "--again srs-100"):
                    stage.adapt_baseline(run, tools)
            self.assertFalse([call for call in calls if call[0] in ("export", "trace", "shipped")])
            self.assertFalse((run.job / "validation" / self.CELL / "export.json").exists())
        with tempfile.TemporaryDirectory() as scratch:
            self.unestimated = 30            # below a hundredth of the 3,072 occasions of the group: it is exported
            run, tools, calls = self.tree(scratch)
            with mock.patch.object(stage, "ROOT", Path(scratch)):
                stage.adapt_baseline(run, tools)
            self.assertIn(("export", "validation", "srs-100"), calls)

    def test_an_export_that_an_earlier_start_filled_beyond_the_share_is_set_aside_and_formed_again(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as scratch:
            self.dropped = 41
            run, tools, calls = self.tree(scratch)
            with mock.patch.object(stage, "ROOT", Path(scratch)):
                with self.assertRaisesRegex(stage.StageError, "41 of 4096 occasions"):
                    stage.adapt_baseline(run, tools)
                where = run.job / "validation" / self.CELL
                self.assertTrue((where / "export.json").is_file())
                # The SRS unit was replayed again in between: the stand-in of the export now fills nothing.
                self.dropped, said = 0, []
                run.say = said.append
                stage.adapt_baseline(run, tools)
            self.assertEqual([call[:2] for call in calls if call[0] == "export"], [("export", "validation")] * 2)
            kept = json.loads((where / "export.json.replaced-1").read_text())
            self.assertEqual(kept["time_of_arrival"]["from_the_other_backend"]["occasions"], 41)
            record = json.loads((where / stage.BASELINE_RECORD).read_text())
            self.assertEqual(record["time_of_arrival"]["from_the_other_backend"]["occasions"], 0)
            self.assertTrue(any("set aside as export.json.replaced-1" in text for text in said))

    def test_a_failed_run_of_the_sdk_is_made_again_in_a_unit_and_read_as_before_in_the_job_of_i08(self):
        # Rule 33 of the testing page: the error of a device is no answer of the SDK. The job of I-08.5 holds it, and a
        # unit of the campaign now holds it for the runs that the tool of I-08 makes.
        import unittest.mock as mock
        import run_srs_baseline as tool
        with tempfile.TemporaryDirectory() as scratch:
            launched = []

            def launch(command, log, timeout, env=None, cwd=None):
                launched.append([str(word) for word in command])
                Path(log).write_text("the double of the SDK\n")
                if len(launched) == 1:
                    return 1, "For more detailed error information, run with CUDA_LOG_FILE=stderr"
                (Path(cwd) / "out").mkdir()
                (Path(cwd) / "out" / tool.RESULTS).write_text("{}")
                return 0, "the double decided"

            cell = types.SimpleNamespace(
                directory=Path(scratch), name=self.CELL, say=lambda text: None, study={"run": {"device": "cuda"}},
                sdk=types.SimpleNamespace(command="sdk", study={"detect": "detect", "timeout_s": 60}))
            self.assertFalse(tool.RUN_AGAIN)
            with mock.patch.object(tool, "launch", launch), mock.patch.object(tool, "common_arguments", lambda *unused: []), \
                    mock.patch.object(tool, "sdk_env", lambda: {}):
                first = tool.run_sdk(cell, "at_point", "positives-1e-3", "positives", ["--pfa", "1e-3"])
                self.assertEqual((first["status"], first["results"]), (1, None))
                self.assertEqual(tool.run_sdk(cell, "at_point", "positives-1e-3", "positives", ["--pfa", "1e-3"]), first)
                self.assertEqual(len(launched), 1)
                with mock.patch.object(tool, "RUN_AGAIN", True):
                    again = tool.run_sdk(cell, "at_point", "positives-1e-3", "positives", ["--pfa", "1e-3"])
                    self.assertEqual((again["status"], bool(again["results"]), len(launched)), (0, True, 2))
                    where = Path(scratch) / "runs" / "at_point"
                    self.assertEqual(json.loads((where / "positives-1e-3.interrupted-1" / "run.json").read_text()), first)
                    # A run that decided is read, and a run as shipped is read whatever it answered.
                    self.assertEqual(tool.run_sdk(cell, "at_point", "positives-1e-3", "positives", ["--pfa", "1e-3"]), again)
                    launched.clear()
                    shipped = tool.run_sdk(cell, "as_shipped", "negatives", "negatives", [])
                    self.assertEqual(shipped["status"], 1)
                    self.assertEqual(tool.run_sdk(cell, "as_shipped", "negatives", "negatives", []), shipped)
                    self.assertEqual(len(launched), 1)

    def test_the_units_are_built_and_realize_f4_and_the_srs_cell_of_f3(self):
        lists = cp.load_json(RECORDS / cp.LISTS_FILE)
        cells = [json.loads(line) for line in (RECORDS / ws.CELLS_FILE).read_text().splitlines()]
        found = cp.coverage(lists, cells)
        for short in ("20", "100"):
            unit = next(item for item in lists["units"] if item["id"] == f"baseline-{short}")
            self.assertEqual((unit["built"], unit["needs"], [step["adapter"] for step in unit["steps"]]),
                             (True, [f"srs-{short}"], ["baseline", "linear_srs"]))
            mine = sorted(name for name, item in found.items() if item["unit"] == unit["id"])
            self.assertEqual(len(mine), 10)
            self.assertIn(f"f3-{short}-srs", mine)
            self.assertIn(f"f4-{short}-sdk-as_shipped", mine)


@unittest.skipIf(np is None, NEEDS)
class Arrival(unittest.TestCase):
    """The export of I-08 on a replay whose device path dropped an estimate: refused as it was, or filled and counted."""

    def export(self, scratch, dropped, fallback, host=True):
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator
        from ocudu_cuda_isac.episodes import stage_views as views

        resource = {"cell": "demo_20mhz", "antennas": 2, "carrier": {"subcarriers": 24, "slots_per_frame": 20},
                    "srs": {"first_subcarrier": 0, "comb_size": 2, "pilots": 12, "period_slots": 10}}
        study = {"interval": {"occasions": 2},
                 "trace": {"time_of_arrival": "pin", "gap_intervals": 1, "rms": 1.0, "first_ns": 0, "imsi": "1", "rnti": 1,
                           "round_trip_records": 2}}
        reference = np.ones(12, dtype="<c8")
        random = np.random.default_rng(7)
        grids = (random.standard_normal((4, 2, 1, 24)) + 1j * random.standard_normal((4, 2, 1, 24))).astype("<c8")
        comb = evaluator.comb_of(resource)
        squares = [views.least_squares(grid[:, :, comb], reference.reshape(1, 12)[None, :, :])[0] for grid in grids]

        def estimate(seconds, produced=True):
            return {"produced": True, "time_alignment_s": seconds, "rsrp_db": -3.0, "noise_variance": 0.1} if produced \
                else {"produced": False}
        lines = [{"estimates": {"cuda": estimate(1e-9 * (number + 1), number not in dropped),
                                "host": estimate(1e-9 * (number + 1) + 5e-10, host)}} for number in range(4)]
        part = types.SimpleNamespace(o1=grids, o2=squares, lines=lines, directory=Path("validation-00"))
        at = {("ra", 0): 0, ("ra", 1): 1, ("rb", 0): 2, ("rb", 1): 3}
        source = types.SimpleNamespace(
            reference=lambda: reference, verified={},
            occasions=lambda row, case: [(index, part, at[(row["realizations"][case], index)],
                                          {"sfn": 0, "slot": 10 * index, "opportunity_id": f"rz-{case}.{index:04d}"})
                                         for index in range(2)])
        rows = [{"episode_id": "rz", "opportunities": 2, "realizations": {"a": "ra", "b": "rb"}, "group": "validation",
                 "trajectory": "t1", "condition": {"index": 0}}]
        record = evaluator.export(source, rows, Path(scratch) / "export", study, resource, "cuda", {"set": "ws_srs_20"},
                                  fallback)
        occasions = [json.loads(line) for line in
                     (Path(scratch) / "export" / "positives" / evaluator.OCCASIONS_FILE).read_text().splitlines()]
        return record, occasions

    def test_without_a_fallback_a_dropped_occasion_is_refused_as_the_job_of_i08_refuses_it(self):
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaisesRegex(evaluator.ExportError, "the backend cuda produced no estimate of the occasion "
                                                               "rz-b.0000: its record would hold no time of arrival"):
                self.export(scratch, {2}, None)
        with tempfile.TemporaryDirectory() as scratch:
            record, _ = self.export(scratch, set(), None)
            self.assertIsNone(record["time_of_arrival"]["from_the_other_backend"])

    def test_with_the_other_backend_the_occasion_takes_its_time_of_arrival_and_is_counted_and_named(self):
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator
        with tempfile.TemporaryDirectory() as scratch:
            record, occasions = self.export(scratch, {2}, "host")
            filled = record["time_of_arrival"]["from_the_other_backend"]
            self.assertEqual((filled["backend"], filled["occasions"], filled["of"], filled["first"]),
                             ("host", 1, 4, ["rz-b.0000"]))
            # The record of the dropped occasion holds the time of the other backend, and its neighbour that of its own.
            self.assertAlmostEqual(occasions[0]["toa_s"], 3e-9 + 5e-10)
            self.assertAlmostEqual(occasions[1]["toa_s"], 4e-9)
            self.assertEqual(record["time_of_arrival"]["backend"], "cuda")
        with tempfile.TemporaryDirectory() as scratch:
            record, _ = self.export(scratch, set(), "host")
            self.assertEqual(record["time_of_arrival"]["from_the_other_backend"]["occasions"], 0)
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaisesRegex(evaluator.ExportError, "and neither did the backend host"):
                self.export(scratch, {2}, "host", host=False)


class Runtime(unittest.TestCase):
    """The runtime pair of F5: both runtimes on every capture that is decided on, and what a runtime that fails leaves."""

    def tree(self, scratch, quick=False, decided=("validation",), failing=()):
        scratch, cell = Path(scratch), "ota_100mhz"
        source, kept = scratch / "units" / "pusch-100" / "job", scratch / "kept"
        captures = [{"name": f"{role}-{index:02d}", "role": role} for role in THREE for index in range(2)]
        for path, value in ((source / stage.JOB_FILE, {"plan": {"cells": {cell: {"slot_us": 500}}}}),
                            (source / cell / "replay.json", {"captures": captures}),
                            (kept / cell / stage.KEPT_EXPORT, {
                                "artifact": {"id": "ws-100-cnn-o3-deployed-s1", "sha256": "a" * 64, "directory": "fit/d"},
                                "engine": {"sha256": "b" * 64, "directory": "export/engine/engine"}})):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
        calls = []

        def live(command, feed, ready, log, feed_log, timeout_ms, env=None):
            runtime = Path(log).stem
            calls.append((Path(log).parent.name, runtime, [str(word) for word in command], [str(word) for word in feed]))
            if (Path(log).parent.name, runtime) in failing:
                return 1, 0
            Path(feed_log).write_text('sense_feed: attached\n{"published": 9, "dropped": 0}\n')
            return 0, 0

        def latency(output, rows, clock_map):
            median = 100.0 if rows is None else 2000.0
            return {"runtime": "native" if rows is None else "python", "cusense_boundary": {"p50_us": median,
                                                                                         "p99_us": 2 * median},
                    "post_window": {"p50_us": median, "p99_us": 2 * median},
                    "end_to_end": {"p50_us": median, "p99_us": 2 * median}}

        def speedup(native, reference):
            first, second = native["cusense_boundary"]["p50_us"], reference["cusense_boundary"]["p50_us"]
            return {"cusense_boundary": {"p50_us": {"native": first, "reference": second,
                                                    "reference_over_native": second / first}}}

        tools = (
            types.SimpleNamespace(verified_receipt=lambda path: {
                "tensorrt": True, "executables": {name: {"path": f"/core/{name}"} for name in ("sense_host", "sense_feed")}}),
            types.SimpleNamespace(latency=latency, speedup=speedup, DEFINITIONS={"cusense_boundary": "..."},
                                  SenseCoreError=ValueError),
            types.SimpleNamespace(open_artifact=lambda directory, sha256: None, CuSenseError=ValueError,
                                  open_output=lambda directory: types.SimpleNamespace(scored=[1, 2, 3], report={})),
            types.SimpleNamespace(ObsError=ValueError, open_archive=lambda path: types.SimpleNamespace(
                records=list(range(600)), report={"records": []})))
        run = types.SimpleNamespace(cell=cell, units=scratch / "units", job=scratch / "attempt" / "out", quick=quick,
                                    step={"source_of": "pusch-100", "kept": "i06"}, decided=decided, entries="validation",
                                    unit={"id": "spark-runtime"}, say=lambda text: None, kept=lambda name=None: kept,
                                    held=lambda identifier, sha256: sha256)
        return run, (lambda: tools), live, calls

    def test_both_runtimes_read_every_capture_that_is_decided_on_from_the_same_offered_schedule(self):
        with tempfile.TemporaryDirectory() as scratch:
            run, tools, live, calls = self.tree(scratch, decided=("validation", "held_out"))
            stage.adapt_runtime(run, tools, live)
            self.assertEqual([(name, runtime) for name, runtime, _, _ in calls],
                             [(name, runtime) for name in ("validation-00", "validation-01", "held_out-00", "held_out-01")
                              for runtime in ("native", "reference")])
            native, reference = calls[0], calls[1]
            self.assertEqual(native[3], reference[3])
            self.assertIn("--pace", native[3])
            self.assertEqual(native[3][native[3].index("--slot-us") + 1], "500")
            self.assertEqual(native[2][0], "/core/sense_host")
            self.assertEqual(native[2][native[2].index("--engine-dir") + 1],
                             str(Path(scratch) / "kept" / "ota_100mhz" / "export/engine/engine"))
            self.assertEqual(native[2][native[2].index("--capacity") + 1], str(600 * 3 + 64))
            self.assertIn("follow", reference[2])
            record = json.loads((run.job / run.cell / stage.RUNTIME_RECORD).read_text())
            self.assertEqual((record["schema"], record["groups"], record["problems"], record["graded"]),
                             (stage.RUNTIME_SCHEMA, ["validation", "held_out"], [], False))
            self.assertEqual([(item["capture"], item["role"], item["offered"]) for item in record["captures"]][0],
                             ("validation-00", "validation", 1800))
            first = record["captures"][0]
            self.assertEqual(first["comparison"]["cusense_boundary"]["p50_us"]["reference_over_native"], 20.0)
            self.assertEqual(first["native"]["feed"], {"published": 9, "dropped": 0})
            self.assertEqual(record["offered"]["slot_us"], 500)
            stage.adapt_runtime(run, tools, live)
            self.assertEqual(len(calls), 8)

    def test_a_runtime_that_does_not_run_is_written_with_what_it_said_and_fails_the_step(self):
        with tempfile.TemporaryDirectory() as scratch:
            run, tools, live, calls = self.tree(scratch, failing={("validation-01", "reference")})
            with self.assertRaisesRegex(stage.StageError, "validation-01 reference: the sensor ended with status 1"):
                stage.adapt_runtime(run, tools, live)
            record = json.loads((run.job / run.cell / stage.RUNTIME_RECORD).read_text())
            self.assertEqual(len(record["problems"]), 1)
            second = record["captures"][1]
            self.assertIn("problem", second["reference"])
            self.assertEqual((second["comparison"], second["native"]["windows"]), (None, 3))
            self.assertIsNotNone(record["captures"][0]["comparison"])
        with tempfile.TemporaryDirectory() as scratch:
            run, tools, live, calls = self.tree(scratch, quick=True, decided=("validation", "held_out"))
            stage.adapt_runtime(run, tools, live)
            self.assertEqual([(name, runtime) for name, runtime, _, _ in calls],
                             [("validation-00", "native"), ("validation-00", "reference")])
            run.decided = ("reserve",)
            run.job = Path(scratch) / "other"
            with self.assertRaisesRegex(stage.StageError, "holds no capture of the groups reserve"):
                stage.adapt_runtime(run, tools, live)

    def test_the_unit_is_timed_reads_both_pusch_units_and_realizes_the_four_cells_of_f5(self):
        lists = cp.load_json(RECORDS / cp.LISTS_FILE)
        unit = next(item for item in lists["units"] if item["id"] == "spark-runtime")
        self.assertEqual((unit["list"], unit["built"], unit["needs"], unit["repetitions"]),
                         ("timed", True, ["pusch-20", "pusch-100"], 3))
        self.assertEqual([(step["adapter"], step["cell"], step["source_of"]) for step in unit["steps"]],
                         [("runtime", "demo_20mhz", "pusch-20"), ("runtime", "ota_100mhz", "pusch-100")])
        cells = [json.loads(line) for line in (RECORDS / ws.CELLS_FILE).read_text().splitlines()]
        found = cp.coverage(lists, cells)
        self.assertEqual(sorted(name for name, item in found.items() if item["unit"] == "spark-runtime"),
                         ["f5-100-native", "f5-100-reference", "f5-20-native", "f5-20-reference"])


class Replayed(unittest.TestCase):
    """The SRS unit on the double of I-07: a launch that dropped an estimate is made again, in a start and behind one."""

    def setUp(self):
        try:
            import channel_sources_double as sets
            import source_stage as tool
        except ImportError as error:
            self.skipTest(f"the tool of I-07 and its double do not load here: {error}")
        self.sets, self.tool = sets, tool
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        path, _ = sets.study_of(root, data=sets.shared_sets())
        resolve = tool.resolve
        for name in ("launch", "find_tool", "resolve", "LAUNCHES", "host_snapshot"):
            self.addCleanup(setattr, tool, name, getattr(tool, name))
        tool.find_tool, tool.resolve = sets.find_tool, lambda unused, probe: resolve(path, probe)
        tool.host_snapshot = lambda: {"utc": "the double"}
        self.said, self.source = [], root / "units" / "srs-20" / "job"
        self.run = types.SimpleNamespace(
            quick=False, cell="demo_20mhz", job=self.source, say=self.said.append, roles=tuple(ws.OPEN_GROUPS),
            step={"stages": ["fixture", "replay"]},
            facts=lambda: {"unit": "srs-20", "groups": list(ws.OPEN_GROUPS), "quick": False})

    def launches(self, launcher):
        before, self.tool.launch = len(self.sets.LAUNCHED), launcher
        stage.adapt_source_stage(self.run)
        return len([words for words in self.sets.LAUNCHED[before:] if "--plan" in words])

    def test_the_unit_allows_three_launches_and_a_launch_that_dropped_is_no_part_of_its_record(self):
        made = self.launches(self.sets.device_down(1))
        self.assertEqual(self.tool.LAUNCHES, stage.SRS_LAUNCHES)
        self.assertEqual(stage.SRS_LAUNCHES, 3)
        cell = self.source / "demo_20mhz"
        replay = json.loads((cell / "replay.json").read_text())
        self.assertEqual((made, {part["tool_status"] for part in replay["parts"]}), (len(replay["parts"]) + 1, {0}))
        self.assertEqual([item["part"] for item in replay["launches"]["set_aside"]], ["validation-000"])
        self.assertEqual(stage.without_estimate(self.source, "demo_20mhz", "validation"), ("cuda", 0, 96, []))
        self.assertFalse(list(cell.glob("replay.json.replaced-*")))

    def test_a_record_that_an_earlier_start_kept_with_such_a_launch_is_set_aside_and_only_its_parts_are_replayed(self):
        import unittest.mock as mock
        # What the unit did before this correction: one launch, and a launch without an estimate of the device kept.
        with mock.patch.object(stage, "SRS_LAUNCHES", 1):
            self.launches(self.sets.device_down(1))
        cell = self.source / "demo_20mhz"
        first = json.loads((cell / "replay.json").read_text())
        self.assertEqual(stage.without_estimate(self.source, "demo_20mhz", "validation"),
                         ("cuda", 32, 96, ["validation-000"]))
        # The unit run once more, as the runner does where it is asked for by name.
        self.assertEqual(self.launches(self.sets.launch), 1)
        self.assertEqual(json.loads((cell / "replay.json.replaced-1").read_text()), first)
        replay = json.loads((cell / "replay.json").read_text())
        self.assertEqual({part["tool_status"] for part in replay["parts"]}, {0})
        self.assertEqual(stage.without_estimate(self.source, "demo_20mhz", "validation"), ("cuda", 0, 96, []))
        self.assertTrue((cell / "launches" / "validation-000.launch-1" / "part.json").is_file())
        self.assertTrue(any("was set aside as replay.json.replaced-1" in text for text in self.said))
        # A record without such a part is left as it is, and nothing is launched.
        self.assertEqual(self.launches(self.sets.launch), 0)
        self.assertFalse((cell / "replay.json.replaced-2").exists())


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
