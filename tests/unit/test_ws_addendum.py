"""Unit gate of the tool of the addendum (implementation index I-18): python tests/unit/test_ws_addendum.py

The lists and the cells of the addendum to protocol W version 1
(experiments/infocom_ws/addendum, scripts/ws_addendum.py), as the tree holds them. They pass
the sealed checker of lists and the sealed checker of a cell, a file that one of them refuses
is refused with the rule that it named, every step of the unit resolves against the sealed
stage tool, and a launch on held-out entries without the frozen record of the addendum is
refused. The sealed stage tool, scripts/ws_stage.py as it is, is then run through every step of
the unit on a tree of doubles under a draft: its stage with the entries of the trained filter
as the channel filters of its step, and each of its deciders on the samples that the stage
left under the name of an entry.

Turned off by these cases, with the case that holds it elsewhere: the tools that the stage of
the second receiver calls, which are the stand-ins of the unit module of I-15 for that stage
(tests/unit/test_ws_freeze.py, read as they are), since no development host holds the
container of the Framework or a kept job; and the three deciders, which need the frozen
artifacts of the kept jobs and are answered by a stand-in that records where its step reads.
The unit is launched once on the Spark, by I-20.

No case reads a result of this checkout, a GPU or the state of the host it runs on.

    python tests/unit/test_ws_addendum.py -v
"""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import trained_filter as tf  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import test_ws_freeze as freeze_cases  # noqa: E402
import ws_addendum as addendum  # noqa: E402
import ws_campaign_double as double  # noqa: E402
import ws_stage as stage  # noqa: E402

RECORDS = ROOT / "experiments/infocom_ws"
UNIT = "framework-tukey-100"
ENTRIES = list(tf.ENTRIES)


def real_lists():
    return cp.load_json(ROOT / addendum.LISTS_FILE)


def unit_of(lists):
    return next(unit for unit in lists["units"] if unit["id"] == UNIT)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="ascii")
    return path


class Lists(unittest.TestCase):
    """The lists of the addendum under the sealed checker of lists."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def test_the_lists_of_the_tree_pass_the_sealed_checker_and_name_one_unit_of_the_entries(self):
        lists, counts = addendum.load_lists(ROOT / addendum.LISTS_FILE)
        self.assertGreaterEqual(counts["by_list"]["dataset"]["built"], 1)
        unit = unit_of(lists)
        self.assertEqual((unit["id"], unit["host"], unit["needs"], len(unit["steps"])), (UNIT, "spark", [], 13))
        self.assertEqual(unit["steps"][0]["filters"], ENTRIES)
        self.assertEqual([step["adapter"] for step in unit["steps"][1:]], ["cnn", "linear", "statistics"] * 4)
        self.assertEqual([step["below"] for step in unit["steps"][1::3]], [f"framework/{name}" for name in ENTRIES])
        self.assertTrue(all(step["samples_of"] == UNIT for step in unit["steps"][1:]))
        self.assertEqual(lists["results_root"], cp.RESULTS_ROOT)
        # The lists of the protocol are another file, which the protocol holds by hash and this step did not touch.
        protocol = ws.Records(RECORDS).protocol
        self.assertEqual(cp.file_sha256(RECORDS / cp.LISTS_FILE), protocol["campaign"]["lists"]["sha256"])
        self.assertNotEqual(ROOT / addendum.LISTS_FILE, RECORDS / cp.LISTS_FILE)

    def test_a_file_that_the_sealed_checker_refuses_is_refused_with_the_rule_that_it_named(self):
        for change, said in (
                (lambda lists: lists.update(results_root="results/elsewhere"), "lies under results/infocom_ws"),
                (lambda lists: unit_of(lists).update(list="addendum"), "is of the list"),
                (lambda lists: unit_of(lists).update(repetitions=3), "one for a unit of the dataset"),
                (lambda lists: unit_of(lists).update(needs=["pusch-100"]), "needs a unit that the list does not hold"),
                (lambda lists: unit_of(lists).update(states=["mig_on"]), "names the states of its host")):
            lists = real_lists()
            change(lists)
            path = write(self.scratch / "lists.json", lists)
            with self.assertRaisesRegex(addendum.AddendumError, "the sealed checker of lists refuses .*" + said):
                addendum.load_lists(path)

    def test_every_step_of_the_unit_resolves_against_the_sealed_stage_tool_and_the_kept_jobs(self):
        lists, cells = real_lists(), addendum.load_cells(ROOT / addendum.CELL_FILES["I-18"],
                                                         ws.families_of(ws.Records(RECORDS).protocol))
        campaign = cp.load_json(RECORDS / cp.LISTS_FILE)
        tables = addendum.stage_tables()
        self.assertEqual(tables, {"stage": set(stage.STAGES), "decide": set(stage.DECIDERS)})
        said = addendum.resolve_unit(unit_of(lists), lists, cells, campaign, tables)
        self.assertEqual(len([line for line in said if line.startswith("step ")]), 13)
        self.assertIn("under ai_tukey_filter, ai_tukey_filter_b, ai_tukey_filter_site, ai_tukey_filter_site_b",
                      next(line for line in said if line.startswith("step 1,")))
        for name in ("i06", "i065"):
            self.assertEqual(lists["kept"][name]["directory"], campaign["kept"][name]["directory"])
        # I-20 gave the unit the job of I-18 as an input: a kept job of the addendum itself, which the lists of the
        # campaign do not hold and these lists name alone.
        self.assertNotIn("i18", campaign["kept"])
        self.assertIn("kept job of I-18: results/runs/i18-filter-1a032800c89eca0f", said[2])
        self.assertIn("a kept job of the addendum itself", said[2])

    def test_a_unit_is_refused_for_an_adapter_a_kept_job_a_filter_a_cell_or_a_sample_that_is_not_its_own(self):
        cells = addendum.load_cells(ROOT / addendum.CELL_FILES["I-18"], ws.families_of(ws.Records(RECORDS).protocol))
        campaign, tables = cp.load_json(RECORDS / cp.LISTS_FILE), addendum.stage_tables()
        for change, said in (
                (lambda lists: unit_of(lists)["steps"][0].update(adapter="trained_replay"),
                 "names the stage adapter 'trained_replay', which the stage tool does not hold"),
                (lambda lists: lists["kept"]["i06"].update(directory="results/runs/i06-matrix-0000000000000000"),
                 "the lists of the campaign do not hold it there"),
                (lambda lists: unit_of(lists)["steps"][0].update(filters=["ai_tukey_filter", "ai_tukey_filter_c"]),
                 "names the channel filter 'ai_tukey_filter_c', which is no entry of the adapter"),
                (lambda lists: unit_of(lists)["covers"][0]["ids"].append("f9-100-framework-o3-free_energy"),
                 "covers the cell f9-100-framework-o3-free_energy, which no step of the addendum planned"),
                (lambda lists: unit_of(lists).update(covers=[{"family": ["F9"]}]),
                 "selects cells otherwise than by identifier"),
                (lambda lists: unit_of(lists)["steps"][4].update(samples_of="framework-100"),
                 "decides on the samples of the unit 'framework-100', which these lists do not hold"),
                (lambda lists: unit_of(lists)["steps"][1].update(kept="i07"),
                 "reads the kept job 'i07', which the lists do not name"),
                (lambda lists: unit_of(lists)["inputs"]["files"].append("experiments/infocom_ws/absent.json"),
                 "reads experiments/infocom_ws/absent.json, which this tree does not hold")):
            lists = real_lists()
            change(lists)
            with self.assertRaisesRegex(addendum.AddendumError, said):
                addendum.resolve_unit(unit_of(lists), lists, cells, campaign, tables)

    def test_the_plan_resolves_on_this_tree_and_launches_nothing(self):
        said = []
        found = addendum.plan(say=said.append, host="unit-a")
        self.assertGreaterEqual(found["units"], 1)
        self.assertGreaterEqual(found["cells"], 40)
        self.assertTrue(found["seal"].startswith(addendum.SEAL_OF_VERSION_1))
        text = "\n".join(said)
        self.assertIn("the seal of version 1, bbea9c4d8c3cad00", text)
        self.assertIn("results/infocom_ws/a1/hosts/unit-a/units/pusch-100 -> results/infocom_ws/w1/hosts/unit-a/units/"
                      "pusch-100", text)
        self.assertIn("--entries held_out --protocol bbea9c4d8c3cad00", text)
        # The record of the addendum is frozen by I-20: the plan says which of the two states the tree is in.
        self.assertIn("is there" if found["frozen"] else "no unit is launched before I-20 freezes it", text)
        self.assertFalse((ROOT / cp.RESULTS_ROOT / addendum.STAGE / "hosts" / "unit-a").exists())


class Cells(unittest.TestCase):
    """The cells of a step of the addendum under the sealed checker of a cell."""

    @classmethod
    def setUpClass(cls):
        cls.families = ws.families_of(ws.Records(RECORDS).protocol)
        cls.lines = (ROOT / addendum.CELL_FILES["I-18"]).read_text(encoding="ascii").splitlines()

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "cells.jsonl"

    def cells(self, lines):
        self.path.write_text("\n".join(lines) + "\n", encoding="ascii")
        return addendum.load_cells(self.path, self.families)

    def test_the_cells_of_the_step_pass_the_sealed_checker_under_the_label_addendum(self):
        cells = addendum.load_cells(ROOT / addendum.CELL_FILES["I-18"], self.families)
        self.assertEqual(len(cells), 40)
        self.assertEqual({cell["family"] for cell in cells}, {"F9", "F13", "F14"})
        self.assertTrue(all(tf.LABEL in cell["labels"] and cell["schema"] == tf.CELL_SCHEMA for cell in cells))
        covered = [name for selector in unit_of(real_lists())["covers"] for name in selector["ids"]]
        self.assertEqual(sorted(covered), sorted(cell["id"] for cell in cells))
        known = {json.loads(text)["id"] for text in (RECORDS / ws.CELLS_FILE).read_text(encoding="ascii").splitlines()
                 if text.strip()}
        self.assertFalse(known & set(covered))                                 # no cell of version 1 is named again

    def test_a_cell_without_the_label_or_that_the_sealed_checker_refuses_is_refused(self):
        first = json.loads(self.lines[0])
        with self.assertRaisesRegex(addendum.AddendumError, "does not carry the label addendum"):
            self.cells([json.dumps(dict(first, labels=["functional"]))])
        with self.assertRaisesRegex(addendum.AddendumError, "is no ws-addendum-cell/v1 object"):
            self.cells([json.dumps(dict(first, schema=ws.CELL_SCHEMA))])
        with self.assertRaisesRegex(addendum.AddendumError, "names a cell twice"):
            self.cells(self.lines[:2] + self.lines[:1])
        other = copy.deepcopy(first)
        other["run"]["axes"]["host"] = "a_third_receiver"
        with self.assertRaisesRegex(addendum.AddendumError, "the sealed checker of a cell refuses a line"):
            self.cells([json.dumps(other)])
        with self.assertRaisesRegex(addendum.AddendumError, "the sealed checker of a cell refuses a line"):
            self.cells([json.dumps(dict(first, family="F99"))])


class Freeze(unittest.TestCase):
    """A unit of the addendum is launched on held-out entries behind the frozen record of the addendum alone."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def record(self, **changes):
        body = {"schema": addendum.RECORD_SCHEMA, "protocol_seal": addendum.SEAL_OF_VERSION_1 + "0" * 48, "steps": ["I-18"]}
        body.update(changes)
        return dict(body, seal={"sha256": cp.sha256_of(body)})

    def test_a_launch_on_held_out_entries_without_the_frozen_addendum_is_refused(self):
        with self.assertRaisesRegex(addendum.AddendumError, "the addendum is not frozen: .*addendum.json is absent.*by "
                                                            "nothing before"):
            addendum.require_frozen(self.root)

    def test_a_record_with_another_seal_or_behind_another_protocol_is_no_freeze(self):
        path = self.root / addendum.RECORD_FILE
        write(path, self.record())
        self.assertEqual(addendum.require_frozen(self.root)["steps"], ["I-18"])
        write(path, dict(self.record(), steps=["I-18", "I-19"]))
        with self.assertRaisesRegex(addendum.AddendumError, "no ws-addendum/v1 record with the seal that it names"):
            addendum.require_frozen(self.root)
        write(path, self.record(protocol_seal="f" * 64))
        with self.assertRaisesRegex(addendum.AddendumError, "not behind that of version 1, bbea9c4d8c3cad00"):
            addendum.require_frozen(self.root)

    def test_the_command_of_a_launch_names_the_lists_the_held_out_entries_and_the_seal(self):
        unit = unit_of(real_lists())
        words = addendum.launch_words(unit, 3, Path("results/infocom_ws/a1/hosts/unit-a"), "bbea9c4d8c3cad00" + "1" * 48)
        self.assertEqual(words[:4], ["python", "scripts/ws_stage.py", "--lists", addendum.LISTS_FILE])
        self.assertEqual(words[words.index("--step") + 1], "3")
        self.assertEqual(words[words.index("--job") + 1], f"results/infocom_ws/a1/hosts/unit-a/units/{UNIT}/job")
        self.assertEqual(words[-4:], ["--entries", "held_out", "--protocol", "bbea9c4d8c3cad00"])


class SealedStageTool(unittest.TestCase):
    """scripts/ws_stage.py as it is, through every step of the unit of the addendum, on a tree of doubles."""

    def test_the_stage_tool_is_the_file_that_the_protocol_holds_by_hash(self):
        protocol = ws.Records(RECORDS).protocol
        self.assertEqual(cp.file_sha256(ROOT / "scripts/ws_stage.py"), protocol["runner"]["files"]["scripts/ws_stage.py"])

    def test_every_step_of_the_unit_runs_and_the_samples_lie_under_the_name_of_each_entry(self):
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            lists = real_lists()
            # A draft of the protocol with the lists of the addendum as the lists of its tree: a draft reads the
            # open groups, so the case holds before and behind the freeze of this tree (rules 24 and 47).
            root = double.tree(scratch / "tree", lists=lists)
            _, tools, calls = freeze_cases.Framework("tree").tree(scratch)       # the PUSCH unit of files, and the tools
            units = scratch / "units"
            job = units / UNIT / "job"
            read = []

            def decide(run):
                place = stage.place_of(run)
                read.append((run.number, run.step["adapter"], run.step["label"], str(place.relative_to(units)),
                             (place / "samples" / "cusense_like" / "o3" / "validation.jsonl").is_file(),
                             run.step["kept"]))

            kept = (stage.STAGES["framework_replay"], dict(stage.DECIDERS))
            stage.STAGES["framework_replay"] = lambda run: kept[0](run, tools)
            stage.DECIDERS.update({name: decide for name in ("cnn", "linear", "statistics")})
            self.addCleanup(lambda: (stage.STAGES.__setitem__("framework_replay", kept[0]), stage.DECIDERS.update(kept[1])))
            words = ["--lists", str(root / double.RECORDS / cp.LISTS_FILE), "--unit", UNIT, "--job", str(job), "--units",
                     str(units), "--entries", "validation"]
            said = []
            for number in range(1, len(unit_of(lists)["steps"]) + 1):
                self.assertEqual(stage.main(words + ["--step", str(number)], say=said.append, root=root), 0, said[-3:])
            # The stage replayed the validation captures of the unit of the collection under the four entries, by name.
            self.assertEqual(calls, [(f"validation-{index:02d}", tuple(ENTRIES), 0) for index in range(2)])
            record = json.loads((job / "ota_100mhz" / stage.FRAMEWORK_RECORD).read_text())
            self.assertEqual((record["filters"], record["groups"]), (ENTRIES, ["validation"]))
            self.assertEqual(json.loads((job / stage.JOB_FILE).read_text())["plan"]["source"]["unit"], "pusch-100")
            for name in ENTRIES:
                base = job / "ota_100mhz" / "framework" / name / "samples"
                for arm in ("o2", "o3"):
                    self.assertEqual(len((base / "cusense_like" / arm / "validation.jsonl").read_text().splitlines()), 2)
                    self.assertTrue((base / "delay_doppler" / "p1" / arm / "validation.jsonl").is_file())
                self.assertTrue((job / "ota_100mhz" / "records" / "validation-00" / "import" / name).is_dir())
            self.assertFalse((job / "ota_100mhz" / "framework" / "free_energy_filter").exists())
            self.assertFalse((units / "pusch-100" / "job" / "ota_100mhz" / "framework").exists())   # nothing below the source
            # Each decider read the samples of its own entry, below the unit of the addendum, with its kept job.
            self.assertEqual([item[:3] for item in read],
                             [(number, adapter, name) for number, (name, adapter) in enumerate(
                                 ((name, adapter) for name in ENTRIES for adapter in ("cnn", "linear", "statistics")), 2)])
            self.assertEqual({item[3] for item in read}, {f"{UNIT}/job/ota_100mhz/framework/{name}" for name in ENTRIES})
            self.assertTrue(all(item[4] for item in read))
            self.assertEqual([item[5] for item in read], ["i06", "i065", "i065"] * 4)
            self.assertEqual(sum(text.endswith(": done") for text in said), 13)

    def test_a_step_on_held_out_entries_is_refused_under_a_draft_and_without_the_seal(self):
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            root = double.tree(scratch / "tree", lists=real_lists())
            words = ["--lists", str(root / double.RECORDS / cp.LISTS_FILE), "--unit", UNIT, "--step", "1", "--job",
                     str(scratch / "units" / UNIT / "job"), "--units", str(scratch / "units"), "--entries", "held_out"]
            self.assertEqual(stage.main(words, say=lambda text: None, root=root), 2)
            self.assertEqual(stage.main(words + ["--protocol", addendum.SEAL_OF_VERSION_1], say=lambda text: None,
                                        root=root), 2)
            self.assertFalse((scratch / "units").exists())


if __name__ == "__main__":
    unittest.main()
