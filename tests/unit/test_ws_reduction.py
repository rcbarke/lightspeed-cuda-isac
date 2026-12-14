"""Unit gate of implementation index I-17 (selector study_metrics): python tests/unit/test_ws_reduction.py

The reduction of protocol W (src/ocudu_cuda_isac/evaluation/reduction.py), the readers of the
records of the collection (scripts/ws_records.py), the tool (scripts/ws_reduce.py) and the
recipes of the figure plan (figures/infocom_ws/recipes.py).

The rules of the card are the first cases: six eligible present windows of which one is a
timely and correct positive, four eligible absent windows of which one alerts and one is
missing, the inclusive deadline, a recipe that is run twice, a recipe that opens a raw log,
the two widths of a figure, and a number of the text against the regenerated table.

The ledger, the figure plan, the published figures and the references are read as the tree
holds them. The tool is run on trees of the double tests/unit/ws_reduction_double.py: a copy
of the records of the study with a small seeded collection of the shapes that the writers of
the real one leave. What these cases switch off, and the case behind each (line 11 of the
split): the records of the collection, 90 GB that no development host holds, which the double
replaces and which the quick check of the step reads on the Spark; Git, behind the seam asks
of the tool, with a double that answers for a committed ledger; and the count of the
resamples, which a rehearsal lowers with --count into a directory that --into names, and which
the reduction of record refuses to lower.

No case reads the results of this checkout or launches anything.

    python tests/unit/test_ws_reduction.py -v
"""

import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import reduction as rd  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import ws_records as rec  # noqa: E402
import ws_reduce as tool  # noqa: E402
import ws_reduction_double as double  # noqa: E402

MANUSCRIPT = ROOT / rd.MANUSCRIPT_DIR
SAMPLING = {"seed": 20261209, "count": 400, "confidence": 0.95}
NEW_FILES = ("scripts/ws_reduce.py", "scripts/ws_records.py", "src/ocudu_cuda_isac/evaluation/reduction.py",
             "figures/infocom_ws/recipes.py", "tests/integration/study_metrics.py", "tests/unit/ws_reduction_double.py",
             "tests/unit/test_ws_reduction.py", "tests/unit/test_study_metrics_driver.py",
             "experiments/infocom_ws/manuscript/ledger.json", "experiments/infocom_ws/manuscript/figure_plan.json",
             "experiments/infocom_ws/manuscript/published.json", "experiments/infocom_ws/gates/i17.json",
             "configs/integration/study_metrics.json", "configs/integration/study_metrics_check.json",
             "docs/interfaces/WS_REDUCTION.md")


def load(name):
    return json.loads((MANUSCRIPT / name).read_text(encoding="ascii"))


def run(tree, *words, asks=None):
    """One command of the tool on a tree: (status, what it said)."""
    said = []
    status = tool.main(list(words), say=said.append, root=tree, asks=asks or double.Git())
    return status, said


class CardRuleTests(unittest.TestCase):
    """The unit rules of the card of the step, each as it is written there."""

    def test_six_present_windows_give_one_timely_success_of_six(self):
        found = rd.present_outcomes(["timely_correct", "late", "dropped", "wrong_estimate", "abstained", "missing"])
        self.assertEqual((found["timely_success"], found["eligible"]), (1, 6))
        self.assertAlmostEqual(found["timely_success_share"], 1 / 6)
        self.assertEqual(sum(found["by_outcome"].values()), 6, "every outcome stays in the denominator")
        with self.assertRaises(rd.ReductionError):
            rd.present_outcomes(["timely_correct", "early"])

    def test_four_absent_windows_give_three_shares(self):
        found = rd.absent_outcomes(["alert", "valid_negative", "valid_negative", "missing"])
        self.assertEqual((found["alerts"], found["eligible"], found["observed"]), (1, 4, 3))
        self.assertAlmostEqual(found["alerts_per_eligible"], 1 / 4)
        self.assertAlmostEqual(found["alerts_per_observed"], 1 / 3)
        self.assertAlmostEqual(found["missing_coverage"], 1 / 4)
        with self.assertRaises(rd.ReductionError):
            rd.absent_outcomes(["alert", "late"])

    def test_a_deadline_is_inclusive_and_an_unfinished_job_misses(self):
        self.assertTrue(rd.meets_deadline(10000, 2000, 12000), "released at 10 ms, allowed 2 ms, complete at 12 ms")
        self.assertFalse(rd.meets_deadline(10000, 2000, 12001))
        self.assertFalse(rd.meets_deadline(10000, 2000, None), "a job that did not finish misses")
        with self.assertRaises(rd.ReductionError):
            rd.meets_deadline(None, 2000, 12000)
        self.assertEqual(rd.share_within([100, 200, 300, 301], 300)["within"], 3)
        self.assertEqual(rd.within_level({"p99_us": 290.0, "longest_us": 310.0}, 300),
                         {"level_us": 300, "p99_within": True, "every_sample_within": False})

    def test_a_recipe_run_twice_writes_the_same_table_byte_for_byte(self):
        recipes = tool.load_recipes(ROOT)
        ledger, published = load(rd.LEDGER_FILE), load(rd.PUBLISHED_FILE)
        metrics = {"numbers": {}, "blocks": {}}
        for name, recipe in sorted(recipes.RECIPES.items()):
            first, second = recipe(metrics, ledger, published), recipe(metrics, ledger, published)
            self.assertEqual(first["tex"], second["tex"], name)
            self.assertEqual(tool.csv_text(first["rows"]), tool.csv_text(second["rows"]), name)
            self.assertTrue(first["tex"].isascii(), name)

    def test_a_recipe_that_opens_a_raw_log_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch) / tool.RECIPES
            target.parent.mkdir(parents=True)
            source = (ROOT / tool.RECIPES).read_text(encoding="ascii")
            for line in ("ROWS = [line for line in open('radio.jsonl')]\n", "import json\n", "LOG = 'submissions.jsonl'\n",
                         "from pathlib import Path\n", "PLACE = 'results/infocom_ws/w1'\n"):
                target.write_text(source + "\n" + line, encoding="ascii")
                with self.assertRaises(rd.ReductionError, msg=line):
                    tool.load_recipes(scratch)
        for name in ("radio.jsonl", "results/infocom_ws/w1/hosts/spark/units/timed-x/attempts/r1-a1/out/submissions.jsonl",
                     "scores.json", "campaign.jsonl"):
            with self.assertRaises(rd.ReductionError, msg=name):
                rd.recipe_input(name)
        self.assertEqual(rd.recipe_input("experiments/infocom_ws/manuscript/metrics.json"),
                         "experiments/infocom_ws/manuscript/metrics.json")

    def test_a_width_that_is_not_one_column_or_two_is_refused(self):
        self.assertEqual(rd.check_width(3.5), 3.5)
        self.assertEqual(rd.check_width(7.16), 7.16)
        for width in (5.0, 3.4, 7.2, 0, None, "3.5"):
            with self.assertRaises(rd.ReductionError, msg=repr(width)):
                rd.check_width(width)

    def test_a_number_of_the_text_beyond_its_rounding_fails(self):
        table = {"T1.20.o3.o2": 346, "T5B.g100.mig.F4.ratio": 1.009}
        text = [{"key": "Q3.o3_on_o2_20", "value": 346, "rounding": 0, "table_key": "T1.20.o3.o2"},
                {"key": "X9.ratio", "value": 1.01, "rounding": 0.005, "table_key": "T5B.g100.mig.F4.ratio"}]
        self.assertEqual(rd.text_problems(text, table), [])
        text[0]["value"] = 347
        text[1]["value"] = 1.02
        problems = rd.text_problems(text, table)
        self.assertEqual(len(problems), 2)
        self.assertIn("Q3.o3_on_o2_20 states 347 and the regenerated table holds 346", problems[0])
        text.append({"key": "X1.none", "value": 1, "rounding": 0, "table_key": "T9.none"})
        self.assertIn("does not hold", rd.text_problems(text, table)[2])


class RowTests(unittest.TestCase):
    """One row of sensing quality, its interval and a difference of two rows."""

    def test_the_area_under_the_curve_counts_a_tie_as_a_half(self):
        self.assertEqual(rd.area_under_curve([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), (1.0, 2, 2))
        self.assertEqual(rd.area_under_curve([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])[0], 0.0)
        self.assertEqual(rd.area_under_curve([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0])[0], 0.5)
        self.assertEqual(rd.area_under_curve([0.9, None, 0.2], [1, 1, 0]), (1.0, 1, 1), "a window without a score is left out")
        self.assertEqual(rd.area_under_curve([0.9, 0.8], [1, 1]), (None, 2, 0))

    def test_a_row_is_counted_by_episode_and_by_condition(self):
        scores, labels = [2.0, 0.5, 2.0, 0.5, None, 3.0], [1, 1, 0, 0, 1, 0]
        pairs = ["a", "a", "a", "b", "b", "b"]
        self.assertEqual(rd.episode_tallies(scores, labels, pairs, 1.0), {"a": [1, 2, 1, 1], "b": [0, 1, 1, 2]})
        conditions = {"a": {"snr_db": 10.0, "clutter": "office"}}
        found = rd.by_condition(scores, labels, pairs, conditions, 1.0)
        self.assertEqual(found["snr_db"], {"10.0": [1, 2, 1, 1], "unknown": [0, 1, 1, 2]})
        metrics = rd.row_metrics(scores, labels, pairs, 1.0, 1, conditions)
        self.assertEqual((metrics["detected"], metrics["target_present"], metrics["alerts"], metrics["target_absent"]),
                         (1, 3, 2, 3))
        self.assertEqual((metrics["without_a_score"], metrics["episodes"]), (1, 2))
        with self.assertRaises(rd.ReductionError):
            rd.episode_tallies([1.0], [1, 0], ["a"], 1.0)

    def test_an_interval_is_formed_from_the_seed_and_repeats(self):
        tallies = {f"e{index}": [index % 4, 4, index % 2, 4] for index in range(24)}
        first, second = rd.share_interval(tallies, SAMPLING), rd.share_interval(dict(reversed(tallies.items())), SAMPLING)
        self.assertEqual(first, second, "the order in which the episodes were read changes nothing")
        share = sum(tally[0] for tally in tallies.values()) / sum(tally[1] for tally in tallies.values())
        self.assertLessEqual(first[0], share)
        self.assertGreaterEqual(first[1], share)
        self.assertNotEqual(first, rd.share_interval(tallies, dict(SAMPLING, seed=7)))
        self.assertIsNone(rd.share_interval({}, SAMPLING))
        alerts = rd.share_interval(tallies, SAMPLING, "alerts")
        self.assertLessEqual(alerts[0], 0.125)
        self.assertGreaterEqual(alerts[1], 0.125)

    def test_a_paired_difference_is_claimed_where_its_interval_excludes_zero(self):
        better = {f"e{index}": [4, 4, 0, 4] for index in range(24)}
        worse = {f"e{index}": [index % 3, 4, 0, 4] for index in range(24)}
        found = rd.paired_difference(better, worse, SAMPLING)
        self.assertEqual((found["episodes"], found["held_by_one_row"], found["paired"]), (24, 0, True))
        self.assertAlmostEqual(found["difference"], 1.0 - 0.25)
        self.assertEqual(rd.decision_of(found["interval"]), "difference")
        same = rd.paired_difference(worse, worse, SAMPLING)
        self.assertEqual(same["interval"], [0.0, 0.0])
        self.assertEqual(rd.decision_of(same["interval"]), "none", "an interval that holds zero claims nothing")
        self.assertEqual(rd.decision_of(None), "no interval")
        alone = rd.paired_difference(better, {"e0": [1, 4, 0, 4], "other": [1, 4, 0, 4]}, SAMPLING)
        self.assertEqual((alone["episodes"], alone["held_by_one_row"]), (1, 24))
        self.assertIsNone(rd.paired_difference(better, {}, SAMPLING)["interval"])

    def test_rows_of_two_sets_are_compared_without_a_pairing(self):
        one = {f"a{index}": [3, 4, 0, 4] for index in range(12)}
        two = {f"b{index}": [1, 4, 0, 4] for index in range(18)}
        found = rd.unpaired_difference(one, two, SAMPLING)
        self.assertEqual((found["paired"], found["episodes"]), (False, [12, 18]))
        self.assertAlmostEqual(found["difference"], 0.5)

    def test_a_timed_value_is_the_lower_middle_of_its_repetitions(self):
        self.assertEqual(rd.middle([300.0, 100.0, 200.0]), 200.0)
        self.assertEqual(rd.middle([300.0, 100.0]), 100.0, "the median of two is one that was measured")
        self.assertIsNone(rd.middle([None]))
        self.assertEqual(rd.spread_of_values([3, None, 1, 2]), {"count": 3, "least": 1, "median": 2, "most": 3})


class LedgerTests(unittest.TestCase):
    """The ledger of the manuscript, the figure plan and the published figures, as the tree holds them."""

    def test_the_ledger_of_the_tree_holds_the_draft(self):
        ledger = load(rd.LEDGER_FILE)
        facts = rd.check_ledger(ledger)
        self.assertEqual((facts["entries"], facts["open_items"]), (81, 8))
        self.assertGreater(facts["numbers"], 500)
        self.assertEqual({item["id"] for item in ledger["open_items"]}, {f"TD{number}" for number in range(1, 9)})
        self.assertEqual(sorted(entry["open_item"] for entry in ledger["entries"] if entry.get("open_item") in rd.OWNERS),
                         ["TD3", "TD8"])
        self.assertTrue(ws.SHA256.match(ledger["draft"]["sha256"]))
        unknown = {entry["reader"] for entry in ledger["entries"]} - set(tool.READERS)
        self.assertEqual(unknown, set(), "every entry names a reader of the tool")
        keys = [number["key"] for entry in ledger["entries"] for number in entry["numbers"]]
        self.assertEqual(len(keys), len(set(keys)))
        # The draft part is what the registration is: it changes with a value of the draft and with nothing else.
        before = cp.sha256_of(rd.draft_part(ledger))
        ledger["entries"][0]["title"] += " (reworded)"
        self.assertEqual(cp.sha256_of(rd.draft_part(ledger)), before)
        ledger["entries"][0]["numbers"][0]["draft"] = 99
        self.assertNotEqual(cp.sha256_of(rd.draft_part(ledger)), before)

    def test_a_ledger_that_is_not_one_is_refused(self):
        def changed(change):
            ledger = load(rd.LEDGER_FILE)
            change(ledger)
            with self.assertRaises(rd.ReductionError):
                rd.check_ledger(ledger)

        changed(lambda ledger: ledger["entries"][0].update(verdict="confirmed"))
        changed(lambda ledger: ledger["entries"][0].update(kind=["measured"]))
        changed(lambda ledger: ledger["entries"].append(dict(ledger["entries"][0])))
        changed(lambda ledger: ledger["entries"][0]["numbers"][0].pop("rounding"))
        changed(lambda ledger: ledger["entries"][0]["numbers"][0].update(key="Z9.other"))
        changed(lambda ledger: ledger["entries"][0]["numbers"][0].update(form="furlong"))
        changed(lambda ledger: ledger["entries"][0]["numbers"][0].update(rounding=-1))
        changed(lambda ledger: ledger["open_items"][0].pop("closed_by"))
        changed(lambda ledger: ledger.update(schema="ws-manuscript/v0"))

    def test_a_number_is_confirmed_corrected_rebased_or_kept_by_its_kind(self):
        number = {"key": "X.n", "draft": 764.0, "form": "us", "rounding": 0.5}
        self.assertEqual(rd.number_verdict(["timed"], number, {"value": 764.4})[0], "confirmed")
        self.assertEqual(rd.number_verdict(["timed"], number, {"value": 749.0})[0], "corrected")
        self.assertEqual(rd.number_verdict(["acceptance"], number, {"value": 764.0})[0], "kept")
        self.assertEqual(rd.number_verdict(["acceptance"], number, {"value": 764.0, "measured_again": True})[0], "confirmed")
        verdict, why = rd.number_verdict(["held-out"], number, {"value": 700.0, "validation": 764.2})
        self.assertEqual(verdict, "rebased")
        self.assertIn("gives the value of the draft", why)
        self.assertIn("another value", rd.number_verdict(["held-out"], number, {"value": 700.0, "validation": 1.0})[1])
        self.assertEqual(rd.number_verdict(["held-out"], number, {"value": 764.0, "rebased": False})[0], "confirmed")
        self.assertEqual(rd.number_verdict(["timed"], number, None), (None, "no record gave this number"))
        self.assertEqual(rd.number_verdict(["timed"], number, {"value": None, "reason": "x.json is not there"}),
                         (None, "x.json is not there"))
        self.assertEqual(rd.number_verdict(["timed"], dict(number, bound="upper"), {"value": 12.0})[0], "confirmed")
        self.assertEqual(rd.number_verdict(["timed"], dict(number, bound="upper"), {"value": 900.0})[0], "corrected")
        self.assertEqual(rd.number_verdict(["timed"], number, {"verdict": "withdrawn", "reason": "the cell is blocked"}),
                         ("withdrawn", "the cell is blocked"))

    def test_a_range_of_the_draft_is_compared_at_both_ends(self):
        self.assertTrue(rd.compare([0.010, 0.012], [0.0101, 0.0119], 0.0005))
        self.assertFalse(rd.compare([0.010, 0.012], [0.0101, 0.02], 0.0005))
        self.assertTrue(rd.compare([0.010, 0.012], 0.011, 0.0005), "one measured value inside the range meets it")
        self.assertFalse(rd.compare([0.010, 0.012], 0.02, 0.0005))
        self.assertIsNone(rd.compare(5, None, 0))
        self.assertTrue(rd.compare("27e84cb3", "27e84cb3", 0))
        self.assertFalse(rd.compare("27e84cb3", "3c89cdee", 0))

    def test_an_entry_takes_the_gravest_verdict_of_its_numbers(self):
        entry = {"id": "T1"}
        self.assertEqual(rd.entry_verdict(entry, ["confirmed", "corrected", None]), "corrected")
        self.assertEqual(rd.entry_verdict(entry, ["confirmed", "rebased"]), "rebased")
        self.assertEqual(rd.entry_verdict(entry, ["confirmed", "kept"]), "kept")
        self.assertIsNone(rd.entry_verdict(entry, [None, None]))
        self.assertEqual(rd.entry_verdict(entry, [None], "closed"), "closed")

    def test_no_entry_is_open_but_the_owners_and_none_is_without_a_record_or_a_reason(self):
        ledger = load(rd.LEDGER_FILE)
        entries = [{"id": entry["id"], "verdict": "confirmed", "inputs": ["a.json"], "reason": None}
                   for entry in ledger["entries"]]
        record = {"schema": rd.VERDICTS_SCHEMA, "entries": entries}
        self.assertEqual(rd.check_verdicts(ledger, record)["problems"], [])
        by_id = {item["id"]: item for item in entries}
        by_id["T1"]["verdict"] = "open"
        by_id["G1"]["verdict"] = "open"
        by_id["Q3"].update(inputs=[], reason=None)
        by_id["Q4"].update(inputs=[], reason="a sentence without a number")
        by_id["X1"]["verdict"] = None
        problems = rd.check_verdicts(ledger, record)["problems"]
        self.assertEqual(len(problems), 3, problems)
        self.assertIn("T1 is open", " ".join(problems))
        self.assertIn("Q3 names no record and gives no reason", problems)
        self.assertIn("X1 has no verdict", problems)

    def test_the_figure_plan_holds_the_budget_of_the_manuscript(self):
        plan = load(rd.PLAN_FILE)
        facts = rd.check_plan(plan)
        self.assertEqual((facts["figures"], facts["tables"]), (rd.FIGURES, rd.TABLES))
        self.assertEqual((rd.FIGURES, rd.TABLES), (2, 5))
        recipes = tool.load_recipes(ROOT)
        ledger = {entry["id"] for entry in load(rd.LEDGER_FILE)["entries"]}
        for item in plan["items"] + [plan["beside"]]:
            self.assertLessEqual(set(item["entries"]), ledger, item["id"])
            if item["drawn"]:
                self.assertIn(item["recipe"], recipes.RECIPES, item["id"])
        third = dict(plan, items=plan["items"] + [dict(plan["items"][-1], id="figure_3", kind="figure")])
        with self.assertRaises(rd.ReductionError):
            rd.check_plan(third)
        with self.assertRaises(rd.ReductionError):
            rd.check_plan(dict(plan, approval={}))
        wide = json.loads(json.dumps(plan))
        next(item for item in wide["items"] if item["kind"] == "figure" and item["drawn"])["width_in"] = 5.0
        with self.assertRaises(rd.ReductionError):
            rd.check_plan(wide)

    def test_a_published_figure_names_its_source_its_day_and_what_was_found(self):
        record, ledger = load(rd.PUBLISHED_FILE), load(rd.LEDGER_FILE)
        facts = rd.check_published(record, ledger)
        self.assertEqual(facts["entries"], ["B7", "Q17"], "the two published statements of the draft")
        kinds = {entry["id"] for entry in ledger["entries"] if "published" in entry["kind"]}
        self.assertEqual(kinds - {"R1"}, set(facts["entries"]), "every published entry but the references is read here")
        for change in (lambda item: item.pop("found"), lambda item: item.update(read="December 9"),
                       lambda item: item.update(verdict="target"), lambda item: item.update(entries=["ZZ9"])):
            other = json.loads(json.dumps(record))
            change(other["figures"][0])
            with self.assertRaises(rd.ReductionError):
                rd.check_published(other, ledger)

    def test_the_reference_ledger_holds_the_references_of_the_draft(self):
        rows = tool.reference_rows((ROOT / "docs/research/REFERENCES.md").read_text(encoding="utf-8"))
        self.assertEqual(sorted(rows), list(range(1, 23)))
        for number, (reference, sentence, read) in rows.items():
            self.assertTrue(reference and sentence, number)
            self.assertTrue(rd.DAY.match(read[:10]), f"[{number}] names the day on which it was read: {read!r}")

    def test_the_publication_is_of_the_index_of_the_tree(self):
        record = {"schema": rd.PUBLICATION_SCHEMA, "address": "https://example.org/datasets/ws", "version": "1",
                  "date": "2026-12-20", "licence": "CC BY 4.0", "dataset_index_sha256": "a" * 64,
                  "manifest": ["b" * 64 + "  ws-w1-part-00.tar"]}
        self.assertEqual(rd.check_publication(record, "a" * 64)["files"], 1)
        for change in ({"dataset_index_sha256": "c" * 64}, {"address": "example.org"}, {"date": "soon"}, {"manifest": []},
                       {"schema": "ws-publication/v0"}):
            with self.assertRaises(rd.ReductionError, msg=str(change)):
                rd.check_publication(dict(record, **change), "a" * 64)

    def test_a_value_is_printed_as_the_draft_prints_it(self):
        self.assertEqual(rd.shown_count(354816), "354,816")
        self.assertEqual(rd.shown(None), "--")
        lines = rd.macro_lines({"T1.20.o3.o2": "346", "A2.share": "1.04%"})
        self.assertIn("\\expandafter\\def\\csname ws@T1.20.o3.o2\\endcsname{346}", lines)
        self.assertIn("\\%", [line for line in lines if "A2.share" in line][0])
        self.assertTrue(all(line.isascii() for line in lines))
        # The rounding of the ledger is half a unit of the last digit that the draft prints.
        self.assertEqual([rd.places_of(value) for value in (0.5, 0.05, 0.005, 0.0005, 0.00005, 0.006, 1.0, 1.5)],
                         [0, 1, 2, 3, 4, 2, 0, 0])
        self.assertEqual([rd.places_of(value) for value in (0, 1e-9, 1e-12, None)], [None, None, None, None])
        for number, text in (({"draft": 1.484, "form": "ms", "rounding": 0.0005}, "1.484"),
                             ({"draft": 764, "form": "us", "rounding": 0.5}, "764"),
                             ({"draft": 0.24, "form": "us", "rounding": 0.005}, "0.24"),
                             ({"draft": [0.01, 0.012], "form": "db", "rounding": 0.0005}, "0.010--0.012"),
                             ({"draft": -60, "form": "db", "rounding": 1.5}, "-60"),
                             ({"draft": 0.99881, "form": "value", "rounding": 5e-06}, "0.99881"),
                             ({"draft": 0.001, "form": "value", "rounding": 1e-12}, "0.001"),
                             ({"draft": 4608, "form": "count", "rounding": 0}, "4,608"),
                             ({"draft": "27e84cb3", "form": "text", "rounding": 0}, "27e84cb3")):
            self.assertEqual(rd.shown_draft(number), text, number)
        # What a record gives keeps the places of its form, and those of the draft where the draft prints more.
        self.assertEqual(rd.shown_measured(795.492, "us", 0.5), "795.5")
        self.assertEqual(rd.shown_measured([0.0031, 0.0042], "db", 0.0005), "0.003--0.004")
        self.assertEqual(rd.shown_measured(1.6, "ms", 0.0005), "1.600")
        self.assertEqual(rd.shown_measured(67.682304, "value", 0.05), "67.68")
        self.assertEqual(rd.shown_measured(46, "count"), "46")
        self.assertEqual(rd.shown_measured(None, "us", 0.5), "--")
        # Two dashes before a minus sign print as one long dash without it: a range with a negative end takes a word.
        self.assertEqual(rd.shown_measured([-59.56, -58.77], "db", 1.5), "-59.56 to -58.77")
        self.assertEqual(rd.shown([-0.74, 0.17], "points"), "-0.74 to 0.17")
        self.assertNotIn("---", rd.shown([-33.0, -31.4], "db"))

    def test_a_pointer_of_the_large_file_store_is_no_index(self):
        self.assertTrue(rd.is_lfs_pointer("version https://git-lfs.github.com/spec/v1\n"))
        self.assertFalse(rd.is_lfs_pointer('{"schema": "ws-dataset/v1"}\n'))
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "dataset_index.jsonl"
            path.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:" + "3" * 64 + "\nsize 339582984\n")
            with self.assertRaises(rec.RecordError) as refused:
                rec.index_table(path)
            self.assertIn("git lfs pull", str(refused.exception))
            lines = [{"schema": "ws-dataset/v1", "file": "u/job/c/decide/cnn/scores-a.json", "sha256": "0" * 64, "bytes": 7,
                      "unit": "pusch-20", "kind": "scores"},
                     {"schema": "ws-dataset/v1", "file": "u/job/c/observations/e0001.npz", "sha256": "1" * 64, "bytes": 900,
                      "unit": "pusch-20", "kind": "observation archive"}]
            path.write_text("".join(json.dumps(line) + "\n" for line in lines))
            table, facts = rec.index_table(path, rec.small_record)
            self.assertEqual((facts["lines"], facts["bytes"], facts["kept"]), (2, 907, 1),
                             "every line is counted, and an archive of samples is no record that a reader opens")
            self.assertEqual(table["u/job/c/decide/cnn/scores-a.json"][0], "0" * 64)
            with self.assertRaises(rec.RecordError):
                rec.index_table(Path(scratch) / "none.jsonl")

    def test_the_claim_map_gains_an_entry_for_every_entry_of_the_ledger(self):
        ledger = load(rd.LEDGER_FILE)
        self.assertEqual(rd.claim_id("T5A"), "ms.t5a")
        verdicts = {"entries": [{"id": entry["id"], "verdict": "confirmed"} for entry in ledger["entries"]]}
        bound = {"T1": {"runs": ["pusch-20"], "inputs": {"a.json": "0" * 64}}}
        made = rd.claim_entries(ledger, verdicts, bound, {"F1": "C1"})
        self.assertEqual(len(made), len(ledger["entries"]))
        by_id = {entry["id"]: entry for entry in made}
        self.assertEqual((by_id["ms.t1"]["state"], by_id["ms.t1"]["kind"]), ("bound", "table"))
        self.assertEqual((by_id["ms.q3"]["state"], by_id["ms.q3"]["inputs_sha256"]), ("declared", None))
        self.assertEqual(by_id["ms.g2a"]["kind"], "figure")

    def test_what_the_paper_does_not_claim_is_a_list_and_one_line_stays_in_the_record(self):
        self.assertEqual(len(rd.NOT_CLAIMED), len(set(rd.NOT_CLAIMED)))
        self.assertIn("a simulated result is not an over-the-air result", rd.NOT_CLAIMED)
        self.assertLessEqual(set(rd.NOT_CLAIMED_RECORD_ONLY), set(rd.NOT_CLAIMED))


class SiteTests(unittest.TestCase):
    """Where the records lie: a path that a record names, at the place that a call gives for it."""

    def test_a_path_of_a_record_is_read_at_the_place_of_this_call(self):
        with tempfile.TemporaryDirectory() as scratch:
            there = Path(scratch)
            site = rec.Site(ROOT, there / "results", there / "runs", there / "sets")
            self.assertEqual(site.place("results/infocom_ws/w1/hosts/spark/x.json"), there / "results/w1/hosts/spark/x.json")
            self.assertEqual(site.place("results/runs/i16-spark/summary.txt"), there / "runs/i16-spark/summary.txt")
            self.assertEqual(site.place("data/episodes/ws_pusch_20/manifest.json"), there / "sets/ws_pusch_20/manifest.json")
            self.assertEqual(site.place("docs/README.md"), ROOT / "docs/README.md")
            self.assertEqual(site.shown(there / "results/w1/hosts/spark/x.json"), "results/infocom_ws/w1/hosts/spark/x.json")
            self.assertEqual(site.shown(ROOT / "docs/README.md"), "docs/README.md")
            self.assertEqual(site.seal(), site.protocol["seal"]["sha256"])
            with self.assertRaises(rec.RecordError) as none:
                site.unit_dir("pusch-20")
            self.assertIn("pusch-20", str(none.exception))

    def test_a_field_that_a_reader_cannot_do_without_names_its_file(self):
        record = {"captures": [{"native": {"p99": 4.0}}]}
        self.assertEqual(rec.at(record, "captures.0.native.p99"), 4.0)
        self.assertIsNone(rec.at(record, "captures.1.native.p99"))
        with self.assertRaises(rec.RecordError) as none:
            rec.need(record, "captures.0.reference.p99", "runtime.json")
        self.assertEqual(str(none.exception), "runtime.json holds no field captures.0.reference.p99")
        with self.assertRaises(rec.RecordError):
            rec.load("/nonexistent/record.json")

    def test_the_protocol_is_remembered_by_its_seal(self):
        site = rec.Site(ROOT)
        site.used = set()
        site.note_protocol()
        name = "experiments/infocom_ws/protocol.json#seal"
        self.assertEqual(site.read, {name: site.seal()})
        self.assertEqual(site.used, {name}, "the hash of the file moves with its slots, and its seal does not")


class ReductionTests(unittest.TestCase):
    """The tool on a stand-in collection: a rehearsal into a directory, twice, and what a host may not hold."""

    @classmethod
    def setUpClass(cls):
        cls.scratch = Path(tempfile.mkdtemp(prefix="ws-reduction-"))
        cls.tree = double.tree(cls.scratch / "tree")
        double.collection(cls.tree)
        cls.out = cls.scratch / "first"
        cls.status, cls.said = run(cls.tree, "all", "--write", "--unheld", "--into", str(cls.out), "--count", "200")
        cls.records = {name: json.loads((cls.out / "tree" / name).read_text(encoding="ascii"))
                       for name in (rd.METRICS_FILE, rd.FINDINGS_FILE, rd.VERDICTS_FILE, rd.BINDING_FILE, rd.FIGURES_FILE,
                                    "notes.json", ws.CLAIMS_FILE)}
        cls.ledger = json.loads((cls.tree / rd.MANUSCRIPT_DIR / rd.LEDGER_FILE).read_text(encoding="ascii"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.scratch, ignore_errors=True)

    def test_every_entry_ends_with_a_verdict_and_a_record_or_a_reason(self):
        self.assertEqual(self.status, 0, self.said)
        verdicts = self.records[rd.VERDICTS_FILE]
        self.assertEqual(verdicts["without_a_verdict"], [])
        found = rd.check_verdicts(self.ledger, verdicts)
        self.assertEqual(found["problems"], [])
        self.assertEqual(sum(found["counts"].values()), 81)
        self.assertEqual(sorted(item["id"] for item in verdicts["entries"] if item["verdict"] == "open"), ["C1", "G1"])
        self.assertEqual(self.records[rd.METRICS_FILE]["problems"], [])
        for item in verdicts["entries"]:
            entry = next(entry for entry in self.ledger["entries"] if entry["id"] == item["id"])
            if entry["reader"] == "constants":
                self.assertEqual(item["verdict"], "confirmed", f"{item['id']}: a constant of the tree: {item['numbers']}")

    def test_an_entry_rests_on_every_file_of_a_block_that_an_earlier_entry_read(self):
        entries = {item["id"]: item for item in self.records[rd.VERDICTS_FILE]["entries"]}
        self.assertGreater(len(entries["T1"]["inputs"]), 100)
        self.assertGreater(len(entries["Q3"]["inputs"]), 100, "Q3 reads the cells of Table I, which T1 formed before it")
        self.assertIn("experiments/infocom_ws/protocol.json#seal", entries["A1"]["inputs"])
        for name in entries["T5B"]["inputs"]:
            self.assertNotIn("/units/pusch-", name, "a timed table rests on no file of scores")

    def test_the_settings_of_two_hosts_are_counted_each_host_its_own(self):
        # A setting of one name on the Spark and on the station is two settings: the draft counts the cells of
        # Table V, 22 of the Spark and 24 of the station. The first reduction of record counted the names, 33.
        blocks = self.records[rd.METRICS_FILE]["blocks"]
        spark = [item for item in blocks["spark"]["settings"].values() if item["status"] == "executed"]
        station = [item for item in blocks["station"]["settings"].values() if item["status"] == "executed"]
        shared = set(blocks["spark"]["settings"]) & set(blocks["station"]["settings"])
        self.assertEqual((len(spark), len(station)), (22, 24))
        self.assertTrue(shared, "the two hosts hold settings of one name")
        numbers = self.records[rd.METRICS_FILE]["numbers"]
        self.assertEqual(numbers["A5.settings"]["value"], 46)
        self.assertEqual(numbers["X5.settings"]["value"], 46)
        with_overlap = sum(1 for item in spark + station if item["overlap_percent"]["value"])
        self.assertEqual(numbers["X5.with_overlap"]["value"], with_overlap)
        self.assertGreater(with_overlap, len(shared))
        self.assertEqual(numbers["A5.settings"]["verdict"], "confirmed")
        table = (self.out / tool.NOTES_DIR / "tables/table_5.tex").read_text(encoding="ascii")
        self.assertIn("All 46 executed sharing settings", table)

    def test_one_submission_is_stated_on_the_device_as_the_draft_states_it(self):
        # The figures of the draft are of the mark on_device, from a submission to the completion of its engine. The
        # mark submission ends at the decision and is longer: it stands beside, and is no number of the ledger.
        numbers, blocks = self.records[rd.METRICS_FILE]["numbers"], self.records[rd.METRICS_FILE]["blocks"]
        held = blocks["figure_2c"]["mig"]
        self.assertEqual(held["on_device_p99_us"]["by_repetition"], [137.0, 138.0, 139.0])
        self.assertEqual(held["submission_p99_us"]["by_repetition"], [172.0, 173.0, 174.0])
        for key in ("G2C.mig.p99_us", "A4.mig_p99_us"):
            self.assertEqual(numbers[key]["value"], 138.0, key)
        self.assertEqual(numbers["G2C.mig.median_us"]["value"], 125.0)
        self.assertEqual(numbers["X11.mig_p99_us"]["value"], [138.0, 138.0])
        for policy in ("slice", "mps"):
            item = blocks["figure_2c"][policy]
            self.assertEqual(numbers[f"G2C.{policy}.p99_us"]["value"], item["on_device_p99_us"]["value"])
            self.assertEqual(numbers[f"X11.{policy}_p99_us"]["value"], item["on_device_p99_us"]["value"])
            self.assertLess(item["on_device_p99_us"]["value"], item["submission_p99_us"]["value"])
        self.assertEqual(numbers["X11.mig_window_p99_us"]["value"], blocks["figure_2c"]["mig"]["sensor_p99_us"]["value"],
                         "the decision of a window stays the cuSense boundary")
        rows = [line.split(",") for line in (self.out / tool.NOTES_DIR / "figure_2.csv").read_text().splitlines()]
        drawn = [row for row in rows if row[0] == "c" and row[8] == "True"]
        beside = [row for row in rows if row[0] == "c" and row[8] == "False"]
        self.assertEqual(({row[3] for row in drawn}, len(drawn)), ({"submission_on_device_us"}, 6))
        self.assertEqual(({row[3] for row in beside}, len(beside)), ({"submission_to_decision_us"}, 6))
        said = next(item for item in self.records[rd.VERDICTS_FILE]["entries"] if item["id"] == "G2C")["said"]
        self.assertEqual(len(said), 3)
        self.assertIn("two instances: one submission on the device, from its submission to the completion of its engine, "
                      "125.0 us in the median and 138.0 us at the 99th percentile; to its decision 160.0 and 173.0 us",
                      said[2])

    def test_the_fitted_gain_is_that_of_a_stage_against_the_reference(self):
        # The page of I-06.5: the best complex factor of either stage against the reference is a gain of 0.010 to
        # 0.012 dB with a phase under 0.004 degrees. The distance of the two factors, 0.002 dB here, is another number.
        numbers = self.records[rd.METRICS_FILE]["numbers"]
        self.assertEqual(numbers["Q2.gain_db"]["value"], [0.010, 0.012])
        self.assertEqual(numbers["Q2.phase_deg"]["value"], 0.0031)
        self.assertEqual((numbers["Q2.gain_db"]["verdict"], numbers["Q2.phase_deg"]["verdict"]), ("confirmed", "confirmed"))
        said = " ".join(next(item for item in self.records[rd.VERDICTS_FILE]["entries"] if item["id"] == "Q2")["said"])
        self.assertIn("+0.010 dB at +0.0012 degrees for O2 and +0.012 dB at -0.0031 degrees for O3; the two factors lie "
                      "0.002 dB apart", said)

    def test_the_srs_row_of_table_ii_is_the_head_of_8_occasions_at_the_common_target(self):
        # The page of I-08.5 states that head at two targets, and the draft prints the row of the common one, whose
        # alert allowance is that of the other rows of the table. The row at the target of the entry stands beside it.
        numbers, blocks = self.records[rd.METRICS_FILE]["numbers"], self.records[rd.METRICS_FILE]["blocks"]
        for short in ("20", "100"):
            project = blocks["srs"][short]["project"]
            common, entry = project["i8.common"]["held_out"][0], project["i8.entry"]["held_out"][0]
            self.assertEqual(blocks["sources"][short]["srs"]["held_out"][0]["detected"], common["detected"])
            self.assertEqual(numbers[f"T2.srs.tp{short}"]["value"], common["detected"])
            self.assertEqual(numbers[f"T2.srs.fa{short}"]["value"], common["alerts"])
            self.assertEqual(numbers[f"T2.srs.tp{short}"]["validation"], project["i8.common"]["validation"][0]["detected"])
            self.assertNotEqual((common["detected"], common["alerts"]), (entry["detected"], entry["alerts"]),
                                "the stand-in rows of the two targets are told apart")
        said = " ".join(next(item for item in self.records[rd.VERDICTS_FILE]["entries"] if item["id"] == "T2")["said"])
        self.assertIn("the SRS row is the head of 8 occasions at the common target, as the draft states it; at the target "
                      "of its entry the same head detects", said)

    def test_the_position_is_stated_over_the_fifteen_diagonal_models_of_a_cell(self):
        # The page of I-06.5: the stages O0 to O3, each scored on its own stage, and the deployed support of O3, three
        # seeds each. The lower end of the range of the draft is of the stage O0.
        self.assertEqual([item[1] for item in tool.DIAGONAL], ["o0", "o1", "o2", "o3", "o3-deployed"])
        said = next(item for item in self.records[rd.VERDICTS_FILE]["entries"] if item["id"] == "Q12")["said"]
        for line in said:
            self.assertIn("over the 30 diagonal models of both cells, the arms o0, o1, o2, o3, o3-deployed", line)
        self.assertEqual(len(said), 2)

    def test_the_notes_list_every_validation_value_that_is_not_the_value_of_the_draft(self):
        # The reading that no gate makes is set out for the reader of the notes: a number whose validation value lies
        # off the draft is a row that moved by a few decisions, or a row that the draft does not state.
        notes = (self.out / tool.NOTES_DIR / "notes.md").read_text(encoding="ascii")
        self.assertIn("## Like for like: where the validation value is not the value of the draft", notes)
        part = notes.split("## Like for like:")[1].split("\n## ")[0]
        numbers = self.records[rd.METRICS_FILE]["numbers"]
        ledger = {number["key"]: number for entry in self.ledger["entries"] for number in entry["numbers"]}
        held = [key for key, found in numbers.items() if found.get("validation") is not None and ledger[key]["form"] != "text"]
        off = [key for key in held
               if not rd.compare(ledger[key]["draft"], numbers[key]["validation"], ledger[key]["rounding"])]
        self.assertTrue(off, "the stand-in collection is no copy of the draft")
        for key in off:
            self.assertIn(f"| `{key}` |", part)
        listed = [line for line in part.splitlines() if line.startswith("| `")]
        self.assertEqual(len(listed), len(off))
        self.assertIn(f"{len(held) - len(off)} of {len(held)} numbers that are stated on held-out entries", part)

    def test_a_build_step_without_a_kept_job_is_bound_by_its_run_of_record(self):
        entries = {item["id"]: item for item in self.records[rd.VERDICTS_FILE]["entries"]}
        bound = json.loads((self.out / "tree" / "bound.json").read_text(encoding="ascii"))
        self.assertIn("i03-spark-ecf8-20261210T125139Z", bound["B3"]["runs"])
        for name in ("X12", "X13", "X14"):
            self.assertIn("i10-spark-ecf8-20261212T024328Z", bound[name]["runs"], name)
        self.assertTrue([name for name in bound["X12"]["inputs"] if name.endswith("i10-spark-ecf8-20261212T024328Z/summary.txt")])
        # The run of I-12 is of the station: the Spark does not hold it, and the entry says so by its name.
        said = " ".join(entries["X17"]["said"])
        self.assertIn("the run i12-ai-ran-foundry-20261212T191044Z is not on this host", said)
        every = " ".join(text for item in entries.values() for text in item["said"])
        for step in ("i03", "i10", "i12"):
            self.assertNotIn(f"the run {step} is not on this host", every)

    def test_a_sentence_without_a_number_takes_the_verdict_of_the_rows_it_rests_on(self):
        entries = {item["id"]: item for item in self.records[rd.VERDICTS_FILE]["entries"]}
        resting = [entry for entry in self.ledger["entries"] if entry["reader"] == "rests_on"]
        self.assertEqual(sorted(entry["id"] for entry in resting), ["A3", "Q4"])
        for entry in resting:
            target = entry["note"].replace("rests on", "").strip()
            mine, held = entries[entry["id"]], entries[target]
            self.assertEqual(mine["verdict"], held["verdict"], entry["id"])
            self.assertEqual(mine["inputs"], held["inputs"], entry["id"])
            self.assertIn("The tool reads no prose", mine["reason"])
        # An entry that rests on one without a verdict has none either, and says which.
        made = [{"id": "A3", "verdict": "confirmed", "reason": None, "inputs": []},
                {"id": "L3", "verdict": None, "reason": "x.json is not there", "inputs": []}]
        ledger = {"entries": [{"id": "A3", "reader": "rests_on", "note": "rests on L3"}, {"id": "L3", "reader": "context_arms"}]}
        tool.rests_on(ledger, made, {})
        self.assertIsNone(made[0]["verdict"])
        self.assertIn("rests on the entry L3, which has no verdict", made[0]["reason"])

    def test_the_comparisons_are_those_of_the_frozen_record_and_no_others(self):
        findings = self.records[rd.FINDINGS_FILE]
        self.assertEqual(findings["declared"], {"comparisons": 141, "stated": 178})
        self.assertEqual((findings["formed"]["comparisons"], findings["formed"]["stated"]), (141, 178))
        self.assertNotIn("not formed", findings["formed"]["by_decision"])
        declared = [comparison["id"] for comparison in json.loads(
            (self.tree / double.RECORDS / ws.PROTOCOL_FILE).read_text(encoding="ascii"))["comparisons"]]
        self.assertEqual(sorted({item["id"] for item in findings["findings"]}), sorted(declared))
        allowed = {"difference", "none", "descriptive", "described", "blocked", "stated without an interval",
                   "stated by the area under the curve", "below the spread of a fit"}
        self.assertLessEqual(set(findings["formed"]["by_decision"]), allowed)
        self.assertEqual(findings["protocol_seal"], self.records[rd.METRICS_FILE]["protocol"]["seal"])

    def test_every_file_of_a_unit_is_held_against_the_index(self):
        bound = self.records[rd.BINDING_FILE]["bound"]
        self.assertEqual(bound["differ"], [])
        self.assertGreater(bound["in_the_index"], 500)
        self.assertEqual(bound["same"], bound["in_the_index"])
        names = self.records[rd.BINDING_FILE]["files"]
        self.assertFalse([name for name in names if name.startswith("/")], "a file is named as a record names it")

    def test_a_reduction_run_twice_is_the_same_byte_for_byte(self):
        second = self.scratch / "second"
        status, said = run(self.tree, "all", "--write", "--unheld", "--into", str(second), "--count", "200")
        self.assertEqual(status, 0, said)
        for name in tool.COMPARED + ("notes.json", ws.CLAIMS_FILE, "bound.json"):
            self.assertEqual((self.out / "tree" / name).read_bytes(), (second / "tree" / name).read_bytes(), name)
        for name in ("notes.md", "numbers.tex", "not_claimed.md", "tables/table_1.tex", "tables/table_5.csv",
                     "figure_2.csv", "published.tex"):
            self.assertEqual((self.out / tool.NOTES_DIR / name).read_bytes(), (second / tool.NOTES_DIR / name).read_bytes(),
                             name)
        for name in tool.COMPARED:
            text = (self.out / "tree" / name).read_text(encoding="ascii")
            self.assertNotIn(str(self.scratch), text, f"{name} holds no path of this host")

    def test_the_recipes_write_five_tables_and_the_figure_with_a_record_each(self):
        records = {item["id"]: item for item in self.records[rd.FIGURES_FILE]["records"]}
        self.assertEqual(sorted(records), ["figure_1", "figure_2", "published", "table_1", "table_2", "table_3", "table_4",
                                           "table_5"])
        self.assertEqual(records["figure_1"]["outputs"], {}, "Figure 1 is the owner's and is drawn outside the tree")
        notes = self.out / tool.NOTES_DIR
        for name, item in records.items():
            self.assertEqual(item["schema"], rd.FIGURE_SCHEMA)
            for file, sha256 in item["outputs"].items():
                if sha256 is not None:
                    self.assertEqual(rec.file_sha256(notes / file), sha256, file)
        self.assertEqual(records["figure_2"]["width_in"], 7.16)
        vector = records["figure_2"]["outputs"]["figure_2.pdf"]
        if importlib.util.find_spec("matplotlib") is None:
            self.assertIsNone(vector, "a host without the plotting library writes the data and the caption alone")
        else:
            self.assertTrue(ws.SHA256.match(vector))
            self.assertEqual((notes / "figure_2.pdf").read_bytes()[:5], b"%PDF-")
        for number in range(1, 6):
            text = (notes / f"tables/table_{number}.tex").read_text(encoding="ascii")
            self.assertIn("\\begin{tabular}", text)
            self.assertIn("\\caption{", text)

    def test_the_notes_say_what_changes_and_nothing_of_the_state_of_a_host(self):
        notes = self.out / tool.NOTES_DIR
        text = (notes / "notes.md").read_text(encoding="ascii")
        for heading in ("## Summary", "## The open items of the draft", "## What changes in the text, in the order of the "
                        "draft", "## The sentences, cells and captions to change, in the order of the draft",
                        "## The findings: the comparisons of the frozen protocol"):
            self.assertIn(heading, text)
        for entry in self.ledger["entries"]:
            self.assertIn(f"### {entry['id']}: ", text)
        numbers = self.records[rd.METRICS_FILE]["numbers"]
        moved = [key for key, found in numbers.items() if found["verdict"] in ("corrected", "rebased")]
        self.assertTrue(moved)
        table = text.split("## What changes in the text")[1].split("## The sentences")[0]
        for key in moved:
            self.assertIn(f"| `{key}` |", table)
        exported = "".join((notes / name).read_text(encoding="ascii") for name in
                           ("notes.md", "not_claimed.md", "numbers.tex", "figure_2.tex", "published.tex")
                           + tuple(f"tables/table_{number}.tex" for number in range(1, 6)))
        for word in ("quiet", "edge compute", "as it was"):
            self.assertNotIn(word, exported.lower(), "the text does not discuss the state of the Spark in its session")
        # A denominator stands behind a count and behind nothing else, and no range loses a minus sign to a dash.
        for line in table.splitlines():
            if ".auc` |" in line or "_us` |" in line or "_percent` |" in line:
                self.assertNotIn(" of ", line.split("|")[5], line)
        self.assertNotIn("---", (notes / "numbers.tex").read_text(encoding="ascii"))
        listed = (notes / "not_claimed.md").read_text(encoding="ascii")
        self.assertEqual(listed.count("\n- "), len(rd.NOT_CLAIMED) - len(rd.NOT_CLAIMED_RECORD_ONLY))
        self.assertIn(rd.NOT_CLAIMED_RECORD_ONLY[0], self.records[ws.CLAIMS_FILE]["not_claimed"])
        macros = (notes / "numbers.tex").read_text(encoding="ascii")
        self.assertIn("\\newcommand{\\ws}", macros)
        self.assertNotIn("{repository}", macros)
        manifest = json.loads((notes / "manifest.json").read_text(encoding="ascii"))
        self.assertEqual(manifest["files"]["notes.md"], self.records["notes.json"]["files"]["notes.md"])

    def test_the_claim_map_binds_every_entry_of_the_ledger(self):
        claims = self.records[ws.CLAIMS_FILE]
        self.assertEqual(claims["status"], "frozen")
        names = {entry["id"]: entry for entry in claims["entries"]}
        for entry in self.ledger["entries"]:
            held = names[rd.claim_id(entry["id"])]
            self.assertEqual(held["state"], "bound", entry["id"])
            self.assertTrue(all(ws.SHA256.match(value) for value in held["inputs_sha256"].values()), entry["id"])
        self.assertEqual(sum(1 for name in names if name.startswith("table.e.")), 6)
        self.assertNotIn("ms.footnote_1", names, "the footnote on the dataset is bound behind the upload")
        protocol = json.loads((self.tree / double.RECORDS / ws.PROTOCOL_FILE).read_text(encoding="ascii"))
        ws.check_claims(claims, protocol)

    def test_the_footnote_on_the_dataset_is_bound_to_the_record_of_the_upload(self):
        tree = double.tree(self.scratch / "published")
        shutil.copytree(self.tree / "results", tree / "results")
        shutil.copytree(self.tree / "data", tree / "data")
        for name in ("dataset_index.jsonl", "campaign_summary.json"):
            shutil.copyfile(self.tree / double.RECORDS / name, tree / double.RECORDS / name)
        status, said = run(tree, "publication")
        self.assertEqual(status, 1, said)
        self.assertIn("stays the owner's", said[-1])
        words = ("publication", "--address", "https://example.org/datasets/ws", "--version", "2", "--date", "2026-12-20")
        status, said = run(tree, *words, "--write")
        self.assertEqual(status, 2, said)
        self.assertIn("--manifest FILE", said[-1])
        manifest = self.scratch / "MANIFEST.sha256"
        manifest.write_text("b" * 64 + "  ws-w1-part-00.tar\n" + "c" * 64 + "  ws-w1-part-01.tar\n", encoding="ascii")
        status, said = run(tree, *words, "--manifest", str(manifest), "--write")
        self.assertEqual(status, 0, said)
        self.assertIn("footnote 1 of the manuscript: Dataset: https://example.org/datasets/ws (version 2", said[-2])
        record = json.loads((tree / rd.MANUSCRIPT_DIR / rd.PUBLICATION_FILE).read_text(encoding="ascii"))
        self.assertEqual(record["dataset_index_sha256"], rec.file_sha256(tree / double.RECORDS / "dataset_index.jsonl"))
        out = self.scratch / "published-out"
        status, said = run(tree, "all", "--write", "--unheld", "--into", str(out), "--count", "50")
        self.assertEqual(status, 0, said)
        claims = json.loads((out / "tree" / ws.CLAIMS_FILE).read_text(encoding="ascii"))
        footnote = next(entry for entry in claims["entries"] if entry["id"] == "ms.footnote_1")
        self.assertEqual((footnote["state"], footnote["runs"]), ("bound", ["dataset:2"]))
        # An index that is not the one that was packed: the footnote would name another dataset.
        with open(tree / double.RECORDS / "dataset_index.jsonl", "a", encoding="ascii") as handle:
            handle.write("\n")
        status, said = run(tree, "publication")
        self.assertEqual(status, 2, said)
        self.assertIn("was packed from the index", said[-1])

    def test_a_file_with_other_bytes_than_the_index_names_is_named(self):
        tree = double.tree(self.scratch / "changed")
        shutil.copytree(self.tree / "results", tree / "results")
        shutil.copytree(self.tree / "data", tree / "data")
        for name in ("dataset_index.jsonl", "campaign_summary.json"):
            shutil.copyfile(self.tree / double.RECORDS / name, tree / double.RECORDS / name)
        score = sorted((tree / "results").glob("infocom_ws/*/hosts/*/units/pusch-20/job/*/decide/*/*.json"))[1]
        score.write_text(json.dumps(json.loads(score.read_text(encoding="ascii")), indent=3) + "\n", encoding="ascii")
        out = self.scratch / "changed-out"
        status, said = run(tree, "reduce", "--write", "--unheld", "--into", str(out), "--count", "50")
        self.assertEqual(status, 0, said)
        differ = json.loads((out / "tree" / rd.BINDING_FILE).read_text(encoding="ascii"))["bound"]["differ"]
        self.assertEqual(len(differ), 1)
        self.assertTrue(differ[0].endswith(score.name))
        self.assertTrue([line for line in said if "another hash than the index names" in line])

    def test_a_record_that_a_host_does_not_hold_is_named_and_the_rest_is_reduced(self):
        tree = double.tree(self.scratch / "short")
        shutil.copytree(self.tree / "results", tree / "results")
        shutil.copytree(self.tree / "data", tree / "data")
        for name in ("dataset_index.jsonl", "campaign_summary.json"):
            shutil.copyfile(self.tree / double.RECORDS / name, tree / double.RECORDS / name)
        gone = sorted((tree / "results").glob("infocom_ws/*/hosts/*/units/*/job/**/stage_fidelity.json"))
        self.assertTrue(gone)
        for path in gone:
            path.unlink()
        status, said = run(tree, "probe")
        self.assertEqual(status, 0)
        text = "\n".join(said)
        self.assertIn("probe: block fidelity: not read:", text)
        self.assertIn("stage_fidelity.json", text)
        without = [line for line in said if ": no verdict: " in line]
        self.assertTrue(without)
        self.assertLess(len(without), 12, "one record that is not there costs the entries that read it, and no other")
        self.assertIn("141 of 141 comparisons would be formed", text)

    def test_the_reduction_of_record_is_held_to_its_order(self):
        tree = double.tree(self.scratch / "order")
        # The slot of the reduction holds no hash yet: nothing is reduced.
        status, said = run(tree, "reduce", "--write")
        self.assertEqual(status, 2)
        self.assertIn("slot --write", " ".join(said))
        self.assertFalse((tree / rd.MANUSCRIPT_DIR / rd.METRICS_FILE).exists())
        before = ws.frozen_sha256(json.loads((tree / double.RECORDS / ws.PROTOCOL_FILE).read_text(encoding="ascii")))
        self.assertEqual(run(tree, "slot")[0], 1)
        status, said = run(tree, "slot", "--write")
        self.assertEqual(status, 0, said)
        protocol = json.loads((tree / double.RECORDS / ws.PROTOCOL_FILE).read_text(encoding="ascii"))
        self.assertEqual(ws.frozen_sha256(protocol), before, "filling a declared slot is no new version")
        self.assertEqual((protocol["reduction"]["path"], protocol["reduction"]["sha256"]),
                         (tool.SLOT_PATH, tool.code_sha256(tree)))
        self.assertEqual(run(tree, "slot")[0], 0)
        freeze = json.loads((tree / double.RECORDS / cp.FREEZE_FILE).read_text(encoding="ascii"))
        for name, sha256 in freeze["records"].items():
            self.assertEqual(rec.file_sha256(tree / double.RECORDS / name), sha256, name)
        # A ledger that Git does not hold as it is: no count on a held-out entry is formed.
        status, said = run(tree, "reduce", "--write", asks=double.Git(changed=" M experiments/infocom_ws/manuscript/ledger.json"))
        self.assertEqual(status, 2)
        self.assertIn("is committed before a count on a held-out entry is formed", " ".join(said))
        # A file of the reduction that changed behind the slot: the slot names another reduction.
        with open(tree / "figures/infocom_ws/recipes.py", "a", encoding="ascii") as handle:
            handle.write("\n# a later edit\n")
        status, said = run(tree, "reduce", "--write")
        self.assertEqual(status, 2)
        self.assertIn("the files of the reduction have the hash", " ".join(said))

    def test_the_rebuild_puts_the_index_of_the_tree_in_place_of_a_pointer(self):
        # A clean checkout holds the pointer of the large file store where the tree holds the index. The rebuild
        # compares the hash that the pointer names and reads the index of the tree. The checkout and the second
        # reduction are stand-ins here: the gate of the driver's module runs both in a repository.
        index = self.tree / double.RECORDS / "dataset_index.jsonl"
        seen = {}

        class Asks(double.Git):
            oid = rec.file_sha256(index)

            def __call__(self, root, *words):
                if words[:2] == ("worktree", "add"):
                    clean = Path(words[3]) / double.RECORDS
                    clean.mkdir(parents=True)
                    (clean / "dataset_index.jsonl").write_text(
                        f"version https://git-lfs.github.com/spec/v1\noid sha256:{self.oid}\nsize 1\n", encoding="ascii")
                    return 0, ""
                return super().__call__(root, *words)

        def rerun(command, **more):
            clean = Path(command[1]).parents[1]
            seen.update(index=rec.file_sha256(clean / double.RECORDS / "dataset_index.jsonl"), command=command)
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        asks, said = Asks(), []
        args = tool.parser_of().parse_args(["evidence"])
        ctx = tool.Context(args, said.append, self.tree)
        self.assertEqual(tool.cmd_evidence(ctx, args, asks, rerun), 1, "the stand-in formed nothing: every record differs")
        self.assertEqual(seen["index"], Asks.oid)
        self.assertEqual(seen["command"][2:5], ["all", "--write", "--into"])
        self.assertIn(str(self.tree / "results" / "infocom_ws"), seen["command"])
        self.assertIn(("worktree", "remove"), [words[:2] for words in asks.asked])
        self.assertFalse((self.tree / rd.MANUSCRIPT_DIR / rd.REBUILD_FILE).exists(), "without --write nothing is written")
        seen.clear()
        asks.oid = "0" * 64
        self.assertEqual(tool.cmd_evidence(ctx, args, asks, rerun), 2)
        self.assertIn("git lfs pull", said[-1])
        self.assertEqual(seen, {}, "an index that the pointer does not name is not reduced")
        # A tree with uncommitted changes is not rebuilt.
        self.assertEqual(tool.cmd_evidence(ctx, args, double.Git(changed=" M Makefile"), rerun), 2)

    def test_a_rehearsal_writes_nothing_into_the_tree(self):
        self.assertEqual(run(self.tree, "all", "--write", "--unheld")[0], 2, "--unheld goes with --into")
        self.assertEqual(run(self.tree, "reduce", "--write", "--count", "50")[0], 2,
                         "the reduction of record takes the count of the protocol")
        self.assertFalse((self.tree / rd.MANUSCRIPT_DIR / rd.METRICS_FILE).exists())
        self.assertFalse((self.tree / "results/infocom_ws/w1/manuscript").exists())
        claims = json.loads((self.tree / double.RECORDS / ws.CLAIMS_FILE).read_text(encoding="ascii"))
        self.assertEqual(claims["status"], "draft", "a rehearsal binds nothing in the tree")

    def test_the_plan_of_the_tree_resolves_and_reads_no_record(self):
        said = []
        self.assertEqual(tool.main(["plan"], say=said.append, root=ROOT, asks=double.Git()), 0, said)
        text = "\n".join(said)
        self.assertIn("81 entries", text)
        self.assertIn("141 comparisons, stated 178 times", text)
        self.assertIn("2 figures and 5 tables", text)


class TreeTests(unittest.TestCase):
    """What the patch of the step adds to the tree."""

    def test_the_new_files_are_ascii_and_do_not_name_the_project(self):
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip().lower()
        self.assertTrue(name)
        for file in NEW_FILES:
            text = (ROOT / file).read_bytes()
            self.assertTrue(text.isascii(), file)
            if name != "ocudu-cuda-isac":
                self.assertNotIn(name.encode("ascii"), text.lower(), file)

    def test_the_slot_of_the_protocol_names_the_reduction_of_this_tree(self):
        protocol = json.loads((ROOT / double.RECORDS / ws.PROTOCOL_FILE).read_text(encoding="ascii"))
        self.assertEqual((protocol["reduction"]["path"], protocol["reduction"]["sha256"]),
                         (tool.SLOT_PATH, tool.code_sha256(ROOT)),
                         "a file of the reduction changed behind its slot: python scripts/ws_reduce.py slot --write")
        self.assertEqual(ws.frozen_sha256(protocol), protocol["seal"]["sha256"])
        freeze = json.loads((ROOT / double.RECORDS / cp.FREEZE_FILE).read_text(encoding="ascii"))
        self.assertEqual(protocol["seal"]["sha256"], freeze["seal"])
        for name, sha256 in freeze["runner"]["files"].items():
            self.assertEqual(rec.file_sha256(ROOT / name), sha256, f"{name} is held by the freeze")
        for name, sha256 in freeze["records"].items():
            self.assertEqual(rec.file_sha256(ROOT / double.RECORDS / name), sha256, name)

    def test_the_gate_of_the_step_names_what_the_tree_holds(self):
        gate = json.loads((ROOT / "experiments/infocom_ws/gates/i17.json").read_text(encoding="ascii"))
        self.assertEqual((gate["index"], gate["selector"], gate["accepts"]), (rd.INDEX, rd.SELECTOR, "ACCEPTED"))
        for name in gate["unit"] + [gate["driver"]["script"], gate["driver"]["config"], gate["driver"]["check_config"]]:
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertEqual((gate["build"], gate["built"], gate["deployed"], gate["driver"]["holds_host"]),
                         ([], False, False, False), "the gate launches nothing and builds nothing")


if __name__ == "__main__":
    unittest.main()
