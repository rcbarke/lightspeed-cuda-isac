#!/usr/bin/env python3
"""Implementation index I-20 unit gate (selector study_metrics): python tests/unit/test_ws_addendum_study.py -v

The addendum to protocol W version 1 frozen, collected, reduced and indexed, by the tools of the
step themselves (scripts/ws_addendum.py, scripts/ws_addendum_reduce.py and
src/ocudu_cuda_isac/evaluation/addendum.py) on the tree of tests/unit/ws_addendum_double.py,
which says what it stands in for and what it turns off.

  the tree       the declared study and the lists as the tree holds them, the files of the step
                 in ASCII, and no file of version 1 edited
  the rules      the pure rules of the module: a row that names another threshold than the
                 frozen one, a pair that mixes the two points, the rule of two fits, the readings
                 of the probe in their order, the view that the checker of I-19 reads of a
                 held-out row, and the archives
  the freeze     refused before a step of R1 is accepted, without a name, without the probe or
                 the word that leaves it out, and behind a held-out read; written once, with its
                 seal; a record whose seal is not the one it names and a study that changed
                 behind it are refused
  the collection refused without the frozen record; the unit of the suppressor on held-out
                 entries copies the frozen points and searches nothing; a failed attempt is a
                 line and the next start resumes; an executed attempt is never run again; the
                 state of the host is recorded at both ends; an entry whose validation scores
                 are not those of the job of I-18 has no row at a point of its own
  the reduction  every frozen comparison and every expectation; a row of version 1 with another
                 value than the reduction of record is named with both values; twice the same
                 bytes; the notes with every number, its file and its denominator
  the archives   two indexes held against the files; a file without a line, a line without its
                 file and the file of the checkpoint are refused; nothing is uploaded
"""

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import addendum as ad  # noqa: E402
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
from ocudu_cuda_isac.evaluation import trained_filter as tf  # noqa: E402
import ws_addendum as tool  # noqa: E402
import ws_addendum_reduce as reduce_tool  # noqa: E402

if np is not None:
    import srs_suppressor_double as suppressor_double  # noqa: E402
    import ws_addendum_double as double  # noqa: E402

NEW_FILES = (
    "baselines/aerial_isac_sdk/map_probe.py", "configs/integration/study_addendum.json",
    "configs/integration/study_addendum_check.json", "experiments/infocom_ws/addendum/README.md",
    "experiments/infocom_ws/addendum/study.json", "experiments/infocom_ws/addendum/suppressor/cells.jsonl",
    "experiments/infocom_ws/gates/i20.json", "scripts/ws_addendum_reduce.py",
    "src/ocudu_cuda_isac/evaluation/addendum.py", "tests/integration/study_addendum.py",
    "tests/unit/test_study_addendum_driver.py", "tests/unit/test_ws_addendum_sdk.py",
    "tests/unit/test_ws_addendum_study.py", "tests/unit/ws_addendum_double.py")
EDITED_FILES = ("docs/dev/DEVELOPMENT_PEER_REVIEW.md", "experiments/infocom_ws/addendum/lists.json",
                "scripts/ws_addendum.py", "tests/unit/test_srs_suppressor.py", "tests/unit/test_ws_addendum.py")
SUMMARY = "2026-12-16"


def refused(action, *errors):
    try:
        action()
    except (errors or (tool.AddendumError, ad.AddendumRecordError, reduce_tool.ReduceError, cp.CampaignError,
                       sp.SuppressorError)) as error:
        return str(error)
    return None


def reduce(world, *words, count=120):
    said = []
    status = reduce_tool.main(["--data", str(world.data), "--count", str(count), *words], root=world.root, say=said.append)
    return status, "\n".join(said)


def reduce_error(world, command="reduce"):
    """The reduction through its own function, so that a refusal is read as its error and not as a status."""
    ctx = reduce_tool.Context(reduce_tool.Places(world.root, data=world.data), 120, rows=command == "reduce")
    return refused(lambda: reduce_tool.COMMANDS[command](ctx, argparse.Namespace(), lambda text: None))


class Tree(unittest.TestCase):
    def test_the_declared_study_passes_its_checker_and_names_every_tool_of_the_step(self):
        study = tool.load_study(ROOT)
        self.assertEqual((study["index"], study["selector"], study["label"]), ("I-20", "study_metrics", "addendum"))
        self.assertEqual(sorted(item["kind"] for item in study["expectations"]), sorted(ad.KINDS))
        self.assertEqual(study["question"]["axes"], ["scene_geometry", "isac_architecture"])
        # The question is asked from what was measured: a starting point on each axis, each read from an expectation.
        points = study["question"]["starting_points"]
        self.assertEqual({item["axis"] for item in points}, set(study["question"]["axes"]))
        self.assertTrue({item["from"] for item in points} <= {item["id"] for item in study["expectations"]})
        for name in study["tools"]:
            self.assertTrue((ROOT / name).is_file(), name)
        for name in ("scripts/ws_addendum.py", "scripts/ws_addendum_reduce.py", "baselines/aerial_isac_sdk/map_probe.py",
                     "src/ocudu_cuda_isac/evaluation/addendum.py"):
            self.assertIn(name, study["tools"])

    def test_a_study_that_changes_a_field_of_the_protocol_or_reads_the_reserve_is_refused(self):
        study = tool.load_study(ROOT)
        for change, said in (
                (lambda made: made["protocol"].update(seal_16="0" * 16), "it changes no field of the protocol"),
                (lambda made: made["grading_group"].update(group="reserve"), "the group reserve is read by no run"),
                (lambda made: made["filter"]["points"].update(group="held_out"), "frozen on validation negatives"),
                (lambda made: made["expectations"].pop(), "one expectation of each kind"),
                (lambda made: made["question"]["starting_points"][0].update({"from": "e0-none"}),
                 "a starting point on each of its axes"),
                (lambda made: made["question"]["starting_points"].pop(0), "a starting point on each of its axes"),
                (lambda made: made["expectations"][0]["criterion"].pop("said"), "the criterion that a held-out row"),
                (lambda made: made["archives"]["roots"][0].update(path="/etc"), "by a path below the tree"),
                (lambda made: made["decision"].update(resampling="another"), "the rule of the protocol")):
            made = copy.deepcopy(study)
            change(made)
            self.assertIn(said, refused(lambda made=made: ad.check_study(made)) or "")

    def test_the_lists_hold_both_units_and_the_cells_of_both_steps(self):
        lists, counts = tool.load_lists(ROOT / tool.LISTS_FILE)
        self.assertEqual([unit["id"] for unit in lists["units"]], list(ad.UNITS.values()))
        self.assertEqual(counts["by_list"]["dataset"]["built"], 2)
        unit = lists["units"][1]
        self.assertEqual([step["adapter"] for step in unit["steps"]], ["neuralmti"] * 4)
        self.assertEqual([name for step in unit["steps"] for name in step["stages"]],
                         ["set", "occasions", "export", "traces", "shipped", "points", "detect", "timing", "oracle", "rows",
                          "map"])
        # The map behind the network is read behind the rows, by a step of its own, and its launches have their records.
        self.assertEqual(unit["steps"][3]["stages"], [tool.MAP_STAGE])
        self.assertIn("map/*/*/*/run.json", [item["glob"] for item in unit["records"]])
        cells = tool.all_cells(ROOT, tool.load_study(ROOT))
        self.assertEqual({index: len(found) for index, found in cells.items()}, {"I-18": 40, "I-19": 8})
        self.assertEqual(sorted(unit["covers"][0]["ids"]), sorted(cell["id"] for cell in cells["I-19"]))
        # The planned cells of F15 are the lines that the module of I-19 forms, and their hash is that of its page.
        self.assertTrue(cp.file_sha256(ROOT / tool.CELL_FILES["I-19"]).startswith("2b2f6fd62496b740"))

    def test_a_cell_of_f15_is_held_to_the_study_of_its_step_and_the_command_of_a_launch_names_this_tool(self):
        study = tool.load_study(ROOT)
        families = tool.ws.families_of(tool.ws.Records(ROOT / tool.RECORDS).protocol)
        self.assertIn("is held to the study of I-19", refused(lambda: tool.load_cells(ROOT / tool.CELL_FILES["I-19"], families)))
        lists, _ = tool.load_lists(ROOT / tool.LISTS_FILE)
        words = tool.launch_words(lists["units"][1], 2, Path("results/infocom_ws/a1/hosts/unit-a"), "bbea9c4d8c3cad00" + "1" * 48)
        self.assertEqual(words[:7], ["python", "scripts/ws_addendum.py", "stage", "--unit", "neuralmti-100", "--step", "2"])
        self.assertEqual(words[-4:], ["--entries", "held_out", "--protocol", "bbea9c4d8c3cad00"])
        self.assertIsNotNone(study)

    def test_the_step_edits_no_file_that_version_1_holds_by_hash_and_writes_ascii(self):
        protocol = tool.ws.Records(ROOT / tool.RECORDS).protocol
        held = dict(protocol["runner"]["files"])
        for name, sha256 in held.items():
            self.assertEqual(cp.file_sha256(ROOT / name), sha256, name)
        self.assertEqual(cp.file_sha256(ROOT / tool.RECORDS / cp.LISTS_FILE), protocol["campaign"]["lists"]["sha256"])
        self.assertTrue(tool.seal_of(ROOT).startswith(tool.SEAL_OF_VERSION_1))
        for name in NEW_FILES + EDITED_FILES:
            self.assertTrue((ROOT / name).is_file(), name)
            self.assertTrue((ROOT / name).read_bytes().isascii(), name)
            self.assertFalse(set(NEW_FILES + EDITED_FILES) & set(held), "a file of the runner of version 1 was edited")

    def test_the_gate_file_names_files_of_this_tree(self):
        gate = json.loads((ROOT / "experiments/infocom_ws/gates/i20.json").read_text(encoding="ascii"))
        self.assertEqual((gate["index"], gate["selector"], gate["accepts"]), ("I-20", "study_metrics", "ACCEPTED"))
        for name in gate["unit"] + [gate["driver"]["script"], gate["driver"]["config"], gate["driver"]["check_config"]]:
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertFalse(gate["driver"]["holds_host"])


class Rules(unittest.TestCase):
    """What the module decides without a file, a process or a clock."""

    def record(self):
        point = {"schema": tf.POINT_SCHEMA, "label": tf.LABEL, "channel_filter": "ai_tukey_filter", "group": "validation",
                 "artifact": {"seed": "seed-1", "id": "ws-100-cnn-o2-s1", "sha256": "a" * 64},
                 "threshold": {"logit": 0.75, "allowed": 1, "exceeding": 1, "negatives": 100, "target_false_alarm": 0.01},
                 "read": {"negatives": 100, "positives": 0}}
        return {"filter": {"points": {"ai_tukey_filter": {"seed-1": point}}, "points_of_version_1": {}}}

    def test_a_row_that_names_another_threshold_than_the_frozen_one_is_refused(self):
        record = self.record()
        row = {"id": "f9", "channel_filter": "ai_tukey_filter", "seed": "seed-1", "point": "own_point", "threshold": 0.75}
        self.assertIsNone(ad.threshold_refusal(row, record))
        self.assertIn("names the threshold 0.8, and the record of the addendum froze 0.75",
                      ad.threshold_refusal(dict(row, threshold=0.8), record))
        self.assertIn("freezes no point of ai_tukey_filter for seed-2", ad.threshold_refusal(dict(row, seed="seed-2"), record))
        self.assertIn("freezes no point of identity_filter", ad.threshold_refusal(dict(row, channel_filter="identity_filter"),
                                                                                    record))

    def test_no_pair_mixes_the_thresholds_of_version_1_with_a_point_of_its_own(self):
        first, second = {"id": "a", "point": "version_1"}, {"id": "b", "point": "own_point"}
        self.assertIn("no pair mixes the thresholds of version 1 with a point of a filter of its own",
                      ad.mixed_points(first, second))
        self.assertIsNone(ad.mixed_points(first, dict(second, point="version_1")))

    def test_a_difference_of_two_filters_is_claimed_only_beyond_the_spread_of_two_fits(self):
        found = {"decision": "difference", "why": "the interval excludes zero"}
        self.assertEqual(ad.claim_with_fits(found, [0.2, 0.3, 0.25], 0.1, {"package": 2})["decision"], "difference")
        self.assertEqual(ad.claim_with_fits(found, [0.2, 0.05, 0.25], 0.1, {"package": 2})["decision"], "none")
        one = ad.claim_with_fits(found, [0.2, 0.3], None, {"package": 1})
        self.assertEqual(one["decision"], "stated, one fit")
        self.assertIn("is stated and not claimed", one["why"])
        self.assertEqual(ad.claim_with_fits({"decision": "none"}, [0.0], None, {})["decision"], "none")
        rows = [{"detected": 40, "target_present": 48}, {"detected": 44, "target_present": 48}]
        self.assertAlmostEqual(ad.fits_spread(rows, [dict(rows[0], detected=46), rows[1]]), 6 / 48)
        self.assertIsNone(ad.fits_spread(rows, []))

    def test_a_reading_of_the_probe_is_the_first_that_holds(self):
        cell = {"evaluated": False}
        base = {"after": {"not_numbers": 0, "peak_over_median_db": 30.0}, "observations": {"whole_map": 0},
                "detector": {"strongest_cell": cell}}
        self.assertEqual(ad.probe_reading(base, 1.0), "outside_the_evaluated_band")
        self.assertEqual(ad.probe_reading(dict(base, detector={"strongest_cell": {"evaluated": True}}), 1.0),
                         "below_the_threshold")
        self.assertEqual(ad.probe_reading(dict(base, observations={"whole_map": 2}), 1.0), "above_the_threshold")
        self.assertEqual(ad.probe_reading(dict(base, after={"not_numbers": 0, "peak_over_median_db": 0.5}), 1.0), "blank")
        self.assertEqual(ad.probe_reading(dict(base, after={"not_numbers": 3, "peak_over_median_db": None}), 1.0), "no_numbers")
        found = ad.probe_separation([40.0, 39.0, None], [6.0, 5.0])
        self.assertEqual((found["area_under_curve"], found["target_present"], found["target_absent"]), (1.0, 2, 2))

    def map_lines(self, entries=8, kept=False, drift=False):
        """Lines of one condition of a run of the map: every entry with two decided intervals of each class.

        Before the network a target stands clear of the floor. Behind it the level of a target is
        lowered into the levels of the intervals without one, or, with kept, both are lowered
        alike. Under drift both classes hold a residue of the same levels, before and behind.
        """
        lines = []
        for number in range(entries):
            for interval in (8, 9):
                for label in (1, 0):
                    if drift:
                        before = 26.0 + 0.4 * ((3 * number + 5 * label) % entries) + 0.01 * interval
                        behind = before - 12.0
                    else:
                        before = (21.0 if label else 5.0) + 0.1 * number + 0.01 * interval
                        behind = before - 3.0 if kept else \
                            (2.0 + 0.6 * number if label else 2.3 + 0.26 * number) + 0.01 * interval
                    lines.append({"episode_id": f"ep-{number:02d}", "case": "p" if label else "n", "label": label,
                                  "interval": interval, "region_before_db": before, "region_after_db": behind})
        return lines

    def test_the_separation_of_the_map_is_formed_with_no_detector_and_with_the_resampling_of_the_protocol(self):
        sampling = {"unit": "episode", "seed": 20261209, "count": 300, "confidence": 0.95}
        lines = self.map_lines()
        found = ad.map_separation(lines, sampling)
        before, behind, apart = (found[key] for key in ("before_the_network", "behind_the_network", "behind_minus_before"))
        self.assertEqual((before["area_under_curve"], before["target_present"], before["target_absent"]), (1.0, 16, 16))
        # Of the 64 pairs of an entry with a target and one without, 44 stay ordered behind the network.
        self.assertAlmostEqual(behind["area_under_curve"], 44.0 / 64.0)
        self.assertAlmostEqual(apart["difference"], behind["area_under_curve"] - 1.0)
        self.assertEqual((apart["entries"], apart["paired"]), (8, True))
        self.assertLessEqual(apart["interval"][0], apart["difference"])
        self.assertLess(apart["interval"][1], 0.0)
        self.assertEqual(found["decision"], "difference")
        self.assertEqual(before["interval"], [1.0, 1.0])
        # The same lines and the same seed form the same intervals, and an entry with one class enters no resample.
        self.assertEqual(ad.map_separation(lines, sampling), found)
        alone = lines + [dict(lines[0], episode_id="ep-alone", label=1)]
        self.assertEqual(ad.map_separation(alone, sampling)["behind_minus_before"]["entries"], 8)
        # Under a residue that both classes hold, neither map separates and no difference is claimed.
        drift = ad.map_separation(self.map_lines(drift=True), sampling)
        self.assertEqual(drift["before_the_network"]["area_under_curve"], 0.5)
        self.assertEqual(drift["behind_minus_before"]["difference"], 0.0)
        self.assertEqual(drift["decision"], "none")
        empty = ad.map_separation([], sampling)
        self.assertEqual((empty["behind_minus_before"]["interval"], empty["decision"]), (None, "no interval"))

    def map_metrics(self, clean=None, drift=None, outside=64, above=0):
        """The part of the metrics that the three expectations of the map read, with the separation of each condition."""
        sampling = {"unit": "episode", "seed": 20261209, "count": 300, "confidence": 0.95}
        readings = dict({name: 0 for name in ad.PROBE_READINGS}, outside_the_evaluated_band=outside,
                        above_the_threshold=above, below_the_threshold=64 - outside - above)
        run = {"state": "ran", "reason": None, "intervals": 64, "readings": readings,
               "detector": {"evaluated_path_m": [57.3, 72.0]},
               "strongest_cell": {"evaluated": 64 - outside, "of": 64, "path_m": [0.0, 4.9, 18.3]},
               "separation": {"as_estimated": ad.map_separation(clean or self.map_lines(), sampling),
                              "rx_drift": ad.map_separation(drift or self.map_lines(drift=True), sampling)}}
        row = {"id": "f15-sdk-svd-drift-shipped", "state": "decided",
               "detection": {"target_present": {"detected": 58, "of": 64}, "target_absent": {"alerts": 55, "of": 64}}}
        return {"suppressor": {"map": {"runs": {"as_shipped": run}},
                               "rows": [row, {"id": "f15-sdk-svd-drift-point", "state": "blocked"}]}}

    def verdict_of(self, kind, metrics):
        study = tool.load_study(ROOT)
        item = next(item for item in study["expectations"] if item["kind"] == kind)
        return ad.expectations_of({"expectations": [item]}, metrics, [])[0]

    def test_a_count_of_zero_is_read_with_the_cells_that_the_detector_evaluates(self):
        found = self.verdict_of("detector_window", self.map_metrics())
        self.assertEqual(found["verdict"], "confirmed")
        self.assertIn("as_shipped: 64 outside_the_evaluated_band of 64", found["why"])
        self.assertIn("path lengths of 57.3 to 72.0 m", found["why"])
        self.assertIn("the strongest cell outside zero Doppler lies at 0.0 to 18.3 m", found["why"])
        self.assertEqual(found["measured"]["as_shipped"]["outside_the_evaluated_band_share"], 1.0)
        # An observation, or a share of intervals whose strongest cell the detector did evaluate, refines it.
        self.assertEqual(self.verdict_of("detector_window", self.map_metrics(outside=63, above=1))["verdict"], "refined")
        self.assertEqual(self.verdict_of("detector_window", self.map_metrics(outside=40))["verdict"], "refined")
        self.assertEqual(self.verdict_of("detector_window", {"suppressor": {"map": None}})["verdict"], "not measured")
        blocked = {"suppressor": {"map": {"runs": {"as_shipped": {"state": "blocked", "reason": "status 1"}}}}}
        self.assertEqual(self.verdict_of("detector_window", blocked)["measured"], {"as_shipped": "status 1"})

    def test_what_the_network_leaves_of_a_mover_is_stated_with_no_detector_and_a_gain_is_not_confirmed(self):
        found = self.verdict_of("map_separability", self.map_metrics())
        self.assertEqual(found["verdict"], "confirmed")
        self.assertIn("It asks nothing of a detector, and it is no detection", found["why"])
        self.assertEqual(found["measured"]["as_estimated"]["before_the_network"]["area_under_curve"], 1.0)
        self.assertEqual(found["measured"]["rx_drift"]["behind_minus_before"]["difference"], 0.0)
        # The network leaves the separation as it was: the declared bounds are not all met, and nothing is claimed.
        kept = self.verdict_of("map_separability", self.map_metrics(clean=self.map_lines(kept=True)))
        self.assertEqual(kept["verdict"], "refined")
        self.assertIn("the declared bounds are not all met", kept["why"])
        # Behind the network the statistic separates better under a condition: the expectation is not confirmed.
        raised = [dict(line, region_after_db=line["region_after_db"] + (9.0 if line["label"] else 0.0))
                  for line in self.map_lines(drift=True)]
        gain = self.verdict_of("map_separability", self.map_metrics(drift=raised))
        self.assertEqual(gain["verdict"], "not confirmed")
        self.assertIn("separates better under rx_drift", gain["why"])
        self.assertEqual(self.verdict_of("map_separability", {"suppressor": {"map": None}})["verdict"], "not measured")

    def test_the_classical_chain_under_the_drift_is_read_from_its_row_as_shipped(self):
        found = self.verdict_of("classical_under_drift", self.map_metrics())
        self.assertEqual((found["verdict"], found["measured"]["alerts"], found["measured"]["row_at_its_point"]),
                         ("confirmed", 55, "blocked"))
        self.assertIn("alerts on 55 of 64 decided held-out intervals without a target", found["why"])
        self.assertIn("has no operating point under that drift", found["why"])
        metrics = self.map_metrics()
        metrics["suppressor"]["rows"][0]["detection"]["target_absent"]["alerts"] = 3
        self.assertEqual(self.verdict_of("classical_under_drift", metrics)["verdict"], "refined")
        metrics["suppressor"]["rows"][0]["state"] = "blocked"
        self.assertEqual(self.verdict_of("classical_under_drift", metrics)["verdict"], "not measured")

    def test_a_record_of_the_map_is_one_of_held_out_entries_that_grades_nothing_with_a_line_for_every_interval(self):
        readings = dict({name: 0 for name in ad.PROBE_READINGS}, outside_the_evaluated_band=2)
        made = {"schema": ad.MAP_SCHEMA, "label": "addendum", "graded": False, "group": "held_out",
                "checkpoint_sha256": "c" * 64,
                "runs": {"as_shipped": {"state": "ran", "reason": None, "intervals": 2, "readings": readings,
                                        "lines": [{"label": 1}, {"label": 0}]},
                         "ta_window_median": {"state": "blocked", "reason": "the probe ended with status 1"}}}
        made["sha256"] = ad.sha256_of(made)
        self.assertIs(ad.check_map(made, "c" * 64), made)
        self.assertIn("another checkpoint", refused(lambda: ad.check_map(made, "d" * 64)))
        for change, said in ((dict(group="validation"), "of held_out entries under the label addendum"),
                             (dict(graded=True), "grades nothing"),
                             (dict(schema=ad.PROBE_SCHEMA), f"no {ad.MAP_SCHEMA} record")):
            other = dict(made, **change)
            other["sha256"] = ad.sha256_of({key: value for key, value in other.items() if key != "sha256"})
            self.assertIn(said, refused(lambda other=other: ad.check_map(other)))
        short = copy.deepcopy(made)
        short["runs"]["as_shipped"]["lines"].pop()
        short["sha256"] = ad.sha256_of({key: value for key, value in short.items() if key != "sha256"})
        self.assertIn("to every decided interval, with its line", refused(lambda: ad.check_map(short)))
        self.assertIn("does not have the hash it names", refused(lambda: ad.check_map(dict(made, host="x"))))

    def test_a_probe_is_a_record_of_validation_entries_that_grades_nothing(self):
        made = {"schema": ad.PROBE_SCHEMA, "label": "addendum", "graded": False, "group": "validation",
                "checkpoint_sha256": "c" * 64,
                "runs": {"as_shipped": {"state": "ran", "reason": None, "intervals": 4,
                                        "readings": dict({name: 0 for name in ad.PROBE_READINGS}, blank=4)}}}
        made["sha256"] = ad.sha256_of(made)
        self.assertIs(ad.check_probe(made, "c" * 64), made)
        self.assertIn("another checkpoint", refused(lambda: ad.check_probe(made, "d" * 64)))
        for change, said in ((dict(group="held_out"), "it reads no held-out entry and grades nothing"),
                             (dict(graded=True), "grades nothing")):
            other = dict(made, **change)
            other["sha256"] = ad.sha256_of({key: value for key, value in other.items() if key != "sha256"})
            self.assertIn(said, refused(lambda other=other: ad.check_probe(other)))
        self.assertIn("does not have the hash it names", refused(lambda: ad.check_probe(dict(made, mode="x"))))

    def test_the_archives_are_split_at_the_size_of_the_owner_and_hold_no_checkpoint(self):
        lines = [{"file": f"a/{index}", "bytes": 40, "sha256": f"{index}" * 64} for index in range(5)]
        made = ad.archive_names(lines, 100, lambda line: "unit")
        self.assertEqual({name: len(held) for name, held in made.items()}, {"unit": 2, "unit-part2": 2, "unit-part3": 1})
        self.assertIn("a file is never split", refused(lambda: ad.archive_names([dict(lines[0], bytes=101)], 100,
                                                                              lambda line: "unit")))
        files = {line["file"]: line["bytes"] for line in lines}
        self.assertEqual(ad.archive_problems(lines, files), [])
        self.assertIn("a/9 lies in the directory of an archive and the index holds no line of it",
                      ad.archive_problems(lines, dict(files, **{"a/9": 1})))
        self.assertIn("the index holds a line of a/0, and the file is not on this host",
                      ad.archive_problems(lines, {name: size for name, size in files.items() if name != "a/0"}))
        self.assertIn("a/1 holds 41 bytes on this host and 40 in the index", ad.archive_problems(lines, dict(files, **{"a/1": 41})))
        for never in (["1" * 64], [".pt"]):
            held = lines + [{"file": "weights/neural_mti.pt", "bytes": 4, "sha256": "1" * 64}]
            found = ad.archive_problems(held, dict(files, **{"weights/neural_mti.pt": 4}), never)
            self.assertTrue(any("is in no archive: the checkpoint of the suppressor" in text for text in found), found)

    def test_a_freeze_behind_a_held_out_read_is_refused_by_the_rule(self):
        self.assertIsNone(ad.freeze_refusal(False, 0, []))
        self.assertIn("frozen already", ad.freeze_refusal(True, 0, []))
        self.assertIn("a freeze behind a held-out read is refused", ad.freeze_refusal(False, 1, []))
        self.assertIn("the job directory results/x", ad.freeze_refusal(False, 0, ["results/x"]))

    def test_the_timed_pair_is_stated_from_its_record_with_its_count_of_calls(self):
        def arm(median):
            return {"rows": [{"mode": mode, "calls": {"service_ns": {"p50": median, "p99": median + 9000}, "samples": 20,
                                                      "crc_failed": 0}} for mode in tf.TIMED_MODES]}
        pair = {"status": "executed", "control": "free_energy_filter", "entry": "ai_tukey_filter", "session": "s",
                "arms": {"free_energy_filter": arm(402000), "ai_tukey_filter": arm(514900)}}
        found = ad.timed_summary(pair)
        self.assertEqual((found["status"], found["calls"]), ("executed", 20))
        self.assertAlmostEqual(found["modes"]["stream"]["added_median_us"], 112.9)
        self.assertEqual(ad.timed_summary({"status": "blocked", "reason": "no engine"}),
                         {"status": "blocked", "reason": "no engine"})


@unittest.skipIf(np is None, "the doubles of the job of I-19 need NumPy")
class Flow(unittest.TestCase):
    """The step through its act on a copy: one tree, frozen, collected, reduced and indexed once."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="i20-unit-")
        cls.world = world = double.World(Path(cls.temporary.name) / "tree")
        try:
            cls.flow(world)
        except Exception:
            world.close()
            cls.temporary.cleanup()
            raise

    @classmethod
    def flow(cls, world):
        root, held = world.root, {}
        cls.held = held
        # ---- before the freeze
        held["run_without"] = refused(world.run)
        args = argparse.Namespace(unit=double.SUPPRESSOR_UNIT, step=1, job=root / "early", entries="held_out",
                                  protocol=tool.SEAL_OF_VERSION_1, host_held=True)
        held["stage_without"] = refused(lambda: tool.stage_unit(root, args, lambda text: None))
        held["reduce_without"] = reduce(world, "reduce")
        double.gates(root, world.study, failed=("I-19",))
        held["not_accepted"] = refused(world.freeze)
        double.gates(root, world.study)
        probe = root / tool.RUNS / "i20-probe-unit"
        shutil.move(probe, root / "probe-aside")
        held["without_probe"] = refused(world.freeze)
        shutil.move(root / "probe-aside", probe)
        held["without_a_name"] = refused(lambda: world.freeze(by=" "))
        record = probe / tool.PROBE_RECORD
        kept_probe = record.read_bytes()
        other = double.read(record)
        other["runs"]["another_run"] = other["runs"].pop("ta_window_median")
        other["sha256"] = ad.sha256_of({key: value for key, value in other.items() if key != "sha256"})
        double.write(record, other)
        held["another_probe"] = refused(world.freeze)
        record.write_bytes(kept_probe)
        lines = probe / "as_shipped.lines.jsonl"
        kept_lines = lines.read_bytes()
        lines.write_bytes(kept_lines.replace(b'"region_before_db": 6.0', b'"region_before_db": 60.0'))
        held["other_lines"] = refused(world.freeze)
        lines.write_bytes(kept_lines)
        early = world.host_dir() / "units" / double.UNIT / "job"
        early.mkdir(parents=True)
        held["behind_a_read"] = refused(world.freeze)
        shutil.rmtree(world.host_dir().parents[1])
        held["nothing_written"] = not (root / tool.RECORD_FILE).exists()
        # ---- the freeze
        cls.record, cls.frozen_said = world.freeze()
        held["twice"] = refused(world.freeze)
        held["probe_behind"] = refused(lambda: tool.probe(root, lambda text: None, True))
        path = root / tool.RECORD_FILE
        kept = path.read_bytes()
        double.write(path, dict(cls.record, frozen_by="Another"))
        held["another_seal"] = refused(world.run)
        path.write_bytes(kept)
        study = (root / tool.STUDY_FILE).read_bytes()
        (root / tool.STUDY_FILE).write_bytes(study.replace(b'"sinr_db_within": 1.0', b'"sinr_db_within": 9.0'))
        held["study_changed"] = refused(world.run)
        (root / tool.STUDY_FILE).write_bytes(study)
        # ---- the collection
        suppressor_double.LAUNCHED.clear()
        cls.stage_said = []
        out = root / double.STAGED / "held-out-job"
        world.suppressor.held_out(root, cls.record, world.kept, out, steps=(1, 2), said=cls.stage_said)
        held["map_before_rows"] = refused(lambda: world.suppressor.held_out(root, cls.record, world.kept, out, steps=(4,)))
        world.held_out = world.suppressor.held_out(root, cls.record, world.kept, out, said=cls.stage_said)
        launched = len(world.suppressor.probed)
        world.suppressor.held_out(root, cls.record, world.kept, out, steps=(4,))
        held["map_again"] = len(world.suppressor.probed) - launched
        cls.launched = [list(words) for words in suppressor_double.LAUNCHED]
        world.site.fail_at = (double.UNIT, 3)
        cls.first_said = []
        held["first"] = world.run(said=cls.first_said)
        world.site.fail_at = None
        cls.second_said = []
        held["second"] = world.run(said=cls.second_said)
        before = len(world.site.commands)
        cls.third_said = []
        held["third"] = world.run(said=cls.third_said)
        held["third_launched"] = len(world.site.commands) - before
        cls.lines = cp.read_lines(world.host_dir() / cp.CAMPAIGN_FILE)
        # ---- the reduction, twice, the notes and the indexes
        held["reduce"] = reduce(world, "reduce")
        out = root / reduce_tool.REDUCTION_DIR
        first = {name: (out / name).read_bytes() for name in (reduce_tool.METRICS_FILE, reduce_tool.FINDINGS_FILE)}
        held["reduce_again"] = reduce(world, "reduce")
        held["same_bytes"] = all((out / name).read_bytes() == data for name, data in first.items())
        cls.metrics, cls.findings = (double.read(out / name) for name in (reduce_tool.METRICS_FILE,
                                                                          reduce_tool.FINDINGS_FILE))
        held["notes"] = reduce(world, "notes")
        held["index"] = reduce(world, "index")
        held["check"] = reduce(world, "check")

    @classmethod
    def tearDownClass(cls):
        cls.world.close()
        cls.temporary.cleanup()

    # ---------------------------------------------------------------- the freeze
    def test_nothing_of_the_addendum_is_read_on_a_held_out_entry_before_the_freeze(self):
        self.assertIn("the addendum is not frozen", self.held["run_without"])
        self.assertIn("the addendum is not frozen", self.held["stage_without"])
        self.assertEqual(self.held["reduce_without"][0], 2)

    def test_the_freeze_is_refused_where_a_step_is_not_accepted_or_the_probe_is_left_open(self):
        self.assertIn("the step I-19 is not accepted on this host", self.held["not_accepted"])
        self.assertIn("make accept-i19", self.held["not_accepted"])
        self.assertIn("the probe of the map behind the network was not run on this host", self.held["without_probe"])
        self.assertIn("--without-probe", self.held["without_probe"])
        self.assertIn("a freeze names who froze the addendum", self.held["without_a_name"])
        self.assertTrue(self.held["nothing_written"])

    def test_a_freeze_behind_a_held_out_read_is_refused(self):
        self.assertIn("a unit of the addendum was started before the freeze", self.held["behind_a_read"])
        self.assertIn("a freeze behind a held-out read is refused", self.held["behind_a_read"])

    def test_the_record_is_written_once_with_its_seal_behind_the_seal_of_version_1(self):
        record = self.record
        self.assertEqual((record["schema"], record["index"], record["label"], record["frozen_by"]),
                         ("ws-addendum/v1", "I-20", "addendum", double.BY))
        self.assertTrue(record["protocol_seal"].startswith(tool.SEAL_OF_VERSION_1))
        self.assertEqual(record["seal"]["sha256"], ad.sha256_of({key: value for key, value in record.items() if key != "seal"}))
        self.assertEqual(record["steps"], ["I-18", "I-19"])
        self.assertEqual({index: item["verdict"] for index, item in record["accepted"].items()},
                         {"I-18": "BUILD ACCEPTED", "I-19": "BUILD ACCEPTED"})
        self.assertEqual(record["grading_group"]["group"], "held_out")
        self.assertEqual({index: item["lines"] for index, item in record["cells"].items()}, {"I-18": 40, "I-19": 8})
        self.assertEqual(sorted(record["tools"]), sorted(self.world.study["tools"]))
        self.assertIn("frozen already", self.held["twice"])
        self.assertIn("the probe is a diagnostic of validation entries that is run before the freeze", self.held["probe_behind"])
        self.assertIs(tool.frozen_record(self.world.root)["seal"]["sha256"] == record["seal"]["sha256"], True)
        self.assertIn("the seal", "\n".join(self.frozen_said))

    def test_the_record_holds_every_point_and_every_comparison_before_a_held_out_read(self):
        held, record = self.record["filter"], self.record
        self.assertEqual(sorted(held["entries"]), sorted(double.ENTRIES))
        for name in double.ENTRIES:
            self.assertEqual(sorted(held["points"][name]), [f"seed-{seed}" for seed in double.SEEDS])
            self.assertEqual(sorted(held["entries"][name]["model"]), sorted(tf.MODEL_FILES))
        for name in double.FILTERS:
            for seed, point in held["points_of_version_1"][name].items():
                self.assertEqual((point["group"], point["read"]["positives"], point["channel_filter"]), ("validation", 0, name))
                self.assertLessEqual(point["threshold"]["exceeding"], point["threshold"]["allowed"])
        self.assertEqual({item["logit"] for item in held["thresholds_of_the_paper"].values()}, {double.THRESHOLD})
        self.assertEqual(held["timed_pair"]["status"], "executed")
        ids = [item["id"] for item in record["comparisons"]]
        self.assertEqual(len(ids), 20)
        for name in ("c1-ai_tukey", "c2-ai_tukey_site_b-own_point", "c3-a-version_1", "c3-b-own_point", "c4-drift-point",
                     "c5-est-shipped"):
            self.assertIn(name, ids)
        points = record["suppressor"]["points"]
        self.assertEqual(points["sha256"], double.read(self.world.kept / "points.json")["sha256"])
        self.assertEqual(record["probe"]["runs"]["as_shipped"]["readings"]["outside_the_evaluated_band"], 16)
        blocked = {item["id"] for item in record["blocked"]}
        self.assertIn(tf.RELEASED, blocked)
        self.assertIn("svd_neural_mti_adapted", blocked)

    def test_a_record_with_another_seal_or_a_study_that_changed_behind_it_is_refused(self):
        self.assertIn("no ws-addendum/v1 record with the seal that it names", self.held["another_seal"])
        self.assertIn("study.json does not have the hash that the frozen record of the addendum holds",
                      self.held["study_changed"])
        self.assertIn("nothing enters the addendum behind its freeze", self.held["study_changed"])
        body = {"schema": "ws-addendum/v1", "protocol_seal": "f" * 64}
        self.assertIn("the record of the addendum does not have the seal that it names",
                      refused(lambda: sp.check_group("held_out", dict(body, seal={"sha256": cp.sha256_of(body)}))))

    def test_the_probe_reads_the_validation_traces_of_the_kept_job_and_gives_every_interval_one_reading(self):
        world, made = self.world, self.world.probe
        self.assertEqual((made["schema"], made["group"], made["graded"], made["label"]),
                         (ad.PROBE_SCHEMA, "validation", False, "addendum"))
        self.assertEqual(made["points_sha256"], self.record["suppressor"]["points"]["sha256"])
        self.assertEqual(sorted(made["runs"]), ["as_shipped", "ta_window_median"])
        # Two conditions, both members of the pair, the two decided intervals of the two validation entries of the double.
        for name, run in made["runs"].items():
            self.assertEqual((run["state"], run["intervals"], sum(run["readings"].values())), ("ran", 16, 16), name)
            self.assertEqual(sorted(run["by_part"]), ["as_estimated/negatives", "as_estimated/positives",
                                                      "rx_drift/negatives", "rx_drift/positives"])
            self.assertEqual(run["separation"]["rx_drift"]["behind_the_network"]["area_under_curve"], 1.0)
        self.assertEqual(made["runs"]["ta_window_median"]["flags"][-2:], ["--ta-mode", "window_median"])
        self.assertEqual(world.probe_launches, 8)
        for words in world.suppressor.probed[:world.probe_launches]:
            request = double.read(words[words.index("--request") + 1])
            capture = request["argv"][request["argv"].index("--capture") + 1]
            self.assertTrue(capture.startswith(str(world.kept)), "the probe reads the traces of the kept job")
            self.assertFalse(Path(words[words.index("--output") + 1]).is_relative_to(world.kept), "and writes none there")
            self.assertIn("--neural-mti", request["argv"])
            self.assertEqual(sorted(request["region"]), ["path_m", "range_rate_mps"])
            self.assertAlmostEqual(request["region"]["path_m"][1], 59.96, places=1)
        self.assertEqual(self.record["probe"]["sha256"], made["sha256"])
        self.assertIn("probe as_shipped: 16 outside_the_evaluated_band of 16 decided intervals",
                      "\n".join(world.probe_said))
        # The freeze holds the study that the probe was run under beside the one that it freezes, and forms the
        # intervals of the separation from the lines that the probe left, which are those of its record.
        bound = self.record["probe"]
        self.assertEqual(bound["study_sha256_at_the_probe"], made["study_sha256"])
        self.assertEqual(bound["map_probe_sha256"], cp.file_sha256(ROOT / "baselines/aerial_isac_sdk/map_probe.py"))
        held = bound["separation_with_intervals"]
        self.assertEqual(sorted(held), ["as_shipped", "ta_window_median"])
        part = held["as_shipped"]["separation"]["as_estimated"]
        self.assertEqual(part["before_the_network"]["area_under_curve"],
                         made["runs"]["as_shipped"]["separation"]["as_estimated"]["before_the_network"]["area_under_curve"])
        self.assertEqual((part["behind_minus_before"]["entries"], part["decision"]), (2, "none"))
        self.assertEqual(held["as_shipped"]["lines_sha256"],
                         cp.file_sha256(world.root / tool.RUNS / "i20-probe-unit" / "as_shipped.lines.jsonl"))

    def test_a_probe_that_is_not_the_declared_one_or_whose_lines_are_others_is_refused_by_the_freeze(self):
        self.assertIn("is not the probe that the study declares", self.held["another_probe"])
        self.assertIn("holds other lines than the record of the probe was formed from", self.held["other_lines"])

    def test_the_map_behind_the_network_is_read_on_the_held_out_traces_behind_the_freeze(self):
        world, job = self.world, self.world.held_out
        made = double.read(job / tool.MAP_FILE)
        self.assertIs(ad.check_map(made, self.record["suppressor"]["checkpoint"]["sha256"]), made)
        self.assertEqual((made["group"], made["graded"], made["addendum_seal"]),
                         ("held_out", False, self.record["seal"]["sha256"]))
        self.assertEqual(made["of_the_validation_probe"], world.probe["sha256"])
        self.assertEqual(sorted(made["runs"]), sorted(world.probe["runs"]))
        launches = world.suppressor.probed[world.probe_launches:]
        self.assertEqual(len(launches), 8)
        for words in launches:
            request = double.read(words[words.index("--request") + 1])
            capture = request["argv"][request["argv"].index("--capture") + 1]
            self.assertTrue(capture.startswith(str(job)), "the map is read on the traces of the held-out unit")
            self.assertFalse(capture.startswith(str(world.kept)))
            self.assertTrue(Path(words[words.index("--output") + 1]).is_relative_to(job / tool.MAP_STAGE))
            self.assertNotIn("--pfa", request["argv"], "nothing is searched or thresholded by it")
        for run in made["runs"].values():
            self.assertEqual(len(run["lines"]), run["intervals"])
            self.assertEqual({line["condition"] for line in run["lines"]}, {"as_estimated", "rx_drift"})
        self.assertIn("map as_shipped:", "\n".join(self.stage_said))
        # The step is behind the rows, and a start that finds its record makes no launch.
        self.assertIn("the stage map needs the record of the stage rows first", self.held["map_before_rows"])
        self.assertEqual(self.held["map_again"], 0)
        # The reduction forms the separation of each run from its lines, and the summary of the unit names the record.
        block = self.metrics["suppressor"]["map"]
        self.assertEqual((block["group"], block["sha256"]), ("held_out", made["sha256"]))
        run = block["runs"]["as_shipped"]
        self.assertNotIn("lines", run)
        self.assertEqual(sorted(run["separation"]), ["as_estimated", "rx_drift"])
        self.assertEqual(run["separation"]["as_estimated"]["behind_minus_before"]["entries"], run["intervals"] // 8)
        summary = double.read(world.host_dir() / "units" / double.SUPPRESSOR_UNIT / "summary.json")
        self.assertEqual(summary["map_record_sha256"], made["sha256"])
        self.assertEqual(summary["map"]["as_shipped"]["readings"], made["runs"]["as_shipped"]["readings"])

    # ---------------------------------------------------------------- the collection
    def test_the_unit_of_the_suppressor_copies_the_frozen_points_and_searches_nothing(self):
        job = self.world.held_out
        self.assertEqual((job / "points.json").read_bytes(), (self.world.kept / "points.json").read_bytes())
        self.assertIn("nothing is searched on a held-out entry", "\n".join(self.stage_said))
        plan = double.read(job / "job.json")["plan"]
        self.assertEqual((plan["group"], plan["campaign"]["entries"]), ("held_out", "held_out"))
        self.assertEqual(plan["campaign"]["of_the_validation_plan"], self.world.suppressor.plan["sha256"])
        detections = [words for words in self.launched if len(words) > 1 and words[1] == "detect-measured"]
        values = {words[words.index("--pfa") + 1] for words in detections if "--pfa" in words}
        frozen = {item["pfa"] for arms in self.record["suppressor"]["points"]["conditions"].values()
                  for item in arms.values() if item["state"] == "decided"}
        self.assertTrue(values and values <= frozen, (values, frozen))
        # The environment of the SDK was proven by the validation job: its tests are not run a second time.
        self.assertFalse(any("pytest" in words for words in self.launched))
        self.assertEqual((job / "verify.json").read_bytes(), (self.world.kept / "verify.json").read_bytes())

    def test_a_row_of_f15_is_a_held_out_row_at_the_point_of_its_validation_row(self):
        unit = double.read(self.world.held_out / tool.ROWS_FILE)
        self.assertEqual((unit["schema"], unit["group"], unit["graded"], unit["addendum_seal"]),
                         (ad.UNIT_SCHEMA, "held_out", False, self.record["seal"]["sha256"]))
        self.assertEqual(len(unit["rows"]), 13)
        self.assertEqual(len(unit["pairs"]), 4)
        for row in unit["rows"]:
            self.assertEqual((row["group"], row["label"], row["graded"]), ("held_out", "addendum", False))
            self.assertEqual(row["operating_point"]["frozen_on"], "validation")
            ad.check_row(row, unit["cell"])
        row = copy.deepcopy(next(row for row in unit["rows"] if row["id"] == "f15-sdk-svd-est-point"))
        row["operating_point"].pop("frozen_on")
        self.assertIn("nothing is searched on a held-out entry", refused(lambda: ad.check_row(row, unit["cell"])))
        row = copy.deepcopy(next(row for row in unit["rows"] if row["id"] == "f15-sdk-svd-est-point"))
        row["group"] = "validation"
        self.assertIsNotNone(refused(lambda: ad.check_row(row, unit["cell"])))

    def test_an_arm_without_a_frozen_point_has_a_blocked_row_and_its_comparison_is_blocked(self):
        # The accepted run of I-19 froze no point of svd under rx_drift: the row is blocked with what that run showed,
        # no pair is formed of it, and the pair as shipped stands beside it.
        job_tool, job = double.job_tool, self.world.held_out
        validated = double.read(self.world.kept / "srs_suppressor.json")
        work = job_tool.Job(double.read(job / "job.json")["plan"], self.world.suppressor.study,
                            self.world.suppressor.protocol, job, lambda text: None)
        facts = tool.facts_of(job_tool, work, {}, {row["id"]: row for row in validated["rows"]})
        facts = copy.deepcopy(facts)
        said = "105 of 128 decided negatives alert at the lowest value of the search"
        facts["points"]["conditions"]["rx_drift"]["svd"].update(state="blocked", reason=said, pfa=None)
        facts["detect"]["conditions"]["rx_drift"]["svd"].update(at_point=None, controls={})
        rows, pairs, refused_ = ad.suppressor_rows(facts, lambda name: job_tool.read_lines(job / name))
        by_id = {row["id"]: row for row in rows}
        blocked = by_id["f15-sdk-svd-drift-point"]
        self.assertEqual((blocked["state"], blocked["reason"], blocked["group"]), ("blocked", said, "held_out"))
        self.assertEqual(by_id["f15-sdk-svd-drift-shipped"]["state"], "decided")
        self.assertEqual(len(rows), 12)
        self.assertEqual(sorted((pair["first"], pair["second"]) for pair in pairs),
                         [("f15-sdk-nmti-drift-shipped", "f15-sdk-svd-drift-shipped"),
                          ("f15-sdk-nmti-est-point", "f15-sdk-svd-est-point"),
                          ("f15-sdk-nmti-est-shipped", "f15-sdk-svd-est-shipped")])
        self.assertEqual([(item["first"], item["second"]) for item in refused_],
                         [("f15-sdk-nmti-drift-point", "f15-sdk-svd-drift-point")])
        comparisons = ad.comparisons_of(self.world.study, {}, facts["points"])
        frozen = {item["id"]: item for item in comparisons}
        self.assertEqual((frozen["c4-drift-point"]["state"], frozen["c4-drift-shipped"]["state"]), ("blocked", "planned"))
        self.assertIn(f"the arm svd holds no operating point under rx_drift: {said}", frozen["c4-drift-point"]["reason"])

    def test_the_alerts_of_a_held_out_row_are_a_measurement_and_no_condition_of_its_point(self):
        unit = double.read(self.world.held_out / tool.ROWS_FILE)
        row = copy.deepcopy(next(row for row in unit["rows"] if row["id"] == "f15-sdk-svd-est-point"))
        absent = row["detection"]["target_absent"]
        absent.update(alerts=absent["alerts"] + 2, quiet=absent["quiet"] - 2)
        row["operating_point"]["met"] = True
        view = ad.checker_view(row)
        self.assertEqual(view["detection"]["target_absent"]["alerts"], row["operating_point"]["allowed"])
        self.assertEqual(row["detection"]["target_absent"]["alerts"], absent["alerts"])

    def test_a_failed_attempt_is_a_line_and_the_next_start_resumes(self):
        self.assertEqual((self.held["first"], self.held["second"], self.held["third"]), (1, 0, 0))
        mine = [(line["unit"], line["attempt"], line["outcome"]) for line in self.lines]
        self.assertEqual(mine, [(double.UNIT, 1, "failed"), (double.SUPPRESSOR_UNIT, 1, "executed"),
                                (double.UNIT, 2, "executed")])
        failed = self.lines[0]
        self.assertIn("step 3 (linear) ended with status 1", failed["reason"])
        self.assertIn("the double was asked to fail this step", failed["reason"])
        for line in self.lines:
            self.assertEqual((line["entries"], line["graded"], line["sample"]), ("held_out", False, False))
            self.assertIn("grade no claim of version 1", line["note"])
            self.assertTrue(line["protocol"]["sha256"].startswith(tool.SEAL_OF_VERSION_1))

    def test_an_executed_attempt_is_never_run_again(self):
        self.assertEqual(self.held["third_launched"], 0)
        text = "\n".join(self.third_said)
        self.assertIn("an executed attempt is never run again", text)
        self.assertIn("every unit of the addendum is executed or blocked on this host", text)
        self.assertEqual(len(cp.read_lines(self.world.host_dir() / cp.CAMPAIGN_FILE)), 3)

    def test_a_step_is_started_with_the_lists_of_the_addendum_the_held_out_entries_and_the_seal(self):
        words = next(words for words in self.world.site.commands if words[1] == "scripts/ws_stage.py")
        self.assertEqual(words[words.index("--lists") + 1], str(self.world.root / tool.LISTS_FILE))
        self.assertEqual(words[-4:], ["--entries", "held_out", "--protocol", tool.SEAL_OF_VERSION_1])
        own = next(words for words in self.world.site.commands if words[1] == "scripts/ws_addendum.py")
        self.assertEqual(own[2:5] + own[-5:], ["stage", "--unit", double.SUPPRESSOR_UNIT, "--host-held", "--entries",
                                               "held_out", "--protocol", tool.SEAL_OF_VERSION_1])
        self.assertEqual(self.world.site.held.count("released"), 3)

    def test_the_unit_of_version_1_is_reached_by_a_link_and_the_state_of_the_host_is_recorded(self):
        link = self.world.host_dir() / "units" / "pusch-100"
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.resolve(), (self.world.root / cp.RESULTS_ROOT / "w1" / "hosts" / double.HOST / "units"
                                          / "pusch-100").resolve())
        sessions = sorted((self.world.host_dir() / "sessions").iterdir())
        self.assertEqual(len(sessions), 3)
        session = double.read(sessions[0] / "session.json")
        self.assertEqual(session["addendum_seal"], self.record["seal"]["sha256"])
        for key in ("host_state_at_the_start", "host_state_at_the_end"):
            self.assertEqual(session[key]["recorded"], True)
        self.assertEqual(session["units"], {double.UNIT: "failed", double.SUPPRESSOR_UNIT: "executed"})
        summary = double.read(self.world.host_dir() / "units" / double.UNIT / tool.SUMMARY_FILE)
        self.assertEqual(summary["ota_100mhz"]["filters"], list(double.ENTRIES))
        self.assertEqual(summary["ota_100mhz"]["decided"]["cnn-ai_tukey_filter"]["held_out"]["target_present"], 48)
        other = double.read(self.world.host_dir() / "units" / double.SUPPRESSOR_UNIT / tool.SUMMARY_FILE)
        self.assertEqual(other["rows"]["f15-sdk-svd-est-point"]["detection"]["target_present"]["of"], 2)

    def test_the_pass_of_an_entry_is_of_record_where_its_validation_scores_are_those_of_the_job_of_i18(self):
        parity = double.read(self.world.host_dir() / "units" / double.UNIT / tool.PARITY_FILE)
        self.assertEqual(sorted(parity["entries"]), sorted(double.ENTRIES))
        for item in parity["entries"].values():
            self.assertEqual((item["of_record"], item["problem"], len(item["rows"])), (True, None, 3))
            self.assertEqual(item["entry"]["largest_difference"], 0.0)

    # ---------------------------------------------------------------- the reduction
    def test_a_reduction_that_is_run_twice_writes_the_same_bytes(self):
        self.assertEqual((self.held["reduce"][0], self.held["reduce_again"][0]), (0, 0))
        self.assertTrue(self.held["same_bytes"])
        self.assertNotIn("utc", self.metrics)
        self.assertEqual(self.findings["metrics_sha256"], reduce_tool.red.text_sha256(reduce_tool.dump(self.metrics)))

    def test_every_frozen_comparison_is_stated_exactly_as_frozen_null_beside_the_others(self):
        stated = self.findings["comparisons"]
        self.assertEqual([item["id"] for item in stated], [item["id"] for item in self.record["comparisons"]])
        for item, frozen in zip(stated, self.record["comparisons"]):
            self.assertEqual((item["row"], item["control"], item["point"]), (frozen["row"], frozen["control"], frozen["point"]))
            self.assertIn(item["decision"], ("none", "difference", "stated, one fit", "blocked", "not formed",
                                             "stated by the area under the curve", "no interval"))
            self.assertEqual(item["label"], "addendum")
        of_filter = next(item for item in stated if item["id"] == "c2-ai_tukey-own_point")
        self.assertEqual(len(of_filter["pairs"]), 3)
        self.assertEqual(of_filter["fits"], {"package": 2})
        self.assertIsNotNone(of_filter["spread_of_two_fits"])
        self.assertEqual(len(of_filter["pairs"][0]["detected"]["interval"]), 2)
        of_chain = next(item for item in stated if item["id"] == "c5-est-point")
        self.assertEqual(of_chain["of_record"], self.record["suppressor"]["pair_of_record"] == "as_estimated")
        self.assertEqual(sum(of_chain["table"]["target_present"].values()), 2)

    def test_a_row_at_a_point_of_its_own_is_formed_at_the_frozen_threshold_from_held_out_scores(self):
        block = self.metrics["filter"]
        for name in double.FILTERS + double.ENTRIES:
            rows = block["own_point"][name]["held_out"]
            self.assertEqual(len(rows), 3, name)
            for row in rows:
                point = (self.record["filter"]["points"].get(name) or self.record["filter"]["points_of_version_1"][name])[
                    f"seed-{row['seed']}"]
                self.assertEqual((row["threshold"], row["id"], row["group"]),
                                 (point["threshold"]["logit"], point["artifact"]["id"], "held_out"))
                self.assertEqual((row["target_present"], row["target_absent"]), (48, 48))
                self.assertIsNotNone(row["area_under_curve"])
            self.assertEqual({row["threshold"] for row in block["carried"][name]["held_out"]}, {double.THRESHOLD})
            self.assertEqual({row["id"].rsplit("-", 2)[1] for row in block["version_1"][name]["held_out"]}, {"o3"})
        self.assertEqual(block["refused"], [])
        self.assertEqual(len(block["mirror"]["linear"]), 4 * 5 * 2)
        self.assertEqual(len(block["mirror"]["statistics"]), 4 * 3 * 2)
        self.assertTrue(block["mirror"]["linear"]["ai_tukey_filter.p8.o3"]["held_out"])

    def test_the_radio_side_is_read_from_the_lines_of_the_replay_by_noise_level(self):
        radio = self.metrics["filter"]["radio"]
        self.assertEqual(sorted(radio), sorted(double.FILTERS + double.ENTRIES))
        found = radio["ai_tukey_filter"]["held_out"]
        self.assertEqual(sorted(found), ["all", "snr_db=10", "snr_db=20", "snr_db=30"])
        self.assertEqual((found["all"]["grids"], found["all"]["decoded"], found["snr_db=10"]["grids"]), (12, 12, 4))
        self.assertAlmostEqual(found["snr_db=20"]["post_eq_sinr_db_mean"], 20.3)
        error = self.metrics["filter"]["estimate_against_stored_channel"]["free_energy_filter"]["held_out"]["snr_db=10"]
        self.assertEqual(sorted(error), ["o2", "o3"])
        self.assertAlmostEqual(error["o3"]["error"], 0.05 / 2)

    def test_every_expectation_has_a_verdict_and_the_question_is_handed_on(self):
        verdicts = self.findings["verdicts"]
        self.assertEqual(sorted(verdicts), sorted(item["id"] for item in self.world.study["expectations"]))
        self.assertTrue(set(verdicts.values()) <= set(ad.VERDICTS))
        self.assertEqual((verdicts["e1-filter-radio"], verdicts["e2-filter-cost"], verdicts["e8-suppressor-path"]),
                         ("confirmed", "confirmed", "confirmed"))
        # The double answers the probe with a map whose strongest cell the detector leaves unevaluated, and with a
        # network that lowers nothing: the window is confirmed, and the separation, which did not fall, is refined.
        self.assertEqual((verdicts["e9-detector-window"], verdicts["e10-map-separability"]), ("confirmed", "refined"))
        self.assertIn(verdicts["e11-classical-under-drift"], ("confirmed", "refined", "not measured"))
        path = next(item for item in self.findings["expectations"] if item["id"] == "e8-suppressor-path")
        self.assertIn("as_shipped: 16 outside_the_evaluated_band; ta_window_median: 16 outside_the_evaluated_band",
                      path["why"])
        self.assertIn("path lengths from 57.3 to 72.0 m", path["why"])
        self.assertIn("the propagation of the room is named as a cause by no record of this step", path["why"])
        question = self.findings["question"]
        self.assertEqual(question["axes"], ["scene_geometry", "isac_architecture"])
        self.assertEqual(question["carried"]["channel_filter"]["control"], "free_energy_filter")
        self.assertIn(question["carried"]["channel_filter"]["trained"], double.ENTRIES)
        self.assertIn("that a learned stage is better or worse than a classical one in general", question["not_said"])
        self.assertIn("what the network would report under a detection file that was fitted to the room", question["not_said"])
        points = {item["from"]: item for item in question["starting_points"]}
        self.assertEqual(points["e9-detector-window"]["verdict"], verdicts["e9-detector-window"])
        self.assertEqual(points["e9-detector-window"]["axis"], "scene_geometry")
        self.assertTrue(points["e11-classical-under-drift"]["measured"])

    def test_a_row_of_version_1_with_another_value_than_the_reduction_of_record_is_named_with_both(self):
        path = self.world.root / "experiments/infocom_ws/manuscript/metrics.json"
        kept = path.read_bytes()
        record = json.loads(kept)
        row = record["blocks"]["framework"]["cnn"]["free_energy.o3"]["held_out"][0]
        formed = [row[name] for name in reduce_tool.COUNTS]
        row["detected"] -= 1
        try:
            double.write(path, record)
            said = reduce_error(self.world)
        finally:
            path.write_bytes(kept)
        self.assertIn("has another value than the reduction of record states", said)
        self.assertIn(f"formed {formed}, of record {[formed[0] - 1] + formed[1:]}", said)
        self.assertIn("The step stops (rule 56)", said)
        self.assertEqual(self.metrics["filter"]["held_to_the_reduction_of_record"]["differ"], 0)
        self.assertEqual(self.metrics["filter"]["held_to_the_reduction_of_record"]["compared"], 24)

    def test_a_row_of_the_unit_at_another_threshold_than_the_frozen_one_stops_the_reduction(self):
        job = self.world.host_dir() / "units" / double.UNIT / "job"
        path = job / "ota_100mhz" / "decide" / "cnn-ai_tukey_filter" / f"seed-{double.SEEDS[0]}-o3-o3-held_out.json"
        kept = path.read_bytes()
        try:
            double.write(path, dict(json.loads(kept), threshold=double.THRESHOLD + 0.5))
            said = reduce_error(self.world)
        finally:
            path.write_bytes(kept)
        self.assertIn("at the thresholds of the paper names the threshold 2.1", said)
        self.assertIn("nothing is thresholded behind the freeze", said)

    # ---------------------------------------------------------------- the notes and the archives
    def test_the_notes_hold_every_number_with_its_file_its_field_its_denominator_and_its_label(self):
        self.assertEqual(self.held["notes"][0], 0)
        out = self.world.root / cp.RESULTS_ROOT / tool.STAGE / reduce_tool.NOTES_DIR
        numbers = double.read(out / "numbers.json")
        self.assertGreater(len(numbers), 200)
        for item in numbers:
            self.assertEqual(item["label"], "addendum")
            self.assertTrue(item["file"] and item["field"] and item["key"], item)
        row = next(item for item in numbers if item["key"] == f"filter.ai_tukey_filter.own_point.seed-{double.SEEDS[0]}.detected")
        self.assertEqual((row["of"], row["group"]), (48, "held_out"))
        text = (out / "notes.md").read_text(encoding="ascii")
        for head in ("## The trained channel filter: the frozen chain on the filtered estimate",
                     "## The learned suppressor: the rows of F15 on held-out entries",
                     "## The learned suppressor: what the detector of the pin evaluates",
                     "## The learned suppressor: the map behind the network on held-out entries", "## Every frozen comparison",
                     "## The question that is handed to the longer study"):
            self.assertIn(head, text)
        self.assertIn("57.3 to 72.0 m of 0 to 129 m", text)
        self.assertIn("| held_out | as_shipped | as_estimated | 1.0000 [1.0000, 1.0000] |", text)
        self.assertIn("| validation, before the freeze | as_shipped | rx_drift |", text)
        self.assertIn("| scene_geometry |", text)
        reading = next(item for item in numbers if item["key"] == "suppressor.map.as_shipped.outside_the_evaluated_band")
        self.assertEqual((reading["value"], reading["of"], reading["group"]), (reading["of"], reading["of"], "held_out"))
        self.assertTrue(any(item["key"] == "suppressor.map.as_shipped.rx_drift.auc.behind_minus_before" for item in numbers))
        record = double.read(self.world.root / reduce_tool.REDUCTION_DIR / reduce_tool.NOTES_RECORD)
        self.assertEqual(record["files"]["notes.md"], reduce_tool.red.text_sha256(text))

    def test_the_two_indexes_are_held_against_the_files_on_the_host(self):
        self.assertEqual((self.held["index"][0], self.held["check"][0]), (0, 0), self.held["check"][1])
        self.assertIn("Nothing was packed or uploaded", self.held["index"][1])
        record = double.read(self.world.root / reduce_tool.DATASET_DIR / reduce_tool.INDEXES_RECORD)
        self.assertEqual(sorted(record["indexes"]), ["records", "set"])
        archives = record["indexes"]["records"]["archives"]
        for name in (f"addendum-unit-{double.UNIT}", f"addendum-unit-{double.SUPPRESSOR_UNIT}", "addendum-i18-filter",
                     "addendum-i19-suppressor", "addendum-probe", "addendum-records"):
            self.assertIn(name, archives)
        out = self.world.root / cp.RESULTS_ROOT / tool.STAGE / reduce_tool.PACK_DIR
        lines = [json.loads(text) for text in (out / "records.index.jsonl").read_text().splitlines()]
        self.assertEqual({line["schema"] for line in lines}, {cp.DATASET_SCHEMA})
        self.assertFalse(any(line["file"].endswith((".pt", ".engine")) for line in lines))
        self.assertFalse(any("/units/pusch-100/" in line["file"] for line in lines), "the link to version 1 was followed")
        self.assertIn(tool.RECORD_FILE, {line["file"] for line in lines})
        sets = [json.loads(text) for text in (out / "set.index.jsonl").read_text().splitlines()]
        self.assertEqual({line["group"] for line in sets if line["group"]}, {"training", "validation", "held_out", "reserve"})
        self.assertTrue(all(line["archive"].startswith("set-") for line in sets))
        pack = (out / "pack.sh").read_text(encoding="ascii")
        self.assertIn(f'tar -cf "$P/addendum-unit-{double.UNIT}.tar" --files-from=', pack)
        for word in ("kaggle", "curl", "scp", "rsync", "git push"):
            self.assertNotIn(word, pack)
        self.assertTrue((out / f"addendum-unit-{double.UNIT}.sha256").is_file())

    def test_a_file_without_a_line_and_a_line_without_its_file_fail_the_check_of_the_archives(self):
        job = self.world.host_dir() / "units" / double.SUPPRESSOR_UNIT / "job"
        stray = job / "stray.json"
        stray.write_text("{}\n", encoding="ascii")
        try:
            status, said = reduce(self.world, "check")
        finally:
            stray.unlink()
        self.assertEqual(status, 1)
        self.assertIn("stray.json lies in the directory of an archive and the index holds no line of it", said)
        moved = job / "oracle.json"
        shutil.move(moved, job.parent / "oracle.aside")
        try:
            status, said = reduce(self.world, "check")
        finally:
            shutil.move(job.parent / "oracle.aside", moved)
        self.assertEqual(status, 1)
        self.assertIn("oracle.json, and the file is not on this host", said)
        self.assertEqual(reduce(self.world, "check")[0], 0)

    def test_an_archive_that_holds_the_file_of_the_checkpoint_is_refused(self):
        weights = self.world.suppressor.work / "weights" / "neural_mti_v0.1.0.pt"
        self.assertEqual(cp.file_sha256(weights), self.record["suppressor"]["checkpoint"]["sha256"])
        copied = self.world.host_dir() / "units" / double.SUPPRESSOR_UNIT / "job" / "weights.bin"
        shutil.copyfile(weights, copied)
        try:
            said = reduce_error(self.world, "index")
        finally:
            copied.unlink()
        self.assertIn("is in no archive: the checkpoint of the suppressor and the engines are named by hash", said)
        # Under its own name the file is left out by its suffix, and no index holds a line of it.
        named = copied.with_name("neural_mti_v0.1.0.pt")
        shutil.copyfile(weights, named)
        try:
            self.assertIsNone(reduce_error(self.world, "index"))
            self.assertEqual(reduce(self.world, "check")[0], 0)
        finally:
            named.unlink()
        self.assertIsNone(reduce_error(self.world, "index"))


@unittest.skipIf(np is None, "the doubles of the job of I-19 need NumPy")
class Checkout(unittest.TestCase):
    """A checkout whose owner has frozen, collected and reduced the addendum: the gate of the step runs on it again."""

    def test_a_copy_of_a_checkout_that_holds_the_frozen_record_starts_before_the_freeze(self):
        # Met on the Spark on 2026-12-18: the acceptance of the step runs behind the freeze, on a checkout that holds
        # the record, and the copy of the double took the record with it, so that its own probe and freeze refused.
        self.assertEqual(double.PRODUCTS, (tool.RECORD_FILE, reduce_tool.REDUCTION_DIR, reduce_tool.DATASET_DIR))
        inner = double.reduction_double.tree

        def tree(target, *more):
            made = inner(target, *more)
            double.write(made / tool.RECORD_FILE, {"schema": "ws-addendum/v1", "of": "a host"})
            double.write(made / reduce_tool.REDUCTION_DIR / reduce_tool.NOTES_RECORD, {"of": "a host"})
            double.write(made / reduce_tool.DATASET_DIR / reduce_tool.INDEXES_RECORD, {"of": "a host"})
            return made

        with tempfile.TemporaryDirectory(prefix="i20-unit-") as temporary:
            with mock.patch.object(double.reduction_double, "tree", tree):
                world = double.World(Path(temporary) / "tree")
            try:
                for name in double.PRODUCTS:
                    self.assertFalse((world.root / name).exists(), name)
                self.assertTrue((world.root / tool.STUDY_FILE).is_file())
                self.assertTrue((world.root / tool.LISTS_FILE).is_file())
                record, _ = world.freeze()
                self.assertEqual(record["frozen_by"], double.BY)
            finally:
                world.close()

    def test_what_is_left_out_is_named_and_nothing_else_is_touched(self):
        with tempfile.TemporaryDirectory(prefix="i20-unit-") as temporary:
            root = Path(temporary)
            kept = double.write(root / tool.STUDY_FILE, {"kept": True})
            self.assertEqual(double.as_the_step_starts(root), [])
            double.write(root / tool.RECORD_FILE, {"of": "a host"})
            double.write(root / reduce_tool.DATASET_DIR / "set.index.jsonl", {"of": "a host"})
            self.assertEqual(double.as_the_step_starts(root), [tool.RECORD_FILE, reduce_tool.DATASET_DIR])
            self.assertEqual([path.relative_to(root).as_posix() for path in sorted(root.rglob("*")) if path.is_file()],
                             [tool.STUDY_FILE])
            self.assertTrue(kept.is_file())


@unittest.skipIf(np is None, "the doubles of the job of I-19 need NumPy")
class Parity(unittest.TestCase):
    """An entry whose validation scores are not those of the job of I-18."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="i20-unit-")
        cls.world = world = double.World(Path(cls.temporary.name) / "tree", changed={"ai_tukey_filter_b": 0.5},
                                         without_probe=True)
        try:
            cls.record, _ = world.freeze(without_probe=True)
            world.collect_suppressor()
            cls.said = []
            cls.status = world.run(said=cls.said)
            cls.again = world.run(only=[double.SUPPRESSOR_UNIT])
            cls.reduced = reduce(world, "reduce")
            out = world.root / reduce_tool.REDUCTION_DIR
            cls.metrics, cls.findings = (double.read(out / name) for name in (reduce_tool.METRICS_FILE,
                                                                              reduce_tool.FINDINGS_FILE))
        except Exception:
            world.close()
            cls.temporary.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.world.close()
        cls.temporary.cleanup()

    def test_the_session_stops_with_both_values_and_the_other_unit_is_run_by_its_name(self):
        text = "\n".join(self.said)
        self.assertEqual((self.status, self.again), (1, 1))
        self.assertIn("parity ai_tukey_filter_b: NOT of record", text)
        self.assertIn("the cause is established before anything else is run", text)
        lines = cp.read_lines(self.world.host_dir() / cp.CAMPAIGN_FILE)
        self.assertEqual([(line["unit"], line["outcome"]) for line in lines],
                         [(double.UNIT, "executed"), (double.SUPPRESSOR_UNIT, "executed")])
        parity = double.read(self.world.host_dir() / "units" / double.UNIT / tool.PARITY_FILE)["entries"]
        self.assertEqual([name for name, item in parity.items() if item["problem"]], ["ai_tukey_filter_b"])
        self.assertAlmostEqual(parity["ai_tukey_filter_b"]["entry"]["largest_difference"], 0.5)

    def test_no_row_of_that_entry_is_formed_at_a_point_of_its_own(self):
        block = self.metrics["filter"]
        self.assertEqual(self.reduced[0], 0)
        self.assertNotIn("ai_tukey_filter_b", block["own_point"])
        self.assertNotIn("ai_tukey_filter_b", block["carried"])
        self.assertIn("ai_tukey_filter_b", block["version_1"])
        self.assertEqual([item["entry"] for item in block["refused"]], ["ai_tukey_filter_b"])
        found = {item["id"]: item for item in self.findings["comparisons"]}
        self.assertEqual(found["c2-ai_tukey_b-own_point"]["decision"], "not formed")
        self.assertIn("of the spread of its row from its kept one, and the lists allow 0.25 of it",
                      found["c2-ai_tukey_b-own_point"]["why"])
        self.assertNotEqual(found["c2-ai_tukey_b-version_1"]["decision"], "not formed")
        # One fit of the package has a row at a point of its own: a difference of its other fit is stated, not claimed.
        self.assertEqual(found["c2-ai_tukey-own_point"]["fits"], {"package": 1})
        self.assertIsNone(found["c2-ai_tukey-own_point"]["spread_of_two_fits"])

    def test_without_the_probe_the_cause_of_the_null_is_not_established(self):
        self.assertIsNone(self.record["probe"])
        path = next(item for item in self.findings["expectations"] if item["id"] == "e8-suppressor-path")
        self.assertEqual(path["verdict"], "not measured")
        self.assertIn("no cause is stated", path["why"])


if __name__ == "__main__":
    unittest.main()
