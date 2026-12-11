#!/usr/bin/env python3
"""Implementation index I-08.5 unit gate, the checker (the half step behind I-08, selector srs_sdk_baseline):
python tests/unit/test_srs_sweep.py -v

The unit vectors of the card of the half step, on fixtures: the declared study of the tree and
the entries it forms on the interval of I-08; the Doppler cell of a window and the alerts that
each of its two targets allows, in whole numbers; the windows of a member and none across two;
what was read at the pin, the CFAR window of the SDK along Doppler and the message of its
refusal; the corrections and the resolution of a results document in the shape of the host's;
the decisions of the released chain on windows; the place of the target on a fabricated
channel with one moving path; an alert at the target, off it and with a partner that alerts;
and the rows and the pairs with the four refusals of the card. No SDK and no GPU. The place of
the target is formed with NumPy; every other case is of the standard library.
"""

import copy
import json
from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_sweep as sw  # noqa: E402

STUDY = ROOT / "experiments/infocom_ws/baseline/sweep.json"
PARENT = ROOT / "experiments/infocom_ws/baseline/baseline.json"
REGION_100 = sb.search_region(1632, 2, 30000.0, 200.0, 0.005)
REGION_20 = sb.search_region(288, 2, 30000.0, 200.0, 0.005)
CARRIER_HZ, PERIOD_S = 3.5e9, 0.005
SHA, OTHER = "ab" * 32, "cd" * 32
COMMON = {"alerts": 5, "of": 128}
# The effective configuration that the pinned SDK printed for its shipped detection file on 2026-12-11: the two
# blocks that its CFAR window along Doppler is formed of.
PRINTED = {"preprocessing": {"oversampling_delay": 1.2, "oversampling_doppler": 1.2, "fft_size_power_of_two": True},
           "cfar": {"guard_width": [3.0, 2.0], "guard_extent": [0.77, 0.0], "training_extent": [3.1, 48.9],
                    "wrap": [True, True], "grouping_extent": [0.39, 4.8], "pfa": 1e-12}}
# The last line of that SDK at an interval of 8 records, word for word.
# The last line of a run that failed on the device, as the first job of the step showed it on the Spark.
DEVICE_ERROR = "For more detailed error information, run with CUDA_LOG_FILE=stderr"
REFUSED_AT_8 = ("ValueError: wrapped axis 0 has length 16, but the training window needs at least 19 samples (2 * "
                "(guard_cells + training_cells) + 1); the cyclic window would overlap itself and the effective Pfa would "
                "not match the requested one")
# What its results document names for a link at 16 records at ota_100mhz, field for field.
SOURCE = {"kind": "measured_capture", "imsi": "001010000000001", "rnti": 17921, "slot_rate_hz": 200.0, "n_slots": 16,
          "n_rx_ant": 4, "n_comb_tones": 1632, "comb_size": 2, "carrier_frequency_hz": 3500000000.0,
          "corrections": {"timing_advance": {"mode": "per_slot", "max_abs_us": 10.0},
                          "phase": {"mode": "band_xcorr_common", "zero_doppler_anchor": True, "gamma_gate": False,
                                    "coherence_threshold": 0.8}},
          "device": "cpu", "timing_margin_m": 100.0, "range_reference": "synchronisation"}


def study():
    return json.loads(STUDY.read_text(encoding="ascii"))


def parent():
    return sb.check_study(json.loads(PARENT.read_text(encoding="ascii")))


def raw(range_m, velocity_mps=-2.0, snr=10.0):
    return {"range_m": range_m, "velocity_mps": velocity_mps, "snr": snr, "power": snr}


def results(snapshots, occasions=16, mode="per_slot"):
    source = dict(copy.deepcopy(SOURCE), n_slots=occasions)
    source["corrections"]["timing_advance"]["mode"] = mode
    return {"schema": sb.SDK_RESULTS_SCHEMA, "links": [{
        "source": source, "range_resolution_m": 4.983653617229259, "velocity_resolution_mps": 2.11990391288726,
        "snapshots": [{"records": list(records), "los_range_m": 12.0, "observations": found}
                      for records, found in snapshots]}]}


def members(count, label=1):
    return [{"member": index, "episode_id": f"ep-{index}", "case": "b" if label else "a", "label": label}
            for index in range(count)]


def decision(episode, label, first, alert, inside=(), eligible=True):
    return {"schema": sw.DECISION_SCHEMA, "episode_id": episode, "case": "b" if label else "a", "label": label,
            "first_occasion": first, "eligible": eligible, "alert": alert if eligible else None,
            "inside_observations": [dict(one) for one in inside]}


def seen(path_time_ns, doppler_hz, snr=10.0):
    return {"path_time_ns": path_time_ns, "doppler_hz": doppler_hz, "snr": snr}


RESOLUTION = {"delay_ns": 16.6, "doppler_hz": 24.75, "stated_in": "a fixture"}


def row(identifier, chain, **changes):
    sdk = chain == sw.CHAIN_SDK
    made = {"schema": sw.ROW_SCHEMA, "id": identifier, "family": "F4", "cells": [identifier], "cell": "ota_100mhz",
            "set": "ws_srs_100", "group": "validation", "chain": chain, "arm": sw.ARM if sdk else None, "stage": sw.STAGE,
            "reads": "a fixture", "state": "decided", "reason": None,
            "entry": {"tag": "i16", "occasions": 16, "windows_per_member": 2}, "target": "entry",
            "interval": {"occasions": 16, "period_ms": 5.0, "duration_ms": 80.0},
            "search_region": copy.deepcopy(REGION_100), "antennas": 4,
            "occasions": {"members": 256, "records": 8192, "sha256": SHA},
            "operating_point": {"group": "validation", "negatives": 256, "allowed": 5, "target": 5 / 256, "met": True,
                                "alerts": 4},
            "detection": {"target_present": {"of": 256, "eligible": 256, "skipped": 0, "detected": 200, "missed": 56},
                          "target_absent": {"of": 256, "eligible": 256, "skipped": 0, "alerts": 4, "quiet": 252}},
            "by_condition": {"all": [200, 256, 4, 256], "snr_db": {"10.0": [40, 86, 2, 86], "20.0": [75, 85, 1, 85],
                                                                 "30.0": [85, 85, 1, 85]}, "clutter": {}},
            "acquisition": None,
            "at_target": {"detected": 200, "placed": 199, "at_target": 196, "off_target": 3, "no_place": 1,
                          "partner_alerts": 2, "resolution": dict(RESOLUTION)} if sdk else None,
            "separation": None if sdk else {"above_every_target_absent": 180, "of": 256, "partner_alerts": 3},
            "floor": None if sdk else {"statistic": "area_under_curve", "group": "validation", "floor": 0.75,
                                       "value": 0.9, "holds": True, "kind": "reported"},
            "baseline_record_sha256": SHA,
            "made_of": {"changed": [{"setting": "--pfa", "as_shipped": None, "at_point": "1e-3"}],
                        "listed": ["--cpi-slots", "--snapshot-interval-s", "--pfa"]},
            "label": sw.LABEL, "graded": False}
    made.update(changes)
    return made


def entry_record(**changes):
    capture = "/job/ota_100mhz/trace/negatives/srs_iq.trace"
    made = {"schema": sw.ENTRY_SCHEMA, "index": sw.INDEX, "arm": sw.ARM, "cell": "ota_100mhz",
            "entry": {"tag": "i16", "occasions": 16, "windows_per_member": 2}, "state": "decided", "reason": None,
            "listed": ["--cpi-slots", "--snapshot-interval-s", "--pfa"],
            "changed": [{"setting": "--cpi-slots", "as_shipped": "128", "at_point": "16"}],
            "trace": {"case": "negatives", "label": 0, "file": capture, "sha256": SHA},
            "commands": [["aerial-isac", "detect-measured", "--capture", capture, "--pfa", "1.00e-12"]],
            "read_before_the_freeze": {"target_absent": True, "target_present": False},
            "operating_points": {"entry": {"negatives": 256, "allowed": 5, "met": True, "alerts": 5},
                                 "common": {"negatives": 256, "allowed": 10, "met": True, "alerts": 9}},
            "pfa": {"entry": "1.00e-03", "common": "2.00e-03"}}
    made.update(changes)
    made["sha256"] = sb.sha256_of({key: value for key, value in made.items() if key != "sha256"})
    return made


def blocked_record(last_line, occasions, **changes):
    """A blocked entry as the job freezes it: the message of its run, what was read at the pin, and what blocks it."""
    read = sw.doppler_window(PRINTED, occasions, PERIOD_S, CARRIER_HZ)
    answer = sw.answer_of(last_line, read) or {"blocked_by": None, "refusal": None, "no_interval": None,
                                               "as_read_at_the_pin": None}
    made = {"state": "blocked", "reason": f"the SDK's own command ended with status 1: {last_line!r}",
            "pfa": {"entry": None, "common": None}, "blocked_by": answer["blocked_by"],
            "window": {"read_at_the_pin": read, "stated_by_the_sdk": None, "refusal": answer["refusal"],
                       "no_interval": answer["no_interval"], "as_read_at_the_pin": answer["as_read_at_the_pin"]}}
    made.update(changes)
    return entry_record(**made)


class StudyTests(unittest.TestCase):
    def test_the_study_of_the_tree_is_declared_and_names_the_job_and_the_file_it_reads(self):
        declared = sw.check_study(study())
        self.assertEqual((declared["index"], declared["selector"], declared["family"], declared["tickets"]),
                         ("I-08.5", "srs_sdk_baseline", "F4", ["S6.15", "S6.7"]))
        self.assertEqual(declared["job_of"], {"index": "I-08", "study": "experiments/infocom_ws/baseline/baseline.json",
                                              "study_sha256": sb.hashlib.sha256(PARENT.read_bytes()).hexdigest(),
                                              "plan_sha256_16": "04dd661ae1d3a2a9"})
        self.assertEqual([(entry["tag"], entry["occasions"]) for entry in declared["entries"]],
                         [("i4", 4), ("i8", 8), ("i16", 16), ("i32", 32)])
        self.assertEqual(declared["common_target"], COMMON)
        self.assertEqual(declared["place"]["stage"], "o0_reference")
        self.assertTrue(STUDY.read_bytes().isascii())

    def test_the_study_of_i08_has_the_bytes_that_its_accepted_job_ran_on(self):
        # baseline.json is an input of the plan hash of the accepted job (rule 17): the half step declares a study of
        # its own and edits no byte of it.
        self.assertEqual(sb.hashlib.sha256(PARENT.read_bytes()).hexdigest(),
                         "1fbf7bb95377c77e24f027bfcda86d7ba3ce476ab46cb5ce6ef66ea60e04027b")

    def test_the_entries_are_windows_without_overlap_of_a_member_and_the_longest_is_read(self):
        entries = sw.entries_of(sw.check_study(study()), parent())
        self.assertEqual([(entry["tag"], entry["windows_per_member"], entry["kept"]) for entry in entries],
                         [("i4", 8, False), ("i8", 4, False), ("i16", 2, False), ("i32", 1, True)])
        odd = study()
        odd["entries"][0] = {"tag": "i5", "occasions": 5}
        self.assertIn("do not divide the 32 of a member", sw.check(lambda: sw.entries_of(sw.check_study(odd), parent())))
        short = study()
        short["entries"] = short["entries"][:3]
        self.assertIn("the longest entry of the sweep is the interval of the job of I-08",
                      sw.check(lambda: sw.entries_of(sw.check_study(short), parent())))

    def test_a_study_of_another_step_or_with_another_rule_of_the_place_is_refused(self):
        other = study()
        other["index"] = "I-08"
        self.assertIn("is no ws-srs-sweep/v1 record of I-08.5", sw.check(lambda: sw.check_study(other)))
        place = study()
        place["place"]["stage"] = "o1_grid"
        self.assertIn("the stored channel", sw.check(lambda: sw.check_study(place)))
        order = study()
        order["entries"] = list(reversed(order["entries"]))
        self.assertIn("from the shortest to the longest", sw.check(lambda: sw.check_study(order)))
        none = study()
        none["corrections"] = {}
        self.assertIn("rule 28", sw.check(lambda: sw.check_study(none)))
        search = study()
        search["probe"]["bisections"] = 11
        self.assertIn("at most as often", sw.check(lambda: sw.entries_of(sw.check_study(search), parent())))


class ArithmeticTests(unittest.TestCase):
    def test_a_window_of_n_occasions_has_a_doppler_cell_of_200_hz_over_n(self):
        self.assertEqual([sw.doppler_cell_hz(count, PERIOD_S) for count in (4, 8, 16, 32)], [50.0, 25.0, 12.5, 6.25])

    def test_the_alerts_that_a_target_allows_are_counted_in_whole_numbers(self):
        found = {count: sw.targets_of(128 * 32 // count, COMMON) for count in (4, 8, 16, 32)}
        self.assertEqual({count: (item["entry"]["allowed"], item["entry"]["negatives"]) for count, item in found.items()},
                         {4: (10, 1024), 8: (5, 512), 16: (5, 256), 32: (5, 128)})
        self.assertEqual({count: item["common"]["allowed"] for count, item in found.items()}, {4: 40, 8: 20, 16: 10, 32: 5})
        self.assertEqual((found[4]["entry"]["target"], found[8]["entry"]["target"]), (0.01, 0.01))
        self.assertAlmostEqual(found[16]["entry"]["target"], 5 / 256)
        self.assertTrue(all(item["common"]["resolved"] for item in found.values()))

    def test_a_common_target_that_an_entry_does_not_resolve_is_refused_outside_a_quick_job(self):
        self.assertIn("the common target is one that every entry resolves", sw.check(lambda: sw.targets_of(64, COMMON)))
        quick = sw.targets_of(24, COMMON, quick=True)
        self.assertEqual((quick["common"]["allowed"], quick["common"]["resolved"]), (0, False))

    def test_a_member_of_32_occasions_gives_8_4_2_and_1_windows(self):
        self.assertEqual([len(sw.windows_of(32, count)) for count in (4, 8, 16, 32)], [8, 4, 2, 1])
        self.assertEqual(sw.windows_of(32, 16), [(0, 16), (16, 32)])
        self.assertIn("do not divide a member of 32", sw.check(lambda: sw.windows_of(32, 12)))


class PinTests(unittest.TestCase):
    def test_the_cfar_window_of_the_sdk_fits_its_doppler_axis_at_16_and_32_records_and_not_at_4_and_8(self):
        found = {count: sw.doppler_window(PRINTED, count, PERIOD_S, CARRIER_HZ) for count in (4, 8, 16, 32)}
        self.assertEqual({count: (item["doppler_fft"], item["guard_cells"], item["training_cells"], item["needs"],
                                  item["accepted"]) for count, item in found.items()},
                         {4: (8, 6, 2, 17, False), 8: (16, 6, 3, 19, False), 16: (32, 6, 6, 25, True),
                          32: (64, 6, 12, 37, True)})
        self.assertAlmostEqual(found[16]["bin_mps"], 0.535343675, places=9)
        self.assertEqual([found[count]["grouping_cells"] for count in (16, 32)], [1, 2])

    def test_the_message_of_the_sdk_names_the_axis_and_the_window_that_were_read_at_the_pin(self):
        refused = sw.parse_refusal(REFUSED_AT_8)
        read = sw.doppler_window(PRINTED, 8, PERIOD_S, CARRIER_HZ)
        self.assertEqual((refused["axis"], refused["length"], refused["needs"]), (0, read["doppler_fft"], read["needs"]))
        self.assertIsNone(sw.parse_refusal("no uniformly sampled CPI of 128 slots in the selection"))

    def test_a_configuration_without_the_blocks_of_the_window_is_refused(self):
        self.assertIn("does not hold what its CFAR window is formed of",
                      sw.check(lambda: sw.doppler_window({"cfar": {"pfa": 1e-12}}, 8, PERIOD_S, CARRIER_HZ)))

    def test_the_corrections_of_a_results_document_of_the_host_are_those_that_the_study_declares(self):
        # The branch that the doubles of the job never refuse (rule 30 of the testing page): a results document in the
        # shape of the host's, against the study of the tree and with no double between.
        found = sw.corrections_of(results([]))
        self.assertEqual(found, {"phase": "band_xcorr_common", "timing_advance": "per_slot"})
        self.assertEqual(sw.check_corrections(found, study()["corrections"], "a fixture"), found)
        other = results([])
        other["links"][0]["source"]["corrections"]["phase"]["mode"] = "none"
        self.assertIn("names the correction phase in the mode 'none', and the study declares 'band_xcorr_common'",
                      sw.check(lambda: sw.check_corrections(sw.corrections_of(other), study()["corrections"], "x")))
        more = results([])
        more["links"][0]["source"]["corrections"]["clock"] = {"mode": "pll"}
        self.assertIn("names the correction clock in the mode 'pll', and the study declares None",
                      sw.check(lambda: sw.check_corrections(sw.corrections_of(more), study()["corrections"], "x")))
        self.assertIn("names no corrections", sw.check(lambda: sw.corrections_of({"links": [{"source": {}}]})))

    def test_the_resolution_that_the_sdk_states_is_two_changes_of_unit(self):
        stated = sw.resolution_of(results([]), CARRIER_HZ)
        self.assertAlmostEqual(stated["delay_ns"], 16.62, places=2)
        self.assertAlmostEqual(stated["doppler_hz"], 24.75, places=2)
        self.assertIn("range_resolution_m", stated["stated_in"])
        self.assertIn("states no resolution", sw.check(lambda: sw.resolution_of({"links": [{}]}, CARRIER_HZ)))


class WindowTests(unittest.TestCase):
    def test_the_windows_of_two_members_are_decided_one_by_one_and_none_across_two(self):
        made = sw.import_windows(results([((0, 16), [raw(15.0)]), ((16, 32), []), ((32, 48), [raw(15.0), raw(900.0)]),
                                          ((48, 64), [])]), members(2), 32, 16, REGION_100, CARRIER_HZ)
        self.assertEqual([(item["member"], item["window"], item["first_occasion"]) for item in made],
                         [(0, 0, 0), (0, 1, 16), (1, 0, 0), (1, 1, 16)])
        self.assertEqual([item["alert"] for item in made], [True, False, True, False])
        self.assertEqual((made[2]["inside"], made[2]["outside"], len(made[2]["inside_observations"])), (1, 1, 1))
        self.assertEqual(sw.key_of(made[1]), ("ep-0", "b", 16))
        for records in ((24, 40), (8, 24), (0, 32)):
            self.assertIn("are no window of 16 occasions inside one member of 32", sw.check(
                lambda records=records: sw.import_windows(results([(records, [])]), members(2), 32, 16, REGION_100,
                                                          CARRIER_HZ)))

    def test_a_skipped_window_is_ineligible_and_no_miss(self):
        made = sw.import_windows(results([((0, 16), [raw(15.0)])]), members(1), 32, 16, REGION_100, CARRIER_HZ)
        self.assertEqual([item["eligible"] for item in made], [True, False])
        self.assertIn("no uniformly sampled interval", made[1]["reason"])
        counted = sw.counts_of(made)["target_present"]
        self.assertEqual((counted["of"], counted["eligible"], counted["skipped"], counted["detected"], counted["missed"]),
                         (2, 1, 1, 1, 0))

    def test_a_window_decided_twice_another_interval_and_an_unknown_member_are_refused(self):
        twice = results([((0, 16), []), ((0, 16), [])])
        self.assertIn("decided twice on the window 0 of the member 0",
                      sw.check(lambda: sw.import_windows(twice, members(1), 32, 16, REGION_100, CARRIER_HZ)))
        self.assertIn("formed intervals of 8 records, and the entry holds 16", sw.check(
            lambda: sw.import_windows(results([], occasions=8), members(1), 32, 16, REGION_100, CARRIER_HZ)))
        self.assertIn("the member 1, which the trace does not hold", sw.check(
            lambda: sw.import_windows(results([((32, 48), [])]), members(1), 32, 16, REGION_100, CARRIER_HZ)))
        old = dict(results([]), schema="aerial-isac-detection-results/3")
        self.assertIn("is mapped by a step that read it",
                      sw.check(lambda: sw.import_windows(old, members(1), 32, 16, REGION_100, CARRIER_HZ)))

    def test_the_time_of_arrival_that_the_sdk_removed_is_added_back_for_the_records_of_the_window_alone(self):
        toa = {0: [0.0] * 16 + [50.0] * 16}
        made = sw.import_windows(results([((0, 16), [raw(15.0)]), ((16, 32), [raw(15.0)])]), members(1), 32, 16,
                                 REGION_100, CARRIER_HZ, toa)
        self.assertAlmostEqual(made[0]["timing_reference_ns"], 0.0)
        self.assertAlmostEqual(made[1]["timing_reference_ns"], 50.0)
        self.assertAlmostEqual(made[1]["strongest"]["path_time_ns"] - made[0]["strongest"]["path_time_ns"], 50.0)

    def test_the_entry_of_the_whole_member_is_decided_as_the_checker_of_i08_decides_it(self):
        document = results([((0, 32), [raw(15.0)]), ((64, 96), [])], occasions=32)
        mine = sw.import_windows(document, members(3), 32, 32, REGION_100, CARRIER_HZ)
        theirs = sb.import_results(document, members(3), 32, REGION_100, CARRIER_HZ)
        self.assertEqual([(one["eligible"], one["alert"], one["inside"], one["strongest"]) for one in mine],
                         [(two["eligible"], two["alert"], two["inside"], two["strongest"]) for two in theirs])


@unittest.skipIf(np is None, "the place of the target is formed with NumPy")
class PlaceTests(unittest.TestCase):
    @staticmethod
    def channel(pilots, occasions, paths, ports=4):
        tones = 60000.0 * np.arange(pilots)
        times = PERIOD_S * np.arange(occasions)
        made = np.zeros((occasions, ports, pilots), dtype=np.complex128)
        for amplitude, delay_ns, shift_hz in paths:
            made += amplitude * np.exp(-2j * np.pi * tones[None, None, :] * delay_ns * 1e-9) \
                * np.exp(2j * np.pi * shift_hz * times[:, None, None])
        return made.astype("<c8")

    def test_the_place_of_the_target_is_the_moving_path_within_one_cell_at_every_entry(self):
        from ocudu_cuda_isac.episodes import srs_sweep as reader

        for region, pilots in ((REGION_20, 288), (REGION_100, 1632)):
            for count in (4, 8, 16, 32):
                for delay_ns, shift_hz in ((80.0, 25.0), (120.0, -60.0)):
                    held = self.channel(pilots, count, [(1.0, 40.0, 0.0), (0.1, delay_ns, shift_hz)])
                    place = reader.place_of(held, region, region["delay_resolution_ns"], PERIOD_S, 8, 120.0)
                    self.assertLessEqual(abs(place["delay_ns"] - delay_ns), region["delay_resolution_ns"], (pilots, count))
                    self.assertLessEqual(abs(sw.cyclic(place["doppler_hz"] - shift_hz, 200.0)),
                                         sw.doppler_cell_hz(count, PERIOD_S), (pilots, count))
                    self.assertTrue(sb.inside({"path_time_ns": place["delay_ns"], "doppler_hz": place["doppler_hz"]},
                                              region))
                    self.assertGreater(place["peak_over_median_db"], 10.0)

    def test_a_window_in_which_nothing_moves_has_no_place(self):
        from ocudu_cuda_isac.episodes import srs_sweep as reader

        still = self.channel(288, 16, [(1.0, 40.0, 0.0), (0.3, 90.0, 0.0)])
        self.assertIsNone(reader.place_of(still, REGION_20, REGION_20["delay_resolution_ns"], PERIOD_S, 8, 120.0))
        self.assertIn("two occasions or more", sw.check(
            lambda: reader.place_of(still[:1], REGION_20, REGION_20["delay_resolution_ns"], PERIOD_S), reader.KeptError))

    def test_the_bins_of_the_map_are_those_of_the_search_region_closed_below_and_open_above(self):
        from ocudu_cuda_isac.episodes import srs_sweep as reader

        for region, pilots in ((REGION_20, 288), (REGION_100, 1632)):
            for oversampling in (1, 8):
                bins, delays = reader.region_bins(region, region["delay_resolution_ns"], pilots, oversampling)
                self.assertEqual(len(bins), region["delay_bins"] * oversampling)
                self.assertTrue(all(region["delay_ns"][0] <= value < region["delay_ns"][1] for value in delays))
                self.assertTrue(all(0 <= index < oversampling * pilots for index in bins))


class TargetTests(unittest.TestCase):
    PLACE = {"delay_ns": 80.0, "doppler_hz": 25.0}

    def test_an_observation_within_the_stated_resolution_is_at_the_target_and_one_outside_is_not(self):
        near = sw.at_target([seen(90.0, 40.0)], self.PLACE, RESOLUTION, REGION_100)
        self.assertTrue(near["at_target"])
        self.assertAlmostEqual(near["off_delay_ns"], 10.0)
        self.assertAlmostEqual(near["off_doppler_hz"], 15.0)
        self.assertFalse(sw.at_target([seen(100.0, 25.0)], self.PLACE, RESOLUTION, REGION_100)["at_target"])
        self.assertFalse(sw.at_target([seen(80.0, 60.0)], self.PLACE, RESOLUTION, REGION_100)["at_target"])
        both = sw.at_target([seen(150.0, 25.0, snr=90.0), seen(82.0, 26.0, snr=1.0)], self.PLACE, RESOLUTION, REGION_100)
        self.assertTrue(both["at_target"])
        self.assertAlmostEqual(both["nearest"]["path_time_ns"], 82.0)
        self.assertIsNone(sw.at_target([], self.PLACE, RESOLUTION, REGION_100))

    def test_doppler_is_taken_the_shorter_way_round_its_unambiguous_span(self):
        edge = sw.at_target([seen(80.0, -95.0)], {"delay_ns": 80.0, "doppler_hz": 95.0}, RESOLUTION, REGION_100)
        self.assertTrue(edge["at_target"])
        self.assertAlmostEqual(edge["off_doppler_hz"], 10.0)

    def test_an_alert_is_held_to_a_resolution_or_it_is_refused(self):
        self.assertIn("held to a resolution in delay and in Doppler, and none is stated",
                      sw.check(lambda: sw.at_target([seen(80.0, 25.0)], self.PLACE, {"delay_ns": 16.6}, REGION_100)))
        self.assertIn("with the resolution that they were held to, and none is stated",
                      sw.check(lambda: sw.alerts_at_target([], {}, None, REGION_100)))

    def test_a_row_counts_its_alerts_at_the_target_off_it_without_a_place_and_with_a_partner_that_alerts(self):
        decisions = [
            decision("ep-0", 1, 0, True, [seen(82.0, 27.0)]),     # at the target
            decision("ep-0", 1, 16, True, [seen(170.0, 25.0)]),   # off the target, and its partner alerts: shared noise
            decision("ep-1", 1, 0, True, [seen(10.0, -80.0)]),    # off the target, and its partner is quiet
            decision("ep-1", 1, 16, True, [seen(80.0, 25.0)]),    # the target stands still in this window: no place
            decision("ep-2", 1, 0, False),                        # a miss
            decision("ep-2", 1, 16, None, eligible=False),        # skipped
            decision("ep-0", 0, 0, False), decision("ep-0", 0, 16, True, [seen(170.0, 25.0)]),
            decision("ep-1", 0, 0, False), decision("ep-1", 0, 16, False), decision("ep-2", 0, 0, True, [seen(1.0, 1.0)]),
            decision("ep-2", 0, 16, False)]
        places = {("ep-0", "b", 0): self.PLACE, ("ep-0", "b", 16): self.PLACE, ("ep-1", "b", 0): self.PLACE,
                  ("ep-1", "b", 16): None, ("ep-2", "b", 0): self.PLACE, ("ep-2", "b", 16): self.PLACE}
        made = sw.alerts_at_target(decisions, places, RESOLUTION, REGION_100)
        self.assertEqual((made["detected"], made["placed"], made["at_target"], made["off_target"], made["no_place"]),
                         (4, 3, 1, 2, 1))
        self.assertEqual((made["partner_alerts"], made["off_target_with_a_partner_that_alerts"]), (1, 1))
        self.assertEqual((made["beyond_resolution"], made["exceeds"]), (2, True))
        self.assertEqual(made["resolution"], RESOLUTION)
        self.assertAlmostEqual(made["distance"]["delay_ns"]["max"], 90.0)
        self.assertAlmostEqual(made["distance"]["delay_ns"]["min"], -70.0)
        # In Doppler the three placed alerts lie +2, 0 and, the shorter way round from -80 to +25 Hz, +95 Hz off.
        self.assertAlmostEqual(made["distance"]["doppler_hz"]["median"], 2.0)
        self.assertAlmostEqual(made["distance"]["doppler_hz"]["max"], 95.0)
        self.assertEqual(len(made["windows"]), 4)

    def test_this_project_places_nothing_and_states_its_scores_above_every_target_absent_one(self):
        scores, labels = [3.0, 1.5, 0.2, 2.5, 0.1, -1.0], [1, 1, 1, 0, 0, 0]
        pairs, firsts = ["a", "b", "c", "a", "b", "c"], [0, 0, 0, 0, 0, 0]
        made = sw.separation(scores, labels, pairs, firsts, 1.0)
        self.assertEqual((made["above_every_target_absent"], made["of"], made["partner_alerts"]), (1, 3, 1))
        self.assertEqual((made["largest_target_absent"], made["smallest_target_present"]), (2.5, 0.2))


class EntryTests(unittest.TestCase):
    def test_a_frozen_record_of_an_entry_holds_its_hash_and_read_no_target_present_window(self):
        self.assertEqual(sw.check_entry(entry_record())["state"], "decided")
        edited = entry_record()
        edited["pfa"]["entry"] = "9.00e-01"
        self.assertIn("does not have the hash it names", sw.check(lambda: sw.check_entry(edited)))

    def test_an_entry_whose_threshold_was_searched_on_a_target_present_window_is_refused(self):
        positives = "/job/ota_100mhz/trace/positives/srs_iq.trace"
        for changes in ({"read_before_the_freeze": {"target_absent": True, "target_present": True}},
                        {"trace": {"case": "positives", "label": 1, "file": positives, "sha256": SHA},
                         "commands": [["aerial-isac", "detect-measured", "--capture", positives]]},
                        {"commands": [["aerial-isac", "detect-measured", "--capture", positives]]}):
            self.assertIn("its threshold was searched on a target-present window",
                          sw.check(lambda changes=changes: sw.check_entry(entry_record(**changes))))

    def test_a_setting_that_the_arm_does_not_list_and_a_value_over_its_target_are_refused(self):
        unlisted = entry_record(changed=[{"setting": "--guard-width", "as_shipped": None, "at_point": ["1", "2"]}])
        self.assertIn("changes the setting --guard-width", sw.check(lambda: sw.check_entry(unlisted)))
        over = entry_record(operating_points={"entry": {"negatives": 256, "allowed": 5, "met": True, "alerts": 6},
                                              "common": {"negatives": 256, "allowed": 10, "met": True, "alerts": 9}})
        self.assertIn("at most the allowed target-absent windows alert", sw.check(lambda: sw.check_entry(over)))

    def test_a_blocked_entry_states_the_message_of_a_run_and_no_value(self):
        blocked = blocked_record(REFUSED_AT_8, 8)
        self.assertEqual(sw.check_entry(blocked)["state"], "blocked")
        self.assertEqual(blocked["blocked_by"], "refusal_of_the_configuration")
        silent = blocked_record(REFUSED_AT_8, 8, reason=None)
        self.assertIn("states the message that a run of the SDK showed", sw.check(lambda: sw.check_entry(silent)))

    def test_a_failed_run_is_no_answer_of_the_sdk(self):
        # The last line of the run that the first job of the step recorded as a blocked cell, on the Spark on
        # 2026-12-11: an error of the device, and nothing that the SDK says of its configuration or its intervals.
        read = sw.doppler_window(PRINTED, 16, PERIOD_S, CARRIER_HZ)
        self.assertIsNone(sw.answer_of(DEVICE_ERROR, read))
        self.assertIsNone(sw.answer_of("", read))
        self.assertIsNone(sw.answer_of(None, read))
        self.assertIsNone(sw.answer_of("Killed", read))
        refusal = sw.answer_of(REFUSED_AT_8, sw.doppler_window(PRINTED, 8, PERIOD_S, CARRIER_HZ))
        self.assertEqual((refusal["blocked_by"], refusal["refusal"], refusal["no_interval"], refusal["as_read_at_the_pin"]),
                         ("refusal_of_the_configuration", {"axis": 0, "length": 16, "needs": 19}, None, True))
        # The same message at an entry whose window was read otherwise at the pin is an answer, and not the reading.
        self.assertFalse(sw.answer_of(REFUSED_AT_8, read)["as_read_at_the_pin"])
        formed = sw.answer_of("no uniformly sampled CPI of 16 slots in the selection", read)
        self.assertEqual((formed["blocked_by"], formed["refusal"], formed["no_interval"], formed["as_read_at_the_pin"]),
                         ("no_interval_formed", None, {"slots": 16}, None))
        self.assertEqual(sw.BLOCKED_BY, ("refusal_of_the_configuration", "no_interval_formed"))

    def test_a_blocked_entry_rests_on_an_answer_of_the_sdk_and_on_no_failed_run(self):
        # What the first job froze at demo_20mhz for 16 occasions: blocked, with the error of the device as its reason.
        failed = blocked_record(DEVICE_ERROR, 16)
        said = sw.check(lambda: sw.check_entry(failed))
        self.assertIn("is no answer of the SDK about its configuration or its intervals", said)
        self.assertIn("it is run again, and it is no blocked cell", said)
        # An answer about the intervals blocks an entry as an answer about the configuration does.
        self.assertEqual(sw.check_entry(blocked_record("no uniformly sampled CPI of 16 slots in the selection", 16))
                         ["blocked_by"], "no_interval_formed")
        # A refusal that names another window than the one read at the pin is a reading to correct, and no record.
        self.assertIn("the reading is corrected before the entry is frozen",
                      sw.check(lambda: sw.check_entry(blocked_record(REFUSED_AT_8, 16))))
        # The record states what its message says, and nothing else.
        self.assertIn("its record states another reason or another window",
                      sw.check(lambda: sw.check_entry(blocked_record(REFUSED_AT_8, 8, blocked_by="no_interval_formed"))))
        self.assertIn("its record states another reason or another window",
                      sw.check(lambda: sw.check_entry(blocked_record(REFUSED_AT_8, 8, blocked_by=None))))
        self.assertIn("is decided and names what it is blocked by",
                      sw.check(lambda: sw.check_entry(entry_record(blocked_by="refusal_of_the_configuration"))))


class RowTests(unittest.TestCase):
    def test_a_row_of_each_chain_holds_its_fields_and_adds_up(self):
        self.assertEqual(sw.check_row(row("f4-100-i16-entry-sdk-at_point", sw.CHAIN_SDK))["state"], "decided")
        self.assertEqual(sw.check_row(row("f4-100-i16-entry-project", sw.CHAIN_PROJECT))["state"], "decided")
        self.assertEqual((sw.row_id("ota_100mhz", "i16", "common", sw.CHAIN_SDK),
                          sw.row_id("demo_20mhz", "i4", "entry", sw.CHAIN_PROJECT)),
                         ("f4-100-i16-common-sdk-at_point", "f4-20-i4-entry-project"))
        self.assertEqual((sw.cell_id("ota_100mhz", "i16", sw.CHAIN_SDK), sw.cell_id("ota_100mhz", "i32", sw.CHAIN_SDK, True),
                          sw.cell_id("demo_20mhz", "i32", sw.CHAIN_PROJECT, True)),
                         ("f4-100-i16-sdk-at_point", "f4-100-sdk-at_point", "f4-20-project"))
        short = row("x", sw.CHAIN_SDK)
        short["detection"]["target_present"]["missed"] = 55
        self.assertIn("do not add up to their denominators", sw.check(lambda: sw.check_row(short)))

    def test_a_row_that_states_alerts_at_the_target_without_its_resolution_is_refused(self):
        bare = row("x", sw.CHAIN_SDK)
        bare["at_target"].pop("resolution")
        self.assertIn("states alerts at the target without the resolution that they were held to",
                      sw.check(lambda: sw.check_row(bare)))
        none = row("x", sw.CHAIN_SDK, at_target=None)
        self.assertIn("states how many of its alerts lie at the target", sw.check(lambda: sw.check_row(none)))
        wrong = row("x", sw.CHAIN_SDK)
        wrong["at_target"]["at_target"] = 190
        self.assertIn("do not add up to the detected windows", sw.check(lambda: sw.check_row(wrong)))

    def test_a_blocked_row_states_its_reason_and_no_detection(self):
        blocked = row("x", sw.CHAIN_SDK, state="blocked", reason=REFUSED_AT_8, detection=None, at_target=None,
                      operating_point=None)
        self.assertEqual(sw.check_row(blocked)["state"], "blocked")
        self.assertIn("is blocked: it states the reason that a run showed",
                      sw.check(lambda: sw.check_row(dict(blocked, reason=None))))

    def test_a_row_of_this_project_reports_its_floor_and_blocks_none_under_it(self):
        under = row("x", sw.CHAIN_PROJECT)
        under["floor"].update(value=0.6, holds=False)
        self.assertEqual(sw.check_row(under)["state"], "decided")
        other = row("x", sw.CHAIN_PROJECT)
        other["floor"]["kind"] = "arm_of_a_pair"
        self.assertIn("an entry under it is reported as that", sw.check(lambda: sw.check_row(other)))


class PairTests(unittest.TestCase):
    def setUp(self):
        self.sdk = row("f4-100-i16-entry-sdk-at_point", sw.CHAIN_SDK)
        self.project = row("f4-100-i16-entry-project", sw.CHAIN_PROJECT)

    def test_a_pair_varies_the_chain_at_one_interval_and_one_target(self):
        pair = sw.check_pair(self.sdk, self.project)
        self.assertEqual((pair["varies"], pair["entry"], pair["target"], pair["first"], pair["second"]),
                         (["chain"], "i16", "entry", self.sdk["id"], self.project["id"]))

    def test_a_pair_whose_arms_differ_in_occasions_is_refused(self):
        longer = row("f4-100-i32-entry-sdk-at_point", sw.CHAIN_SDK,
                     entry={"tag": "i32", "occasions": 32, "windows_per_member": 1},
                     interval={"occasions": 32, "period_ms": 5.0, "duration_ms": 160.0})
        self.assertIn("differ in occasions: occasions is 32 and 16", sw.check(lambda: sw.check_pair(longer, self.project)))

    def test_a_head_that_names_the_record_of_another_entry_is_refused(self):
        named = dict(self.project, baseline_record_sha256=OTHER)
        self.assertIn("it names the record of no other entry", sw.check(lambda: sw.check_pair(self.sdk, named)))

    def test_a_blocked_arm_another_target_and_another_region_are_refused(self):
        blocked = dict(self.sdk, state="blocked", reason=REFUSED_AT_8, detection=None, at_target=None, operating_point=None)
        self.assertIn("is blocked and is the arm of no pair", sw.check(lambda: sw.check_pair(blocked, self.project)))
        common = dict(self.project, target="common")
        self.assertIn("differ in target", sw.check(lambda: sw.check_pair(self.sdk, common)))
        region = copy.deepcopy(self.project)
        region["search_region"]["delay_ns"] = [0.0, 1.0]
        self.assertIn("differ in search region", sw.check(lambda: sw.check_pair(self.sdk, region)))
        rule = copy.deepcopy(self.project)
        rule["operating_point"]["allowed"] = 10
        self.assertIn("differ in the rule of the operating point", sw.check(lambda: sw.check_pair(self.sdk, rule)))
        self.assertIn("holds an arm of the baseline and the chain of this project",
                      sw.check(lambda: sw.check_pair(self.project, self.sdk)))

    def test_a_row_at_its_ceiling_is_named_as_that(self):
        full = row("x", sw.CHAIN_SDK)
        full["detection"]["target_present"].update(detected=256, missed=0)
        self.assertTrue(sw.ceiling(full))
        self.assertFalse(sw.ceiling(self.sdk))


class SummaryTests(unittest.TestCase):
    def test_the_shortest_entry_at_which_a_chain_detects_is_stated_for_each_noise_level(self):
        def at(tag, count, low, high):
            return row(f"x-{tag}", sw.CHAIN_PROJECT, entry={"tag": tag, "occasions": count, "windows_per_member": 1},
                       by_condition={"all": [0, 0, 0, 0], "snr_db": {"10.0": [low, 40, 0, 40], "30.0": [high, 40, 0, 40]},
                                     "clutter": {}})

        blocked = row("x-i4", sw.CHAIN_SDK, entry={"tag": "i4", "occasions": 4, "windows_per_member": 8}, state="blocked")
        made = sw.shortest([at("i32", 32, 40, 40), at("i8", 8, 19, 36), at("i16", 16, 20, 40), blocked], [0.5, 0.9])
        self.assertEqual((made["entries"], made["blocked"]), (["i4", "i8", "i16", "i32"], ["i4"]))
        self.assertEqual(made["snr_db"]["10.0"]["shortest_entry_at"], {"0.5": "i16", "0.9": "i32"})
        self.assertEqual(made["snr_db"]["30.0"]["shortest_entry_at"], {"0.5": "i8", "0.9": "i8"})
        self.assertEqual(made["snr_db"]["10.0"]["detected_of"], {"i8": [19, 40], "i16": [20, 40], "i32": [40, 40]})


if __name__ == "__main__":
    unittest.main()
