#!/usr/bin/env python3
"""Implementation index I-19 unit gate, the checker (selector srs_suppressor):
python tests/unit/test_srs_suppressor.py -v

The learned suppressor of the released SRS chain, a step of the review addendum of the workshop
paper. This module holds the unit vectors of the card that need no SDK and no array: the study,
the cell, the cadence, the importer, the rows and the pairs, on fixtures.

  the study of the tree is declared, and it is refused by the tools of I-07 and of I-08 as their
  studies are by the checker of this step; those two studies have the hashes that the files of
  the tree name them by
  the constant CELLS and the axis cell of the sealed module are what they were, the third cell
  loads under a constant of its own, and a profile under a name of neither constant is refused
  a profile whose carrier, slot rate or comb lies outside what the record of the checkpoint
  holds is refused before a set is planned, with both values
  a range rate of -1 m/s at 3.62499 GHz is a Doppler of +12.09 Hz
  ten intervals every 50 occasions need 490, and an entry of fewer is refused with both numbers
  a trace in which two members share a link is refused, and so is one under rx_drift whose
  values are not those of the file of the pin or whose seed the study does not declare
  a run whose checkpoint has another hash than the record is no arm
  a decision on one of the intervals that fill the history is in no count of a row
  a pair whose arms differ in the detection file, in the interval, in its cadence, in the
  condition, in the search region or in the rule of the operating point is refused, and so is
  a pair of as_shipped with at_point
  the seeded faults of I-08: an installed file that differs from the pin by one byte, a changed
  setting that an arm does not list, and an import of the SDK by the sensing core
"""

import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.episodes import cell as cells  # noqa: E402
from ocudu_cuda_isac.evaluation import channel_sources as cs  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

STUDY_FILE = ROOT / "experiments/infocom_ws/addendum/suppressor/suppressor.json"
STUDY = json.loads(STUDY_FILE.read_text(encoding="ascii"))
COMMIT = "c8c4f2ceadddccd744165030de7ed379a9ad0db8"
CARRIER = 3_624_990_000.0
SHA = "ab" * 32


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint():
    """A record of the preflight as the job forms it, for the chain that the page of the pin states for v0.1.0."""
    record = {
        "schema": sp.CHECKPOINT_SCHEMA, "index": sp.INDEX, "label": sp.LABEL,
        "sdk": {"name": sp.SDK_NAME, "commit": COMMIT, "version": "1.1.0"},
        "weights": {"repository": "nvidia/aerial-isac-neural-mti", "revision": "v0.1.0", "file": "neural_mti.pt",
                    "path": "build/aerial-isac-neural-mti/neural_mti_v0.1.0.pt", "sha256": SHA,
                    "sha256_named_by_the_pin": SHA, "bytes": 1},
        "early_access": True, "trained_on": "simulation alone",
        "trained_chain": {"carrier_freq_hz": CARRIER, "subcarrier_spacing_hz": 30000.0, "slot_rate_hz": 400.0,
                          "window_size": 40, "fft_size_delay": 4096, "fft_size_doppler": 128, "svd_num_clutter": 1,
                          "srs_config_idx": 61, "srs_comb_size": 2, "n_ant": 4},
        "train_config": {}, "derived": {}, "tolerance": {"bin_relative": 0.02},
        "detection_file": {"path": "neural-mti.json", "sha256": SHA},
        "simulation_file": {"path": "neural-mti-sim.json", "sha256": SHA, "snapshot_interval_s": 0.125,
                            "impairments": dict(STUDY["impairments"]["expected"])},
        "cadence": {}, "answer": {}, "refusals": {}, "software": {}, "utc": "2026-12-17T00:00:00Z"}
    record["sha256"] = sp.sha256_of(record)
    return record


def cadence():
    return sp.cadence_of(STUDY, 400.0)


def region():
    return sp.search_region(1632, 2, 30000.0, STUDY, 0.0025)


def results(members, intervals=10, observed=(), skipped=(), n_slots=40, step=50):
    """A results document of the SDK for some members: observed and skipped name (member, interval)."""
    links = []
    for item in members:
        snapshots = []
        for number in range(intervals):
            if (item["member"], number) in skipped:
                continue
            found = [{"range_m": 30.0, "velocity_mps": -1.0, "snr": 20.0}] if (item["member"], number) in observed else []
            snapshots.append({"records": [number * step, number * step + n_slots], "los_range_m": 12.0,
                              "observations": found})
        links.append({"link_id": f"{item['imsi']}->RU",
                      "source": {"imsi": item["imsi"], "n_slots": n_slots,
                                 "corrections": {"timing_advance": {"mode": "per_slot", "max_abs_us": 10.0},
                                                 "phase": {"mode": "band_xcorr_common"}}},
                      "snapshots": snapshots})
    return {"schema": sp.SDK_RESULTS_SCHEMA, "detection_config": {"neural_mti": None}, "links": links}


def members(count, case="a"):
    return [{"member": number, "imsi": sp.identity_of(STUDY["trace"], number)[1], "episode_id": f"ep-{number}",
             "case": case, "label": int(case == "b")} for number in range(count)]


def row(arm="svd", condition="rx_drift", point="at_point", entries=4, alerts=0, detected=3, role=sp.FAMILY):
    """A decided row of F15 on some entries, with two decided intervals of ten for each member."""
    decided = 2 * entries
    flags = sp.flags_of(STUDY, arm, "/w/neural_mti.pt", "1.00e-06" if point == "at_point" else None)
    made = {
        "schema": sp.ROW_SCHEMA, "id": sp.row_id("sdk", arm, condition, point), "role": role, "family": sp.FAMILY,
        "cells": [], "cell": "sdk_100mhz", "set": "ws_srs_sdk_100", "group": "validation", "chain": sp.CHAIN_SDK,
        "arm": arm, "stage": sp.STAGE, "reads": "a trace", "state": "decided", "reason": None,
        "interval": {"occasions": 40, "step_occasions": 50, "snapshot_interval_s": 0.125, "intervals_per_member": 10,
                     "decided_per_member": 2},
        "search_region": region(), "antennas": 4, "occasions": {"sha256": SHA, "members": 2 * entries, "records": 980 * entries},
        "operating_point": {"group": "validation", "negatives": decided, "allowed": 5, "target": 0.04, "met": True,
                            "alerts": alerts, "pfa": "1.00e-06"},
        "detection": {"target_present": {"of": decided, "eligible": decided, "skipped": 0, "detected": detected,
                                         "missed": decided - detected},
                      "target_absent": {"of": decided, "eligible": decided, "skipped": 0, "alerts": alerts,
                                        "quiet": decided - alerts}},
        "by_condition": None, "acquisition": None, "baseline_record_sha256": SHA,
        "made_of": {"suppressor": arm, "condition": condition, "point": point,
                    "checkpoint": {"early_access": True, "trained_on": "simulation alone", "sha256": SHA},
                    "impairments": {"function": sp.IMPAIR_FUNCTION, "seed": 20261217,
                                    "values": dict(STUDY["impairments"]["expected"])} if condition == "rx_drift" else None,
                    "detection_file_sha256": SHA, "flags": [str(word) for word in flags],
                    "traces": {"negatives": SHA, "positives": SHA}},
        "label": sp.LABEL, "graded": False}
    return made


class StudyTests(unittest.TestCase):
    def test_the_study_of_the_tree_is_declared_under_the_label_addendum(self):
        study = sp.check_study(copy.deepcopy(STUDY))
        self.assertEqual((study["index"], study["selector"], study["family"], study["label"]),
                         ("I-19", "srs_suppressor", "F15", "addendum"))
        self.assertEqual(list(study["arms"]), ["svd", "svd_neural_mti"])
        self.assertEqual((study["conditions"], study["pair_of_record"]), (["rx_drift", "as_estimated"], "rx_drift"))
        self.assertEqual(study["protocol"], {"protocol": "W", "version": 1})
        self.assertNotIn("status", json.dumps(study["protocol"]))
        self.assertEqual(study["sdk"]["detection_file"], "examples/simulation/parking-lot/neural-mti.json")
        self.assertEqual(study["impairments"]["expected"], {"ta_jitter_ns": 0.295, "phase_random_walk_deg": 2.0, "cfo_hz": 5.0})
        self.assertEqual(sb.settings_of(study["base_flags"]), {"--cpi-slots": "40", "--snapshot-interval-s": "0.125",
                                                               "--no-plot": True})

    def test_a_study_that_sets_more_than_the_suppressor_in_an_arm_is_refused(self):
        for change, text in (
                (lambda s: s["arms"]["svd"]["flags"].extend(["--pfa", "1e-6"]), "sets the suppressor and nothing else"),
                (lambda s: s.update(group="held_out"), "the group held_out is read by I-20 alone"),
                (lambda s: s["protocol"].update(status="frozen"), "protocol holds the fields protocol, version"),
                (lambda s: s["cell"].update(name="ota_100mhz"), "no entry of the axis cell"),
                (lambda s: s["impairments"].update(function="mine.impair"), "forms no impairment of its own"),
                (lambda s: s["points"]["at_point"].update(changes=["--pfa", "--cpi-slots"]), "changes --pfa and no other"),
                (lambda s: s["controls"][0].update(flags=["--pfa", "1e-3"]), "which an arm, a point or a run sets"),
                (lambda s: s.update(conditions=["as_estimated", "rx_drift"]), "the pair of record"),
                (lambda s: s["base_flags"].__setitem__(1, "32"), "name the interval and the cadence of the study")):
            study = copy.deepcopy(STUDY)
            change(study)
            self.assertIn(text, sp.check(lambda study=study: sp.check_study(study)) or "")

    def test_the_study_is_refused_by_the_tools_of_i07_and_i08_as_theirs_are_by_this_one(self):
        self.assertRaises((cs.SourceMatrixError, ValueError, KeyError), cs.check_study, copy.deepcopy(STUDY))
        self.assertRaises((sb.BaselineError, ValueError, KeyError), sb.check_study, copy.deepcopy(STUDY))
        for name in ("experiments/infocom_ws/sources/sources.json", "experiments/infocom_ws/baseline/baseline.json"):
            theirs = json.loads((ROOT / name).read_text(encoding="ascii"))
            self.assertIn("the study of the suppressor holds the fields", sp.check(lambda theirs=theirs: sp.check_study(theirs)))

    def test_the_studies_of_i07_and_i08_have_the_hashes_that_the_tree_names_them_by(self):
        sources = digest(ROOT / STUDY["occasions"]["study_of"])
        baseline = json.loads((ROOT / "experiments/infocom_ws/baseline/baseline.json").read_text(encoding="ascii"))
        self.assertEqual(sources, STUDY["occasions"]["study_sha256"])
        self.assertEqual(sources, baseline["job_of"]["study_sha256"])
        self.assertIn(digest(ROOT / "experiments/infocom_ws/baseline/baseline.json"),
                      (ROOT / "experiments/infocom_ws/baseline/sweep.json").read_text(encoding="ascii"))

    def test_held_out_is_refused_without_the_frozen_record_of_the_addendum(self):
        self.assertEqual(sp.check_group("validation"), "validation")
        self.assertIn("only behind the frozen record of the addendum", sp.check(lambda: sp.check_group("held_out")))
        self.assertIn("read by no step of the addendum", sp.check(lambda: sp.check_group("reserve")))
        body = {"schema": sp.ADDENDUM_SCHEMA, "protocol_seal": sp.SEAL_OF_VERSION_1 + "0" * 48}
        frozen = dict(body, seal={"sha256": sp.sha256_of(body)})
        self.assertEqual(sp.check_group("held_out", frozen), "held_out")
        self.assertIn("does not have the seal", sp.check(lambda: sp.check_group("held_out", dict(frozen, note="edited"))))


class CellTests(unittest.TestCase):
    def test_the_axis_cell_keeps_its_two_entries_and_the_third_cell_is_registered_beside_it(self):
        self.assertEqual(tuple(cells.CELLS), ("demo_20mhz", "ota_100mhz"))
        self.assertEqual(tuple(cells.CELLS), tuple(ws.AXES["cell"]))
        self.assertEqual(tuple(cells.ADDENDUM_CELLS), ("sdk_100mhz",))
        self.assertEqual(sorted(cells.registry()), ["demo_20mhz", "ota_100mhz"])
        profile = cells.load("sdk_100mhz")
        self.assertEqual((profile["cell"], profile["carrier"]["carrier_hz"], profile["tdd"]["pattern"]),
                         ("sdk_100mhz", 3624990000, "DDDSU"))
        reason = None
        try:
            cells.load("lab_40mhz")
        except cells.CellError as error:
            reason = str(error)
        self.assertIn("is no entry of the axis cell: demo_20mhz, ota_100mhz, and no cell of the addendum: sdk_100mhz", reason)

    def test_the_bytes_of_the_two_profiles_of_protocol_w_are_those_of_the_sealed_protocol(self):
        protocol = json.loads((ROOT / "experiments/infocom_ws/protocol.json").read_text(encoding="ascii"))
        for name in cells.CELLS:
            self.assertEqual(digest(ROOT / "configs/cells" / f"{name}.json"), protocol["cell_profiles"][name]["sha256"], name)
        self.assertNotIn("sdk_100mhz", protocol["cell_profiles"])

    def test_the_third_cell_is_the_one_that_the_checkpoint_states(self):
        record = sp.check_checkpoint(checkpoint(), COMMIT)
        facts = sp.check_cell(cells.load("sdk_100mhz"), record)
        self.assertEqual((facts["carrier_hz"], facts["slot_rate_hz"], facts["comb_size"], facts["configuration_index"],
                          facts["antennas"]), (CARRIER, 400.0, 2, 61, 4))
        self.assertEqual(sp.cell_refusals(cells.load("sdk_100mhz"), record), [])

    def test_a_cell_outside_what_the_checkpoint_holds_is_refused_with_both_values(self):
        record = checkpoint()
        found = sp.cell_refusals(cells.load("ota_100mhz"), record)
        self.assertIn("the slot rate of the SRS of ota_100mhz is 200 occasions a second, and the checkpoint was trained on "
                      "400 occasions a second", found)
        self.assertTrue(any("3.50000 GHz at 200 occasions a second" in text and "3.62499 GHz at 400" in text
                            and "the velocity bin is" in text for text in found), found)
        reason = sp.check(lambda: sp.check_cell(cells.load("demo_20mhz"), record))
        self.assertIn("the checkpoint refuses the cell demo_20mhz", reason)
        self.assertIn("the SRS configuration index of demo_20mhz is", reason)
        # One setting at a time, on the profile of the third cell: the carrier, the slot rate and the comb.
        for change, text in (
                (lambda p: p["carrier"].update(carrier_hz=3_500_000_000), "the carrier of sdk_100mhz is 3.50000 GHz"),
                (lambda p: p["sources"]["srs"].update(period_slots=10), "the slot rate of the SRS of sdk_100mhz is 200"),
                (lambda p: p["sources"]["srs"]["configuration"].update(comb_size=4),
                 "the comb of sdk_100mhz is 4, and the checkpoint was trained on 2")):
            profile = copy.deepcopy(cells.load("sdk_100mhz"))
            change(profile)
            self.assertIn(text, sp.check(lambda profile=profile: sp.check_cell(profile, record)))

    def test_a_run_whose_checkpoint_has_another_hash_than_the_record_is_no_arm(self):
        record = checkpoint()
        record["weights"]["sha256"] = "cd" * 32
        record["sha256"] = sp.sha256_of({key: value for key, value in record.items() if key != "sha256"})
        self.assertIn("a run with another file is no arm", sp.check(lambda: sp.check_checkpoint(record, COMMIT)))
        edited = checkpoint()
        edited["trained_on"] = "the room"
        self.assertIn("was edited after the preflight wrote it", sp.check(lambda: sp.check_checkpoint(edited, COMMIT)))
        self.assertIn("the lock names", sp.check(lambda: sp.check_checkpoint(checkpoint(), "0" * 40)))


class CadenceTests(unittest.TestCase):
    def test_ten_intervals_every_50_occasions_need_490(self):
        made = cadence()
        self.assertEqual((made["interval_occasions"], made["step_occasions"], made["occasions"], made["intervals"]),
                         (40, 50, 490, 10))
        self.assertEqual((made["decided_intervals"], made["history_intervals"]), ([8, 9], list(range(8))))
        self.assertEqual(sp.check_entry_occasions(490, STUDY, 400.0)["needed_occasions"], 490)
        self.assertEqual(sp.check(lambda: sp.check_entry_occasions(489, STUDY, 400.0)),
                         "10 intervals every 50 occasions need 490, and an entry holds 489")
        probe = sp.cadence_of(STUDY, 400.0, 90)
        self.assertEqual((probe["intervals"], probe["decided_intervals"], probe["history_intervals"]), (2, [0, 1], []))
        self.assertIn("a whole number of occasions", sp.check(lambda: sp.cadence_of(STUDY, 300.0)))

    def test_a_range_rate_of_minus_1_m_per_s_at_3_62499_ghz_is_plus_12_09_hz(self):
        self.assertAlmostEqual(sb.doppler_hz(-1.0, CARRIER), 12.09, places=2)
        self.assertAlmostEqual(sp.doppler_cell_mps(CARRIER, 0.1), 0.827, places=3)

    def test_the_search_region_is_computed_from_the_profile_of_the_cell(self):
        made = region()
        self.assertEqual((made["delay_bins"], made["doppler_hz"], made["doppler_unambiguous_hz"]),
                         (20, [-100.0, 100.0], [-200.0, 200.0]))
        self.assertAlmostEqual(made["delay_resolution_ns"], 10.212, places=3)
        wide = copy.deepcopy(STUDY)
        wide["search_region"]["doppler_bound_hz"] = 250.0
        self.assertIn("lies outside the unambiguous span", sp.check(lambda: sp.search_region(1632, 2, 30000.0, wide, 0.0025)))


class TraceTests(unittest.TestCase):
    def report(self, condition="rx_drift", **changes):
        links = [{"member": number, "rnti": sp.identity_of(STUDY["trace"], number)[0],
                  "imsi": sp.identity_of(STUDY["trace"], number)[1]} for number in range(2)]
        drift = None if condition != "rx_drift" else {"function": sp.IMPAIR_FUNCTION, "seed": STUDY["impairments"]["seed"],
                                                      "values": dict(STUDY["impairments"]["expected"])}
        made = {"schema": sp.TRACE_SCHEMA, "condition": condition, "export": {"sha256": SHA}, "links": links, "members": 2,
                "one_member_per_link": True, "impairments": drift}
        made.update(changes)
        return made

    def test_each_member_is_a_link_of_its_own(self):
        self.assertEqual(sp.identity_of(STUDY["trace"], 0), (17921, "001010000000001"))
        self.assertEqual(sp.identity_of(STUDY["trace"], 63), (17984, "001010000000064"))
        self.assertEqual(len({sp.identity_of(STUDY["trace"], number)[1] for number in range(64)}), 64)

    def test_a_trace_in_which_two_members_share_a_link_is_refused(self):
        report = self.report()
        report["links"][1]["imsi"] = report["links"][0]["imsi"]
        reason = sp.check(lambda: sp.check_trace(report, "rx_drift", STUDY, SHA))
        self.assertIn("two members share a link: the members 0 and 1 have the IMSI 001010000000001", reason)
        shared = members(2)
        shared[1]["imsi"] = shared[0]["imsi"]
        self.assertIn("two members share a link", sp.check(lambda: sp.import_results(
            results(members(2)), shared, cadence(), region(), CARRIER)))

    def test_a_trace_names_its_condition_and_the_impairments_of_the_file_of_the_pin(self):
        self.assertIs(sp.check_trace(self.report(), "rx_drift", STUDY, SHA)["one_member_per_link"], True)
        self.assertIsNone(sp.check_trace(self.report("as_estimated"), "as_estimated", STUDY, SHA)["impairments"])
        self.assertIn("was written under 'as_estimated'", sp.check(lambda: sp.check_trace(
            self.report("as_estimated"), "rx_drift", STUDY, SHA)))
        other = self.report()
        other["impairments"]["values"]["cfo_hz"] = 50.0
        self.assertIn("are not those of the file of the pin", sp.check(lambda: sp.check_trace(other, "rx_drift", STUDY, SHA)))
        seeded = self.report()
        seeded["impairments"]["seed"] = 7
        self.assertIn("under the seed that the study declares", sp.check(lambda: sp.check_trace(seeded, "rx_drift", STUDY, SHA)))
        self.assertIn("names its impairments", sp.check(lambda: sp.check_trace(
            self.report("as_estimated", impairments={"function": sp.IMPAIR_FUNCTION}), "as_estimated", STUDY, SHA)))
        self.assertIn("is not that of the export of this job", sp.check(lambda: sp.check_trace(
            self.report(), "rx_drift", STUDY, "0" * 64)))

    def test_a_request_under_rx_drift_names_the_file_of_the_pin_by_its_hash_and_the_declared_seed(self):
        made = sp.trace_request(STUDY, "rx_drift", cadence(), "/pin/neural-mti-sim.json", SHA)
        self.assertEqual(made["impairments"], {"file": "/pin/neural-mti-sim.json", "sha256": SHA,
                                               "expected": STUDY["impairments"]["expected"], "seed": 20261217})
        self.assertEqual(made["cadence"], {"interval_occasions": 40, "step_occasions": 50, "intervals": 10})
        self.assertNotIn("impairments", sp.trace_request(STUDY, "as_estimated", cadence()))
        self.assertIn("names the file of the pin by its hash", sp.check(lambda: sp.trace_request(STUDY, "rx_drift", cadence())))
        self.assertIn("under which condition", sp.check(lambda: sp.trace_request(STUDY, "as_measured", cadence())))


class DecisionTests(unittest.TestCase):
    def test_an_interval_alerts_where_an_observation_lies_inside_the_search_region(self):
        found = sp.import_results(results(members(2, "b"), observed={(0, 8), (0, 9), (1, 3)}), members(2, "b"), cadence(),
                                  region(), CARRIER)
        self.assertEqual(len(found), 20)
        by = {(item["member"], item["interval"]): item for item in found}
        self.assertTrue(by[(0, 9)]["alert"])
        self.assertAlmostEqual(by[(0, 9)]["strongest"]["doppler_hz"], 12.09, places=2)
        self.assertAlmostEqual(by[(0, 9)]["strongest"]["path_time_ns"], 100.07, places=2)
        self.assertEqual((by[(0, 9)]["predecessors"], by[(0, 0)]["predecessors"], by[(1, 8)]["predecessors"]), (9, 0, 8))
        self.assertEqual([item["decided"] for item in found if item["member"] == 1], [False] * 8 + [True, True])

    def test_a_decision_on_an_interval_that_fills_the_history_is_in_no_count_of_a_row(self):
        found = sp.import_results(results(members(2, "b"), observed={(0, 8), (1, 3), (1, 4)}), members(2, "b"), cadence(),
                                  region(), CARRIER)
        counts = sp.counts_of(found)["target_present"]
        self.assertEqual((counts["of"], counts["eligible"], counts["detected"], counts["missed"]), (4, 4, 1, 3))
        history = sp.history_of(found)
        self.assertEqual(sorted(history, key=int), [str(number) for number in range(8)])
        self.assertEqual((history["3"]["target_present"]["detected"], history["3"]["target_present"]["of"]), (1, 2))
        self.assertEqual(sp.predecessors_of(found), {"8": 2, "9": 2})
        counted = row(entries=2)
        counted["detection"]["target_absent"].update(of=5, eligible=5, quiet=5)
        self.assertIn("is in no count of a row", sp.check(lambda: sp.check_row(counted)))

    def test_an_interval_that_the_sdk_skipped_is_ineligible_and_stays_in_its_denominator(self):
        found = sp.import_results(results(members(2), skipped={(0, 9), (1, 2)}), members(2), cadence(), region(), CARRIER)
        counts = sp.counts_of(found)["target_absent"]
        self.assertEqual((counts["of"], counts["eligible"], counts["skipped"]), (4, 3, 1))
        late = [item for item in found if item["member"] == 1 and item["decided"]]
        self.assertEqual([item["predecessors"] for item in late], [7, 8])
        self.assertEqual(sp.predecessors_of(found), {"7": 1, "8": 2})

    def test_results_that_are_not_those_of_the_cadence_or_of_the_members_are_refused(self):
        self.assertIn("is no interval of the cadence", sp.check(lambda: sp.import_results(
            results(members(1), step=40), members(1), cadence(), region(), CARRIER)))
        self.assertIn("formed intervals of 32 records", sp.check(lambda: sp.import_results(
            results(members(1), n_slots=32), members(1), cadence(), region(), CARRIER)))
        self.assertIn("is no member of the trace", sp.check(lambda: sp.import_results(
            results(members(2)), members(1), cadence(), region(), CARRIER)))
        other = results(members(1))
        other["schema"] = "aerial-isac-detection-results/5"
        self.assertIn("a results document of another version", sp.check(lambda: sp.import_results(
            other, members(1), cadence(), region(), CARRIER)))
        self.assertFalse(sp.stage_ran(results(members(1))))
        self.assertEqual(sp.corrections_of(results(members(2))),
                         [{"phase": {"mode": "band_xcorr_common"}, "timing_advance": {"max_abs_us": 10.0, "mode": "per_slot"}}])


class SettingTests(unittest.TestCase):
    def test_an_arm_sets_the_suppressor_and_a_point_the_false_alarm_setting(self):
        self.assertEqual(sp.flags_of(STUDY, "svd", "/w/x.pt"),
                         ["--cpi-slots", "40", "--snapshot-interval-s", "0.125", "--no-plot", "--no-neural-mti"])
        self.assertEqual(sp.flags_of(STUDY, "svd_neural_mti", "/w/x.pt", "1.00e-06")[-4:],
                         ["--neural-mti", "/w/x.pt", "--pfa", "1.00e-06"])
        self.assertIn("is no arm of the study", sp.check(lambda: sp.flags_of(STUDY, "svd_neural_mti_adapted", "/w/x.pt")))
        changed = sp.changed_settings(sp.flags_of(STUDY, "svd_neural_mti", "/w/x.pt"), sp.flags_of(STUDY, "svd", "/w/x.pt"))
        self.assertEqual([item["setting"] for item in changed], ["--neural-mti", "--no-neural-mti"])
        self.assertEqual(sp.check_changed(changed, sp.ARM_FLAGS, "the arms"), changed)

    def test_a_changed_setting_that_the_study_does_not_list_is_refused(self):
        first = sp.flags_of(STUDY, "svd_neural_mti", "/w/x.pt") + ["--guard-width", "4", "3"]
        reason = sp.check(lambda: sp.check_changed(sp.changed_settings(first, sp.flags_of(STUDY, "svd", "/w/x.pt")),
                                                   sp.ARM_FLAGS, "the arms"))
        self.assertIn("differ in the setting --guard-width", reason)
        self.assertIn("which the study does not list", reason)
        one = {"cfar": {"pfa": 1e-12, "guard": 1}, "neural_mti": None, "output": {"dir": "a"}}
        two = {"cfar": {"pfa": 1e-6, "guard": 1}, "neural_mti": {"checkpoint": "/w/x.pt", "n_integrated": 8},
               "output": {"dir": "b"}}
        self.assertEqual([item["key"] for item in sp.config_changes(one, two, sp.ARM_FLAGS + ("--pfa",))],
                         ["cfar.pfa", "neural_mti.n_integrated"])
        self.assertIn("differ in cfar.pfa", sp.check(lambda: sp.config_changes(one, two, sp.ARM_FLAGS)))
        three = copy.deepcopy(two)
        three["cfar"]["guard"] = 2
        self.assertIn("differ in cfar.guard", sp.check(lambda: sp.config_changes(one, three, sp.ARM_FLAGS + ("--pfa",))))

    def test_the_rule_of_the_operating_point_is_that_of_the_study(self):
        self.assertEqual(sp.allowed_of(STUDY, 128)["allowed"], 5)
        wrong = copy.deepcopy(STUDY)
        wrong["points"]["at_point"]["allowed"]["alerts"] = 6
        self.assertIn("allows 5 alerts of 128 validation negatives, and the study declares 6 of 128",
                      sp.check(lambda: sp.allowed_of(wrong, 128)))

    def test_an_installed_file_that_differs_from_the_pin_by_one_byte_is_refused(self):
        pinned = {"src/aerial_isac/pipeline/neural_mti/stage.py": "aa" * 32}
        found = sb.compare_files(pinned, {"src/aerial_isac/pipeline/neural_mti/stage.py": "ab" * 32})
        self.assertEqual(found["differing"], ["src/aerial_isac/pipeline/neural_mti/stage.py"])
        self.assertIn("differs from the file of the pin by at least one byte", sp.check(lambda: sb.check_files(found)))

    def test_no_module_of_this_project_imports_the_sdk(self):
        pattern = re.compile(r"^\s*(import|from)\s+aerial_isac\b", re.MULTILINE)
        self.assertTrue(pattern.search("import numpy\nfrom aerial_isac.pipeline import e3_trace\n"))
        found = [path.relative_to(ROOT).as_posix() for path in sorted((ROOT / "src").rglob("*.py"))
                 if pattern.search(path.read_text(encoding="utf-8", errors="replace"))]
        self.assertEqual(found, [])
        for name in ("scripts/run_srs_suppressor.py", "tests/integration/srs_suppressor.py"):
            self.assertIsNone(pattern.search((ROOT / name).read_text(encoding="ascii")), name)


class RowTests(unittest.TestCase):
    def test_a_row_of_f15_has_the_fields_of_a_baseline_row_and_names_its_condition_and_its_checkpoint(self):
        made = sp.check_row(row(), "sdk_100mhz")
        self.assertEqual(sorted(made), sorted(sb.ROW_FIELDS))
        self.assertEqual((made["id"], made["family"], made["label"], made["graded"]),
                         ("f15-sdk-svd-drift-point", "F15", "addendum", False))
        self.assertEqual(sp.row_id("sdk", "svd_neural_mti", "as_estimated", "as_shipped"), "f15-sdk-nmti-est-shipped")
        self.assertEqual(sp.row_id("sdk", "svd", "rx_drift", role="control", name="phase_none"), "x-sdk-svd-drift-phase_none")
        self.assertIn("the checker of", str(self.refusal(sb.check_row, row())))
        for change, text in (
                (lambda r: r.update(cell="ota_100mhz"), "the checkpoint refuses the cells of protocol W"),
                (lambda r: r.update(label="staged"), "under the label addendum"),
                (lambda r: r.update(graded=True), "that grades nothing"),
                (lambda r: r["made_of"].update(condition="as_measured"), "names the condition of the receive chain"),
                (lambda r: r["made_of"]["checkpoint"].update(early_access=False), "is in early access"),
                (lambda r: r["made_of"].update(impairments=None), "was run under impairments and names their values"),
                (lambda r: r.update(baseline_record_sha256=None), "names no frozen record of the points"),
                (lambda r: r["detection"]["target_present"].update(detected=9), "do not add up"),
                (lambda r: r["operating_point"].update(alerts=6) or r["detection"]["target_absent"].update(alerts=6, quiet=2),
                 "says that its operating point is met with 6 alerts where 5 are allowed")):
            changed = row()
            change(changed)
            self.assertIn(text, sp.check(lambda changed=changed: sp.check_row(changed)) or "", text)
        estimated = row(condition="as_estimated")
        estimated["made_of"]["impairments"] = {"function": sp.IMPAIR_FUNCTION}
        self.assertIn("was run on the estimates as they are and names impairments", sp.check(lambda: sp.check_row(estimated)))

    @staticmethod
    def refusal(action, *arguments):
        try:
            action(*arguments)
        except (sb.BaselineError, ValueError, KeyError) as error:
            return f"the checker of I-08 refuses it: {error}"
        return None

    def test_a_pair_of_f15_varies_the_suppressor_alone(self):
        pair = sp.check_pair(row("svd_neural_mti"), row("svd"))
        self.assertEqual((pair["varies"], pair["first"], pair["second"], pair["condition"], pair["point"]),
                         (["suppressor"], "f15-sdk-nmti-drift-point", "f15-sdk-svd-drift-point", "rx_drift", "at_point"))
        shipped = sp.check_pair(row("svd_neural_mti", point="as_shipped"), row("svd", point="as_shipped"))
        self.assertEqual(shipped["point"], "as_shipped")

    def test_a_pair_whose_arms_differ_in_more_than_the_suppressor_is_refused(self):
        for what, change in (
                ("the detection file", lambda r: r["made_of"].update(detection_file_sha256="cd" * 32)),
                ("the interval", lambda r: r["interval"].update(occasions=80, step_occasions=100)),
                ("the cadence of the interval", lambda r: r["interval"].update(step_occasions=100)),
                ("the search region", lambda r: r["search_region"].update(doppler_hz=[-50.0, 50.0])),
                ("the rule of the operating point", lambda r: r["operating_point"].update(allowed=6)),
                ("the occasions they read", lambda r: r["occasions"].update(sha256="cd" * 32)),
                ("the traces they read", lambda r: r["made_of"]["traces"].update(negatives="cd" * 32)),
                ("the frozen record of their points", lambda r: r.update(baseline_record_sha256="cd" * 32))):
            first = row("svd_neural_mti")
            change(first)
            reason = sp.check(lambda first=first: sp.check_pair(first, row("svd")))
            self.assertIn(f"differ in {what}", reason or "", what)
            self.assertIn("varies the suppressor alone", reason)
        self.assertIn("differ in the condition of the receive chain", sp.check(lambda: sp.check_pair(
            row("svd_neural_mti", condition="as_estimated"), row("svd"))))
        self.assertIn("as_shipped is paired with as_shipped and at_point with at_point", sp.check(lambda: sp.check_pair(
            row("svd_neural_mti", point="as_shipped"), row("svd"))))
        extra = row("svd_neural_mti")
        extra["made_of"]["flags"] += ["--phase-mode", "none"]
        self.assertIn("differ in the setting --phase-mode", sp.check(lambda: sp.check_pair(extra, row("svd"))))

    def test_a_blocked_arm_two_arms_of_one_kind_and_a_control_form_no_pair(self):
        blocked = row("svd")
        blocked.update(state="blocked", reason="the rule is not met", detection=None)
        self.assertIn("is blocked and is the arm of no pair", sp.check(lambda: sp.check_pair(row("svd_neural_mti"), blocked)))
        self.assertIn("holds an arm with the network and the arm svd", sp.check(lambda: sp.check_pair(row("svd"), row("svd"))))
        self.assertIn("holds an arm with the network and the arm svd", sp.check(lambda: sp.check_pair(
            row("svd_neural_mti"), row("svd_neural_mti"))))
        control = row("svd_neural_mti", role="control")
        self.assertIn("holds two rows of the released chain", sp.check(lambda: sp.check_pair(control, row("svd"))))
        unmet = row("svd", alerts=6)
        unmet["operating_point"].update(met=False, alerts=6)
        self.assertIn("does not meet the rule of its operating point", sp.check(lambda: sp.check_pair(
            row("svd_neural_mti"), unmet)))

    def test_the_table_of_a_pair_counts_the_decided_intervals_that_both_arms_decided_on(self):
        first = {("e1", "b", 8): (True, True), ("e1", "b", 9): (True, False), ("e2", "b", 8): (False, None)}
        second = {("e1", "b", 8): (True, True), ("e1", "b", 9): (True, True), ("e2", "b", 8): (True, True)}
        self.assertEqual(sp.pair_table(first, second),
                         {"both": 1, "first_only": 0, "second_only": 1, "neither": 0, "not_compared": 1})


class PlannedCellTests(unittest.TestCase):
    def test_the_planned_cells_of_f15_are_lines_of_the_addendum_and_no_cells_of_protocol_w(self):
        lines = sp.cell_lines(STUDY)
        self.assertEqual([line["id"] for line in lines],
                         ["f15-sdk-svd-drift-shipped", "f15-sdk-nmti-drift-shipped", "f15-sdk-svd-drift-point",
                          "f15-sdk-nmti-drift-point", "f15-sdk-svd-est-shipped", "f15-sdk-nmti-est-shipped",
                          "f15-sdk-svd-est-point", "f15-sdk-nmti-est-point"])
        protocol = json.loads((ROOT / "experiments/infocom_ws/protocol.json").read_text(encoding="ascii"))
        for line in lines:
            self.assertIs(sp.check_cell_line(line, STUDY), line)
            self.assertIn("addendum", line["labels"])
            self.assertEqual((line["family"], line["cell_profile"], line["group"]), ("F15", "sdk_100mhz", "held_out"))
            self.assertRaises(ws.WorkshopError, ws.check_cell, line, ws.families_of(protocol))
        self.assertEqual([line["paired_with"] for line in lines[:2]], [None, "f15-sdk-svd-drift-shipped"])
        unlabeled = dict(lines[0], labels=["early_access"])
        self.assertIn("does not carry the label addendum", sp.check(lambda: sp.check_cell_line(unlabeled, STUDY)))
        moved = copy.deepcopy(lines[0])
        moved["run"]["axes"]["cell"] = "ota_100mhz"
        self.assertIn("is no planned cell of F15", sp.check(lambda: sp.check_cell_line(moved, STUDY)))

    def test_the_cells_that_i20_set_into_the_tree_are_the_lines_that_this_step_forms(self):
        # The tool of the addendum, as I-18 built it, handed every line of a cell list to the sealed checker of a
        # cell, which refuses a cell of F15: this step shipped no list, and its lines were those of its job. I-20
        # extended that tool to hold a line of F15 to the checker of this module and set the lines into the tree.
        # They are the lines that this module forms of the study, and no other.
        path = ROOT / "experiments/infocom_ws/addendum/suppressor/cells.jsonl"
        held = [json.loads(text) for text in path.read_text(encoding="ascii").splitlines() if text.strip()]
        self.assertEqual(held, sp.cell_lines(STUDY))
        self.assertEqual(path.read_text(encoding="ascii"),
                         "".join(json.dumps(line, sort_keys=True) + "\n" for line in sp.cell_lines(STUDY)))


if __name__ == "__main__":
    unittest.main()
