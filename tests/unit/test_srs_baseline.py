#!/usr/bin/env python3
"""Implementation index I-08 unit gate, the checker (selector srs_sdk_baseline):
python tests/unit/test_srs_baseline.py -v

What stands between the released SRS chain and a row of family F4, on fixtures: the declared
study of the tree; the two changes of unit that map an observation of the SDK onto the axes of
the study; the rule of an alert and of a skipped interval; the search of cfar.pfa behind a
runner that is a function; the settings of two command lines; an environment against its pin,
file for file; and the rows and the pairs. Standard library only: no NumPy, no SDK, no GPU.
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
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
import run_srs_baseline as tool  # noqa: E402

STUDY = ROOT / "experiments/infocom_ws/baseline/baseline.json"
REGION_100 = sb.search_region(1632, 2, 30000.0, 200.0, 0.005)
REGION_20 = sb.search_region(288, 2, 30000.0, 200.0, 0.005)
CARRIER_HZ = 3.5e9
SHA = "ab" * 32


def study():
    return json.loads(STUDY.read_text(encoding="ascii"))


def raw(range_m, velocity_mps=-2.0, snr=10.0):
    return {"range_m": range_m, "velocity_mps": velocity_mps, "snr": snr, "power": snr}


def results(snapshots, occasions=32, mode="per_slot", schema=sb.SDK_RESULTS_SCHEMA):
    return {"schema": schema, "links": [{
        "source": {"n_slots": occasions, "corrections": {"timing_advance": {"mode": mode, "max_abs_us": 10.0}}},
        "snapshots": [{"records": list(records), "los_range_m": 12.0, "observations": found}
                      for records, found in snapshots]}]}


def members(count, label=1):
    return [{"member": index, "episode_id": f"ep-{index}", "case": "b" if label else "a", "label": label}
            for index in range(count)]


def row(identifier, chain, arm=None, **changes):
    made = {"schema": sb.ROW_SCHEMA, "id": identifier, "role": "F4", "family": "F4", "cells": [identifier],
            "cell": "ota_100mhz", "set": "ws_srs_100", "group": "validation", "chain": chain, "arm": arm,
            "stage": sb.STAGE, "reads": "a fixture", "state": "decided", "reason": None,
            "interval": {"occasions": 32, "period_ms": 5.0, "duration_ms": 160.0}, "search_region": copy.deepcopy(REGION_100),
            "antennas": 4, "occasions": {"members": 256, "records": 8192, "sha256": SHA},
            "operating_point": {"group": "validation", "negatives": 128, "allowed": 5, "target": 5 / 128, "met": True,
                                "alerts": 4},
            "detection": {"target_present": {"of": 128, "eligible": 128, "skipped": 0, "detected": 90, "missed": 38},
                          "target_absent": {"of": 128, "eligible": 128, "skipped": 0, "alerts": 4, "quiet": 124}},
            "by_condition": None, "acquisition": None, "baseline_record_sha256": SHA,
            "made_of": {"changed": [{"setting": "--pfa", "as_shipped": None, "at_point": "1e-6"}],
                        "listed": ["--cpi-slots", "--snapshot-interval-s", "--pfa"]},
            "label": sb.LABEL, "graded": False}
    made.update(changes)
    return made


class StudyTests(unittest.TestCase):
    def test_the_study_of_the_tree_is_declared_and_names_the_job_and_the_file_it_reads(self):
        declared = sb.check_study(study())
        self.assertEqual((declared["index"], declared["selector"], declared["family"], declared["tickets"]),
                         ("I-08", "srs_sdk_baseline", "F4", ["S6.15", "S6.7"]))
        self.assertEqual(declared["job_of"]["plan_sha256_16"], "a95a203c08afbed5")
        self.assertEqual(tool.digest(ROOT / declared["job_of"]["study"]), declared["job_of"]["study_sha256"])
        self.assertEqual((declared["group"], declared["stated_cell"], declared["interval"]), ("validation", "ota_100mhz",
                                                                                              {"occasions": 32}))
        # What the card fixes. What the owner may still declare before the job, the source of the time of arrival, the
        # controls and a test of the SDK that is expected to fail, is checked by check_study and pinned by no case.
        self.assertLessEqual(set(declared["arms"]["at_point"]["changes"]), set(sb.ALLOWED_CHANGES))
        self.assertIn("--pfa", declared["arms"]["at_point"]["changes"])
        self.assertGreaterEqual(declared["floor"]["value"], 0.75)
        self.assertTrue(all(control["id"] not in sb.ARMS for control in declared["controls"]))
        self.assertTrue(STUDY.read_bytes().isascii())

    def test_the_arm_at_point_may_change_the_interval_and_the_false_alarm_setting_and_nothing_else(self):
        changed = study()
        changed["arms"]["at_point"]["changes"].append("--guard-width")
        self.assertIn("and no other setting; the study lists '--guard-width'", sb.check(lambda: sb.check_study(changed)))
        clash = study()
        clash["controls"][0]["flags"] = ["--pfa", "1e-3"]
        self.assertIn("sets --pfa, which an arm or a run sets", sb.check(lambda: sb.check_study(clash)))

    def test_a_study_that_reads_another_group_or_another_time_of_arrival_is_refused(self):
        held = study()
        held["group"] = "held_out"
        self.assertIn("no held-out entry is read before the freeze", sb.check(lambda: sb.check_study(held)))
        other = study()
        other["trace"]["time_of_arrival"] = "estimated_here"
        self.assertIn("pin or zero", sb.check(lambda: sb.check_study(other)))
        window = study()
        window["windows"][0]["occasions"] = 16
        self.assertIn("the interval of the pair", sb.check(lambda: sb.check_study(window)))


class MappingTests(unittest.TestCase):
    def test_a_path_length_of_30_m_is_a_bistatic_path_time_of_100_07_ns(self):
        self.assertAlmostEqual(sb.path_time_ns(30.0), 100.07, places=2)

    def test_a_path_that_shortens_by_1_m_per_s_at_3_5_ghz_is_plus_11_67_hz(self):
        self.assertAlmostEqual(sb.doppler_hz(-1.0, CARRIER_HZ), 11.67, places=2)
        self.assertLess(sb.doppler_hz(1.0, CARRIER_HZ), 0)

    def test_the_search_region_is_the_delay_bins_of_the_view_and_the_unambiguous_doppler(self):
        self.assertEqual((REGION_20["delay_bins"], REGION_100["delay_bins"]), (4, 20))
        self.assertAlmostEqual(REGION_100["delay_resolution_ns"], 10.2124, places=3)
        self.assertAlmostEqual(REGION_20["delay_resolution_ns"], 57.8704, places=3)
        self.assertEqual(REGION_100["doppler_hz"], [-100.0, 100.0])
        for region in (REGION_20, REGION_100):
            low, high = region["delay_ns"]
            self.assertAlmostEqual(low, -0.5 * region["delay_resolution_ns"])
            self.assertAlmostEqual(high, (region["delay_bins"] - 0.5) * region["delay_resolution_ns"])
            self.assertLessEqual(region["delay_bound_ns"], high + region["delay_resolution_ns"])

    def test_the_time_that_the_sdk_removed_is_added_back(self):
        toa = [40.0, 41.0, 39.0, 40.5]
        self.assertEqual(sb.timing_reference_ns(toa, "none", 10.0), 0.0)
        self.assertAlmostEqual(sb.timing_reference_ns(toa, "per_slot", 10.0), 40.25)
        self.assertAlmostEqual(sb.timing_reference_ns(toa, "window_median", 10.0), 40.25)
        self.assertEqual(sb.timing_reference_ns([20000.0] * 4, "per_slot", 10.0), 0.0)
        found = sb.observation_of(raw(12.0), CARRIER_HZ, 40.0)
        self.assertAlmostEqual(found["path_time_ns"], sb.path_time_ns(12.0) + 40.0)
        self.assertIn("no finite number", sb.check(lambda: sb.observation_of(raw(float("nan")), CARRIER_HZ)))


class DecisionTests(unittest.TestCase):
    def test_two_observations_inside_and_one_outside_are_one_alert_with_the_stronger(self):
        found = [sb.observation_of(item, CARRIER_HZ) for item in (raw(15.0, snr=8.0), raw(30.0, snr=20.0),
                                                                   raw(150.0, snr=99.0))]
        made = sb.decide(found, REGION_100)
        self.assertEqual((made["alert"], made["observations"], made["inside"], made["outside"]), (True, 3, 2, 1))
        self.assertEqual(made["strongest"]["snr"], 20.0)
        self.assertAlmostEqual(made["strongest"]["path_time_ns"], 100.07, places=2)
        quiet = sb.decide([sb.observation_of(raw(150.0, snr=99.0), CARRIER_HZ)], REGION_100)
        self.assertEqual((quiet["alert"], quiet["strongest"], quiet["outside"]), (False, None, 1))

    def test_a_skipped_interval_is_ineligible_and_no_miss(self):
        document = results([((0, 32), [raw(15.0)]), ((64, 96), [])])
        decisions = sb.import_results(document, members(3), 32, REGION_100, CARRIER_HZ)
        self.assertEqual([item["eligible"] for item in decisions], [True, False, True])
        self.assertEqual([item["alert"] for item in decisions], [True, None, False])
        self.assertIn("no uniformly sampled interval", decisions[1]["reason"])
        counted = sb.counts_of(decisions)["target_present"]
        self.assertEqual(counted, {"of": 3, "eligible": 2, "skipped": 1, "detected": 1, "missed": 1})
        absent = sb.counts_of(sb.import_results(document, members(3, label=0), 32, REGION_100, CARRIER_HZ))
        self.assertEqual(absent["target_absent"], {"of": 3, "eligible": 2, "skipped": 1, "alerts": 1, "quiet": 1})

    def test_results_that_are_not_those_of_the_members_are_refused(self):
        for document, text in ((results([((16, 48), [])]), "not the records of one member"),
                               (results([((0, 32), []), ((0, 32), [])]), "decided twice on the member 0"),
                               (results([((96, 128), [])]), "which the trace does not hold"),
                               (results([((0, 32), [])], occasions=128), "intervals of 128 records"),
                               (results([((0, 32), [])], schema="aerial-isac-detection-results/5"), "another version"),
                               (results([((0, 32), [{"range_m": 1.0}])]), "holds range_m, velocity_mps and snr")):
            self.assertIn(text, sb.check(lambda document=document: sb.import_results(document, members(3), 32,
                                                                                     REGION_100, CARRIER_HZ)))

    def test_an_observation_is_placed_with_the_time_of_arrival_that_the_sdk_removed(self):
        document = results([((0, 32), [raw(0.9)])])
        without = sb.import_results(document, members(1), 32, REGION_100, CARRIER_HZ, {0: [0.0] * 32})[0]
        shifted = sb.import_results(document, members(1), 32, REGION_100, CARRIER_HZ, {0: [250.0] * 32})[0]
        self.assertTrue(without["alert"])
        self.assertFalse(shifted["alert"])
        self.assertAlmostEqual(shifted["timing_reference_ns"], 250.0)
        kept = sb.import_results(results([((0, 32), [raw(0.9)])], mode="none"), members(1), 32, REGION_100, CARRIER_HZ,
                                 {0: [250.0] * 32})[0]
        self.assertTrue(kept["alert"])


class SearchTests(unittest.TestCase):
    SEARCH = {"log10_low": -15.0, "log10_high": -1.0, "bisections": 10, "digits": 3}

    def runner(self, knee):
        """A detector whose alerts among 128 negatives rise with cfar.pfa: none below the knee, and more above it."""
        self.ran = []

        def evaluate(text):
            self.ran.append(text)
            import math
            return max(0, int(4 * (math.log10(float(text)) - knee)))
        return evaluate

    def test_the_search_freezes_the_largest_value_that_meets_the_rule(self):
        found = sb.search_pfa(self.runner(-6.0), 1e-12, self.SEARCH, 5)
        self.assertTrue(found["met"])
        self.assertEqual(found["steps"][0]["why"], "the value of the shipped detection file")
        self.assertLessEqual(found["alerts"], 5)
        self.assertEqual(len(self.ran), len(set(self.ran)))
        self.assertLessEqual(found["runs"], 2 + self.SEARCH["bisections"])
        larger = [step for step in found["steps"] if step["log10"] > float.fromhex(float(found["steps"][0]["log10"]).hex())
                  and step["meets"]]
        self.assertTrue(all(step["log10"] <= max(s["log10"] for s in found["steps"] if s["meets"]) for step in larger))
        self.assertAlmostEqual(max(step["log10"] for step in found["steps"] if step["meets"]),
                               __import__("math").log10(float(found["pfa"])))
        self.assertTrue(found["monotone"])
        self.assertTrue(any(not step["meets"] for step in found["steps"]))

    def test_a_shipped_value_that_lets_too_many_through_is_searched_downward(self):
        found = sb.search_pfa(self.runner(-14.0), 1e-12, self.SEARCH, 5)
        self.assertTrue(found["met"])
        self.assertLess(float(found["pfa"]), 1e-12)
        self.assertFalse(found["steps"][0]["meets"])

    def test_the_bounds_of_the_search_are_stated_where_it_ends_at_one(self):
        upper = sb.search_pfa(lambda text: 0, 1e-12, self.SEARCH, 5)
        self.assertEqual((upper["met"], upper["at_bound"], upper["pfa"], upper["runs"]), (True, "upper", "1.00e-01", 2))
        lower = sb.search_pfa(lambda text: 9, 1e-12, self.SEARCH, 5)
        self.assertEqual((lower["met"], lower["at_bound"], lower["pfa"], lower["runs"]), (False, "lower", None, 2))
        self.assertIn("outside the bounds", sb.check(lambda: sb.search_pfa(lambda text: 0, 0.5, self.SEARCH, 5)))


class SettingsTests(unittest.TestCase):
    SHIPPED = ["--cpi-slots", "128", "--snapshot-interval-s", "0.32", "--no-plot"]
    POINT = ["--cpi-slots", "32", "--snapshot-interval-s", "0.32", "--no-plot", "--pfa", "3.16e-07"]
    LISTED = ["--cpi-slots", "--snapshot-interval-s", "--pfa"]

    def test_every_setting_that_differs_is_named_with_both_values(self):
        changed = sb.changed_settings(self.SHIPPED, self.POINT)
        self.assertEqual(changed, [{"setting": "--cpi-slots", "as_shipped": "128", "at_point": "32"},
                                   {"setting": "--pfa", "as_shipped": None, "at_point": "3.16e-07"}])
        self.assertEqual(sb.check_changed(changed, self.LISTED), changed)
        local = sb.changed_settings(self.SHIPPED + ["--capture", "a", "-o", "x"], self.POINT + ["--capture", "b", "-o", "y"])
        self.assertEqual(local, changed)

    def test_a_changed_setting_that_at_point_does_not_list_is_refused(self):
        for extra, name in ((["--guard-width", "4", "3"], "--guard-width"), (["--ta-mode", "none"], "--ta-mode"),
                            (["-c", "another.json"], "--config"), (["--device", "cpu"], "--device")):
            reason = sb.check(lambda extra=extra: sb.check_changed(sb.changed_settings(self.SHIPPED, self.POINT + extra),
                                                                   self.LISTED))
            self.assertIn(f"changes the setting {name}", reason)
            self.assertIn("does not list it", reason)
        self.assertIn("follows no flag", sb.check(lambda: sb.settings_of(["128", "--cpi-slots"])))

    def test_the_effective_configuration_may_differ_where_a_listed_setting_changes_it(self):
        shipped = {"cfar": {"pfa": 1e-12, "guard_width": [3.0, 2.0]}, "output": {"dir": "a"}}
        point = {"cfar": {"pfa": 3.16e-7, "guard_width": [3.0, 2.0]}, "output": {"dir": "b"}}
        self.assertEqual(sb.config_changes(shipped, point, self.LISTED),
                         [{"key": "cfar.pfa", "as_shipped": 1e-12, "at_point": 3.16e-7}])
        point["cfar"]["guard_width"] = [4.0, 2.0]
        self.assertIn("differs from the shipped one in cfar.guard_width", sb.check(
            lambda: sb.config_changes(shipped, point, self.LISTED)))

    def test_the_lines_of_the_sdk_and_of_its_tests_are_read(self):
        line = "per CPI: median 2.13 ms, p99 3.50 ms, max 4.01 ms, against the shortest snapshot interval, 320 ms"
        self.assertEqual(sb.parse_per_cpi("x\n" + line), {"median_ms": 2.13, "p99_ms": 3.5, "max_ms": 4.01,
                                                          "snapshot_interval_ms": 320.0})
        self.assertIsNone(sb.parse_per_cpi("no line"))
        counted = sb.parse_pytest("...\n1 failed, 1708 passed, 189 skipped, 4 warnings in 140.65s (0:02:20)\n")
        self.assertEqual((counted["passed"], counted["failed"], counted["skipped"], counted["errors"]), (1708, 1, 189, 0))
        self.assertEqual(sb.pfa_text(-12.0, 3), "1.00e-12")


class EnvironmentTests(unittest.TestCase):
    def tree(self, root, files):
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(text)
        return root

    def test_an_installed_file_that_differs_from_the_pin_by_one_byte_is_refused(self):
        files = {"src/aerial_isac/pipeline/detection.py": b"PFA = 1e-6\n", "src/aerial_isac/sensing/cfar.py": b"X = 1\n",
                 "requirements.txt": b"numpy==2.4.6\ntorch==2.13.0  # pinned\n"}
        with tempfile.TemporaryDirectory() as temp:
            pin, installed = self.tree(Path(temp) / "pin", files), self.tree(Path(temp) / "installed", files)
            (installed / "src" / "__pycache__").mkdir()
            (installed / "src" / "__pycache__" / "x.pyc").write_bytes(b"cache")
            pinned = {name: tool.digest(pin / name) for name in tool.listing_of(pin)}
            same = sb.compare_files(pinned, tool.hashes_under(installed))
            self.assertEqual((same["compared"], same["differing"], same["missing"], same["extra"]), (3, [], [], []))
            self.assertEqual(sb.check_files(same), same)
            self.assertEqual(tool.requirements_of(pin / "requirements.txt"), {"numpy": "2.4.6", "torch": "2.13.0"})
            path = installed / "src/aerial_isac/pipeline/detection.py"
            data = bytearray(path.read_bytes())
            data[6] ^= 1
            path.write_bytes(bytes(data))
            changed = sb.compare_files(pinned, tool.hashes_under(installed))
            self.assertEqual(changed["differing"], ["src/aerial_isac/pipeline/detection.py"])
            reason = sb.check(lambda: sb.check_files(changed))
            self.assertIn("src/aerial_isac/pipeline/detection.py differs from the file of the pin by at least one byte", reason)
            path.write_bytes(files["src/aerial_isac/pipeline/detection.py"])
            (installed / "src/aerial_isac/pipeline/patched.py").write_bytes(b"Y = 2\n")
            self.assertIn("is installed and is no file of the pin", sb.check(
                lambda: sb.check_files(sb.compare_files(pinned, tool.hashes_under(installed)))))
            (installed / "src/aerial_isac/pipeline/patched.py").unlink()
            (installed / "src/aerial_isac/sensing/cfar.py").unlink()
            self.assertIn("is a file of the pin and is not installed", sb.check(
                lambda: sb.check_files(sb.compare_files(pinned, tool.hashes_under(installed)))))

    def record(self):
        files = {"compared": 76, "differing": [], "missing": [], "extra": []}
        return {"schema": sb.VERIFY_SCHEMA, "sdk": {"commit": "c8" * 20}, "pins": {"status": 0, "line": "ok"},
                "files": dict(files), "export": dict(files, compared=403), "requirements": {"differing": []},
                "tests": {"status": 0, "passed": 1700, "failed": 0, "skipped": 100, "errors": 0, "summary": "1700 passed",
                          "failures": [], "declared_to_fail": [], "undeclared": []}, "passed": True}

    def test_a_record_of_verify_proves_the_environment_or_names_what_does_not(self):
        self.assertEqual(sb.check_verify(self.record(), "c8" * 20)["passed"], True)
        for change, text in ((lambda r: r["files"].update(differing=["src/aerial_isac/sensing/cfar.py"]), "by at least one byte"),
                             (lambda r: r["export"].update(missing=["examples/simulation/detection.json"]), "the export"),
                             (lambda r: r["pins"].update(status=1, line="expected pristine checkout"), "did not verify"),
                             (lambda r: r["requirements"].update(differing=[{"name": "torch", "pinned": "2.13.0",
                                                                             "installed": "2.15.0"}]), "the SDK pins 2.13.0"),
                             (lambda r: r["tests"].update(status=1, failed=1, failures=["tests/a.py::b"],
                                                          undeclared=["tests/a.py::b"]), "does not declare to fail"),
                             (lambda r: r["tests"].update(passed=0), "did not pass"),
                             (lambda r: r.update(passed=False), "does not say that it passed")):
            changed = self.record()
            change(changed)
            self.assertIn(text, sb.check(lambda changed=changed: sb.check_verify(changed, "c8" * 20)))
        self.assertIn("the lock names", sb.check(lambda: sb.check_verify(self.record(), "00" * 20)))
        declared = self.record()
        declared["tests"].update(status=1, failed=1, failures=["tests/a.py::b"], declared_to_fail=["tests/a.py::b"])
        self.assertTrue(sb.check_verify(declared, "c8" * 20)["passed"])


class RowTests(unittest.TestCase):
    def test_a_pair_of_f4_varies_the_chain_alone(self):
        baseline, project = row("f4-100-sdk-at_point", sb.CHAIN_SDK, "at_point"), row("f4-100-project", sb.CHAIN_PROJECT)
        pair = sb.check_pair(baseline, project)
        self.assertEqual((pair["family"], pair["varies"], pair["first"], pair["second"]),
                         ("F4", ["chain"], "f4-100-sdk-at_point", "f4-100-project"))

    def test_a_pairing_whose_arms_differ_in_interval_or_in_search_region_is_refused(self):
        project = row("f4-100-project", sb.CHAIN_PROJECT)
        for change, text in (
                (lambda r: r["interval"].update(occasions=128, duration_ms=640.0), "differ in interval: occasions is 128 and 32"),
                (lambda r: r["search_region"].update(delay_ns=[-5.1, 99.0]), "differ in search region"),
                (lambda r: r["search_region"].update(doppler_hz=[-50.0, 50.0]), "differ in search region"),
                (lambda r: r["occasions"].update(sha256="cd" * 32), "differ in the occasions they read"),
                (lambda r: (r["operating_point"].update(allowed=1, alerts=1),
                            r["detection"]["target_absent"].update(alerts=1, quiet=127)),
                 "differ in the rule of the operating point"),
                (lambda r: r.update(antennas=2), "differ in antennas"),
                (lambda r: r.update(baseline_record_sha256="cd" * 32), "is fitted after the arm it is paired with is frozen"),
                (lambda r: r["made_of"]["changed"].append({"setting": "--guard-width", "as_shipped": None, "at_point": ["4", "3"]}),
                 "changes the setting --guard-width"),
                (lambda r: r["operating_point"].update(met=False), "does not meet the rule of the operating point")):
            baseline = row("f4-100-sdk-at_point", sb.CHAIN_SDK, "at_point")
            change(baseline)
            self.assertIn(text, sb.check(lambda baseline=baseline: sb.check_pair(baseline, project)))

    def test_a_blocked_arm_and_two_arms_of_one_chain_form_no_pair(self):
        project = row("f4-100-project", sb.CHAIN_PROJECT)
        blocked = row("f4-100-sdk-as_shipped", sb.CHAIN_SDK, "as_shipped", state="blocked", detection=None,
                      reason="no uniformly sampled CPI of 128 slots in the selection")
        self.assertIn("is blocked and is the arm of no pair: no uniformly sampled CPI", sb.check(
            lambda: sb.check_pair(blocked, project)))
        self.assertIn("holds an arm of the baseline and the chain of this project", sb.check(
            lambda: sb.check_pair(project, project)))

    def test_a_row_adds_up_and_a_blocked_row_states_its_reason(self):
        self.assertEqual(sb.check_row(row("f4-100-project", sb.CHAIN_PROJECT))["state"], "decided")
        for change, text in ((lambda r: r["detection"]["target_present"].update(detected=91), "do not add up"),
                             (lambda r: r["detection"]["target_absent"].update(skipped=1), "do not add up"),
                             (lambda r: r["detection"]["target_absent"].update(alerts=9, quiet=119), "where 5 are allowed"),
                             (lambda r: r.update(group="held_out"), "on validation entries"),
                             (lambda r: r.update(graded=True), "grades nothing"),
                             (lambda r: r.update(baseline_record_sha256=None), "frozen and hashed before any row"),
                             (lambda r: r.update(state="blocked"), "states the reason that a run showed"),
                             (lambda r: r.update(arm="at_point"), "a row of this project names none")):
            changed = row("f4-100-project", sb.CHAIN_PROJECT)
            change(changed)
            self.assertIn(text, sb.check(lambda changed=changed: sb.check_row(changed)))

    def test_the_table_of_a_pair_counts_the_members_that_both_arms_decided_on(self):
        first = {("e1", "b"): (True, True), ("e2", "b"): (True, False), ("e3", "b"): (False, False), ("e4", "b"): (True, True)}
        second = {("e1", "b"): (True, True), ("e2", "b"): (True, True), ("e3", "b"): (True, True), ("e4", "b"): (True, False)}
        self.assertEqual(sb.pair_table(first, second), {"both": 1, "first_only": 1, "second_only": 1, "neither": 0,
                                                        "not_compared": 1})

    def test_the_floor_of_rule_14_is_of_the_chain_alone(self):
        floor = study()["floor"]
        self.assertTrue(sb.floor_of(0.75, floor)["holds"])
        self.assertFalse(sb.floor_of(0.7499, floor)["holds"])
        self.assertFalse(sb.floor_of(None, floor)["holds"])
        self.assertEqual((sb.row_id("ota_100mhz", sb.CHAIN_SDK, "at_point"), sb.row_id("demo_20mhz", sb.CHAIN_PROJECT),
                          sb.row_id("ota_100mhz", sb.CHAIN_PROJECT, role="F3")),
                         ("f4-100-sdk-at_point", "f4-20-project", "f3-100-srs"))


if __name__ == "__main__":
    unittest.main()
