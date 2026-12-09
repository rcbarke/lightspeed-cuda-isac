"""Check the Sprint 5.1 integration driver against doubles of the native tools.

    python tests/unit/test_du_grants_driver.py

No OCUDU build and no CUDA device are needed. tests/unit/du_grants_double.py stands in for the
fixture adapter and for du_gnb, and tests/unit/grid_apply_double.py for the channel application.
The run is a small cell: a carrier of 12 resource blocks with two receive ports, three declared
slots and two allocations. The double of the DU issues a grant in every uplink slot of the frame,
so half of its grants lie outside the declared set, and it starts near frame 1023, so a short run
passes the wrap of the frame number. Every check of the driver is shown to pass on a correct
double and to fail on the fault that it exists for.

The double gives the blocks the scheduler of the pinned source gives under the limits of the gNB
configuration, and none where that scheduler gives none. The configuration of the second run on
the DU, with two equal sizes, is therefore rehearsed here as it ran there: nothing is issued.
"""

import contextlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "integration"))
sys.path.insert(0, str(ROOT / "src"))

import du_grants as driver  # noqa: E402
from ocudu_cuda_isac.episodes import du_grants as dg  # noqa: E402

DOUBLE = ROOT / "tests/unit/du_grants_double.py"
CHANNEL_DOUBLE = ROOT / "tests/unit/grid_apply_double.py"


def small_profile(directory):
    """The shipped profile on a carrier of 12 resource blocks with two receive ports."""
    profile = json.loads((ROOT / "experiments/splits/gnb_monolithic.json").read_text())
    base = json.loads((ROOT / profile["grant_set"]["base_grant"]).read_text())
    base["carrier"]["grid_size_rb"] = 12
    base["bwp"] = {"start_rb": 0, "size_rb": 12}
    base["allocation"].update(prb_start=0, prb_count=12)
    base["rx_ports"] = [0, 1]
    (directory / "base.json").write_text(json.dumps(base))
    profile["carrier"].update(grid_size_rb=12, rx_ports=2)
    profile["grant_set"].update(base_grant=str(directory / "base.json"), slots=[7, 8, 17],
                                allocations=[{"name": "inner", "prb_start": 2, "prb_count": 6},
                                             {"name": "wide", "prb_start": 2, "prb_count": 8}])
    (directory / "profile.json").write_text(json.dumps(profile))
    return profile


def small_config(directory):
    config = json.loads((ROOT / "configs/integration/du_grants.json").read_text())
    config.update(profile=str(directory / "profile.json"), du_build=str(directory / "build"), launch_timeout_s=60,
                  tail_grants=8)
    config["limits"].update(max_grants=512, window_slots=64, completion_slots=16, keep_blocks=24)
    config["tap"].update(keep=24)
    config["arms"] = [{"arm": "inner_off", "allocation": "inner", "tap": "none", "stop_after_grants": 72, "sfn_wrap": False},
                      {"arm": "wide_off", "allocation": "wide", "tap": "none", "stop_after_grants": 180, "sfn_wrap": True},
                      {"arm": "inner_on", "allocation": "inner", "tap": "o3", "stop_after_grants": 72, "sfn_wrap": False},
                      {"arm": "wide_on", "allocation": "wide", "tap": "o3", "stop_after_grants": 72, "sfn_wrap": False}]
    config["expect"] = {"members": 6, "min_admitted": 24, "min_estimates_per_class": 2}
    return config


class DriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.profile = small_profile(cls.root)
        (cls.root / "build").mkdir()
        tools = {"grant_fixture": f"{shlex.quote(str(DOUBLE))} fixture", "du_gnb": f"{shlex.quote(str(DOUBLE))} du",
                 "du_scheduler_symbols": f"{shlex.quote(str(DOUBLE))} symbols", "grid_apply": shlex.quote(str(CHANNEL_DOUBLE))}
        executables = {}
        for name, command in tools.items():
            path = cls.root / "build" / name
            path.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {command} \"$@\"\n")
            path.chmod(0o755)
            executables[name] = {"path": str(path), "sha256": "ab" * 32}
        cls.receipt = {
            "schema": "isac-du-build/v1", "du_build": str(cls.root / "build"), "ocudu_build": "/build/ocudu-spark-o3",
            "ocudu_source": "/build/ocudu-src-o3", "tests_run": 120, "compiler_warnings": 0, "executables": executables,
            "binary": "du_gnb", "split": "monolithic", "ingress": {"adapter": "upper_phy_grid", "seam": "ru_uplink_symbols"},
            "build_options": {"ENABLE_CUDA": True, "ISAC_O3_ROUTE": True, "receiver_patch": True},
            "scheduler_side": {"sources": ["native/ocudu_adapter/du/sched_binding.h",
                                           "native/ocudu_adapter/du/sched_binding.cpp",
                                           "native/ocudu_adapter/du/du_high_wrap.cpp"],
                               "compiled_without_phy_headers": True,
                               "upstream_symbols": [{"symbol": "ocudu::ul_sched_info", "sha256": "cd" * 32,
                                                     "file": "include/ocudu/scheduler/result/pusch_info.h"}]},
            "gnb": {"entries": {"MAKE_DU_HIGH": {"function": "ocudu::odu::make_du_high", "archive": "/b/libocudu_du_high.a"},
                                "MAKE_DU_LOW": {"function": "ocudu::odu::make_du_low",
                                                "archive": "/b/libocudu_o_du_low.a"}}}}
        cls.passing = cls.run_driver_once("")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    @classmethod
    def run_driver_once(cls, fault, config=None, receipt=None, fixture_fault=""):
        number = len(list(cls.root.glob("config-*.json")))
        config_path = cls.root / f"config-{number}.json"
        config_path.write_text(json.dumps(config or small_config(cls.root)))
        output = cls.root / f"run-{number}"
        environment = {"DU_DOUBLE_FAULT": fault, "DU_FIXTURE_FAULT": fixture_fault}
        stream = io.StringIO()
        with mock.patch.object(driver.native_du, "verified_receipt", lambda build: receipt or cls.receipt), \
                mock.patch.dict(os.environ, environment), contextlib.redirect_stdout(stream), \
                contextlib.redirect_stderr(stream):
            try:
                status = driver.main(["--config", str(config_path), "--output-dir", str(output)])
            except SystemExit as error:
                status = error.code
        grade = json.loads((output / "grade.json").read_text()) if (output / "grade.json").is_file() else None
        return status, grade, output, stream.getvalue()

    def failed(self, grade):
        return [f"{item['case']} {item['check']}" for item in grade["results"] if not item["passed"]]

    def test_a_correct_du_passes_every_check_and_leaves_the_records(self):
        status, grade, output, text = self.passing
        self.assertEqual(status, 0, text[-3000:])
        self.assertEqual((grade["judgment"], grade["hardware_gate"], grade["checks_failed"]), ("pass", "closed", 0))
        self.assertEqual(grade["cases"], 10)
        self.assertEqual(grade["cases_passed"], 10)
        self.assertIn("latency is recorded and not graded", grade["acceptance"])
        for name in ("grade.txt", "manifest.json", "comparison.json", "du_account.json", "du_parity.json", "grant_set.json",
                     "stimulus.json", "fallbacks.json", "scheduler_symbols.json", "profile.json", "du-receipt.json"):
            self.assertTrue((output / name).is_file(), name)
        self.assertTrue((output / "grade.txt").read_bytes().isascii())
        account = json.loads((output / "du_account.json").read_text())
        self.assertEqual([arm["arm"] for arm in account["arms"]], ["inner_off", "wide_off", "inner_on", "wide_on"])
        for arm in account["arms"]:
            self.assertEqual(arm["violations"], [])
            self.assertEqual(arm["offered"], arm["keys"])
            # Half of the uplink slots of the frame are declared, and one grant in 41 carries control information.
            self.assertGreater(arm["admissions"]["no_stimulus"], arm["offered"] // 3)
            self.assertEqual(set(arm["reasons"]), {"slot", "uci"})
            self.assertGreater(arm["outcomes"]["decoded"], 0)
            self.assertGreater(arm["outcomes"]["crc_fail"], 0)
        wrap = account["arms"][1]
        self.assertEqual((wrap["sfn_wraps"], wrap["offered"]), (1, 180))
        parity = json.loads((output / "du_parity.json").read_text())
        self.assertEqual(parity["schema"], "du-parity/v1")
        self.assertTrue(parity["passed"])
        self.assertEqual({row["class"] for row in parity["rows"]}, {"flat", "varying", "noisy"})
        self.assertEqual({row["arm"] for row in parity["rows"]}, {"inner_on", "wide_on"})
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["profile"]["split"], "monolithic")
        self.assertEqual(manifest["axes"]["split"], "monolithic")
        self.assertEqual(len(manifest["arms"]), 4)
        symbols = json.loads((output / "scheduler_symbols.json").read_text())
        self.assertTrue(symbols["compiled_without_phy_headers"])
        self.assertEqual(symbols["upstream_symbols"][0]["file"], "include/ocudu/scheduler/result/pusch_info.h")
        # What the DU was launched with: the plan and the configuration of each arm.
        arm = output / "arms" / "wide_on"
        plan = json.loads((arm / "plan.json").read_text())
        self.assertEqual((plan["schema"], plan["tap"]["mode"], plan["limits"]["stop_after_grants"]), ("du-plan/v1", "o3", 72))
        self.assertEqual(plan["order"], ["flat", "varying", "noisy", "flat", "crc_failure", "varying", "noisy"])
        self.assertIn("    start_rb: 2\n    end_rb: 10\n", (arm / "gnb.yml").read_text())
        self.assertNotIn("rb_size", (arm / "gnb.yml").read_text())
        # What every launch said and issued is kept beside the grade, with the directories of the arms left out.
        for name, blocks in (("inner_off", "blocks   2 to   7"), ("wide_off", "blocks   2 to   9"),
                             ("inner_on", "blocks   2 to   7"), ("wide_on", "blocks   2 to   9")):
            kept = (output / f"launch-{name}.txt").read_text(encoding="ascii")
            self.assertIn(f"arm {name}: exit status 0\n", kept)
            self.assertIn(f"line(s) of arms/{name}/gnb.log, the log of the application:", kept)
            self.assertIn("TEST_MODE cell=0: All 1 UE(s) established.", kept)
            self.assertIn("du_gnb: split monolithic, ingress upper_phy_grid at ru_uplink_symbols, plan run-", kept)
            self.assertIn(f"The first {driver.FIRST_GRANTS} of ", kept)
            rows = [line for line in kept.splitlines() if blocks in line]
            self.assertEqual(len(rows), driver.FIRST_GRANTS, kept[-1500:])
            self.assertIn("admitted  ", rows[0])
            self.assertIn("  flat  decoded  dispatched  ", rows[0])
            self.assertTrue(any("no_stimulus (slot)  -  -  no_stimulus (slot)  offered  -" in row for row in rows), rows)
        text_of = {item["case"] + " " + item["check"]: item["detail"] for item in grade["results"]}
        self.assertIn("x slot 9 blocks 2 to 7 (slot)", text_of["inner_off admitted grants"])
        self.assertIn("(launch-inner_off.txt)", text_of["inner_off admitted grants"])
        self.assertIn("du_gnb: split monolithic, ingress upper_phy_grid at ru_uplink_symbols", (arm / "du.log").read_text())
        lines = (output / "grade.txt").read_text().splitlines()
        self.assertTrue(all(line.startswith(("PASS  S5.1 ", "NOTE  S5.1 ", "du_grants: ")) for line in lines), lines[:3])
        self.assertIn("du_grants: 10 of 10 cases passed", lines[-1])

    def test_each_fault_fails_the_check_that_exists_for_it(self):
        cases = (("split", "inner_off launch"), ("duplicate-key", "inner_off accounting"),
                 ("lost-line", "inner_off accounting"), ("wrap-reset", "wide_off frame wrap"),
                 ("admit-outside", "inner_off accounting"), ("wrong-stimulus", "inner_off accounting"),
                 ("crc-forced", "inner_off outcomes"), ("corrupt-bytes", "tap inner bytes"),
                 ("tap-changes", "tap inner grants"), ("unsmoothed", "parity inner_on varying"),
                 ("no-estimates", "tap inner tap"), ("no-seam", "inner_off scheduler path"),
                 ("no-correction", "inner_off scheduler path"),
                 ("other-allocation", "inner_off admitted grants"), ("exit", "inner_off launch"),
                 ("abort", "inner_off launch"))
        for fault, wanted in cases:
            with self.subTest(fault=fault):
                status, grade, _, text = self.run_driver_once(fault)
                self.assertEqual(status, 1, text[-1500:])
                self.assertEqual(grade["judgment"], "fail")
                self.assertIn(wanted, self.failed(grade), fault)
                self.assertEqual(grade["hardware_gate"], "open")

    def test_a_run_that_does_not_close_is_stopped_and_fails(self):
        config = small_config(self.root)
        config["launch_timeout_s"] = 2
        status, grade, output, _ = self.run_driver_once("hang", config)
        self.assertEqual(status, 1)
        self.assertIn("inner_off launch", self.failed(grade))
        self.assertIn("tap inner arms", self.failed(grade))
        self.assertIn("after the driver had to stop it", (output / "launch-inner_off.txt").read_text())

    def test_the_configuration_of_the_second_run_is_given_no_grant_and_the_run_says_so(self):
        # What the second run on the DU of the pin did. Its configuration named min_rb_size and
        # max_rb_size, both the blocks of the region. The scheduler of the pin issues no grant
        # under it, the DU runs until it is stopped, ends with status 0 and writes records without
        # a grant. The reader refuses such a configuration now, so the old one is written here.
        real = dg.arm_configuration

        def second_run(profile, allocation_name, log_path, time_scaling=1.0):
            allocation = next(item for item in profile["grant_set"]["allocations"] if item["name"] == allocation_name)
            end = f"    end_rb: {allocation['prb_start'] + allocation['prb_count']}\n"
            text = real(profile, allocation_name, log_path, time_scaling)
            self.assertEqual(text.count(end), 1)
            return text.replace(end, end + f"    min_rb_size: {allocation['prb_count']}\n"
                                           f"    max_rb_size: {allocation['prb_count']}\n")

        config = small_config(self.root)
        config["launch_timeout_s"] = 1
        with mock.patch.object(dg, "arm_configuration", second_run):
            status, grade, output, text = self.run_driver_once("", config)
        self.assertEqual(status, 1, text[-1500:])
        failed = self.failed(grade)
        for arm in ("inner_off", "wide_off", "inner_on", "wide_on"):
            for check in ("launch", "scheduler path", "accounting", "admitted grants", "outcomes"):
                self.assertIn(f"{arm} {check}", failed)
            kept = (output / f"launch-{arm}.txt").read_text(encoding="ascii")
            self.assertIn(f"arm {arm}: exit status 0, after the driver had to stop it", kept)
            self.assertIn("The first 0 of 0 offered grants", kept)
            self.assertIn("Stopping...", kept)
            self.assertIn("max_rb_size", (output / "arms" / arm / "gnb.yml").read_text())
        detail = next(item["detail"] for item in grade["results"] if item["case"] == "inner_off"
                      and item["check"] == "scheduler path")
        self.assertIn("0 grants came from them", detail)
        account = json.loads((output / "du_account.json").read_text())
        self.assertEqual([arm["offered"] for arm in account["arms"]], [0, 0, 0, 0])
        self.assertIn("NOTE  S5.1 wide_on the members wide-s07, wide-s08, wide-s17 are declared and were not issued by "
                      "the scheduler in this launch", (output / "grade.txt").read_text().splitlines())

    def test_the_start_and_the_end_of_a_long_log_are_kept(self):
        directory = self.root / "long"
        directory.mkdir()
        (directory / "du.log").write_text("du_gnb: one line\n")
        (directory / "gnb.log").write_text("".join(f"line {number}\n" for number in range(1, 151)))
        arm = types.SimpleNamespace(name="inner_off", directory=directory, status=0, stopped=True, run=None)
        self.assertEqual(driver.launch_record(directory, arm, {"order": ["flat"]}), ["du_gnb: one line"])
        kept = (directory / "launch-inner_off.txt").read_text(encoding="ascii").splitlines()
        self.assertEqual(kept[0], "arm inner_off: exit status 0, after the driver had to stop it")
        self.assertIn(f"The first {driver.LOG_START_LINES} of 150 lines of arms/inner_off/gnb.log, the log of the "
                      "application:", kept)
        self.assertIn(f"The last {driver.LOG_END_LINES} lines of arms/inner_off/gnb.log:", kept)
        self.assertIn(f"line {driver.LOG_START_LINES}", kept)
        self.assertNotIn(f"line {driver.LOG_START_LINES + 1}", kept)
        self.assertNotIn(f"line {150 - driver.LOG_END_LINES}", kept)
        self.assertIn(f"line {151 - driver.LOG_END_LINES}", kept)
        self.assertIn("line 150", kept)
        self.assertFalse(any("offered grants" in line for line in kept))

    def test_a_du_that_is_ended_at_its_start_leaves_the_end_of_its_logs_beside_the_grade(self):
        # What the first run on the DU of the pin did: the pinned source ended the process before a
        # record was written. The reason is in the lines of the grade and in a file beside it, so
        # that a run handed on without the directories of its arms still says why.
        status, grade, output, text = self.run_driver_once("abort")
        self.assertEqual(status, 1, text[-1500:])
        failed = [item for item in grade["results"] if not item["passed"] and item["check"] == "launch"]
        self.assertEqual(len(failed), 4)
        self.assertIn("exit status -6", failed[0]["detail"])
        self.assertIn("holds no report of a run", failed[0]["detail"])
        self.assertIn("OCUDU FATAL ERROR: Results notifier already configured.", failed[0]["detail"])
        lines = (output / "grade.txt").read_text().splitlines()
        place = lines.index(next(line for line in lines if line.startswith("FAIL  S5.1 inner_off launch")))
        notes = lines[place + 1:place + 2 + driver.NOTE_END_LINES]
        self.assertEqual(len(notes), driver.NOTE_END_LINES + 1)
        self.assertTrue(all(line.startswith("NOTE  S5.1 inner_off ") for line in notes), notes)
        self.assertEqual(notes[-2], "NOTE  S5.1 inner_off du.log: OCUDU FATAL ERROR: Results notifier already configured.")
        self.assertIn("launch-inner_off.txt", notes[-1])
        for arm in ("inner_off", "wide_off", "inner_on", "wide_on"):
            kept = (output / f"launch-{arm}.txt").read_text(encoding="ascii")
            self.assertIn(f"arm {arm}: exit status -6", kept)
            self.assertIn("OCUDU FATAL ERROR: Results notifier already configured.", kept)
            self.assertIn("du_gnb: split monolithic, ingress upper_phy_grid at ru_uplink_symbols", kept)
            self.assertIn(f"arms/{arm}/gnb.log", kept)
        self.assertEqual(driver.log_end(output / "absent.log", 3), [])
        (output / "odd.log").write_bytes(b"one\n\n\xfftwo" + b"x" * 400 + b"\nthree\n")
        self.assertEqual(driver.log_end(output / "odd.log", 2), ["?two" + "x" * 296, "three"])

    def test_a_grid_that_does_not_decode_in_the_adapter_leaves_no_stimulus_and_launches_nothing(self):
        status, grade, output, _ = self.run_driver_once("", fixture_fault="crc")
        self.assertEqual(status, 1)
        failed = self.failed(grade)
        self.assertIn("grant_set transmit grids", failed)
        self.assertIn("inner_off prerequisite", failed)
        self.assertFalse((output / "arms").exists())

    def test_setup_errors_stop_before_anything_is_written(self):
        without = dict(self.receipt, build_options={"ENABLE_CUDA": True, "ISAC_O3_ROUTE": False, "receiver_patch": True})
        status, grade, output, text = self.run_driver_once("", receipt=without)
        self.assertEqual((status, grade), (2, None))
        self.assertIn("requires the build option ISAC_O3_ROUTE", text)
        self.assertFalse(output.exists())
        config = small_config(self.root)
        config["arms"][0]["allocation"] = "full"
        status, _, output, text = self.run_driver_once("", config)
        self.assertEqual(status, 2)
        self.assertIn("needs one arm with the tap off and one with it on", text)
        config = small_config(self.root)
        config["order"] = ["flat"]
        status, _, _, text = self.run_driver_once("", config)
        self.assertEqual(status, 2)
        self.assertIn("order names every stimulus class of the run", text)
        with mock.patch.object(driver.native_du, "verified_receipt",
                               side_effect=driver.native_adapter.AdapterError("no DU receipt in build")):
            stream = io.StringIO()
            with contextlib.redirect_stderr(stream), self.assertRaises(SystemExit) as raised:
                driver.main(["--config", str(ROOT / "configs/integration/du_grants.json"), "--output-dir",
                             str(self.root / "never")])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("no DU receipt", stream.getvalue())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            driver.main(["--config", str(ROOT / "configs/integration/du_grants.json"), "--output-dir", str(self.root)])
        self.assertEqual(raised.exception.code, 2)

    def test_the_shipped_configuration_is_valid_and_alternates_two_allocations_with_the_tap_off_and_on(self):
        config = driver.load_config(ROOT / "configs/integration/du_grants.json")
        profile = dg.load_profile(ROOT / config["profile"])
        self.assertEqual([(arm["allocation"], arm["tap"]) for arm in config["arms"]],
                         [("inner", "none"), ("wide", "none"), ("inner", "o3"), ("wide", "o3")])
        self.assertEqual({arm["allocation"] for arm in config["arms"]},
                         {item["name"] for item in profile["grant_set"]["allocations"]})
        # The arm that runs through the wrap issues grants for more than 1024 frames of six uplink slots.
        wrap = next(arm for arm in config["arms"] if arm["sfn_wrap"])
        self.assertGreater(wrap["stop_after_grants"], 1024 * len(profile["carrier"]["uplink_slots"]))
        self.assertLessEqual(wrap["stop_after_grants"], config["limits"]["max_grants"])
        self.assertEqual(config["expect"]["members"], 12)
        # The order gives every member every class, however many of the uplink slots of a frame
        # the scheduler issues members in: its length shares no factor with any such number.
        self.assertTrue(all(math.gcd(len(config["order"]), issued) == 1
                            for issued in range(1, len(profile["carrier"]["uplink_slots"]) + 1)))
        self.assertEqual(set(config["order"]), set(config["stimuli"]))
        self.assertTrue((ROOT / config["parity"]).is_file())
        self.assertLessEqual(config["limits"]["completion_slots"], config["limits"]["window_slots"] // 2)


if __name__ == "__main__":
    unittest.main()
