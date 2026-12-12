#!/usr/bin/env python3
"""Check the driver of workshop step I-11 (selector split_profiles) without an OCUDU build and without a GPU.

    python tests/unit/test_split_profiles_driver.py -v

The plan resolves on any host and launches nothing. The rules of the configuration are refused
one by one. What the driver adds around the accepted drivers is then rehearsed on the doubles of
Sprint 5.1, on a small cell of 12 resource blocks: tests/unit/du_grants_double.py stands in for
du_gnb and for the fixture adapter, tests/unit/grid_apply_double.py for the channel application,
and the control double of the unit module of I-05 for the MPS control interface.

  * the cases of Sprint 5.1 run under the view of a cell: each is a case of this step under the
    name of its cell, folded into one line, and a check that fails is never folded;
  * a cell that the configuration accepts as blocked withholds a failing check and fails no gate,
    and a cell that it does not accept so fails as everywhere;
  * one arm of the gNB is launched by scripts/run_sharing.py through scripts/run_du.py as it is,
    and what it wrote is verified: its account, its outcomes, its service time and real time;
  * the census launch is given the two log options and its log is counted;
  * an entry that the release does not offer blocks its cells beside the gNB, and the base of
    every pair cannot be blocked.

The arms with a ring need the observer pool of the DU and a sensor: they run on the DGX Spark.
"""

import contextlib
import copy
import importlib.util
import io
import json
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
sys.path.insert(0, str(ROOT / "scripts"))

import split_profiles as driver  # noqa: E402
from ocudu_cuda_isac.episodes import du_grants as dg  # noqa: E402
from ocudu_cuda_isac.episodes import du_sensing as ds  # noqa: E402
from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402
from ocudu_cuda_isac.episodes import split_profiles as sp  # noqa: E402
import run_m1  # noqa: E402
import run_sharing  # noqa: E402

CONFIG = ROOT / "configs/integration/split_profiles.json"
CHECK_CONFIG = ROOT / "configs/integration/split_profiles_check.json"
CENSUS_LOG = "\n".join(
    [f"2026-12-13T10:15:00.{number:06d} [SCHED   ] [D] [{f'{number // 20}.{number % 20}': >8}] Slot decisions pci=1 "
     f"t=9us (0 PDSCHs, 1 PUSCH, 0 PUCCHs, 0 attempted PDCCHs, 0 attempted UCIs):\n- UE PUSCH: ue=0 c-rnti=0x1234 h_id=0 "
     f"rb=[2, 10) symb=[0, 14) tbs=64 rv=0 nrtx=0 nof_layers=1" + ("\n- SSB: ssbIdx=0 crbs=[0, 20) symb=[2, 6)"
                                                                   if number % 20 == 7 else "")
     for number in range(7, 407) if number % 10 in (7, 8, 9)]) + "\n"


def load(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def module(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


def run_main(*argv):
    said = io.StringIO()
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        try:
            status = driver.main([str(word) for word in argv])
        except SystemExit as error:
            status = error.code
    return status, said.getvalue()


class Plan(unittest.TestCase):
    def test_the_plan_resolves_both_cells_and_nothing_is_launched_or_written(self):
        with tempfile.TemporaryDirectory() as scratch, mock.patch.object(Path, "mkdir", side_effect=AssertionError):
            status, said = run_main("--config", CONFIG, "--plan", "--output-dir", Path(scratch) / "run")
            self.assertEqual(os.listdir(scratch), [])
        self.assertEqual(status, 0, said)
        self.assertIn("split_profiles: I-11, the gNB of record at demo_20mhz and then at ota_100mhz", said)
        self.assertIn("cell demo_20mhz: profile gnb_monolithic ", said)
        self.assertIn("273 blocks, split monolithic, binary du_gnb, timing label wall_clock_du_pacing; allocations inner "
                      "blocks 10 to 137, wide blocks 10 to 257; launched on wide, a record of 2976 of 3276 subcarriers, "
                      "0.908 of the frame", said)
        self.assertIn("the checks of Sprint 5.1 are those of its accepted run and are not repeated", said)
        self.assertIn("the checks of Sprint 5.1 run at this cell", said)
        for short in ("20", "100"):
            prefix = f"f7-{short}-monolithic"
            self.assertIn(f"pair {prefix}-mps_default-first-x1 against {prefix}-mps_default-third-x1: factor.window_phase",
                          said)
            self.assertIn(f"pair {prefix}-mps_default-first-x4 against {prefix}-mps_default-first-x1: factor.sensor_load",
                          said)
            for entry in gs.ENTRIES[1:]:
                self.assertIn(f"pair {prefix}-{entry}-first-x4 against {prefix}-mps_default-first-x4: gpu_sharing", said)
        self.assertIn("label load_only; receiver du_gnb by scripts/run_du.py; 54 launches in all", said)
        self.assertIn("the plan resolves;", said)
        self.assertIn("nothing was launched or written", said)

    def test_a_quick_check_may_launch_at_one_cell_and_says_that_it_closes_no_step(self):
        status, said = run_main("--config", CHECK_CONFIG, "--plan", "--only", "ota_100mhz")
        self.assertEqual(status, 0, said)
        self.assertIn("the gNB of record at ota_100mhz (--only ota_100mhz: a quick check, and no run of the step)", said)
        self.assertNotIn("cell demo_20mhz", said)
        status, said = run_main("--config", CHECK_CONFIG, "--plan", "--only", "n78_40mhz")
        self.assertEqual(status, 2)
        self.assertIn("--only names the cell n78_40mhz, and the configuration holds demo_20mhz, ota_100mhz", said)

    def test_a_run_names_a_new_directory(self):
        status, said = run_main("--config", CONFIG)
        self.assertEqual(status, 2)
        self.assertIn("name a new directory with --output-dir, or ask for --plan", said)
        with tempfile.TemporaryDirectory() as scratch:
            status, said = run_main("--config", CONFIG, "--output-dir", scratch)
            self.assertEqual(status, 2)
            self.assertIn("already exists. Evidence is never overwritten.", said)

    def test_the_shipped_configurations_are_the_smallest_that_close_the_step(self):
        gate, check = driver.load_config(CONFIG), driver.load_config(CHECK_CONFIG)
        for config in (gate, check):
            self.assertEqual([cell["cell"] for cell in config["cells"]], ["demo_20mhz", "ota_100mhz"])
            self.assertEqual([cell["s51"] for cell in config["cells"]], [False, True])
            self.assertEqual([cell["sensor"]["of"] for cell in config["cells"]], ["s36", "matrix_job"])
            self.assertEqual(config["accept_blocked"], [])
            # The smallest configuration of I-05: its quick check, with both factors on mps_default.
            self.assertEqual(config["launch"], load(ROOT / "configs/integration/memory_paths_check.json")["launch"])
            self.assertEqual(config["sensor"]["record_bytes"], 131072)
            self.assertEqual(config["warmup"], 0)
        self.assertEqual((gate["stop_after_grants"], gate["census"]["grants"]), (3000, 6000))   # five and ten seconds
        self.assertLess(check["stop_after_grants"], gate["stop_after_grants"])
        self.assertEqual({key: value for key, value in gate.items() if key not in ("stop_after_grants", "census", "cells")},
                         {key: value for key, value in check.items() if key not in ("stop_after_grants", "census", "cells")})
        # The configuration of Sprint 5.1 at the second cell is the accepted one on the second profile.
        first, second = load(ROOT / "configs/integration/du_grants.json"), load(ROOT / "configs/integration/du_grants_100.json")
        self.assertEqual(sorted(key for key in first if first[key] != second[key]), ["parity", "profile"])
        self.assertEqual(second["profile"], "experiments/splits/gnb_monolithic_100.json")
        self.assertEqual(load(ROOT / second["parity"])["cell"], "ota_100mhz")
        self.assertEqual(load(ROOT / second["parity"])["tolerance"], load(ROOT / first["parity"])["tolerance"])


class Configuration(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "config.json"
        self.config = load(CONFIG)

    def loaded(self, **changes):
        self.path.write_text(json.dumps(dict(copy.deepcopy(self.config), **changes)))
        return driver.load_config(self.path)

    def cells(self, index, **changes):
        cells = copy.deepcopy(self.config["cells"])
        cells[index].update(changes)
        return cells

    def test_every_rule_of_the_configuration_is_refused(self):
        self.loaded()
        launch = self.config["launch"]
        for changes, said in (
                ({"index": "I-04"}, "object of I-11 for the selector split_profiles"),
                ({"cells": []}, "cells lists the cells of the step"),
                ({"cells": self.config["cells"] * 2}, "each once"),
                ({"cells": self.cells(0, s51=True)}, "the first cell is the cell at which the gNB is accepted"),
                ({"cells": self.cells(1, sensor={"of": "tensorrt", "run": None})}, "one of s36 and matrix_job"),
                ({"cells": self.cells(1, expect={"min_admitted": 0, "min_complete_windows": 1})}, "positive integers"),
                ({"accept_blocked": ["demo_20mhz"]}, "cannot be accepted as blocked"),
                ({"accept_blocked": ["n78_40mhz"]}, "accept_blocked names cells of this configuration"),
                ({"stop_after_grants": 0}, "stop_after_grants is a positive integer"),
                ({"ring": dict(self.config["ring"], credits=6)}, "credits is a power of two"),
                ({"window": {"period_slots": 10}}, "window requires exactly period_slots and slots"),
                ({"sensor": dict(self.config["sensor"], record_bytes=1024)}, "record_bytes from 32768"),
                ({"timeouts": {"run_s": 10}}, "timeouts requires exactly"),
                ({"launch": {"mps_priority": [["first", 4]]}}, "and mps_default among them"),
                ({"launch": dict(reversed(list(launch.items())))}, "in the order of the registry"),
                ({"warmup": 9}, "warmup is a count of launches from 0 to 4"),
                ({"census": {"grants": 0}}, "census requires exactly grants"),
                ({"expect": {"min_window_share": 0}}, "a share up to 1")):
            with self.assertRaisesRegex(driver.ConfigError, said, msg=changes):
                self.loaded(**changes)
        self.assertEqual(self.loaded(accept_blocked=["ota_100mhz"])["accept_blocked"], ["ota_100mhz"])

    def test_what_a_cell_names_is_resolved_against_the_tree_before_a_launch(self):
        resolved = driver.resolve(self.loaded())
        self.assertEqual([cell["cell"] for cell in resolved["cells"]], ["demo_20mhz", "ota_100mhz"])
        for cell in resolved["cells"]:
            # The configuration of I-04 for this cell was checked by the driver of I-04.
            self.assertEqual((cell["soak_config"]["index"], cell["soak_config"]["cell"]), ("I-04", cell["cell"]))
            self.assertEqual(cell["soak_config"]["sensor"]["record_bytes"], 131072)
            self.assertEqual(len(cell["planned"]), 7)
            self.assertEqual({item["run"]["axes"]["split"] for item in cell["planned"]}, {"monolithic"})
            self.assertFalse(cell["tolerant"])
        for changes, said in (
                ({"cells": self.cells(1, grants_config="configs/integration/du_grants.json")},
                 "the launch profile is of the cell demo_20mhz, and this step runs at ota_100mhz"),
                ({"cells": self.cells(1, base_cell="f7-100-mps_default")},
                 "on the split monolithic and the label load_only: f7-100-mps_default is not it"),
                ({"cells": self.cells(1, base_cell="f7-20-monolithic-mps_default")}, "is not it"),
                ({"cells": self.cells(1, allocation="outer")}, "the profile declares no allocation outer"),
                ({"window": {"period_slots": 10, "slots": [8, 9]}}, "the uplink slots of a TDD period of the cell"),
                ({"launch": dict(self.config["launch"], mps_default=[["first", 4], ["third", 1]])},
                 "is the base of every pair"),
                ({"launch": dict(self.config["launch"], mps_priority=[["second", 2]])}, "has no cell to be compared with"),
                ({"launch": dict(self.config["launch"], mps_priority=[["third", 3]])}, "which the sharing record does not")):
            with self.assertRaisesRegex(driver.ConfigError, said, msg=changes):
                driver.resolve(self.loaded(**changes))
        self.assertTrue(driver.resolve(self.loaded(accept_blocked=["ota_100mhz"]))["cells"][1]["tolerant"])

    def test_the_sensor_of_the_second_cell_is_the_deployed_chain_of_the_kept_job(self):
        resolved = driver.resolve(self.loaded())
        cell = resolved["cells"][1]
        engine = next(item for item in resolved["protocol"]["engines"]["spark"] if item["cell_profile"] == "ota_100mhz")
        with tempfile.TemporaryDirectory() as scratch:
            job = Path(scratch) / "i06-matrix-unit"
            where = job / "ota_100mhz"
            (where / "export/engine/engine").mkdir(parents=True)
            (where / "fits/deployed/artifact").mkdir(parents=True)
            (where / "runtime_parity.json").write_text(json.dumps({
                "artifact": {"sha256": engine["artifact_sha256"], "directory": "fits/deployed"},
                "engine": {"sha256": engine["sha256"], "directory": "export/engine/engine"}}))
            (where / "export/engine/engine/engine.json").write_text(json.dumps(
                {"sha256": engine["sha256"], "artifact_sha256": engine["artifact_sha256"]}))
            cell["sensor"] = {"of": "matrix_job", "run": str(job)}
            made = driver.resolve_sensor(resolved["config"], cell, resolved)
            self.assertEqual((made["of"], made["engine_sha256"]), ("matrix_job", engine["sha256"]))
            self.assertIn("the deployed chain ws-100-cnn-o3-deployed", made["said"])
            self.assertIn("by the hashes of the protocol draft", made["said"])
        # Without a run named, the job is the one that the study of I-06.5 names by the hash of its plan.
        cell["sensor"] = {"of": "matrix_job", "run": None}
        self.assertEqual(driver.matrix_job(resolved["config"], cell).name,
                         "i06-matrix-" + load(ROOT / self.config["matrix_study"])["job_of"]["plan_sha256_16"])
        with self.assertRaisesRegex(driver.ConfigError, "cannot read the export record of I-06 at ota_100mhz"):
            driver.resolve_sensor(resolved["config"], dict(cell, sensor={"of": "matrix_job", "run": "/nowhere"}), resolved)

    def test_the_accepted_drivers_are_loaded_as_they_are(self):
        resolved = driver.resolve(self.loaded())
        for name, names in (("grants", driver.GRANTS_NAMES), ("soak", driver.SOAK_NAMES), ("sharing", driver.SHARING_NAMES)):
            for wanted in names:
                self.assertIsNotNone(getattr(resolved[name], wanted, None), (name, wanted))
        with self.assertRaisesRegex(driver.ConfigError, "has no run_census: this step runs its cases as they are"):
            driver.load_driver(ROOT / "tests/integration/du_soak.py", ("run_arm", "run_census"), "du_soak")
        text = (ROOT / "tests/integration/split_profiles.py").read_text()
        # The arms of a sharing cell go through the launcher of I-05, and that launcher through scripts/run_du.py.
        self.assertIn("run_sharing.launch(spec, item.directory, state[\"daemon\"], state[\"host\"]", text)
        self.assertNotIn("subprocess", text)
        self.assertNotIn("run_m1.launch(", text)


# ---------------------------------------------------------------- the rehearsal on the doubles of Sprint 5.1
class Rehearsal(unittest.TestCase):
    """What the driver adds around the accepted drivers, on a small cell and without a device."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        small = module("tests/unit/test_du_grants_driver.py", "du_grants_driver_unit_double")
        cls.control_double = module("tests/unit/test_memory_paths.py", "memory_paths_unit_double")
        cls.profile = small.small_profile(cls.root)
        (cls.root / "grants.json").write_text(json.dumps(small.small_config(cls.root)))
        (cls.root / "build").mkdir()
        (cls.root / "census.log").write_text(CENSUS_LOG, encoding="ascii")
        double, channel = shlex.quote(str(small.DOUBLE)), shlex.quote(str(small.CHANNEL_DOUBLE))
        python = shlex.quote(sys.executable)
        tools = {"grant_fixture": f"exec {python} {double} fixture \"$@\"", "grid_apply": f"exec {python} {channel} \"$@\"",
                 # The double of du_gnb writes the start of the log of the application. Where the gNB configuration
                 # asks for the slot decisions of the scheduler, lines in the form of the pin are written behind it.
                 "du_gnb": f"{python} {double} du \"$@\"\nstatus=$?\nif grep -q mac_level \"$2\"; then cat "
                           f"{shlex.quote(str(cls.root / 'census.log'))} >> gnb.log; fi\nexit $status"}
        executables = {}
        for name, command in tools.items():
            path = cls.root / "build" / name
            path.write_text(f"#!/bin/sh\n{command}\n")
            path.chmod(0o755)
            executables[name] = {"path": str(path), "sha256": "ab" * 32}
        cls.receipt = {"du_build": str(cls.root / "build"), "ocudu_build": "/build/ocudu", "executables": executables,
                       "binary": "du_gnb", "split": "monolithic",
                       "ingress": {"adapter": "upper_phy_grid", "seam": "ru_uplink_symbols"},
                       "build_options": {"ENABLE_CUDA": True, "ISAC_O3_ROUTE": True, "receiver_patch": True}}
        cls.grants = driver.load_driver(ROOT / "tests/integration/du_grants.py", driver.GRANTS_NAMES, "du_grants")
        cls.grants_config = cls.grants.load_config(cls.root / "grants.json")
        cls.out = cls.root / "run" / "split_profiles" / "small"
        cls.out.mkdir(parents=True)
        cls.grader = driver.Grade()
        cls.view = driver.CellView(cls.grader, "small", False)
        with contextlib.redirect_stdout(io.StringIO()):
            with cls.view.under("set", "the grant set and the stimulus of Sprint 5.1"):
                cls.members, cls.stores = cls.grants.run_grant_set(cls.view, cls.grants_config, cls.profile, cls.receipt,
                                                                   cls.out)
                cls.stimuli = cls.grants.run_stimulus(cls.view, cls.grants_config, cls.profile, cls.receipt, cls.members,
                                                      cls.stores, cls.out)
        cls.facts = dg.check_build(cls.profile, cls.receipt)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def bench(self, name, **offers):
        """The state of a run and one cell of the gNB, on the doubles: a daemon behind the control double."""
        control = self.control_double.Control(**offers)
        where = self.root / name
        daemon = run_sharing.Daemon(control, where / "pipe", where / "log", base_env={"PATH": os.environ.get("PATH", "")})
        config = load(CHECK_CONFIG)
        config.update(stop_after_grants=72, census={"grants": 120})
        record = gs.load_sharing(ROOT / config["sharing"])
        base = next(item for item in driver.workshop.load_cells(ROOT / driver.CELLS_FILE)
                    if item["id"] == "f7-20-monolithic-mps_default")
        launch = {entry: [driver.setting_of(pair) for pair in settings] for entry, settings in config["launch"].items()}
        planned = [item for entry, settings in launch.items()
                   for item in gs.cells_of(base, [entry], settings, "f7-20-monolithic")]
        cell = {"cell": "small", "short": "small", "allocation": "wide", "out": where / "cell",
                "expect": {"min_admitted": 24, "min_complete_windows": 4}, "profile": self.profile,
                "setup": {"grants_config": self.grants_config, "profile": self.profile, "facts": self.facts,
                          "driver": self.grants},
                "members": self.members, "stimuli": self.stimuli,
                "tb_bytes": [len(member.grant.tb) for member in self.members],
                "tb_paths": [Path(store.directory).resolve() / "tb.bin" for store in self.stores],
                "record": dict(load(ROOT / "configs/cells/demo_20mhz.json")), "launch": launch, "planned": planned,
                "pairs": gs.check_pairs(planned, record, driver.workshop.check_pair), "sharing_record": record}
        cell["out"].mkdir(parents=True)
        state = {"config": config, "grants": self.grants, "tools": {}, "run_id": f"unit-{name}", "daemon": daemon,
                 "host": run_m1.Host(), "daemon_states": {},
                 "sharing": driver.load_driver(ROOT / config["sharing_driver"], driver.SHARING_NAMES, "memory_paths"),
                 "soak": driver.load_driver(ROOT / config["soak_driver"], driver.SOAK_NAMES, "du_soak")}
        return state, cell, control, daemon

    def test_the_cases_of_sprint_51_are_cases_of_this_step_under_the_name_of_their_cell(self):
        mine = [item for item in self.grader.results if item["case"] == "small set"]
        self.assertGreaterEqual(len(mine), 6)
        self.assertTrue(all(item["passed"] for item in mine))
        self.assertEqual({item["check"].split()[0] for item in mine}, {"grant_set", "stimulus"})
        lines = [line for line in self.grader.lines if " small set " in line]
        self.assertEqual(len(lines), 1)     # one line of the grade for every check that passed
        self.assertRegex(lines[0], r"^PASS  I-11 small set accepted case: \d+ of \d+ checks of the grant set and the "
                                   r"stimulus of Sprint 5.1 passed")
        self.assertEqual(sp.check_grant_set(self.profile, load(self.out / "grant_set.json")), len(self.members))
        self.assertEqual(self.view.failed(), [])

    def test_an_arm_of_sprint_51_that_fails_is_never_folded_and_a_cell_accepted_as_blocked_withholds_it(self):
        spec = {"arm": "inner_off", "allocation": "inner", "tap": "none", "stop_after_grants": 72, "sfn_wrap": False}
        for tolerant in (False, True):
            grader = driver.Grade()
            view = driver.CellView(grader, "small", tolerant)
            out = self.root / f"fault-{tolerant}"
            out.mkdir()
            said = io.StringIO()
            with mock.patch.dict(os.environ, {"DU_DOUBLE_FAULT": "crc-forced"}), contextlib.redirect_stdout(said):
                with view.under("s51", "the arms of Sprint 5.1"):
                    self.grants.run_arm(view, self.grants_config, self.profile, self.facts, self.members, self.stores,
                                        self.stimuli, out, spec)
            failed = view.failed()
            self.assertEqual(len(failed), 1, said.getvalue())
            self.assertEqual((failed[0]["case"], failed[0]["check"]), ("small s51", "inner_off outcomes"))
            if tolerant:
                # The check is kept with its detail and said as such, and no line of the grade fails.
                self.assertFalse([item for item in grader.results if not item["passed"]])
                self.assertEqual(view.withheld, failed)
                kept = [item for item in grader.results if item["check"] == "blocked (inner_off outcomes)"]
                self.assertEqual(len(kept), 1)
                self.assertIn("BLOCKED CELL, accepted as blocked by the configuration. This check did not hold: ",
                              kept[0]["detail"])
                self.assertNotIn("FAIL  ", "\n".join(grader.lines))
            else:
                self.assertEqual(view.withheld, [])
                self.assertEqual(sum(line.startswith("FAIL  I-11 small s51 inner_off outcomes: ") for line in grader.lines), 1)
                self.assertIn("FAIL  I-11 small s51 inner_off outcomes: ", said.getvalue())

    def test_one_arm_of_the_gnb_is_launched_by_the_launcher_of_i05_and_what_it_wrote_is_verified(self):
        state, cell, control, daemon = self.bench("arm")
        self.assertIsNone(daemon.open_cell("time_slicing", {}))
        item = driver.launch_arm(state, cell, driver.Launch("time_slicing", {}, "tap_off", None, "small-time_slicing-tap_off",
                                                            cell["out"] / "tap_off", "sharing/time_slicing/tap_off", 72))
        self.assertTrue(item.ok(), item.problems)
        spec, record = load(item.directory / "spec.json"), load(item.directory / "launch.json")
        self.assertEqual((spec["schema"], spec["receiver"], spec["entry"], spec["arm"], spec["setting"]),
                         (gs.ARM_SCHEMA, sp.RECEIVER, "time_slicing", "tap_off", None))
        self.assertEqual((spec["launch"]["sharing"], spec["launch"]["consumer"], spec["launch"]["observer"]),
                         ("none", None, None))
        self.assertEqual((record["status"], record["launcher"], record["launch"]["sharing"]["label"]),
                         ("launched", "scripts/run_du.py", "none"))
        self.assertEqual(record["launch"]["processes"][0]["command"][0], self.facts["path"])
        self.assertEqual(control.clients, {})    # nothing was a client of a daemon
        self.assertEqual((item.plan["run_id"], item.plan["arm"], item.plan["tap"]["mode"]),
                         ("unit-arm-small-time_slicing-tap_off", "tap_off", "none"))
        self.assertEqual(item.said["tap"], "none")
        row = driver.radio_row(item)
        self.assertGreaterEqual(row["offered"], 72)
        self.assertEqual((row["offered"], row["admitted"]), (item.account["offered"], item.account["admissions"]["admitted"]))
        self.assertGreater(row["decoded"], 0)
        self.assertGreater(row["crc_fail"], 0)
        self.assertEqual(row["service"]["samples"] + 0, len([1 for line, result in zip(item.run.grants, item.run.radio)
                                                            if line["admission"] == "admitted" and result["completed"]]))
        self.assertEqual((row["real_time"]["late"], row["real_time"]["missing"], row["real_time"]["kept"]), (0, 0, True))
        self.assertEqual((item.events["fault_count"], item.events["unanswered_count"], item.events["admitted"]),
                         (0, 0, item.account["admissions"]["admitted"]))
        self.assertEqual(len(sp.decode_intervals(item.run.radio)), sum(bool(result["completed"]) for result in item.run.radio))
        # The same arm on a DU that reports the CRC failure fixture as decoded is no clean launch.
        with mock.patch.dict(os.environ, {"DU_DOUBLE_FAULT": "crc-forced"}):
            bad = driver.launch_arm(state, cell, driver.Launch("time_slicing", {}, "tap_off", None, "small-fault",
                                                               cell["out"] / "fault", "sharing/time_slicing/fault", 72))
        self.assertFalse(bad.ok())
        self.assertIn("admitted grants did not end as their class says, first: grant", bad.told())
        # An arm under an entry of the daemon needs the proof that the DU was its client: a process that was none
        # may not carry the label.
        self.assertIsNone(daemon.open_cell("mps_default", {}))
        unproven = driver.launch_arm(state, cell, driver.Launch("mps_default", {}, "tap_off", None, "small-mps",
                                                                cell["out"] / "mps", "sharing/mps_default/mps", 72))
        self.assertFalse(unproven.ok())
        self.assertIn("may not carry the label MPS", unproven.told())

    def test_the_census_launch_is_given_the_two_log_options_and_its_log_is_counted(self):
        state, cell, control, daemon = self.bench("census")

        def proven(inner, directory, daemon_, host, base_env):
            # The launcher of the DU as it is, outside the control double, with the proof that only a device gives.
            made = run_sharing.run_du.launch(dict(inner, sharing="none"), directory, host=host, base_env=base_env)
            made["sharing"].update(label="mps", verified=True)
            return made
        state["receivers"] = {sp.RECEIVER: dict(run_sharing.RECEIVERS[sp.RECEIVER], launch=proven)}
        grader = driver.Grade()
        view = driver.CellView(grader, "small", False)
        with contextlib.redirect_stdout(io.StringIO()):
            made = driver.run_census(view, state, cell)
        self.assertEqual(view.failed(), [])
        self.assertEqual([item["check"] for item in grader.results], ["launch", "log", "sources"])
        text = (cell["out"] / "census" / "gnb.yml").read_text()
        self.assertIn("  mac_level: \"debug\"\n  broadcast_enabled: true\n", text)
        self.assertEqual((made["status"], made["reason"], made["launch"]), ("counted", None, "census"))
        rows = {row["source"]: row for row in made["rows"]}
        # 120 uplink slots with a PUSCH, 393 slots from the first to the last of them, and an SSB once a frame.
        self.assertEqual((made["census"]["slot_lines"], made["census"]["span_slots"]), (120, 393))
        self.assertEqual(rows["pusch_dmrs"]["occasions"], 120)
        self.assertEqual(rows["pusch_dmrs"]["slots_of_a_frame"], {"7": 20, "8": 20, "9": 20, "17": 20, "18": 20, "19": 20})
        self.assertAlmostEqual(rows["pusch_dmrs"]["occasions_per_second"], 120 / (393 * 0.0005), places=2)
        self.assertEqual((rows["ssb"]["state"], rows["ssb"]["occasions"]), ("placed", 20))
        self.assertEqual([row["source"] for row in made["rows"] if row["state"] == "not_placed"],
                         ["pucch_dmrs", "pdsch_dmrs", "pdcch_dmrs", "srs", "csi_rs", "prs"])
        self.assertEqual(sp.check_sources({"schema": sp.SOURCES_SCHEMA, "cells": [made]}, ["small"]),
                         {"placed": 2, "not_placed": 6, "not_counted": 0})
        lines = "\n".join(grader.lines)
        self.assertIn("PASS  I-11 small census sources: occasions per second that the scheduled gNB issued", lines)
        self.assertIn("prs not placed (200)", lines)
        self.assertIn("NOTE  I-11 small census recorded: 2 of 8 sources are placed", lines)
        # A launch whose log holds no slot decision is no census, and nothing is said of a source.
        (self.root / "census.log").write_text("")
        try:
            state, cell, control, daemon = self.bench("census-empty")
            state["receivers"] = {sp.RECEIVER: dict(run_sharing.RECEIVERS[sp.RECEIVER], launch=proven)}
            view = driver.CellView(driver.Grade(), "small", False)
            with contextlib.redirect_stdout(io.StringIO()):
                made = driver.run_census(view, state, cell)
        finally:
            (self.root / "census.log").write_text(CENSUS_LOG, encoding="ascii")
        self.assertEqual((made["status"], made["rows"]), ("not_counted", []))
        self.assertEqual([item["check"] for item in view.failed()], ["log", "sources"])

    def test_an_entry_that_the_release_does_not_offer_blocks_its_cells_beside_the_gnb(self):
        # The release of the Spark: a daemon that is not started with static partitioning.
        state, cell, control, daemon = self.bench("static", static=False)
        grader, rows = driver.Grade(), []
        view = driver.CellView(grader, "small", False)
        with contextlib.redirect_stdout(io.StringIO()):
            driver.run_entry(view, state, cell, "mps_static_sm", rows)
        self.assertEqual(view.failed(), [])
        self.assertEqual([(row["id"], row["status"], row["receiver"], row["launches"]) for row in rows],
                         [("f7-20-monolithic-mps_static_sm-first-x4", "blocked", sp.RECEIVER, [])])
        self.assertEqual(rows[0]["paired_with"], "f7-20-monolithic-mps_default-first-x4")
        self.assertTrue(rows[0]["reason"])
        self.assertRegex(grader.lines[0], r"^PASS  I-11 small mps_static_sm blocked: BLOCKED CELL: "
                                          r"f7-20-monolithic-mps_static_sm-first-x4: the entry mps_static_sm is no run "
                                          r"beside the gNB on this host and no default stands in its place\. Reason: ")
        self.assertFalse(list((cell["out"]).glob("sharing/*/*/*")))    # nothing was launched under it
        # The base of every pair cannot be blocked: a daemon without client priorities fails mps_priority alone.
        state, cell, control, daemon = self.bench("priority", priorities=False)
        grader, rows = driver.Grade(), []
        with contextlib.redirect_stdout(io.StringIO()):
            driver.run_entry(driver.CellView(grader, "small", False), state, cell, "mps_priority", rows)
        self.assertEqual((rows[0]["status"], grader.results[0]["passed"]), ("blocked", True))
        self.assertIn("Unrecognized command: get_default_client_priority", rows[0]["reason"])


# ---------------------------------------------------------------- the run from its first case to its records
ORDER = ["flat", "varying", "noisy", "flat", "crc_failure", "varying", "noisy"]
NO_RESULT = {"outcome": "missing", "reason": "no_result", "completed": False, "t_complete_ns": 0}


def records_of(count, special=None, ledger=None):
    """The records of a launch of count admitted grants, each ended as its class says but those special names."""
    grants, radio = [], []
    for sequence in range(count):
        slot = 2100 + 3 * sequence
        base = 1000000 * (sequence + 1)
        grants.append({"key": f"du.1.{slot}.0.4660", "sequence": sequence, "absolute_slot": slot, "sfn": slot // 20,
                       "slot": slot % 20, "numerology": 1, "harq_id": 3, "admission": "admitted", "member_id": "wide-s17",
                       "admitted_ordinal": sequence})
        made = {"key": grants[-1]["key"], "sequence": sequence, "reason": "", "stage": "dispatched", "completed": True,
                "resident": True, "t_offer_ns": base - 400000, "t_deliver_ns": base, "t_dispatch_ns": base + 100,
                "t_complete_ns": base + 250000, "outcome": dg.STIMULI[ORDER[sequence % len(ORDER)]]["expect"]}
        made.update((special or {}).get(sequence, {}))
        radio.append(made)
    return types.SimpleNamespace(grants=grants, radio=radio, report={"ledger": dict(ledger or {})})


def account_of(run):
    outcomes = {name: sum(line["outcome"] == name for line in run.radio) for name in dg.OUTCOMES}
    return {"offered": len(run.grants), "admissions": {"admitted": len(run.grants), "late": 0}, "outcomes": outcomes}


class FakeArm:
    """What the driver of I-04 returns of one arm, with the keys that this step reads."""

    def __init__(self, name, late=0, run=None, directory=None):
        self.name, self.run, self.directory = name, run or records_of(700), Path(directory or "/nonexistent")
        self.account = account_of(self.run)
        times = {"grid_to_result_members": gs.distribution([240.0, 250.0, 700.0]),
                 "grid_to_result_all": gs.distribution([240.0, 250.0, 700.0])}
        self.row = {"arm": name, "consumer": ds.CONSUMERS[name], "offered": 1200, "admitted": 860, "times": times,
                    "real_time": {"late": late, "missing": 0}, "scheduler_attach": 0}


class Run(unittest.TestCase):
    """The order of the cases, the row of each cell and the four records, with every launch stood in for.

    The accepted drivers, the launches of the sharing cells and the census are replaced by what
    they return, so that the run of the driver itself is checked from its first case to its
    grade: which case follows which, when a row is executed and when it is blocked, and that the
    records it writes are the records its own readers accept.
    """

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.control = module("tests/unit/test_memory_paths.py", "memory_paths_unit_double").Control()
        self.late_at = self.event_at = None
        self.event, self.ledger = {5: NO_RESULT}, None

    def stand_ins(self, resolved):
        real_grants, real_soak, real_sharing, test = resolved["grants"], resolved["soak"], resolved["sharing"], self

        def run_build(grader, config, profile, receipt, out):
            grader.check("build", "receipt", True, "the receipt of a stand-in")
            return {"facts": dg.check_build(profile, receipt), "symbols": 1}

        def run_grant_set(grader, config, profile, receipt, out):
            members = dg.expand(profile, load(ROOT / profile["grant_set"]["base_grant"]))
            (out / "grant_set.json").write_text(json.dumps(sp.set_record(profile, members)))
            grader.check("grant_set", "declared set", True, f"{len(members)} members")
            return members, [mock.Mock(directory=str(out)) for _ in members]

        def run_stimulus(grader, config, profile, receipt, members, stores, out):
            grader.check("stimulus", "channel application", True, "four classes")
            return [{"stimulus_id": name} for name in config["stimuli"]]

        def s51_arm(grader, config, profile, facts, members, stores, stimuli, out, spec):
            grader.check(spec["arm"], "accounting", True, "every offered grant once in both record files")
            here = (profile["cell"], spec["arm"]) == test.event_at
            run = records_of(700, test.event if here else None, test.ledger if here else None)
            run.report["scheduler"] = {"overflow": 0}
            wrong = sum(line["outcome"] != dg.STIMULI[ORDER[line["sequence"] % len(ORDER)]]["expect"] for line in run.radio)
            ledger = run.report["ledger"]
            # The two accepted checks, as they are: no stale result at all, and every admitted grant as its class says.
            grader.check(spec["arm"], "no stale read", not any(ledger.get(name) for name in
                                                              ("stale_reads", "stale_completions", "duplicate_completions")),
                         f"{ledger.get('stale_reads', 0)} stale reads, {ledger.get('stale_completions', 0)} stale results")
            grader.check(spec["arm"], "outcomes", not wrong, f"{wrong} admitted grants did not end as their class says")
            return types.SimpleNamespace(name=spec["arm"], spec=spec, account=account_of(run), run=run,
                                         directory=test.scratch)

        def closing(case):
            def made(grader, *args):
                grader.check(case, "recorded", True, f"the case {case} of Sprint 5.1")
                return {"case": case}
            return made

        def soak_arm(grader, config, setup, members, stores, stimuli, out, name):
            late = 7 if (config["cell"], name) == test.late_at else 0
            grader.check(name, "launch", True, "du_gnb closed at its declared grants")
            grader.check(name, "accounting", late == 0, f"{late} grants came too late")
            run = records_of(700, test.event if (config["cell"], name) == test.event_at else None)
            wrong = sum(line["outcome"] != dg.STIMULI[ORDER[line["sequence"] % len(ORDER)]]["expect"] for line in run.radio)
            # The accepted check, as it is: one admitted grant that did not end as its class says fails it.
            grader.check(name, "outcomes", not wrong, f"{wrong} admitted grants did not end as their class says, first: "
                                                      "grant 5 of wide-s17 with the class varying ended as missing")
            grader.note(name, "recorded, not graded: a note of the accepted case")
            return FakeArm(name, late, run, test.scratch)

        def payloads(grader, setup, members, arms):
            for name in ("capture_only", "concurrent"):
                grader.check("payloads", name, True, "the known payloads decode alike")
            return {"capture_only": {"classes": 20}}

        resolved["grants"] = mock.Mock(wraps=real_grants, run_build=run_build, run_grant_set=run_grant_set,
                                       run_stimulus=run_stimulus, run_arm=s51_arm, run_tap=closing("tap"),
                                       run_parity=closing("parity"), run_fallbacks=closing("fallbacks"),
                                       outside=lambda run: ["100 x slot 19 blocks 26 to 257 (prb)"],
                                       launch_seconds=real_grants.launch_seconds)
        resolved["soak"] = mock.Mock(wraps=real_soak, run_arm=soak_arm, run_payloads=payloads,
                                     ConfigError=real_soak.ConfigError)
        resolved["sharing"] = mock.Mock(wraps=real_sharing, brief=real_sharing.brief,
                                        study_host=lambda core: (Path(sys.executable), {"schema": gs.SUBMISSION_SCHEMA}))
        return resolved

    def entry(self, view, state, cell, entry, rows):
        for item in cell["planned"]:
            if item["run"]["axes"]["gpu_sharing"] != entry:
                continue
            blocked = entry == "mps_static_sm"
            radio = {arm: {"service": gs.distribution([240.0, 260.0]), "real_time": {"late": 0, "missing": 0}}
                     for arm in ds.ARMS}
            rows.append({"id": item["id"], "cell": cell["cell"], "entry": entry, "status": "blocked" if blocked else
                         "executed", "reason": "the release starts no daemon with -S" if blocked else None,
                         "contention_cell": not blocked and item["factors"]["sensor_load"] == 4, "radio": radio})
        view.check(entry, "blocked" if entry == "mps_static_sm" else "launches", True, f"the cells of {entry}")

    def census(self, view, state, cell):
        view.check("census", "launch", True, "the launch of the census")
        rows = sp.source_rows(sp.census(CENSUS_LOG, 30, 20), cell["record"])
        return {"cell": cell["cell"], "profile": cell["profile"]["profile_id"], "status": "counted", "reason": None,
                "launch": "census", "rows": rows}

    def drive(self, config, *extra):
        out = self.scratch / f"run-{len(list(self.scratch.iterdir()))}" / "split_profiles"
        out.parent.mkdir()
        path = out.parent / "config.json"
        path.write_text(json.dumps(config))
        tool = {"path": sys.executable, "sha256": "ab" * 32}
        receipt = {"du_build": "build/ocudu-du-o3", "executables": {"du_gnb": tool}, "binary": "du_gnb",
                   "split": "monolithic", "ingress": {"adapter": "upper_phy_grid", "seam": "ru_uplink_symbols"},
                   "build_options": {"ENABLE_CUDA": True, "ISAC_O3_ROUTE": True, "receiver_patch": True}}
        core = {"executables": {"sense_host": tool}, "device": "cuda", "sources_sha256": "cd" * 32}
        real_resolve, real_daemon = driver.resolve, run_sharing.Daemon
        sensor = {"of": "s36", "said": "a stand-in for the sensor", "engine_dir": "/e", "artifact_dir": "/a",
                  "artifact_sha256": "a" * 64, "engine_sha256": "e" * 64}
        patches = (
            mock.patch.object(driver, "resolve", lambda config_, only=None: self.stand_ins(real_resolve(config_, only))),
            mock.patch.object(driver.native_du, "verified_receipt", lambda build: receipt),
            mock.patch.object(driver.native_adapter, "verified_receipt", lambda build: {"executables": {"obs_tail": tool}}),
            mock.patch.object(driver.native_core, "verified_receipt", lambda build: core),
            mock.patch.object(driver.run_sharing, "Daemon", lambda host, pipe, log: real_daemon(
                self.control, self.scratch / "pipe", self.scratch / "log", base_env={"PATH": "/usr/bin"})),
            mock.patch.object(driver, "resolve_sensor", lambda config_, cell, state: dict(sensor)),
            mock.patch.object(driver, "run_entry", self.entry), mock.patch.object(driver, "run_census", self.census))
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            status, said = run_main("--config", path, "--output-dir", out, *extra)
        grade = load(out / "grade.json") if (out / "grade.json").is_file() else None
        return status, said, grade, out

    def test_a_run_at_both_cells_closes_with_two_executed_rows_and_four_records_that_validate(self):
        status, said, grade, out = self.drive(load(CHECK_CONFIG))
        self.assertEqual(status, 0, said)
        self.assertEqual((grade["judgment"], grade["hardware_gate"], grade["checks_failed"], grade["partial"]),
                         ("pass", "closed", 0, False))
        self.assertEqual(grade["rows"], {"demo_20mhz": "executed", "ota_100mhz": "executed"})
        cells = ["demo_20mhz", "ota_100mhz"]
        matrix, sources = load(out / sp.MATRIX_FILE), load(out / sp.SOURCES_FILE)
        self.assertEqual(sp.check_matrix(matrix, cells), {"executed": 2, "blocked": 0})
        self.assertEqual(sp.check_sources(sources, cells)["not_counted"], 0)
        self.assertEqual([(row["profile"], row["s51"] if isinstance(row["s51"], str) else sorted(row["s51"]))
                          for row in matrix["rows"]],
                         [("gnb_monolithic", "accepted in Sprint 5.1 at this cell, and not repeated"),
                          ("gnb_monolithic_100", ["arms", "fallbacks", "offered", "outside_the_set", "parity", "tap"])])
        for row in matrix["rows"]:
            self.assertEqual((row["sharing"]["cells"], row["sharing"]["executed"], row["sharing"]["blocked"]), (7, 6, 1))
            self.assertEqual(row["real_time"], {"launches": 21, "late": 0, "missing": 0, "kept": True,
                                                "max_unanswered_share": 0.001, "events": []})
            self.assertEqual(sorted(row["arms"]), sorted(ds.ARMS))
        sensing, sharing = load(out / sp.SENSING_FILE), load(out / sp.SHARING_FILE)
        self.assertEqual((sensing["schema"], [item["cell"] for item in sensing["cells"]]), (ds.SENSING_SCHEMA, cells))
        self.assertEqual([[arm["arm"] for arm in item["arms"]] for item in sensing["cells"]], [list(ds.ARMS)] * 2)
        self.assertEqual((sharing["schema"], sharing["receiver"], len(sharing["cells"]), len(sharing["blocked_cells"])),
                         (gs.MATRIX_SCHEMA, sp.RECEIVER, 14, 2))
        for record in (matrix, sensing, sharing, sources):
            self.assertEqual((record["label"], record["timing_label"], record["graded"], record["complete"]),
                             (sp.LABEL, sp.TIMING_LABEL, False, True))
        # The order of the cases: the first cell whole, then the second, then the daemon and the records.
        cases = list(dict.fromkeys(item["case"] for item in grade["results"]))
        self.assertEqual(cases[:2], ["build", "profiles"])
        self.assertEqual([case for case in cases if case.startswith("ota_100mhz")][:3],
                         ["ota_100mhz set", "ota_100mhz s51", "ota_100mhz sensor"])
        self.assertNotIn("demo_20mhz s51", cases)
        self.assertLess(cases.index("demo_20mhz census"), cases.index("ota_100mhz set"))
        self.assertEqual(cases[-4:], ["restore", "demo_20mhz row", "ota_100mhz row", "record"])
        # The grade keeps every check of an accepted case, and says the folded ones in one line each.
        lines = (out / "grade.txt").read_text().splitlines()
        self.assertTrue(all(line.isascii() for line in lines))
        self.assertLessEqual(sum(line.startswith(("PASS", "FAIL", "NOTE")) for line in lines), 70)
        self.assertEqual(sum("accepted case" in line and " ota_100mhz s51 " in line for line in lines), 1)
        self.assertIn("PASS  I-11 ota_100mhz row executed: the monolithic row at ota_100mhz is executed", "\n".join(lines))
        self.assertIn("the gNB kept real time in every one of 21 launches", "\n".join(lines))
        self.assertTrue(grade["notes_of_accepted_cases"])
        manifest = load(out / "manifest.json")
        self.assertEqual((manifest["index"], manifest["axes"]["split"], manifest["axes"]["cells"]), ("I-11", "monolithic", cells))
        self.assertIn("experiments/splits/gnb_monolithic_100.json", manifest["inputs"])

    def test_a_cell_that_does_not_run_fails_the_gate_unless_the_configuration_accepts_it_as_blocked(self):
        self.late_at = ("ota_100mhz", "capture_only")
        status, said, grade, out = self.drive(load(CHECK_CONFIG))
        self.assertEqual(status, 1, said)
        self.assertEqual((grade["judgment"], grade["rows"]), ("fail", {"demo_20mhz": "executed", "ota_100mhz": "blocked"}))
        failed = [(item["case"], item["check"]) for item in grade["results"] if not item["passed"]]
        self.assertEqual(failed, [("ota_100mhz capture_only", "accounting"), ("ota_100mhz row", "executed")])
        self.assertIn("name the cell under accept_blocked in the configuration", said)
        row = load(out / sp.MATRIX_FILE)["rows"][1]
        self.assertEqual((row["status"], row["accepted_as_blocked"]), ("blocked", False))
        self.assertIn("first: ota_100mhz capture_only accounting: 7 grants came too late", row["reason"])
        # The sharing cells of a cell whose arms did not hold are not launched: there is nothing to pair them with.
        self.assertEqual(row["sharing"]["cells"], 0)
        # The same run under the decision of the owner: the row is blocked with what the run showed, and no gate fails.
        status, said, grade, out = self.drive(dict(load(CHECK_CONFIG), accept_blocked=["ota_100mhz"]))
        self.assertEqual(status, 0, said)
        self.assertEqual((grade["judgment"], grade["checks_failed"], grade["rows"]["ota_100mhz"]), ("pass", 0, "blocked"))
        self.assertEqual([(item["case"], item["check"]) for item in grade["checks_withheld_at_a_cell_accepted_as_blocked"]],
                         [("ota_100mhz capture_only", "accounting")])
        self.assertIn("PASS  I-11 ota_100mhz row blocked: BLOCKED CELL: the monolithic row at ota_100mhz is blocked with "
                      "what this run showed", said)
        self.assertNotIn("FAIL  ", said)
        matrix = load(out / sp.MATRIX_FILE)
        self.assertEqual(sp.check_matrix(matrix, ["demo_20mhz", "ota_100mhz"]), {"executed": 1, "blocked": 1})
        self.assertTrue(matrix["rows"][1]["accepted_as_blocked"])
        # The cell at which the gNB is accepted is never tolerated: a fault there fails the gate.
        self.late_at = ("demo_20mhz", "tap_off")
        status, said, grade, out = self.drive(dict(load(CHECK_CONFIG), accept_blocked=["ota_100mhz"]))
        self.assertEqual((status, grade["rows"]["demo_20mhz"]), (1, "blocked"))

    def test_a_grant_without_a_result_is_recorded_with_its_row_and_fails_no_gate_under_the_declared_share(self):
        # What the first acceptance of the step met: one admitted grant of one launch without a result.
        self.event_at = ("ota_100mhz", "capture_only")
        config = load(CHECK_CONFIG)
        status, said, grade, out = self.drive(config)
        self.assertEqual((status, grade["judgment"], grade["checks_failed"]), (0, "pass", 0), said)
        self.assertEqual(grade["rows"], {"demo_20mhz": "executed", "ota_100mhz": "executed"})
        held = [item for item in grade["results"] if item["case"] == "ota_100mhz capture_only" and item["check"] == "outcomes"]
        self.assertEqual(len(held), 1)
        self.assertTrue(held[0]["passed"])
        self.assertIn("REAL TIME NOT KEPT: 1 of 700 admitted grants are without a result, within the 1 that the declared "
                      "share 0.001 allows", held[0]["detail"])
        self.assertIn("NOTE  I-11 ota_100mhz capture_only arm capture_only: REAL TIME NOT KEPT: 1 of 700 admitted grants",
                      said)
        self.assertIn("grant 5 of wide-s17 with the class varying at 105.15 on HARQ 3 ended as missing (no_result)", said)
        row = load(out / sp.MATRIX_FILE)["rows"][1]
        self.assertEqual((row["status"], row["real_time"]["kept"], row["real_time"]["missing"],
                          [(event["launch"], event["sequence"], event["outcome"]) for event in row["real_time"]["events"]]),
                         ("executed", False, 1, [("arm capture_only", 5, "missing")]))
        self.assertIn("THE gNB DID NOT KEEP REAL TIME: 0 grants too late and 1 without a result over 21 launches", said)
        arms = {arm["arm"]: arm["real_time"] for arm in load(out / sp.SENSING_FILE)["cells"][1]["arms"]}
        self.assertEqual((arms["capture_only"]["unanswered"], arms["tap_off"]["unanswered"]), (1, 0))
        # The same event in an arm of Sprint 5.1 at the second cell is read alike.
        self.event_at = ("ota_100mhz", "wide_off")
        status, said, grade, out = self.drive(config)
        self.assertEqual((status, grade["rows"]["ota_100mhz"]), (0, "executed"), said)
        self.assertIn("NOTE  I-11 ota_100mhz s51 arm wide_off: REAL TIME NOT KEPT: 1 of 700", said)
        # One stale result beside the one grant without a result: the accepted check on stale results is read with
        # the event, and a second stale result, a stale read or a duplicate fails it as accepted.
        self.ledger = {"stale_completions": 1}
        status, said, grade, out = self.drive(config)
        self.assertEqual((status, grade["rows"]["ota_100mhz"]), (0, "executed"), said)
        stale = [item for item in grade["results"] if item["check"] == "wide_off no stale read"]
        self.assertEqual([item["passed"] for item in stale], [True])
        self.assertIn("1 stale result(s) beside 1 grant(s) without a result that the launch records", stale[0]["detail"])
        self.assertIn("the ledger of the DU counted 1 stale completions", said)
        for ledger in ({"stale_completions": 2}, {"stale_completions": 1, "stale_reads": 1}):
            self.ledger = ledger
            status, said, grade, out = self.drive(config)
            self.assertEqual((status, grade["rows"]["ota_100mhz"]), (1, "blocked"), said)
            self.assertIn("FAIL  I-11 ota_100mhz s51 wide_off no stale read:", said)
        # A stale result without a grant that lacks a result fails as accepted.
        self.event, self.ledger = {}, {"stale_completions": 1}
        status, said, grade, out = self.drive(config)
        self.assertEqual((status, grade["rows"]["ota_100mhz"]), (1, "blocked"), said)

    def test_a_grant_without_a_result_beyond_the_share_and_a_decode_against_its_class_fail_the_gate(self):
        # Under the share of the configuration, 0.001, one grant of 700 is within its ceiling of one, and two are not.
        self.event_at, self.event = ("ota_100mhz", "capture_only"), {5: NO_RESULT, 40: NO_RESULT}
        status, said, grade, out = self.drive(load(CHECK_CONFIG))
        self.assertEqual((status, grade["rows"]["ota_100mhz"]), (1, "blocked"), said)
        failed = [(item["case"], item["check"]) for item in grade["results"] if not item["passed"]]
        self.assertEqual(failed, [("ota_100mhz capture_only", "outcomes"), ("ota_100mhz row", "executed")])
        self.assertIn("FAIL  I-11 ota_100mhz capture_only outcomes: 2 of 700 admitted grants did not end as their class "
                      "says: they are without a result, more than the 1 that the declared share 0.001 allows", said)
        # The note that the accepted case made behind the held check is printed with the failure.
        self.assertIn("NOTE  I-11 ota_100mhz capture_only recorded, not graded: a note of the accepted case", said)
        # A share of zero is the accepted check: one grant without a result fails the arm.
        self.event = {5: NO_RESULT}
        config = load(CHECK_CONFIG)
        config["expect"]["max_unanswered_share"] = 0
        status, said, grade, out = self.drive(config)
        self.assertEqual((status, grade["rows"]["ota_100mhz"]), (1, "blocked"), said)
        # A decode that contradicts its class fails under every share.
        self.event = {7: {"outcome": "crc_fail"}}
        config["expect"]["max_unanswered_share"] = 0.5
        status, said, grade, out = self.drive(config)
        self.assertEqual((status, grade["rows"]["ota_100mhz"]), (1, "blocked"), said)
        self.assertIn("grant 7 of wide-s17 with the class flat ended as crc_fail, a decode that contradicts its class", said)

    def test_a_run_at_one_cell_says_that_it_is_partial(self):
        status, said, grade, out = self.drive(load(CHECK_CONFIG), "--only", "ota_100mhz")
        self.assertEqual((status, grade["partial"], grade["rows"]), (0, True, {"ota_100mhz": "executed"}))
        self.assertIn("NOTE  I-11 record PARTIAL: this run launched at ota_100mhz alone (--only), of demo_20mhz, "
                      "ota_100mhz. It is a quick check and closes no step", said)
        matrix = load(out / sp.MATRIX_FILE)
        self.assertEqual((matrix["complete"], matrix["cells_of_the_step"]), (False, ["demo_20mhz", "ota_100mhz"]))


class Held(unittest.TestCase):
    """A check of an accepted driver that is held while its case runs, and said when the launch was read."""

    def view(self):
        grader = driver.Grade()
        return grader, driver.CellView(grader, "small", False)

    def test_a_held_check_that_is_settled_as_passed_is_one_passed_check_of_its_case(self):
        grader, view = self.view()
        with contextlib.redirect_stdout(io.StringIO()):
            with view.under("tap_off", "the arm tap_off of I-04", hold=("outcomes",)):
                view.check("tap_off", "launch", True, "closed at its declared grants")
                self.assertFalse(view.check("tap_off", "outcomes", False, "1 admitted grants did not end as their class says"))
                self.assertEqual((len(grader.results), len(view.held)), (1, 1))
                view.settle(view.held[0], [], "recorded with its row")
        self.assertEqual([(item["case"], item["check"], item["passed"], item["detail"]) for item in grader.results],
                         [("small tap_off", "launch", True, "closed at its declared grants"),
                          ("small tap_off", "outcomes", True, "recorded with its row")])
        self.assertEqual((view.held, view.failed()), ([], []))
        self.assertEqual(len(grader.lines), 1)
        self.assertIn("2 of 2 checks of the arm tap_off of I-04 passed, launch, outcomes", grader.lines[0])

    def test_a_held_check_that_nobody_settles_is_said_as_it_was_made_and_another_check_is_never_held(self):
        grader, view = self.view()
        with contextlib.redirect_stdout(io.StringIO()):
            with view.under("tap_off", "the arm tap_off of I-04", hold=("outcomes",)):
                view.check("tap_off", "outcomes", False, "1 admitted grants did not end as their class says")
                view.check("tap_off", "accounting", False, "a violation")
                self.assertEqual([item["check"] for item in grader.results], ["accounting"])
            view.check("census", "outcomes", False, "outside a case that holds it")
        self.assertEqual([(item["check"], item["passed"], item["detail"]) for item in grader.results],
                         [("accounting", False, "a violation"),
                          ("outcomes", False, "1 admitted grants did not end as their class says"),
                          ("outcomes", False, "outside a case that holds it")])
        self.assertEqual(len(view.failed()), 3)

    def test_the_configuration_declares_the_share_and_a_share_that_is_no_share_is_refused(self):
        config = load(CHECK_CONFIG)
        self.assertEqual((config["expect"]["max_unanswered_share"], load(CONFIG)["expect"]["max_unanswered_share"]),
                         (0.001, 0.001))
        for value in (1, -0.01, "0.001", None, True):
            with tempfile.TemporaryDirectory() as work:
                path = Path(work) / "config.json"
                path.write_text(json.dumps(dict(config, expect=dict(config["expect"], max_unanswered_share=value))))
                with self.assertRaises(driver.ConfigError):
                    driver.load_config(path)
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "config.json"
            path.write_text(json.dumps(dict(config, expect={"min_window_share": 0.9})))
            with self.assertRaises(driver.ConfigError):
                driver.load_config(path)


class Tree(unittest.TestCase):
    def test_the_gate_runs_the_driver_on_its_two_configurations_and_no_suite(self):
        gate = load(ROOT / "experiments/infocom_ws/gates/i11.json")
        self.assertEqual((gate["driver"]["config"], gate["driver"]["check_config"], gate["driver"]["output"],
                          gate["driver"]["holds_host"]),
                         ("configs/integration/split_profiles.json", "configs/integration/split_profiles_check.json",
                          "split_profiles", True))
        self.assertEqual(gate["accepts"], "BUILD ACCEPTED")
        for path in gate["unit"]:
            self.assertTrue((ROOT / path).is_file(), path)
        suites = load(ROOT / "tests/suites.json")
        for path in ("tests/unit/test_split_profiles.py", "tests/unit/test_split_profiles_driver.py"):
            self.assertNotIn(path, suites["demonstration"])    # a module of the study is of the twin suite

    def test_the_driver_grades_no_time_and_names_the_label_of_every_line(self):
        text = (ROOT / "tests/integration/split_profiles.py").read_text()
        self.assertTrue(text.isascii())
        self.assertIn("\"graded\": False", text)
        self.assertIn("recorded, not graded", text)
        self.assertEqual((driver.INDEX, driver.SELECTOR, sp.LABEL, sp.TIMING_LABEL),
                         ("I-11", "split_profiles", ds.LABEL_LOAD_ONLY, "wall_clock_du_pacing"))


if __name__ == "__main__":
    unittest.main()
