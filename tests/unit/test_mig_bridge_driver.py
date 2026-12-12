#!/usr/bin/env python3
"""Check the driver of workshop step I-13 (selector mig_bridge) without a GPU and without a build.

    python tests/unit/test_mig_bridge_driver.py -v

The driver launches no worker: it reads what the sessions of scripts/run_m3.py left. Here the
sessions are made by that tool on doubles (tests/unit/mig_bridge_double.py), in a directory of the
test, from a study, profiles, a cell list and a protocol that the test owns (docs/dev/TESTING.md,
rule 43), and the driver then reads them as the gate does:

  * the plan resolves on any host, for both configurations, and launches and writes nothing;
  * the rules of the configuration are refused one by one;
  * the gate on a station that holds both sessions passes its seven cases and writes
    mig_inventory.json and station_matrix.json, and its lines fit the summary of a gate;
  * the gate fails on the reference host, on a station that holds one state alone, on a study
    that was edited behind a session, on a launch whose record names other devices than the
    binding, on a binding that was not proven and on a cell that failed;
  * the quick check reads the state of the host and the quick sessions it holds, on a station in
    either state and on the reference host.

What these cases cannot show is on the page of the step: docs/interfaces/MIG_BRIDGE.md.
"""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "integration"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mig_bridge as driver  # noqa: E402
from ocudu_cuda_isac.episodes import mig_bridge as mb  # noqa: E402
import host_chain as chain_tool  # noqa: E402
import mig_bridge_double as double  # noqa: E402
import run_m3 as tool  # noqa: E402
from test_mig_bridge import Control, SAVED  # noqa: E402

DRIVER = ROOT / "tests/integration/mig_bridge.py"
CONFIG = ROOT / "configs/integration/mig_bridge.json"
CHECK_CONFIG = ROOT / "configs/integration/mig_bridge_check.json"
GATE = ROOT / "experiments/infocom_ws/gates/i13.json"
SUMMARY_LINES = 80


def load(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def results_names():
    runs = ROOT / "results" / "runs"
    return sorted(path.name for path in runs.iterdir()) if runs.is_dir() else []


class Bench:
    """A checkout of a test: its own records, the sessions that the tool made on doubles, and the driver on them."""

    def __init__(self, home):
        self.home = Path(home)
        self.study = double.own_tree(self.home)
        self.listing, _ = chain_tool.load_list(self.home, self.home / self.study["chain"]["list"])
        self.configs = {}
        for mode in driver.MODES:
            self.configs[mode] = self.home / f"mig_bridge_{mode}.json"
            self.configs[mode].write_text(json.dumps(dict(load(CONFIG), mode=mode)), encoding="ascii")
        self.said = []

    def session(self, name, kind="session", host=double.STATION, runner=None, **switches):
        profile = double.own_profile(host)
        devices = double.TWO if mb.inventory_of(SAVED[name]["answers"])["state"] == "mig_on" else ()
        machine = double.Machine(SAVED[name]["answers"], devices, **switches)
        inner = runner or double.runner(Control)
        probe = self.home / "sense_probe"
        probe.write_text("a double of the probe\n")
        ctx = tool.Context(ROOT, double.Site(host), machine, profile, self.study, self.listing, double.own_cells(),
                           double.own_protocol(), kind, say=self.said.append,
                           runners={"staged_harness": inner, "du_gnb": inner}, probe=probe, home=self.home,
                           resolve=tool.resolver(ROOT, profile, self.listing, lenient=True),
                           study_path=self.home / mb.STUDY_FILE)
        return tool.run_session(ctx)

    def both(self, kind="session", host=double.STATION):
        self.session("mig_off", kind, host)
        self.session("two_instances", kind, host)

    def run(self, mode="station", host=double.STATION, now="mig_off", name="out"):
        """The driver in one mode on this checkout: (its status, what it printed, its output directory)."""
        out = self.home / "evidence" / name / "mig_bridge"
        devices = double.TWO if mb.inventory_of(SAVED[now]["answers"])["state"] == "mig_on" else ()
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            status = driver.main(["--config", str(self.configs[mode]), "--output-dir", str(out)], root=self.home,
                                 site=double.Site(host), machine=double.Machine(SAVED[now]["answers"], devices),
                                 home=self.home)
        return status, said.getvalue(), out


class Case(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        patched = mock.patch.dict(os.environ, {}, clear=False)
        patched.start()
        self.addCleanup(patched.stop)
        os.environ.pop(mb.VARIABLE, None)
        self.bench = Bench(self.temporary.name)

    def lines(self, text, kind):
        return [line for line in text.splitlines() if line.startswith(kind + "  ")]


class Plan(unittest.TestCase):
    def plan(self, config):
        done = subprocess.run([sys.executable, str(DRIVER), "--config", str(config), "--plan"], capture_output=True,
                              text=True, timeout=300, check=False, cwd=ROOT)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done.stdout

    def test_the_plan_resolves_the_cells_of_both_states_and_nothing_is_launched_or_written(self):
        before = results_names()
        said = self.plan(CONFIG)
        self.assertIn("mig_bridge: I-13, the mode station, cases inputs, sessions, inventory, bindings, matrix, framework, "
                      "record; the sessions it reads are of the kind session", said)
        study = mb.load_study(ROOT / mb.STUDY_FILE)
        # Every part of both states with its cells, for every profile of the host of the study.
        for state in mb.STATES:
            for part in tool.parts_of(study):
                self.assertRegex(said, rf"  \S+ {mb.STATE_WORDS[state]} {part['name']}: \d+ cells from configs/integration/")
        self.assertRegex(said, r"  pair \S+-mig-\S+ against \S+-mps-\S+: gpu_sharing")
        self.assertRegex(said, r"  overlay mps_pacing of configs/integration/mps_pacing.json for staged_harness-")
        self.assertRegex(said, r"  blocked cells of the Framework's pipeline: f11-")
        self.assertIn("mig_bridge: the plan resolves; nothing was launched or written", said)
        for name in ("configs/integration/mig_bridge.json", mb.STUDY_FILE, "experiments/infocom_ws/cells.jsonl",
                     "scripts/run_m3.py", "src/ocudu_cuda_isac/episodes/mig_bridge.py"):
            self.assertRegex(said, rf"  {name}: [0-9a-f]{{16}}")
        self.assertEqual(before, results_names())

    def test_the_quick_check_reads_the_quick_sessions_and_its_plan_is_the_smaller_one(self):
        said = self.plan(CHECK_CONFIG)
        self.assertIn("the mode check, cases inputs, host, quick; the sessions it reads are of the kind quick", said)
        gate, check = load(CONFIG), load(CHECK_CONFIG)
        self.assertEqual(sorted(key for key in gate if gate[key] != check[key]), ["mode"])
        whole, quick = self.plan(CONFIG), said
        self.assertLess(len(quick.splitlines()), len(whole.splitlines()))

    def test_a_run_names_a_new_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            for arguments, said in ((["--output-dir", temporary], "already exists. Evidence is never overwritten."),
                                    ([], "name a new directory with --output-dir, or ask for --plan")):
                done = subprocess.run([sys.executable, str(DRIVER), "--config", str(CONFIG), *arguments],
                                      capture_output=True, text=True, timeout=300, check=False, cwd=ROOT)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn(said, done.stderr)


class Configuration(unittest.TestCase):
    def test_every_rule_of_the_configuration_is_refused(self):
        good = load(CONFIG)
        self.assertEqual(driver.load_config(CONFIG), good)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            for change, words in ((lambda c: c.update(mode="rehearsal"), "the mode is one of"),
                                  (lambda c: c.update(index="I-12"), "is no integration-config/mig_bridge/v1 object"),
                                  (lambda c: c.pop("runs"), "with exactly"),
                                  (lambda c: c.update(study="/etc/station.json"), "study"),
                                  (lambda c: c.update(expect={"parts": 0, "framework_cells": 3}), "expect names the count")):
                config = json.loads(json.dumps(good))
                change(config)
                path.write_text(json.dumps(config))
                with self.assertRaises((driver.DriverError, driver.HostChainError)) as caught:
                    driver.load_config(path)
                self.assertIn(words, str(caught.exception))
            with self.assertRaises(driver.DriverError):
                driver.load_config(Path(temporary) / "absent.json")

    def test_the_inputs_resolve_on_the_records_of_a_checkout_and_count_what_the_configuration_expects(self):
        with tempfile.TemporaryDirectory() as temporary:
            bench = Bench(temporary)
            found = driver.resolve(load(bench.configs["station"]), bench.home)
            self.assertEqual((found["stations"], found["kind"]), ([double.STATION], "session"))
            self.assertEqual((len(found["every"]), len(found["pairs"]), len(found["framework"])), (24, 18, 3))
            self.assertEqual(len({item["part"] for item in found["parts"]}), load(CONFIG)["expect"]["parts"])
            quick = driver.resolve(load(bench.configs["check"]), bench.home)
            self.assertEqual((len(quick["every"]), len(quick["pairs"])), (9, 6))
            # A checkout without a profile of the host of the study is refused.
            (bench.home / "configs/hosts" / f"{double.STATION}.json").unlink()
            with self.assertRaises(driver.DriverError) as caught:
                driver.resolve(load(bench.configs["station"]), bench.home)
            self.assertIn("holds no profile of the host station", str(caught.exception))


class Gate(Case):
    """The gate on a station: it reads the two sessions and writes the two records."""

    def test_a_station_that_holds_both_sessions_closes_the_step_with_its_two_records(self):
        self.bench.both()
        status, said, out = self.bench.run()
        self.assertEqual(status, 0, said)
        grade = load(out / "grade.json")
        self.assertEqual((grade["judgment"], grade["hardware_gate"], grade["cases"], grade["cases_passed"],
                          grade["checks_failed"], grade["mode"]), ("pass", "closed", 7, 7, 0, "station"))
        self.assertEqual(self.lines(said, "FAIL"), [])
        for case in driver.MODES["station"]:
            self.assertTrue(any(f"PASS  I-13 {case} " in line for line in said.splitlines()), case)
        # station_matrix.json: the cells of both states with their controls, their receiver and their binding.
        matrix = mb.check_matrix(load(out / mb.MATRIX_FILE))
        self.assertEqual((matrix["host"], matrix["kind"], matrix["graded"]), (double.STATION, "session", False))
        self.assertEqual(matrix["counts"]["cells"], 24)
        self.assertEqual((matrix["counts"]["executed"], matrix["counts"]["pairs"], matrix["counts"]["pairs_formed"]),
                         (24, 18, 18))
        self.assertEqual({(row["state"], row["gpu_sharing"]) for row in matrix["cells"]},
                         {("mig_off", "mps_default"), ("mig_off", "time_slicing"), ("mig_on", "mig")})
        self.assertEqual({row["receiver"] for row in matrix["cells"]}, {"staged_harness", "du_gnb"})
        for row in matrix["cells"]:
            self.assertEqual(row["control"]["session"], row["session"])
            self.assertEqual(row["control"]["state"], row["state"])
            self.assertEqual(row["window_acquisition_ms"], 1.35)
            self.assertIsNotNone(row["service"]["concurrent"]["samples"])
            self.assertEqual(row["binding"] is not None, row["gpu_sharing"] == "mig")
        mig = next(row for row in matrix["cells"] if row["id"] == "f11-100-station-monolithic-mig-first-x4")
        self.assertEqual((mig["binding"]["receiver"]["uuid"], mig["binding"]["sensor"]["uuid"], mig["launched_as"]),
                         (double.RECEIVER, double.SENSOR, "time_slicing"))
        self.assertEqual(mig["engine"]["built_in_instance"], double.SENSOR)
        pair = next(item for item in matrix["pairs"] if item["cell"] == mig["id"])
        self.assertEqual((pair["against"], pair["varies"], pair["formed"]),
                         ("f11-100-station-monolithic-mps-first-x4", "gpu_sharing", True))
        self.assertEqual([item["id"] for item in matrix["blocked_cells"]], list(double.FRAMEWORK_CELLS))
        self.assertEqual(sorted(matrix["sessions"]), ["mig_off", "mig_on"])
        # mig_inventory.json: the inventory of both states, the layout, the binding and its proof.
        record = load(out / mb.INVENTORY_FILE)
        self.assertEqual((record["schema"], record["host"], sorted(record["states"])),
                         (mb.RECORD_SCHEMA, double.STATION, ["mig_off", "mig_on"]))
        on = record["states"]["mig_on"]["calls"][0]
        self.assertEqual((on["inventory"]["state"], on["binding"]["sensor"]["uuid"], on["proof"]["proven"]),
                         ("mig_on", double.SENSOR, True))
        self.assertEqual(record["states"]["mig_off"]["calls"][0]["inventory"]["devices"], [])
        self.assertIn("rule G7", record["host_change"])
        self.assertEqual(record["layout"], self.bench.study["layout"])
        manifest = load(out / "manifest.json")
        self.assertIn("no worker", manifest["launched"])
        self.assertEqual(sorted(manifest["files"]), ["grade.json", "grade.txt", mb.INVENTORY_FILE, mb.MATRIX_FILE])

    def test_the_lines_of_a_gate_fit_its_summary_and_each_is_one_line_of_printable_text(self):
        self.bench.both()
        status, said, out = self.bench.run()
        lines = (out / "grade.txt").read_text(encoding="ascii").splitlines()
        graded = [line for line in lines if line[:6] in ("PASS  ", "FAIL  ", "NOTE  ")]
        # The gate says about as much itself: the guard, the unit modules and its verdict.
        self.assertLessEqual(len(graded), SUMMARY_LINES - 25, len(graded))
        for line in lines:
            self.assertTrue(all(" " <= char <= "~" for char in line), line)
        notes = [line for line in graded if line.startswith("NOTE  I-13 matrix ")]
        # One line per receiver, cell and entry, with every overlap setting of it, and what was recorded.
        self.assertEqual(len([line for line in notes if "Recorded, not graded" in line]), 9)
        one = next(line for line in notes if "du_gnb at ota_100mhz, mig in 3g.126gb beside 3g.126gb" in line)
        for word in ("third-x1 ", "first-x1 ", "first-x4 ", "alone, ", "beside, slowdown ", "a contention cell"):
            self.assertIn(word, one)
        self.assertLessEqual(max(len(line) for line in graded), 1500)
        self.assertIn("1.35 ms", " ".join(notes))
        # A line that passes states what it counted (rule 18).
        said_bindings = next(line for line in graded if line.startswith("PASS  I-13 bindings MIG on"))
        self.assertRegex(said_bindings, r"\d+ launches of 9 executed cells read again from their records")
        self.assertIn("the receiver of the pin prints no identifier of its device", " ".join(graded))

    def test_the_reference_host_closes_nothing_and_says_where_the_gate_is_run(self):
        self.bench.both()
        status, said, out = self.bench.run(host=double.SPARK)
        self.assertEqual(status, 1)
        failed = self.lines(said, "FAIL")
        self.assertIn(f"this host, {double.SPARK}, is the host spark of the protocol", failed[0])
        self.assertIn("Here the quick check is: make check-i13", failed[0])
        self.assertFalse((out / mb.MATRIX_FILE).exists())
        self.assertEqual(load(out / "grade.json")["hardware_gate"], "open: a check failed")
        # A host without a profile is told so.
        status, said, _ = self.bench.run(host="some-other-host", name="other")
        self.assertIn("has no profile under configs/hosts", said)

    def test_a_station_that_holds_one_state_alone_closes_nothing(self):
        self.bench.session("mig_off")
        status, said, out = self.bench.run()
        self.assertEqual(status, 1)
        failed = " ".join(self.lines(said, "FAIL"))
        self.assertIn("this host holds no session of the state MIG on", failed)
        self.assertIn("python scripts/run_m3.py layout", failed)
        self.assertIn("the matrix is formed from the sessions of both states, and MIG on was not read", failed)
        self.assertFalse((out / mb.MATRIX_FILE).exists())
        # A quick session is no session of the gate.
        self.bench.session("two_instances", kind="quick")
        status, said, _ = self.bench.run(name="again")
        self.assertIn("this host holds no session of the state MIG on", said)

    def test_a_study_that_was_edited_behind_a_session_closes_nothing(self):
        self.bench.both()
        path = self.bench.home / mb.STUDY_FILE
        study = load(path)
        study["note"] += " A reading was confirmed."
        path.write_text(json.dumps(study, indent=2) + "\n", encoding="ascii")
        status, said, _ = self.bench.run()
        self.assertEqual(status, 1)
        self.assertIn("a file that a session hashes is not edited behind it (rule 17)", said)

    def test_a_launch_whose_record_names_other_devices_than_the_binding_closes_nothing(self):
        self.bench.both()
        directory = tool.session_directory(self.bench.home, "session", "mig_on", double.STATION)
        launch = directory / "parts/du_gnb-demo_20mhz.1/launches/time_slicing/first-x4/concurrent/launch.json"
        record = load(launch)
        record["sensor_environment"][mb.VARIABLE] = double.RECEIVER
        launch.write_text(json.dumps(record), encoding="ascii")
        status, said, _ = self.bench.run()
        self.assertEqual(status, 1)
        failed = self.lines(said, "FAIL")
        self.assertEqual(len(failed), 1, failed)
        self.assertIn("I-13 bindings MIG on", failed[0])
        self.assertIn("f11-20-station-monolithic-mig-first-x4 concurrent", failed[0])
        self.assertIn("a duplicate UUID", failed[0])
        # And a launch of the state MIG off that named an instance.
        off = tool.session_directory(self.bench.home, "session", "mig_off", double.STATION)
        launch = off / "parts/staged_harness-demo_20mhz.1/launches/mps_default/third-x1/tap_off/launch.json"
        record = load(launch)
        record["sensor_environment"] = {mb.VARIABLE: double.SENSOR}
        launch.write_text(json.dumps(record), encoding="ascii")
        status, said, _ = self.bench.run(name="again")
        self.assertIn("a launch on the full device named an instance", said)

    def test_a_binding_that_was_not_proven_and_a_cell_that_failed_close_nothing(self):
        self.bench.session("mig_off")
        self.bench.session("two_instances", cuda="parent", table="absent")
        status, said, _ = self.bench.run()
        self.assertEqual(status, 1)
        failed = " ".join(self.lines(said, "FAIL"))
        self.assertIn("staged_harness-demo_20mhz is blocked in attempt 1", failed)
        self.assertIn("the binding of the state MIG on is not proven in every call that ran a part", failed)
        self.assertIn("no reading names the instance", failed)
        # The administrator repairs nothing here: a later call with a proven binding runs the parts again.
        self.bench.session("two_instances", runner=double.runner(Control, fault="f11-20-station-mig-first-x4"))
        status, said, out = self.bench.run(name="again")
        self.assertEqual(status, 1)
        failed = " ".join(self.lines(said, "FAIL"))
        self.assertIn("staged_harness-demo_20mhz is failed in attempt 2", failed)
        self.assertIn("1 cell(s) failed, first: f11-20-station-mig-first-x4", failed)
        self.assertNotIn("is not proven", failed)
        # The third call runs the one part that is open, and the gate closes.
        self.bench.session("two_instances")
        status, said, out = self.bench.run(name="third")
        self.assertEqual(status, 0, said)
        self.assertEqual(load(out / mb.MATRIX_FILE)["sessions"]["mig_on"]["parts"]["staged_harness-demo_20mhz"]["attempt"],
                         "staged_harness-demo_20mhz.3")

    def test_a_cell_that_a_session_blocked_is_listed_and_its_pair_is_not_formed(self):
        self.bench.session("mig_off")
        self.bench.session("two_instances")
        # A cell of the state MIG on that was blocked with an answer of the station, in a part that was executed.
        directory = tool.session_directory(self.bench.home, "session", "mig_on", double.STATION)
        path = directory / "parts/du_gnb-ota_100mhz.1/part.json"
        part = load(path)
        cells = {cell["id"]: cell for cell in mb.cells_of(double.own_cells(), self.bench.study, "ota_100mhz", "du_gnb",
                                                          "session")}
        row = part["rows"][2]
        facts = {key: part[key] for key in ("host", "placement", "state", "receiver", "cell", "session", "attempt",
                                            "boundary", "control_arm", "binding")}
        part["rows"][2] = mb.station_row({"id": row["id"], "status": "blocked", "reason": "an answer of the station"},
                                         cells[row["id"]], dict(facts, engine=None, window_acquisition_ms=1.35))
        path.write_text(json.dumps(part), encoding="ascii")
        status, said, out = self.bench.run()
        self.assertEqual(status, 0, said)
        matrix = load(out / mb.MATRIX_FILE)
        self.assertEqual((matrix["counts"]["blocked"], matrix["counts"]["pairs_formed"]), (1, 17))
        self.assertIn(f"NOTE  I-13 matrix {row['id']}: BLOCKED CELL: an answer of the station", said)
        self.assertIn("1 not formed, because a cell of it is not executed", said)


class Check(Case):
    """The quick check: the state of the host now, and the quick sessions that it holds."""

    def test_a_station_is_told_its_state_and_how_a_quick_session_is_run(self):
        status, said, out = self.bench.run("check", now="mig_off")
        self.assertEqual(status, 0, said)
        self.assertIn("PASS  I-13 host inventory: as nvidia-smi answers now: state MIG off", said)
        self.assertIn("sessions of the gate on this host: MIG off not run, MIG on not run. In the present state, MIG off: "
                      "python scripts/run_m3.py session --quick, then python scripts/run_m3.py session", said)
        self.assertIn("this host holds no quick session yet, and nothing is read", said)
        self.assertEqual(load(out / "grade.json")["cases"], 3)
        self.assertFalse((out / mb.MATRIX_FILE).exists())

    def test_with_mig_on_the_instances_are_held_against_the_declared_layout(self):
        status, said, _ = self.bench.run("check", now="two_instances")
        self.assertEqual(status, 0, said)
        self.assertIn("PASS  I-13 host layout: the instances are the declared layout: receiver 3g.126gb", said)
        self.assertIn("It is proven by: python scripts/run_m3.py bind", said)
        for name in ("another_profile", "two_compute_instances_on_one_gpu_instance"):
            status, said, _ = self.bench.run("check", now=name, name=name)
            self.assertEqual(status, 1)
            self.assertIn("FAIL  I-13 host layout: the instances are not the declared layout: ", said)
            self.assertIn(SAVED[name]["expect"], said)
        status, said, _ = self.bench.run("check", now="pending_change", name="pending")
        self.assertEqual(status, 1)
        self.assertIn("the inventory of this host is not whole: GPU 0 is Disabled now and Enabled after its next reset", said)

    def test_the_quick_sessions_of_a_station_are_read_as_the_gate_reads_its_sessions(self):
        self.bench.both(kind="quick")
        status, said, out = self.bench.run("check", now="two_instances")
        self.assertEqual(status, 0, said)
        self.assertIn("PASS  I-13 quick MIG off: i13-quick-mig_off-unit-station: 1 call(s), every part executed", said)
        self.assertIn("PASS  I-13 quick MIG on: i13-quick-mig_on-unit-station", said)
        self.assertIn("9 rows of the quick session(s) of this host: 9 executed", said)
        self.assertIn("6 of 6 pairs formed", said)
        matrix = load(out / mb.MATRIX_FILE)
        self.assertEqual((matrix["kind"], matrix["counts"]["cells"]), ("quick", 9))
        self.assertIn("No row of it is a row of the gate", matrix["note"])
        # One state alone: its rows are read, and the pairs that wait for the other state are not formed.
        other = Bench(Path(self.temporary.name) / "other")
        other.session("mig_off", kind="quick")
        status, said, out = other.run("check", now="mig_off")
        self.assertEqual(status, 0, said)
        self.assertIn("6 rows of the quick session(s) of this host: 6 executed", said)
        self.assertIn("3 of 6 pairs formed", said)

    def test_a_quick_session_that_did_not_run_whole_fails_the_quick_check_with_its_part(self):
        self.bench.session("two_instances", kind="quick", cuda="other")
        status, said, _ = self.bench.run("check", now="two_instances")
        self.assertEqual(status, 1)
        failed = " ".join(self.lines(said, "FAIL"))
        self.assertIn("staged_harness-demo_20mhz is blocked in attempt 1", failed)
        self.assertIn("BLOCKED CELL: the binding is not proven: receiver: the CUDA runtime gave the UUID", said)

    def test_the_reference_host_rehearses_the_launcher_and_its_rows_name_their_host(self):
        self.bench.session("not_capable", kind="quick", host=double.SPARK)
        status, said, out = self.bench.run("check", host=double.SPARK, now="not_capable")
        self.assertEqual(status, 0, said)
        self.assertIn("state no MIG capability", said)
        self.assertIn("What runs here is a rehearsal of the launcher on the full device", said)
        matrix = load(out / mb.MATRIX_FILE)
        self.assertEqual((matrix["host"], matrix["placement"]), (double.SPARK, "one_spark"))
        self.assertIn(f"this host is not the host station of the protocol", matrix["note"])
        self.assertEqual({row["host"] for row in matrix["cells"]}, {double.SPARK})
        # Offered to the station as its control, a row of the reference host is refused.
        self.bench.session("two_instances", kind="quick")
        station = load(tool.session_directory(self.bench.home, "quick", "mig_on", double.STATION)
                       / "parts/du_gnb-demo_20mhz.1/part.json")["rows"][0]
        spark = next(row for row in matrix["cells"] if row["id"] == "f11-20-station-monolithic-mps-first-x4")
        with self.assertRaises(mb.MigError) as caught:
            mb.check_control(station, spark["control"])
        self.assertIn("never against another machine", str(caught.exception))


class Tree(unittest.TestCase):
    def test_the_gate_runs_the_driver_on_its_two_configurations_and_launches_nothing(self):
        gate = load(GATE)
        self.assertEqual((gate["index"], gate["selector"], gate["tickets"]), ("I-13", "mig_bridge", ["S8.1", "S8.2"]))
        self.assertEqual((gate["driver"]["script"], gate["driver"]["config"], gate["driver"]["check_config"],
                          gate["driver"]["output"], gate["driver"]["holds_host"]),
                         ("tests/integration/mig_bridge.py", "configs/integration/mig_bridge.json",
                          "configs/integration/mig_bridge_check.json", "mig_bridge", False))
        # It adds no native file and launches no worker, so it asks for no build, no built check and no deployment.
        self.assertEqual((gate["build"], gate["built"], gate["deployed"], gate["accepts"], gate["documents"]),
                         ([], False, False, "BUILD ACCEPTED", True))
        for path in gate["unit"]:
            self.assertTrue((ROOT / path).is_file(), path)
        suites = load(ROOT / "tests/suites.json")
        for path in ("tests/unit/test_mig_bridge.py", "tests/unit/test_mig_bridge_driver.py"):
            self.assertIn(path, gate["unit"])
            self.assertNotIn(path, suites["demonstration"])    # a module of the study is of the twin suite
        self.assertEqual((load(CONFIG)["mode"], load(CHECK_CONFIG)["mode"]), ("station", "check"))
        for target, wanted in (("accept-i13", "bash scripts/ws_gate.sh --step i13"),
                               ("check-i13", "bash scripts/ws_gate.sh --step i13 --check")):
            said = subprocess.run(["make", "-n", "-C", str(ROOT), target], capture_output=True, text=True, check=False)
            self.assertIn(wanted, said.stdout, said.stderr)

    def test_the_step_edits_no_accepted_launcher_and_grades_no_time(self):
        for path in ("scripts/run_m3.py", "tests/integration/mig_bridge.py", "src/ocudu_cuda_isac/episodes/mig_bridge.py",
                     "tests/unit/mig_bridge_double.py", "tests/unit/mig_bridge_inventories.json", mb.STUDY_FILE):
            self.assertTrue((ROOT / path).read_text(encoding="utf-8").isascii(), path)
        text = (ROOT / "scripts/run_m3.py").read_text()
        # The tool reads the state of MIG and changes none: no option of nvidia-smi that sets a mode or an instance.
        for word in ('"-mig"', '"-cgi"', '"-dgi"', '"-dci"', '"-cci"', "shell=True"):
            self.assertNotIn(word, text)
        self.assertIn('"graded": False', (ROOT / "src/ocudu_cuda_isac/episodes/mig_bridge.py").read_text())
        self.assertEqual((driver.INDEX, driver.SELECTOR, mb.MATRIX_FILE, mb.INVENTORY_FILE),
                         ("I-13", "mig_bridge", "station_matrix.json", "mig_inventory.json"))

    def test_the_records_of_the_tree_hold_the_cells_that_the_sessions_launch(self):
        study = mb.load_study(ROOT / mb.STUDY_FILE)
        cells = driver.workshop.load_cells(ROOT / tool.CELLS_FILE)
        # Every entry of the family has its planned cell on each receiver at each cell it is launched at.
        for receiver, item in study["receivers"].items():
            for cell in item["cells"]:
                for entry in mb.ENTRIES:
                    found = mb.planned_cell(cells, cell, receiver, entry, study["placement"])
                    self.assertEqual(found["family"], mb.FAMILY)
        rows = mb.framework_rows(study, cells, "the station")
        self.assertEqual([row["status"] for row in rows], ["blocked"] * len(study["framework"]["cells"]))
        by_id = {cell["id"]: cell for cell in cells}
        for name in study["framework"]["cells"]:
            self.assertIn("Target GPU SM 103 is not supported by this TensorRT release", by_id[name]["reason"])
            self.assertEqual(by_id[name]["run"]["axes"]["host"], mb.FRAMEWORK_AXIS)
        saved = double.load_saved()
        self.assertEqual(saved["inventories"], json.loads(json.dumps(double.saved_inventories())),
                         "the saved inventories are those that the double writes: python tests/unit/mig_bridge_double.py "
                         "write")


if __name__ == "__main__":
    unittest.main()
