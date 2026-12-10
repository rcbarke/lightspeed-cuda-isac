#!/usr/bin/env python3
"""Unit gate of the driver of workshop step I-05 (selector memory_paths).

No case is rehearsed on doubles here: the driver has a mode --plan, and this module runs it. What
is checked beside it is what the driver reads on its own: its two configurations with every rule,
the accepted driver of Sprint 4.1 it loads as it is, how it finds the sensor process of the study
in a build of the core, and how it says a run in the 80 lines that a summary of a gate holds.

    python tests/unit/test_memory_paths_driver.py -v
"""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402

DRIVER = ROOT / "tests/integration/memory_paths.py"
CONFIG = ROOT / "configs/integration/memory_paths.json"
CHECK_CONFIG = ROOT / "configs/integration/memory_paths_check.json"
ACCEPTED = ROOT / "tests/integration/mps_pacing.py"
ACCEPTED_CONFIG = ROOT / "configs/integration/mps_pacing.json"
GATE = ROOT / "experiments/infocom_ws/gates/i05.json"
OUTPUT = ROOT / "tests/unit/memory_paths_output.json"
# What a line of a summary keeps (scripts/ws_gate.sh), and how many lines a summary holds.
LINE_WIDTH, SUMMARY_LINES = 600, 80


def load_driver():
    spec = importlib.util.spec_from_file_location("memory_paths_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def results_names():
    return sorted(path.name for path in (ROOT / "results").iterdir()) if (ROOT / "results").is_dir() else []


class Plan(unittest.TestCase):
    """The driver resolves its configuration and its inputs, and launches nothing."""

    def plan(self, config):
        done = subprocess.run([sys.executable, str(DRIVER), "--config", str(config), "--plan"], capture_output=True,
                              text=True, timeout=300, check=False, cwd=ROOT)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return done.stdout

    def test_the_plan_resolves_and_nothing_is_launched_or_written(self):
        before = results_names()
        said = self.plan(CONFIG)
        self.assertIn("memory_paths: I-05 on the receiver staged_harness at the cell demo_20mhz: 12 cells of 5 entries, "
                      "11 pairs, 61 launches", said)
        self.assertIn("schedule: 8 validation pairs, one offered schedule, the pacing of Sprint 4.1", said)
        self.assertIn("a window of the slots [7, 8, 9]", said)
        # Every entry with the state of the daemon its cells start from and what it puts on the sensor's client.
        for entry, mode in gs.DAEMON_MODES.items():
            self.assertRegex(said, rf"  entry {entry}: daemon {mode}, ")
        self.assertIn('entry mps_priority: daemon default, {"receiver_priority": 0, "sensor_priority": 1}', said)
        self.assertIn('entry mps_thread_pct: daemon default, {"receiver_percent": 100, "sensor_percent": 50}', said)
        self.assertIn('entry mps_static_sm: daemon static, {"receiver": "unpartitioned", "sensor_share_percent": 50}', said)
        self.assertIn("entry mps_default: daemon default, nothing is set; 20 launches; overlap settings third-x1, "
                      "first-x1, third-x4, first-x4", said)
        # Each factor is varied alone, and every other entry is compared with mps_default under the same factors.
        self.assertIn("pair f7-20-mps_default-first-x1 against f7-20-mps_default-third-x1: factor.window_phase", said)
        self.assertIn("pair f7-20-mps_default-third-x4 against f7-20-mps_default-third-x1: factor.sensor_load", said)
        self.assertIn("pair f7-20-mps_default-first-x4 against f7-20-mps_default-first-x1: factor.sensor_load", said)
        for entry in gs.ENTRIES[1:]:
            self.assertIn(f"pair f7-20-{entry}-third-x1 against f7-20-mps_default-third-x1: gpu_sharing", said)
            self.assertIn(f"pair f7-20-{entry}-first-x4 against f7-20-mps_default-first-x4: gpu_sharing", said)
        self.assertEqual(len(re.findall(r"^  pair ", said, re.M)), 11)
        self.assertIn("registry: entries mps_default, mps_priority, mps_thread_pct, mps_static_sm, time_slicing; factors "
                      "window_phase, sensor_load; arms tap_off, capture_only, sensor_only, concurrent; receivers "
                      "staged_harness, du_gnb; labels window, load_only", said)
        for name in ("O3 adapter", "sensing core", "sensor"):
            self.assertRegex(said, rf"  {name}: ")
        self.assertRegex(said, r"memory_paths: the plan resolves; \d of 3 builds and runs of record are not on this host; "
                               r"nothing was launched or written")
        # Every input is named with its hash.
        for name in ("configs/integration/memory_paths.json", "experiments/infocom_ws/sharing/sharing.json",
                     "tests/integration/mps_pacing.py", "configs/integration/mps_pacing.json",
                     "configs/cells/demo_20mhz.json", "experiments/infocom_ws/cells.jsonl",
                     "experiments/infocom_ws/protocol.json", "scripts/run_sharing.py", "scripts/run_m1.py",
                     "src/ocudu_cuda_isac/episodes/gpu_sharing.py"):
            self.assertIn(f"  {name}: {hashlib.sha256((ROOT / name).read_bytes()).hexdigest()[:16]}", said)
        self.assertEqual(before, results_names())

    def test_the_quick_check_runs_a_part_of_the_cells_of_the_gate(self):
        said = self.plan(CHECK_CONFIG)
        self.assertIn("7 cells of 5 entries, 6 pairs, 36 launches", said)
        self.assertIn("schedule: 4 validation pairs", said)
        gate, check = json.loads(CONFIG.read_text()), json.loads(CHECK_CONFIG.read_text())
        for entry in gs.ENTRIES:
            self.assertTrue(all(item in gate["launch"][entry] for item in check["launch"][entry]), entry)
        # Beside the launch and its length the two configurations are one.
        different = sorted(key for key in gate if gate[key] != check[key])
        self.assertEqual(different, ["launch", "pacing_overrides"])
        self.assertEqual({key for key in gate["pacing_overrides"]
                          if gate["pacing_overrides"][key] != check["pacing_overrides"][key]}, {"episodes"})

    def test_a_run_names_a_new_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            for arguments, said in ((["--output-dir", temp], "already exists. Evidence is never overwritten."),
                                    ([], "name a new directory with --output-dir, or ask for --plan")):
                done = subprocess.run([sys.executable, str(DRIVER), "--config", str(CONFIG), *arguments],
                                      capture_output=True, text=True, timeout=300, check=False, cwd=ROOT)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn(said, done.stderr)


class Configuration(unittest.TestCase):
    """The configuration of the step and every rule of it."""

    @classmethod
    def setUpClass(cls):
        cls.driver = load_driver()
        cls.shipped = json.loads(CONFIG.read_text())

    def load(self, **changes):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            path.write_text(json.dumps(dict(self.shipped, **changes)))
            return self.driver.load_config(path)

    def launch(self, **entries):
        return dict(self.shipped["launch"], **entries)

    def test_the_shipped_configuration_runs_every_entry_against_mps_default_on_one_schedule(self):
        driver = self.driver
        config = driver.load_config(CONFIG)
        found = driver.resolve(config)
        self.assertEqual((config["receiver"], config["cell"], config["base_cell"]),
                         ("staged_harness", "demo_20mhz", "f7-20-mps_default"))
        self.assertEqual(tuple(found["launch"]), gs.ENTRIES)
        # mps_default varies each factor alone and both at once; every other entry runs the two cells it is paired on.
        base = [gs.setting_name(item) for item in found["launch"]["mps_default"]]
        self.assertEqual(base, ["third-x1", "first-x1", "third-x4", "first-x4"])
        for entry in gs.ENTRIES[1:]:
            self.assertEqual([gs.setting_name(item) for item in found["launch"][entry]], ["third-x1", "first-x4"])
        self.assertEqual(len(found["cells"]), 12)
        self.assertEqual({key for _, _, key in found["pairs"]}, set(gs.VARY))
        self.assertEqual(sum(key == "gpu_sharing" for _, _, key in found["pairs"]), 8)
        # Every cell is the planned cell of the family with its entry and the two factors, and nothing else of it.
        planned = found["base"]
        for cell in found["cells"]:
            self.assertEqual(cell["family"], "F7")
            self.assertEqual(set(cell["factors"]), set(gs.FACTORS))
            axes = dict(cell["run"]["axes"], gpu_sharing=planned["run"]["axes"]["gpu_sharing"])
            self.assertEqual(axes, planned["run"]["axes"])
        # One launch per arm: every cell has its own warm-up and its own four arms.
        per_entry, launches = driver.launches_of(found, config)
        self.assertEqual(per_entry, {"mps_default": 20, "mps_priority": 10, "mps_thread_pct": 10, "mps_static_sm": 10,
                                     "time_slicing": 10})
        self.assertEqual(launches, 61)   # and sense_host once, on the kept records of the base cell
        # obs_tail is given the size of a record of the second cell as well: I-11 launches these arms there.
        self.assertGreaterEqual(config["record_bytes"], 108404)

    def test_the_schedule_is_the_accepted_one_and_the_accepted_driver_checks_it(self):
        driver = self.driver
        found = driver.resolve(driver.load_config(CONFIG))
        accepted, pacing = json.loads(ACCEPTED_CONFIG.read_text()), found["pacing"]
        changed = sorted(key for key in accepted if accepted[key] != pacing.get(key))
        self.assertLessEqual(set(changed), set(driver.OVERRIDES))
        # The pacing, the rings, the estimate, the receiver and the CPU sets are those of Sprint 4.1.
        for key in ("pacing", "rings", "estimate", "receiver", "cpus", "mps", "adapter_build", "core_build"):
            self.assertEqual(pacing[key], accepted[key], key)
        self.assertEqual(pacing["episodes"], {"group": "validation", "pairs": 8})
        self.assertEqual((pacing["repetitions"], pacing["warmup"], pacing["time_slicing_control"]), (1, 0, False))
        # A launch of this step lasts seconds: it is given three minutes, so that a receiver that does not start
        # beside the daemon of an entry costs minutes and not a quarter of an hour.
        self.assertEqual(pacing["timeouts"], dict(accepted["timeouts"], run_s=180))
        # The other ring is read by obs_tail: the sensor of the study is the one CUDA consumer of an arm.
        self.assertEqual(pacing["sensor"]["o2_consumer"], "obs_tail")
        self.assertEqual({key: value for key, value in pacing["sensor"].items() if key != "o2_consumer"},
                         {key: value for key, value in accepted["sensor"].items() if key != "o2_consumer"})
        # A nested object is changed key by key, and the accepted configuration is left as it is.
        made = driver.merged({"a": {"b": 1, "c": 2}, "d": 3}, {"a": {"c": 5}, "d": 4})
        self.assertEqual(made, {"a": {"b": 1, "c": 5}, "d": 4})

    def test_every_rule_of_the_configuration_is_refused(self):
        expect = self.shipped["expect"]
        for changes, said in (
                ({"index": "I-04"}, "of I-05 for the selector memory_paths"),
                ({"selector": "mps_pacing"}, "of I-05 for the selector memory_paths"),
                ({"receiver": "du_gnb"}, "is launched by I-11 through the same launcher"),
                ({"launch": {entry: self.shipped["launch"][entry] for entry in reversed(gs.ENTRIES)}}, "in their order"),
                ({"launch": {entry: self.shipped["launch"][entry] for entry in gs.ENTRIES[:4]}}, "the five entries"),
                ({"launch": self.launch(mps_priority=[])}, "launch.mps_priority lists its overlap settings"),
                ({"launch": self.launch(time_slicing=[["first", 4], ["first", 4]])}, "each once"),
                ({"launch": self.launch(mps_static_sm=[["first"]])}, "pairs of a window phase and a load"),
                ({"pacing_overrides": {"pacing": {"slot_us": 250}}}, "pacing_overrides changes only"),
                ({"pacing_overrides": {"rings": {}}}, "are those of Sprint 4.1"),
                ({"warmup": -1}, "warmup is a count of launches"),
                ({"record_bytes": 1024}, "record_bytes is from 32768"),
                ({"expect": dict(expect, min_window_share=0)}, "a share up to 1"),
                ({"expect": dict(expect, parity_logit_tolerance=0.1)}, "at most 1e-3"),
                ({"expect": {"min_window_share": 0.9}}, "expect requires exactly")):
            with self.assertRaisesRegex(self.driver.ConfigError, said, msg=changes):
                self.load(**changes)
        for changes, said in (
                ({"cell": "ota_100mhz"}, "base_cell names the planned cell of the family F7 at ota_100mhz"),
                ({"cell": "absent"}, "the cell absent is not registered"),
                ({"base_cell": "f7-20-absent"}, "f7-20-absent is not it"),
                ({"launch": self.launch(mps_default=[["first", 4], ["third", 1]])}, "is the base of every pair"),
                # A cell of another entry is compared with mps_default under its own overlap setting.
                ({"launch": self.launch(mps_priority=[["second", 2]])},
                 "f7-20-mps_priority-second-x2 has no cell to be compared with: the launch holds no cell of mps_default"),
                # A cell of mps_default in which both factors changed needs the cell between it and the base.
                ({"launch": self.launch(mps_default=[["third", 1], ["first", 4]])},
                 "f7-20-mps_default-first-x4 has no cell to be compared with"),
                ({"launch": self.launch(mps_priority=[["fourth", 1]])}, "window_phase 'fourth' is none of first, second, "
                                                                        "third"),
                ({"launch": self.launch(mps_priority=[["third", 3]])}, "names the overlap setting third-x3, and the record"),
                ({"launch": self.launch(mps_priority=[["third", 0]])}, "is no count of submissions per window from 1 to 64"),
                ({"pacing_overrides": {"episodes": {"group": "validation", "pairs": 0}}}, "the accepted driver refuses"),
                ({"pacing_driver": "tests/integration/absent.py"}, "is not a file"),
                ({"pacing_config": "configs/integration/absent.json"}, "cannot read the accepted configuration"),
                ({"sharing": "experiments/infocom_ws/sharing/absent.json"}, "absent.json")):
            with self.assertRaisesRegex(self.driver.ConfigError, said, msg=changes):
                self.driver.resolve(self.load(**changes))

    def test_the_accepted_driver_is_loaded_as_it_is(self):
        before = hashlib.sha256(ACCEPTED.read_bytes()).hexdigest()
        module = self.driver.load_driver(ACCEPTED)
        for name in self.driver.ACCEPTED_NAMES:
            self.assertTrue(callable(getattr(module, name)), name)
        self.assertEqual(hashlib.sha256(ACCEPTED.read_bytes()).hexdigest(), before)
        with tempfile.TemporaryDirectory() as temp:
            other = Path(temp) / "other.py"
            other.write_text("def load_config(path):\n    return {}\n")
            with self.assertRaisesRegex(self.driver.ConfigError, "has no Setup: this step runs its cases as they are"):
                self.driver.load_driver(other)
        text = DRIVER.read_text()
        # Its cases check the builds and the runs of record and write the one schedule; its arms are not run.
        for name in ("driver.run_build(setup, grader)", "driver.run_control(setup, grader, s36_run, None, cusense, presence, "
                     "split)", "driver.run_schedule(setup, grader)", "driver.build_spec(study, arm, feed_archive)"):
            self.assertIn(name, text)
        self.assertNotIn("driver.run_arms", text)
        self.assertNotIn("driver.run_mps", text)   # the daemon of a cell is the launcher's, in the state of its entry


class StudyHost(unittest.TestCase):
    """The sensor process of the study is taken from a build of the core, beside sense_host, and from nowhere else."""

    @classmethod
    def setUpClass(cls):
        cls.driver = load_driver()
        # What the tool printed for --build and --study, copied from a run of it (tests/unit/memory_paths_output.json).
        cls.said = json.loads(OUTPUT.read_text())["tool"]

    def build(self, temp, build=None, study=None):
        """A build directory whose sense_overlap prints the two answers it is given."""
        where = Path(temp) / "sense-core"
        where.mkdir(exist_ok=True)
        answers = {"--build": json.dumps(build if build is not None else self.said["build"]),
                   "--study": json.dumps(study if study is not None else self.said["study"])}
        tool = where / gs.TOOL
        tool.write_text("#!/bin/sh\ncase \"$1\" in\n" + "".join(
            f"  {name}) cat <<'EOF'\n{text}\nEOF\n  ;;\n" for name, text in answers.items()) + "  *) exit 2 ;;\nesac\n")
        tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
        return {"build_dir": str(where), "sources_sha256": self.said["build"]["sources_sha256"]}

    def test_the_tool_of_the_build_names_the_sources_of_its_receipt_and_the_records_the_driver_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            core = self.build(temp)
            path, said = self.driver.study_host(core)
            self.assertEqual(path, Path(core["build_dir"]) / gs.TOOL)
            self.assertEqual((said["schema"], said["report"]), (gs.SUBMISSION_SCHEMA, gs.REPORT_SCHEMA))
            self.assertEqual(said["factors"], list(gs.FACTORS))
            self.assertEqual(said["labels"], [gs.LABEL_WINDOW, gs.LABEL_LOAD_ONLY])
            self.assertEqual(said["max_load"], gs.MAX_LOAD)
            self.assertEqual(tuple(said["phases"][:len(gs.PHASES)]), gs.PHASES)

    def test_a_tool_of_other_sources_or_of_other_records_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            core = self.build(temp, build=dict(self.said["build"], sources_sha256="0" * 64))
            with self.assertRaisesRegex(self.driver.ConfigError, "names the sources 0000000000000000, and the receipt"):
                self.driver.study_host(core)
            core = self.build(temp, study=dict(self.said["study"], schema="cusense-decision/v1"))
            with self.assertRaisesRegex(self.driver.ConfigError, "--study names other records than this driver reads"):
                self.driver.study_host(core)
            (Path(core["build_dir"]) / gs.TOOL).unlink()
            with self.assertRaisesRegex(self.driver.ConfigError, "holds no sense_overlap. Rebuild the core: make core-build"):
                self.driver.study_host(core)

    def test_the_arm_of_the_accepted_driver_is_launched_with_the_tool_and_the_setting_of_its_cell(self):
        driver, text = self.driver, DRIVER.read_text()
        # The specification is the accepted driver's, with the study host where it names sense_host.
        self.assertIn('study.tools = dict(setup.tools, sense_host=state["study_host"])', text)
        self.assertIn('process["command"] = words + ["--window-phase", item.setting["window_phase"], "--sensor-load",', text)
        self.assertIn("item.record = run_sharing.launch(spec, where, state[\"daemon\"], setup.host)", text)
        self.assertNotIn("run_m1.launch(", text)   # the launcher of Sprint 4.1 is driven by the launcher of the study
        # An option is replaced where a command names it and appended where it does not.
        self.assertEqual(driver.replace_option(["obs_tail", "--record-bytes", 65536, "--socket", "o3"], "--record-bytes",
                                               131072), ["obs_tail", "--record-bytes", "131072", "--socket", "o3"])
        self.assertEqual(driver.replace_option(["obs_tail", "--socket", "o3"], "--record-bytes", 131072),
                         ["obs_tail", "--socket", "o3", "--record-bytes", "131072"])
        # Every submission of every window has a line: the sensor is given room for the load of its cell.
        self.assertIn('room = (setup.windows + 64) * item.setting["sensor_load"] + 1024', text)
        # The decodes of the receiver are intervals from marks it already writes.
        output = type("Output", (), {"releases": [
            {"decodes": [{"backend": "cuda", "t_start_ns": 100, "t_callback_ns": 290},
                         {"backend": "cpu", "t_start_ns": 100, "t_callback_ns": 900}]},
            {"decodes": [{"backend": "cuda", "t_start_ns": None, "t_callback_ns": None}]}]})()
        self.assertEqual(driver.decode_intervals(output), [(100, 290)])


class Said(unittest.TestCase):
    """How a run is said: one line per check, and a summary of a gate that holds every cell."""

    @classmethod
    def setUpClass(cls):
        cls.driver = load_driver()
        cls.shipped = json.loads(CONFIG.read_text())

    def distribution(self, value, samples):
        return gs.distribution([value * (1 + number / (10.0 * samples)) for number in range(samples)])

    def row(self, entry="mps_thread_pct", phase="second", load=8, value=54321.9, count=9999, overlapping=None):
        """A row of the matrix. By default with numbers longer than a run of this step gives: 50 ms and 9999 windows."""
        overlapping = count if overlapping is None else overlapping
        counts = {"windows": count, "submissions": count * load, "repeats_cut": count, "gap": count, "stale_skipped": count,
                  "label_window": 0, "label_load_only": count * load}
        times = {name: self.distribution(value, 64) for name in ("cusense_boundary", "submission", "on_device",
                                                                 "window_busy")}
        radio = {"service": self.distribution(value, 64)}
        return {"id": f"f7-20-{entry}-{phase}-x{load}", "entry": entry,
                "overlap": {"submissions": count * load, "overlapping": overlapping, "fraction": overlapping / (count * load),
                            "decodes": count, "decodes_met": min(count, overlapping),
                            "shared_us": self.distribution(value, overlapping), "contention_cell": overlapping > 0},
                "radio": {"tap_off": radio, "capture_only": radio, "concurrent": radio},
                "sensor": {"beside_receiver": {"counts": counts, "times": times}, "alone": {"counts": counts, "times": times},
                           "ring": {"published": count, "dropped": count}, "windows_expected": count}}

    def test_the_grade_names_its_cases_and_folds_the_checks_of_an_accepted_case_into_one_line(self):
        driver = self.driver
        self.assertEqual(driver.FIXED_CASES + tuple(self.shipped["launch"]) + driver.CLOSING_CASES,
                         ("build", "control", "cells", "schedule", "mps_default", "mps_priority", "mps_thread_pct",
                          "mps_static_sm", "time_slicing", "parity", "restore", "record"))
        grader = driver.Grade()
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            grader.check("cells", "pairs", True, "detail")
            grader.note("cells", "recorded, not graded")
            with grader.accepted("control", "the control case of Sprint 4.1"):
                grader.check("control", "artifact", True, "bound")
                grader.note("control", "a note of the accepted case")
                grader.check("control", "episodes", False, "an entry is held out")
                grader.check("control", "transmit grids", True, "whole")
        self.assertEqual(printed.getvalue().splitlines(), [
            "PASS  I-05 cells pairs: detail",
            "NOTE  I-05 cells recorded, not graded",
            "FAIL  I-05 control episodes: an entry is held out",
            "PASS  I-05 control accepted case: 2 of 3 checks of the control case of Sprint 4.1 passed, artifact, transmit "
            "grids: each is in grade.json with its detail, and its notes beside them"])
        # A folded check is a check of the grade like any other, and a check that fails is never folded.
        self.assertEqual([(item["case"], item["check"], item["passed"]) for item in grader.results],
                         [("cells", "pairs", True), ("control", "artifact", True), ("control", "episodes", False),
                          ("control", "transmit grids", True)])
        self.assertEqual(grader.notes, [{"case": "control", "note": "a note of the accepted case"}])
        self.assertEqual(grader.lines, printed.getvalue().splitlines())

    def test_a_line_of_the_grade_is_one_line_of_printable_text_whatever_a_tool_printed(self):
        driver = self.driver
        # The reason of the blocked cells of the gate of I-05, as sharing_matrix.json of the run
        # i05-spark-ecf8-20261210T194045Z holds it, cut behind the first words of the usage text: a NUL byte and
        # line breaks, in what nvidia-cuda-mps-control printed. Written into the grade as it came, it made
        # grade.txt a binary file to grep, and the gate showed none of the lines of the driver.
        reason = ("nvidia-cuda-mps-control -d -S started no daemon that answers within 10 s: Unrecognized option \x00\nCUDA "
                  "MPS Control for Linux/Unix/QNX.\nCopyright (C) 2003 - 2025 NVIDIA Corporation.\n\n  This program allows "
                  "multiple CUDA processes to share a single GPU context.")
        grader = driver.Grade()
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            grader.check("mps_static_sm", "blocked", True, f"BLOCKED CELL: f7-20-mps_static_sm-third-x1. Reason: {reason}")
            grader.note("mps_static_sm", "a note\twith a tab\nand a second line")
            grader.check("time_slicing", "cell third-x1", True, "beside the receiver 128 of 128 windows")
        lines = printed.getvalue().split("\n")[:-1]
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[0], "PASS  I-05 mps_static_sm blocked: BLOCKED CELL: f7-20-mps_static_sm-third-x1. Reason: "
                                   "nvidia-cuda-mps-control -d -S started no daemon that answers within 10 s: Unrecognized "
                                   "option \\x00 | CUDA MPS Control for Linux/Unix/QNX. | Copyright (C) 2003 - 2025 NVIDIA "
                                   "Corporation. | This program allows multiple CUDA processes to share a single GPU context.")
        self.assertEqual(lines[1], "NOTE  I-05 mps_static_sm a note with a tab | and a second line")
        # The kind of a line and the two spaces behind it are what a gate matches, and they stay.
        self.assertTrue(all(re.match(r"(PASS|FAIL|NOTE)  I-05 ", line) for line in lines), lines)
        self.assertTrue(all(line.isascii() and line.isprintable() for line in lines))
        self.assertEqual(grader.lines, lines)
        # The record of the grade holds the same text: grade.json has no byte that is not text either.
        self.assertTrue(all(item["detail"].isprintable() for item in grader.results))
        # grep reads what the driver writes as text: it shows as many lines as it counts.
        if shutil.which("grep"):
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "grade.txt"
                path.write_text("\n".join(grader.lines + ["memory_paths: 12 of 12 cases passed"]) + "\n", encoding="ascii")
                shown = subprocess.run(["grep", "-E", "^(PASS|FAIL|NOTE)  ", str(path)], capture_output=True, text=True)
                self.assertEqual(shown.stdout.splitlines(), lines, shown.stderr)

    def test_a_cell_is_one_line_that_a_summary_keeps_whole(self):
        driver = self.driver
        for row in (self.row(), self.row(overlapping=0)):
            line = f"PASS  I-05 {row['entry']} cell second-x8: " + driver.cell_said(row)
            self.assertLessEqual(len(line), LINE_WIDTH, line)
            self.assertTrue(line.isascii())
        said = driver.cell_said(self.row(count=28, load=4, value=187.4, overlapping=37))
        self.assertIn("beside the receiver 28 of 28 windows in 112 submissions", said)
        self.assertIn("labels: 0 window, 112 load_only", said)
        self.assertIn("Overlap, measured: 37 of 112 submissions meet a decode (0.330), 28 of 28 decodes met, shared ", said)
        self.assertIn(": a contention cell. Recorded, not graded, us median/p99/max: sensor latency ", said)
        # A cell is called a contention cell only where its measured overlap is not zero.
        said = driver.cell_said(self.row(count=28, load=1, value=187.4, overlapping=0))
        self.assertIn("0 of 28 submissions meet a decode (0.000), 0 of 28 decodes met: no contention cell, it compares "
                      "nothing about contention", said)
        self.assertNotIn("a contention cell.", said)
        # A distribution is said with its sample count, and an empty one as such.
        self.assertEqual(driver.brief(gs.distribution([30.0, 31.5, 250.0, 1999.6])), "31.5/2000/2000 n 4")
        self.assertEqual(driver.brief(gs.distribution([])), "none n 0")

    def test_a_run_of_the_gate_fits_the_summary_with_what_the_gate_says_itself(self):
        driver = self.driver
        found = driver.resolve(driver.load_config(CONFIG))
        text = DRIVER.read_text()
        # One line per fixed case, with the study sensor beside the build; two per entry and one per cell; three to close.
        for name in ('grader.accepted("build"', 'grader.accepted("control"', 'grader.accepted("schedule"',
                     'grader.check("build", "study sensor"', 'grader.check("cells", "pairs"',
                     'grader.check(entry, "setting"', 'grader.check(entry, "arms"',
                     "grader.check(entry, f\"cell {cell['name']}\"", 'grader.check(name, "same score"',
                     'grader.check("restore", "default state"', 'grader.check("record", gs.MATRIX_FILE'):
            self.assertEqual(text.count(name), 1, name)
        self.assertEqual(text.count('grader.check(entry, "blocked"'), 1)   # in place of the lines of its cells
        lines = 5 + 2 * len(found["launch"]) + len(found["cells"]) + 3
        self.assertEqual(lines, 30)
        # The gate says about as much itself: the guard, the unit modules, the build and the deployment.
        self.assertLessEqual(lines, SUMMARY_LINES // 2)
        self.assertNotIn("grader.note(entry, f\"recorded", text)   # what is recorded of a cell is in the line of the cell

    def test_what_was_read_back_is_said_once(self):
        record = {"daemon": {"cell_steps": [{"step": "default_percent", "expect": 100.0, "value": 100.0},
                                            {"step": "default_priority", "expect": None, "value": 0}],
                             "steps": [{"step": "default_percent", "expect": 100.0, "value": 100.0},
                                       {"step": "sensor_priority_set", "expect": None, "value": None},
                                       {"step": "sensor_priority", "expect": 1, "value": 1}]}}
        self.assertEqual(self.driver.readback_said(record), "default_percent 100.0; sensor_priority 1")
        self.assertEqual(self.driver.readback_said({"daemon": {"cell_steps": [], "steps": []}}),
                         "nothing was set and nothing is expected")

    def test_a_receiver_that_does_not_run_without_a_partition_blocks_the_entry_and_fails_no_check(self):
        driver = self.driver
        record = gs.load_sharing(ROOT / self.shipped["sharing"])
        static = {key: value for key, value in record["entries"]["mps_static_sm"].items() if key != "what"}
        self.assertEqual(static["receiver"], "unpartitioned")   # the setting is on the sensor's client alone

        def launch(status="launched", problems=()):
            with tempfile.TemporaryDirectory() as temp:
                item = driver.Launch("mps_static_sm", "tap_off", None, "mps_static_sm-first-x4-warmup-0", Path(temp),
                                     "mps_static_sm/first-x4/warmup-0")
                (Path(temp) / "producer.log").write_text("CUDA error: all CUDA-capable devices are busy or unavailable\n")
                item.problems += list(problems)
                item.record = {"status": status, "launch": {"processes": [
                    {"role": "producer", "kind": "pilot_ls", "status": 1 if problems else 0, "log": "producer.log"}]}}
                return driver.receiver_without_partition("static", static, item), item
        said, _ = launch(problems=["the producer process ended with status 1 (mps_static_sm/first-x4/warmup-0/"
                                   "producer.log)"])
        self.assertIn("the receiver names no partition, because an entry is set on the sensor's client and never on the "
                      "receiver", said)
        self.assertIn("the first launch of the cell did not run clean: the producer process ended with status 1", said)
        self.assertIn("| mps_static_sm/first-x4/warmup-0/producer.log: CUDA error: all CUDA-capable devices are busy or "
                      "unavailable", said)
        # A first launch that ran clean blocks nothing, and neither does one that was not started.
        self.assertIsNone(launch()[0])
        self.assertIsNone(launch(status="blocked", problems=["x"])[0])
        # Only the entry whose receiver has no partition beside a static daemon is read so.
        _, bad = launch(problems=["the producer process ended with status 1"])
        self.assertIsNone(driver.receiver_without_partition("default", {}, bad))
        self.assertIsNone(driver.receiver_without_partition("static", dict(static, receiver="complement"), bad))
        # The first launch of a cell is read so, before another one is started, and the cells behind it are blocked.
        text = DRIVER.read_text()
        self.assertEqual(text.count("refusal = receiver_without_partition(daemon.mode, parameters, first)"), 1)
        self.assertIn("block(refusal, settings[position:], [first])", text)

    def test_every_cell_starts_from_its_own_state_of_the_daemon_and_runs_its_own_arms(self):
        text = DRIVER.read_text()
        entry = text[text.index("def run_entry("):text.index("def run_reference(")]
        places = [entry.index(mark) for mark in (
            "for position, setting in enumerate(settings):", "refusal = daemon.open_cell(entry, parameters)",
            'first = run("tap_off", "warmup-0" if config["warmup"] else "tap_off")', 'capture = run("capture_only", '
            '"capture_only")', 'alone = run("sensor_only", "sensor_only", capture.directory / "tail-o3")',
            'beside = run("concurrent", "concurrent")')]
        self.assertEqual(places, sorted(places))
        self.assertEqual(entry.count("daemon.open_cell("), 1)
        # A cell that is blocked blocks the cells of its entry behind it, and the sweep goes on with the next entry.
        self.assertEqual(entry.count("settings[position:]"), 3)
        self.assertEqual(entry.count("break"), 3)
        # The state of the daemon is kept per cell, and a launch names its place under the run.
        self.assertIn('state["daemon_states"][cell["id"]] = ', entry)
        self.assertIn('f"{entry}/{name}/{label}"', entry)

    def test_the_record_and_the_closing_cases_are_written_whatever_happened(self):
        text = DRIVER.read_text()
        # The default state is restored and read back in a finally: a deployment of the demonstration follows the sweep.
        closing = text[text.index("    finally:\n        # Whatever happened, the daemon is left in the default state"):]
        self.assertIn("made = daemon.restore_default()", closing)
        self.assertLess(closing.index('measured["restore"] = guarded("restore", restore)'),
                        closing.index("write_json(out / gs.MATRIX_FILE, matrix)"))
        for key in ('"cells": rows', '"blocked_cells"', '"contention_cells"', '"parity"', '"restore"', '"daemon_states"',
                    '"contention_rule"', '"graded": False'):
            self.assertIn(key, closing)
        # The base of every pair cannot be a blocked cell, and a blocked entry is one line with its reason.
        self.assertIn('grader.check(entry, "blocked", not base,', text)
        self.assertIn('f"BLOCKED CELL: {\', \'.join(cells[gs.setting_name(setting)][\'id\'] for setting in behind)}: the "', text)
        self.assertIn("is no run on this host and no default stands in its place", text)
        # A line with the label load_only reaches no detection count, and the driver checks that it is refused.
        self.assertIn("gs.detection_count(beside.sensor.lines)", text)
        self.assertIn('if refused != (counts["label_load_only"] > 0):', text)

    def test_the_gate_runs_this_driver_with_both_configurations(self):
        gate = json.loads(GATE.read_text())
        self.assertEqual(gate["driver"]["script"], "tests/integration/memory_paths.py")
        self.assertEqual(gate["driver"]["config"], "configs/integration/memory_paths.json")
        self.assertEqual(gate["driver"]["check_config"], "configs/integration/memory_paths_check.json")
        self.assertIn("tests/unit/test_memory_paths_driver.py", gate["unit"])


if __name__ == "__main__":
    unittest.main()
