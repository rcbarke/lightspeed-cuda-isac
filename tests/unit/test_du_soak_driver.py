#!/usr/bin/env python3
"""Unit gate of the driver of workshop step I-04 (selector du_soak).

No case is rehearsed on doubles here: the driver has a mode --plan, and this module runs it. What
is checked beside it is what the driver reads on its own: its configuration with every rule, the
accepted driver of Sprint 5.1 it loads as it is, and how it finds the sensor of the arm concurrent.

    python tests/unit/test_du_soak_driver.py -v
"""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import du_sensing as ds  # noqa: E402

DRIVER = ROOT / "tests/integration/du_soak.py"
CONFIG = ROOT / "configs/integration/du_soak.json"
ACCEPTED = ROOT / "tests/integration/du_grants.py"


def load_driver():
    spec = importlib.util.spec_from_file_location("du_soak_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Plan(unittest.TestCase):
    """The driver resolves its configuration and its inputs, and launches nothing."""

    def test_the_plan_resolves_and_nothing_is_launched_or_written(self):
        before = sorted(path.name for path in (ROOT / "results").iterdir()) if (ROOT / "results").is_dir() else []
        done = subprocess.run([sys.executable, str(DRIVER), "--config", str(CONFIG), "--plan"], capture_output=True,
                              text=True, timeout=300, check=False, cwd=ROOT)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        said = done.stdout
        self.assertIn("du_soak: I-04 at the cell demo_20mhz, allocation wide: blocks 10 to 41 of 51, a record at "
                      "subcarrier 120 with 384 of 612 subcarriers of the frame", said)
        for arm in ds.ARMS:
            self.assertIn(f"  arm {arm}: 3000 declared grants, tap none", said)
        self.assertIn("ring of 8 credits read by obs_tail, label load_only", said)
        self.assertIn("ring of 8 credits read by sense_host, label load_only", said)
        self.assertIn("split monolithic, binary du_gnb", said)
        for name in ("DU build", "O3 adapter", "sensing core", "sensor"):
            self.assertRegex(said, rf"  {name}: ")
        self.assertRegex(said, r"du_soak: the plan resolves; \d of 4 builds and runs of record are not on this host; "
                               r"nothing was launched or written")
        # Every input is named with its hash.
        for name in ("configs/integration/du_soak.json", "tests/integration/du_grants.py",
                     "configs/integration/du_grants.json", "experiments/splits/gnb_monolithic.json",
                     "configs/cells/demo_20mhz.json", "scripts/run_du.py"):
            self.assertIn(f"  {name}: {hashlib.sha256((ROOT / name).read_bytes()).hexdigest()[:16]}", said)
        after = sorted(path.name for path in (ROOT / "results").iterdir()) if (ROOT / "results").is_dir() else []
        self.assertEqual(before, after)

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

    def test_the_shipped_configuration_is_the_smallest_that_closes_the_step(self):
        config = self.driver.load_config(CONFIG)
        self.assertEqual((config["cell"], config["allocation"]), ("demo_20mhz", "wide"))
        self.assertEqual(config["arms"], ["tap_off", "capture_only", "concurrent"])
        # One launch per arm, on the declared grant set of the accepted configuration.
        found = self.driver.resolve(config)
        self.assertEqual(found["grants_config"]["selector"], "du_grants")
        self.assertEqual(found["profile"]["split"], "monolithic")
        self.assertLessEqual(config["stop_after_grants"], found["grants_config"]["limits"]["max_grants"])
        # The ring holds a window in place, one uplink burst and one record more.
        self.assertEqual(config["ring"]["credits"], 8)
        self.assertEqual(config["window"], {"period_slots": 10, "slots": [7, 8, 9]})
        # obs_tail is given the size of a record of the second cell as well: I-11 launches these arms there.
        self.assertGreaterEqual(config["sensor"]["record_bytes"], 108404)

    def test_every_rule_of_the_configuration_is_refused(self):
        for changes, said in (
                ({"arms": ["capture_only", "tap_off", "concurrent"]}, "tap_off first"),
                ({"arms": ["tap_off", "capture_only"]}, "tap_off first"),
                ({"stop_after_grants": 0}, "positive integer"),
                ({"ring": dict(self.shipped["ring"], credits=6)}, "power of two"),
                ({"window": {"period_slots": 10, "slots": [9, 8]}}, "rising slots"),
                ({"sensor": dict(self.shipped["sensor"], record_bytes=1024)}, "record_bytes from 32768"),
                ({"sensor": dict(self.shipped["sensor"], budget_us=[0])}, "four budgets"),
                ({"mps": {"pipe_dir": "a"}}, "mps requires exactly"),
                ({"timeouts": {"run_s": 1}}, "timeouts requires exactly"),
                ({"expect": {"min_admitted": 0, "min_complete_windows": 1}}, "positive integers"),
                ({"index": "I-05"}, "of I-04"),
                ({"selector": "du_grants"}, "of I-04")):
            with self.assertRaisesRegex(self.driver.ConfigError, said, msg=changes):
                self.load(**changes)
        for changes, said in (({"cell": "ota_100mhz"}, "this step runs at ota_100mhz"),
                              ({"allocation": "full"}, "declares no allocation full"),
                              ({"stop_after_grants": 100000}, "beyond the 8192 grants"),
                              ({"window": {"period_slots": 7, "slots": [1]}}, "divides the frame"),
                              ({"window": {"period_slots": 10, "slots": [3]}}, "uplink slots"),
                              ({"grants_driver": "tests/integration/absent.py"}, "is not a file")):
            with self.assertRaisesRegex(self.driver.ConfigError, said, msg=changes):
                self.driver.resolve(self.load(**changes))

    def test_the_accepted_driver_is_loaded_as_it_is(self):
        before = hashlib.sha256(ACCEPTED.read_bytes()).hexdigest()
        module = self.driver.load_driver(ACCEPTED)
        for name in ("run_build", "run_grant_set", "run_stimulus", "class_table", "launch_seconds", "launch_record"):
            self.assertTrue(callable(getattr(module, name)), name)
        self.assertEqual(hashlib.sha256(ACCEPTED.read_bytes()).hexdigest(), before)
        text = DRIVER.read_text()
        self.assertIn('dict(grants_config["tap"], mode="none")', text)   # the audited tap is off in every arm
        # A launch is given the time the accepted driver gives it, and no more than the configuration allows.
        seconds = module.launch_seconds(module.load_config(ROOT / self.shipped["grants_config"]),
                                        {"stop_after_grants": self.shipped["stop_after_grants"]})
        self.assertLessEqual(seconds, self.shipped["timeouts"]["run_s"])

    def test_the_sensor_is_the_engine_of_an_accepted_run_and_the_artifact_it_was_built_from(self):
        driver = self.driver
        with tempfile.TemporaryDirectory() as temp:
            s35, s36 = Path(temp) / "s35-a" / "cusense_frontend", Path(temp) / "s36-a" / "sense_core"
            (s35 / "artifact").mkdir(parents=True)
            (s36 / "engine" / "engine").mkdir(parents=True)
            (s35 / "grade.json").write_text("{}")
            (s35 / "recover.json").write_text(json.dumps({"freeze": "freeze.json", "artifact": "artifact"}))
            (s35 / "freeze.json").write_text(json.dumps({"artifact": {"sha256": "a" * 64}}))
            (s36 / "grade.json").write_text("{}")
            (s36 / "manifest.json").write_text(json.dumps({"s35_run": str(s35.parent)}))
            (s36 / "engine" / "engine" / "engine.json").write_text(json.dumps({"sha256": "e" * 64,
                                                                              "artifact_sha256": "a" * 64}))
            config = dict(self.shipped, sensor=dict(self.shipped["sensor"], s36_run=str(s36.parent)))
            made = driver.resolve_sensor(config)
            self.assertEqual((made["artifact_sha256"], made["engine_sha256"]), ("a" * 64, "e" * 64))
            self.assertEqual(made["artifact_dir"], s35 / "artifact")
            self.assertEqual(made["engine_dir"], s36 / "engine" / "engine")
            # An engine of another artifact is refused.
            (s36 / "engine" / "engine" / "engine.json").write_text(json.dumps({"sha256": "e" * 64,
                                                                              "artifact_sha256": "b" * 64}))
            with self.assertRaisesRegex(driver.ConfigError, "names the artifact"):
                driver.resolve_sensor(config)
            with self.assertRaisesRegex(driver.ConfigError, "does not lead to its engine"):
                driver.resolve_sensor(dict(config, sensor=dict(config["sensor"], s36_run=str(s35.parent))))
            with self.assertRaisesRegex(driver.ConfigError, "no accepted Sprint 3.6 run"):
                driver.resolve_sensor(dict(config, sensor=dict(config["sensor"], s36_run=str(Path(temp) / "absent"))))

    def test_the_grade_names_its_cases_and_the_record_its_label(self):
        driver, text = self.driver, DRIVER.read_text()
        self.assertEqual(driver.FIXED_CASES + tuple(self.shipped["arms"]) + driver.CLOSING_CASES,
                         ("build", "grant_set", "stimulus", "sensor", "tap_off", "capture_only", "concurrent", "payloads",
                          "record"))
        grader = driver.Grade()
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            grader.check("tap_off", "launch", True, "detail")
            grader.note("tap_off", "recorded, not graded")
        self.assertEqual(printed.getvalue().splitlines(), ["PASS  I-04 tap_off launch: detail",
                                                           "NOTE  I-04 tap_off recorded, not graded"])
        self.assertIn('"label": ds.LABEL_LOAD_ONLY, "graded": False', text)
        self.assertIn("ds.detection_count(lines)", text)
        self.assertIn('"first_launch_on_this_host"', text)   # the first count of scheduler_attach above zero


if __name__ == "__main__":
    unittest.main()
