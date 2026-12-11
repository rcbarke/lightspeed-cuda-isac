#!/usr/bin/env python3
"""Implementation index I-08 unit gate, the job and the driver (selector srs_sdk_baseline):
python tests/unit/test_srs_baseline_driver.py -v

The job of the step and its driver in both modes, behind the doubles of
tests/unit/srs_baseline_double.py: a stand-in of the kept job of I-07 on small SRS sets, a
stand-in of the pin with its export and its environment, and a launcher that writes what the
programs of isac-sdk write. The quick check runs the quick job and writes its cost; the job
starts with that cost; the gate reads what the job left. Then the faults of a host, each of
which fails its own check or stops the job with its reason: an occasion of the kept job that is
not what that job wrote, a file of the environment changed after the proof, a test of the SDK
that fails, a record of at_point that was edited, a decision that is not that of the results,
a chain fitted before the freeze, and a skipped interval. Beside them the plan mode on the
configurations of the tree, which launches nothing and leaves the tree as it found it, and the
gate file of the step. No SDK, no simulator and no GPU: what the SDK itself does is the business
of tests/unit/test_srs_baseline_sdk.py.

Since implementation index I-08.5 the driver of this step closes that half step as well, so
both of its modes run the interval sweep behind the doubles of tests/unit/srs_sweep_double.py:
here on entries of 4, 8 and 16 occasions of a member of 16, of which the first two are refused
as the pinned SDK refuses them and the third is the interval of this step, read and not run
again. The cases of the half step itself are those of tests/unit/test_srs_sweep_driver.py.
"""

import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

try:
    import numpy as np
    import torch  # noqa: F401 - the trainer that Sprint 3.4 accepted fits the head of this project's chain with it
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "integration"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
import run_srs_baseline as tool  # noqa: E402
import run_srs_sweep as sweep  # noqa: E402
import srs_sdk_baseline as driver  # noqa: E402

if np is not None:
    import srs_baseline_double as double  # noqa: E402
    import srs_sweep_double as sweep_double  # noqa: E402

GATE = ROOT / "experiments/infocom_ws/gates/i08.json"
CONFIG = ROOT / "configs/integration/srs_sdk_baseline.json"
CHECK_CONFIG = ROOT / "configs/integration/srs_sdk_baseline_check.json"
NEW_FILES = (
    "baselines/aerial_isac_sdk/README.md", "baselines/aerial_isac_sdk/to_trace.py", "baselines/aerial_isac_sdk/vectors.py",
    "scripts/run_srs_baseline.py", "src/ocudu_cuda_isac/evaluation/srs_baseline.py",
    "src/ocudu_cuda_isac/episodes/srs_baseline.py", "tests/integration/srs_sdk_baseline.py",
    "tests/unit/srs_baseline_double.py", "tests/unit/test_srs_baseline.py", "tests/unit/test_srs_baseline_sdk.py",
    "tests/unit/test_srs_baseline_driver.py", "experiments/infocom_ws/baseline/baseline.json",
    "experiments/infocom_ws/gates/i08.json", "configs/integration/srs_sdk_baseline.json",
    "configs/integration/srs_sdk_baseline_check.json", "docs/interfaces/SRS_BASELINE.md")


def run_driver(arguments):
    """The driver in this process: (status, what it printed)."""
    said = io.StringIO()
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        try:
            status = driver.main([str(word) for word in arguments])
        except SystemExit as stop:
            status = stop.code
    return status, said.getvalue()


def lines_of(out):
    return (Path(out) / "grade.txt").read_text(encoding="ascii").splitlines()


def refused(action):
    try:
        action()
    except tool.JobError as error:
        return str(error)
    return None


class TreeTests(unittest.TestCase):
    @unittest.skipIf(np is None, "the plan of the step forms the windows of the chain, with NumPy")
    def test_the_plan_mode_resolves_both_configurations_of_the_tree_and_launches_nothing(self):
        # The job directory of the tree is the owner's once the job has run: the case holds that --plan leaves
        # it as it found it, present or absent, and not that it is absent (rule 24 of the testing page).
        job = tool.default_job(tool.resolve()[0])

        def state():
            if not job.exists():
                return None
            return sorted((str(item.relative_to(job)), item.stat().st_mtime_ns, item.stat().st_size)
                          for item in [job, *job.rglob("*")] if item.is_dir() or item.is_file())

        before = state()
        for path, mode in ((CHECK_CONFIG, "probe"), (CONFIG, "baseline")):
            status, said = run_driver(["--config", path, "--plan"])
            self.assertEqual(status, 0, said)
            self.assertIn(f"the plan resolves in the mode {mode}", said)
            self.assertIn("nothing was launched or written", said)
            self.assertIn("6 planned cells of F4 name I-08: f4-100-project, f4-100-sdk-as_shipped, f4-100-sdk-at_point, "
                          "f4-20-project, f4-20-sdk-as_shipped, f4-20-sdk-at_point", said)
        self.assertEqual(state(), before)

    @unittest.skipIf(np is None, "the plan of the step forms the windows of the chain, with NumPy")
    def test_the_plan_does_not_depend_on_what_this_host_holds(self):
        plan, study, _ = tool.resolve()
        again, _, _ = tool.resolve()
        self.assertEqual(plan["sha256"], again["sha256"])
        self.assertEqual(plan["sha256"], sb.sha256_of({key: value for key, value in plan.items() if key != "sha256"}))
        self.assertEqual((plan["mode"], plan["take"], plan["sizes"]), ("job", None, None))
        self.assertEqual(plan["sdk"]["commit"], json.loads(CONFIG.read_text(encoding="ascii"))["expect"]["sdk_commit"])
        self.assertEqual({name: (item["interval"]["occasions"], item["search_region"]["delay_bins"])
                          for name, item in plan["cells"].items()}, {"demo_20mhz": (32, 4), "ota_100mhz": (32, 20)})
        self.assertEqual(tool.default_job(plan).name, f"i08-baseline-{plan['sha256'][:16]}")
        probe, _, _ = tool.resolve(probe=True)
        self.assertEqual((probe["mode"], probe["take"], probe["sizes"]), ("probe", study["probe"]["entries"],
                                                                         study["probe"]["sizes"]))
        self.assertEqual(tool.binding_of(plan), tool.binding_of(probe))
        self.assertNotEqual(plan["sha256"], probe["sha256"])

    def test_a_configuration_of_another_step_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            config = json.loads(CONFIG.read_text(encoding="ascii"))
            config["index"] = "I-07"
            path = Path(temp) / "config.json"
            path.write_text(json.dumps(config), encoding="ascii")
            status, said = run_driver(["--config", path, "--plan"])
        self.assertEqual(status, 2)
        self.assertIn("is no integration-config/srs_sdk_baseline/v1 object", said)

    def test_the_gate_file_names_files_of_this_tree_builds_nothing_native_and_holds_the_host(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["schema"], gate["index"], gate["selector"], gate["tickets"]),
                         ("ws-gate/v1", "I-08", "srs_sdk_baseline", ["S6.15", "S6.7"]))
        for module in gate["unit"]:
            self.assertTrue((ROOT / module).is_file(), module)
        self.assertEqual((gate["build"], gate["built"], gate["deployed"], gate["documents"], gate["accepts"]),
                         ([], False, False, True, "BUILD ACCEPTED"))
        made = gate["driver"]
        self.assertEqual((made["script"], made["config"], made["check_config"], made["output"], made["holds_host"]),
                         ("tests/integration/srs_sdk_baseline.py", "configs/integration/srs_sdk_baseline.json",
                          "configs/integration/srs_sdk_baseline_check.json", "srs_sdk_baseline", True))
        self.assertNotIn("demonstration suite", gate["closes"])

    def test_every_file_of_the_step_is_ascii_and_names_no_coauthor(self):
        for name in NEW_FILES:
            data = (ROOT / name).read_bytes()
            self.assertTrue(data.isascii(), name)
            self.assertNotIn(b"Co-authored" + b"-by", data, name)

    def test_the_step_edits_no_shared_tool_and_no_file_of_the_demonstration_registry(self):
        baseline = json.loads((ROOT / "experiments/demo/baseline.json").read_text(encoding="ascii"))
        self.assertFalse(set(NEW_FILES) & set(baseline["shared"]))
        self.assertFalse(set(NEW_FILES) & set(baseline["frozen"]))
        self.assertFalse(set(NEW_FILES) & set(baseline["native"]["files"]))
        suites = json.loads((ROOT / "tests/suites.json").read_text(encoding="ascii"))
        self.assertNotIn("test_srs_baseline", json.dumps(suites))
        self.assertIn("/isac-sdk/", (ROOT / ".gitignore").read_text(encoding="ascii").splitlines())

    def test_the_lock_still_says_that_the_sdk_is_never_installed_in_isac(self):
        lock = json.loads((ROOT / "ext/lock.json").read_text(encoding="ascii"))
        entry = next(item for item in lock["references"] if item["name"] == sb.SDK_NAME)
        study = json.loads((ROOT / tool.STUDY).read_text(encoding="ascii"))
        self.assertNotEqual(study["sdk"]["environment"], "isac")
        self.assertEqual(entry["path"], "ext/aerial-isac-sdk")
        text = (ROOT / "scripts/run_srs_baseline.py").read_text(encoding="ascii")
        self.assertNotIn('"isac" /', text)


@unittest.skipIf(np is None, "the job needs NumPy and the trainer of Sprint 3.4")
class JobTests(unittest.TestCase):
    """Both modes of the driver and the job between them, behind the doubles."""

    @classmethod
    def setUpClass(cls):
        cls.kept = double.kept_job()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.restore = sweep_double.install(tool, cls.root)
        cls.study_path, cls.declared = double.study_of(cls.root, cls.kept)
        entries = tool.read_json(cls.kept[1] / "ota_100mhz" / "entries.json")["entries"]
        cls.negatives = sum(row["group"] == "validation" for row in entries)
        # The half step on these entries: windows of 4 and of 8 occasions, and the interval of this step, 16.
        cls.sweep_path, _ = sweep_double.study_of(
            cls.root, cls.study_path, tool.resolve(cls.study_path)[0], entries=(4, 8, 16),
            common_target={"alerts": sb.sc.rule_point(cls.negatives)["allowed"], "of": cls.negatives})
        cls.configs = {mode: cls.config(mode, cls.study_path) for mode in driver.MODES}
        cls.check_out = cls.root / "check" / "srs_sdk_baseline"
        cls.check_status, cls.check_said = run_driver(["--config", cls.configs["probe"], "--source", cls.kept[1],
                                                       "--output-dir", cls.check_out])
        cls.plan, cls.study, _ = tool.resolve(cls.study_path)
        cls.job = cls.root / "job"
        cls.job_status = None
        if (cls.check_out / "cost.json").is_file():
            cls.job_status = tool.run(cls.plan, cls.study, cls.job, cls.kept[1], host_held=True,
                                      cost=tool.read_json(cls.check_out / "cost.json"), say=lambda text: None)
        cls.sweep_job = cls.root / "sweep"
        if cls.job_status == 0 and (cls.check_out / "sweep_cost.json").is_file():
            plan, study, parent, source, _ = sweep.resolve(cls.sweep_path, cls.job)
            sweep.run(plan, study, parent, cls.sweep_job, source, host_held=True,
                      cost=tool.read_json(cls.check_out / "sweep_cost.json"), say=lambda text: None, uncommitted=True)
        cls.gate_out = cls.root / "gate" / "srs_sdk_baseline"
        cls.gate_status, cls.gate_said = run_driver(["--config", cls.configs["baseline"], "--source", cls.kept[1],
                                                     "--job", cls.job, "--sweep-job", cls.sweep_job, "--output-dir",
                                                     cls.gate_out])

    @classmethod
    def tearDownClass(cls):
        cls.restore()
        double.TESTS.update(line="12 passed, 3 skipped in 1.00s", status=0, failed=())
        cls.temporary.cleanup()

    @classmethod
    def config(cls, mode, study_path, name=None):
        """The configuration of the tree for the stand-in of the kept job: its interval and its counts."""
        config = json.loads(CONFIG.read_text(encoding="ascii"))
        config.update(mode=mode, study=str(study_path), sweep={"study": str(cls.sweep_path)})
        config["expect"].update(interval_occasions=16, interval_ms=80.0, interval_negatives=4, alerts_allowed=0,
                                window_negatives=8)
        negatives = cls.negatives
        config["expect"].update(interval_negatives=negatives, alerts_allowed=sb.sc.rule_point(negatives)["allowed"],
                                window_negatives=2 * negatives)
        windows = {"i4": 4, "i8": 2, "i16": 1}
        config["expect"]["sweep"] = {
            "entries": {"i4": 4, "i8": 8, "i16": 16}, "windows_per_member": windows,
            "negatives": {tag: per * negatives for tag, per in windows.items()},
            "allowed": {"entry": {tag: sb.sc.rule_point(per * negatives)["allowed"] for tag, per in windows.items()},
                        "common": {tag: per * sb.sc.rule_point(negatives)["allowed"] for tag, per in windows.items()}},
            "planned_cells": 12}
        path = cls.root / f"config-{name or mode}.json"
        path.write_text(json.dumps(config), encoding="ascii")
        return path

    def copy_of(self, name):
        """A copy of the job that a case may change. A record of it that names a results document names that of the job."""
        target = self.root / name
        shutil.copytree(self.job, target)
        return target

    def gate(self, job, name):
        return run_driver(["--config", self.configs["baseline"], "--source", self.kept[1], "--job", job, "--sweep-job",
                           self.sweep_job, "--output-dir", self.root / name / "srs_sdk_baseline"])

    def test_the_quick_check_runs_the_quick_job_and_writes_what_the_job_costs(self):
        self.assertEqual(self.check_status, 0, self.check_said)
        grade = tool.read_json(self.check_out / "grade.json")
        self.assertEqual((grade["mode"], grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks_failed"],
                          grade["hardware_gate"]), ("probe", "pass", 10, 10, 0, "closed"))
        self.assertIn("no acceptance", grade["acceptance"])
        cost = tool.read_json(self.check_out / "cost.json")
        self.assertEqual((cost["schema"], cost["job"]["plan_sha256"], cost["job"]["binding_sha256"]),
                         (tool.COST_SCHEMA, self.plan["sha256"], tool.binding_of(self.plan)))
        for item in cost["cells"].values():
            self.assertEqual(item["measured"]["fit"], "a line through 2 runs of 2 sizes")
            self.assertEqual([run["intervals"] for run in item["measured"]["runs"]], [4, 2])
        self.assertTrue((self.check_out / "job" / tool.RECORD_FILE).is_file())
        self.assertIn("python scripts/run_srs_baseline.py run --cost", "\n".join(lines_of(self.check_out)))

    def test_the_job_starts_with_the_cost_of_the_quick_check_of_this_tree(self):
        self.assertIn("starts with the cost that the quick check of this tree wrote", refused(
            lambda: tool.run(self.plan, self.study, self.root / "no-cost", self.kept[1], host_held=True)))
        other = dict(tool.read_json(self.check_out / "cost.json"), job={"binding_sha256": "0" * 64})
        self.assertIn("the cost was written for the study", refused(
            lambda: tool.run(self.plan, self.study, self.root / "other-cost", self.kept[1], host_held=True, cost=other)))
        above = dict(tool.read_json(self.check_out / "cost.json"), hours=9.0)
        self.assertIn("--approved-by NAME", refused(
            lambda: tool.run(self.plan, self.study, self.root / "above", self.kept[1], host_held=True, cost=above,
                             say=lambda text: None)))
        self.assertFalse((self.root / "no-cost").exists() or (self.root / "above").exists())

    def test_the_gate_reads_the_job_that_started_with_that_cost(self):
        self.assertEqual(self.job_status, 0)
        self.assertEqual(self.gate_status, 0, self.gate_said)
        grade = tool.read_json(self.gate_out / "grade.json")
        self.assertEqual((grade["mode"], grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks_failed"]),
                         ("baseline", "pass", 8, 8, 0))
        self.assertEqual(grade["half_step"]["index"], "I-08.5")
        self.assertIn("build accepted", grade["acceptance"])
        for name in (tool.RECORD_FILE, tool.REGISTRY_FILE, tool.VERIFY_FILE, "manifest.json"):
            self.assertTrue((self.gate_out / name).is_file(), name)
        self.assertEqual(tool.read_json(self.gate_out / tool.RECORD_FILE), tool.read_json(self.job / tool.RECORD_FILE))
        lines = lines_of(self.gate_out)
        self.assertTrue(all(line.isascii() and line.isprintable() for line in lines))
        by_check = {line.split(": ")[0]: line for line in lines if line.startswith(("PASS", "FAIL"))}
        self.assertIn("differs from the one that the job of I-07 kept on 0 of", by_check["PASS  I-08 records ota_100mhz read as written"])
        for what in ("an installed file that differs from the pin by one byte", "a changed setting that at_point does not list",
                     "a pairing whose arms differ in interval", "a pairing whose arms differ in search region"):
            self.assertIn("refused: ", by_check[f"PASS  I-08 refusals {what}"])
        self.assertTrue(any(line.startswith("NOTE  I-08 records") and "which grade nothing" in line for line in lines))

    def test_the_record_holds_what_the_card_accepts(self):
        record = sb.check_record(tool.read_json(self.job / tool.RECORD_FILE))
        self.assertEqual((record["sdk"]["commit"], record["sdk"]["verify"]["passed"]), (double.COMMIT, True))
        self.assertEqual(record["stated_comparison"]["cell"], "ota_100mhz")
        self.assertEqual(record["stated_comparison"]["beside_it_and_never_pooled"], ["demo_20mhz"])
        for name, cell in record["cells"].items():
            shipped, point = cell["arms"]["as_shipped"], cell["arms"]["at_point"]
            self.assertEqual(shipped["state"], "blocked")
            self.assertIn("no uniformly sampled CPI of 128 slots in the selection", shipped["reason"])
            self.assertEqual(point["state"], "decided")
            self.assertEqual([item["setting"] for item in point["changed"]], ["--cpi-slots", "--pfa", "--snapshot-interval-s"])
            self.assertEqual([item["key"] for item in point["configuration_changes"]], ["cfar.pfa"])
            self.assertLessEqual(point["operating_point"]["alerts"], point["operating_point"]["allowed"])
            self.assertTrue(all(len(command) > 8 and "detect-measured" in command for command in point["commands"]))
            tally = point["detection"]
            for side, keys in (("target_present", ("detected", "missed")), ("target_absent", ("alerts", "quiet"))):
                self.assertEqual(tally[side]["eligible"] + tally[side]["skipped"], tally[side]["of"])
                self.assertEqual(sum(tally[side][key] for key in keys), tally[side]["eligible"])
            self.assertEqual(cell["time_per_interval"]["seconds"], 0.0015)
            self.assertIn("torch 2.13.0 on cpu", cell["time_per_interval"]["runtime"])
            self.assertTrue(cell["chain"]["fitted_after_the_freeze"])
            self.assertEqual(cell["chain"]["baseline_record_sha256"], point["record_sha256"])
            for head in cell["chain"]["heads"]:
                self.assertIn(point["record_sha256"][:16], head["id"])
            roles = sorted(row["role"] for row in cell["rows"])
            self.assertEqual(roles, ["F3", "F4", "F4", "F4"] + ["control"] * len(self.study["controls"])
                             + ["oracle", "oracle", "point"])
            self.assertEqual({row["baseline_record_sha256"] for row in cell["rows"]}, {point["record_sha256"]})
            self.assertEqual(sorted(cell["controls"]), sorted(control["id"] for control in self.study["controls"]))
            self.assertEqual(cell["read_as_written"]["o2_differ"], 0)
            self.assertEqual(cell["interval"]["occasions"], 16)
        registry = tool.read_json(self.job / tool.REGISTRY_FILE)
        self.assertEqual(len(registry["artifacts"]), 4)
        self.assertEqual(len(registry["baselines"]), 2)

    def test_no_positive_is_read_before_the_freeze_and_no_chain_is_fitted_before_it(self):
        for cell in self.plan["cells"]:
            point = tool.read_json(self.job / cell / "at_point.json")
            traces = {command[command.index("--capture") + 1] for command in point["commands"]}
            self.assertEqual({Path(path).parent.name for path in traces}, {"negatives"})
            self.assertFalse(point["read_before_the_freeze"]["target_present"])
        fresh = self.root / "order"
        self.assertIn("the stage chain needs the record of the stage export first", refused(
            lambda: tool.run(self.plan, self.study, fresh, self.kept[1], host_held=True, only_stages=["chain"],
                             cost=tool.read_json(self.check_out / "cost.json"), say=lambda text: None)))
        self.assertEqual(tool.STAGES.index("point") + 1, tool.STAGES.index("detect"))
        self.assertLess(tool.STAGES.index("point"), tool.STAGES.index("chain"))

    def test_a_record_of_at_point_that_was_edited_fails_its_check(self):
        job = self.copy_of("edited")
        path = job / "ota_100mhz" / "at_point.json"
        point = tool.read_json(path)
        point["flags"] += ["--guard-width", "4", "3"]
        path.write_text(json.dumps(point), encoding="ascii")
        status, said = self.gate(job, "gate-edited")
        self.assertEqual(status, 1, said)
        self.assertIn("FAIL  I-08 records ota_100mhz at_point: the arm at_point changes the setting --guard-width", said)
        self.assertIn("PASS  I-08 records demo_20mhz at_point", said)

    def test_a_decision_that_is_not_that_of_the_results_fails_its_check(self):
        job = self.copy_of("decision")
        path = job / "demo_20mhz" / "decisions" / "at_point.jsonl"
        lines = path.read_text(encoding="ascii").splitlines()
        first = json.loads(lines[0])
        first["alert"] = not first["alert"]
        path.write_text("\n".join([json.dumps(first, sort_keys=True)] + lines[1:]) + "\n", encoding="ascii")
        status, said = self.gate(job, "gate-decision")
        self.assertEqual(status, 1, said)
        self.assertIn("FAIL  I-08 records demo_20mhz decisions", said)
        self.assertIn("1 differ", said)

    def test_a_file_of_the_environment_changed_after_the_proof_fails_the_gate_and_stops_a_job(self):
        path = double.Sdk(self.study).export / "src" / "aerial_isac" / "pipeline" / "detection.py"
        kept = path.read_bytes()
        try:
            path.write_bytes(kept.replace(b"1e-6", b"1e-5"))
            status, said = self.gate(self.job, "gate-environment")
            self.assertEqual(status, 1, said)
            self.assertIn("FAIL  I-08 environment unchanged: the environment imports other files now than the job verified", said)
            self.assertIn("the environment of the SDK changed since this job verified it", refused(
                lambda: tool.ensure_verified(self.study, self.job, say=lambda text: None)))
            fresh = self.root / "unproven"
            reason = refused(lambda: tool.run(self.plan, self.study, fresh, self.kept[1], host_held=True,
                                              cost=tool.read_json(self.check_out / "cost.json"), say=lambda text: None))
            self.assertIn("the environment of the SDK is not proven", reason)
            self.assertIn("differs from the file of the pin by at least one byte", reason)
            self.assertFalse((fresh / tool.VERIFY_FILE).exists())
            self.assertFalse((fresh / "ota_100mhz").exists())
        finally:
            path.write_bytes(kept)

    def test_a_test_of_the_sdk_that_fails_stops_the_job_unless_the_study_declared_it(self):
        double.TESTS.update(line="1 failed, 11 passed, 3 skipped in 1.00s", status=1, failed=("tests/unit/test_x.py::test_y",))
        try:
            record = tool.verify(self.study, self.root / "verify-failed", say=lambda text: None)
            self.assertFalse(record["passed"])
            self.assertIn("tests/unit/test_x.py::test_y", record["reasons"][0])
            self.assertEqual(record["tests"]["undeclared"], ["tests/unit/test_x.py::test_y"])
            declared = json.loads(json.dumps(self.study))
            declared["sdk"]["tests_expected_to_fail"] = [{"test": "tests/unit/test_x.py::test_y", "why": "a fixture"}]
            again = tool.verify(declared, self.root / "verify-declared", say=lambda text: None)
            self.assertTrue(again["passed"], again["reasons"])
            self.assertEqual((again["tests"]["failed"], again["tests"]["undeclared"]), (1, []))
        finally:
            double.TESTS.update(line="12 passed, 3 skipped in 1.00s", status=0, failed=())

    def test_an_occasion_that_is_not_what_the_kept_job_wrote_stops_the_export(self):
        source = self.root / "kept-flipped"
        shutil.copytree(self.kept[1], source)
        part = sorted((source / "demo_20mhz" / "replay").glob("validation-*"))[0] / "out" / "o2_comb.c64"
        data = bytearray(part.read_bytes())
        data[len(data) // 2] ^= 1
        part.write_bytes(bytes(data))
        reason = refused(lambda: tool.run(self.plan, self.study, self.root / "flipped", source, host_held=True,
                                          only_cells=["demo_20mhz"], only_stages=["export"],
                                          cost=tool.read_json(self.check_out / "cost.json"), say=lambda text: None))
        self.assertIn("differs from the size or the hash that the report of the tool binds", reason)
        self.assertFalse((self.root / "flipped" / "demo_20mhz" / "export.json").exists())

    def test_a_skipped_interval_is_counted_and_is_no_miss(self):
        double.SKIP.add(1)
        try:
            job = self.root / "skipped"
            status = tool.run(self.plan, self.study, job, self.kept[1], host_held=True, only_cells=["demo_20mhz"],
                              only_stages=["export", "trace", "shipped", "point", "detect"],
                              cost=tool.read_json(self.check_out / "cost.json"), say=lambda text: None)
        finally:
            double.SKIP.clear()
        self.assertEqual(status, 1)
        found = tool.read_json(job / "demo_20mhz" / "detect.json")["arms"]["at_point"]["detection"]
        members = found["target_present"]["of"]
        for side, keys in (("target_present", ("detected", "missed")), ("target_absent", ("alerts", "quiet"))):
            self.assertEqual((found[side]["skipped"], found[side]["eligible"]), (1, members - 1))
            self.assertEqual(sum(found[side][key] for key in keys), members - 1)
        point = tool.read_json(job / "demo_20mhz" / "at_point.json")
        self.assertEqual(point["operating_point"]["skipped"], 1)

    def test_a_job_resumes_and_runs_nothing_twice(self):
        before = len(double.LAUNCHED)
        lines = []
        status = tool.run(self.plan, self.study, self.job, self.kept[1], host_held=True, say=lines.append)
        self.assertEqual(status, 0)
        launched = double.LAUNCHED[before:]
        self.assertEqual(len(launched), 1, launched)  # the probe that holds the environment against its proof
        self.assertEqual(sum(": done (" in line for line in lines), len(tool.STAGES) * len(self.plan["cells"]))
        self.assertIn("a changed study runs in a directory of its own", refused(
            lambda: tool.run(tool.resolve(self.study_path, probe=True)[0], self.study, self.job, self.kept[1], host_held=True)))


if __name__ == "__main__":
    unittest.main()
