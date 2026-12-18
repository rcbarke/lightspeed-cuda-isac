#!/usr/bin/env python3
"""Implementation index I-19 unit gate, the job and its driver (selector srs_suppressor):
python tests/unit/test_srs_suppressor_driver.py -v

The job of the step, scripts/run_srs_suppressor.py, and its driver, tests/integration/
srs_suppressor.py, behind the doubles of tests/unit/srs_suppressor_double.py: the tracer, the
native tool of I-07, the pin and the programs of isac-sdk. No GPU, no simulator and no SDK.

  the tree       the plan of both configurations resolves and launches nothing; it does not
                 depend on what a host holds and holds no status of the protocol; the gate file
                 names files of this tree; every file of the step is ASCII; and the step edits
                 no shared tool, no file of the demonstration and no tool of I-07, I-08 or I-18
  the preflight  writes the record of the checkpoint, refuses a cell that the checkpoint does
                 not state and writes nothing then, and a job does not start without the record
  the quick job  traces the probe of the set, calls the stage of I-07 on the validation entries
                 alone and the export of I-08, writes a trace of each condition in which every
                 member is a link, freezes every point before a positive is read, and forms the
                 rows, the pairs and the floor; the quick check grades it and writes the budget
                 of the set and the cost of the job
  the faults     a correction that the study holds no control for, results of the network that
                 do not name its stage, an edited record of the points, a decision that is not
                 that of the results and a skipped interval are refused or counted, and a job
                 resumes without a second run of anything
  the job        starts with the cost of this tree and with the recorded approval of it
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
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "integration"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import research_sets  # noqa: E402
import run_srs_suppressor as tool  # noqa: E402
import srs_suppressor as driver  # noqa: E402

if np is not None:
    import srs_suppressor_double as double  # noqa: E402

GATE = ROOT / "experiments/infocom_ws/gates/i19.json"
CONFIG = ROOT / "configs/integration/srs_suppressor.json"
CHECK_CONFIG = ROOT / "configs/integration/srs_suppressor_check.json"
NEW_FILES = (
    "baselines/aerial_isac_sdk/members_trace.py", "baselines/aerial_isac_sdk/suppressor_preflight.py",
    "baselines/aerial_isac_sdk/suppressor_vectors.py", "configs/cells/sdk_100mhz.json",
    "configs/episodes/ws_srs_sdk_100.json", "configs/grants/sdk_273prb_4rx.json",
    "configs/integration/srs_suppressor.json", "configs/integration/srs_suppressor_check.json",
    "configs/integration/srs_suppressor_set.json", "experiments/infocom_ws/addendum/suppressor/README.md",
    "experiments/infocom_ws/addendum/suppressor/suppressor.json", "experiments/infocom_ws/gates/i19.json",
    "scripts/run_srs_suppressor.py", "src/ocudu_cuda_isac/episodes/srs_suppressor.py",
    "src/ocudu_cuda_isac/evaluation/srs_suppressor.py", "tests/integration/srs_suppressor.py",
    "tests/unit/srs_suppressor_double.py", "tests/unit/test_srs_suppressor.py", "tests/unit/test_srs_suppressor_driver.py",
    "tests/unit/test_srs_suppressor_sdk.py")
EDITED_FILES = ("src/ocudu_cuda_isac/episodes/cell.py",)
AFTER_TRACES = ("example", "shipped", "points", "detect", "timing", "oracle", "rows")


def run_driver(arguments):
    """The driver in this process: (status, what it printed)."""
    said = io.StringIO()
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        try:
            status = driver.main([str(word) for word in arguments])
        except SystemExit as stop:
            status = stop.code
    return status, said.getvalue()


def refused(action):
    try:
        action()
    except (tool.JobError, sp.SuppressorError, research_sets.ResearchError) as error:
        return str(error)
    return None


class TreeTests(unittest.TestCase):
    @unittest.skipIf(np is None, "the plan of the step reads the profile and the set, with NumPy")
    def test_the_plan_mode_resolves_both_configurations_of_the_tree_and_launches_nothing(self):
        # The job directory of the tree is the owner's once the job has run: the case holds that --plan leaves it
        # as it found it, present or absent (rule 24 of the testing page).
        job = tool.default_job(tool.resolve()[0])
        before = job.exists() and sorted(str(item) for item in job.rglob("*"))
        for path, mode in ((CHECK_CONFIG, "probe"), (CONFIG, "suppressor")):
            status, said = run_driver(["--config", path, "--plan"])
            self.assertEqual(status, 0, said)
            self.assertIn(f"the plan resolves in the mode {mode}", said)
            self.assertIn("nothing was launched or written", said)
            self.assertIn("8 cells of F15 under the label addendum: f15-sdk-svd-drift-shipped", said)
            self.assertIn("a cell of the addendum and no entry of the axis cell (demo_20mhz, ota_100mhz)", said)
        self.assertEqual(job.exists() and sorted(str(item) for item in job.rglob("*")), before)

    @unittest.skipIf(np is None, "the plan of the step reads the profile and the set, with NumPy")
    def test_the_plan_does_not_depend_on_what_this_host_holds_and_holds_no_status_of_the_protocol(self):
        plan, study, _ = tool.resolve()
        again, _, _ = tool.resolve()
        self.assertEqual(plan["sha256"], again["sha256"])
        self.assertEqual(plan["sha256"], sp.sha256_of({key: value for key, value in plan.items() if key != "sha256"}))
        self.assertEqual((plan["mode"], plan["sizes"], plan["group"], plan["label"]), ("job", None, "validation", "addendum"))
        self.assertEqual(plan["protocol"], {"protocol": "W", "version": 1})
        self.assertNotIn("manifest", json.dumps(plan))
        expect = json.loads(CONFIG.read_text(encoding="ascii"))["expect"]
        self.assertEqual(plan["sdk"]["commit"], expect["sdk_commit"])
        cadence, region = plan["cadence"], plan["search_region"]
        self.assertEqual((cadence["occasions"], cadence["intervals"], cadence["decided_intervals"], region["delay_bins"]),
                         (490, 10, [8, 9], 20))
        self.assertEqual(plan["occasions"]["launches"], 3)
        self.assertEqual(tool.default_job(plan).name, f"i19-suppressor-{plan['sha256'][:16]}")
        probe, _, _ = tool.resolve(probe=True)
        self.assertEqual((probe["mode"], probe["sizes"], probe["cadence"]["occasions"], probe["cadence"]["intervals"]),
                         ("probe", study["probe"]["sizes"], 90, 2))
        self.assertEqual(tool.binding_of(plan), tool.binding_of(probe))
        self.assertNotEqual(plan["sha256"], probe["sha256"])

    def test_a_configuration_of_another_step_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            config = json.loads(CONFIG.read_text(encoding="ascii"))
            config["index"] = "I-08"
            path = Path(temp) / "config.json"
            path.write_text(json.dumps(config), encoding="ascii")
            status, said = run_driver(["--config", path, "--plan"])
        self.assertEqual(status, 2)
        self.assertIn("is no integration-config/srs_suppressor/v1 object", said)

    def test_the_gate_file_names_files_of_this_tree_builds_nothing_native_and_holds_the_host(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["schema"], gate["index"], gate["selector"], gate["tickets"]),
                         ("ws-gate/v1", "I-19", "srs_suppressor", list(sp.TICKETS)))
        for module in gate["unit"]:
            self.assertTrue((ROOT / module).is_file(), module)
        self.assertEqual((gate["build"], gate["built"], gate["deployed"], gate["accepts"]), ([], False, False, "BUILD ACCEPTED"))
        made = gate["driver"]
        self.assertEqual((made["script"], made["config"], made["check_config"], made["output"], made["holds_host"]),
                         ("tests/integration/srs_suppressor.py", "configs/integration/srs_suppressor.json",
                          "configs/integration/srs_suppressor_check.json", "srs_suppressor", True))
        self.assertNotIn("demonstration suite", gate["closes"])

    def test_every_file_of_the_step_is_ascii_and_names_no_coauthor(self):
        for name in NEW_FILES + EDITED_FILES:
            data = (ROOT / name).read_bytes()
            self.assertTrue(data.isascii(), name)
            self.assertNotIn(b"Co-authored" + b"-by", data, name)
            self.assertNotIn(b"light" + b"speed", data.lower(), name)

    def test_the_step_edits_no_shared_tool_and_no_file_of_the_demonstration_registry(self):
        baseline = json.loads((ROOT / "experiments/demo/baseline.json").read_text(encoding="ascii"))
        for name in NEW_FILES + EDITED_FILES:
            self.assertNotIn(name, baseline["shared"], name)
            self.assertNotIn(name, baseline["frozen"], name)
            self.assertNotIn(name, baseline["native"]["files"], name)
        suites = json.loads((ROOT / "tests/suites.json").read_text(encoding="ascii"))
        self.assertNotIn("test_srs_suppressor", json.dumps(suites))
        self.assertFalse(any(name.startswith(("native/", "ext/")) for name in NEW_FILES + EDITED_FILES))

    def test_the_approvals_of_other_steps_are_not_those_of_this_one(self):
        study = json.loads((ROOT / tool.STUDY).read_text(encoding="ascii"))
        config = research_sets.load_config(ROOT / study["set"]["tool_config"])
        whole = research_sets.load_config()
        self.assertEqual(config["sets"], [study["set"]["config"]])
        self.assertEqual(config["approval"], study["cost"]["set_approval"])
        self.assertNotEqual(config["approval"], whole["approval"])
        self.assertNotIn(study["set"]["config"], whole["sets"])
        self.assertNotEqual(study["cost"]["approval"], "experiments/infocom_ws/addendum/filter/approval.json")


@unittest.skipIf(np is None, "the job needs NumPy")
class JobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="i19-unit-")
        cls.root = Path(cls.temporary.name)
        cls.restore = double.install(tool, cls.root)
        try:
            cls.study_path, _ = double.study_of(cls.root)
            cls.plan, cls.study, cls.protocol = tool.resolve(cls.study_path, probe=True)
            cls.without = refused(lambda: tool.run(cls.plan, cls.study, cls.protocol, cls.root / "early", host_held=True,
                                                   say=lambda text: None))
            said = []
            cls.preflight_status = tool.preflight(cls.study, cls.plan, said.append)
            cls.preflight_said = "\n".join(said)
            # The quick check: the driver on a configuration that names the study of the doubles.
            set_config = tool.tool_config(cls.study)
            budget = research_sets.make_budget(set_config, research_sets.load_sets(set_config))
            row = budget["sets"][0]
            config = json.loads(CONFIG.read_text(encoding="ascii"))
            config.update(mode="probe", study=str(cls.study_path))
            config["expect"].update(
                weights_sha256=double.sha256(double.WEIGHTS), entry_occasions=double.PERIODS,
                interval_occasions=double.INTERVAL, step_occasions=5, intervals=double.INTERVALS,
                set={"id": row["set_id"], "pairs": budget["total"]["episodes"], "opportunities": row["opportunities"],
                     "validation_entries": row["episodes"]["validation"], "held_out_entries": row["episodes"]["held_out"]})
            cls.config = config
            (cls.root / "check.json").write_text(json.dumps(config), encoding="ascii")
            cls.out = cls.root / "run" / "srs_suppressor"
            cls.out.parent.mkdir()
            double.LAUNCHED.clear()
            cls.status, cls.said = run_driver(["--config", cls.root / "check.json", "--output-dir", cls.out])
            cls.launched = [list(words) for words in double.LAUNCHED]
            cls.job = cls.out / "job"
        except Exception:
            cls.restore()
            cls.temporary.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.restore()
        cls.temporary.cleanup()

    def tearDown(self):
        double.OBSERVE.clear()
        double.SKIP.clear()
        double.CORRECTION.clear()
        double.TRAINED.clear()
        double.STAGE_OFF[0] = False
        double.EXAMPLE["runs"] = False

    def variant(self, name, drop=AFTER_TRACES):
        """A job directory with the records of the quick job up to its traces: the stages behind them are open."""
        job = self.root / name
        shutil.copytree(self.job, job, ignore=shutil.ignore_patterns("data", "runs", "decisions", "oracle", "example",
                                                                     "lock-*"))
        for stage in drop:
            (job / tool.RECORDS[stage]).unlink()
        for extra in (tool.RECORD_FILE, tool.CELLS_FILE):
            (job / extra).unlink()
        return job

    def lines(self):
        return (self.out / "grade.txt").read_text(encoding="ascii").splitlines()

    def test_a_job_does_not_start_before_the_preflight(self):
        self.assertIn("the preflight comes before anything is traced", self.without)
        self.assertFalse((self.root / "early").exists())

    def test_the_preflight_writes_the_record_of_the_checkpoint_and_holds_the_cell_to_it(self):
        self.assertEqual(self.preflight_status, 0, self.preflight_said)
        record = sp.check_checkpoint(json.loads((self.root / "checkpoint.json").read_text(encoding="ascii")),
                                     self.plan["sdk"]["commit"])
        self.assertEqual(record["weights"]["sha256"], double.sha256(double.WEIGHTS))
        self.assertEqual(sorted(record["refusals"]), ["demo_20mhz", "ota_100mhz"])
        self.assertIn("is the one that the checkpoint states", self.preflight_said)
        self.assertIn("demo_20mhz: refused by the SDK", self.preflight_said)
        # A second preflight keeps the record that the tree holds.
        said = []
        self.assertEqual(tool.preflight(self.study, self.plan, said.append), 0)
        self.assertIn("holds this checkpoint already and is kept as it is", "\n".join(said))
        # Every preflight has a directory of its own beside the weights that its study names. Two of one second
        # do not meet, and the doubles write nothing below the build directory of the tree.
        again = []
        self.assertEqual(tool.preflight(self.study, self.plan, again.append), 0)
        held = self.root / "weights" / "preflight"
        self.assertGreaterEqual(len(list(held.iterdir())), 3)
        for text in (self.preflight_said, "\n".join(said), "\n".join(again)):
            self.assertIn(f"--request {held}/", text)
            self.assertNotIn(str(ROOT / "build"), text)

    def test_a_cell_that_the_checkpoint_does_not_state_is_refused_before_a_set_is_planned(self):
        with tempfile.TemporaryDirectory(dir=self.root) as temp:
            path, _ = double.study_of(Path(temp), checkpoint=dict(self.study["checkpoint"], record=str(Path(temp) / "c.json"),
                                                                 directory=str(Path(temp) / "weights")))
            plan, study, _ = tool.resolve(path, probe=True)
            double.TRAINED.update(slot_rate_hz=200.0)
            said = []
            self.assertEqual(tool.preflight(study, plan, said.append), 1)
            text = "\n".join(said)
            self.assertIn("the checkpoint refuses the cell sdk_100mhz: the slot rate of the SRS of sdk_100mhz is 400 "
                          "occasions a second, and the checkpoint was trained on 200 occasions a second", text)
            self.assertIn("the checkpoint decides, and the profile is written from it", text)
            self.assertFalse((Path(temp) / "c.json").exists())

    def test_the_quick_check_grades_the_quick_job_and_writes_the_budget_and_the_cost(self):
        self.assertEqual(self.status, 0, self.said)
        grade = json.loads((self.out / "grade.json").read_text(encoding="ascii"))
        self.assertEqual((grade["judgment"], grade["hardware_gate"], grade["cases"], grade["cases_passed"],
                          grade["checks_failed"], grade["label"]), ("pass", "closed", 7, 7, 0, "addendum"))
        self.assertIn("no acceptance", grade["acceptance"])
        cost = json.loads((self.out / "cost.json").read_text(encoding="ascii"))
        whole, _, _ = tool.resolve(self.study_path)
        self.assertEqual((cost["schema"], cost["job"]["binding_sha256"]), (tool.COST_SCHEMA, tool.binding_of(whole)))
        self.assertGreater(cost["hours"], 0)
        self.assertEqual(sorted(cost["job_after_the_trace"]["sdk"]), ["svd", "svd_neural_mti"])
        budget = json.loads((self.out / "set_budget.json").read_text(encoding="ascii"))
        self.assertEqual(budget["sets"][0]["time"]["basis"], "measured by the probe of this set on this host")
        self.assertEqual(cost["set"]["plan_sha256"], budget["plan_sha256"])
        text = "\n".join(self.lines())
        for wanted in ("PASS  I-19 study cell:", "PASS  I-19 preflight cells of protocol W:", "PASS  I-19 records freeze:",
                       "PASS  I-19 records decisions again:", "PASS  I-19 records settings:",
                       "PASS  I-19 refusals a pair whose arms differ in the condition:",
                       "PASS  I-19 refusals a trace in which two members share a link:",
                       "PASS  I-19 refusals an entry of fewer occasions than its intervals need:",
                       "PASS  I-19 cost disk:", "NOTE  I-19 records where the truth lies:",
                       "NOTE  I-19 records the release on its own example: a blocked cell:"):
            self.assertIn(wanted, text)
        self.assertNotIn("FAIL  ", text)

    def test_the_quick_job_reads_validation_entries_alone_through_the_stage_of_i07(self):
        from ocudu_cuda_isac.episodes import channel_sources as kept_evaluator

        occasions = json.loads((self.job / "occasions.json").read_text(encoding="ascii"))
        self.assertEqual((occasions["groups_read"], occasions["group"], occasions["entries"]), (["validation"], "validation", 2))
        self.assertEqual(occasions["stage_of"]["functions"], ["source_stage.stage_fixture", "source_stage.stage_replay"])
        entries = json.loads((self.job / "sdk_100mhz" / "entries.json").read_text(encoding="ascii"))["entries"]
        self.assertEqual({row["group"] for row in entries}, {"validation"})
        # The constants of I-07 are what they were once the stage has returned.
        self.assertEqual(tuple(tool.kept_tool.ROLES), tuple(ws.OPEN_GROUPS))
        self.assertEqual(tuple(kept_evaluator.ROLES), tuple(ws.OPEN_GROUPS))
        self.assertEqual(tool.kept_tool.LAUNCHES, 1)

    def test_every_member_is_a_link_of_its_own_under_each_condition(self):
        traces = json.loads((self.job / "traces.json").read_text(encoding="ascii"))["traces"]
        self.assertEqual(sorted(traces), ["as_estimated", "rx_drift"])
        self.assertEqual(sorted(traces["rx_drift"]), ["negatives", "positives", "sizing"])
        for condition in sp.CONDITIONS:
            for case in tool.CASES:
                item = traces[condition][case]
                self.assertEqual((item["members"], item["links"], item["cadence"]["intervals_per_member"]), (2, 2, 3))
                self.assertEqual(item["impairments"] is not None, condition == "rx_drift")
        drift = traces["rx_drift"]["negatives"]["impairments"]
        self.assertEqual((drift["function"], drift["seed"], drift["values"]),
                         (sp.IMPAIR_FUNCTION, self.study["impairments"]["seed"], double.IMPAIRMENTS))
        self.assertNotEqual(traces["rx_drift"]["negatives"]["sha256"], traces["as_estimated"]["negatives"]["sha256"])

    def test_no_positive_is_read_before_every_point_is_frozen(self):
        captures = [words[words.index("--capture") + 1] for words in self.launched
                    if "--capture" in words and "--print-config" not in words]
        first = next(index for index, path in enumerate(captures) if "/positives/" in path)
        self.assertTrue(all("/positives/" not in path for path in captures[:first]))
        searches = [index for index, words in enumerate(self.launched) if words[1] == "detect-measured"
                    and "--pfa" in words and "/negatives/" in words[words.index("--capture") + 1]
                    and "--phase-mode" not in words]
        positives = [index for index, words in enumerate(self.launched) if "--capture" in words
                     and "/positives/" in words[words.index("--capture") + 1]]
        self.assertLess(max(searches), min(positives))
        points = json.loads((self.job / "points.json").read_text(encoding="ascii"))
        self.assertEqual(points["read_before_the_freeze"]["target_present"], False)
        self.assertEqual(sp.check_points(points)["sha256"], points["sha256"])
        edited = dict(points, frozen_utc="2026-01-01T00:00:00Z")
        self.assertIn("does not have the hash it names", refused(lambda: sp.check_points(edited)))

    def test_the_record_holds_what_the_card_accepts(self):
        record = sp.check_record(json.loads((self.job / tool.RECORD_FILE).read_text(encoding="ascii")))
        self.assertEqual((record["index"], record["family"], record["label"], record["graded"], record["group"]),
                         ("I-19", "F15", "addendum", False, "validation"))
        rows = {row["id"]: row for row in record["rows"]}
        for condition in ("drift", "est"):
            for arm in ("svd", "nmti"):
                self.assertIn(f"f15-sdk-{arm}-{condition}-shipped", rows)
                self.assertIn(f"f15-sdk-{arm}-{condition}-point", rows)
                self.assertIn(f"x-sdk-{arm}-{condition}-phase_none", rows)
        self.assertEqual(rows["x-sdk-oracle"]["stage"], "o0_reference")
        self.assertEqual(len(record["rows"]), 13)
        first = rows["f15-sdk-nmti-drift-point"]
        self.assertEqual((first["interval"]["intervals_per_member"], first["interval"]["decided_per_member"]), (3, 2))
        self.assertEqual(first["detection"]["target_absent"]["of"], 4)
        self.assertEqual(sorted(first["made_of"]["history"]), ["0"])
        self.assertEqual(first["made_of"]["history"]["0"]["target_absent"]["of"], 2)
        self.assertEqual(first["made_of"]["predecessors"], {"1": 4, "2": 4})
        self.assertEqual(first["made_of"]["checkpoint"]["sha256"], record["checkpoint"]["weights"]["sha256"])
        self.assertEqual(first["baseline_record_sha256"], record["points"]["sha256"])
        self.assertIn("--neural-mti", first["made_of"]["flags"])
        control = rows["x-sdk-svd-drift-phase_none"]
        self.assertEqual(control["made_of"]["corrections"][0]["phase"]["mode"], "none")
        self.assertEqual(first["made_of"]["corrections"][0]["phase"]["mode"], "band_xcorr_common")
        self.assertEqual(len(record["pairs"]) + len(record["not_paired"]), 4)
        for pair in record["pairs"]:
            self.assertEqual(pair["varies"], ["suppressor"])
            self.assertEqual(sum(pair["table"]["target_absent"].values()), 4)
        self.assertEqual(sum(pair["of_record"] for pair in record["pairs"]), sum(
            pair["condition"] == "rx_drift" for pair in record["pairs"]))
        self.assertEqual((record["example"]["state"], record["floor"]["detection"]["target_present"]["of"]), ("blocked", 4))
        self.assertIn("No module named 'mitsuba'", record["example"]["reason"])
        self.assertEqual(record["floor"]["truth"]["intervals"], 4)
        self.assertEqual(sorted(record["time_per_interval"]), ["svd", "svd_neural_mti"])
        self.assertEqual(record["planned_cells"]["lines"], 8)
        self.assertEqual(record["set"]["probe_of"], "ws_srs_sdk_100")
        self.assertEqual(record["occasions"]["stage_of"]["index"], "I-07")

    def test_the_gate_reads_a_job_and_refuses_a_probe_as_its_set(self):
        # The mode of the acceptance on the quick job: every check but that of the set passes, since the set of a
        # job is no probe and is traced under the recorded approval of its plan.
        config = dict(self.config, mode="suppressor")
        (self.root / "accept.json").write_text(json.dumps(config), encoding="ascii")
        original = tool.resolve
        tool.resolve = lambda path=None, probe=False: original(path, True)
        try:
            status, said = run_driver(["--config", self.root / "accept.json", "--output-dir", self.root / "accepted" / "out",
                                       "--job", self.job])
        finally:
            tool.resolve = original
        failed = [line for line in said.splitlines() if line.startswith("FAIL  ")]
        self.assertEqual(status, 1, said)
        self.assertEqual([line.split(":")[0] for line in failed], ["FAIL  I-19 records set", "FAIL  I-19 records rule"], said)
        self.assertIn("PASS  I-19 job job:", said)
        self.assertIn("PASS  I-19 environment unchanged:", said)
        self.assertIn("PASS  I-19 records record:", said)

    def test_a_decision_that_is_not_that_of_the_results_fails_its_check(self):
        job = self.root / "edited"
        shutil.copytree(self.job, job, ignore=shutil.ignore_patterns("data"))
        path = job / "decisions" / "rx_drift-svd-at_point.jsonl"
        lines = path.read_text(encoding="ascii").splitlines()
        first = json.loads(lines[-1])
        first["alert"] = not first["alert"]
        path.write_text("\n".join(lines[:-1] + [json.dumps(first, sort_keys=True)]) + "\n", encoding="ascii")
        config = dict(self.config, mode="suppressor")
        (self.root / "edited.json").write_text(json.dumps(config), encoding="ascii")
        original = tool.resolve
        tool.resolve = lambda path=None, probe=False: original(path, True)
        try:
            _, said = run_driver(["--config", self.root / "edited.json", "--output-dir", self.root / "edited-run" / "out",
                                  "--job", job])
        finally:
            tool.resolve = original
        self.assertIn("FAIL  I-19 records decisions again: the decisions of rx_drift svd at_point formed again differ", said)

    def test_a_correction_that_the_study_holds_no_control_for_stops_the_job(self):
        job = self.variant("correction")
        double.CORRECTION["range_gate"] = {"mode": "auto"}
        reason = refused(lambda: tool.run(self.plan, self.study, self.protocol, job, host_held=True, say=lambda text: None))
        self.assertIn("name the correction range_gate, for which the study holds no control", reason)
        self.assertFalse((job / "shipped.json").exists())

    def test_results_of_the_network_that_do_not_name_its_stage_are_no_run_of_its_arm(self):
        job = self.variant("stage-off")
        double.STAGE_OFF[0] = True
        reason = refused(lambda: tool.run(self.plan, self.study, self.protocol, job, host_held=True, say=lambda text: None))
        self.assertIn("do not name the stage of the checkpoint: the run is no run of the arm svd_neural_mti", reason)

    def test_a_skipped_interval_is_counted_and_is_no_miss_and_the_example_runs_where_the_environment_traces(self):
        job = self.variant("skipped")
        double.SKIP.add((0, 2))
        double.EXAMPLE["runs"] = True
        self.assertEqual(tool.run(self.plan, self.study, self.protocol, job, host_held=True, say=lambda text: None), 0)
        record = json.loads((job / tool.RECORD_FILE).read_text(encoding="ascii"))
        rows = {row["id"]: row for row in record["rows"]}
        tally = rows["f15-sdk-svd-est-shipped"]["detection"]["target_absent"]
        self.assertEqual((tally["of"], tally["eligible"], tally["skipped"]), (4, 3, 1))
        self.assertEqual(record["example"]["state"], "ran")
        self.assertEqual(record["example"]["runs"]["run_on"]["stated"]["stage"], "ran")
        self.assertEqual(record["example"]["runs"]["run_off"]["stated"]["stage"], "off")
        self.assertTrue((job / "example" / "run_on" / "checkpoints" / "neural_mti_v0.1.0.pt").is_symlink())

    def test_a_job_resumes_and_runs_nothing_twice(self):
        job = self.variant("resumed", drop=("rows",))
        shutil.copytree(self.job / "runs", job / "runs")
        shutil.copytree(self.job / "decisions", job / "decisions")
        double.LAUNCHED.clear()
        said = []
        self.assertEqual(tool.run(self.plan, self.study, self.protocol, job, host_held=True, say=said.append), 0)
        self.assertEqual([words[1] for words in double.LAUNCHED if words[1].startswith("detect")], [])
        self.assertIn("run_srs_suppressor: detect: done", "\n".join(said))
        # A record of the job is never overwritten, and a job of another plan is refused in this directory.
        other = dict(self.plan, sha256="0" * 64)
        self.assertIn("a changed study runs in a directory of its own", refused(lambda: tool.run(
            other, self.study, self.protocol, job, host_held=True, say=lambda text: None)))

    def test_the_job_starts_with_the_cost_of_this_tree_and_with_the_recorded_approval(self):
        whole, study, protocol = tool.resolve(self.study_path)
        start = lambda cost=None: refused(lambda: tool.run(whole, study, protocol, self.root / "job-of-record",  # noqa: E731
                                                           host_held=True, cost=cost, say=lambda text: None))
        self.assertIn("starts with the cost that the quick check of this tree wrote", start())
        cost = json.loads((self.out / "cost.json").read_text(encoding="ascii"))
        self.assertIn("is no srs-suppressor-cost/v1 record", start({"schema": "srs-baseline-cost/v1"}))
        other = json.loads(json.dumps(cost))
        other["job"]["binding_sha256"] = "0" * 64
        self.assertIn("write the cost of this tree first", start(other))
        self.assertIn("holds no approval of this study", start(cost))
        self.assertIn("names who approved", refused(lambda: tool.approval_of(whole, cost, " ")))
        approval = tool.approval_of(whole, cost, "the owner")
        self.assertEqual((approval["schema"], approval["binding_sha256"], approval["label"]),
                         (tool.APPROVAL_SCHEMA, tool.binding_of(whole), "addendum"))
        full = dict(cost, fits_free_disk=False)
        self.assertIn("a plan that the disk does not hold is not approved", refused(lambda: tool.approval_of(whole, full, "x")))
        (self.root / "approval.json").write_text(json.dumps(approval), encoding="ascii")
        try:
            # With both records of the job the next refusal is that of the set: its plan is not approved.
            self.assertIn("the budget is not approved", start(cost))
        finally:
            (self.root / "approval.json").unlink()
        self.assertFalse((self.root / "data" / "ws_srs_sdk_100").exists())

    def test_one_command_records_the_approval_of_the_set_and_that_of_the_job(self):
        said = io.StringIO()
        try:
            with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
                status = tool.main(["approve", "--study", str(self.study_path), "--cost", str(self.out / "cost.json"),
                                    "--set-budget", str(self.out / "set_budget.json"), "--by", "the owner"])
            self.assertEqual(status, 0, said.getvalue())
            whole, study, _ = tool.resolve(self.study_path)
            cost = json.loads((self.out / "cost.json").read_text(encoding="ascii"))
            self.assertEqual(tool.check_start(whole, study, cost, lambda text: None)["approved_by"], "the owner")
            config = tool.tool_config(study)
            approved = research_sets.approved(config, research_sets.load_sets(config))
            self.assertEqual(approved["approved_by"], "the owner")
            self.assertIn("commit both approvals and the record of the preflight", said.getvalue())
            with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
                self.assertEqual(tool.main(["approve", "--study", str(self.study_path), "--by", "the owner"]), 2)
            self.assertIn("approve takes the cost of the job, the budget of the set and who approves them", said.getvalue())
        finally:
            for name in ("approval.json", "set_approval.json"):
                (self.root / name).unlink(missing_ok=True)

    def test_a_study_of_another_group_or_of_a_cell_of_protocol_w_resolves_no_plan(self):
        for change, text in ((dict(group="held_out"), "the group held_out is read by I-20 alone"),
                             (dict(cell=dict(self.study["cell"], name="ota_100mhz")), "no entry of the axis cell")):
            with tempfile.TemporaryDirectory(dir=self.root) as temp:
                path, _ = double.study_of(Path(temp), **change)
                self.assertIn(text, refused(lambda path=path: tool.resolve(path, probe=True)))


if __name__ == "__main__":
    unittest.main()
