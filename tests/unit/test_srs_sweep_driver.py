#!/usr/bin/env python3
"""Implementation index I-08.5 unit gate, the job and the driver (the half step behind I-08):
python tests/unit/test_srs_sweep_driver.py -v

The job of the half step, scripts/run_srs_sweep.py, and the cases that carry its index in the
driver of I-08, behind the doubles of tests/unit/srs_sweep_double.py: a stand-in of the kept job
of I-07 on small SRS sets whose entries hold 32 occasions, the job of I-08 run on it behind the
same doubles, and a launcher that answers a command of the SDK as the pinned SDK answered a
first run. So the entries are those of the tree: 4 and 8 occasions, which the SDK refuses, 16,
which it decides, and 32, which is read from the job of I-08 and not run again. The quick check
runs both quick jobs and writes both costs; the job of the half step starts with its cost; the
gate reads what both jobs left. Then the faults of a host, each of which fails its own check or
stops the job with its reason: a file of the job of I-08 that is not what that job wrote, an
environment changed since its proof, a record of an entry that was edited, a decision that is
not that of the results, a place that was edited, a correction that the study did not declare,
and a skipped window. Beside them the plan of the tree, which launches nothing and leaves the
tree as it found it, and the gate file. No SDK, no simulator and no GPU: what the SDK itself does
is the business of tests/unit/test_srs_sweep_sdk.py.

What the doubles switch off, and the case that covers the branch behind each (the eleventh line
of the split): the common target of the tree, 5 alerts of 128, which six validation entries do
not resolve, is 5 of 6 here, and the alerts that each target allows at the tree's counts are
held by test_srs_sweep.ArithmeticTests; the expectations of the gate on the windows of the
sets, 1,024 to 128, are those of the stand-in here and are compared with the records of the job
on the host alone.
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
    import torch  # noqa: F401 - the trainer that Sprint 3.4 accepted fits the heads of this project's chain with it
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "integration"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_sweep as sw  # noqa: E402
import run_srs_baseline as base  # noqa: E402
import run_srs_sweep as tool  # noqa: E402
import srs_sdk_baseline as driver  # noqa: E402

if np is not None:
    import srs_baseline_double as below  # noqa: E402
    import srs_sweep_double as double  # noqa: E402

GATE = ROOT / "experiments/infocom_ws/gates/i08.json"
CONFIG = ROOT / "configs/integration/srs_sdk_baseline.json"
CHECK_CONFIG = ROOT / "configs/integration/srs_sdk_baseline_check.json"
NEW_FILES = (
    "baselines/aerial_isac_sdk/sweep_vectors.py", "scripts/run_srs_sweep.py",
    "src/ocudu_cuda_isac/evaluation/srs_sweep.py", "src/ocudu_cuda_isac/episodes/srs_sweep.py",
    "tests/unit/srs_sweep_double.py", "tests/unit/test_srs_sweep.py", "tests/unit/test_srs_sweep_sdk.py",
    "tests/unit/test_srs_sweep_driver.py", "experiments/infocom_ws/baseline/sweep.json")
AMENDED = ("tests/integration/srs_sdk_baseline.py", "configs/integration/srs_sdk_baseline.json",
           "experiments/infocom_ws/gates/i08.json", "tests/unit/test_srs_baseline_driver.py",
           "experiments/infocom_ws/cells.jsonl", "experiments/infocom_ws/protocol.json",
           "docs/interfaces/SRS_BASELINE.md", "docs/dev/DEVELOPMENT_INFOCOM_WS.md", "docs/dev/TESTING.md",
           "baselines/aerial_isac_sdk/README.md", "README.md")
WINDOWS = {"i4": 8, "i8": 4, "i16": 2, "i32": 1}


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
    def test_the_plan_of_the_tree_resolves_and_launches_nothing(self):
        # The job directory of the tree is the owner's once the job has run: the case holds that a plan leaves it
        # as it found it, present or absent, and not that it is absent (rule 24 of the testing page).
        plan, study, parent, source, _ = tool.resolve()
        job = tool.default_job(plan)

        def state():
            if not job.exists():
                return None
            return sorted((str(item.relative_to(job)), item.stat().st_mtime_ns, item.stat().st_size)
                          for item in [job, *job.rglob("*")] if item.is_dir() or item.is_file())

        before = state()
        said = io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            status = tool.main(["plan"])
        self.assertEqual(status, 0, said.getvalue())
        self.assertIn("nothing was launched or written", said.getvalue())
        self.assertIn("i16 (16 occasions, 80 ms, 2 in a member, a Doppler cell of 12.5 Hz)", said.getvalue())
        self.assertIn("i32 (32 occasions, 160 ms, 1 in a member, a Doppler cell of 6.25 Hz, read from the job of I-08)",
                      said.getvalue())
        self.assertEqual(state(), before)
        self.assertEqual(job.name, f"i08-sweep-{plan['sha256'][:16]}")
        self.assertEqual(source.name, "i08-baseline-04dd661ae1d3a2a9")

    @unittest.skipIf(np is None, "the plan of the step forms the windows of the chain, with NumPy")
    def test_the_plan_does_not_depend_on_what_this_host_holds_beyond_the_job_it_names(self):
        plan, study, parent, _, _ = tool.resolve()
        again = tool.resolve()[0]
        self.assertEqual(plan["sha256"], again["sha256"])
        self.assertEqual(plan["sha256"], sb.sha256_of({key: value for key, value in plan.items() if key != "sha256"}))
        self.assertEqual((plan["mode"], plan["take"], plan["sizes"], plan["index"]), ("job", None, None, "I-08.5"))
        self.assertEqual(plan["source"]["plan_sha256"][:16], study["job_of"]["plan_sha256_16"])
        self.assertNotIn("status", plan["protocol"])
        # The plan of I-08 holds the status of the protocol, and the protocol was frozen after its job ran. The
        # plan of the accepted job is found under the status it ran with, and the job of this step stays where
        # its own plan put it, as the lists of the campaign name both.
        resolved = base.resolve(ROOT / study["job_of"]["study"])[0]
        accepted = tool.as_accepted(resolved, study["job_of"]["plan_sha256_16"])
        self.assertEqual(accepted["sha256"], plan["source"]["plan_sha256"])
        self.assertEqual({key: value for key, value in accepted.items() if key not in ("protocol", "sha256")},
                         {key: value for key, value in resolved.items() if key not in ("protocol", "sha256")})
        self.assertEqual(dict(accepted["protocol"], status=None), dict(resolved["protocol"], status=None))
        lists = json.loads((ROOT / "experiments/infocom_ws/campaign/lists.json").read_text(encoding="utf-8"))
        kept = {item["index"]: item for item in lists["kept"].values()}
        self.assertEqual(kept["I-08"]["plan_sha256_16"], accepted["sha256"][:16])
        self.assertEqual(kept["I-08.5"]["plan_sha256_16"], plan["sha256"][:16])
        # A plan of which another input was edited is the plan of no accepted job: it is returned as it is.
        edited = dict(resolved, group="other")
        self.assertIs(tool.as_accepted(edited, study["job_of"]["plan_sha256_16"]), edited)
        for item in plan["cells"].values():
            self.assertEqual({tag: (entry["occasions"], entry["windows_per_member"], entry["kept"])
                              for tag, entry in item["entries"].items()},
                             {"i4": (4, 8, False), "i8": (8, 4, False), "i16": (16, 2, False), "i32": (32, 1, True)})
            self.assertEqual([entry["snapshot_interval_s"] for entry in item["entries"].values()], [0.02, 0.04, 0.08, 0.32])
            self.assertEqual(len({entry["spec_sha256"] for entry in item["entries"].values()}), 4)
        probe = tool.resolve(None, Path("no-such-directory"), probe=True)[0]
        self.assertEqual(probe["mode"], "probe")
        self.assertEqual(tool.binding_of(plan), tool.binding_of(probe))
        self.assertNotEqual(plan["sha256"], probe["sha256"])

    @unittest.skipIf(np is None, "the plan of the step forms the windows of the chain, with NumPy")
    def test_the_plan_of_the_tree_holds_the_rule_of_a_blocked_entry_and_is_not_that_of_the_first_job(self):
        # The first job of the step ran on the Spark on 2026-12-11 under the plan 222c1a6f0868f643, which did not
        # hold the rule, and it recorded a run that failed on the device as a blocked cell. The rule is a part of
        # the plan since, so the job of record has a directory of its own and the first one is cited by nothing.
        # The study has the bytes of that day: an input of a plan hash is not edited once a job has run (rule 17).
        plan = tool.resolve()[0]
        self.assertEqual(plan["blocked_by"], list(sw.BLOCKED_BY))
        self.assertEqual(plan["study"]["sha256"][:16], "49a936914dce4ca3")
        self.assertNotEqual(plan["sha256"][:16], "222c1a6f0868f643")
        self.assertNotEqual(tool.default_job(plan).name, "i08-sweep-222c1a6f0868f643")
        # The rule is hashed with the plan: a plan without it is another plan. When the correction was built, the
        # plan of the tree without this one field hashed to that of the first job; the case does not pin that,
        # since a hash that is computed from the tree is no assertion for a later tree (rule 15).
        without = {key: value for key, value in plan.items() if key not in ("sha256", "blocked_by")}
        self.assertNotEqual(sb.sha256_of(without), plan["sha256"])

    def test_the_gate_file_of_i08_names_the_modules_of_the_half_step_and_no_suite(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["schema"], gate["index"], gate["selector"]), ("ws-gate/v1", "I-08", "srs_sdk_baseline"))
        for module in ("tests/unit/test_srs_sweep.py", "tests/unit/test_srs_sweep_sdk.py",
                       "tests/unit/test_srs_sweep_driver.py"):
            self.assertIn(module, gate["unit"])
            self.assertTrue((ROOT / module).is_file(), module)
        self.assertEqual((gate["build"], gate["built"], gate["deployed"], gate["accepts"]),
                         ([], False, False, "BUILD ACCEPTED"))
        self.assertIn("I-08.5", gate["title"])
        self.assertIn("I-08.5", gate["closes"])
        self.assertNotIn("demonstration suite", gate["closes"])

    def test_every_file_of_the_step_is_ascii_and_names_no_coauthor(self):
        for name in NEW_FILES + AMENDED:
            data = (ROOT / name).read_bytes()
            # The page at the top is the owner's prose since 2026-12-22: UTF-8 there, ASCII in every other file.
            if name == "README.md":
                data.decode("utf-8")
            else:
                self.assertTrue(data.isascii(), name)
            self.assertNotIn(b"Co-authored" + b"-by", data, name)

    def test_the_step_edits_no_file_of_the_demonstration_and_adds_no_test_to_its_suite(self):
        baseline = json.loads((ROOT / "experiments/demo/baseline.json").read_text(encoding="ascii"))
        for group in (baseline["shared"], baseline["frozen"], baseline["native"]["files"]):
            self.assertFalse(set(NEW_FILES + AMENDED) & set(group))
        suites = json.loads((ROOT / "tests/suites.json").read_text(encoding="ascii"))
        self.assertNotIn("test_srs_sweep", json.dumps(suites))

    def test_the_configuration_of_the_driver_names_the_study_and_the_counts_of_the_half_step(self):
        config = driver.load_config(CONFIG)
        self.assertEqual(config["sweep"], {"study": "experiments/infocom_ws/baseline/sweep.json"})
        half = config["expect"]["sweep"]
        self.assertEqual(half["windows_per_member"], WINDOWS)
        self.assertEqual(half["negatives"], {tag: 128 * per for tag, per in WINDOWS.items()})
        # The alerts that the two targets allow, as the checker counts them from the windows.
        for tag, count in half["negatives"].items():
            targets = sw.targets_of(count, {"alerts": 5, "of": 128})
            self.assertEqual((half["allowed"]["entry"][tag], half["allowed"]["common"][tag]),
                             (targets["entry"]["allowed"], targets["common"]["allowed"]))
        self.assertEqual(driver.load_config(CHECK_CONFIG)["mode"], "probe")
        with tempfile.TemporaryDirectory() as temp:
            without = json.loads(CONFIG.read_text(encoding="ascii"))
            del without["sweep"]
            path = Path(temp) / "config.json"
            path.write_text(json.dumps(without), encoding="ascii")
            status, said = run_driver(["--config", path, "--plan"])
        self.assertEqual(status, 2)
        self.assertIn("is no integration-config/srs_sdk_baseline/v1 object", said)

    def test_the_planned_cells_of_the_half_step_are_pairs_that_vary_the_chain_at_one_interval(self):
        cells = {cell["id"]: cell for cell in driver.cell_lines("experiments/infocom_ws")}
        planned = sw.planned_cells(cells.values())
        self.assertEqual(len(planned), 12)
        for name, cell in planned.items():
            count = cell["factors"]["interval_occasions"]
            self.assertIn(count, (4, 8, 16))
            self.assertIn(f"-i{count}-", name)
            self.assertEqual(cell["built_in"], ["I-08.5"])
            if cell["run"]["axes"]["chain"] == sb.CHAIN_SDK:
                other = cells[cell["paired_with"]]
                self.assertEqual((other["factors"], other["run"]["axes"]["chain"]), (cell["factors"], sb.CHAIN_PROJECT))
                self.assertEqual(cell["chain_settings"], {"arm": "at_point"})
        self.assertEqual(len(sb.planned_cells(cells.values())), 6)


@unittest.skipIf(np is None, "the job needs NumPy and the trainer of Sprint 3.4")
class JobTests(unittest.TestCase):
    """Both modes of the driver and the two jobs between them, behind the doubles."""

    @classmethod
    def setUpClass(cls):
        cls.kept = below.kept_job(per_trajectory=2, trajectories=3, periods=32)
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.restore = double.install(base, cls.root)
        cls.parent_path, _ = below.study_of(cls.root, cls.kept, occasions=32)
        cls.parent_plan = base.resolve(cls.parent_path)[0]
        entries = base.read_json(cls.kept[1] / "ota_100mhz" / "entries.json")["entries"]
        cls.negatives = sum(row["group"] == "validation" for row in entries)
        cls.common = {"alerts": sb.sc.rule_point(cls.negatives)["allowed"], "of": cls.negatives}
        cls.study_path, _ = double.study_of(cls.root, cls.parent_path, cls.parent_plan, common_target=cls.common)
        cls.configs = {mode: cls.config(mode) for mode in driver.MODES}
        cls.check_out = cls.root / "check" / "srs_sdk_baseline"
        cls.check_status, cls.check_said = run_driver(["--config", cls.configs["probe"], "--source", cls.kept[1],
                                                       "--output-dir", cls.check_out])
        cls.job_below = cls.root / "job"
        cls.job, cls.job_status, cls.plan = cls.root / "sweep", None, None
        if (cls.check_out / "cost.json").is_file() and (cls.check_out / "sweep_cost.json").is_file():
            plan, study, _ = base.resolve(cls.parent_path)
            base.run(plan, study, cls.job_below, cls.kept[1], host_held=True,
                     cost=base.read_json(cls.check_out / "cost.json"), say=lambda text: None)
            cls.plan, cls.study, cls.parent, cls.source, _ = tool.resolve(cls.study_path, cls.job_below)
            cls.cost = base.read_json(cls.check_out / "sweep_cost.json")
            cls.said = []
            # The tree of a unit case is whatever its host holds: the sandbox and the quick check run on an applied
            # patch, the gate on a commit. The start is recorded as it is, and a case of its own holds the refusal.
            cls.job_status = tool.run(cls.plan, cls.study, cls.parent, cls.job, cls.source, host_held=True, cost=cls.cost,
                                      say=cls.said.append, uncommitted=True)
        cls.gate_out = cls.root / "gate" / "srs_sdk_baseline"
        cls.gate_status, cls.gate_said = run_driver(["--config", cls.configs["baseline"], "--source", cls.kept[1],
                                                     "--job", cls.job_below, "--sweep-job", cls.job, "--output-dir",
                                                     cls.gate_out])

    @classmethod
    def tearDownClass(cls):
        cls.restore()
        cls.temporary.cleanup()

    @classmethod
    def config(cls, mode):
        """The configuration of the tree for the stand-in of the kept job: its counts in the place of those of the sets."""
        config = json.loads(CONFIG.read_text(encoding="ascii"))
        config.update(mode=mode, study=str(cls.parent_path), sweep={"study": str(cls.study_path)})
        negatives = cls.negatives
        config["expect"].update(interval_negatives=negatives, alerts_allowed=sb.sc.rule_point(negatives)["allowed"],
                                window_negatives=4 * negatives)
        config["expect"]["sweep"].update(
            negatives={tag: per * negatives for tag, per in WINDOWS.items()},
            allowed={"entry": {tag: sb.sc.rule_point(per * negatives)["allowed"] for tag, per in WINDOWS.items()},
                     "common": {tag: per * cls.common["alerts"] for tag, per in WINDOWS.items()}})
        path = cls.root / f"config-{mode}.json"
        path.write_text(json.dumps(config), encoding="ascii")
        return path

    def setUp(self):
        self.assertEqual(self.job_status, 0, self.check_said)

    def copy_of(self, name, what=None):
        """A copy of the job of the half step, or of the job of I-08, that a case may change."""
        target = self.root / name
        shutil.copytree(what or self.job, target)
        return target

    def gate(self, name, job=None, below_job=None):
        return run_driver(["--config", self.configs["baseline"], "--source", self.kept[1], "--job",
                           below_job or self.job_below, "--sweep-job", job or self.job, "--output-dir",
                           self.root / name / "srs_sdk_baseline"])

    def fresh(self, name, **arguments):
        """A job of the half step in a directory of its own, on one cell: (status or the reason of its stop, directory)."""
        job = self.root / name
        arguments.setdefault("only_cells", ["demo_20mhz"])
        try:
            arguments.setdefault("uncommitted", True)
            arguments.setdefault("say", lambda text: None)
            return tool.run(self.plan, self.study, self.parent, job, arguments.pop("source", self.source), host_held=True,
                            cost=self.cost, **arguments), job
        except tool.JobError as error:
            return str(error), job

    # ---------------------------------------------------------------- the three parts
    def test_the_quick_check_runs_both_quick_jobs_and_writes_what_each_job_costs(self):
        self.assertEqual(self.check_status, 0, self.check_said)
        grade = base.read_json(self.check_out / "grade.json")
        self.assertEqual((grade["mode"], grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks_failed"],
                          grade["hardware_gate"]), ("probe", "pass", 10, 10, 0, "closed"))
        cost = base.read_json(self.check_out / "sweep_cost.json")
        self.assertEqual((cost["schema"], cost["index"], cost["job"]["plan_sha256"], cost["job"]["binding_sha256"]),
                         (tool.COST_SCHEMA, "I-08.5", self.plan["sha256"], tool.binding_of(self.plan)))
        for item in cost["cells"].values():
            # A run on two sizes at the longest decided entry: the start of a run is no rate (rule 23).
            self.assertEqual(item["measured"]["fit"], "a line through 2 runs of 2 sizes")
            self.assertEqual([run["windows"] for run in item["measured"]["runs"]], [8, 4])
            # The quick job asked the SDK at every entry: the two that it refused cost the job one run each, and the
            # entry that it decides on costs two searches and the target-present trace at both values (rule 16).
            self.assertEqual(item["refused_in_the_quick_job"], ["i4", "i8"])
            self.assertEqual(item["runs_of_the_sdk_at_most"], 2 + (2 * (2 + 6) + 2))
        self.assertTrue((self.check_out / "sweep" / tool.RECORD_FILE).is_file())
        lines = lines_of(self.check_out)
        self.assertTrue(any(line.startswith("PASS  I-08.5 sweep_job quick job") for line in lines))
        self.assertIn("python scripts/run_srs_sweep.py run --cost", "\n".join(lines))
        self.assertTrue(any(line.startswith("PASS  I-08 cost written") for line in lines))

    def test_the_job_starts_with_the_cost_of_the_quick_check_of_this_tree(self):
        def start(name, **arguments):
            return refused(lambda: tool.run(self.plan, self.study, self.parent, self.root / name, self.source,
                                            host_held=True, say=lambda text: None, **arguments))

        self.assertIn("starts with the cost that the quick check of this tree wrote", start("no-cost"))
        self.assertIn("the cost was written for the study",
                      start("other-cost", cost=dict(self.cost, job={"binding_sha256": "0" * 64})))
        self.assertIn("is no srs-sweep-cost/v1 record",
                      start("cost-of-i08", cost=base.read_json(self.check_out / "cost.json")))
        self.assertIn("--approved-by NAME", start("above", cost=dict(self.cost, hours=9.0)))
        self.assertFalse((self.root / "no-cost").exists() or (self.root / "above").exists())

    def test_the_gate_reads_both_jobs_and_accepts_the_half_step_with_the_step(self):
        self.assertEqual(self.gate_status, 0, self.gate_said)
        grade = base.read_json(self.gate_out / "grade.json")
        self.assertEqual((grade["mode"], grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks_failed"]),
                         ("baseline", "pass", 8, 8, 0))
        self.assertEqual((grade["half_step"]["index"], grade["half_step"]["plan_sha256"]), ("I-08.5", self.plan["sha256"]))
        self.assertIn("at every entry of the sweep of I-08.5", grade["acceptance"])
        for name in (tool.RECORD_FILE, f"sweep_{tool.REGISTRY_FILE}", base.RECORD_FILE, "manifest.json"):
            self.assertTrue((self.gate_out / name).is_file(), name)
        self.assertEqual(base.read_json(self.gate_out / tool.RECORD_FILE), base.read_json(self.job / tool.RECORD_FILE))
        lines = lines_of(self.gate_out)
        self.assertTrue(all(line.isascii() and line.isprintable() for line in lines))
        by_check = {line.split(": ")[0]: line for line in lines if line.startswith(("PASS", "FAIL"))}
        for cell in ("demo_20mhz", "ota_100mhz"):
            self.assertIn("0 differ in the job and 0 at the commit of this gate",
                          by_check[f"PASS  I-08.5 sweep_records {cell} read as written"])
            for tag in ("i4", "i8"):
                line = by_check[f"PASS  I-08.5 sweep_records {cell} {tag} released chain"]
                self.assertIn("a blocked cell with the reason that a run showed", line)
                self.assertIn("wrapped axis 0 has length", line)
                self.assertIn("which is what the message names", line)
            self.assertIn("as read at the pin", by_check[f"PASS  I-08.5 sweep_records {cell} i16 released chain"])
            self.assertIn("corrections phase band_xcorr_common, timing_advance per_slot",
                          by_check[f"PASS  I-08.5 sweep_records {cell} i16 released chain"])
            self.assertIn("names it, and no target-present record of the entry was read before it",
                          by_check[f"PASS  I-08.5 sweep_records {cell} i16 released chain"])
            decisions = by_check[f"PASS  I-08.5 sweep_records {cell} i16 decisions"]
            for target in sw.TARGETS:
                self.assertIn(f"at the target {target}, cfar.pfa", decisions)
            self.assertEqual(decisions.count(" 0 of "), 2)
            self.assertIn("No figure of the diagnostic of that step is an expectation here",
                          by_check[f"PASS  I-08.5 sweep_records {cell} i32 against the job of I-08"])
            for tag in ("i16", "i32"):
                placed = by_check[f"PASS  I-08.5 sweep_records {cell} {tag} alerts at the target"]
                self.assertIn("counted again from the decisions and from the places", placed)
                self.assertIn("which stands in for the control without the phase compensation of the SDK", placed)
            for tag in ("i4", "i8"):
                self.assertNotIn(f"PASS  I-08.5 sweep_records {cell} {tag} alerts at the target", by_check)
        # No line was cut: the driver holds a line to 1,200 letters, and a cut line would lose its last statement.
        self.assertTrue(all(len(line) < 1200 for line in lines if "I-08.5" in line),
                        max((len(line) for line in lines if "I-08.5" in line), default=0))
        for what in ("a pair whose arms differ in occasions", "a head that names the record of another entry",
                     "a row that states alerts at the target without the resolution it was held to",
                     "an entry whose threshold was searched on a target-present window"):
            self.assertIn("refused: ", by_check[f"PASS  I-08.5 sweep_refusals {what}"])
        notes = [line for line in lines if line.startswith("NOTE  I-08.5 sweep_records")]
        # One line for each entry of each cell and one for each chain at the common target: a summary holds 80 lines.
        self.assertEqual(len(notes), 2 * (4 + 2))
        self.assertTrue(any("stand side by side and are never pooled" in line for line in notes))
        self.assertTrue(any("which grade nothing" in line for line in notes))
        self.assertTrue(any("i4, 20 ms: at the target entry" in line and "the released chain is blocked" in line
                            and "no pair" in line for line in notes))
        # The half step does not move a line of the step it stands behind.
        self.assertIn("PASS  I-08 records ota_100mhz read as written", by_check)

    def test_a_job_that_started_on_an_uncommitted_tree_is_named_by_the_gate(self):
        known = base.read_json(self.job / "job.json")
        self.assertIn("tree_committed", known)
        self.assertEqual(known["commit"], driver.gate_commit())
        self.assertIsInstance(known["tree_changes"], list)
        job = self.copy_of("uncommitted")
        # As the first job of the step started on the Spark: at the commit of the step, beside one untracked file.
        changed = dict(known, tree_committed=False, tree_changes=["?? quick.zip"], commit="0" * 40)
        (job / "job.json").write_text(json.dumps(changed), encoding="ascii")
        status, said = self.gate("gate-uncommitted", job)
        self.assertEqual(status, 0, said)
        notes = [line for line in said.splitlines() if line.startswith("NOTE  I-08.5 sweep_job")]
        if driver.gate_commit() is not None:
            self.assertTrue(any("was created at the commit 0000000 and the gate runs at" in line for line in notes), notes)
        self.assertTrue(any("started on a tree that held changes or files that are in no commit: ?? quick.zip" in line
                            and "whether they are a part of what ran is not recorded (rule 27)" in line
                            for line in notes), notes)

    def test_a_job_of_record_does_not_start_on_a_tree_that_is_not_committed(self):
        kept = tool.tree_state
        lines = []
        try:
            tool.tree_state = lambda: ("a" * 40, False, ["?? quick.zip"])
            status, job = self.fresh("dirty", only_stages=["read"], uncommitted=False)
            self.assertIn("the tree holds changes or files that are in no commit: ?? quick.zip", status)
            self.assertIn("nothing was written", status)
            self.assertIn("--uncommitted", status)
            self.assertFalse(job.exists())
            # Told to, it starts, and its record says what the tree held.
            status, job = self.fresh("dirty", only_stages=["read"], uncommitted=True, say=lines.append)
            self.assertEqual(status, 1)
            known = base.read_json(job / "job.json")
            self.assertEqual((known["commit"], known["tree_committed"], known["tree_changes"]),
                             ("a" * 40, False, ["?? quick.zip"]))
            self.assertTrue(any("NOTE the job starts on a tree with changes or files that are in no commit: ?? quick.zip"
                                in line for line in lines), lines)
            # A committed tree needs no word.
            tool.tree_state = lambda: ("b" * 40, True, [])
            status, job = self.fresh("clean", only_stages=["read"], uncommitted=False)
            self.assertEqual(status, 1)
            self.assertEqual(base.read_json(job / "job.json")["tree_committed"], True)
        finally:
            tool.tree_state = kept

    # ---------------------------------------------------------------- a failed run is no blocked cell (rule 33)
    def test_a_run_that_fails_on_the_device_stops_the_job_and_blocks_nothing(self):
        # What happened to the first job on the Spark: the first run of the entry of 16 occasions at demo_20mhz ended
        # with an error of the device. That job froze the entry as a blocked cell. This one stops.
        double.FAIL[16] = 1
        try:
            status, job = self.fresh("device", only_stages=["read", "point"])
        finally:
            double.FAIL.clear()
        self.assertIsInstance(status, str)
        self.assertIn("demo_20mhz i16: the run search-1.00e-12 of the SDK's command failed, with status 1", status)
        self.assertIn(double.DEVICE_ERROR, status)
        self.assertIn("is no answer of the SDK about its configuration or its intervals", status)
        self.assertIn("nothing was frozen (rule 33)", status)
        self.assertIn("this run is then made once more", status)
        out = job / "demo_20mhz"
        self.assertFalse((out / "entries" / "i16" / tool.ENTRY_FILE).exists())
        self.assertFalse((out / "point.json").exists())
        # The entries that the SDK answered before it are frozen, each by its answer.
        for tag in ("i4", "i8"):
            record = sw.check_entry(base.read_json(out / "entries" / tag / tool.ENTRY_FILE))
            self.assertEqual((record["state"], record["blocked_by"]), ("blocked", "refusal_of_the_configuration"))
        # The failed attempt stays beside the next one, with its log and its record.
        aside = out / "runs" / "i16" / "search-1.00e-12.failed-1"
        self.assertIn("set aside as", status)
        self.assertIn("search-1.00e-12.failed-1", status)
        self.assertTrue((aside / "sdk.log").is_file())
        failed = base.read_json(aside / "run.json")
        self.assertEqual((failed["status"], failed["last_line"], failed["failed"], failed["results"]),
                         (1, double.DEVICE_ERROR, True, None))
        self.assertFalse((out / "runs" / "i16" / "search-1.00e-12").exists())
        # The next start makes the run once more, and the entry is decided as the SDK decides it.
        status, _ = self.fresh("device", only_stages=["read", "point"])
        self.assertEqual(status, 1)
        record = sw.check_entry(base.read_json(out / "entries" / "i16" / tool.ENTRY_FILE))
        self.assertEqual((record["state"], record["blocked_by"]), ("decided", None))
        self.assertTrue((aside / "sdk.log").is_file())
        self.assertEqual(base.read_json(out / "point.json")["entries"]["i16"]["state"], "decided")

    def test_a_run_that_fails_twice_stops_the_job_twice_and_keeps_both_attempts(self):
        double.FAIL[16] = 2
        try:
            first, job = self.fresh("device-twice", only_stages=["read", "point"])
            second, _ = self.fresh("device-twice", only_stages=["read", "point"])
        finally:
            double.FAIL.clear()
        self.assertIn("search-1.00e-12.failed-1", first)
        self.assertIn("search-1.00e-12.failed-2", second)
        runs = job / "demo_20mhz" / "runs" / "i16"
        self.assertEqual(sorted(path.name for path in runs.iterdir() if path.is_dir()),
                         ["search-1.00e-12.failed-1", "search-1.00e-12.failed-2"])
        self.assertFalse((job / "demo_20mhz" / "entries" / "i16").exists())

    def test_a_blocked_cell_that_rests_on_a_failed_run_fails_the_gate(self):
        # The record that the first job of the step froze on the Spark, seeded into a job that is whole: an entry
        # blocked with the error of the device as the message of its run.
        job = self.copy_of("failed-run")
        path = job / "demo_20mhz" / "entries" / "i4" / tool.ENTRY_FILE
        record = base.read_json(path)
        record["reason"] = ("the SDK's own command decided on no window of this entry and ended with status 1: "
                            f"{double.DEVICE_ERROR!r}")
        record["window"].update(refusal=None, as_read_at_the_pin=None)
        record["blocked_by"] = None
        record["sha256"] = sb.sha256_of({key: value for key, value in record.items() if key != "sha256"})
        path.write_text(json.dumps(record), encoding="ascii")
        status, said = self.gate("gate-failed-run", job)
        self.assertEqual(status, 1, said)
        self.assertIn("FAIL  I-08.5 sweep_records demo_20mhz i4 released chain: the entry i4 at demo_20mhz is blocked, and "
                      "the message of its run is no answer of the SDK about its configuration or its intervals", said)
        self.assertIn("PASS  I-08.5 sweep_records ota_100mhz i4 released chain", said)
        self.assertIn("PASS  I-08.5 sweep_records demo_20mhz i8 released chain", said)

    def test_the_rule_of_a_blocked_entry_is_a_part_of_the_plan_of_a_job(self):
        self.assertEqual(self.plan["blocked_by"], ["refusal_of_the_configuration", "no_interval_formed"])
        self.assertEqual(base.read_json(self.job / "job.json")["plan"]["blocked_by"], list(sw.BLOCKED_BY))

    # ---------------------------------------------------------------- what the records hold
    def test_the_record_holds_what_the_card_accepts(self):
        record = sw.check_record(base.read_json(self.job / tool.RECORD_FILE))
        self.assertEqual((record["index"], record["family"], record["common_target"]), ("I-08.5", "F4", self.common))
        self.assertEqual(record["stated_cell"], {"cell": "ota_100mhz", "beside_it_and_never_pooled": ["demo_20mhz"]})
        self.assertEqual(record["corrections"], {"phase": "band_xcorr_common", "timing_advance": "per_slot"})
        for name, cell in record["cells"].items():
            entries = {entry["tag"]: entry for entry in cell["entries"]}
            self.assertEqual(list(entries), ["i4", "i8", "i16", "i32"])
            self.assertEqual({tag: entry["baseline"]["state"] for tag, entry in entries.items()},
                             {"i4": "blocked", "i8": "blocked", "i16": "decided", "i32": "kept"})
            for tag, wanted in (("i4", (8, 17)), ("i8", (16, 19))):
                base_ = entries[tag]["baseline"]
                self.assertIn(f"wrapped axis 0 has length {wanted[0]}, but the training window needs at least "
                              f"{wanted[1]} samples", base_["reason"])
                self.assertEqual(base_["pfa"], {"entry": None, "common": None})
                self.assertTrue(base_["window"]["as_read_at_the_pin"])
                self.assertEqual(base_["blocked_by"], "refusal_of_the_configuration")
            decided = entries["i16"]["baseline"]
            self.assertIsNone(decided["blocked_by"])
            self.assertEqual(sorted(decided["pfa"]), ["common", "entry"])
            self.assertTrue(all(decided["pfa"].values()))
            self.assertEqual(decided["window"]["stated_by_the_sdk"], {"guard_cells": 6, "training_cells": 6,
                                                                       "grouping_cells": 1})
            self.assertEqual(decided["corrections"], record["corrections"])
            self.assertAlmostEqual(decided["resolution"]["doppler_hz"], 24.75, places=2)
            kept = base.read_json(self.job_below / name / "at_point.json")
            self.assertEqual(entries["i32"]["baseline"]["record_sha256"], kept["sha256"])
            self.assertEqual(entries["i32"]["targets_stated"], ["entry", "common"])
            self.assertEqual({tag: entry["chain"]["kept"] for tag, entry in entries.items()},
                             {"i4": False, "i8": False, "i16": False, "i32": True})
            self.assertEqual([entry["acquisition"]["occasions"] for entry in cell["entries"]], [4, 8, 16, 32])
            self.assertTrue(all(entry["acquisition"]["window_ms"] > 0 for entry in cell["entries"]))
            rows = {row["id"]: row for row in cell["rows"]}
            self.assertEqual(len(rows), 16)
            for tag, per in WINDOWS.items():
                for target in sw.TARGETS:
                    sdk = rows[sw.row_id(name, tag, target, sw.CHAIN_SDK)]
                    project = rows[sw.row_id(name, tag, target, sw.CHAIN_PROJECT)]
                    self.assertEqual(sdk["baseline_record_sha256"], entries[tag]["baseline"]["record_sha256"])
                    self.assertEqual(project["baseline_record_sha256"], entries[tag]["baseline"]["record_sha256"])
                    self.assertIn(entries[tag]["baseline"]["record_sha256"][:16], project["made_of"]["head_id"])
                    self.assertEqual(sdk["state"], "blocked" if tag in ("i4", "i8") else "decided")
                    self.assertEqual(project["cells"], [sw.cell_id(name, tag, sw.CHAIN_PROJECT, tag == "i32")])
                    if project["state"] == "decided":
                        tally = project["detection"]
                        self.assertEqual(tally["target_present"]["of"], per * self.negatives)
                        self.assertEqual(project["floor"]["kind"], "reported")
                        self.assertEqual(project["separation"]["of"], tally["target_present"]["eligible"])
                    if sdk["state"] == "decided":
                        placed = sdk["at_target"]
                        self.assertEqual(placed["detected"], sdk["detection"]["target_present"]["detected"])
                        self.assertEqual(placed["at_target"] + placed["off_target"] + placed["no_place"], placed["detected"])
                        self.assertIn("results document of the SDK", placed["resolution"]["stated_in"])
                        self.assertEqual(sdk["operating_point"]["allowed"],
                                         per * self.common["alerts"] if target == "common"
                                         else sb.sc.rule_point(per * self.negatives)["allowed"])
            paired = {(pair["entry"], pair["target"]) for pair in cell["pairs"]}
            self.assertLessEqual(paired, {("i16", "entry"), ("i16", "common"), ("i32", "entry"), ("i32", "common")})
            self.assertGreaterEqual(paired, {("i16", "entry"), ("i16", "common")})
            self.assertEqual({(item["entry"], item["target"]) for item in cell["not_paired"]} & {("i4", "entry"), ("i8", "common")},
                             {("i4", "entry"), ("i8", "common")})
            self.assertEqual(cell["read_as_written"]["decisions"]["differ"], 0)
            self.assertEqual(sorted(cell["summary"]["chains"]), [sb.CHAIN_SDK, sb.CHAIN_PROJECT])
            self.assertEqual(cell["summary"]["chains"][sb.CHAIN_SDK]["entry"]["blocked"], ["i4", "i8"])
        registry = base.read_json(self.job / tool.REGISTRY_FILE)
        self.assertEqual(len(registry["artifacts"]), 8)
        self.assertEqual(len(registry["baselines"]), 8)
        self.assertEqual(sorted({item["built_in"] for item in registry["artifacts"]}), ["I-08", "I-08.5"])

    def test_no_target_present_record_is_read_before_the_freeze_of_its_entry(self):
        for cell in self.plan["cells"]:
            for tag in ("i4", "i8", "i16"):
                record = sw.check_entry(base.read_json(self.job / cell / "entries" / tag / tool.ENTRY_FILE))
                traces = {command[command.index("--capture") + 1] for command in record["commands"]}
                self.assertEqual({Path(path).parent.name for path in traces}, {"negatives"})
                self.assertEqual(Path(next(iter(traces))).parents[3], self.job_below)
                self.assertFalse(record["read_before_the_freeze"]["target_present"])
                self.assertEqual(record["kept_record_sha256"],
                                 base.read_json(self.job_below / cell / "at_point.json")["sha256"])
        status, _ = self.fresh("order", only_stages=["chain"])
        self.assertIn("the stage chain needs the record of the stage read first", status)
        self.assertLess(tool.STAGES.index("point"), tool.STAGES.index("detect"))
        self.assertLess(tool.STAGES.index("point"), tool.STAGES.index("chain"))
        self.assertEqual(tool.STAGES[0], "read")

    def test_the_entry_of_the_job_of_i08_is_read_and_is_run_by_no_command_of_this_job(self):
        for cell in self.plan["cells"]:
            self.assertFalse((self.job / cell / "runs" / "i32").exists())
            self.assertFalse((self.job / cell / "chain" / "fits" / "i32").exists())
            detect = base.read_json(self.job / cell / "detect.json")["entries"]["i32"]
            self.assertTrue(all(item["runs"] is None for item in detect["targets"].values()))
            self.assertEqual(base.read_json(self.job / cell / "rows.json")["against_the_job_of_i08"]["entry"], "i32")
        environment = base.read_json(self.job / tool.ENVIRONMENT_FILE)
        self.assertEqual(environment["files_sha256"], base.read_json(self.job_below / base.VERIFY_FILE)["files"]["sha256"])
        # The SDK's own tests ran in the proof of the job of I-08 and are not run a second time.
        said = "\n".join(self.said)
        self.assertNotIn("tests:", said)
        self.assertIn("isac-sdk imports the", said)

    def test_a_job_resumes_and_runs_nothing_twice(self):
        before = len(double.LAUNCHED)
        lines = []
        status = tool.run(self.plan, self.study, self.parent, self.job, self.source, host_held=True, say=lines.append)
        self.assertEqual(status, 0)
        launched = double.LAUNCHED[before:]
        self.assertEqual(len(launched), 1, launched)  # the probe that holds the environment against its proof
        self.assertEqual(sum(": done (" in line for line in lines), len(tool.STAGES) * len(self.plan["cells"]))
        probe = tool.resolve(self.study_path, self.check_out / "job", probe=True)
        self.assertIn("a changed study runs in a directory of its own", refused(
            lambda: tool.run(probe[0], probe[1], probe[2], self.job, probe[3], host_held=True)))

    def test_a_quick_job_of_i08_is_no_job_that_the_job_of_the_half_step_reads(self):
        with self.assertRaises(tool.JobError) as caught:
            tool.resolve(self.study_path, self.check_out / "job", probe=False)
        self.assertIn("holds a job in the mode 'probe'", str(caught.exception))

    # ---------------------------------------------------------------- the faults of a host
    def test_a_file_of_the_job_of_i08_that_is_not_what_that_job_wrote_stops_the_job(self):
        source = self.copy_of("below-flipped", self.job_below)
        path = source / "demo_20mhz" / "trace" / "negatives" / "srs_iq.trace"
        data = bytearray(path.read_bytes())
        data[len(data) // 2] ^= 1
        path.write_bytes(bytes(data))
        status, job = self.fresh("flipped", source=source, only_stages=["read"])
        self.assertIn("is not the trace that a record of the job of I-08 binds", status)
        self.assertFalse((job / "demo_20mhz" / "read.json").exists())

    def test_a_kept_decision_that_is_not_that_of_the_results_stops_the_job_and_fails_the_gate(self):
        source = self.copy_of("below-decision", self.job_below)
        path = source / "demo_20mhz" / "decisions" / "at_point.jsonl"
        lines = path.read_text(encoding="ascii").splitlines()
        first = json.loads(lines[0])
        first["alert"] = not first["alert"]
        path.write_text("\n".join([json.dumps(first, sort_keys=True)] + lines[1:]) + "\n", encoding="ascii")
        status, _ = self.fresh("decision-below", source=source, only_stages=["read"])
        self.assertIn("is not the decisions that a record of the job of I-08 binds", status)
        # With the hash of the changed file in the record of that job, the count of what differs is what stops it.
        detect = base.read_json(source / "demo_20mhz" / "detect.json")
        detect["arms"]["at_point"]["decisions"]["sha256"] = base.digest(path)
        (source / "demo_20mhz" / "detect.json").write_text(json.dumps(detect), encoding="ascii")
        status, _ = self.fresh("decision-below-2", source=source, only_stages=["read"])
        self.assertIn("1 of 12 decisions of at_point formed again", status)
        self.assertIn("this tree does not read that job as it was written", status)
        status, said = self.gate("gate-decision-below", below_job=source)
        self.assertEqual(status, 1, said)
        self.assertIn("FAIL  I-08.5 sweep_records demo_20mhz read as written", said)
        self.assertIn("PASS  I-08.5 sweep_records ota_100mhz read as written", said)

    def test_an_environment_that_changed_since_its_proof_stops_the_job_and_fails_the_gate(self):
        path = below.Sdk(self.parent).export / "src" / "aerial_isac" / "pipeline" / "detection.py"
        kept = path.read_bytes()
        try:
            path.write_bytes(kept.replace(b"1e-6", b"1e-5"))
            status, job = self.fresh("environment")
            self.assertIn("imports other files now than the job of I-08 verified", status)
            self.assertFalse((job / tool.ENVIRONMENT_FILE).exists())
            self.assertFalse((job / "demo_20mhz").exists())
            status, said = self.gate("gate-environment")
            self.assertEqual(status, 1, said)
            self.assertIn("FAIL  I-08.5 sweep_records environment", said)
        finally:
            path.write_bytes(kept)

    def test_a_record_of_an_entry_that_was_edited_fails_its_check(self):
        job = self.copy_of("edited")
        path = job / "ota_100mhz" / "entries" / "i16" / tool.ENTRY_FILE
        record = base.read_json(path)
        record["pfa"]["entry"] = "9.00e-01"
        path.write_text(json.dumps(record), encoding="ascii")
        status, said = self.gate("gate-edited", job)
        self.assertEqual(status, 1, said)
        self.assertIn("FAIL  I-08.5 sweep_records ota_100mhz i16 released chain: the entry i16 at ota_100mhz: the record "
                      "does not have the hash it names", said)
        self.assertIn("PASS  I-08.5 sweep_records demo_20mhz i16 released chain", said)

    def test_a_decision_that_is_not_that_of_the_results_fails_its_check(self):
        job = self.copy_of("decision")
        path = job / "demo_20mhz" / "decisions" / "i16-entry.jsonl"
        lines = path.read_text(encoding="ascii").splitlines()
        first = json.loads(lines[0])
        first["alert"] = not first["alert"]
        path.write_text("\n".join([json.dumps(first, sort_keys=True)] + lines[1:]) + "\n", encoding="ascii")
        status, said = self.gate("gate-decision", job)
        self.assertEqual(status, 1, said)
        self.assertIn("FAIL  I-08.5 sweep_records demo_20mhz i16 decisions", said)
        self.assertIn("at the target entry, cfar.pfa", said)
        self.assertIn(" 1 of 24 differ", said)
        self.assertIn("PASS  I-08.5 sweep_records ota_100mhz i16 decisions", said)

    def test_a_place_that_was_edited_fails_the_rows_that_were_counted_from_it(self):
        job = self.copy_of("place")
        path = job / "ota_100mhz" / "places" / "i16.jsonl"
        lines = [json.loads(text) for text in path.read_text(encoding="ascii").splitlines()]
        lines[0]["place"] = dict(lines[0]["place"], delay_ns=lines[0]["place"]["delay_ns"] + 500.0)
        path.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in lines), encoding="ascii")
        status, said = self.gate("gate-place", job)
        self.assertEqual(status, 1, said)
        self.assertIn("FAIL  I-08.5 sweep_records ota_100mhz rows", said)
        self.assertIn("are not the files that their records bind", said)

    def test_a_correction_that_the_study_did_not_declare_stops_the_job(self):
        kept = double.CORRECTIONS["phase"]["mode"]
        double.CORRECTIONS["phase"]["mode"] = "none"
        try:
            status, job = self.fresh("correction", only_stages=["read", "point"])
        finally:
            double.CORRECTIONS["phase"]["mode"] = kept
        self.assertIn("names the correction phase in the mode 'none', and the study declares 'band_xcorr_common'", status)
        self.assertIn("rule 28", status)
        self.assertFalse((job / "demo_20mhz" / "entries" / "i16" / tool.ENTRY_FILE).exists())

    def test_an_entry_that_the_sdk_decides_on_is_a_pair_and_one_that_it_refuses_is_none(self):
        double.ACCEPT.update({4, 8})
        try:
            status, job = self.fresh("accepted")
        finally:
            double.ACCEPT.clear()
        self.assertEqual(status, 1)  # one cell of two: the record of the step waits for the other
        rows = base.read_json(job / "demo_20mhz" / "rows.json")
        self.assertEqual({entry["tag"]: entry["baseline"]["state"] for entry in rows["entries"]},
                         {"i4": "decided", "i8": "decided", "i16": "decided", "i32": "kept"})
        self.assertGreaterEqual({(pair["entry"], pair["target"]) for pair in rows["pairs"]},
                                {(tag, target) for tag in ("i4", "i8", "i16") for target in sw.TARGETS})
        # The double decided although the configuration refuses the window: the record says that this is not the pin.
        self.assertFalse(rows["entries"][0]["baseline"]["window"]["as_read_at_the_pin"])
        kept = base.read_json(self.job / "demo_20mhz" / "rows.json")
        self.assertFalse({pair["entry"] for pair in kept["pairs"]} & {"i4", "i8"})
        for item in kept["not_paired"]:
            self.assertIn("is blocked and is the arm of no pair", item["reason"])

    def test_a_skipped_window_is_counted_and_is_no_miss(self):
        double.SKIP.add((1, 1))
        try:
            status, job = self.fresh("skipped", only_stages=["read", "point", "detect"])
        finally:
            double.SKIP.clear()
        self.assertEqual(status, 1)
        found = base.read_json(job / "demo_20mhz" / "detect.json")["entries"]["i16"]["targets"]["entry"]["detection"]
        windows = 2 * self.negatives
        for side, keys in (("target_present", ("detected", "missed")), ("target_absent", ("alerts", "quiet"))):
            self.assertEqual((found[side]["of"], found[side]["skipped"], found[side]["eligible"]),
                             (windows, 1, windows - 1))
            self.assertEqual(sum(found[side][key] for key in keys), windows - 1)
        record = base.read_json(job / "demo_20mhz" / "entries" / "i16" / tool.ENTRY_FILE)
        self.assertEqual(record["operating_points"]["entry"]["skipped"], 1)


if __name__ == "__main__":
    unittest.main()
