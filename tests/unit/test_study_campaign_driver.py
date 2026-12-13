"""Unit gate of the driver of implementation index I-16 (selector study_campaign): python tests/unit/test_study_campaign_driver.py

The driver of make check-i16 and of make accept-i16 (tests/integration/study_campaign.py), which
launches nothing. Its configurations, the gate file and the mode --plan are read as they are.
Its two modes are run on trees of the double tests/unit/ws_collection_double.py: a frozen copy
of the records of protocol W, a rehearsal and a whole collection that the runner itself ran
there, and a double of Git. The acceptance of the step follows an act that is made once, so
the gate is taken through a whole collection here, and through one seeded fault for each
thing it holds (rule 51 of the testing page).

What the configuration of these cases switches off, and the case behind each (line 11 of the
split): the inputs of a unit by hash, which the double replaces because no development host
holds the sets or the kept jobs (the case that names a set that is not traced runs the
function itself); Git, behind the seam Tree of the driver (the class is called on a
directory without Git metadata and on a repository that one case makes); and the host, behind
the site of the double.

No case reads the results of this checkout or the state of the host it runs on.

    python tests/unit/test_study_campaign_driver.py -v
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import collection as col  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import host_state as hs  # noqa: E402
import ws_collection as tool  # noqa: E402
import ws_collection_double as double  # noqa: E402

CONFIG = ROOT / "configs/integration/study_campaign.json"
CHECK = ROOT / "configs/integration/study_campaign_check.json"
GATE = ROOT / "experiments/infocom_ws/gates/i16.json"


def load_driver():
    spec = importlib.util.spec_from_file_location("study_campaign_driver", ROOT / "tests/integration/study_campaign.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Run:
    """One run of the driver on a tree of the double: its status, its lines and its grade."""

    count = 0

    def __init__(self, driver, root, config, site=None, git=None, inputs=double.inputs_by_name, more=()):
        Run.count += 1
        self.out = Path(root) / "results" / "runs" / f"i16-unit-{Run.count:04d}" / "study_campaign"
        said = io.StringIO()
        arguments = ["--config", str(config), "--output-dir", str(self.out), *more]
        with contextlib.redirect_stdout(said), contextlib.ExitStack() as stack:
            if inputs is not None:
                stack.enter_context(mock.patch.object(cp, "inputs_of", inputs))
            self.status = driver.main(arguments, root=root, site=site or double.Site(), tree=git or double.Git(root))
        self.text = said.getvalue()
        self.lines = self.text.splitlines()
        self.grade = json.loads((self.out / "grade.json").read_text())
        self.failed = sorted((item["case"], item["check"]) for item in self.grade["results"] if not item["passed"])

    def line(self, case, check):
        return next(text for text in self.lines if text[6:].startswith(f"I-16 {case} {check}:"))

    def notes(self, case):
        return [text for text in self.lines if text.startswith(f"NOTE  I-16 {case} ")]


class ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.driver = load_driver()

    def test_the_two_configurations_differ_in_their_mode_alone(self):
        full, check = self.driver.load_config(CONFIG), self.driver.load_config(CHECK)
        self.assertEqual((full["mode"], check["mode"]), ("collected", "ready"))
        self.assertEqual({key: value for key, value in full.items() if key != "mode"},
                         {key: value for key, value in check.items() if key != "mode"})
        self.assertEqual(full["expect"]["cells"], {"cells": 247, "planned": 190, "blocked": 47, "withdrawn": 10})
        self.assertEqual(sum(full["expect"]["held_out_entries"].values()), 2 * (72 + 64 + 16))
        self.assertEqual(self.driver.MODES["ready"][0], self.driver.MODES["collected"][0])
        self.assertEqual(set(self.driver.CASES), set(self.driver.MODES["ready"]) | set(self.driver.MODES["collected"]))

    def test_the_gate_file_names_files_of_this_tree_and_a_gate_that_launches_nothing(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["schema"], gate["index"], gate["selector"]), ("ws-gate/v1", "I-16", col.SELECTOR))
        self.assertEqual(gate["tickets"], ["S9.4"])
        for name in gate["unit"] + [gate["driver"]["script"], gate["driver"]["config"], gate["driver"]["check_config"]]:
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertIn(f"tests/unit/{Path(__file__).name}", gate["unit"])
        # It holds no host, builds nothing, and asks the guard for neither of its checks: the step adds no native file.
        self.assertEqual((gate["driver"]["holds_host"], gate["build"], gate["built"], gate["deployed"]), (False, [], False, False))
        self.assertEqual(gate["accepts"], "ACCEPTED")
        self.assertTrue(GATE.read_bytes().isascii())

    def test_a_configuration_that_is_not_of_this_step_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "config.json"
            config = json.loads(CONFIG.read_text())
            for change, said in (({"index": "I-15"}, "is no integration-config/study_campaign/v1 object"),
                                 ({"mode": "freeze"}, "in a mode of ready, collected"),
                                 ({"records": "experiments/nowhere"}, "holds no campaign/lists.json")):
                path.write_text(json.dumps(dict(config, **change)))
                with self.assertRaisesRegex(self.driver.DriverError, said):
                    self.driver.load_config(path)
            path.write_text(json.dumps(dict(config, expect=dict(config["expect"], hash_sample={"files": 0, "bytes": 1}))))
            with self.assertRaisesRegex(self.driver.DriverError, "hash_sample names how many files"):
                self.driver.load_config(path)

    def test_the_plan_resolves_on_the_tree_as_it_is_and_writes_nothing(self):
        before = sorted(path.name for path in (ROOT / "experiments/infocom_ws").iterdir())
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            status = self.driver.main(["--config", str(CHECK), "--plan"])
        text = said.getvalue()
        self.assertEqual(status, 0, text)
        self.assertIn("PLAN  mode ready: the cases records, tree, inputs, readers, plan", text)
        self.assertIn("PLAN  protocol W version 1, frozen", text)
        self.assertEqual(text.count("PLAN  runner "), 4)
        self.assertIn("the plan resolves; nothing was launched or written", text)
        self.assertEqual(before, sorted(path.name for path in (ROOT / "experiments/infocom_ws").iterdir()))

    def test_the_seam_of_git_answers_none_on_a_directory_without_its_metadata(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree = self.driver.Tree(scratch)
            self.assertFalse(tree.metadata())
            self.assertEqual((tree.changed(), tree.head(), tree.tag_commit("ws-protocol-1"), tree.descends("c" * 40)),
                             (None, None, None, None))
            self.assertIsNone(tree.show("c" * 40, "README.md"))

    def test_the_seam_of_git_reads_a_repository_as_the_driver_asks_it(self):
        # Git itself, on a repository of this case: every other case answers for it through a double.
        if shutil.which("git") is None:
            return    # a host without Git answers None to every question, which the case above holds
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)

            def git(*words):
                subprocess.run(["git", "-C", str(root), "-c", "user.name=unit", "-c", "user.email=unit@example.invalid",
                                "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *words],
                               check=True, capture_output=True)

            git("init", "-q")
            (root / "record.json").write_text("first\n")
            git("add", "record.json")
            git("commit", "-q", "-m", "first")
            git("tag", "-a", "ws-unit-1", "-m", "an annotated tag, as the freeze makes one")
            tree = self.driver.Tree(root)
            first = tree.head()
            self.assertRegex(first, r"^[0-9a-f]{40}$")
            self.assertEqual((tree.tag_commit("ws-unit-1"), tree.tag_commit("no-such-tag")), (first, None))
            self.assertEqual(tree.changed(), [])
            (root / "record.json").write_text("second\n")
            (root / "beside.patch").write_text("a patch that was left in the checkout\n")
            self.assertEqual(sorted(tree.changed()), [" M record.json", "?? beside.patch"])
            (root / "beside.patch").unlink()
            git("commit", "-q", "-a", "-m", "second")
            second = tree.head()
            self.assertNotEqual(second, first)
            # A later commit lies behind the tag, and its files are read at either commit.
            self.assertIs(tree.descends(first), True)
            self.assertEqual((tree.show(first, "record.json"), tree.show(second, "record.json")), (b"first\n", b"second\n"))
            self.assertIsNone(tree.show(first, "no-such-file"))
            self.assertIsNone(tree.show("0" * 40, "record.json"))
            # A checkout at the tag does not lie behind a commit that was made after it.
            git("checkout", "-q", first)
            self.assertIs(tree.descends(second), False)
            self.assertIs(tree.descends(first), True)

    def test_a_seeded_sample_of_an_index_is_the_same_on_every_host_and_stays_within_its_size(self):
        lines = [{"file": f"f{index}", "sha256": f"{(index * 7919) % 97:064x}", "bytes": 10 * (index % 5 + 1)}
                 for index in range(40)]
        first = self.driver.hashed_sample(lines, {"files": 8, "bytes": 10 ** 9})
        self.assertEqual(len(first), 8)
        self.assertEqual(first, self.driver.hashed_sample(list(reversed(lines)), {"files": 8, "bytes": 10 ** 9}))
        small = self.driver.hashed_sample(lines, {"files": 40, "bytes": 100})
        self.assertLessEqual(sum(line["bytes"] for line in small), 100)
        self.assertEqual(len(self.driver.hashed_sample(lines, {"files": 100, "bytes": 10 ** 9})), 40)


class ReadyTests(unittest.TestCase):
    """make check-i16: what a session of the collection would find on a host, before it is started."""

    @classmethod
    def setUpClass(cls):
        cls.driver = load_driver()
        cls.scratch = tempfile.TemporaryDirectory()
        cls.template = double.tree(Path(cls.scratch.name) / "template")
        double.rehearsed(cls.template, hosts=(double.SPARK, double.STATION))

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name) / "tree"
        shutil.copytree(self.template, self.root)

    def run_check(self, **keys):
        return Run(self.driver, self.root, CHECK, **keys)

    def test_a_host_that_is_ready_passes_and_is_told_its_sessions_with_the_seal(self):
        run = self.run_check()
        self.assertEqual((run.status, run.failed), (0, []), run.text)
        self.assertEqual((run.grade["mode"], run.grade["cases"], run.grade["cases_passed"]), ("ready", 5, 5))
        self.assertIn("it accepts nothing", run.grade["acceptance"])
        self.assertIn("the 4 files of the runner have the hashes that the freeze holds of them", run.line("records", "runner"))
        self.assertIn("16 unit(s) of the lists run here", run.line("inputs", "host"))
        self.assertIn("13 unit(s) of the dataset in the order of the list, then one warm-up that is no sample and 9 timed",
                      run.line("plan", "order"))
        seal = double.seal_of(self.root)[:16]
        notes = "\n".join(run.notes("plan"))
        for which in ("dataset", "timed"):
            self.assertIn(f"python scripts/run_workshop.py run --entries held_out --protocol {seal} --list {which}; python "
                          "scripts/ws_collection.py end", notes)
        # The readers are graded on what this host ran. The units of the station are said, and graded on the station.
        self.assertIn("every reader read what the rehearsal of unit-spark left", run.line("readers", "rehearsal"))
        self.assertIn("16 executed unit(s)", run.line("readers", "rehearsal"))
        self.assertIn("2 unit(s) of the record were executed on another host, station-mig_off, station-mig_on",
                      "\n".join(run.notes("readers")))
        inventory = json.loads((run.out / "rehearsal_inventory.json").read_text())
        self.assertEqual(inventory["stage"], "rehearsal")
        self.assertFalse(col.holds_counts(inventory))
        # Nothing of the tree is written, and nothing under the results but the evidence of this run.
        self.assertFalse((self.root / cp.RESULTS_ROOT / "w1").exists())
        self.assertFalse((self.root / double.RECORDS / col.SUMMARY_FILE).exists())

    def test_the_station_is_told_the_units_of_the_state_it_is_in(self):
        run = self.run_check(site=double.Site(double.STATION, "mig_off"), inputs=None)
        self.assertEqual((run.status, run.failed), (0, []), run.text)
        self.assertIn("this host, unit-station, is the host station of the protocol: 2 unit(s)", run.line("inputs", "host"))
        self.assertIn("unit-station is in the state mig_off: a session of the collection is 4 attempt(s) here",
                      run.line("plan", "order"))
        notes = "\n".join(run.notes("plan"))
        self.assertIn("the timed list (station-mig_off)", notes)
        self.assertNotIn("station-mig_on", notes)

    def test_an_input_that_is_not_on_the_host_is_found_before_a_session_and_by_the_function_of_the_runner(self):
        run = self.run_check(inputs=None)
        self.assertEqual(run.failed, [("inputs", "by hash")], run.text)
        line = run.line("inputs", "by hash")
        self.assertIn("unit(s) would be refused before they start", line)
        self.assertIn("pusch-20: the set ws_pusch_20 is not traced on this host", line)

    def test_a_file_of_the_runner_that_changed_behind_the_freeze_fails_until_a_decision_names_it(self):
        path = self.root / "scripts/ws_stage.py"
        path.write_text(path.read_text() + "\n# a repair behind the freeze\n")
        run = self.run_check()
        self.assertEqual(run.failed, [("records", "runner")], run.text)
        self.assertIn("scripts/ws_stage.py has the hash", run.line("records", "runner"))
        self.assertIn("is a decision of the owner, recorded in experiments/infocom_ws/campaign/decisions.json",
                      run.line("records", "runner"))
        record = self.root / double.RECORDS / col.DECISIONS_FILE
        held = json.loads(record.read_text()) if record.is_file() else {"schema": col.DECISIONS_SCHEMA, "decisions": []}
        held["decisions"].append({"decided": "2026-12-14", "by": "Ryan Barker",
                                  "what": "a repair that the group held_out alone showed",
                                  "files": {"scripts/ws_stage.py": cp.file_sha256(path)}})
        double.write(record, held)
        run = self.run_check()
        self.assertEqual(run.failed, [], run.text)
        self.assertIn("or those of a recorded decision of the owner", run.line("records", "runner"))

    def test_a_record_that_left_the_freeze_stops_the_check_as_it_stops_a_session(self):
        levels = self.root / double.RECORDS / cp.DERIVED_FILE
        levels.write_text(levels.read_text().replace('"status": "derived"', '"status":  "derived"'))
        run = self.run_check()
        self.assertEqual(run.failed, [("records", "levels")], run.text)
        self.assertIn("is not the record that the freeze binds", run.line("records", "levels"))
        cells = self.root / double.RECORDS / ws.CELLS_FILE
        cells.write_text(cells.read_text().replace("\n", " \n", 1))
        run = self.run_check()
        self.assertEqual(run.grade["cases_passed"], 0, run.text)
        self.assertIn("cells.jsonl has the hash", run.line("records", "driver"))
        self.assertIn("a changed record is a new version", run.line("records", "driver"))
        self.assertIn(("plan", "records"), run.failed)

    def test_a_checkout_without_the_tag_or_ahead_of_another_tree_fails_and_an_uncommitted_tree_is_said(self):
        run = self.run_check(git=double.Git(self.root, tagged=False))
        self.assertEqual(run.failed, [("tree", "behind the freeze"), ("tree", "tag")], run.text)
        self.assertIn("git pull && git fetch --tags", run.line("tree", "tag"))
        run = self.run_check(git=double.Git(self.root, behind=False))
        self.assertEqual(run.failed, [("tree", "behind the freeze")], run.text)
        run = self.run_check(git=double.Git(self.root, dirty=["?? sprint-i16.patch"]))
        self.assertEqual(run.failed, [], run.text)
        self.assertIn("1 changed or untracked file(s), ?? sprint-i16.patch among them: a session of the collection starts "
                      "on a committed tree", run.notes("tree")[0])

    def test_a_host_that_is_not_quiet_is_told_so_and_is_no_failure_of_the_check(self):
        site = double.Site()
        site.quiet = False
        run = self.run_check(site=site)
        self.assertEqual(run.failed, [], run.text)
        notes = "\n".join(run.notes("plan"))
        self.assertIn("this is no quiet host now (governor:", notes)
        self.assertIn("make quiet from a login over SSH. The dataset list is not timed and is asked for by name", notes)
        self.assertIn("make collect makes that effort itself", notes)
        self.assertIn("one command runs every session of this host from where its record stands", notes)

    def test_a_record_of_a_host_that_a_reader_cannot_read_is_found_on_the_rehearsal_and_stops_no_session(self):
        path = self.root / cp.RESULTS_ROOT / "rehearsal" / "hosts" / double.SPARK / "units" / "srs-20" / "job" \
            / "demo_20mhz" / "replay.json"
        record = json.loads(path.read_text())
        record["backends"] = {name: {"estimated": 64} for name in record["backends"]}
        path.write_text(json.dumps(record))
        run = self.run_check()
        self.assertEqual(run.failed, [("readers", "rehearsal")], run.text)
        line = run.line("readers", "rehearsal")
        self.assertIn("srs-20 step:1:source_stage:demo_20mhz: the record of the stage is not the one that was read", line)
        self.assertIn("KeyError: 'dropped'", line)
        self.assertIn("This stops no session", line)

    def test_a_summary_from_before_a_row_held_its_spread_is_read_with_its_files_of_scores_as_the_freeze_read_it(self):
        # The first quick check on the Spark, 2026-12-13: six decide steps of the first session of its rehearsal were
        # written before a parity row held the spread of its scores, and an arm of the executed estimate was held
        # against nothing. The command record of the runner reads that spread from the files of scores.
        job = self.root / cp.RESULTS_ROOT / "rehearsal" / "hosts" / double.SPARK / "units" / "pusch-20" / "job"
        path = job / "demo_20mhz" / "decide" / "cnn" / "summary.json"
        summary = json.loads(path.read_text())
        self.assertTrue(all(row["spread"] is not None for row in summary["parity"]["rows"]))
        for row in summary["parity"]["rows"]:
            if row["arm"] == "o3":
                row["largest_difference"], row["within"] = 0.05, False      # an executed arm that does not repeat
            del row["spread"]
        path.write_text(json.dumps(summary))
        run = self.run_check()
        self.assertEqual(run.failed, [], run.text)
        notes = "\n".join(run.notes("readers"))
        self.assertIn("parity row(s) of pusch-20 were written before a row held the spread of its scores: it is read from "
                      "their files of scores, as the command record of the runner reads it", notes)
        inventory = json.loads((run.out / "rehearsal_inventory.json").read_text())
        parity = inventory["units"]["pusch-20"]["decided"]["demo_20mhz/cnn"]
        self.assertEqual((parity["parity"]["rows_with_a_spread"], parity["parity_spread"]["not_known"]),
                         (len(summary["parity"]["rows"]), 0))
        self.assertLess(parity["parity"]["over_spread_by_arm"]["o3"], 0.25)
        # Without the file of scores of such a row nothing holds its difference, and the check says which file is gone.
        for scores in sorted((job / "demo_20mhz" / "decide" / "cnn").glob("*-o3-validation.json")):
            scores.unlink()
        run = self.run_check()
        self.assertEqual(run.failed, [("readers", "rehearsal")], run.text)
        self.assertIn("row(s) of its parity hold no spread of their scores, and the files of scores of those rows were not "
                      "read below its directory", run.line("readers", "rehearsal"))

    def test_the_parity_that_the_readers_form_is_set_beside_the_entry_that_the_freeze_bound(self):
        run = self.run_check()
        self.assertFalse(any("as the record of its rehearsal holds it" in text for text in run.notes("readers")))
        content, _ = tool.collect(double.context(self.root, double.Site()), "validation")
        entries = [facts["parity"] for held in content["units"].values() for facts in held["decided"].values()
                   if facts["parity"] and facts["parity"]["compared"] and double.SPARK in held["hosts"]]
        record = self.root / double.RECORDS / cp.REHEARSAL_DIR / f"{double.SPARK}-full_device.json"
        double.write(record, {"parity": entries})
        run = self.run_check()
        self.assertEqual(run.failed, [], run.text)
        self.assertIn(f"the parity of {len(entries)} decide step(s) of this host is formed here as the record of its "
                      "rehearsal holds it in the tree, entry for entry", "\n".join(run.notes("readers")))
        entries[0] = dict(entries[0], largest_difference=1.0)
        double.write(record, {"parity": entries})
        run = self.run_check()
        self.assertEqual(run.failed, [], run.text)
        self.assertIn("is formed here otherwise than the record of its rehearsal holds it", "\n".join(run.notes("readers")))

    def test_the_record_of_another_host_without_its_directories_fails_no_check_of_this_host(self):
        # A rehearsal of the station was taken by its record: its units are not on the reference host.
        shutil.rmtree(self.root / cp.RESULTS_ROOT / "rehearsal" / "hosts" / double.STATION / "units")
        run = self.run_check()
        self.assertEqual(run.failed, [], run.text)
        self.assertIn("every reader read what the rehearsal of unit-spark left", run.line("readers", "rehearsal"))
        # On the station the same tree is graded on the units that the station ran, which are gone here.
        run = self.run_check(site=double.Site(double.STATION, "mig_off"))
        self.assertEqual(run.failed, [("readers", "rehearsal")], run.text)
        self.assertIn("This stops no session", run.line("readers", "rehearsal"))

    def test_a_host_without_a_rehearsal_and_a_set_with_its_counts_are_said(self):
        shutil.rmtree(self.root / cp.RESULTS_ROOT / "rehearsal")
        double.write(self.root / "data/episodes/ws_pusch_20/manifest.json",
                     {"counts": {"by_group": {"training": 360, "validation": 144, "held_out": 72, "reserve": 36}}})
        double.write(self.root / "data/episodes/ws_srs_20/manifest.json",
                     {"counts": {"by_group": {"training": 180, "validation": 128, "held_out": 60, "reserve": 32}}})
        run = self.run_check()
        self.assertEqual(run.failed, [], run.text)
        self.assertIn("this host holds no record of a rehearsal", run.line("readers", "rehearsal"))
        notes = "\n".join(run.notes("inputs"))
        self.assertIn("the set ws_pusch_20: 72 of held_out, 36 of reserve, 360 of training, 144 of validation", notes)
        self.assertIn("reads 72 held-out entries for the first time, and the plan states 72", notes)
        self.assertIn("reads 60 held-out entries for the first time, and the plan states 64: THE TWO DIFFER", notes)

    def test_a_host_without_space_fails_as_the_preflight_of_a_session_would(self):
        site = double.Site()
        site.space = 10 ** 9
        run = self.run_check(site=site)
        self.assertEqual(run.failed, [("inputs", "space")], run.text)
        self.assertIn("a session would not start, or would run out of space after hours", run.line("inputs", "space"))


class CollectedTests(unittest.TestCase):
    """make accept-i16: a whole collection, and one seeded fault for each thing that the gate holds."""

    @classmethod
    def setUpClass(cls):
        cls.driver = load_driver()
        cls.scratch = tempfile.TemporaryDirectory()
        cls.template = double.tree(Path(cls.scratch.name) / "template")
        spark = double.Site(double.SPARK)
        spark.adverse, spark.fail_first, spark.set_aside = {"spark-staged-20": [2]}, {"srs-100": 1}, {"srs-100": 2}
        spark.tied = {("pusch-20", "cnn", "o3")}
        assert double.collected(cls.template, spark) == 0

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name) / "tree"
        shutil.copytree(self.template, self.root)
        self.stage = self.root / cp.RESULTS_ROOT / "w1"

    def run_gate(self, **keys):
        return Run(self.driver, self.root, CONFIG, **keys)

    def again(self, take=False, index=False):
        """Write the summary again behind a change of the records, as the owner does before the gate."""
        double.closing(self.root, take=take, index=index)

    def test_a_whole_collection_is_accepted_with_every_count_and_what_stays_in_the_record(self):
        run = self.run_gate()
        self.assertEqual((run.status, run.failed), (0, []), run.text)
        self.assertEqual((run.grade["cases"], run.grade["cases_passed"], run.grade["judgment"], run.grade["hardware_gate"]),
                         (6, 6, "pass", "closed"))
        self.assertIn("190 of 190 planned cells have their declared repetitions executed, 47 are blocked with the reason "
                      "that a run showed and 10 are withdrawn by a dated decision: 247 cells", run.line("campaign", "complete"))
        self.assertIn("F5 4 of 4", run.line("campaign", "families"))
        self.assertIn("unit-spark (24, full_device), unit-station (8, mig_off/mig_on)", run.line("campaign", "record"))
        self.assertIn("each of the 3 session(s) that executed a timed sample ran on a quiet host",
                      run.line("sessions", "quiet, start and end"))
        self.assertIn("the directory of unit-station verifies against its record of hashes",
                      run.line("sessions", "copy of unit-station"))
        self.assertIn("station-mig_on r3 16", run.line("sessions", "time marks"))
        self.assertIn("the entries of held_out were replayed and decided under every allocation pattern of F12",
                      run.line("dataset", "what the units left"))
        self.assertIn("is what this run forms again from the records", run.line("summary", "record"))
        notes = "\n".join(run.notes("campaign") + run.notes("dataset"))
        self.assertIn("spark-staged-20: 1 check(s) of its driver are adverse results that its step declares, in r2", notes)
        self.assertIn("srs-100: 1 attempt(s) beside its executed ones stay in the record: 1 failed", notes)
        self.assertIn("srs-100: 2 launch(es) of the SRS replay were set aside and made again (rule 33)", notes)
        # A row whose threshold is the score of two of its windows is reported by its area under the curve, in both groups.
        for group in ("held_out", "validation"):
            self.assertIn(f"row(s) of {group} were decided at their frozen thresholds; 1 depend on the reading of a tie",
                          notes)
        self.assertIn("pusch-20 demo_20mhz/cnn o3: 1", notes)
        summary = json.loads((run.out / col.SUMMARY_FILE).read_text())
        self.assertEqual(summary["sha256"], json.loads((self.root / double.RECORDS / col.SUMMARY_FILE).read_text())["sha256"])
        record = json.loads((run.out / "study_campaign.json").read_text())
        self.assertEqual((record["complete"], record["cells"]["complete"]), (True, 190))
        self.assertEqual(json.loads((run.out / "manifest.json").read_text())["launched"],
                         "nothing: no unit of the lists, no receiver, no sensor and no GPU client")
        self.assertTrue(all(len(text) < 1100 and text.isascii() for text in run.lines))

    def test_every_file_of_the_index_is_hashed_again_where_the_gate_is_asked_to(self):
        run = self.run_gate(more=["--hash-all"])
        self.assertEqual(run.failed, [], run.text)
        self.assertIn("is on this host with its size, and each has the hash that the index holds of it",
                      run.line("dataset", "files"))

    def test_the_lines_of_the_station_that_were_not_taken_are_no_record_of_the_campaign(self):
        (self.stage / cp.CAMPAIGN_FILE).unlink()
        run = self.run_gate()
        self.assertIn(("campaign", "record"), run.failed, run.text)
        self.assertIn("is not written", run.line("campaign", "record"))
        self.assertIn("python scripts/run_workshop.py take --host NAME", run.line("campaign", "record"))

    def test_a_collection_without_the_station_is_not_complete_and_says_the_units_that_remain(self):
        shutil.rmtree(self.stage / "hosts" / double.STATION)
        (self.stage / cp.CAMPAIGN_FILE).unlink()
        run = self.run_gate()
        self.assertEqual(run.status, 1)
        for name in (("campaign", "record"), ("campaign", "complete"), ("campaign", "families"), ("summary", "complete"),
                     ("summary", "record")):
            self.assertIn(name, run.failed, run.text)
        line = run.line("campaign", "complete")
        self.assertIn("9 of 190 planned cells are not complete", line)
        self.assertIn("station-mig_off: 0 of 3", line)
        self.assertIn("A later session runs what the record does not hold as executed", line)
        self.assertIn("the record holds lines of the host(s) spark of spark, station", run.line("campaign", "record"))

    def test_a_timed_session_on_a_host_that_was_not_quiet_or_without_its_end_fails_the_sessions(self):
        sessions = self.stage / "hosts" / double.SPARK / "sessions"
        (sessions / "2" / col.END_STATE_FILE).unlink()
        self.again()
        run = self.run_gate()
        self.assertEqual(run.failed, [("sessions", "quiet, start and end")], run.text)
        self.assertIn("python scripts/ws_collection.py end --session 2, on unit-spark", run.line("sessions", "quiet, start and end"))
        late = double.Site(double.SPARK)
        late.ticks = 9 * 3600
        tool.end_state(double.context(self.root, late), "held_out", 2)
        self.again()
        run = self.run_gate()
        self.assertEqual(run.failed, [], run.text)
        self.assertTrue(any("behind the end of the session: its temperature is that of the host then" in text
                            for text in run.notes("sessions")))
        loud = double.Site(double.SPARK)
        loud.quiet = False
        (sessions / "2" / col.START_STATE_FILE).unlink()
        hs.write(loud.report(), sessions / "2" / col.START_STATE_FILE)
        self.again()
        run = self.run_gate()
        self.assertEqual(run.failed, [("sessions", "quiet, start and end")], run.text)
        self.assertIn("timed sample(s) on a host that was not quiet at its start", run.line("sessions", "quiet, start and end"))

    def test_a_timed_session_on_a_host_as_it_was_passes_with_the_record_of_the_decision_and_is_said(self):
        sessions = self.stage / "hosts" / double.SPARK / "sessions"
        loud = double.Site(double.SPARK)
        loud.quiet = False
        (sessions / "2" / col.START_STATE_FILE).unlink()
        hs.write(loud.report(), sessions / "2" / col.START_STATE_FILE)
        double.write(sessions / "2" / col.RELAXED_FILE, col.relaxed_record(
            "Ryan Barker", "relax", "2026-12-14T02:00:00Z", double.SPARK, "the governor is powersave",
            ["governor: the governor is not performance: powersave on CPUs 0-19"], ["quiet_host.py quiet --batch, try 1: status 1"]))
        double.write(self.stage / "hosts" / double.STATION / col.HOST_CHANGES_DIR / "01-mig_on.json",
                     {"schema": col.HOST_CHANGE_SCHEMA, "from": "mig_off", "to": "mig_on", "reached": True, "by": "Ryan Barker",
                      "utc": "2026-12-14T01:00:00Z", "commands": [{"command": "sudo nvidia-smi -i 0 -mig 1", "status": 0}]})
        self.again()
        run = self.run_gate()
        self.assertEqual([name for name in run.failed if name[0] == "sessions" and name[1].startswith("quiet")], [], run.text)
        line = run.line("sessions", "quiet, start and end")
        self.assertIn("on a quiet host or, 1 of them, on the host as it was by a recorded decision of the owner", line)
        self.assertIn("unit-spark 2 (full_device, 9 sample(s), GPU", line)
        self.assertIn(", NOT QUIET)", line)
        notes = "\n".join(run.notes("sessions"))
        self.assertIn("executed 9 timed sample(s) on a host that was NOT QUIET, as the host was, by the decision of Ryan "
                      "Barker (relax): governor: the governor is not performance", notes)
        self.assertIn("unit-station: 1 change(s) of the state of MIG were made by the collection between its sessions, each "
                      "recorded with its commands (rule G7): mig_off to mig_on", notes)
        # A record that names nobody is no decision: the session fails as one that no tool of the step starts.
        double.write(sessions / "2" / col.RELAXED_FILE, {"schema": col.RELAXED_SCHEMA, "by": "", "mode": "relax", "causes": []})
        self.again()
        run = self.run_gate()
        self.assertIn(("sessions", "quiet, start and end"), run.failed, run.text)
        self.assertIn("the record of a decision beside it does not read", run.line("sessions", "quiet, start and end"))

    def test_a_directory_of_the_station_that_is_not_the_one_it_recorded_fails_its_copy(self):
        path = next((self.stage / "hosts" / double.STATION / "units").rglob("radio.jsonl"))
        path.write_text(path.read_text() + "{}\n")
        run = self.run_gate()
        self.assertIn(("sessions", "copy of unit-station"), run.failed, run.text)
        self.assertIn("differs from the size or the hash that unit-station recorded", run.line("sessions", "copy of unit-station"))
        (self.stage / "hosts" / double.STATION / cp.FILES_FILE).unlink()
        run = self.run_gate()
        self.assertIn("the host records its files with python scripts/run_workshop.py files",
                      run.line("sessions", "copy of unit-station"))

    def test_an_index_that_is_not_that_of_the_host_or_a_file_that_is_not_that_of_the_index_fails_the_dataset(self):
        tree = self.root / double.RECORDS / cp.DATASET_FILE
        kept = tree.read_text()
        tree.write_text(kept.split("\n", 1)[1])
        run = self.run_gate()
        self.assertIn(("dataset", "index"), run.failed, run.text)
        tree.write_text(kept)
        target = next((self.stage / "hosts" / double.SPARK / "units" / "pusch-20" / "job").rglob("held_out.jsonl"))
        target.write_text("other bytes of the same size are no other size\n")
        run = self.run_gate()
        self.assertEqual(run.failed, [("dataset", "files")], run.text)
        self.assertIn("1 file(s) of the index are not on this host with their size", run.line("dataset", "files"))
        target.unlink()
        run = self.run_gate()
        self.assertEqual(run.failed, [("dataset", "files")], run.text)

    def test_an_index_from_before_the_last_unit_lacks_it_by_name(self):
        for path in (self.stage / cp.DATASET_FILE, self.root / double.RECORDS / cp.DATASET_FILE):
            path.write_text("".join(text + "\n" for text in path.read_text().splitlines()
                                    if json.loads(text)["unit"] != "framework-100"))
        self.again()
        run = self.run_gate()
        self.assertEqual(run.failed, [("dataset", "units and groups")], run.text)
        self.assertIn("the index holds no file of the executed unit framework-100", run.line("dataset", "units and groups"))

    def test_a_validation_score_beyond_the_tolerance_of_the_lists_is_resolved_before_the_acceptance(self):
        root = double.tree(Path(self.work.name) / "drift")
        spark = double.Site(double.SPARK)
        spark.drift = {("controls-100", "linear", "o2"): 0.01}
        self.assertEqual(double.collected(root, spark), 1)
        run = Run(self.driver, root, CONFIG)
        self.assertEqual(run.failed, [("dataset", "what the units left")], run.text)
        line = run.line("dataset", "what the units left")
        self.assertIn("the unit controls-100 (linear at ota_100mhz): the validation scores of the rehearsal lie up to 0.01 "
                      "from those of the kept job on the arm o2, and the lists allow 0.001", line)
        self.assertIn("A difference is resolved before a held-out record is reduced", line)

    def test_a_group_of_f12_that_was_not_decided_under_every_pattern_fails_the_dataset(self):
        path = self.stage / "hosts" / double.SPARK / "units" / "context-100" / "job" / "ota_100mhz" / "decide" / "context" \
            / "summary.json"
        record = json.loads(path.read_text())
        record["patterns"]["held_out"].remove("random")
        path.write_text(json.dumps(record))
        # The record is indexed again, as a host would have written it: the one fault of the case is the pattern.
        self.again(index=True)
        run = self.run_gate()
        self.assertEqual(run.failed, [("dataset", "what the units left")], run.text)
        self.assertIn("the frozen fits decided on no history of held_out under the pattern(s) random",
                      run.line("dataset", "what the units left"))

    def test_a_summary_from_before_the_last_record_is_not_the_one_that_the_records_give(self):
        (self.stage / "hosts" / double.SPARK / "sessions" / "1" / col.END_STATE_FILE).unlink()
        run = self.run_gate()
        self.assertEqual(run.failed, [("summary", "record")], run.text)
        self.assertIn("python scripts/ws_collection.py summary --write, behind take and index, and commit it",
                      run.line("summary", "record"))
        path = self.root / double.RECORDS / col.SUMMARY_FILE
        record = json.loads(path.read_text())
        record["content"]["complete"] = False
        path.write_text(json.dumps(record))
        run = self.run_gate()
        self.assertIn("the summary does not have the hash it names", run.line("summary", "record"))
        path.unlink()
        run = self.run_gate()
        self.assertEqual(run.failed, [("summary", "on the host"), ("summary", "record")], run.text)

    def test_an_input_or_a_runner_that_is_not_that_of_the_attempts_fails_the_campaign(self):
        path = self.root / "configs/integration/split_profiles.json"
        path.write_text(path.read_text() + "\n")
        run = self.run_gate()
        self.assertEqual(run.failed, [("campaign", "inputs")], run.text)
        self.assertIn("configs/integration/split_profiles.json since spark-gnb r1", run.line("campaign", "inputs"))
        shutil.copyfile(self.template / "configs/integration/split_profiles.json", path)
        run = self.run_gate(git=double.Git(self.root, known=False))
        self.assertEqual(run.failed, [("campaign", "runner")], run.text)
        self.assertIn("are not in this checkout: git fetch", run.line("campaign", "runner"))
        runner_file = self.root / "src/ocudu_cuda_isac/evaluation/campaign.py"
        runner_file.write_text(runner_file.read_text() + "\n")
        run = self.run_gate()
        self.assertEqual(run.failed, [("campaign", "runner"), ("records", "runner")], run.text)
        self.assertIn("another runner than the frozen one: src/ocudu_cuda_isac/evaluation/campaign.py at c0ffeec0ffee",
                      run.line("campaign", "runner"))

    def test_evidence_that_is_not_where_its_line_says_is_a_run_outside_the_record(self):
        shutil.rmtree(self.stage / "hosts" / double.SPARK / "units" / "spark-runtime" / "attempts" / "r2-a1")
        run = self.run_gate()
        self.assertIn(("campaign", "evidence"), run.failed, run.text)
        self.assertIn("the evidence of spark-runtime r2 is not where its line says", run.line("campaign", "evidence"))

    def test_a_line_of_another_protocol_or_from_before_the_freeze_is_not_under_the_seal(self):
        path = self.stage / "hosts" / double.SPARK / cp.CAMPAIGN_FILE
        lines = [json.loads(text) for text in path.read_text().splitlines()]
        lines[0]["began_utc"] = "2026-12-13T17:00:00Z"
        path.write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines))
        double.closing(self.root, take=True, index=False)
        run = self.run_gate()
        self.assertIn(("campaign", "under the seal"), run.failed, run.text)
        self.assertIn("1 began before the freeze", run.line("campaign", "under the seal"))


if __name__ == "__main__":
    unittest.main()
