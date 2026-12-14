"""Unit gate of the driver of implementation index I-17 (selector study_metrics): python tests/unit/test_study_metrics_driver.py

The driver of make check-i17 and of make accept-i17 (tests/integration/study_metrics.py), which
launches nothing. Its configurations, the gate file and the mode --plan are read as they are.
Its two modes are run on trees of the double tests/unit/ws_reduction_double.py: the quick
check on a stand-in collection, and the gate behind a whole reduction of record, its recipes,
its notes, its claim map and its rebuild in a clean checkout, in a repository that the case
makes. The acceptance of the step follows an act that is made once, so the gate is taken
through the whole of it here, and through one seeded fault for each thing it holds (rule 51 of
the testing page).

What the configuration of these cases switches off, and the case behind each (line 11 of the
split): the records of the collection, which the double replaces because no development host
holds them (the quick check of the step is their first reading, on the Spark); and the large
file store of Git, since the index of the double is a file of its repository (the case of the
pointer writes one in its place).

No case reads the results of this checkout or the state of the host it runs on.

    python tests/unit/test_study_metrics_driver.py -v
"""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import reduction as rd  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import ws_reduce as tool  # noqa: E402
import ws_reduction_double as double  # noqa: E402

DRIVER = ROOT / "tests/integration/study_metrics.py"
CHECK = ROOT / "configs/integration/study_metrics_check.json"
GATE = ROOT / "configs/integration/study_metrics.json"
spec = importlib.util.spec_from_file_location("study_metrics_driver", DRIVER)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


DRAWS = importlib.util.find_spec("matplotlib") is not None      # the vector file of the figure is drawn with it


def drive(tree, config, out, asks=None):
    """One run of the driver on a tree: (status, its grade, the lines of its grade)."""
    said = []
    status = driver.main(["--config", str(config), "--output-dir", str(out)], root=tree, asks=asks or tool.git,
                         say=said.append)
    grade = json.loads((Path(out) / "grade.json").read_text(encoding="ascii"))
    return status, grade, (Path(out) / "grade.txt").read_text(encoding="ascii").splitlines()


def failed(lines):
    return [line for line in lines if line.startswith("FAIL  ")]


def records_of(source, target):
    """The results of a stand-in collection under another tree of the double, with its index and its summary."""
    shutil.copytree(source / "results", target / "results")
    shutil.copytree(source / "data", target / "data")
    for name in ("dataset_index.jsonl", "campaign_summary.json"):
        shutil.copyfile(source / double.RECORDS / name, target / double.RECORDS / name)


class ConfigurationTests(unittest.TestCase):
    def test_the_configurations_and_the_gate_file_are_read_as_they_are(self):
        check, gate = driver.load_config(CHECK), driver.load_config(GATE)
        self.assertEqual((check["mode"], gate["mode"]), ("ready", "reduced"))
        self.assertEqual(check["expect"], gate["expect"])
        self.assertEqual((gate["expect"]["entries"], gate["expect"]["comparisons"], gate["expect"]["stated"]), (81, 141, 178))
        self.assertEqual((gate["expect"]["figures"], gate["expect"]["tables"]), (rd.FIGURES, rd.TABLES))
        self.assertEqual(driver.MODES["ready"], ("tree", "index", "readers"))
        self.assertEqual(driver.MODES["reduced"], ("tree", "index", "reduction", "figures", "claims", "rebuild"))
        self.assertLessEqual(set(sum(driver.MODES.values(), ())), set(driver.CASES))
        named = json.loads((ROOT / "experiments/infocom_ws/gates/i17.json").read_text(encoding="ascii"))["driver"]
        self.assertEqual((ROOT / named["config"], ROOT / named["check_config"], ROOT / named["script"]),
                         (GATE, CHECK, DRIVER))

    def test_a_configuration_that_is_not_one_is_refused(self):
        held = json.loads(CHECK.read_text(encoding="ascii"))
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "config.json"
            for change in ({"mode": "collected"}, {"schema": "integration-config/study_campaign/v1"}, {"index": "I-16"},
                           {"expect": {"entries": 81}}, {"records": "experiments/none"}, {"launch": True}):
                path.write_text(json.dumps(dict(held, **change)), encoding="ascii")
                with self.assertRaises(driver.DriverError, msg=str(change)):
                    driver.load_config(path)
            path.write_text("{", encoding="ascii")
            with self.assertRaises(driver.DriverError):
                driver.load_config(path)

    def test_the_plan_resolves_the_tree_launches_nothing_and_writes_nothing(self):
        before = sorted(path.name for path in (ROOT / rd.MANUSCRIPT_DIR).iterdir())
        made = subprocess.run([sys.executable, str(DRIVER), "--config", str(CHECK), "--plan"], capture_output=True,
                              text=True, cwd=ROOT)
        self.assertEqual(made.returncode, 0, made.stdout + made.stderr)
        self.assertIn("the ledger holds 81 entries", made.stdout)
        self.assertIn("the mode ready runs the cases tree, index, readers", made.stdout)
        self.assertEqual(sorted(path.name for path in (ROOT / rd.MANUSCRIPT_DIR).iterdir()), before)

    def test_evidence_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaises(SystemExit) as refused:
                driver.main(["--config", str(CHECK), "--output-dir", scratch])
            self.assertEqual(refused.exception.code, 2)
            with self.assertRaises(SystemExit):
                driver.main(["--config", str(CHECK)])


class QuickCheckTests(unittest.TestCase):
    """make check-i17: what the reduction would read on a host, before a count is formed."""

    @classmethod
    def setUpClass(cls):
        cls.scratch = Path(tempfile.mkdtemp(prefix="ws-metrics-check-"))
        cls.tree = double.tree(cls.scratch / "tree")
        double.collection(cls.tree)
        assert tool.main(["slot", "--write"], say=lambda text: None, root=cls.tree, asks=double.Git()) == 0

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.scratch, ignore_errors=True)

    def other(self, name):
        tree = double.tree(self.scratch / name)
        records_of(self.tree, tree)
        shutil.copyfile(self.tree / double.RECORDS / ws.PROTOCOL_FILE, tree / double.RECORDS / ws.PROTOCOL_FILE)
        return tree

    def test_a_host_that_holds_the_collection_passes_every_case(self):
        out = self.scratch / "out-pass"
        status, grade, lines = drive(self.tree, CHECK, out, double.Git())
        self.assertEqual(status, 0, failed(lines))
        self.assertEqual((grade["judgment"], grade["hardware_gate"], grade["mode"]), ("pass", "closed", "ready"))
        self.assertEqual((grade["cases"], grade["cases_passed"], grade["checks_failed"]), (3, 3, 0))
        self.assertEqual((grade["schema"], grade["selector"], grade["index"]), ("integration-grade/v1", rd.SELECTOR, rd.INDEX))
        self.assertIn("it accepts nothing", grade["acceptance"])
        text = "\n".join(lines)
        self.assertIn("every block of the reduction reads its records on this host", text)
        self.assertIn("this case stated no count of a decision", text)
        self.assertIn("stays the owner's open item until the upload", text)
        probe = json.loads((out / "probe.json").read_text(encoding="ascii"))
        self.assertEqual(len(probe["entries"]), 81)
        manifest = json.loads((out / "manifest.json").read_text(encoding="ascii"))
        self.assertIn("nothing", manifest["launched"])
        self.assertFalse((self.tree / rd.MANUSCRIPT_DIR / rd.METRICS_FILE).exists(), "a quick check reduces nothing")

    def test_a_pointer_in_place_of_the_index_is_named_with_its_command(self):
        tree = self.other("pointer")
        (tree / double.RECORDS / "dataset_index.jsonl").write_text(
            "version https://git-lfs.github.com/spec/v1\noid sha256:" + "3" * 64 + "\nsize 339582984\n", encoding="ascii")
        status, grade, lines = drive(tree, CHECK, self.scratch / "out-pointer", double.Git())
        self.assertEqual(status, 1)
        bad = failed(lines)
        self.assertEqual(len(bad), 1, bad)
        self.assertIn("is a pointer of Git LFS: git lfs install && git lfs pull", bad[0])
        self.assertEqual(grade["hardware_gate"], "open: a check of the reduction failed")

    def test_a_record_that_the_host_does_not_hold_fails_with_its_file(self):
        tree = self.other("short")
        gone = sorted((tree / "results").glob("infocom_ws/*/hosts/*/units/spark-runtime/**/runtime.json"))
        self.assertTrue(gone)
        for path in gone:
            path.unlink()
        status, _, lines = drive(tree, CHECK, self.scratch / "out-short", double.Git())
        self.assertEqual(status, 1)
        text = "\n".join(failed(lines))
        self.assertIn("readers blocks: not read: runtime:", text)
        self.assertIn("runtime.json", text)
        self.assertIn("readers entries: without a verdict:", text)
        self.assertNotIn("FAIL  I-17 tree", text)
        self.assertNotIn("FAIL  I-17 index", text)

    def test_a_reduction_that_its_slot_does_not_name_fails_before_a_number_is_formed(self):
        tree = self.other("slot")
        with open(tree / "scripts/ws_records.py", "a", encoding="ascii") as handle:
            handle.write("\n# a later edit\n")
        status, _, lines = drive(tree, CHECK, self.scratch / "out-slot", double.Git())
        self.assertEqual(status, 1)
        bad = failed(lines)
        self.assertEqual(len(bad), 1, bad)
        self.assertIn("slot of the reduction", bad[0])
        self.assertIn("python scripts/ws_reduce.py slot --write", bad[0])

    def test_a_file_that_the_freeze_holds_is_not_changed(self):
        tree = self.other("frozen")
        with open(tree / "scripts/ws_stage.py", "a", encoding="ascii") as handle:
            handle.write("\n# a later edit\n")
        status, _, lines = drive(tree, CHECK, self.scratch / "out-frozen", double.Git())
        self.assertEqual(status, 1)
        bad = failed(lines)
        self.assertEqual(len(bad), 1, bad)
        self.assertIn("a file that the freeze holds by hash was changed: scripts/ws_stage.py", bad[0])

    def test_a_quick_check_runs_before_the_commit_of_its_patch(self):
        # The owner checks the applied patch and commits behind it: an uncommitted ledger is said, and fails nothing here.
        asks = double.Git(changed="?? experiments/infocom_ws/manuscript/ledger.json")
        status, _, lines = drive(self.tree, CHECK, self.scratch / "out-ledger", asks)
        self.assertEqual(status, 0, failed(lines))
        said = [line for line in lines if line.startswith("NOTE  I-17 tree the ledger is not as a commit holds it")]
        self.assertEqual(len(said), 1)
        self.assertIn("the reduction refuses until a commit holds it", said[0])


class GateTests(unittest.TestCase):
    """make accept-i17, behind the reduction of record, the recipes, the notes, the claim map and the rebuild."""

    @classmethod
    def setUpClass(cls):
        cls.scratch = Path(tempfile.mkdtemp(prefix="ws-metrics-gate-"))
        cls.tree = double.tree(cls.scratch / "tree")
        double.collection(cls.tree)
        (cls.tree / ".gitignore").write_text("results/\ndata/\n__pycache__/\n", encoding="ascii")
        cls.said = []
        cls.steps = [("slot", tool.main(["slot", "--write"], say=cls.said.append, root=cls.tree))]
        cls.git("init", "-q")
        cls.commit("the ledger and the slot of the reduction")
        cls.steps.append(("all", tool.main(["all", "--write"], say=cls.said.append, root=cls.tree)))
        cls.commit("the reduction of record")
        cls.steps.append(("evidence", tool.main(["evidence", "--write"], say=cls.said.append, root=cls.tree)))
        cls.commit("the record of the rebuild")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.scratch, ignore_errors=True)

    @classmethod
    def git(cls, *words):
        made = subprocess.run(["git", "-C", str(cls.tree), "-c", "user.name=Unit Gate", "-c",
                               "user.email=unit@example.org", "-c", "commit.gpgsign=false", *words],
                              capture_output=True, text=True)
        assert made.returncode == 0, made.stderr
        return made.stdout

    @classmethod
    def commit(cls, message):
        cls.git("add", "-A")
        cls.git("commit", "-q", "-m", message)

    def test_1_the_reduction_of_record_and_its_rebuild_close_the_gate(self):
        self.assertEqual(self.steps, [("slot", 0), ("all", 0), ("evidence", 0)], self.said[-6:])
        rebuild = json.loads((self.tree / rd.MANUSCRIPT_DIR / rd.REBUILD_FILE).read_text(encoding="ascii"))
        self.assertTrue(rebuild["same"])
        self.assertEqual(sorted(rebuild["compared"]), sorted(tool.COMPARED + ("notes.json", ws.CLAIMS_FILE)))
        self.assertEqual(self.git("status", "--short"), "")
        self.assertEqual(self.git("worktree", "list").count("\n"), 1, "the clean checkout is removed behind the rebuild")
        status, grade, lines = drive(self.tree, GATE, self.scratch / "out-pass")
        self.assertEqual(grade["mode"], "reduced")
        self.assertEqual(grade["cases"], 6)
        if DRAWS:
            self.assertEqual(status, 0, failed(lines))
            self.assertEqual((grade["judgment"], grade["hardware_gate"]), ("pass", "closed"))
            self.assertEqual((grade["cases_passed"], grade["checks_failed"]), (6, 0))
            self.assertIn("every drawn figure has its vector file", "\n".join(lines))
        else:
            # A host without the plotting library drew no vector file, and the gate says so and nothing else.
            bad = failed(lines)
            self.assertEqual(len(bad), 1, bad)
            self.assertIn("figures vector file: not drawn on the host of the reduction: figure_2.pdf", bad[0])
            self.assertEqual((status, grade["cases_passed"]), (1, 5))
        self.assertTrue(grade["acceptance"].startswith("accepted: the reduction of protocol W"))
        text = "\n".join(lines)
        self.assertIn("the 141 comparisons of the frozen record, stated 178 times, and no other", text)
        self.assertIn("every record of the tree was formed again in a clean checkout", text)
        self.assertIn("the claim map is frozen with 87 entries", text)
        self.assertIn("NOTE  I-17 reduction TD2: open until the upload: the owner's", text)
        protocol = json.loads((self.tree / double.RECORDS / ws.PROTOCOL_FILE).read_text(encoding="ascii"))
        self.assertEqual(ws.frozen_sha256(protocol), protocol["seal"]["sha256"], "two slots were filled under one seal")
        self.assertTrue(ws.SHA256.match(protocol["records"]["claims"]["sha256"]))

    def test_2_a_tree_that_is_not_committed_closes_nothing(self):
        note = self.tree / "docs/interfaces/NOTE.md"
        note.write_text("a note\n", encoding="ascii")
        try:
            status, _, lines = drive(self.tree, GATE, self.scratch / "out-dirty")
        finally:
            note.unlink()
        self.assertEqual(status, 1)
        bad = [line for line in failed(lines) if "figures vector file" not in line]
        self.assertEqual(len(bad), 1, bad)
        self.assertIn("committed tree: uncommitted:", bad[0])

    def test_2_the_gate_holds_the_ledger_to_its_commit(self):
        ledger = self.tree / rd.MANUSCRIPT_DIR / rd.LEDGER_FILE
        held = ledger.read_bytes()
        ledger.write_bytes(held + b"\n")
        try:
            status, _, lines = drive(self.tree, GATE, self.scratch / "out-ledger")
        finally:
            ledger.write_bytes(held)
        self.assertEqual(status, 1)
        text = "\n".join(failed(lines))
        self.assertIn("tree ledger committed: the ledger is not as a commit holds it", text)
        self.assertIn("before a count on a held-out entry is formed", text)

    def test_3_a_file_of_the_notes_with_other_bytes_is_named(self):
        notes = self.tree / "results/infocom_ws/w1/manuscript/tables/table_5.tex"
        held = notes.read_bytes()
        notes.write_bytes(held + b"% edited by hand\n")
        try:
            status, _, lines = drive(self.tree, GATE, self.scratch / "out-notes")
        finally:
            notes.write_bytes(held)
        self.assertEqual(status, 1)
        bad = [line for line in failed(lines) if "figures vector file" not in line]
        self.assertEqual(len(bad), 1, bad)
        self.assertIn("the notes for the manuscript: not there, or of another reduction: tables/table_5.tex", bad[0])

    def test_4_a_commit_behind_the_rebuild_reopens_it(self):
        # A record of the reduction that changed behind its rebuild: the rebuild is of another tree.
        path = self.tree / rd.MANUSCRIPT_DIR / rd.VERDICTS_FILE
        held = path.read_bytes()
        record = json.loads(held)
        entry = next(item for item in record["entries"] if item["id"] == "T1")
        entry["verdict"], entry["reason"] = "open", None
        path.write_text(json.dumps(record, indent=1) + "\n", encoding="ascii")
        self.commit("a verdict edited by hand")
        try:
            status, _, lines = drive(self.tree, GATE, self.scratch / "out-edited")
        finally:
            path.write_bytes(held)
            self.commit("the verdicts of the reduction again")
        self.assertEqual(status, 1)
        text = "\n".join(failed(lines))
        self.assertIn("reduction verdicts: T1 is open, and it is no open item that stays the owner's", text)
        self.assertIn("rebuild the record of the rebuild:", text)
        self.assertIn("changed behind it:", text)
        self.assertIn("claims an entry for every entry of the ledger", "\n".join(lines))

    def test_5_a_page_that_the_reduction_did_not_read_changes_behind_the_rebuild(self):
        # The documents of an accepted step follow its gate: a page that no number rests on leaves the rebuild standing.
        binding = json.loads((self.tree / rd.MANUSCRIPT_DIR / rd.BINDING_FILE).read_text(encoding="ascii"))
        self.assertIn("README.md#repository", binding["files"])
        self.assertNotIn("README.md", binding["files"])
        readme, page = self.tree / "README.md", self.tree / "docs/dev/ACCEPTED.md"
        held = readme.read_bytes()
        readme.write_bytes(held + b"\nA paragraph that a later commit adds.\n")
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text("A page that no number rests on.\n", encoding="ascii")
        self.commit("the documents of the accepted step")
        try:
            status, _, lines = drive(self.tree, GATE, self.scratch / "out-documents")
        finally:
            readme.write_bytes(held)
            page.unlink()
            self.commit("the tree of the rebuild again")
        bad = [line for line in failed(lines) if "figures vector file" not in line]     # a host that draws no figure
        self.assertEqual((status, bad), (0 if DRAWS else 1, []))
        self.assertIn("2 files changed behind it, and none is a file that the reduction read", "\n".join(lines))

    def test_5_a_page_that_the_reduction_read_does_not(self):
        binding = json.loads((self.tree / rd.MANUSCRIPT_DIR / rd.BINDING_FILE).read_text(encoding="ascii"))
        name = next(name for name in sorted(binding["files"]) if name.startswith("docs/") and "#" not in name)
        page = self.tree / name
        held = page.read_bytes()
        page.write_bytes(held + b"\nA line added behind the rebuild.\n")
        self.commit("a page that the reduction read, edited")
        try:
            status, _, lines = drive(self.tree, GATE, self.scratch / "out-page")
        finally:
            page.write_bytes(held)
            self.commit("the page of the reduction again")
        self.assertEqual(status, 1)
        text = "\n".join(failed(lines))
        self.assertIn("rebuild the record of the rebuild:", text)
        self.assertIn(f"changed behind it: {name}", text)

    def test_the_files_that_a_reduction_rests_on_are_told_from_the_pages_that_it_does_not_read(self):
        read = {"README.md#repository": "0", "docs/interfaces/MIG_BRIDGE.md": "1",
                "experiments/infocom_ws/protocol.json#seal": "2"}
        changed = ["README.md", "docs/dev/TESTING.md", "docs/interfaces/MIG_BRIDGE.md", "scripts/ws_reduce.py",
                   "experiments/infocom_ws/README.md", "experiments/infocom_ws/manuscript/rebuild.json",
                   "experiments/infocom_ws/manuscript/verdicts.json", "configs/episodes/ws_common.json",
                   "tests/unit/test_ws_reduction.py"]
        self.assertEqual(driver.rests_on_the_reduction(changed, read),
                         ["configs/episodes/ws_common.json", "docs/interfaces/MIG_BRIDGE.md",
                          "experiments/infocom_ws/manuscript/verdicts.json", "scripts/ws_reduce.py"])


if __name__ == "__main__":
    unittest.main()
