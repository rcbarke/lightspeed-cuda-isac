"""Unit cases of the place of the readers of results, summarizers/: python tests/unit/test_summarizers.py

The owner moved the read-only tools that summarize what a host holds from the top of the
checkout into summarizers/ on 2026-12-14. A tool that is named by its place is found only where
the name says, so a move of the file alone left three things behind. This module holds each to
the place that the tree has:

  * scripts/ws_tables.py loads summarize_demo_results.py for the time of a window by owner. It
    loads it from summarizers/ and from nowhere else, and a checkout that holds the tool at its
    top alone blocks that table with the place it looked in;
  * summarize_all_results.py takes the top of the checkout from its own place: the directory
    above summarizers/, or its own directory where a copy lies alone at the top, as before the
    move. Run from summarizers/ without an argument it finds results/runs/ of the checkout and
    the tool beside it;
  * a test of the demonstration suite read summarize_all_results.py at the top of the checkout
    and is deferred in tests/suites.json since the move (rule G9 freezes its module). What it
    held for that file is held here for every tool of summarizers/: ASCII, and no name of the
    project. No tool lies in both places, a document that links a tool links the file, and a
    command of a document names a reader by its place.

Standard library only: no run of record, no NumPy and no GPU. A count of the directory is not
held (rule 15 of docs/dev/TESTING.md): a tool that is added later is read as the others are.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import ws_tables  # noqa: E402

HOME = ROOT / "summarizers"
OWNER_TOOL, ALL_TOOL = "summarize_demo_results.py", "summarize_all_results.py"
# The two documents that give the commands of the two readers. The documents of the tree are the pages at its top
# and under docs/: what a host builds, measures and downloads beside them is not read. Until 2026-12-19 the first
# of the two was the top-level README: its commands by component moved to the runbook, and its repository map to
# the code map beside it, when the README was written again for a reader outside the laboratory.
COMMANDS = ("docs/guides/RUNBOOK.md", "docs/dev/REPRODUCE.md")
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def tools():
    return sorted(HOME.glob("*.py"))


def documents():
    return sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").rglob("*.md"))


def load(path):
    spec = importlib.util.spec_from_file_location("summarize_all_results_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PlaceTests(unittest.TestCase):
    def test_the_two_tools_that_the_tree_names_lie_in_summarizers_and_no_tool_lies_in_both_places(self):
        self.assertEqual((ws_tables.OWNER_TOOL_DIR, ws_tables.OWNER_TOOL), (HOME.name, OWNER_TOOL))
        for name in (OWNER_TOOL, ALL_TOOL):
            self.assertTrue((HOME / name).is_file(), name)
        # A copy at the top would be read by the frozen test while the tables read the other one.
        for path in tools():
            self.assertFalse((ROOT / path.name).exists(), f"{path.name} lies at the top of the checkout and in {HOME.name}/")

    def test_every_tool_is_ascii_and_names_no_project(self):
        # What the deferred test of the demonstration scripts held for the reader of all results at the top.
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        self.assertTrue(tools())
        for path in tools():
            data = path.read_bytes()
            self.assertTrue(data.isascii(), path.name)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), path.name)

    def test_a_document_that_links_a_tool_links_the_file_and_a_command_names_its_place(self):
        names, found = {path.name for path in tools()}, []
        for document in documents():
            for target in LINK.findall(document.read_text(encoding="utf-8")):
                if target.rsplit("/", 1)[-1] in names and "://" not in target:
                    found.append(target)
                    self.assertTrue((document.parent / target).is_file(),
                                    f"{document.relative_to(ROOT)} links {target}, which is no file")
        self.assertTrue(found, "the code map, docs/guides/CODE_MAP.md, links the readers")
        # A command of a document runs a reader from the top of the checkout, by its place.
        for relative in COMMANDS:
            text = (ROOT / relative).read_text(encoding="utf-8")
            for name in (OWNER_TOOL, ALL_TOOL):
                self.assertIn(f"isac/bin/python {HOME.name}/{name}", text, relative)
                self.assertNotIn(f"isac/bin/python {name}", text, relative)


class TablesTests(unittest.TestCase):
    def test_the_tables_load_the_owner_tool_from_summarizers(self):
        module, sha256 = ws_tables.load_owner_tool(ROOT)
        self.assertEqual(sha256, hashlib.sha256((HOME / OWNER_TOOL).read_bytes()).hexdigest())
        for name in ("visit_of", "relocated", "median"):
            self.assertTrue(callable(getattr(module, name)), name)

    def test_a_checkout_with_the_tool_at_its_top_alone_blocks_the_table_and_names_the_place(self):
        with tempfile.TemporaryDirectory() as scratch:
            shutil.copy(HOME / OWNER_TOOL, Path(scratch) / OWNER_TOOL)
            with self.assertRaises(ws_tables.TableError) as refused:
                ws_tables.load_owner_tool(scratch)
            self.assertIn(f"{HOME.name}/{OWNER_TOOL} is not in the checkout", str(refused.exception))
            # In its place it is loaded, and what is loaded is that file.
            (Path(scratch) / HOME.name).mkdir()
            moved = shutil.move(str(Path(scratch) / OWNER_TOOL), str(Path(scratch) / HOME.name / OWNER_TOOL))
            self.assertEqual(ws_tables.load_owner_tool(scratch)[1], hashlib.sha256(Path(moved).read_bytes()).hexdigest())


class AllResultsTests(unittest.TestCase):
    def checkout(self, scratch, place):
        """A checkout without a run: the two readers in place, and an empty results/runs/ at its top."""
        top = Path(scratch) / "checkout"
        where = top / place if place else top
        where.mkdir(parents=True)
        (top / "results" / "runs").mkdir(parents=True)
        for name in (OWNER_TOOL, ALL_TOOL):
            shutil.copy(HOME / name, where / name)
        return top, where / ALL_TOOL

    def summary(self, scratch, tool, *arguments):
        """Run a reader as a person does, from a directory that is no checkout: (the ended process, the file it names)."""
        output = Path(scratch) / "summary.zip"
        done = subprocess.run([sys.executable, str(tool), "--output", str(output), "--no-inventory", *arguments],
                              capture_output=True, text=True, timeout=120, cwd=str(scratch))
        return done, output

    def test_the_top_of_the_checkout_is_above_summarizers_or_the_directory_of_a_copy_that_lies_alone(self):
        module = load(HOME / ALL_TOOL)
        self.assertEqual((module.HOME, module.DEMO_TOOL), (HOME.name, OWNER_TOOL))
        self.assertEqual(module.checkout_top(), ROOT)
        self.assertEqual(module.checkout_top(Path("/a/checkout") / HOME.name), Path("/a/checkout"))
        self.assertEqual(module.checkout_top(Path("/a/checkout")), Path("/a/checkout"))
        self.assertEqual(module.checkout_top(Path("/a/checkout/tools")), Path("/a/checkout/tools"))

    def test_run_from_summarizers_without_an_argument_it_reads_the_runs_of_the_checkout(self):
        with tempfile.TemporaryDirectory() as scratch:
            top, tool = self.checkout(scratch, HOME.name)
            done, output = self.summary(scratch, tool)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            with zipfile.ZipFile(output) as made:
                self.assertEqual(sorted(made.namelist()), ["digest.md", "summary.json"])
                summary = json.loads(made.read("summary.json"))
            self.assertEqual((summary["root"], summary["runs_root"]),
                             (str(top.resolve()), str((top / "results" / "runs").resolve())))
            # The reader of a deployment is beside it and was loaded: the times by owner are not lost.
            self.assertIsNone(summary["demo_tool_problem"])

    def test_a_copy_that_lies_alone_at_the_top_reads_as_before_the_move_and_a_named_top_is_taken(self):
        with tempfile.TemporaryDirectory() as scratch:
            top, tool = self.checkout(scratch, None)
            done, output = self.summary(scratch, tool)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            with zipfile.ZipFile(output) as made:
                summary = json.loads(made.read("summary.json"))
            self.assertEqual(summary["root"], str(top.resolve()))
            self.assertIsNone(summary["demo_tool_problem"])
        with tempfile.TemporaryDirectory() as scratch:
            top, tool = self.checkout(scratch, HOME.name)
            other = Path(scratch) / "other"
            (other / "results" / "runs").mkdir(parents=True)
            done, output = self.summary(scratch, tool, "--root", str(other))
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            with zipfile.ZipFile(output) as made:
                self.assertEqual(json.loads(made.read("summary.json"))["root"], str(other.resolve()))
            # A top without runs is refused with the directory that was looked in, and nothing is written.
            output.unlink()
            done, output = self.summary(scratch, tool, "--root", str(Path(scratch) / "none"))
            self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
            self.assertIn("is not a directory: name the runs with --runs or the checkout with --root", done.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
