"""Check the documents that a reader outside the laboratory starts from: the top-level README and the pages under docs/.

Until 2026-12-19 the top-level README was the record of every accepted sprint and step. On that day it was written
again for a public reader, and three of its sections moved to pages of their own: the record of the accepted
sprints to docs/history/ACCEPTANCE.md, the commands by component to docs/guides/RUNBOOK.md and the repository map
to docs/guides/CODE_MAP.md. docs/README.md became the index of the documentation, and docs/REPRODUCING.md the guide
to the reproduction of the study. The plan under docs/dev was not touched, and tests/test_plan_documents.py holds it.

Several tools read these pages, so an edit of one can break more than a sentence. Checked here:

  * the head of the README. Line 1 names the project, and the line that names the repository stands once within
    the lines that the live page reads (src/ocudu_cuda_isac/page/frame.py), with the bytes that the reduction of
    the workshop paper bound (README.md#repository of experiments/infocom_ws/manuscript/binding.json);
  * a link. Every relative link of a public page resolves, to a file of the checkout and to an anchor of that
    file. The plan test checks the links into the plan and out of it, and this one the links among the rest;
  * a page that the reduction read. It keeps the bytes that the binding holds, and the index of docs/ marks those
    pages and no other, so that a reader knows which pages are evidence before he edits one;
  * the file tree of the README. It names every entry at the top of the checkout and every directory one level
    below, as Git holds them, and no directory that the checkout does not hold;
  * the name of the project. It stands on no page under docs/ outside docs/dev, but in the addresses of the
    published datasets on the page of the dataset, which the owner allowed there on 2026-12-14;
  * the citation. Its title is the title of line 1, so that the README states one title. CITATION.cff at the top
    of the checkout repeats that title, and is the one file beside the README that may: the owner allowed it on
    2026-12-19. No case here reads that file, and the case of the file tree asks only that the tree names it;
  * the pointers. The README links the guide to the reproduction, the index, the record and the two guides that
    took over its sections, and it keeps the anchor that older links of the tree use.

Standard library only. The case of the file tree asks Git for the files of the checkout and is skipped in a tree
without Git metadata. No count of a directory is held (rule 15 of docs/dev/TESTING.md): a page that is added later
is read as the others are. ASCII only.
"""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.page import frame as frames  # noqa: E402
import test_plan_documents as plan  # noqa: E402

README = ROOT / "README.md"
DOCS = ROOT / "docs"
INDEX = DOCS / "README.md"
GUIDE = DOCS / "REPRODUCING.md"
RECORD = DOCS / "history" / "ACCEPTANCE.md"
RUNBOOK = DOCS / "guides" / "RUNBOOK.md"
CODE_MAP = DOCS / "guides" / "CODE_MAP.md"
DATASET = DOCS / "interfaces" / "WS_DATASET.md"
BINDING = ROOT / "experiments" / "infocom_ws" / "manuscript" / "binding.json"
# The pages that were written on 2026-12-19. Each is ASCII, as the README and the index were before.
WRITTEN = (README, INDEX, GUIDE, RECORD, RUNBOOK, CODE_MAP)
# The address of a published dataset, of its collection or of its notebook: the one place of a name under docs/.
ADDRESS = re.compile(r"https://www\.kaggle\.com/[^\s)>]+")
HELD = re.compile(r"\[[^\]]+\]\(([^)#\s]+)\) \(\*held\*\)")
ENTRY = re.compile(r"^((?:\|   |    )*)(?:\|--|`--) (.+)$")
REPOSITORY = "**Repository:** `"


def public_pages():
    """The pages at the top of the checkout and under docs/, without the plan and its neighbours in docs/dev."""
    found = sorted(ROOT.glob("*.md"))
    found += [path for path in sorted(DOCS.rglob("*.md")) if "dev" not in path.relative_to(DOCS).parts[:1]]
    return found


def project():
    """The name of the project as line 1 of the README gives it, and the title behind it."""
    first = README.read_text(encoding="utf-8").splitlines()[0]
    name, _, title = first.lstrip("# ").partition(":")
    return name.strip(), first.lstrip("# ").strip(), title.strip()


def bound_pages():
    """Page of docs/ -> the SHA-256 that the reduction of the workshop paper holds of it."""
    files = json.loads(BINDING.read_text(encoding="ascii"))["files"]
    return {name: value for name, value in files.items() if name.startswith("docs/") and "#" not in name}


def tree_of(text):
    """The file tree of the README: ({path of a directory}, {every other name}), each from the top of the checkout."""
    start = text.index("## Repository layout")
    block = text[start:].split("```")[1]
    directories, names, stack = set(), set(), []
    for line in block.splitlines():
        made = ENTRY.match(line)
        if not made:
            continue
        depth = len(made.group(1)) // 4
        entries = re.split(r"\s{2,}", made.group(2).strip())[0].rstrip(",").split(", ")
        del stack[depth:]
        for entry in entries:
            path = "/".join(stack + [entry.rstrip("/")])
            (directories if entry.endswith("/") else names).add(path)
        if len(entries) == 1 and entries[0].endswith("/"):
            stack.append(entries[0].rstrip("/"))
    return directories, names


def tracked():
    """The files of the checkout as Git holds them, or None in a tree without Git metadata."""
    try:
        done = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode or not done.stdout:
        return None
    return [name for name in done.stdout.decode("utf-8", "replace").split("\0") if name]


class HeadTests(unittest.TestCase):
    def test_line_one_names_the_project_and_the_repository_stands_once_in_the_head(self):
        name, _, title = project()
        self.assertTrue(name and title, "line 1 of the README is '# <name>: <title>'")
        lines = README.read_text(encoding="utf-8").splitlines()
        named = [line for line in lines[:frames.README_HEAD] if REPOSITORY in line]
        self.assertEqual(len(named), 1, f"one line of the first {frames.README_HEAD} names the repository")
        self.assertEqual(frames.repository(README), named[0].split(REPOSITORY)[1].split("`")[0])
        # No later line names it a second time: a reader of the head takes the first, and a second would be another.
        self.assertEqual([line for line in lines if REPOSITORY in line], named)

    def test_the_line_of_the_repository_has_the_bytes_that_the_reduction_bound(self):
        held = json.loads(BINDING.read_text(encoding="ascii"))["files"].get("README.md#repository")
        self.assertTrue(held, "the binding of the reduction holds the line of the repository")
        line = next(line for line in README.read_text(encoding="utf-8").splitlines()[:12] if REPOSITORY in line)
        self.assertEqual(hashlib.sha256(line.strip().encode("utf-8")).hexdigest(), held,
                         "the line that names the repository is the one that the reduction of the workshop paper "
                         "read: the README is edited around it")


class LinkTests(unittest.TestCase):
    def test_every_relative_link_of_a_public_page_resolves(self):
        known, problems = {}, []
        for path in public_pages():
            for number, target in plan.links(path):
                why = plan.problem(path, target, known)
                if why:
                    problems.append(f"{path.relative_to(ROOT)}:{number}: {target}: {why}")
        self.assertEqual(problems, [])

    def test_the_readme_points_at_the_pages_that_took_over_its_sections(self):
        targets = {target.partition("#")[0] for _, target in plan.links(README)}
        for path in (GUIDE, INDEX, RECORD, RUNBOOK, CODE_MAP, DATASET):
            self.assertTrue(path.is_file(), path.relative_to(ROOT))
            self.assertIn(path.relative_to(ROOT).as_posix(), targets)
        found = plan.anchors(README)
        # Older links of the tree land on the first of these: docs/dev/REPRODUCE.md and the page of the live page.
        for name in ("build-start-and-stop-the-demonstration", "dataset-and-frozen-models", "reproducing-the-study",
                     "repository-layout", "from-the-paper-to-the-code", "citation"):
            self.assertIn(name, found, name)
        # The sections that moved keep the anchors that the tree used for them.
        self.assertLessEqual({"sprint-45-accepted", "sprint-47-accepted", "sprint-51-accepted", "verified-configuration",
                              "open-items"}, plan.anchors(RECORD))
        self.assertLessEqual({"build-start-and-stop-the-demonstration", "live-page-of-a-deployment-sprint-45-accepted"},
                             plan.anchors(RUNBOOK))


class BoundTests(unittest.TestCase):
    def test_a_page_that_the_reduction_read_keeps_its_bytes(self):
        pages = bound_pages()
        self.assertTrue(pages, "the binding of the reduction names pages of docs/")
        changed = [name for name, held in sorted(pages.items())
                   if not (ROOT / name).is_file() or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != held]
        self.assertEqual(changed, [], "a number of the workshop paper rests on these pages, and "
                                      "experiments/infocom_ws/manuscript/binding.json holds each by hash: a page "
                                      "of them is edited with a new reduction of record (make ws-reduce, make "
                                      "ws-evidence) and by no patch of the documents")

    def test_the_index_marks_the_pages_that_are_held_and_no_other(self):
        marked = {(INDEX.parent / target).resolve().relative_to(ROOT).as_posix()
                  for target in HELD.findall(INDEX.read_text(encoding="utf-8"))}
        self.assertEqual(marked, set(bound_pages()))


class TreeTests(unittest.TestCase):
    def test_the_file_tree_names_every_entry_at_the_top_and_every_directory_below_it(self):
        files = tracked()
        if files is None:
            self.skipTest("the checkout holds no Git metadata: the files of the tree are not listed")
        directories, names = tree_of(README.read_text(encoding="utf-8"))
        top = {name.split("/")[0] for name in files}
        below = {"/".join(name.split("/")[:2]) for name in files if name.count("/") >= 2}
        shown = directories | names
        self.assertEqual(sorted(top - shown), [], "an entry at the top of the checkout that the file tree of the "
                                                  "README does not name")
        self.assertEqual(sorted(below - directories), [], "a directory that the file tree of the README does not "
                                                          "name: add its line under '## Repository layout'")

    def test_the_file_tree_names_no_directory_that_the_checkout_does_not_hold(self):
        directories, _ = tree_of(README.read_text(encoding="utf-8"))
        self.assertTrue(directories)
        gone = [name for name in sorted(directories) if "<" not in name and not (ROOT / name).is_dir()]
        self.assertEqual(gone, [])


class NameTests(unittest.TestCase):
    def test_the_pages_under_docs_do_not_name_the_project_but_in_the_addresses_of_the_dataset(self):
        name, _, _ = project()
        self.assertTrue(name)
        for path in public_pages():
            if path.parent == ROOT:
                continue
            text = path.read_text(encoding="utf-8")
            if path == DATASET:
                text = ADDRESS.sub("", text)
            self.assertNotIn(name.lower(), text.lower(), path.relative_to(ROOT).as_posix())

    def test_the_pages_that_were_written_for_the_release_are_ascii(self):
        # The page at the top is the owner's prose since 2026-12-22 and may hold a dash that is not ASCII:
        # it is held to UTF-8, and every other page of the list to ASCII.
        for path in WRITTEN:
            if path == README:
                path.read_bytes().decode("utf-8")
                continue
            self.assertTrue(path.read_bytes().isascii(), path.relative_to(ROOT).as_posix())

    def test_the_citation_has_the_title_of_line_one(self):
        _, heading, _ = project()
        text = README.read_text(encoding="utf-8")
        block = text[text.index("## Citation"):].split("```")[1]
        made = re.search(r"title\s*=\s*\{\{(.+?)\}\}", block)
        self.assertTrue(made, "the citation of the README holds a title")
        self.assertEqual(made.group(1), heading)
        self.assertRegex(block, r"author\s*=\s*\{.+\}")
        self.assertIn("INFOCOM 2027", block)


if __name__ == "__main__":
    unittest.main()
