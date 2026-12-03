"""Check scripts/checkout_path.py on scratch checkouts: what a renamed or moved checkout names, and its link.

No environment, compiler or Git is needed: the two records that the tool reads, pyvenv.cfg of isac/
and the cache of a CMake build directory, are written here as Python and CMake write them.
"""

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import checkout_path as tool  # noqa: E402

BUILDS = ("build/a-receiver", "build/b-core")


class CheckoutPathTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.home = Path(scratch.name).resolve()
        self.root = self.make("made here")

    def make(self, name, venv=True, builds=BUILDS):
        """A checkout whose environment and builds were made where it lies."""
        root = self.home / name
        if venv:
            (root / "isac").mkdir(parents=True)
            (root / "isac/pyvenv.cfg").write_text("home = /usr/bin\ninclude-system-site-packages = false\n"
                                                   f"command = /usr/bin/python3 -m venv --prompt isac {root}/isac\n")
        for build in builds:
            (root / build).mkdir(parents=True)
            (root / build / "CMakeCache.txt").write_text("# This is the CMakeCache file.\nCMAKE_BUILD_TYPE:STRING=Release\n"
                                                         f"CMAKE_CACHEFILE_DIR:INTERNAL={root / build}\n")
        return root

    def run_tool(self, root, *arguments):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            status = tool.main(list(arguments), root)
        return status, said.getvalue()

    def test_the_file_is_ascii_and_names_no_path_and_no_checkout(self):
        text = (ROOT / "scripts/checkout_path.py").read_bytes()
        self.assertTrue(text.isascii())
        for word in (b"/home", ROOT.name.encode()):
            self.assertNotIn(word, text)

    def test_a_checkout_that_lies_where_it_was_made_needs_nothing(self):
        self.assertEqual(tool.former(self.root), [])
        status, said = self.run_tool(self.root)
        self.assertEqual(status, 0, said)
        self.assertIn("is where its environment and its builds were made", said)
        # Neither does one in which nothing was made, or whose records say nothing.
        bare = self.make("bare", venv=False, builds=())
        (bare / "isac").mkdir(parents=True)
        (bare / "isac/pyvenv.cfg").write_text("home = /usr/bin\n")
        (bare / "build/odd").mkdir(parents=True)
        (bare / "build/odd/CMakeCache.txt").write_text("CMAKE_CACHEFILE_DIR:INTERNAL=/somewhere/else/not-build/odd\n")
        self.assertEqual(self.run_tool(bare, "--link")[0], 0)
        self.assertEqual(sorted(item.name for item in self.home.iterdir()), ["bare", "made here"])

    def test_a_renamed_checkout_names_its_former_path_and_is_linked_once(self):
        moved = self.home / "renamed"
        self.root.rename(moved)
        self.assertEqual(tool.former(moved), [self.root])
        self.assertEqual(tool.state_of(self.root, moved), "missing")
        status, said = self.run_tool(moved)
        self.assertEqual(status, 1, said)
        self.assertIn(f"was made at {self.root} and is now at {moved}", said)
        self.assertIn("make relink", said)
        self.assertFalse(os.path.lexists(self.root))

        status, said = self.run_tool(moved, "--link")
        self.assertEqual(status, 0, said)
        self.assertTrue(self.root.is_symlink())
        self.assertEqual(self.root.resolve(), moved)
        # Every path that was recorded resolves into the checkout again.
        self.assertEqual((self.root / BUILDS[0] / "CMakeCache.txt").resolve(), moved / BUILDS[0] / "CMakeCache.txt")
        for arguments in ((), ("--link",)):
            status, said = self.run_tool(moved, *arguments)
            self.assertEqual(status, 0, said)
            self.assertIn(f"{self.root} is a link to {moved}", said)

    def test_each_record_is_enough_and_a_second_move_links_both_paths(self):
        for name, given in (("venv only", {"builds": ()}), ("builds only", {"venv": False})):
            first = self.make(name, **given)
            first.rename(self.home / (name + " moved"))
            self.assertEqual(tool.former(self.home / (name + " moved")), [first], name)
        # Moved, linked, built on, and moved again: the environment names the first place, a build the second.
        second, third = self.home / "second", self.home / "third"
        self.root.rename(second)
        self.assertEqual(self.run_tool(second, "--link")[0], 0)
        (second / "build/c-late").mkdir()
        (second / "build/c-late/CMakeCache.txt").write_text(f"CMAKE_CACHEFILE_DIR:INTERNAL={second}/build/c-late\n")
        second.rename(third)
        self.assertEqual(tool.former(third), [self.root, second])
        self.assertEqual((tool.state_of(self.root, third), tool.state_of(second, third)), ("stale", "missing"))
        self.assertEqual(self.run_tool(third)[0], 1)
        status, said = self.run_tool(third, "--link")
        self.assertEqual(status, 0, said)
        self.assertEqual((self.root.resolve(), second.resolve()), (third, third))

    def test_a_path_that_is_taken_is_never_replaced(self):
        moved = self.home / "copy"
        self.root.rename(moved)
        other = self.make("made here")
        (other / "kept.txt").write_text("kept\n")
        for arguments in ((), ("--link",)):
            status, said = self.run_tool(moved, *arguments)
            self.assertEqual(status, 3, said)
            self.assertIn(f"{other} exists and is not this checkout", said)
        self.assertFalse(other.is_symlink())
        self.assertEqual((other / "kept.txt").read_text(), "kept\n")
        # A path inside the checkout, or above it, is no place for a link to it.
        self.assertEqual(tool.state_of(moved / "build", moved), "taken")
        self.assertEqual(tool.state_of(self.home, moved), "taken")

    def test_a_path_that_only_runs_name_is_given(self):
        named = self.home / "another place" / "of the runs"
        status, said = self.run_tool(self.root, "--from", str(named))
        self.assertEqual(status, 1, said)
        status, said = self.run_tool(self.root, "--link", "--from", str(named), "--from", str(self.root))
        self.assertEqual(status, 0, said)
        self.assertEqual(named.resolve(), self.root)
        self.assertFalse(self.root.is_symlink())


if __name__ == "__main__":
    unittest.main()
