"""Check the build script of the DU of Sprint 5.1 on a fabricated receiver build: python tests/test_native_du.py

scripts/native_du.py reads the compile flags and the link line of the target gnb, finds the two
functions the grant binding enters at in the archives of that link line, and writes an import file
for native/ocudu_adapter/du/CMakeLists.txt. No OCUDU build is needed here: the receiver build is a
directory with a flags.make, a link.txt and two small archives that a C++ compiler makes, whose
functions have the signatures of the pinned source. That also shows that the symbols the script
wraps are the ones a compiler gives those signatures.

The script also applies the correction of the scheduler to a copy of one source of the pin and
names the copy in the import. Here that source is a fabricated one with a hunk written for it:
the hunk applies where its header says and nowhere else, a source with another text is refused,
and so is a receiver build whose scheduler does not lie in the archive the DU links in front of.
"""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import native_du  # noqa: E402

DU_HIGH = ("namespace ocudu { namespace odu { struct du_high_configuration; struct du_high_dependencies;\n"
           "int make_du_high(const du_high_configuration&, const du_high_dependencies&) { return 1; } } }\n")
DU_LOW = ("namespace ocudu { namespace odu { struct du_low_config; struct du_low_dependencies;\n"
          "int make_du_low(const du_low_config&, du_low_dependencies&&) { return 2; } } }\n")
# The O-DU low of the pinned source is made by a function of its own, in the same archive. The
# binding does not wrap it: by the time it returns, the one connection of the upper PHY is made.
O_DU_LOW = ("namespace ocudu { namespace odu { struct o_du_low_config; struct o_du_low_dependencies;\n"
            "int make_o_du_low(const o_du_low_config&, o_du_low_dependencies&) { return 4; } } }\n")
OTHER = "namespace ocudu { int something_else() { return 3; } }\n"
# A source that stands for the one of the pinned scheduler, and a hunk that adds the call to it.
SCHEDULER = ("namespace ocudu {\nstruct slices { void config_applied(int) {} } slice_sched;\n"
             "struct cell { int ue_index = 0; } ue_cc;\nint handle_harq_ind(bool acknowledged)\n{\n"
             "  if (acknowledged) {\n    // the outcome of the contention resolution\n  }\n\n  return 0;\n}\n}\n")
HUNK = ("A comment before the file header is no part of the hunk.\n\n"
        "--- a/lib/scheduler/ue_scheduling/ue_event_manager.cpp\n+++ b/lib/scheduler/ue_scheduling/ue_event_manager.cpp\n"
        "@@ -5,6 +5,7 @@\n {\n   if (acknowledged) {\n     // the outcome of the contention resolution\n"
        "+    slice_sched.config_applied(ue_cc.ue_index);\n   }\n\n   return 0;\n")
FLAGS = ("CXX_DEFINES = -DENABLE_CUDA -DFMT_HEADER_ONLY\n"
         "CXX_INCLUDES = -I{source}/include -I{source}/external -I{source} -isystem /usr/local/cuda/include\n"
         "CXX_FLAGS = -O3 -Werror -std=gnu++17\n")


class FabricatedBuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.missing = [tool for tool in ("c++", "ar", "nm") if shutil.which(tool) is None]
        if cls.missing:
            return
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        cls.source, cls.build = root / "source", root / "build"
        (cls.source / "apps/gnb").mkdir(parents=True)
        (cls.source / "apps/gnb/gnb.cpp").write_text('int main() { auto unit = create_flexible_o_du_application_unit("gnb"); }\n')
        for entry in native_du.ENTRIES.values():
            header = cls.source / entry["header"]
            header.parent.mkdir(parents=True, exist_ok=True)
            name = entry["function"].rsplit("::", 1)[1]
            header.write_text(f"std::unique_ptr<x> {entry['declares']} config,\n    const more& dependencies);\n// {name}\n")
        recipe = cls.build / "apps/gnb/CMakeFiles/gnb.dir"
        recipe.mkdir(parents=True)
        (cls.build / "lib").mkdir()
        cls.archives = {}
        for name, text in (("ocudu_du_high", DU_HIGH), ("ocudu_o_du_low", DU_LOW + O_DU_LOW), ("ocudu_support", OTHER),
                           ("ocudu_o_du_low_only", O_DU_LOW)):
            (root / f"{name}.cpp").write_text(text)
            subprocess.run(["c++", "-c", str(root / f"{name}.cpp"), "-o", str(root / f"{name}.o")], check=True)
            cls.archives[name] = cls.build / "lib" / f"lib{name}.a"
            subprocess.run(["ar", "rcs", str(cls.archives[name]), str(root / f"{name}.o")], check=True)
        (recipe / "flags.make").write_text(FLAGS.format(source=cls.source))
        cls.recipe = recipe
        # The scheduler: its source, the recipe of the target that compiles it, and its archive, whose
        # member has the name CMake gives the object of that source.
        scheduler = cls.source / native_du.SCHED_SOURCE
        scheduler.parent.mkdir(parents=True)
        scheduler.write_text(SCHEDULER)
        cls.scheduler_recipe = cls.build / native_du.SCHED_TARGET_DIR / "CMakeFiles" / f"{native_du.SCHED_TARGET}.dir"
        cls.scheduler_recipe.mkdir(parents=True)
        (cls.scheduler_recipe / "flags.make").write_text(
            FLAGS.format(source=cls.source).replace("-O3", "-O2 -fno-rtti").replace("-DFMT_HEADER_ONLY", "-DSCHED_ONLY"))
        cls.patch = root / "0001.patch"
        cls.patch.write_text(HUNK)
        cls.hook = root / "hook.h"
        cls.hook.write_text("// the hook\n")
        subprocess.run(["c++", "-c", str(scheduler), "-o", str(root / native_du.SCHED_MEMBER)], check=True)
        for name, member in (("ocudu_sched", native_du.SCHED_MEMBER), ("ocudu_sched_other", "ocudu_support.o")):
            cls.archives[name] = cls.build / "lib" / name / native_du.SCHED_ARCHIVE
            cls.archives[name].parent.mkdir()
            subprocess.run(["ar", "rcs", str(cls.archives[name]), str(root / member)], check=True)
        cls.du_build = root / "du-build"

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "temporary", None):
            cls.temporary.cleanup()

    def setUp(self):
        if self.missing:
            self.skipTest("a fabricated receiver build needs " + ", ".join(self.missing))
        self.link("../../lib/libocudu_support.a ../../lib/libocudu_du_high.a ../../lib/libocudu_o_du_low.a")

    def link(self, archives, objects="CMakeFiles/gnb.dir/gnb.cpp.o", output="gnb"):
        (self.recipe / "link.txt").write_text(f"/usr/bin/c++ -O3 -Wl,--gc-sections -rdynamic {objects} -o {output} "
                                              f"{archives} -lcudart -lyaml-cpp -lpthread\n")

    def test_the_symbols_the_script_wraps_are_those_a_compiler_gives_the_signatures_of_the_pin(self):
        self.assertEqual(sorted(native_du.ENTRIES), ["MAKE_DU_HIGH", "MAKE_DU_LOW"])
        for name, archive in (("MAKE_DU_HIGH", "ocudu_du_high"), ("MAKE_DU_LOW", "ocudu_o_du_low")):
            symbol = native_du.ENTRIES[name]["symbol"]
            self.assertEqual(native_du.defined_symbols(self.archives[archive], {symbol}), {symbol})
            self.assertEqual(native_du.defined_symbols(self.archives["ocudu_support"], {symbol}), set())
        # The function that makes the O-DU low is another symbol, and the binding does not enter there.
        low = native_du.ENTRIES["MAKE_DU_LOW"]["symbol"]
        self.assertEqual(native_du.defined_symbols(self.archives["ocudu_o_du_low_only"], {low}), set())
        self.assertNotIn("make_o_du_low", json.dumps(native_du.ENTRIES))

    def test_the_import_names_the_recipe_of_the_target_gnb_and_where_the_binding_enters(self):
        text, facts = native_du.gnb_import(self.build, self.source)
        self.assertIn(f'set(OCUDU_GNB_SOURCE\n  "{self.source.resolve()}/apps/gnb/gnb.cpp")', text)
        self.assertIn('set(OCUDU_GNB_CXX_FLAGS\n  "-O3"\n  "-std=gnu++17")', text)   # -Werror is not carried over
        self.assertIn('set(OCUDU_GNB_CXX_DEFINES\n  "ENABLE_CUDA"\n  "FMT_HEADER_ONLY")', text)
        self.assertIn('set(OCUDU_GNB_SYSTEM_INCLUDES\n  "/usr/local/cuda/include")', text)
        self.assertIn('set(OCUDU_GNB_LINK_ITEMS\n  "-lcudart"\n  "-lyaml-cpp"\n  "-lpthread")', text)
        self.assertIn('set(OCUDU_GNB_LINK_OPTIONS\n  "-O3"\n  "-Wl,--gc-sections"\n  "-rdynamic")', text)
        for name, entry in native_du.ENTRIES.items():
            self.assertIn(f'set(OCUDU_GNB_SYMBOL_{name}\n  "{entry["symbol"]}")', text)
        self.assertEqual(text.count("libocudu_"), 3)
        self.assertTrue(facts["cuda"])
        self.assertEqual(facts["archives"], 3)
        self.assertEqual([Path(path).name for path in facts["archive_paths"]],
                         ["libocudu_support.a", "libocudu_du_high.a", "libocudu_o_du_low.a"])
        self.assertEqual(Path(facts["entries"]["MAKE_DU_HIGH"]["archive"]).name, "libocudu_du_high.a")
        self.assertEqual(Path(facts["entries"]["MAKE_DU_LOW"]["archive"]).name, "libocudu_o_du_low.a")
        self.assertEqual(facts["entries"]["MAKE_DU_LOW"]["function"], "ocudu::odu::make_du_low")
        self.assertEqual(facts["entries"]["MAKE_DU_LOW"]["header"], "include/ocudu/du/du_low/du_low_factory.h")
        self.assertEqual(facts["entries"]["MAKE_DU_HIGH"]["function"], "ocudu::odu::make_du_high")
        self.assertIsNone(facts["pinned_gnb_sha256"])

    def test_a_receiver_build_the_du_cannot_stand_in_is_refused_with_the_reason(self):
        self.link("../../lib/libocudu_support.a ../../lib/libocudu_du_high.a")
        with self.assertRaisesRegex(native_du.AdapterError, "no archive of the target gnb defines ocudu::odu::make_du_low"):
            native_du.gnb_import(self.build, self.source)
        # An archive that makes the O-DU low and not the DU low is not one the DU can stand in.
        self.link("../../lib/libocudu_du_high.a ../../lib/libocudu_o_du_low_only.a")
        with self.assertRaisesRegex(native_du.AdapterError, "no archive of the target gnb defines ocudu::odu::make_du_low"):
            native_du.gnb_import(self.build, self.source)
        self.link("../../lib/libocudu_du_high.a ../../lib/libocudu_missing.a")
        with self.assertRaisesRegex(native_du.AdapterError, "its target gnb was not built"):
            native_du.gnb_import(self.build, self.source)
        self.link("../../lib/libocudu_du_high.a", objects="CMakeFiles/gnb.dir/gnb.cpp.o CMakeFiles/gnb.dir/more.cpp.o")
        with self.assertRaisesRegex(native_du.AdapterError, "the DU compiles gnb.cpp alone"):
            native_du.gnb_import(self.build, self.source)
        self.link("../../lib/libocudu_du_high.a", output="gnb_split_8")
        with self.assertRaisesRegex(native_du.AdapterError, "expected gnb"):
            native_du.gnb_import(self.build, self.source)
        with self.assertRaisesRegex(native_du.AdapterError, "does not hold the target gnb"):
            native_du.gnb_import(self.build / "lib", self.source)
        header = self.source / native_du.ENTRIES["MAKE_DU_HIGH"]["header"]
        kept = header.read_text()
        try:
            header.write_text("std::unique_ptr<x> make_du_high(const other_configuration& config);\n")
            self.link("../../lib/libocudu_du_high.a ../../lib/libocudu_o_du_low.a")
            with self.assertRaisesRegex(native_du.AdapterError, "does not declare ocudu::odu::make_du_high as the binding wraps"):
                native_du.gnb_import(self.build, self.source)
        finally:
            header.write_text(kept)
        gnb = self.source / "apps/gnb/gnb.cpp"
        kept = gnb.read_text()
        try:
            gnb.write_text("int main() {}\n")
            with self.assertRaisesRegex(native_du.AdapterError, "the seam the DU stands in is gone"):
                native_du.gnb_import(self.build, self.source)
        finally:
            gnb.write_text(kept)

    def fabricated(self, **changes):
        """The constants of the script, set to the fabricated scheduler for one test."""
        values = dict({"SCHED_SOURCE_SHA256": hashlib.sha256(SCHEDULER.encode()).hexdigest(), "SCHED_PATCH": self.patch,
                       "SCHED_HOOK": self.hook, "ROOT": Path(self.temporary.name)}, **changes)
        for name, value in values.items():
            patcher = unittest.mock.patch.object(native_du, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_hunk_applies_where_its_header_says_and_nowhere_else(self):
        path = native_du.SCHED_SOURCE
        corrected = native_du.apply_hunks(SCHEDULER, HUNK, path)
        self.assertEqual(corrected, SCHEDULER.replace("resolution\n", "resolution\n    slice_sched.config_applied(ue_cc.ue_index);\n"))
        self.assertEqual(corrected.count("\n"), SCHEDULER.count("\n") + 1)
        # A blank context line may have lost its one space on the way through an editor.
        self.assertEqual(native_du.apply_hunks(SCHEDULER, HUNK.replace("   }\n\n", "   }\n \n"), path), corrected)
        refusals = (
            (SCHEDULER.replace("  if (acknowledged) {", "  if (acknowledged and true) {"), HUNK,
             r"hunk 1 of the correction of the scheduler does not apply at line 6: it expects '  if \(acknowledged\) \{'"),
            ("// a line more\n" + SCHEDULER, HUNK, "does not apply at line 5"),   # no offset is searched
            (SCHEDULER, HUNK.replace("ue_event_manager.cpp", "ue_repository.cpp"), "names .*ue_repository.cpp.*, expected"),
            (SCHEDULER, HUNK.replace("@@ -5,6 +5,7 @@", "@@ -5,6 +5,8 @@"), "holds 6 old and 7 new lines, and its header names 6 and 8"),
            (SCHEDULER, HUNK.replace("@@ -5,6 +5,7 @@", "@@ -5,6 +6,7 @@"), "names line 6 of the result, and the result has 5 there"),
            (SCHEDULER, HUNK[:HUNK.index("@@")], "holds no hunk"),
            (SCHEDULER, "no diff at all\n", "is no unified diff"),
            (SCHEDULER, HUNK + "\\ No newline at end of file\n", "which is no line of a hunk"),
            (SCHEDULER, HUNK + HUNK[HUNK.index("@@"):], "overlap or are out of order"),
        )
        for source, hunk, said in refusals:
            with self.subTest(said=said):
                with self.assertRaisesRegex(native_du.AdapterError, said):
                    native_du.apply_hunks(source, hunk, path)

    def test_the_import_names_the_corrected_copy_of_the_scheduler_and_the_recipe_of_its_target(self):
        self.fabricated()
        archives = [str(self.archives["ocudu_support"]), str(self.archives["ocudu_sched"])]
        text, facts = native_du.scheduler_import(self.build, self.source, self.du_build, archives)
        copy = self.du_build.resolve() / native_du.SCHED_COPY
        self.assertEqual(copy.read_text(), native_du.apply_hunks(SCHEDULER, HUNK, native_du.SCHED_SOURCE))
        self.assertIn(f'set(OCUDU_SCHED_SOURCE\n  "{copy}")', text)
        self.assertIn(f'set(OCUDU_SCHED_ORIGIN_DIR\n  "{(self.source / native_du.SCHED_SOURCE).resolve().parent}")', text)
        self.assertIn(f'set(OCUDU_SCHED_ARCHIVE\n  "{self.archives["ocudu_sched"]}")', text)
        self.assertIn(f'set(OCUDU_SCHED_MEMBER\n  "{native_du.SCHED_MEMBER}")', text)
        # The recipe is that of the target of the scheduler, and not that of the target gnb.
        self.assertIn('set(OCUDU_SCHED_CXX_FLAGS\n  "-O2"\n  "-fno-rtti"\n  "-std=gnu++17")', text)
        self.assertIn('set(OCUDU_SCHED_CXX_DEFINES\n  "ENABLE_CUDA"\n  "SCHED_ONLY")', text)
        self.assertIn(f'set(OCUDU_SCHED_INCLUDES\n  "{self.source}/include"', text)
        self.assertIn('set(OCUDU_SCHED_SYSTEM_INCLUDES\n  "/usr/local/cuda/include")', text)
        self.assertEqual((facts["member"], facts["target"], facts["function"]),
                         (native_du.SCHED_MEMBER, "ue_sched", "ocudu::ue_cell_event_manager::handle_harq_ind"))
        self.assertEqual(facts["source_sha256"], hashlib.sha256(SCHEDULER.encode()).hexdigest())
        self.assertEqual(facts["corrected_sha256"], hashlib.sha256(copy.read_bytes()).hexdigest())
        self.assertEqual(facts["patch_sha256"], hashlib.sha256(HUNK.encode()).hexdigest())
        # The source of the receiver is read and never written, and an unchanged copy keeps its time.
        self.assertEqual((self.source / native_du.SCHED_SOURCE).read_text(), SCHEDULER)
        before = copy.stat().st_mtime_ns
        native_du.scheduler_import(self.build, self.source, self.du_build, archives)
        self.assertEqual(copy.stat().st_mtime_ns, before)
        self.assertEqual(native_du.archive_members(self.archives["ocudu_sched"]), {native_du.SCHED_MEMBER})

    def test_a_scheduler_the_correction_was_not_written_for_is_refused_with_the_reason(self):
        archives = [str(self.archives["ocudu_sched"])]
        # The source of this test is not the file at the pin: with the hash of the pin it is refused.
        self.fabricated(SCHED_SOURCE_SHA256=native_du.SCHED_SOURCE_SHA256)
        with self.assertRaisesRegex(native_du.AdapterError, "the correction of the scheduler was written against "
                                    + native_du.SCHED_SOURCE_SHA256[:16] + ", the file at the pin. Read handle_harq_ind"):
            native_du.scheduler_import(self.build, self.source, self.du_build, archives)
        self.fabricated()
        with self.assertRaisesRegex(native_du.AdapterError, "does not hold the target ue_sched"):
            native_du.scheduler_import(self.build / "lib", self.source, self.du_build, archives)
        with self.assertRaisesRegex(native_du.AdapterError, "names 0 archives libocudu_sched.a, expected one"):
            native_du.scheduler_import(self.build, self.source, self.du_build, [str(self.archives["ocudu_support"])])
        with self.assertRaisesRegex(native_du.AdapterError, "names 2 archives libocudu_sched.a, expected one"):
            native_du.scheduler_import(self.build, self.source, self.du_build,
                                       archives + [str(self.archives["ocudu_sched_other"])])
        with self.assertRaisesRegex(native_du.AdapterError, "has no member ue_event_manager.cpp.o"):
            native_du.scheduler_import(self.build, self.source, self.du_build, [str(self.archives["ocudu_sched_other"])])
        # A hunk that applies and does not add the one call is no correction.
        other = Path(self.temporary.name) / "other.patch"
        other.write_text(HUNK.replace("slice_sched.config_applied(ue_cc.ue_index);", "slice_sched.config_applied(0);"))
        self.fabricated(SCHED_PATCH=other)
        with self.assertRaisesRegex(native_du.AdapterError, "does not add the one call"):
            native_du.scheduler_import(self.build, self.source, self.du_build, archives)

    def test_the_list_of_the_scheduler_side_is_checked_against_the_source(self):
        tool = Path(self.temporary.name) / "du_scheduler_symbols"
        listed = [{"symbol": "ocudu::odu::make_du_high", "file": native_du.ENTRIES["MAKE_DU_HIGH"]["header"]}]

        def write(items, status=0):
            tool.write_text("#!/bin/sh\n" + "".join(f"echo '{json.dumps(item)}'\n" for item in items) + f"exit {status}\n")
            tool.chmod(0o755)

        write(listed)
        found = native_du.scheduler_symbols(tool, self.source)
        self.assertEqual([(item["symbol"], item["file"]) for item in found],
                         [("ocudu::odu::make_du_high", "include/ocudu/du/du_high/du_high_factory.h")])
        self.assertEqual(len(found[0]["sha256"]), 64)
        write([{"symbol": "ocudu::upper_phy", "file": "include/ocudu/phy/upper/upper_phy.h"}])
        with self.assertRaisesRegex(native_du.AdapterError, "which the source of the receiver does not hold"):
            native_du.scheduler_symbols(tool, self.source)
        (self.source / "include/ocudu/phy/upper").mkdir(parents=True, exist_ok=True)
        (self.source / "include/ocudu/phy/upper/upper_phy.h").write_text("class upper_phy;\n")
        with self.assertRaisesRegex(native_du.AdapterError, "a header of a PHY"):
            native_du.scheduler_symbols(tool, self.source)
        write([{"symbol": "ocudu::ul_sched_info", "file": native_du.ENTRIES["MAKE_DU_HIGH"]["header"]}])
        with self.assertRaisesRegex(native_du.AdapterError, "does not name ul_sched_info"):
            native_du.scheduler_symbols(tool, self.source)
        write([])
        with self.assertRaisesRegex(native_du.AdapterError, "listed no symbol"):
            native_du.scheduler_symbols(tool, self.source)
        write(listed, status=1)
        with self.assertRaisesRegex(native_du.AdapterError, "exited with status 1"):
            native_du.scheduler_symbols(tool, self.source)


class ScriptTests(unittest.TestCase):
    def test_the_du_has_a_build_directory_and_a_receipt_of_its_own(self):
        adapter = native_du.native_adapter
        self.assertNotIn(native_du.DEFAULT_BUILD, (adapter.DEFAULT_BUILD, adapter.DEFAULT_BUILD_O3))
        self.assertNotIn(native_du.DEFAULT_BUILD_CONTROL, (adapter.DEFAULT_BUILD, adapter.DEFAULT_BUILD_O3))
        self.assertNotEqual(native_du.RECEIPT, adapter.RECEIPT)
        self.assertEqual(native_du.EXECUTABLES["du_gnb"], Path("du/du_gnb"))
        for name in ("grant_fixture", "grid_apply"):  # the tools that prepare the stimulus come from the same build
            self.assertEqual(native_du.EXECUTABLES[name], adapter.EXECUTABLES[name])

    def test_a_directory_without_a_receipt_and_the_builds_of_the_demonstration_are_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(native_du.AdapterError, "no DU receipt in"):
                native_du.verified_receipt(temp)
            (Path(temp) / native_du.RECEIPT).write_text(json.dumps({"schema": "isac-adapter-build/v1"}))
            with self.assertRaisesRegex(native_du.AdapterError, "is not a isac-du-build/v1 receipt"):
                native_du.verified_receipt(temp)
        self.assertEqual(native_du.passed_cases("1/3 Test  #1: du_gnb_version ...................   Passed    0.01 sec\n"
                                                "2/3 Test  #2: du_gnb_without_plan .............***Failed    0.01 sec\n"),
                         {"du_gnb_version"})
        self.assertRegex("du_gnb: split monolithic, no plan (ISAC_DU_PLAN is not set): the gNB of the pinned source",
                         native_du.STARTUP)

    def test_the_script_reads_the_adapter_script_and_changes_no_file_of_it(self):
        text = (ROOT / "scripts/native_du.py").read_text()
        self.assertTrue(text.isascii())
        self.assertIn("from scripts import native_adapter", text)
        self.assertNotRegex(text, r"native_adapter\.[A-Z_]+ = ")
        # The correction of the scheduler is a file of the DU, bound to the file of the pin by its hash,
        # and a DU without it is no DU of a receipt.
        self.assertTrue(native_du.SCHED_PATCH.is_file() and native_du.SCHED_HOOK.is_file())
        self.assertEqual(native_du.SCHED_PATCH.parent.relative_to(ROOT), Path("native/ocudu_adapter/du/pin"))
        self.assertRegex(native_du.SCHED_SOURCE_SHA256, r"^[0-9a-f]{64}$")
        self.assertIn(native_du.SCHED_SOURCE_SHA256, native_du.SCHED_PATCH.read_text().replace("\n", " "))
        self.assertIn(native_du.SCHED_TEST, native_du.CTEST_REQUIRED)
        self.assertIn('if not correction or not correction.get("linked"):', text)
        self.assertIn('"-DOCUDU_GNB_IMPORT=', text.replace("f\"-DOCUDU_GNB_IMPORT=", '"-DOCUDU_GNB_IMPORT='))


if __name__ == "__main__":
    unittest.main()
