"""Check the build script of the DU of Sprint 5.1 on a fabricated receiver build: python tests/test_native_du.py

scripts/native_du.py reads the compile flags and the link line of the target gnb, finds the two
functions the grant binding enters at in the archives of that link line, and writes an import file
for native/ocudu_adapter/du/CMakeLists.txt. No OCUDU build is needed here: the receiver build is a
directory with a flags.make, a link.txt and two small archives that a C++ compiler makes, whose
functions have the signatures of the pinned source. That also shows that the symbols the script
wraps are the ones a compiler gives those signatures.
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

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
        self.assertIn('"-DOCUDU_GNB_IMPORT=', text.replace("f\"-DOCUDU_GNB_IMPORT=", '"-DOCUDU_GNB_IMPORT='))


if __name__ == "__main__":
    unittest.main()
