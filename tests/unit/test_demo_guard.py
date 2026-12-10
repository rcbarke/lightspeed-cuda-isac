"""Sprint 4.7 unit gate (selector demo_guard): python tests/unit/test_demo_guard.py

The guard holds one record of the accepted demonstration, demo-baseline/v1, and compares a later
tree with it. This gate checks the record and every comparison on scratch trees, with a known
answer for each, and needs the standard library only:

  * on a scratch tree with a baseline of three frozen files, one changed byte fails static and
    names the file;
  * a new file native/sense_core/src/kernels/new_unit.cu is added and passes with make
    core-build named. A line add_subdirectory(du) added to native/ocudu_adapter/CMakeLists.txt
    is wired and passes with make adapter-build-o3 named, and a removed line of that file
    fails. One changed byte in an existing native source file, or its removal, is amended and
    fails;
  * a changed recipe of demo-test fails, and a new Makefile target passes;
  * a scenario list in which concurrent names runtime.delay_doppler native in place of
    reference fails and names the scenario and the key;
  * with equal input digests, logits of 8.864001 and 8.864001 pass, and 8.864001 against
    8.864003 fails at 1e-6. A replay that scores 959 of 960 reference windows fails with the
    missing key;
  * a loop in which seven of eight scenarios function fails and names the eighth;
  * a state file that names a live process makes lock refuse with the name of the deployment,
    a state file whose process is gone passes with that said, and one listed MPS client
    refuses;
  * amend without a tag is refused, and with one it writes version 2 with the hash of version
    1 and a reason that is not empty;
  * the two suites: a test of the demonstration that was edited or left its list fails, a
    shared tool that changed is touched and owes the demonstration suite until it passed on
    the new bytes, and a file of the twin owes nothing;
  * the tree: this checkout compares equal with a record that is collected from it, the runner
    resolves the launch specification of the eight scenarios on a bench double without a host
    path, and where a baseline is committed the tree is compared with it, so that the hosted
    workflow fails on a frozen file that changed.
"""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import demo_guard as guard  # noqa: E402
from ocudu_cuda_isac.evaluation import baseline as bl  # noqa: E402
from ocudu_cuda_isac.evaluation.baseline import BaselineError  # noqa: E402

NAMES = ["dsp_only", "capture_only", "ai_only", "concurrent", "reference_runtime", "time_slicing", "consumer_exit",
         "consumer_restart"]
WRITTEN = {"utc": "2026-12-08T12:00:00Z", "host": "scratch", "commit": None, "by": "tests/unit/test_demo_guard.py"}
LAUNCH = {"order": ["dsp_only", "concurrent"], "double": {"opportunities": 0},
          "scenarios": {"dsp_only": {"entry": {"arm": "dsp_only"}, "spec": {"arm": "dsp_only", "consumers": []}},
                        "concurrent": {"entry": {"arm": "concurrent",
                                                 "axes": {"runtime": {"cusense_like": "native",
                                                                      "delay_doppler": "reference"}}},
                                       "spec": {"arm": "concurrent", "consumers": [{"kind": "sense_host"}]}}}}
MAKEFILE = "PYTHON ?= python3\n.PHONY: help\n\nhelp:\n\t@echo help\n\n# A comment between two targets.\n" + "".join(
    f"{name}:\n\tbash scripts/{name.replace('.', '_').replace('-', '_')}.sh $(DEMO)\n\n" for name in bl.RECORDED_TARGETS)
FILES = {
    "experiments/demo/profile.json": json.dumps({"deployment": {"launch_config": "configs/integration/mps_pacing.json",
                                                                "levels_config": "configs/integration/demo_scorecard.json"},
                                                 "kpi_stream": {"cadence_hz": 2}}, indent=2) + "\n",
    "configs/integration/mps_pacing.json": '{"selector": "mps_pacing"}\n',
    "configs/integration/demo_scorecard.json": '{"selector": "demo_scorecard"}\n',
    "configs/integration/sense_core.json": '{"selector": "sense_core"}\n',
    "configs/episodes/demo_set.json": '{"set": "demo"}\n',
    "configs/grants/demo_51prb_4rx.json": '{"grant": "demo"}\n',
    "gui/index.html": "<html></html>\n",
    "patches/ocudu/series.json": '{"patches": ["0001-tap.patch"]}\n',
    "patches/ocudu/0001-tap.patch": "--- a\n+++ b\n",
    "patches/ocudu/README.md": "The series.\n",
    "native/ocudu_adapter/CMakeLists.txt": "project(adapter)\nadd_subdirectory(observer)\nadd_subdirectory(pacing)\n",
    "native/ocudu_adapter/README.md": "# Adapter\n\n| Ticket | Adds |\n|---|---|\n| S3.1 | pilot_ls |\n",
    "native/ocudu_adapter/observer/pilot_ls.cpp": "int main() { return 0; }\n",
    "native/obs_ring/include/obs/record.h": "#pragma once\n",
    "native/sense_core/CMakeLists.txt": "project(sense_core)\n",
    "native/sense_core/host/sense_host.cpp": "// The sensor process.\nint main() { return 0; }\n",
    "native/sense_core/src/kernels/units.h": "#pragma once\n",
    "tests/suites.json": json.dumps({"schema": bl.SUITES_SCHEMA,
                                     "demonstration": ["tests/test_replay.py", "tests/unit/test_pilot_ls.py"]}) + "\n",
    "tests/test_replay.py": "import unittest\n\n\nclass A(unittest.TestCase):\n    def test_one(self):\n        pass\n\n"
                            "    def test_two(self):\n        pass\n\n    def helper(self):\n        pass\n",
    "tests/unit/__init__.py": "",
    "tests/unit/test_pilot_ls.py": "import unittest\n\n\nclass B(unittest.TestCase):\n    def test_three(self):\n        pass\n",
    "tests/unit/pilot_ls_double.py": "FAKE = 1\n",
    "tests/integration/pilot_ls.py": "DRIVER = 1\n",
    "tests/test_twin.py": "import unittest\n\n\nclass C(unittest.TestCase):\n    def test_four(self):\n        pass\n",
    "tests/notes/test_never_found.py": "raise SystemExit('no package: discovery does not look here')\n",
    "src/ocudu_cuda_isac/evaluation/deployment.py": 'SCHEMA = "demo-deployment/v1"\nVISIT_SCHEMA = "demo-visit/v1"\n'
                                                    'START_FILE = "deployment.json"\nRECORD_SCHEMA = 1\n',
    "scripts/run_demo.py": 'SPEC_SCHEMA = "m1-arm/v1"\nprint("runner")\n',
    "scripts/accept_s4_5.sh": "#!/usr/bin/env bash\n",
    "build-demo.sh": "#!/usr/bin/env bash\n",
    "start-demo.sh": "#!/usr/bin/env bash\n",
    "stop-demo.sh": "#!/usr/bin/env bash\n",
    "pyproject.toml": "[project]\n",
    "Makefile": MAKEFILE,
    "docs/README.md": "Documents are in no group.\n",
}
FROZEN = ["configs/episodes/demo_set.json", "configs/grants/demo_51prb_4rx.json", "configs/integration/demo_scorecard.json",
          "configs/integration/mps_pacing.json", "experiments/demo/profile.json", "gui/index.html",
          "patches/ocudu/0001-tap.patch", "patches/ocudu/series.json"]


def write_tree(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def states(findings):
    return {item["name"]: item["state"] for item in findings}


class Case(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name).resolve()
        self.root = write_tree(self.scratch / "checkout", FILES)

    def record(self, hardware=None, root=None, launch=LAUNCH, **options):
        return bl.new_record(bl.collect(root or self.root, launch, **options), hardware, "the accepted tree", WRITTEN)

    def change(self, name, text=None, append=None):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text((path.read_text(encoding="utf-8") if append is not None else "") + (append or text or ""),
                        encoding="utf-8")

    def static(self, record, launch=LAUNCH):
        return bl.compare_static(record, self.root, launch)

    def one(self, record, name, launch=LAUNCH):
        return next(item for item in self.static(record, launch) if item["name"] == name)


class RecordTests(Case):
    def test_a_record_lists_every_group_of_the_tree_by_hash(self):
        record = self.record()
        self.assertEqual((record["schema"], record["version"], record["previous"], record["hardware"]),
                         ("demo-baseline/v1", 1, None, None))
        self.assertEqual(sorted(record["frozen"]), FROZEN)
        self.assertEqual(record["frozen"]["gui/index.html"], bl.file_sha256(self.root / "gui/index.html"))
        self.assertEqual(sorted(record["native"]["files"]),
                         sorted(name for name in FILES if name.startswith("native/")))
        # A build list and a README of a native tree may gain lines: the record keeps a digest of each line of them.
        self.assertEqual(sorted(record["native"]["wirable"]),
                         ["native/ocudu_adapter/CMakeLists.txt", "native/ocudu_adapter/README.md",
                          "native/sense_core/CMakeLists.txt"])
        self.assertEqual(len(record["native"]["wirable"]["native/ocudu_adapter/CMakeLists.txt"]), 4)
        # The demonstration suite: its modules with their test functions, and every file under tests/ beside them
        # but the modules of the twin and the list itself.
        self.assertEqual(record["suite"]["modules"], {"tests/test_replay.py": 2, "tests/unit/test_pilot_ls.py": 1})
        self.assertEqual(record["suite"]["cases"], 3)
        self.assertEqual(sorted(record["suite"]["files"]),
                         ["tests/integration/pilot_ls.py", "tests/notes/test_never_found.py", "tests/test_replay.py",
                          "tests/unit/__init__.py", "tests/unit/pilot_ls_double.py", "tests/unit/test_pilot_ls.py"])
        # What a deployment runs, without what another group lists. A document and the Makefile are in no group.
        self.assertEqual(sorted(record["shared"]),
                         ["build-demo.sh", "configs/integration/sense_core.json", "patches/ocudu/README.md",
                          "pyproject.toml", "scripts/accept_s4_5.sh", "scripts/run_demo.py",
                          "src/ocudu_cuda_isac/evaluation/deployment.py", "start-demo.sh", "stop-demo.sh"])
        listed = set(record["frozen"]) | set(record["native"]["files"]) | set(record["suite"]["files"]) | set(record["shared"])
        self.assertEqual(len(listed), len(record["frozen"]) + len(record["native"]["files"])
                         + len(record["suite"]["files"]) + len(record["shared"]))
        self.assertFalse(listed & {"docs/README.md", "Makefile", "tests/suites.json", "tests/test_twin.py"})
        self.assertEqual(sorted(record["recipes"]["targets"]), sorted(bl.RECORDED_TARGETS))
        self.assertEqual(record["recipes"]["targets"]["demo-test"],
                         {"prerequisites": "", "recipe": ["bash scripts/demo_test.sh $(DEMO)"]})
        self.assertEqual((record["recipes"]["variables"], "help" in record["recipes"]["names"]),
                         ({"PYTHON": "PYTHON ?= python3"}, True))
        # A schema name is a constant whose value names a version. A file name and a number are none.
        self.assertEqual(record["schemas"], {"scripts/run_demo.py:SPEC_SCHEMA": "m1-arm/v1",
                                             "src/ocudu_cuda_isac/evaluation/deployment.py:SCHEMA": "demo-deployment/v1",
                                             "src/ocudu_cuda_isac/evaluation/deployment.py:VISIT_SCHEMA": "demo-visit/v1"})
        self.assertEqual(record["launch"], LAUNCH)
        self.assertEqual(states(self.static(record)),
                         {"frozen": "pass", "native": "pass", "suite": "pass", "recipes": "pass", "schemas": "pass",
                          "launch": "pass", "shared": "pass"})

    def test_a_record_is_written_once_read_back_and_never_holds_itself(self):
        record = self.record()
        path = self.root / bl.BASELINE_FILE
        sha256 = bl.write_record(path, record)
        self.assertEqual(bl.load_record(path), (record, sha256))
        self.assertTrue(path.read_bytes().isascii())
        with self.assertRaisesRegex(BaselineError, "exists already. A baseline is written once and replaced only by an "
                                                   "amendment"):
            bl.write_record(path, record)
        # The record lies beside the profile, and a later collection does not list it.
        self.assertEqual(bl.collect(self.root, LAUNCH), {key: record[key] for key in ("frozen", "native", "suite", "shared",
                                                                                      "recipes", "schemas", "launch")})
        self.assertNotIn(bl.BASELINE_FILE, bl.snapshot(self.root))
        path.write_text("{}\n")
        with self.assertRaisesRegex(BaselineError, "a baseline is a demo-baseline/v1 object with exactly"):
            bl.load_record(path)
        for change, message in (({"version": 2}, "version 1 has no record before it"),
                                ({"previous": {"version": 0, "sha256": "x", "tag": "t"}}, "version 1 has no record"),
                                ({"frozen": []}, "the group frozen of a baseline maps a path to its hash")):
            with self.assertRaisesRegex(BaselineError, message):
                bl.check_record(dict(record, **change))
        with self.assertRaisesRegex(BaselineError, "a record names its reason"):
            bl.new_record(bl.collect(self.root, LAUNCH), None, " ", WRITTEN)

    def test_a_product_of_the_host_is_no_file_of_the_tree(self):
        # What an interpreter, an editable install and a tool leave in a tree is made on each host and never
        # committed. A record that listed it would hold for the host that wrote it and for no clone.
        record, before = self.record(), bl.snapshot(self.root)
        for name in ("src/ocudu_cuda_isac.egg-info/SOURCES.txt", "src/ocudu_cuda_isac/__pycache__/deployment.cpython-312.pyc",
                     "scripts/__pycache__/run_demo.cpython-312.pyc", "scripts/run_demo.pyc", "tests/.pytest_cache/v/lastfailed",
                     "tests/unit/__pycache__/test_pilot_ls.cpython-312.pyc", "native/sense_core/.cache/index",
                     "native/sense_core/python/_sense_core.pyd"):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text("made here\n")
        self.assertEqual(self.record(), record)
        self.assertEqual(bl.snapshot(self.root), before)
        self.assertEqual(states(self.static(record)),
                         {"frozen": "pass", "native": "pass", "suite": "pass", "recipes": "pass", "schemas": "pass",
                          "launch": "pass", "shared": "pass"})
        copy = guard.scratch_copy(self.root, self.scratch / "copy")
        self.assertEqual(bl.snapshot(copy), before)
        self.assertFalse(list(copy.rglob("*.egg-info")) + list(copy.rglob("__pycache__")))
        # A file whose own name begins with a dot is a file of the tree, and so is a source file of any name.
        self.assertFalse(bl.local_product(("native", "sense_core", ".clang-format")))
        self.assertFalse(bl.local_product(("src", "ocudu_cuda_isac", "evaluation", "baseline.py")))
        self.assertTrue(bl.local_product(("src", "ocudu_cuda_isac.egg-info", "PKG-INFO")))

    def test_a_tree_that_lacks_what_rule_g2_freezes_is_no_tree_to_record(self):
        with self.assertRaisesRegex(BaselineError, "a record holds the launch specification of every scenario"):
            bl.collect(self.root)
        for name, message in (("gui/index.html", "the tree holds no gui/index.html: rule G2 freezes it"),
                              ("configs/grants/demo_51prb_4rx.json", "the tree holds no grant record"),
                              ("patches/ocudu/0001-tap.patch", "no receiver patch"),
                              ("experiments/demo/profile.json", "cannot read the profile")):
            kept = (self.root / name).read_text()
            (self.root / name).unlink()
            with self.assertRaisesRegex(BaselineError, message):
                bl.collect(self.root, LAUNCH)
            (self.root / name).write_text(kept)
        self.change("Makefile", MAKEFILE.replace("demo-kpi:", "demo-other:"))
        with self.assertRaisesRegex(BaselineError, "the Makefile holds no target demo-kpi: the record keeps its recipe"):
            bl.collect(self.root, LAUNCH)


class StaticTests(Case):
    def test_one_changed_byte_of_three_frozen_files_fails_and_names_the_file(self):
        # The card's vector: a scratch tree whose baseline holds three frozen files.
        tree = write_tree(self.scratch / "three", {name: FILES[name] for name in (
            "experiments/demo/profile.json", "configs/integration/mps_pacing.json",
            "configs/integration/demo_scorecard.json", "tests/suites.json", "tests/test_replay.py",
            "tests/unit/__init__.py", "tests/unit/test_pilot_ls.py", "Makefile")})
        record = bl.new_record(bl.collect(tree, strict=False), None, "three frozen files", WRITTEN)
        self.assertEqual(sorted(record["frozen"]), ["configs/integration/demo_scorecard.json",
                                                    "configs/integration/mps_pacing.json", "experiments/demo/profile.json"])
        self.assertEqual(bl.compare_frozen(record, tree)["state"], "pass")
        data = bytearray((tree / "experiments/demo/profile.json").read_bytes())
        data[data.index(b"2")] = ord("4")  # cadence_hz 4 in place of 2: one byte
        (tree / "experiments/demo/profile.json").write_bytes(bytes(data))
        found = bl.compare_frozen(record, tree)
        self.assertEqual((found["state"], found["amended"]), ("fail", ["experiments/demo/profile.json (other bytes)"]))
        self.assertIn("amended: experiments/demo/profile.json (other bytes). Rule G2 freezes these files", found["detail"])
        self.assertFalse(bl.passed(bl.compare_static(record, tree, None)))
        (tree / "configs/integration/mps_pacing.json").unlink()
        self.assertEqual(bl.compare_frozen(record, tree)["amended"],
                         ["configs/integration/mps_pacing.json (gone)", "experiments/demo/profile.json (other bytes)"])

    def test_every_frozen_file_of_the_tree_is_held_and_a_file_beside_one_is_free(self):
        record = self.record()
        for name in FROZEN:
            kept = (self.root / name).read_text()
            self.change(name, append=" ")
            found = self.one(record, "frozen")
            self.assertEqual((found["state"], found["amended"]), ("fail", [f"{name} (other bytes)"]), name)
            self.change(name, kept)
        # The study gets its own grant records and episode sets beside those of the demonstration.
        self.change("configs/grants/ota_273prb_4rx.json", "{}\n")
        self.change("configs/episodes/research_set.json", "{}\n")
        self.change("experiments/conference/profile.json", "{}\n")
        self.change("docs/README.md", "Another text.\n")
        self.assertEqual(set(states(self.static(record)).values()), {"pass"})

    def test_a_native_tree_grows_by_new_files_and_wired_lines_and_changes_by_nothing_else(self):
        record = self.record()
        # ---- A new unit in a new file: added, with the rebuild of its tree.
        self.change("native/sense_core/src/kernels/new_unit.cu", "// a new unit\n")
        found = self.one(record, "native")
        self.assertEqual((found["state"], found["added"], found["wired"], found["rebuilds"]),
                         ("pass", ["native/sense_core/src/kernels/new_unit.cu"], [], ["make core-build"]))
        self.assertIn("added: native/sense_core/src/kernels/new_unit.cu. A receipt binds every file of its tree: rebuild "
                      "with make core-build", found["detail"])
        # ---- A build list that gained a line: wired, with the rebuild of the adapter.
        self.change("native/ocudu_adapter/CMakeLists.txt", append="add_subdirectory(du)\n")
        found = self.one(record, "native")
        self.assertEqual((found["state"], found["wired"], found["rebuilds"]),
                         ("pass", ["native/ocudu_adapter/CMakeLists.txt"], ["make adapter-build-o3", "make core-build"]))
        self.assertIn("wired: native/ocudu_adapter/CMakeLists.txt", found["detail"])
        self.assertIn("rebuild with make adapter-build-o3 and make core-build", found["detail"])
        # A README of a tree may gain the row that names a new target, in the middle of its table.
        self.change("native/ocudu_adapter/README.md", FILES["native/ocudu_adapter/README.md"] + "| S5.1 | du |\n")
        self.assertEqual(self.one(record, "native")["wired"],
                         ["native/ocudu_adapter/CMakeLists.txt", "native/ocudu_adapter/README.md"])
        # ---- A removed line of the build list fails, and so does one that was edited.
        self.change("native/ocudu_adapter/CMakeLists.txt", "project(adapter)\nadd_subdirectory(pacing)\nadd_subdirectory(du)\n")
        found = self.one(record, "native")
        self.assertEqual((found["state"], found["amended"]),
                         ("fail", ["native/ocudu_adapter/CMakeLists.txt (line 2 of the baseline is gone or changed)"]))
        self.change("native/ocudu_adapter/CMakeLists.txt",
                    "project(adapter)\nadd_subdirectory(pacing)\nadd_subdirectory(observer)\n")
        self.assertEqual(self.one(record, "native")["state"], "fail")  # the lines of the baseline, in another order
        self.change("native/ocudu_adapter/CMakeLists.txt", FILES["native/ocudu_adapter/CMakeLists.txt"])
        # ---- One changed byte in an existing source file, or its removal: amended.
        self.change("native/sense_core/host/sense_host.cpp", "// The sensor process!\nint main() { return 0; }\n")
        found = self.one(record, "native")
        self.assertEqual((found["state"], found["amended"]), ("fail", ["native/sense_core/host/sense_host.cpp (other bytes)"]))
        self.assertIn("amended: native/sense_core/host/sense_host.cpp (other bytes). Rule G3", found["detail"])
        (self.root / "native/sense_core/host/sense_host.cpp").unlink()
        self.assertEqual(self.one(record, "native")["amended"], ["native/sense_core/host/sense_host.cpp (gone)"])
        # A header of the ring is bound by both receipts.
        self.change("native/obs_ring/src/new.cpp", "// new\n")
        self.assertEqual(self.one(record, "native")["rebuilds"], ["make adapter-build-o3", "make core-build"])

    def test_lines_that_were_only_gained_are_told_from_lines_that_were_lost(self):
        self.assertEqual(bl.lost_lines(["a", "b", "c"], ["a", "x", "b", "c", "y"]), [])
        self.assertEqual(bl.lost_lines(["a", "b", "c"], ["a", "c"]), [2])
        self.assertEqual(bl.lost_lines(["a", "b", "a"], ["a", "b"]), [3])
        self.assertEqual(bl.lost_lines(["a", "b"], ["b", "a"]), [2])
        self.assertEqual(bl.lost_lines([], ["a"]), [])

    def test_a_changed_recipe_fails_and_a_new_target_passes(self):
        record = self.record()
        self.change("Makefile", MAKEFILE + "accept-s5.1:\n\tbash scripts/accept_s5_1.sh\n\ntest-demo:\n\techo demo\n")
        found = self.one(record, "recipes")
        self.assertEqual((found["state"], found["new"]), ("pass", ["accept-s5.1", "test-demo"]))
        self.assertIn("new targets: accept-s5.1, test-demo", found["detail"])
        # The help of the Makefile gains a line with every target, and is no recipe of the record.
        self.change("Makefile", MAKEFILE.replace("\t@echo help\n", "\t@echo help\n\t@echo more\n"))
        self.assertEqual(self.one(record, "recipes")["state"], "pass")
        self.change("Makefile", MAKEFILE.replace("bash scripts/demo_test.sh $(DEMO)", "bash scripts/demo_test.sh --loops 1"))
        found = self.one(record, "recipes")
        self.assertEqual((found["state"], found["changed"]), ("fail", ["the recipe of demo-test changed"]))
        self.change("Makefile", MAKEFILE.replace("accept-s3.6:\n\tbash scripts/accept_s3_6.sh $(DEMO)\n\n", ""))
        self.assertEqual(self.one(record, "recipes")["changed"], ["the target accept-s3.6 is gone"])
        self.change("Makefile", MAKEFILE.replace("demo:\n", "demo: env\n"))
        self.assertEqual(self.one(record, "recipes")["changed"], ["the recipe of demo changed"])
        self.change("Makefile", MAKEFILE.replace("PYTHON ?= python3", "PYTHON ?= python3.11"))
        self.assertEqual(self.one(record, "recipes")["changed"], ["the variable PYTHON is defined otherwise"])

    def test_the_recipes_of_a_makefile_are_read_as_make_reads_them(self):
        targets, variables = bl.recipes_of(
            "A ?= 1\nB := $(shell date)\n.PHONY: one two\n# comment\none: two three\n\tfirst \\\n\t    second\n\n"
            "# A comment and a blank line end no recipe.\n\tthird\ntwo:\n\t@echo two\nfour.5: \n")
        self.assertEqual(targets, {"one": {"prerequisites": "two three", "recipe": ["first \\", "    second", "third"]},
                                   "two": {"prerequisites": "", "recipe": ["@echo two"]},
                                   "four.5": {"prerequisites": "", "recipe": []}})
        self.assertEqual(variables, {"A": "A ?= 1", "B": "B := $(shell date)"})

    def test_a_schema_name_that_changed_fails_and_a_new_one_passes(self):
        record = self.record()
        self.change("src/ocudu_cuda_isac/evaluation/campaign.py", 'SCHEMA = "campaign/v1"\n')
        found = self.one(record, "schemas")
        self.assertEqual(found["state"], "pass")
        self.assertIn("1 were added since", found["detail"])
        self.change("scripts/run_demo.py", 'SPEC_SCHEMA = "m1-arm/v2"\nprint("runner")\n')
        found = self.one(record, "schemas")
        self.assertEqual((found["state"], found["changed"]),
                         ("fail", ["scripts/run_demo.py:SPEC_SCHEMA is 'm1-arm/v2' and was 'm1-arm/v1'"]))
        self.change("scripts/run_demo.py", 'print("runner")\n')
        self.assertEqual(self.one(record, "schemas")["changed"], ["scripts/run_demo.py:SPEC_SCHEMA (m1-arm/v1) is gone"])

    def test_a_scenario_that_resolves_otherwise_fails_and_names_the_scenario_and_the_key(self):
        record = self.record()
        other = copy.deepcopy(LAUNCH)
        other["scenarios"]["concurrent"]["entry"]["axes"]["runtime"]["delay_doppler"] = "native"
        found = bl.compare_launch(record["launch"], other)
        self.assertEqual((found["state"], found["changed"]),
                         ("fail", ['concurrent: entry.axes.runtime.delay_doppler is "native" and the baseline holds '
                                   '"reference"']))
        self.assertIn("Rule G8: what the runner resolves for a scenario does not change", found["detail"])
        other = copy.deepcopy(LAUNCH)
        other["scenarios"]["concurrent"]["spec"]["consumers"].append({"kind": "obs_tail"})
        self.assertEqual(bl.compare_launch(record["launch"], other)["changed"],
                         ['concurrent: spec.consumers is [{"kind": "sense_host"}, {"kind": "obs_tail"}] and the baseline '
                          'holds [{"kind": "sense_host"}]'])
        other = copy.deepcopy(LAUNCH)
        other["order"] = ["concurrent", "dsp_only"]
        self.assertEqual(bl.compare_launch(record["launch"], other)["changed"],
                         ["the list names concurrent, dsp_only and the baseline dsp_only, concurrent"])
        other = copy.deepcopy(LAUNCH)
        other["double"]["opportunities"] = 64
        self.assertEqual(bl.compare_launch(record["launch"], other)["changed"],
                         ["the bench double: opportunities is 64 and the baseline holds 0"])
        found = bl.compare_launch(record["launch"], {"problem": "DeploymentError: unknown runtime"})
        self.assertEqual((found["state"], found["detail"]),
                         ("fail", "the launch specifications cannot be resolved: DeploymentError: unknown runtime"))
        self.assertEqual(bl.compare_launch(record["launch"], None)["state"], "fail")
        self.assertEqual(bl.compare_launch(record["launch"], copy.deepcopy(LAUNCH))["state"], "pass")

    def test_two_json_values_are_compared_by_the_path_of_each_key(self):
        self.assertEqual(bl.differences({"a": 1, "b": {"c": [1, 2]}}, {"a": 1, "b": {"c": [1, 3]}}), [("b.c[1]", 2, 3)])
        self.assertEqual(bl.differences({"a": 1}, {"b": 2}), [("a", 1, None), ("b", None, 2)])
        self.assertEqual(bl.differences([1, 2], [1, 2, 3]), [("", [1, 2], [1, 2, 3])])
        self.assertEqual(bl.differences({"a": 1}, {"a": 1.0}), [("a", 1, 1.0)])
        self.assertEqual(bl.differences({"a": None}, {"a": None}), [])


class SuiteTests(Case):
    def test_discovery_finds_a_module_where_unittest_finds_it(self):
        self.assertEqual(bl.test_modules(self.root), ["tests/test_replay.py", "tests/test_twin.py",
                                                      "tests/unit/test_pilot_ls.py"])
        self.assertEqual(bl.suites_of(self.root), {"demo": ["tests/test_replay.py", "tests/unit/test_pilot_ls.py"],
                                                   "twin": ["tests/test_twin.py"]})
        self.assertEqual(bl.count_cases(self.root / "tests/test_replay.py"), 2)
        self.change("tests/suites.json", json.dumps({"schema": bl.SUITES_SCHEMA,
                                                     "demonstration": ["tests/test_replay.py", "tests/test_gone.py"]}))
        with self.assertRaisesRegex(BaselineError, "tests/suites.json names tests/test_gone.py, which is no test module"):
            bl.suites_of(self.root)
        for text, message in (("[]", "is a test-suites/v1 object"), ("{", "cannot read tests/suites.json"),
                              (json.dumps({"schema": bl.SUITES_SCHEMA, "demonstration": ["a", "a"]}), "names each test "
                                                                                                    "module")):
            self.change("tests/suites.json", text)
            with self.assertRaisesRegex(BaselineError, message):
                bl.load_suites(self.root)

    def test_a_test_of_the_demonstration_is_not_edited_and_its_suite_does_not_shrink(self):
        record = self.record()
        # A new test of the twin, and a test that the twin edits, change nothing of the demonstration suite.
        self.change("tests/unit/test_du_grants.py", "import unittest\n")
        self.change("tests/test_twin.py", "import unittest\n")
        found = self.one(record, "suite")
        self.assertEqual((found["state"], found["cases"], found["twin"]),
                         ("pass", 3, ["tests/test_twin.py", "tests/unit/test_du_grants.py"]))
        # An edited test, an edited double and an edited driver of an accepted gate are amended.
        for name in ("tests/unit/test_pilot_ls.py", "tests/unit/pilot_ls_double.py", "tests/integration/pilot_ls.py"):
            kept = (self.root / name).read_text()
            self.change(name, append="# edited\n")
            found = self.one(record, "suite")
            self.assertEqual((found["state"], found["amended"]), ("fail", [f"{name} (other bytes)"]), name)
            self.assertIn("Rule G9: no test of the demonstration is edited", found["detail"])
            self.change(name, kept)
        # A module that left the list is a test that no longer runs with its suite.
        self.change("tests/suites.json", json.dumps({"schema": bl.SUITES_SCHEMA, "demonstration": ["tests/test_replay.py"]}))
        found = self.one(record, "suite")
        self.assertEqual((found["state"], found["dropped"]), ("fail", ["tests/unit/test_pilot_ls.py"]))
        self.assertIn("tests/suites.json no longer lists tests/unit/test_pilot_ls.py", found["detail"])
        self.change("tests/suites.json", FILES["tests/suites.json"])
        (self.root / "tests/test_replay.py").unlink()
        self.assertEqual(self.one(record, "suite")["state"], "fail")

    def test_a_shared_tool_that_changed_is_touched_and_owes_the_suite_until_it_passed_on_the_new_bytes(self):
        record = self.record()
        # No pass of the suite on this host: owed.
        found = bl.suite_state(record, self.root, bl.load_receipt(self.root))
        self.assertEqual((found["state"], found["owed"]), ("note", True))
        self.assertIn("build/demo/suite.json holds no pass of the demonstration suite on this host", found["detail"])
        receipt = bl.receipt(self.root, 3, 0, 1.5, {"utc": "2026-12-08T13:00:00Z"})
        self.assertEqual((receipt["schema"], receipt["ran"], receipt["skipped"]), ("demo-suite-receipt/v1", 3, 0))
        (self.root / "build/demo").mkdir(parents=True)
        (self.root / bl.RECEIPT_FILE).write_text(json.dumps(receipt))
        found = bl.suite_state(record, self.root, bl.load_receipt(self.root))
        self.assertEqual((found["state"], found["owed"], found["changed"]), ("pass", False, []))
        self.assertIn("its last pass on this host, 2026-12-08T13:00:00Z, ran on the bytes that this tree holds", found["detail"])
        self.assertIn("3 tests, 0 skipped. It is owed again at the end of the stage", found["detail"])
        # ---- A patch of the twin that only adds files owes nothing: the common case.
        for name in ("src/ocudu_cuda_isac/evaluation/ota_ledger.py", "scripts/run_campaign.py", "tests/unit/test_ota_ledger.py",
                     "configs/integration/ota_ledger.json", "experiments/conference/profile.json", "docs/README.md"):
            self.change(name, "# new\n")
        self.change("Makefile", MAKEFILE + "accept-s11.5:\n\tbash scripts/accept_s11_5.sh\n")
        self.assertEqual(states(self.static(record))["shared"], "pass")
        found = bl.suite_state(record, self.root, bl.load_receipt(self.root))
        # A document, the Makefile and the workflow are read by tests of the suite and run by no deployment: the
        # suite is not owed for them before the patch is accepted, and they are named.
        self.assertEqual((found["state"], found["owed"], found["changed"], found["documents"]),
                         ("pass", False, [], ["Makefile", "docs/README.md"]))
        self.assertIn("Since then Makefile, docs/README.md changed, which its tests read and no deployment runs: it is "
                      "not owed for that, and runs on these bytes at the end of the stage", found["detail"])
        # A gate that would otherwise run the suite reads the receipt strictly: a document counts as a source does.
        current, said = bl.receipt_state(self.root, bl.load_receipt(self.root), record)
        self.assertEqual((current, said), (False, "Makefile, docs/README.md have other bytes than at its last pass on "
                                                  "this host (2026-12-08T13:00:00Z)"))
        (self.root / ".github/workflows").mkdir(parents=True)
        (self.root / ".github/workflows/portable.yml").write_text("name: portable\n")
        self.assertEqual(bl.suite_state(record, self.root, bl.load_receipt(self.root))["documents"],
                         [".github/workflows/portable.yml", "Makefile", "docs/README.md"])
        (self.root / bl.RECEIPT_FILE).write_text(json.dumps(bl.receipt(self.root, 3, 0, 1.5, {"utc": "2026-12-08T14:00:00Z"})))
        self.assertEqual(bl.receipt_state(self.root, bl.load_receipt(self.root), record, complete=True)[0], True)
        self.assertEqual(bl.suite_state(record, self.root, bl.load_receipt(self.root))["documents"], [])
        # ---- A shared tool that gained an option: touched, which passes, and the suite is owed.
        self.change("scripts/run_demo.py", append='print("an option")\n')
        found = self.one(record, "shared")
        self.assertEqual((found["state"], found["touched"]), ("note", ["scripts/run_demo.py"]))
        self.assertIn("Rule G8 lets a shared tool gain entries and options", found["detail"])
        self.assertTrue(bl.passed(self.static(record)))
        found = bl.suite_state(record, self.root, bl.load_receipt(self.root))
        self.assertEqual((found["state"], found["owed"], found["changed"]), ("note", True, ["scripts/run_demo.py"]))
        self.assertIn("owed: scripts/run_demo.py has other bytes than at its last pass on this host", found["detail"])
        # ---- After a pass on the new bytes it is owed no longer, and the tool stays touched against the baseline.
        (self.root / bl.RECEIPT_FILE).write_text(json.dumps(bl.receipt(self.root, 3, 0, 1.5, {"utc": "2026-12-09T09:00:00Z"})))
        self.assertFalse(bl.suite_state(record, self.root, bl.load_receipt(self.root))["owed"])
        self.assertEqual(self.one(record, "shared")["state"], "note")
        # A new native file is compiled by the builds that the suite makes: owed, although no group lists it.
        self.change("native/sense_core/src/kernels/new_unit.cu", "// new\n")
        self.assertEqual(bl.suite_state(record, self.root, bl.load_receipt(self.root))["changed"],
                         ["native/sense_core/src/kernels/new_unit.cu"])
        (self.root / bl.RECEIPT_FILE).write_text("{}")
        self.assertIsNone(bl.load_receipt(self.root))


class DeployedTests(unittest.TestCase):
    def windows(self, count=960):
        return [{"id": f"1/{episode:016x}/{period}", "input_sha256": f"{episode:04x}{period:060x}", "logit": 8.864001,
                 "cell": [3, 4]} for episode in range(count // 8) for period in range(8)]

    def test_the_same_input_gives_the_same_logit_within_one_millionth_and_the_same_cell(self):
        reference = self.windows()
        found = bl.compare_windows(reference, copy.deepcopy(reference))
        self.assertEqual((found["reference"], found["replayed"], found["compared"], found["other_input"], found["largest"],
                          found["problems"]), (960, 960, 960, [], 0.0, []))
        # 8.864001 against 8.864003: two millionths apart, with equal input digests.
        replayed = copy.deepcopy(reference)
        replayed[7]["logit"] = 8.864003
        found = bl.compare_windows(reference, replayed)
        self.assertEqual(len(found["problems"]), 1)
        self.assertIn("window 1/0000000000000000/7: the same input gives the logit 8.864003 and the baseline holds "
                      "8.864001, 2e-06 apart", found["problems"][0])
        self.assertAlmostEqual(found["largest"], 2e-6, places=9)
        replayed[7]["logit"] = 8.8640015  # half a millionth: inside the tolerance
        self.assertEqual(bl.compare_windows(reference, replayed)["problems"], [])
        # The same logit in another cell of the location grid.
        replayed[7]["logit"], replayed[7]["cell"] = 8.864001, [3, 5]
        self.assertEqual(bl.compare_windows(reference, replayed)["problems"],
                         ["window 1/0000000000000000/7: the same input gives the cell [3, 5] and the baseline holds [3, 4]"])
        replayed[7]["logit"] = float("nan")
        self.assertEqual(len(bl.compare_windows(reference, replayed)["problems"]), 1)

    def test_a_window_that_the_replay_did_not_score_fails_with_its_key_and_another_input_is_no_finding(self):
        reference = self.windows()
        replayed = copy.deepcopy(reference)
        del replayed[100]
        found = bl.compare_windows(reference, replayed)
        self.assertEqual((found["replayed"], found["compared"], found["problems"]),
                         (959, 959, ["the replay scored no window 1/000000000000000c/4"]))
        # A window whose input has another digest was given another input: counted, compared with nothing.
        replayed = copy.deepcopy(reference)
        replayed[5].update(input_sha256="f" * 64, logit=-3.0, cell=[0, 0])
        found = bl.compare_windows(reference, replayed)
        self.assertEqual((found["compared"], found["other_input"], found["problems"]),
                         (959, ["1/0000000000000000/5"], []))
        # When no window was given the input of the reference, nothing was shown.
        for item in replayed:
            item["input_sha256"] = "e" * 64
        found = bl.compare_windows(reference, replayed)
        self.assertEqual((found["compared"], found["problems"]),
                         (0, ["none of the 960 windows was given the input of the reference: nothing was compared"]))
        decision = {"window": {"id": "1/00000000000000aa/3"}, "input": {"sha256": "ab" * 32, "index": 0},
                    "score": {"logit": 8.864001, "probability": 0.99}, "location": {"cell": (3, 4), "position_m": [1.0, 2.0]}}
        self.assertEqual(bl.window_of(decision), {"id": "1/00000000000000aa/3", "input_sha256": "ab" * 32,
                                                  "logit": 8.864001, "cell": [3, 4]})

    def visits(self, failing=None, loops=2):
        made = []
        for loop in range(loops):
            for name in NAMES:
                fails = (loop, name) == failing
                made.append({"loop": loop, "scenario": name, "visit": f"{loop:04d}/{name}", "state": "ended",
                             "graded_loop": loop == 1, "verdict": "fails" if fails else "functions",
                             "first_failed": "streams" if fails else None,
                             "detail": "the visit did not produce decisions.cusense_like" if fails else None,
                             "counts": None if name == "ai_only" else {
                                 "radio.releases.offered": 960, "radio.releases.released": 958,
                                 "radio.tb.cuda.decoded": 958, "radio.tb.cuda.resident": 958,
                                 "radio.tb.cuda.payload_mismatch": 0, "radio.tb.cuda.scheduled": 960,
                                 "radio.lead_in.decodes": 6, "radio.tb.cuda.offered_bits": 123,
                                 "sensing.cusense_like.windows.eligible": 320, "sensing.cusense_like.windows.timely": 319}})
        return made

    def test_a_loop_in_which_seven_of_eight_scenarios_function_fails_and_names_the_eighth(self):
        self.assertEqual(bl.functioning(self.visits(), NAMES, 2), [])
        wrong = bl.functioning(self.visits(failing=(1, "consumer_restart")), NAMES, 2)
        self.assertEqual(wrong, ["0001/consumer_restart does not function: it fails at streams: the visit did not produce "
                                 "decisions.cusense_like"])
        # A loop that did not visit the whole list in its order, and a visit that was interrupted.
        visits = self.visits()
        gone = visits.pop(10)
        self.assertEqual(bl.functioning(visits, NAMES, 2),
                         ["loop 1 visited " + ", ".join(name for name in NAMES if name != gone["scenario"])
                          + " and the list names " + ", ".join(NAMES)])
        visits = self.visits()
        visits[3].update(state="interrupted", verdict=None)
        self.assertEqual(bl.functioning(visits, NAMES, 2), ["0000/concurrent does not function: it was interrupted"])
        self.assertEqual(bl.functioning(self.visits(loops=1), NAMES, 2)[0][:23], "loop 1 visited nothing ")

    def test_every_released_block_decodes_and_the_counts_that_the_schedule_fixes_are_those_of_the_record(self):
        visits = self.visits()
        self.assertEqual(bl.decodes(visits), (14 * 958, 14 * 958, []))
        visits[0]["counts"]["radio.tb.cuda.decoded"] = 957
        visits[9]["counts"]["radio.tb.cuda.payload_mismatch"] = 1
        visits[12]["counts"]["radio.tb.cuda.resident"] = 0
        released, decoded, wrong = bl.decodes(visits)
        self.assertEqual((decoded, len(wrong)), (14 * 958 - 1, 3))
        self.assertIn("0000/dsp_only: 957 of 958 released blocks decoded", wrong[0])
        self.assertIn("1 with other bytes", wrong[1])
        self.assertEqual(len(bl.decodes(visits, resident=False)[2]), 2)  # a rehearsal has no resident path
        # What the schedule and the entries fix: the names of the gate of Sprint 4.3.
        counts = self.visits()[0]["counts"]
        fixed = bl.fixed_counts(counts)
        self.assertEqual(fixed, {"radio.lead_in.decodes": 6, "radio.releases.offered": 960, "radio.tb.cuda.offered_bits": 123,
                                 "radio.tb.cuda.scheduled": 960, "sensing.cusense_like.windows.eligible": 320})
        self.assertEqual(bl.fixed_counts(None), {})
        recorded = {"dsp_only": fixed, "concurrent": fixed}
        self.assertEqual(bl.compare_counts(recorded, {"dsp_only": dict(fixed), "concurrent": dict(fixed)}), [])
        other = dict(fixed, **{"radio.releases.offered": 480})
        self.assertEqual(bl.compare_counts(recorded, {"dsp_only": other}),
                         ["concurrent: no visit of the graded loop",
                          "dsp_only: radio.releases.offered is 480 and the baseline holds 960"])

    def test_a_median_beyond_its_tripwire_is_named_and_fails_nothing(self):
        visit = {"figures": {"service_us": {"p50": 175.6}, "sensing": {"cusense_like": {
            "boundary_us": {"p50": 141.1}, "latency_us": {"p50": 1764.6}}}}}
        now = bl.medians_of(visit)
        self.assertEqual(now, {"pusch_service": 175.6, "cusense_boundary": 141.1, "first_sample_to_decision": 1764.6})
        self.assertEqual(bl.medians_of({"figures": None}), dict.fromkeys(now))
        # Two sessions differ by 10 to 14 us with one build: inside both tripwires.
        self.assertEqual(bl.moved({"pusch_service": 189.0, "cusense_boundary": 155.0}, now), [])
        self.assertEqual(bl.moved({"pusch_service": 140.0, "cusense_boundary": 200.0, "first_sample_to_decision": 9.0}, now),
                         [("cusense_boundary", 200.0, 141.1, 50.0), ("pusch_service", 140.0, 175.6, 30.0)])
        self.assertEqual(bl.moved({"pusch_service": None}, now), [])
        self.assertEqual(bl.TRIPWIRES_US, {"pusch_service": 30.0, "cusense_boundary": 50.0})


class FakeHost:
    """The processes of a host, as a test names them: {pid: (arguments, start, working directory)}."""

    def __init__(self, processes=None):
        self.processes = dict(processes or {})

    def pids(self):
        return sorted(self.processes)

    def args_of(self, pid):
        return self.processes.get(int(pid), (None,))[0]

    def start_of(self, pid):
        return self.processes.get(int(pid), (None, None))[1]

    def cwd_of(self, pid):
        return self.processes.get(int(pid), (None, None, None))[2]


class LockTests(Case):
    RUN = "results/runs/demo-spark-ecf8-20261208T120000Z"

    def demo_state(self, pid=4242):
        (self.root / "build/demo").mkdir(parents=True, exist_ok=True)
        (self.root / bl.DEMO_STATE).write_text(f"run={self.RUN}\nlog=build/demo/x.log\nmode=remote\nssh=a@b\npid={pid}\n"
                                               "url=http://127.0.0.1:8765/?viewer=remote\n")

    def test_a_free_host_passes_every_line(self):
        found = bl.lock_findings(self.root, FakeHost({1: ("init", 1, "/")}), None)
        self.assertEqual(states(found), {"deployment": "pass", "runner": "pass", "mps": "pass", "study": "pass"})
        self.assertTrue(bl.passed(found))
        self.assertIn("no MPS control daemon of this checkout answers", found[2]["detail"])
        self.assertIn("lists no client", bl.lock_findings(self.root, FakeHost(), [])[2]["detail"])

    def test_a_state_file_that_names_a_live_deployment_refuses_with_its_name_and_a_process_that_is_gone_passes(self):
        self.demo_state()
        live = FakeHost({4242: ("make demo-page DEMO=--gui-viewer remote --gui-wait 300", 77, str(self.root))})
        found = bl.lock_findings(self.root, live, None)
        self.assertEqual((found[0]["state"], bl.passed(found)), ("fail", False))
        self.assertEqual(found[0]["detail"],
                         f"the deployment {self.RUN} is live (process 4242, make demo-page): one deployment or one "
                         "experiment runs on a host. End it: ./stop-demo.sh")
        # The process is gone: the state names a deployment that ended, and that is said.
        found = bl.lock_findings(self.root, FakeHost(), None)
        self.assertEqual((found[0]["state"], bl.passed(found)), ("pass", True))
        self.assertEqual(found[0]["detail"], f"build/demo/current names {self.RUN}, and its process 4242 is gone: no "
                                             "deployment is live")
        # Its number went to another process, which is no deployment.
        self.assertTrue(bl.passed(bl.lock_findings(self.root, FakeHost({4242: ("bash", 99, "/")}), None)))

    def test_one_listed_mps_client_refuses_and_so_does_a_runner_that_the_scripts_did_not_start(self):
        found = bl.lock_findings(self.root, FakeHost(), [5150])
        self.assertEqual((states(found)["mps"], bl.passed(found)), ("fail", False))
        self.assertEqual(found[2]["detail"], "the MPS server lists the client(s) 5150: the GPU is in use. Read it: make "
                                             "mps-status")
        self.assertEqual(found[2]["clients"], [5150])
        host = FakeHost({700: ("isac/bin/python scripts/run_demo.py --loops 4", 5, str(self.root)),
                         701: ("isac/bin/python scripts/run_demo.py", 6, "/another/checkout"),
                         702: ("vi scripts/run_demo.py", 7, str(self.root))})
        found = bl.lock_findings(self.root, host, None)
        self.assertEqual((states(found)["runner"], found[1]["pids"]), ("fail", [700]))
        self.assertIn("a deployment of this checkout runs that ./start-demo.sh did not start (process 700)", found[1]["detail"])

    def test_a_run_of_the_study_holds_the_host_for_its_process_and_no_longer(self):
        host = FakeHost({810: ("python scripts/run_campaign.py", 12345, str(self.root))})
        with self.assertRaisesRegex(BaselineError, "process 999 is no process of this host"):
            bl.hold(self.root, "s94-spark-001", 999, host, "2026-12-08T12:00:00Z")
        with self.assertRaisesRegex(BaselineError, "a hold names its run in one line"):
            bl.hold(self.root, "a=b", 810, host, "2026-12-08T12:00:00Z")
        path = bl.hold(self.root, "s94-spark-001", 810, host, "2026-12-08T12:00:00Z")
        self.assertEqual(path.read_text(), "schema=host-hold/v1\nrun=s94-spark-001\npid=810\nstart=12345\n"
                                           "since=2026-12-08T12:00:00Z\n")
        found = bl.lock_findings(self.root, host, None)
        self.assertEqual((states(found)["study"], bl.passed(found)), ("fail", False))
        self.assertIn("the run s94-spark-001 of the study holds this host (process 810)", found[3]["detail"])
        # The process that holds it asks for itself, and is not refused by its own hold.
        self.assertTrue(bl.passed(bl.lock_findings(self.root, host, None, me=810)))
        # The process ended, and its number went to a later one: another start, so nothing holds the host.
        later = FakeHost({810: ("python other.py", 99999, "/")})
        found = bl.lock_findings(self.root, later, None)
        self.assertEqual(states(found)["study"], "pass")
        self.assertIn("names s94-spark-001, and its process 810 is gone: nothing holds the host", found[3]["detail"])
        self.assertFalse(bl.release(self.root, 811))
        self.assertTrue(bl.release(self.root, 810))
        self.assertFalse((self.root / bl.STUDY_STATE).exists())
        self.assertFalse(bl.release(self.root))

    def test_the_host_of_this_process_is_read_from_proc(self):
        host = bl.Host()
        if host.start_of(os.getpid()) is None:
            self.skipTest("this host has no /proc")
        self.assertIn(os.getpid(), host.pids())
        self.assertIn("python", host.args_of(os.getpid()).lower())
        self.assertEqual(host.cwd_of(os.getpid()), os.getcwd())
        self.assertIsNone(host.args_of(2 ** 22 + 1))
        # The start that the lock compares is the one that start-demo.sh reads with sed and cut.
        read = subprocess.run(["bash", "-c", "sed 's/.*) //' /proc/$1/stat | cut -d ' ' -f 20", "x", str(os.getpid())],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(read.stdout.strip(), str(host.start_of(os.getpid())))
        bl.hold(self.root, "guard-here", os.getpid(), host, "2026-12-08T12:00:00Z")
        self.assertFalse(bl.passed(bl.lock_findings(self.root, host, None)))
        self.assertTrue(bl.passed(bl.lock_findings(self.root, host, None, me=os.getpid())))


class AmendTests(Case):
    def test_an_amendment_needs_a_tag_and_a_reason_and_writes_the_next_version(self):
        hardware = {"reference": {"run": "s47-spark-001"}}
        first = self.record(hardware)
        sha256 = bl.write_record(self.root / bl.BASELINE_FILE, first)
        self.change("experiments/demo/profile.json", append="\n")
        static = bl.collect(self.root, LAUNCH)
        with self.assertRaisesRegex(BaselineError, "an amendment needs a tag of the tree before it: the tag is the "
                                                   r"fallback for a showing \(git tag demo-baseline-1"):
            bl.amend(first, sha256, static, hardware, "the profile moved to calibrated", WRITTEN, None, None)
        with self.assertRaisesRegex(BaselineError, "the tag demo-baseline-1 does not hold the baseline in force, version 1 "
                                                   f"{sha256[:16]}: it holds none"):
            bl.amend(first, sha256, static, hardware, "the profile moved to calibrated", WRITTEN, "demo-baseline-1", None)
        with self.assertRaisesRegex(BaselineError, "it holds 0000000000000000"):
            bl.amend(first, sha256, static, hardware, "a reason", WRITTEN, "demo-baseline-1", "0" * 64)
        with self.assertRaisesRegex(BaselineError, "an amendment names its reason"):
            bl.amend(first, sha256, static, hardware, "  ", WRITTEN, "demo-baseline-1", sha256)
        second, listed = bl.amend(first, sha256, static, hardware, "the profile moved to calibrated (S4.6)", WRITTEN,
                                  "demo-baseline-1", sha256)
        self.assertEqual((second["version"], second["previous"], second["reason"]),
                         (2, {"version": 1, "sha256": sha256, "tag": "demo-baseline-1"},
                          "the profile moved to calibrated (S4.6)"))
        self.assertEqual(listed, {"frozen": ["experiments/demo/profile.json: other bytes"]})
        self.assertEqual((bl.tag_of(first), bl.tag_of(second)), ("demo-baseline-1", "demo-baseline-2"))
        # The tree compares equal with the record in force again, and nothing is amended without a change.
        self.assertEqual(self.one(second, "frozen")["state"], "pass")
        with self.assertRaisesRegex(BaselineError, "nothing that the record lists changed"):
            bl.amend(first, sha256, {key: first[key] for key in static}, hardware, "no change", WRITTEN, "demo-baseline-1",
                     sha256)
        third, listed = bl.amend(second, bl.text_sha256(bl.record_text(second)), static,
                                 {"reference": {"run": "guard-spark-002"}}, "a host change", WRITTEN, "demo-baseline-2",
                                 bl.text_sha256(bl.record_text(second)))
        self.assertEqual((third["version"], listed), (3, {"hardware": ["reference.run"]}))

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_the_tag_of_a_baseline_holds_it_in_its_tree(self):
        record = self.record()
        sha256 = bl.write_record(self.root / bl.BASELINE_FILE, record)
        found = guard.tag_finding(self.root, record, sha256)
        self.assertEqual(found["state"], "note")  # no Git metadata at all
        self.assertIn('git tag -a demo-baseline-1 -m "Baseline 1 of the accepted demonstration"', found["detail"])
        git = ["git", "-C", str(self.root), "-c", "user.name=A Test", "-c", "user.email=test@example.invalid",
               "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]
        for arguments in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "the accepted tree"]):
            subprocess.run(git + arguments, check=True, capture_output=True, timeout=120)
        self.assertEqual(guard.tag_finding(self.root, record, sha256)["state"], "note")  # committed and not tagged
        self.assertIsNone(guard.tagged_baseline(self.root, "demo-baseline-1"))
        subprocess.run(git + ["tag", "-a", "demo-baseline-1", "-m", "Baseline 1"], check=True, capture_output=True, timeout=120)
        self.assertEqual(guard.tagged_baseline(self.root, "demo-baseline-1"), sha256)
        found = guard.tag_finding(self.root, record, sha256)
        self.assertEqual((found["state"], found["detail"]),
                         ("pass", f"the tag demo-baseline-1 holds this baseline, {sha256[:16]}: its tree is the fallback "
                                  "for a showing"))
        self.assertEqual(len(guard.commit_of(self.root)), 40)
        # A baseline that was written again without an amendment is not the one its tag holds.
        other = bl.text_sha256(bl.record_text(dict(record, reason="another reason")))
        found = guard.tag_finding(self.root, record, other)
        self.assertEqual(found["state"], "fail")
        self.assertIn(f"the tag demo-baseline-1 holds another baseline, {sha256[:16]}", found["detail"])


class CommandTests(Case):
    def run_guard(self, *arguments):
        said, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(errors):
            try:
                status = guard.main([str(word) for word in arguments])
            except SystemExit as stop:
                status = stop.code
        return status, said.getvalue(), errors.getvalue()

    def test_static_prints_the_lines_of_a_gate_and_ends_with_the_status_of_its_findings(self):
        tree = guard.scratch_copy(ROOT, self.scratch / "copy")
        # The copy holds what the check static and the demonstration suite read, and nothing that a host made.
        self.assertFalse((tree / "results").exists() or (tree / "isac").exists() or (tree / "build").exists())
        self.assertEqual(bl.snapshot(tree), bl.snapshot(ROOT))
        launch = guard.resolve_launch(tree)
        self.assertNotIn("problem", launch)
        record = bl.new_record(bl.collect(tree, launch), None, "the tree of this test", WRITTEN)
        path = self.scratch / "baseline.json"
        sha256 = bl.write_record(path, record)
        status, said, errors = self.run_guard("static", "--root", tree, "--baseline", path, "--record",
                                              self.scratch / "static.json")
        self.assertEqual((status, errors), (0, ""), said)
        lines = said.splitlines()
        self.assertEqual([line.split(":")[0] for line in lines],
                         ["PASS  S4.7 static baseline", "PASS  S4.7 static frozen", "PASS  S4.7 static native",
                          "PASS  S4.7 static suite", "PASS  S4.7 static recipes", "PASS  S4.7 static schemas",
                          "PASS  S4.7 static launch", "PASS  S4.7 static shared", "NOTE  S4.7 static demonstration suite",
                          "NOTE  S4.7 static tag"])
        self.assertIn(f"is version 1 of demo-baseline/v1, {sha256[:16]}, written on scratch at 2026-12-08T12:00:00Z: the "
                      "tree of this test", lines[0])
        made = json.loads((self.scratch / "static.json").read_text())
        self.assertEqual((made["schema"], made["check"], made["passed"], made["baseline"], made["demonstration_suite_owed"]),
                         ("demo-guard-check/v1", "static", True, {"version": 1, "sha256": sha256}, True))
        # ---- The three faults that the gate seeds, each in a copy of the tree and never in the checkout.
        source = tree / "native/sense_core/host/sense_host.cpp"
        kept = source.read_bytes()
        source.write_bytes(kept + b"// a changed comment\n")
        status, said, _ = self.run_guard("static", "--root", tree, "--baseline", path)
        self.assertEqual(status, 1)
        self.assertIn("FAIL  S4.7 static native: amended: native/sense_core/host/sense_host.cpp (other bytes)", said)
        source.write_bytes(kept)
        profile = tree / bl.PROFILE
        kept = profile.read_text(encoding="ascii")
        self.assertIn('"cadence_hz": 2', kept)
        profile.write_text(kept.replace('"cadence_hz": 2', '"cadence_hz": 4'), encoding="ascii")
        status, said, _ = self.run_guard("static", "--root", tree, "--baseline", path)
        self.assertEqual(status, 1)
        self.assertIn("FAIL  S4.7 static frozen: amended: experiments/demo/profile.json (other bytes)", said)
        self.assertIn("PASS  S4.7 static launch", said)  # the cadence of the stream is no part of a launch
        # A list that the rules of a deployment refuse cannot be resolved, and static says so.
        changed = json.loads(kept)
        changed["scenarios"]["list"][3]["axes"]["runtime"]["delay_doppler"] = "native"
        profile.write_text(json.dumps(changed), encoding="ascii")
        status, said, _ = self.run_guard("static", "--root", tree, "--baseline", path)
        self.assertEqual(status, 1)
        self.assertIn("FAIL  S4.7 static launch: the launch specifications cannot be resolved: DeploymentError", said)
        # A list that they accept and that resolves otherwise names the scenario and the key.
        changed = json.loads(kept)
        changed["scenarios"]["list"][5]["axes"]["gpu_sharing"] = "mps_priority"
        profile.write_text(json.dumps(changed), encoding="ascii")
        status, said, _ = self.run_guard("static", "--root", tree, "--baseline", path)
        self.assertEqual(status, 1)
        self.assertIn('FAIL  S4.7 static launch: time_slicing: asked.control is "mps_priority" and the baseline holds '
                      '"mps_default"', said)
        profile.write_text(kept, encoding="ascii")
        self.assertEqual(self.run_guard("static", "--root", tree, "--baseline", path)[0], 0)
        # ---- Evidence is never overwritten, and a tree without a record says what writes one.
        status, _, errors = self.run_guard("static", "--root", tree, "--baseline", path, "--record",
                                           self.scratch / "static.json")
        self.assertEqual(status, 2)
        self.assertIn("already exists. Evidence is never overwritten", errors)
        # The copy holds the record of the checkout once the gate has written one: here it is a tree without one.
        (tree / bl.BASELINE_FILE).unlink(missing_ok=True)
        status, _, errors = self.run_guard("static", "--root", tree)
        self.assertEqual(status, 2)
        self.assertIn("no baseline is recorded yet. The gate of Sprint 4.7 writes it on the DGX Spark", errors)
        for command in ("built", "deployed"):
            status, said, _ = self.run_guard(command, "--baseline", path, "--run-dir", self.scratch / command)
            self.assertEqual(status, 1, command)
            self.assertIn(f"FAIL  S4.7 {command} hardware: the baseline holds no hardware part", said)
            self.assertFalse((self.scratch / command).exists())

    def test_a_recorded_input_is_named_by_its_place_in_the_checkout_through_any_link(self):
        # A record holds no path of a host. The accepted records of a checkout that was renamed name it by its
        # former path, which is a link to it, and a directory of a checkout may be a link to another disk.
        home, disk = self.scratch / "home/checkout", self.scratch / "disk/runs"
        (home / "build").mkdir(parents=True)
        (disk / "s36-run/engine").mkdir(parents=True)
        (disk / "s36-run/engine/engine.json").write_text("{}\n")
        (self.scratch / "home/former").symlink_to(home, target_is_directory=True)
        (home / "results").symlink_to(disk, target_is_directory=True)
        for named in (home / "results/s36-run/engine/engine.json",
                      self.scratch / "home/former/results/s36-run/engine/engine.json",
                      self.scratch / "home/former/../checkout/results/s36-run/engine/engine.json"):
            self.assertEqual(guard.place(home, named), "results/s36-run/engine/engine.json", named)
            self.assertEqual(guard.place(self.scratch / "home/former", named), "results/s36-run/engine/engine.json")
        self.assertEqual(guard.place(home, home / "build/sense-core/sense_host"), "build/sense-core/sense_host")
        self.assertEqual(guard.place(home, self.scratch / "home/former"), ".")
        self.assertEqual(guard.run_of(home, self.scratch / "home/former/results/s47-run/demo_guard/write"),
                         "results/s47-run/demo_guard/write")
        # A path that only resolves into the checkout is placed there, and one outside it is returned as it is.
        (self.scratch / "elsewhere").symlink_to(home / "build", target_is_directory=True)
        self.assertEqual(guard.place(home, self.scratch / "elsewhere/sense-core"), "build/sense-core")
        outside = self.scratch / "disk/episodes/set"
        self.assertEqual(guard.place(home, outside), str(outside))
        self.assertEqual(guard.run_of(home, outside), "episodes/set")
        self.assertEqual(guard.host_paths(None, {"inputs": {"path": guard.place(home, outside)}, "run": "results/x"}),
                         [str(outside)])
        # The interpreter of an environment is a link to that of the host: what a launch names is the link.
        (home / "isac/bin").mkdir(parents=True)
        (home / "isac/bin/python").symlink_to(sys.executable)
        self.assertEqual(guard.named(self.scratch / "home/former/isac/bin/python"), str(home / "isac/bin/python"))
        self.assertNotEqual(guard.named(home / "isac/bin/python"), guard.named(sys.executable))

    def test_lock_takes_the_host_for_a_process_and_gives_it_back(self):
        if bl.Host().start_of(os.getpid()) is None:
            self.skipTest("this host has no /proc")
        tree = write_tree(self.scratch / "host", {bl.PROFILE: FILES[bl.PROFILE],
                                                  "configs/integration/mps_pacing.json": "{}\n"})
        site = guard.Site(ROOT, state=tree)
        self.assertEqual((guard.Site(tree).state, site.root, site.state), (tree, ROOT, tree))
        self.assertTrue(bl.passed(guard.lock_findings(site)))
        with guard.Held(site, "guard-here"):
            self.assertEqual(bl.state_of(tree / bl.STUDY_STATE)["run"], "guard-here")
            self.assertEqual(bl.state_of(tree / bl.STUDY_STATE)["pid"], str(os.getpid()))
            self.assertFalse(bl.passed(guard.lock_findings(site)))
            self.assertTrue(bl.passed(guard.lock_findings(site, os.getpid())))
        self.assertFalse((tree / bl.STUDY_STATE).exists())
        # A deployment that is live is refused before anything is held.
        (tree / "build/demo").mkdir(parents=True)
        (tree / bl.DEMO_STATE).write_text(f"run=results/runs/demo-x\npid={os.getpid()}\n")

        class Live(bl.Host):
            def args_of(self, pid):
                return "make demo-page DEMO=--gui-viewer remote"

        kept = bl.Host
        bl.Host = Live
        try:
            with self.assertRaisesRegex(guard.GuardError, "the host is not free: the deployment results/runs/demo-x is live"):
                with guard.Held(site, "guard-here"):
                    self.fail("the host was held beside a live deployment")
        finally:
            bl.Host = kept
        self.assertFalse((tree / bl.STUDY_STATE).exists())


class TreeTests(unittest.TestCase):
    FILES = ("src/ocudu_cuda_isac/evaluation/baseline.py", "scripts/demo_guard.py", "scripts/run_tests.py",
             "scripts/accept_s4_7.sh", "tests/unit/test_demo_guard.py", "tests/unit/test_demo_guard_driver.py",
             "tests/integration/demo_guard.py", "tests/test_accept_s4_7.py", "tests/test_suites.py", "tests/suites.json",
             "configs/integration/demo_guard.json", "docs/interfaces/DEMO_GUARD.md", "start-demo.sh", "Makefile",
             ".github/workflows/portable.yml")

    def test_files_are_ascii_and_do_not_name_the_project(self):
        # The working name lives on line 1 of the top-level README and nowhere else.
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        files = self.FILES + ((bl.BASELINE_FILE,) if (ROOT / bl.BASELINE_FILE).is_file() else ())
        for relative in files:
            data = (ROOT / relative).read_bytes()
            self.assertTrue(data.isascii(), relative)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), relative)
        # The gates of the earlier sprints keep their lines: this sprint adds a gate, the suites and the guard.
        make = (ROOT / "Makefile").read_text(encoding="ascii")
        for line in ("test:\n\tPYTHONPATH=src $(PYTHON) scripts/run_tests.py --suite twin\n",
                     "test-demo:\n\tPYTHONPATH=src $(PYTHON) scripts/run_tests.py --suite demo\n",
                     "test-all:\n\tPYTHONPATH=src $(PYTHON) scripts/run_tests.py --suite all\n",
                     "check: pins test smoke\n",
                     "accept-s4.7:\n\tbash scripts/accept_s4_7.sh\n",
                     "demo-guard:\n\tisac/bin/python scripts/demo_guard.py $(or $(CHECK),static) $(GUARD)\n",
                     "accept-s4.5:\n\tbash scripts/accept_s4_5.sh $(if $(S44_RUN),--s44-run $(S44_RUN)) "
                     "$(if $(LOOPS),--loops $(LOOPS)) \\\n",
                     "demo-page:\n\tisac/bin/python scripts/run_demo.py --gui on $(DEMO)\n"):
            self.assertIn(line, make, line)

    def imports(self, path):
        import ast
        found = []
        for node in ast.walk(ast.parse((ROOT / path).read_text(encoding="ascii"))):
            if isinstance(node, ast.Import):
                found += [(0, alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                found.append((node.level, node.module or ""))
        return found

    def test_the_record_asks_nothing_of_the_machine_and_the_guard_deploys_with_the_runner(self):
        # The record and its comparisons import the standard library and nothing else: no script, no reader, no clock.
        for level, name in self.imports("src/ocudu_cuda_isac/evaluation/baseline.py"):
            self.assertEqual(level, 0, name)
            self.assertIn(name.split(".")[0], sys.stdlib_module_names, name)
        body = (ROOT / "src/ocudu_cuda_isac/evaluation/baseline.py").read_text(encoding="ascii").split('"""', 2)[2]
        for refused in ("subprocess", "import time", "import run_demo", "import run_m1", "Popen", "datetime", "platform",
                        "sys.path"):
            self.assertNotIn(refused, body, refused)
        # The guard resolves a launch with the Bench of the runner and deploys through its main: it holds no second
        # implementation of either, starts no process of a visit, and writes into no tracked file.
        script = (ROOT / "scripts/demo_guard.py").read_text(encoding="ascii")
        for needed in ("bench._spec(item, entry, feed, where)", "run_demo.driver(\"launch\")", "status = run_demo.main(arguments)",
                       'arguments = ["--loops", str(loops), "--kpi", "on", "--gui", "off", "--output-dir", str(out)]',
                       '"--archive", str(records)', '"--evidence", "audit"', "with Held(site, run_of(site.root, out)):",
                       'readers()["cusense"].open_output(out)', "native_adapter.verified_receipt(",
                       "native_core.verified_receipt(", '"build-demo.sh"), "--check"]'):
            self.assertIn(needed, script, needed)
        for refused in ("sense_host_command(", "receiver_command(", "run_m1.launch(", "os.kill(", "git\", \"tag\"",
                        "git\", \"commit\""):
            self.assertNotIn(refused, script, refused)
        self.assertEqual((guard.LOOPS, guard.REFERENCE_SCENARIO, guard.REPLAYING_SCENARIO), (2, "capture_only", "ai_only"))
        # What the schedule fixes is named as the gate of Sprint 4.3 names it.
        import importlib.util
        spec = importlib.util.spec_from_file_location("advisor_demo_gate", ROOT / "tests/integration/advisor_demo.py")
        gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate)
        self.assertEqual((bl.FIXED, bl.FIXED_ENDS), (gate.FIXED, gate.FIXED_ENDS))
        self.assertEqual(bl.LOGIT_TOLERANCE,
                         json.loads((ROOT / "configs/integration/mps_pacing.json").read_text(encoding="ascii"))
                         ["expect"]["same_input_logit_tolerance"])

    def test_the_runner_resolves_the_eight_scenarios_on_a_bench_double_without_a_host_path(self):
        launch = guard.resolve_launch()
        self.assertNotIn("problem", launch)
        self.assertEqual((launch["order"], launch["operation"], launch["live_decisions"]), (NAMES, "continuous", True))
        self.assertEqual(launch, guard.resolve_launch())  # the same tree resolves to the same record
        self.assertEqual(launch, json.loads(json.dumps(launch)))
        for text in guard.strings_of(launch):
            self.assertFalse(text.startswith("/") or str(ROOT) in text or text == sys.executable, text)
        made = launch["scenarios"]
        self.assertEqual({name: made[name]["spec"]["arm"] for name in NAMES},
                         {"dsp_only": "dsp_only", "capture_only": "capture_only", "ai_only": "ai_only",
                          "concurrent": "concurrent", "reference_runtime": "concurrent_reference",
                          "time_slicing": "concurrent", "consumer_exit": "concurrent", "consumer_restart": "concurrent"})
        self.assertEqual({name: made[name]["label"] for name in ("concurrent", "time_slicing")},
                         {"concurrent": "mps", "time_slicing": "time_slicing"})
        self.assertEqual(made["concurrent"]["processes"], {"producer": "pilot_ls", "sensor": "sense_host", "o2": "presence"})
        # The specification is the one of the accepted gate with the live file of a deployment, on names of a double.
        sensor = made["concurrent"]["spec"]["consumers"][0]
        self.assertEqual((sensor["kind"], sensor["cuda"], sensor["command"][0], sensor["command"][-2:]),
                         ("sense_host", True, "@core/sense_host", ["--live", "@visit/live/sensor.jsonl"]))
        for word in ("--socket", "@visit/native/estimate/o3.sock", "--artifact", "@artifact", "--device", "cuda",
                     "--engine", "tensorrt", "--expect-sha256", "@artifact-sha256", "--engine-dir", "@engine"):
            self.assertIn(word, sensor["command"])
        self.assertEqual(made["concurrent"]["spec"]["producer"]["command"],
                         ["@adapter/pilot_ls", "--plan", "@plans/plan-tap.json", "--output-dir", "@visit/native",
                          "--no-grids"])
        self.assertEqual(made["dsp_only"]["spec"]["producer"]["command"][2], "@plans/plan-dsp.json")
        self.assertEqual(made["reference_runtime"]["spec"]["consumers"][0]["command"][:3],
                         ["@python", "-m", "ocudu_cuda_isac.sensing.cusense"])
        feed = made["ai_only"]["spec"]["producer"]["command"]
        self.assertEqual((feed[0], feed[feed.index("--archive") + 1]), ("@core/sense_feed", "@kept/capture_only/tail-o3"))
        self.assertEqual((made["consumer_exit"]["spec"]["fault"]["kind"], made["consumer_restart"]["spec"]["fault"]["restart"]
                          ["kind"]), ("consumer_exit", "obs_tail"))
        # It is what the profile of the checkout declares: the frozen list, entry by entry.
        profile = json.loads((ROOT / bl.PROFILE).read_text(encoding="ascii"))
        self.assertEqual([made[name]["entry"] for name in NAMES], profile["scenarios"]["list"])

    def test_this_tree_compares_equal_with_a_record_of_itself_and_with_the_committed_baseline(self):
        launch = guard.resolve_launch()
        record = bl.new_record(bl.collect(ROOT, launch), None, "this tree", WRITTEN)
        found = bl.compare_static(record, ROOT, launch)
        self.assertEqual(set(states(found).values()), {"pass"}, [item for item in found if item["state"] != "pass"])
        # What rule G2 freezes of the demonstration, by name: every one of these files is in a record of this tree.
        held = ["configs/episodes/demo_set.json", "configs/grants/demo_51prb_4rx.json",
                "configs/grants/table2_51prb_1rx.json", "configs/grants/two_prb_offset.json",
                "configs/integration/demo_scorecard.json", "configs/integration/mps_pacing.json",
                "experiments/demo/profile.json", "gui/index.html",
                "patches/ocudu/0001-pusch-resident-estimate-tap.patch", "patches/ocudu/series.json"]
        frozen = sorted(record["frozen"])
        self.assertEqual([name for name in frozen if name in held], held)
        # Rule G2 gives a study grant records of its own, and one may lie beside those of the demonstration, as in
        # the scratch tree of StaticTests. The glob of the rule lists such a record in a record of this tree, so a
        # record holds the ten files above and grant records, and nothing else: a further configuration of the
        # profile or a further receiver patch is named here. The committed baseline holds the ten, and the tree is
        # compared with it below.
        beside = [name for name in frozen if name not in held]
        self.assertEqual([name for name in beside if not (name.startswith("configs/grants/") and name.endswith(".json"))],
                         [])
        self.assertEqual(sorted(record["recipes"]["targets"]), sorted(bl.RECORDED_TARGETS))
        self.assertEqual(len(bl.RECORDED_TARGETS), 36)
        # The receipts of the two builds bind the same files as the group native: a file that is wired or added
        # there is one that a rebuild has to see.
        import native_adapter
        import native_core
        self.assertEqual(set(native_adapter.sources()),
                         {name for name in record["native"]["files"] if not name.startswith("native/sense_core/")})
        self.assertEqual({f"native/sense_core/{name}" for name in native_core.sources() if not name.startswith("obs_ring/")},
                         {name for name in record["native"]["files"] if name.startswith("native/sense_core/")})
        # The demonstration suite is every module that Sprints 0 to 4.5 and 5.2 left, with the rehearsal of the guard.
        split = bl.suites_of(ROOT)
        self.assertEqual(len(split["demo"]), 69)
        self.assertGreaterEqual(record["suite"]["cases"], 968)
        for name in ("tests/unit/test_demo_guard.py", "tests/test_plan_documents.py", "tests/test_accept_s4_7.py",
                     "tests/test_suites.py"):
            self.assertIn(name, split["twin"])
        self.assertIn("tests/unit/test_demo_guard_driver.py", split["demo"])
        self.assertIn("tests/integration/demo_guard.py", record["suite"]["files"])
        # ---- The committed baseline, where the gate of this sprint has written one: the check that the hosted
        # workflow runs with every push. A frozen file that changed fails here.
        path = ROOT / bl.BASELINE_FILE
        if not path.is_file():
            self.skipTest(f"{bl.BASELINE_FILE} is not written yet: make accept-s4.7 writes it on the DGX Spark")
        committed, sha256 = bl.load_record(path)
        found = guard.static_findings(ROOT, committed, sha256, bl.BASELINE_FILE)
        failed = [f"{item['name']}: {item['detail']}" for item in found if item["state"] == "fail"]
        self.assertEqual(failed, [])
        self.assertIsNotNone(committed["hardware"])
        self.assertEqual(committed["launch"]["order"], NAMES)
        for text in guard.strings_of(committed):
            self.assertFalse(text.startswith("/"), text)


if __name__ == "__main__":
    unittest.main()
