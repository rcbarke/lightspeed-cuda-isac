#!/usr/bin/env python3
"""Implementation index I-10 unit gate, the tool and the driver (selector framework_pusch):
python tests/unit/test_framework_pusch_driver.py -v

What the gate of the step relies on before it launches a container:

  * the driver resolves its plan in both modes and launches nothing, and so does the tool;
  * the gate file names this step, its unit modules and its driver, and the records of the protocol hold
    the eight cells of F9 for the Framework, four on each platform, each station row paired with the row
    of the Spark, under the validator of the protocol;
  * the recorded patch adds the directory of the runner and one add_subdirectory line, and the copy of a
    tree is held against its source: a file of the pin that was edited is named, and a large-file pointer
    is held against its object by the hash that the pointer names;
  * every container is started with the caches of its home mounted from the build area, since the build of
    the pin keeps the sources it fetched there and this tool starts one container per command; a build
    directory that was configured before they were kept is removed once, and a failure of a command is
    reported with the lines of its log that say why, and not with its last line alone;
  * the tests of the pin are run under the names that the pin defines, and a status says what ran: the
    summary of pytest read without its colour codes, a test that only skipped proving nothing, and the tests
    that ctest ran with their fixtures. Where the checkout of the pin is on the host, every name that the
    study takes from the pin is held against the CMake files of the pin: the first verification on the Spark
    asked for two targets that the pin does not define, since its macro appends _fixture to the name it is
    given;
  * the least squares that the driver forms from a stimulus grid, the counterpart of the smoke set, is one
    on the unity vector at every pilot of the grant;
  * the lines of a replay are held against the declared tolerance of an engine and its reference;
  * the cases of the gate behind a double of the container, on a unity stimulus that stands for every set:
    they run to framework_run.json and receiver_parity.json, which pass their checkers. The double switches
    off everything of the Framework: the tap, the lowering, the engines, the decode and the timed runner are
    run by nobody before the host, and so are the readers of the kept run of I-02 and the export of a
    stimulus from a channel plan.

No container, no GPU and nothing of the Framework.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the stimulus of a rehearsal and the least squares of its double are formed with NumPy"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli  # noqa: E402
from ocudu_cuda_isac.episodes import grant as grants  # noqa: E402
from ocudu_cuda_isac.episodes import schedule as schedules  # noqa: E402
from ocudu_cuda_isac.evaluation import framework_pusch as records  # noqa: E402

# The importer and the stage views import NumPy where they are imported. The hosted workflow runs the twin
# suite on two interpreters without it, where this module loads and the cases that form an array skip. The
# driver and the tool import both inside their functions, so the cases of the plan, the records, the tree,
# the containers and the tests of the pin run on every host.
if np is not None:
    from ocudu_cuda_isac.episodes import framework_pusch as importer  # noqa: E402
    from ocudu_cuda_isac.episodes import stage_views as views  # noqa: E402

DRIVER = ROOT / "tests/integration/framework_pusch.py"
GATE = ROOT / "experiments/infocom_ws/gates/i10.json"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load("framework_pusch_driver", DRIVER)
tool = driver.tool


class Plan(unittest.TestCase):
    def run_plan(self, config):
        return subprocess.run([sys.executable, str(DRIVER), "--config", str(ROOT / "configs/integration" / config), "--plan"],
                              capture_output=True, text=True, check=False, timeout=300, cwd=ROOT)

    def test_the_driver_resolves_its_plan_in_both_modes(self):
        for config, cases in (("framework_pusch.json", "mode gate: environment, unity, control, comparison, timed, records"),
                              ("framework_pusch_check.json", "mode check: environment, unity, control, comparison, timed, records"),
                              ("framework_pusch_timed.json", "mode timed: environment, unity, timed")):
            said = self.run_plan(config)
            self.assertEqual(said.returncode, 0, said.stdout + said.stderr)
            self.assertIn(cases, said.stdout)
            self.assertIn("nothing was launched or written", said.stdout)
            self.assertIn("8 planned cells of F9 for the Framework name I-10", said.stdout)

    def test_the_tool_resolves_its_plan(self):
        said = subprocess.run([sys.executable, str(ROOT / "scripts/framework_replay.py"), "plan"], capture_output=True,
                              text=True, check=False, timeout=300, cwd=ROOT)
        self.assertEqual(said.returncode, 0, said.stdout + said.stderr)
        self.assertIn("aerial-framework v0.1.0 at ec862e6dc4a8", said.stdout)

    def test_the_driver_refuses_to_overwrite_and_asks_for_a_directory(self):
        said = subprocess.run([sys.executable, str(DRIVER), "--config", str(ROOT / "configs/integration/framework_pusch.json")],
                              capture_output=True, text=True, check=False, timeout=300, cwd=ROOT)
        self.assertEqual(said.returncode, 2)
        self.assertIn("--output-dir", said.stderr)

    def test_the_configurations(self):
        gate = driver.load_config(ROOT / "configs/integration/framework_pusch.json")
        check = driver.load_config(ROOT / "configs/integration/framework_pusch_check.json")
        timed = driver.load_config(ROOT / "configs/integration/framework_pusch_timed.json")
        # The gate is the untimed part at its full size: it reads the tests of the pin by their record and launches no
        # timed runner. The quick check is the same cases on the first opportunities. The timed runner is a run of its own.
        self.assertEqual((gate["mode"], gate["own_tests"], gate["timed"], gate["limit"], gate["smoke_limit"]),
                         ("gate", False, False, 0, 60))
        self.assertEqual((check["mode"], check["own_tests"], check["timed"], check["limit"], check["smoke_limit"]),
                         ("check", False, False, 12, 12))
        self.assertEqual((timed["mode"], timed["own_tests"], timed["timed"]), ("timed", False, True))
        self.assertEqual(driver.CASES["check"], driver.CASES["gate"])
        self.assertEqual(driver.CASES["timed"], ("environment", "unity", "timed"))
        with self.assertRaises(driver.ConfigError):
            work = Path(tempfile.mkdtemp(prefix="i10-config-"))
            self.addCleanup(shutil.rmtree, work, True)
            (work / "config.json").write_text(json.dumps(dict(gate, mode="acceptance")))
            driver.load_config(work / "config.json")


class Records(unittest.TestCase):
    def test_the_gate_file_names_the_step(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["schema"], gate["index"], gate["selector"], gate["tickets"]),
                         ("ws-gate/v1", "I-10", "framework_pusch", ["S10.2", "S10.3"]))
        for module in gate["unit"]:
            self.assertTrue((ROOT / module).is_file(), module)
        self.assertEqual(gate["driver"]["script"], "tests/integration/framework_pusch.py")
        for key in ("config", "check_config"):
            self.assertTrue((ROOT / gate["driver"][key]).is_file())
        self.assertEqual((gate["driver"]["holds_host"], gate["built"], gate["deployed"], gate["build"]),
                         (True, False, False, []))

    def test_the_records_of_the_protocol_validate_with_the_station_rows(self):
        said = subprocess.run([sys.executable, "-m", "ocudu_cuda_isac.evaluation.workshop", "validate",
                               str(ROOT / "experiments/infocom_ws")], capture_output=True, text=True, check=False,
                              timeout=300, cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
        self.assertEqual(said.returncode, 0, said.stdout + said.stderr)
        cells = driver.planned_cells("experiments/infocom_ws")
        self.assertEqual(len(cells), 8)
        for name, cell in cells.items():
            if name.endswith("-station"):
                self.assertEqual(cell["run"]["axes"]["placement"], "gb300_instances")
                self.assertEqual(cell["paired_with"], name[:-len("-station")])
                spark = cells[cell["paired_with"]]
                self.assertEqual(spark["run"]["axes"]["placement"], "one_spark")
                self.assertEqual(cell.get("host_settings"), spark.get("host_settings"))
            self.assertEqual(cell["labels"], ["functional", "tv_direct"])
        protocol = json.loads((ROOT / "experiments/infocom_ws/protocol.json").read_text(encoding="ascii"))
        family = [item for item in protocol["families"] if item["id"] == "F9"][0]
        self.assertEqual(family["vary"], ["host", "host.channel_filter", "placement"])

    def test_the_new_files_are_ascii_and_carry_no_trailer(self):
        for path in ("scripts/framework_replay.py", "scripts/export_aerial_stimulus.py", "tests/integration/framework_pusch.py",
                     "src/ocudu_cuda_isac/episodes/aerial_stimulus.py", "src/ocudu_cuda_isac/episodes/framework_pusch.py",
                     "src/ocudu_cuda_isac/evaluation/receivers.py", "src/ocudu_cuda_isac/evaluation/framework_pusch.py",
                     "experiments/infocom_ws/framework/framework.json", "docs/interfaces/FRAMEWORK_PUSCH.md"):
            text = (ROOT / path).read_text(encoding="ascii")
            self.assertNotIn("Co-Authored-By", text, path)


class Tree(unittest.TestCase):
    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="i10-tree-"))
        self.addCleanup(shutil.rmtree, self.work, True)
        study = records.load_study(ROOT / "experiments/infocom_ws/framework/framework.json")
        source, area = self.work / "pin", self.work / "area"
        (source / "ran/runtime/pusch").mkdir(parents=True)
        (source / "ran/runtime/CMakeLists.txt").write_text("add_subdirectory(pusch)\n", encoding="ascii")
        (source / "ran/runtime/pusch/module.cpp").write_text("int main() { return 0; }\n", encoding="ascii")
        self.object = b"\x00\x01 the object of a large file" * 64
        oid = hashlib.sha256(self.object).hexdigest()
        (source / "ran/test_data").mkdir(parents=True)
        (source / "ran/test_data/vector.h5").write_text(
            f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(self.object)}\n", encoding="ascii")
        (source / "out").mkdir()
        (source / "out/left-by-a-build").write_text("not a file of the pin\n")
        self.plan = {"study": study, "source": source, "area": area, "tree": area / "tree"}
        shutil.copytree(source, area / "tree", ignore=shutil.ignore_patterns(*tool.SKIP))
        (area / "tree/ran/test_data/vector.h5").write_bytes(self.object)
        self.patch = tool.apply_patch(self.plan)

    def test_the_patch_adds_one_directory_and_one_line(self):
        text = (self.plan["area"] / tool.PATCH_FILE).read_text(encoding="ascii")
        added = [line for line in text.splitlines() if line.startswith("+") and not line.startswith("+++")]
        self.assertEqual(text.count("+add_subdirectory(isac_ws)"), 1)
        self.assertEqual(sum(line.startswith("--- a/") for line in text.splitlines()), 1)
        for name in ("CMakeLists.txt", "ws_pusch_runner.cpp", "ws_schedule.hpp", "ws_schedule_test.cpp"):
            self.assertIn(f"+++ b/ran/runtime/isac_ws/{name}", text)
        self.assertFalse(any(line.startswith("-") and not line.startswith("---") for line in text.splitlines()), added[:1])
        self.assertEqual(self.patch["sha256"], tool.digest(self.plan["area"] / tool.PATCH_FILE))
        self.assertEqual((self.plan["tree"] / "ran/runtime/CMakeLists.txt").read_text(),
                         "add_subdirectory(pusch)\nadd_subdirectory(isac_ws)\n")

    def test_the_copy_is_the_pin_but_one_line(self):
        found = tool.check_tree(self.plan)
        self.assertTrue(found["ok"], found)
        self.assertEqual((found["files"], found["identical"], found["large_files"], found["patched"]), (3, 1, 1, 1))

    def test_an_edited_file_of_the_pin_is_named(self):
        (self.plan["tree"] / "ran/runtime/pusch/module.cpp").write_text("int main() { return 1; }\n")
        found = tool.check_tree(self.plan)
        self.assertFalse(found["ok"])
        self.assertEqual(found["differing"], ["ran/runtime/pusch/module.cpp"])

    def test_a_large_file_that_is_not_its_object_is_named(self):
        (self.plan["tree"] / "ran/test_data/vector.h5").write_bytes(self.object + b"x")
        self.assertEqual(tool.check_tree(self.plan)["differing"], ["ran/test_data/vector.h5"])

    def test_a_runner_that_is_not_of_this_commit_is_seen(self):
        (self.plan["tree"] / "ran/runtime/isac_ws/ws_schedule.hpp").write_text("// another\n")
        found = tool.check_tree(self.plan)
        self.assertFalse(found["runner_current"])
        self.assertFalse(found["ok"])

    def test_a_pointer_is_read_and_another_file_is_not(self):
        oid, size = tool.lfs_pointer(self.plan["source"] / "ran/test_data/vector.h5")
        self.assertEqual((oid, size), (hashlib.sha256(self.object).hexdigest(), len(self.object)))
        self.assertIsNone(tool.lfs_pointer(self.plan["source"] / "ran/runtime/CMakeLists.txt"))


class Containers(unittest.TestCase):
    """One container per command: what outlives it, and what a failure says."""

    REGENERATION = (
        "docker run --rm an-image -q bash -lc 'cmake --build out/build/clang-release --target py_ran_setup'\n"
        "[0/1] Re-running CMake...\n"
        "-- CPM source cache: /home/aerial/.cache/CPM (default)\n"
        "CMake Error at cmake/Acar.cmake:163 (add_subdirectory):\n"
        "  add_subdirectory given source\n"
        "  \"/home/aerial/.cache/CPM/aerial_sdk/91d441cbd2520efb381093652c70ae7c7cccbab7\"\n"
        "  which is not an existing directory.\n"
        "-- Configuring incomplete, errors occurred!\n"
        "ninja: error: rebuilding 'build.ninja': subcommand failed\n"
        "FAILED: build.ninja \n"
        "/usr/bin/cmake --regenerate-during-build -S/opt/nvidia/aerial-framework -B/opt/nvidia/aerial-framework/out\n")

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="i10-container-"))
        self.addCleanup(shutil.rmtree, self.work, True)
        study = records.load_study(ROOT / "experiments/infocom_ws/framework/framework.json")
        area = self.work / "area"
        self.plan = {"study": study, "area": area, "tree": area / "tree", "logs": area / "logs", "docker": "/bin/echo",
                     "image": "an-image", "adapter": ROOT / "adapters/aerial_framework"}
        self.build = self.plan["tree"] / study["framework"]["build_dir"]

    def test_the_caches_of_the_home_are_mounted_into_every_container(self):
        status, _ = tool.docker(self.plan, "true", self.work / "one.log", 60)
        self.assertEqual(status, 0)
        command = (self.work / "one.log").read_text().splitlines()[0]
        area = self.plan["area"]
        self.assertIn(f"-v {area}/home/cache:/home/aerial/.cache", command)
        self.assertIn(f"-v {area}/home/share:/home/aerial/.local/share", command)
        self.assertTrue((area / "home" / "cache").is_dir() and (area / "home" / "share").is_dir())
        self.assertIn("--rm", command)
        self.assertEqual(self.plan["study"]["framework"]["persist"]["cache"], "/home/aerial/.cache")

    def test_a_build_directory_of_the_earlier_layout_is_removed_once(self):
        area = self.plan["area"]
        self.build.mkdir(parents=True)
        (self.build / "build.ninja").write_text("# names /home/aerial/.cache/CPM of a container that is gone\n")
        tool.write_json(area / tool.BUILD_RECORD, {"schema": "framework-build/v1",
                                                 "parts": {"configure": {"status": 0}, "build-untimed": {"status": 1}}})
        said = []
        known = tool.build_record(self.plan, said.append)
        self.assertEqual((known["layout"], known["parts"]), (tool.ENV_LAYOUT, {}))
        self.assertFalse(self.build.exists())
        self.assertTrue((area / "build-layout-1.json").is_file())
        self.assertFalse((area / tool.BUILD_RECORD).exists())
        self.assertIn("is removed", said[0])
        # From here on the record is of this layout, and a build directory is continued.
        (area / tool.HOME_DIR / "cache").mkdir(parents=True)
        self.build.mkdir(parents=True)
        known["parts"]["configure"] = {"status": 0}
        tool.write_json(area / tool.BUILD_RECORD, known)
        again = tool.build_record(self.plan, said.append)
        self.assertEqual(again["parts"], {"configure": {"status": 0}})
        self.assertTrue(self.build.exists())
        self.assertEqual(len(said), 1)

    def test_an_interrupted_attempt_of_this_layout_is_continued(self):
        (self.plan["area"] / tool.HOME_DIR / "cache").mkdir(parents=True)
        self.build.mkdir(parents=True)
        known = tool.build_record(self.plan, lambda text: self.fail(text))
        self.assertEqual(known["parts"], {})
        self.assertTrue(self.build.exists())

    def test_a_failure_is_reported_with_the_lines_that_say_why(self):
        log = self.work / "build-untimed.log"
        log.write_text(self.REGENERATION)
        found = tool.excerpt(log)
        self.assertEqual(found[0], "4: CMake Error at cmake/Acar.cmake:163 (add_subdirectory):")
        self.assertEqual(found[1], "5: add_subdirectory given source")
        self.assertIn("6: \"/home/aerial/.cache/CPM/aerial_sdk/", found[2])
        self.assertEqual(found[3], "7: which is not an existing directory.")
        self.assertTrue(found[-1].startswith("11: /usr/bin/cmake --regenerate-during-build"))
        with self.assertRaises(tool.JobError) as caught:
            tool.need(1, "/usr/bin/cmake --regenerate-during-build", log, "build-untimed")
        text = str(caught.exception)
        self.assertIn("build-untimed ended with status 1", text)
        self.assertIn("    | 4: CMake Error", text)
        tool.need(0, "", log, "a command that passed")

    def test_a_log_without_an_error_gives_its_last_lines(self):
        log = self.work / "quiet.log"
        log.write_text("the command\n" + "".join(f"line {number}\n" for number in range(1, 21)))
        self.assertEqual(tool.excerpt(log), [f"{number + 1}: line {number}" for number in range(15, 21)])
        self.assertEqual(tool.excerpt(self.work / "absent.log"), [])


class OwnTests(unittest.TestCase):
    """The tests of the pin: their names, how they are run, and what their logs say."""

    PASSED = ("the command\n"
              "tests/phy/jax/pusch/test_channel_estimation.py::test_channel_estimator \x1b[32mPASSED\x1b[0m\n"
              "\x1b[32m======================== \x1b[32m\x1b[1m2 passed\x1b[0m\x1b[32m, 1 skipped\x1b[0m\x1b[32m in 84.21s "
              "(0:01:24)\x1b[0m\x1b[32m =========================\x1b[0m\n")
    SKIPPED = "the command\n\x1b[33m======================== \x1b[33m\x1b[1m1 skipped\x1b[0m\x1b[33m in 0.21s\x1b[0m\x1b[33m ====\x1b[0m\n"
    UNKNOWN = "the command\nninja: error: unknown target 'py_ran_test_channel_estimation'\n"
    CTEST = ("the command\n"
             "      Start 41: ran_build_setup\n"
             "1/4 Test #41: ran_build_setup ............................   Passed    2.31 sec\n"
             "2/4 Test #42: ran_sync_env_python ........................   Passed    0.01 sec\n"
             "3/4 Test #52: py_ran_test_pusch_inner_receiver_fixture ...   Passed  180.12 sec\n"
             "4/4 Test #97: pusch_tests ................................***Failed    1.20 sec\n"
             "75% tests passed, 1 tests failed out of 4\n")

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="i10-own-"))
        self.addCleanup(shutil.rmtree, self.work, True)
        self.study = records.load_study(ROOT / "experiments/infocom_ws/framework/framework.json")
        self.plan = {"study": self.study, "area": self.work, "logs": self.work / "logs"}
        (self.work / "logs").mkdir()

    def log(self, text):
        path = self.work / "a.log"
        path.write_text(text)
        return path

    def test_the_summary_of_pytest_is_read_without_its_colour_codes(self):
        found = tool.pytest_summary(self.log(self.PASSED))
        self.assertEqual((found["passed"], found["skipped"], found["failed"], found["errors"]), (2, 1, 0, 0))
        self.assertEqual(found["line"], "2 passed, 1 skipped")
        self.assertEqual(tool.pytest_summary(self.log(self.SKIPPED))["passed"], 0)
        failed = tool.pytest_summary(self.log("x\n=========== 1 failed, 3 passed, 2 errors in 3.20s ===========\n"))
        self.assertEqual((failed["failed"], failed["passed"], failed["errors"]), (1, 3, 2))
        self.assertIsNone(tool.pytest_summary(self.log(self.UNKNOWN)))

    def test_the_tests_that_ctest_ran_are_named_with_their_results(self):
        found = tool.ctest_results(self.log(self.CTEST))
        self.assertEqual(found, [["ran_build_setup", "Passed"], ["ran_sync_env_python", "Passed"],
                                 ["py_ran_test_pusch_inner_receiver_fixture", "Passed"], ["pusch_tests", "Failed"]])
        self.assertEqual(tool.ctest_results(self.log("1/1 Test  #3: a_test ...***Not Run   0.00 sec\n")), [["a_test", "Not Run"]])

    def run_own_tests(self, logs_by_target, statuses, timed=False):
        seen = []

        def double(plan, script, log, timeout, mounts=(), env=None, detach_name=None, extra=()):
            seen.append(script)
            target = script.split()[-1] if "--target" in script else "ctest"
            Path(log).write_text(logs_by_target[target])
            return statuses[target], Path(log).read_text().splitlines()[-1]
        kept, said = tool.docker, []
        tool.docker = double
        try:
            made = tool.own_tests(self.plan, timed=timed, say=said.append)
        finally:
            tool.docker = kept
        return made, seen, said

    def test_a_test_of_the_pin_is_run_under_its_name_with_its_environment(self):
        first, second = self.study["framework"]["own_tests"]["untimed"]
        self.assertEqual((first, second), ("py_ran_test_channel_estimation_fixture", "py_ran_test_pusch_inner_receiver_fixture"))
        made, seen, said = self.run_own_tests({first: self.PASSED, second: self.PASSED}, {first: 0, second: 0})
        self.assertEqual(seen[0], "RAN_ENV_PYTHON_FILE=/opt/nvidia/aerial-framework/out/build/clang-release/ran/py/.env.python "
                                  f"cmake --build out/build/clang-release --target {first}")
        self.assertTrue(made[first]["ok"] and made[second]["ok"])
        self.assertIn("pytest: 2 passed, 1 skipped", said[0])
        self.assertIn(f"logs/own-{first}.log", said[0])

    def test_a_test_that_only_skipped_proves_nothing(self):
        first, second = self.study["framework"]["own_tests"]["untimed"]
        made, _, said = self.run_own_tests({first: self.PASSED, second: self.SKIPPED}, {first: 0, second: 0})
        self.assertTrue(made[first]["ok"])
        self.assertFalse(made[second]["ok"])
        self.assertIn("no test ran, which proves nothing", said[1])

    def test_a_target_that_the_pin_does_not_define_is_reported_with_its_line(self):
        first, second = self.study["framework"]["own_tests"]["untimed"]
        made, _, said = self.run_own_tests({first: self.UNKNOWN, second: self.PASSED}, {first: 1, second: 0})
        self.assertFalse(made[first]["ok"])
        self.assertIn("no summary line of pytest", said[0])
        self.assertIn("    | 2: ninja: error: unknown target 'py_ran_test_channel_estimation'", said[1])

    def test_the_pipeline_test_names_what_ctest_ran(self):
        first, second = self.study["framework"]["own_tests"]["untimed"]
        made, seen, said = self.run_own_tests({first: self.PASSED, second: self.PASSED, "ctest": self.CTEST},
                                              {first: 0, second: 0, "ctest": 8}, timed=True)
        self.assertEqual(seen[-1], "ctest --preset clang-release -R pusch_tests --output-on-failure")
        self.assertFalse(made["pusch_tests"]["ok"])
        self.assertFalse(made["pusch_tests"]["required"])
        self.assertIn("py_ran_test_pusch_inner_receiver_fixture Passed, pusch_tests Failed", said[2])

    def test_the_names_of_the_study_are_those_that_the_pin_defines(self):
        import os
        import re
        checkout = Path(os.environ.get("ISAC_WS_AERIAL_FRAMEWORK") or tool.resolve()["source"])
        python, runtime = checkout / "ran/py/CMakeLists.txt", checkout / "ran/runtime/pusch"
        if not python.is_file():
            self.skipTest("the checkout of the pinned Aerial Framework holds no source on this host")
        text, settings = python.read_text(), self.study["framework"]
        self.assertIn("add_phy_python_test(${TEST_NAME}_fixture", text)
        for name in settings["own_tests"]["untimed"]:
            self.assertTrue(name.endswith("_fixture"), name)
            self.assertRegex(text, r"add_trt_engine_python_test\(\s*" + re.escape(name[:-len("_fixture")]) + r"\s")
        for name in settings["targets"]["untimed"]:
            if name != "py_ran_setup":
                self.assertRegex(text, r"add_custom_target\(\s*" + re.escape(name) + r"\s")
        self.assertRegex(text, r"--target\s+py_ran_setup\b")
        library, tests = (runtime / "CMakeLists.txt").read_text(), (runtime / "tests/CMakeLists.txt").read_text()
        for name in settings["targets"]["timed"]:
            self.assertRegex(library, r"add_custom_target\(" + re.escape(name) + r"\s")
        self.assertRegex(tests, r"add_test\(\s*NAME " + re.escape(settings["own_tests"]["timed"]) + r"\s")
        self.assertRegex(tests, r"add_library\(pusch_test_utils\s")
        self.assertTrue((checkout / settings["dockerfile"]).is_file())
        self.assertIn(f'"name": "{settings["preset"]}"', (checkout / "CMakePresets.json").read_text())
        self.assertTrue((checkout / settings["patch"]["cmake"]).is_file())


class Helpers(unittest.TestCase):
    @unittest.skipIf(np is None, NEEDS)
    def test_the_least_squares_of_a_unity_grid_is_one_at_every_pilot(self):
        work = Path(tempfile.mkdtemp(prefix="i10-ls-"))
        self.addCleanup(shutil.rmtree, work, True)
        grant = schedules.slot_grant(grants.load(ROOT / "configs/grants/ota_273prb_4rx.json"), 8)
        x = np.zeros((grants.SYMBOLS_PER_SLOT, grant.grid_subcarriers), dtype=np.complex64)
        for (symbol, subcarrier), value in zip(grant.pilot_index, grant.pilot_reference[0]):
            x[symbol, subcarrier] = value
        for symbol, subcarrier in grant.data_index:
            x[symbol, subcarrier] = 0.5 - 0.5j
        grants.export(grant, work / "store", grids={"x": {"values": [complex(value) for value in x.reshape(-1)],
                                                          "provenance": {"made_by": "the unit module of I-10"}}})
        stimuli.export_unity([work / "store"], work / "unity", "unit-ls", "ota_100mhz")
        stimulus = stimuli.open_stimulus(work / "unity")
        item = stimulus.record["opportunities"][0]
        source, lattice = importer.sources_of(stimulus)[item["grant_id"]]
        values, valid = views.least_squares(lattice.take(stimulus.grid(0)), lattice.pilots()[None])
        self.assertEqual(values.shape, (4, 2, 1638))
        self.assertTrue((valid & lattice.filled[None]).all())
        self.assertLess(float(np.abs(values - 1).max()), 2.0 ** -6)

    def test_an_engine_beyond_its_tolerance_is_named(self):
        tolerance = {"estimates": {"absolute": 0.002, "relative": 0.02}, "receiver": {"absolute": 0.5, "relative": 0.02}}

        def line(slot, largest):
            agreement = {name: {"elements": 8, "largest_absolute": 0.0, "largest_reference": 1.0}
                         for name in ("llr", "post_eq_noise_var_db", "post_eq_sinr_db", "matched_filter", "filtered",
                                      "interpolated")}
            agreement["filtered"]["largest_absolute"] = largest
            agreement["llr"]["largest_absolute"] = 100.0
            return {"slot": slot, "reference": {"agreement": agreement}}
        lines = [line(7, 0.01), line(8, 0.5), {"slot": 9, "reference": None}]
        held, worst = driver.engine_agreement(lines, tolerance)
        self.assertEqual(held, 2)
        self.assertEqual(len(worst), 1)
        self.assertIn("filtered of the slot index 8", worst[0])
        measured = driver.measured_agreement(lines)
        self.assertEqual(measured["filtered"], {"largest_absolute": 0.5, "largest_reference": 1.0, "not_finite": 0})
        self.assertIn("filtered 0.5 where the reference reaches 1", driver.measured_line(measured))
        # An estimate that holds values that are no numbers is beyond the tolerance, whatever its largest difference.
        lost = line(17, 0.0)
        lost["reference"]["agreement"]["matched_filter"]["not_finite"] = 3
        held, worst = driver.engine_agreement([lost], tolerance)
        self.assertEqual((held, len(worst)), (1, 1))
        self.assertIn("matched_filter of the slot index 17", worst[0])
        self.assertIn("3 elements that are no numbers", driver.measured_line(driver.measured_agreement([lost])))

    def test_the_tests_of_the_pin_are_read_by_the_record_of_their_run_on_this_build(self):
        work = Path(tempfile.mkdtemp(prefix="i10-proven-"))
        self.addCleanup(shutil.rmtree, work, True)
        plan, about = {"area": work}, {"plugin": {"sha256": "ef" * 32}}
        self.assertFalse(tool.proven(plan, about)["ok"])
        self.assertIn("framework_replay.py verify", tool.proven(plan, about)["states"])
        record = {"schema": "framework-verify/v1", "utc": "2026-12-11T00:00:00Z", "tree": {"ok": True}, "container": about,
                  "own_tests": {"a_fixture": {"status": 0, "ok": True, "required": True, "states": "pytest: 1 passed"},
                                "pusch_tests": {"status": 0, "ok": True, "required": False, "states": "ctest ran pusch_tests Passed"}}}
        tool.write_json(work / tool.VERIFY_RECORD, record)
        proof = tool.proven(plan, about)
        self.assertTrue(proof["ok"], proof["states"])
        self.assertIn("pytest: 1 passed", proof["states"])
        self.assertEqual(sorted(proof["own_tests"]), ["a_fixture", "pusch_tests"])
        # Another build: its plugin library has another hash, and the record proves nothing of it.
        other = tool.proven(plan, {"plugin": {"sha256": "ab" * 32}})
        self.assertFalse(other["ok"])
        self.assertIn("the build of now holds abababab", other["states"])
        for change, said in (({"tree": {"ok": False}}, "differed from the pin"),
                             ({"own_tests": dict(record["own_tests"], a_fixture={"status": 1, "ok": False, "required": True})},
                              "a_fixture"),
                             ({"own_tests": {"pusch_tests": record["own_tests"]["pusch_tests"]}}, "none is recorded")):
            tool.write_json(work / tool.VERIFY_RECORD, dict(record, **change))
            proof = tool.proven(plan, about)
            self.assertFalse(proof["ok"])
            self.assertIn(said, proof["states"])

    def test_a_schedule_of_the_study(self):
        study = records.load_study(ROOT / "experiments/infocom_ws/framework/framework.json")
        timed = study["timed"]
        schedule = records.offered(study["slots"], timed["tdd"]["frame_slots"], timed["tdd"]["slot_ns"], timed["releases"])
        self.assertEqual(len(schedule), 20)
        self.assertEqual({item["slot"] for item in schedule}, {7, 8, 9, 17, 18, 19})
        self.assertEqual(records.schedule_text(schedule).splitlines()[4], "3 8500000 17 0")


class Container:
    """A double of the Framework's container: the commands of replay.py, answered in NumPy from the stimulus.

    Its matched filter is the least squares of the grid in the amplitude of the Framework, and its filtered
    estimate the same: what a receiver without a fault returns for a grid, so that the cases of the driver
    run to their end. What it switches off is everything of the Framework: the tap, the lowering, the
    engines, the decode and the runner are run by nobody before the host.
    """

    def __init__(self, faults=()):
        """faults: pairs (command, the start of a stimulus identifier) that the double ends as a container ends a fault."""
        self.calls, self.faults = [], tuple(faults)

    def __call__(self, plan, command, arguments, log, timeout, mounts):
        named = {arguments[index]: arguments[index + 1] for index in range(0, len(arguments), 2)}
        self.calls.append((command, named.get("--filter")))
        for wanted, identifier in self.faults:
            if command == wanted and Path(str(named.get("--stimulus", ""))).name.startswith(identifier):
                raise tool.JobError(f"replay.py {command} in the container ended with status 3: a fault of the double")
        if command == "lower-vector":
            where = Path(named["--engines"]) / "vector" / "receiver-free_energy_filter-vector-l5"
            where.mkdir(parents=True, exist_ok=True)
            (where / "engine.json").write_text(json.dumps({
                "schema": records.ENGINE_SCHEMA, "name": where.name, "builder_level": int(named["--level"]),
                "files": {"receiver.bin": "ab" * 32}, "gpu": {"name": "a double of a GPU"}, "kind": "receiver",
                "slot": 0, "channel_filter": "free_energy_filter", "tensorrt_engine": "engine.trtengine"}))
            return ""
        stimulus = stimuli.open_stimulus(named["--stimulus"])
        record = stimulus.record
        if command == "reference":
            out = Path(named["--output"])
            out.mkdir(parents=True)
            count = len(record["opportunities"])
            (out / "reference.json").write_text(json.dumps({"decoded": count, "opportunities": count}))
            return ""
        level = int(named.get("--level", 0))
        names = {slot: f"{named.get('--kind', 'tap')}-{named['--filter']}-s{slot:02d}-l{level}"
                 for slot in record["counts"]["slots"]}
        if command == "lower":
            for slot, name in names.items():
                where = Path(named["--engines"]) / record["cell"] / name
                where.mkdir(parents=True, exist_ok=True)
                (where / "engine.json").write_text(json.dumps({
                    "schema": records.ENGINE_SCHEMA, "name": name, "builder_level": level, "files": {f"{name}.bin": "ab" * 32},
                    "gpu": {"name": "a double of a GPU"}, "kind": named.get("--kind", "tap"), "slot": slot,
                    "channel_filter": named["--filter"], "tensorrt_engine": "engine.trtengine"}))
            return ""
        out, sources, lines = Path(named["--output"]), importer.sources_of(stimulus), []
        (out / "est").mkdir(parents=True)
        seen = set()
        for item in record["opportunities"][:int(named["--limit"])] if "--limit" in named else record["opportunities"]:
            grant = record["grants"][item["grant_id"]]
            _, lattice = sources[item["grant_id"]]
            values, _ = views.least_squares(lattice.take(stimulus.grid(item["sequence"])), lattice.pilots()[None])
            values = values * np.float32(importer.declared_scale(grant["receiver"]["convention"]))
            parts = np.stack([values.real, values.imag]).transpose(0, 2, 1, 3)[:, None].astype("<f4")
            files = {}
            for name in ("matched_filter", "filtered", "interpolated"):
                data = np.ascontiguousarray(parts).tobytes()
                path = f"est/{item['sequence']:06d}.{name}.f32"
                (out / path).write_bytes(data)
                files[name] = {"file": path, "sha256": hashlib.sha256(data).hexdigest(), "shape": list(parts.shape),
                               "dtype": "<f4"}
            decode = {"crc_ok": True, "payload_equal": True, "code_block_errors": 0}
            first = item["slot"] not in seen
            seen.add(item["slot"])
            agreement = {name: {"elements": 4, "largest_absolute": 0.0, "largest_reference": 1.0, "mean_absolute": 0.0}
                         for name in ("llr", "post_eq_noise_var_db", "post_eq_sinr_db", "matched_filter", "filtered",
                                      "interpolated")}
            lines.append({"schema": "framework-replay-line/v1", "sequence": item["sequence"],
                          "opportunity_key": item["opportunity_key"], "episode_key": item["episode_key"],
                          "grant_id": item["grant_id"], "sfn": item["sfn"], "slot": item["slot"],
                          "engine": names[item["slot"]], "executor": "session", "estimates": files, "decode": decode,
                          "llr": {"elements": 157248, "not_finite": 0, "mean_magnitude": 1.0},
                          "reference": {"agreement": agreement, "decode": decode}
                          if named["--reference"] == "every" or (named["--reference"] == "first" and first) else None})
        (out / "replay.jsonl").write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines))
        (out / "replay.json").write_text(json.dumps({
            "schema": importer.REPLAY_SCHEMA, "stimulus_id": record["stimulus_id"], "stimulus_sha256": record["sha256"],
            "cell": record["cell"], "channel_filter": named["--filter"], "executor": "session", "executor_fallback": None,
            "engines": {}, "gpu": {"name": "a double of a GPU"},
            "lines_sha256": importer.file_sha256(out / "replay.jsonl")}))
        return ""


@unittest.skipIf(np is None, NEEDS)
class Rehearsal(unittest.TestCase):
    """The cases of the driver behind the double of the container, on a unity stimulus that stands for every set."""

    def launch(self, config, faults=(), verified=True, bindings=None):
        """One run of the driver behind its doubles: (status, the evidence directory, its grade, its lines, the timed runs)."""
        work = Path(tempfile.mkdtemp(prefix="i10-rehearsal-"))
        self.addCleanup(shutil.rmtree, work, True)
        base = grants.load(ROOT / "configs/grants/ota_273prb_4rx.json")
        channel = {"grants": []}
        for slot in (7, 8, 9, 17, 18, 19):
            grant = schedules.slot_grant(base, slot)
            x = np.zeros((grants.SYMBOLS_PER_SLOT, grant.grid_subcarriers), dtype=np.complex64)
            for (symbol, subcarrier), value in zip(grant.pilot_index, grant.pilot_reference[0]):
                x[symbol, subcarrier] = value
            for symbol, subcarrier in grant.data_index:
                x[symbol, subcarrier] = 0.5 + 0.25j
            grants.export(grant, work / "stores" / str(slot), grids={"x": {"values": [complex(v) for v in x.reshape(-1)],
                                                                         "provenance": {"made_by": "the unit module of I-10"}}})
            channel["grants"].append({"grant_id": grant.grant_id, "x": {"path": str(work / "stores" / str(slot) / "x.npy")}})
        plan = tool.resolve()
        plan.update(area=work / "area", engines=work / "area" / "engines", logs=work / "area" / "logs")
        tool.write_json(plan["area"] / tool.BUILD_RECORD, {"image": "a double", "patch_sha256": "cd" * 32, "fetched": ["cuphy-src"],
                                                         "parts": {"configure": {"status": 0}, "build-untimed": {"status": 0},
                                                                   "build-timed": {"status": 0},
                                                                   "build-runner": {"status": 0}}})
        tool.write_json(plan["area"] / tool.TREE_RECORD, {"patch": {"sha256": "cd" * 32}, "large_files": {"objects": 0}})
        about = {"gpu": {"name": "a double of a GPU", "compute_capability": "12.1", "driver": "0"},
                 "plugin": {"sha256": "ef" * 32}, "versions": {},
                 "bindings": {"checked": 12, "missing": []} if bindings is None else bindings}
        if verified:
            tool.write_json(plan["area"] / tool.VERIFY_RECORD, {
                "schema": "framework-verify/v1", "utc": "2026-12-11T00:00:00Z", "tree": {"ok": True}, "container": about,
                "own_tests": {"a_test_of_the_pin_fixture": {"status": 0, "ok": True, "required": True,
                                                            "states": "pytest: 1 passed, 1 warning"}}})
        (work / "config.json").write_text(json.dumps(dict(config, smoke_limit=0)))

        class Kept:
            plan_path = work / "kept" / "plan.json"
            archives = None
        Kept.channel = channel
        original, original_capture = driver.ensure_stimulus, driver.reference_capture

        def ensure(setup, name, capture=None, limit=None):
            where, stimulus = original(setup, name if name in ("unity", "unity_floor") else "unity", Kept, None)
            if name == "reference_pair" and not (where / "counterpart").exists():
                sources, made = importer.sources_of(stimulus), {"matched_filter": [], "filtered": []}
                for item in stimulus.record["opportunities"]:
                    source, lattice = sources[item["grant_id"]]
                    values, valid = views.least_squares(lattice.take(stimulus.grid(item["sequence"])), lattice.pilots()[None])
                    for estimate, held in made.items():
                        held.append(importer.record_of(source, values, valid, estimate, "free_energy_filter", item,
                                                       stimulus.record["grants"][item["grant_id"]]["record_sha256"],
                                                       item["sfn"] * 20 + item["slot"], 1, len(held)))
                importer.write_archive(where / "counterpart" / "consumer-o2", made["matched_filter"], 1)
                importer.write_archive(where / "counterpart" / "consumer-o3", made["filtered"], 1)
                tool.write_json(where / "counterpart" / "counterpart.json", {"schema": "framework-counterpart/v1"})
            return where, stimulus
        container, runs = Container(faults), []

        def timed_double(plan, workload, mode, schedule, output, log, engine=None, grant=None, extra=()):
            runs.append((workload, mode, Path(str(engine)).name if engine else Path(grant["engines"]).read_text().split()[0]))
            Path(output).mkdir(parents=True, exist_ok=True)
            lines = [{"schema": records.CALL_SCHEMA, "index": item["index"], "slot": item["slot"], "grid": item["grid"],
                      "t_release_ns": item["release_ns"], "t_start_ns": item["release_ns"] + 5,
                      "t_complete_ns": item["release_ns"] + 905, "lateness_ns": 5, "service_ns": 900, "crc_ok": True,
                      "sample": True} for item in schedule]
            (Path(output) / "calls.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
            (Path(output) / "timed.json").write_text(json.dumps({
                "schema": records.TIMED_SCHEMA, "workload": workload, "mode": mode, "calls": len(lines), "crc_failed": 0,
                "first_payload_equal": True, "last_payload_equal": True}))
            return 0, ""

        def no_tests(plan, timed=True, say=print, untimed=True):
            if untimed:
                raise AssertionError("no configuration of the step runs the untimed tests of the pin in a gate: they are read "
                                     "by their record")
            return {"pusch_tests": {"status": 0, "last": "passed", "log": "", "required": True}}
        doubles = {"replay_tool": container, "resolve": lambda path=None: plan,
                   "check_tree": lambda plan: {"ok": True, "identical": 10, "large_files": 1, "files": 12, "differing": [],
                                               "differing_count": 0, "patched": 1, "runner_current": True},
                   "describe_container": lambda plan, log: about, "own_tests": no_tests, "timed": timed_double}
        kept = {name: getattr(tool, name) for name in doubles}
        for name, double in doubles.items():
            setattr(tool, name, double)
        driver.ensure_stimulus = ensure
        driver.reference_capture = lambda setup: (Kept, work / "kept")
        try:
            import contextlib
            import io
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                status = driver.main(["--config", str(work / "config.json"), "--output-dir", str(work / "run" / "framework_pusch"),
                                      "--stimuli", str(work / "stimuli")])
        finally:
            for name, value in kept.items():
                setattr(tool, name, value)
            driver.ensure_stimulus, driver.reference_capture = original, original_capture
        out = work / "run" / "framework_pusch"
        grade = json.loads((out / "grade.json").read_text())
        self.container, self.plan, self.work, self.said = container, plan, work, said.getvalue()
        return status, out, grade, (out / "grade.txt").read_text(encoding="ascii"), runs

    def failed(self, grade):
        return [(item["case"], item["check"]) for item in grade["results"] if not item["passed"]]

    def test_the_gate_runs_to_its_records_behind_the_double(self):
        status, out, grade, text, runs = self.launch(driver.load_config(ROOT / "configs/integration/framework_pusch.json"))
        self.assertEqual(self.failed(grade), [], self.said[-6000:])
        self.assertEqual((status, grade["judgment"], grade["cases"], grade["cases_passed"]), (0, "pass", 6, 6))
        run = records.check_run(json.loads((out / "framework_run.json").read_text()), self.plan["study"])
        self.assertTrue(records.run_passed(run))
        self.assertEqual(sorted(run["unity"]["slots"], key=int), ["7", "8", "9", "17", "18", "19"])
        self.assertEqual(run["unity"]["stimulus"]["id"], "unity-floor-ota-100mhz")
        self.assertEqual(run["unity"]["noise"]["snr_db"], 30.0)
        self.assertEqual((run["unity"]["without_noise"]["decoded"], run["unity"]["without_noise"]["of"]), (6, 6))
        self.assertEqual(run["unity"]["reference_receiver"]["unity_floor"], {"decoded": 6, "of": 6})
        self.assertEqual(run["unity"]["engine_reference"]["measured"]["matched_filter"],
                         {"largest_absolute": 0.0, "largest_reference": 1.0, "not_finite": 0})
        self.assertTrue(run["control"]["within"])
        self.assertEqual(run["control"]["coverage"]["compared"], 6)
        parity = records.check_parity(json.loads((out / "receiver_parity.json").read_text()))
        self.assertEqual(len(parity["pairs"]), 9)
        self.assertEqual(sorted({pair["channel_filter"] for pair in parity["pairs"]}), sorted(records.FILTERS))
        self.assertIn(("replay", "identity_filter"), self.container.calls)
        self.assertTrue((self.work / "stimuli" / "unity-ota-100mhz" / "platforms").is_dir())
        self.assertNotIn("FAIL", text)
        self.assertIn(("lower", "free_energy_filter"), self.container.calls)
        self.assertIn("without noise the engines returned the transport block for 6 of 6 grids", text)
        self.assertIn("Largest difference by output:", text)
        # The gate of the step is its untimed part. The tests of the pin are read by the record of their run on this
        # build, the names that the adapter takes of the bindings are a check of the environment, and the timed
        # runner is recorded as not launched: no engine at level 5 is lowered and no runner is started.
        self.assertIn("PASS  I-10 environment tests of the pin: the tests of the pin passed on this build", text)
        self.assertIn("PASS  I-10 environment bindings: the runtime bindings of MLIR-TensorRT hold the 12 names", text)
        self.assertEqual(sorted(run["framework"]["own_tests"]), ["a_test_of_the_pin_fixture"])
        self.assertEqual((runs, run["timed"]["launched"], run["timed"]["rows"]), ([], False, []))
        self.assertIn("make framework-timed", run["timed"]["states"])
        self.assertNotIn(("lower-vector", None), self.container.calls)

    def test_a_gate_on_a_build_that_was_not_verified_stops_at_its_environment(self):
        status, out, grade, text, runs = self.launch(driver.load_config(ROOT / "configs/integration/framework_pusch.json"),
                                                     verified=False)
        self.assertEqual(status, 1)
        self.assertEqual(self.failed(grade)[0], ("environment", "tests of the pin"))
        self.assertIn("python scripts/framework_replay.py verify", text)
        # A gate stops there: every case that builds on the environment is blocked and nothing is launched.
        self.assertEqual(self.failed(grade)[1:], [(case, "blocked") for case in ("unity", "control", "comparison", "timed",
                                                                                 "records")])
        self.assertEqual([call for call in self.container.calls if call[0] in ("lower", "replay")], [])

    def test_bindings_without_a_name_fail_the_environment_before_a_lowering(self):
        status, out, grade, text, runs = self.launch(
            driver.load_config(ROOT / "configs/integration/framework_pusch_check.json"),
            bindings={"checked": 12, "missing": ["runtime.RuntimeClient.copy_to_host"]})
        self.assertEqual(status, 1)
        self.assertEqual(self.failed(grade)[0], ("environment", "bindings"))
        self.assertIn("do not hold what the adapter takes of them: runtime.RuntimeClient.copy_to_host", text)
        self.assertEqual([call for call in self.container.calls if call[0] in ("lower", "replay")], [])

    def test_the_quick_check_runs_the_cases_of_the_gate_and_keeps_going_after_a_fault(self):
        check = driver.load_config(ROOT / "configs/integration/framework_pusch_check.json")
        # Without a fault it is the gate on the first opportunities: every case, and nothing accepted.
        status, out, grade, text, runs = self.launch(check)
        self.assertEqual(self.failed(grade), [], self.said[-6000:])
        self.assertEqual((status, grade["cases"], grade["cases_passed"], grade["mode"]), (0, 6, 6, "check"))
        self.assertIn("no acceptance", grade["acceptance"])
        self.assertTrue((out / "framework_run.json").is_file() and (out / "receiver_parity.json").is_file())
        self.assertIn("NOTE  I-10 environment the tests of the pin passed on this build", text)
        # The replay of the unity vector ends with a fault, as the replays of the first quick checks on the Spark did.
        # The case fails, and the cases after it still run: the control and the comparison need the pair and no
        # result of the unity vector, so one run shows what they find. The records wait for the unity vector.
        status, out, grade, text, runs = self.launch(check, faults=(("replay", "unity-floor"),))
        self.assertEqual(status, 1)
        self.assertEqual(self.failed(grade), [("unity", "driver"), ("records", "blocked")])
        self.assertIn("a fault of the double", text)
        self.assertIn("an earlier case left no unity for it", text)
        for line in ("PASS  I-10 control matched filter equals O2", "PASS  I-10 comparison matched filter under every filter",
                     "PASS  I-10 comparison smoke set identity_filter"):
            self.assertIn(line, text)
        self.assertEqual(grade["cases_passed"], 4)
        # The same fault in a gate blocks what builds on the case.
        gate = driver.load_config(ROOT / "configs/integration/framework_pusch.json")
        status, out, grade, text, runs = self.launch(gate, faults=(("replay", "unity-floor"),))
        self.assertEqual(self.failed(grade), [("unity", "driver"), ("control", "blocked"), ("comparison", "blocked"),
                                              ("records", "blocked")])

    def test_the_timed_runner_is_a_run_of_its_own(self):
        status, out, grade, text, runs = self.launch(driver.load_config(ROOT / "configs/integration/framework_pusch_timed.json"))
        self.assertEqual(self.failed(grade), [], self.said[-6000:])
        self.assertEqual((status, grade["mode"], grade["cases"], grade["cases_passed"]), (0, "timed", 3, 3))
        self.assertIn("no acceptance of the step", grade["acceptance"])
        self.assertEqual(runs[:2], [("vector", "stream", "engine.trtengine"), ("vector", "graph", "engine.trtengine")])
        self.assertEqual(runs[2:], [("grant", "stream", str(slot)) for slot in (7, 8, 9, 17, 18, 19)])
        self.assertIn("PASS  I-10 timed vector stream", text)
        self.assertIn("PASS  I-10 timed tests of the pin", text)
        self.assertIn("workload (b), the grant of the study through the C++ pipeline", text)
        self.assertIn("beside the sensor under MPS: not run by this gate", text)
        self.assertFalse((out / "framework_run.json").exists())
        self.assertNotIn(("replay", "identity_filter"), self.container.calls)


if __name__ == "__main__":
    unittest.main()
