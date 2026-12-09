"""Sprint 4.7 driver on stand-in controls (selector demo_guard): python tests/unit/test_demo_guard_driver.py

tests/integration/demo_guard.py is the driver that make accept-s4.7 runs on the DGX Spark. Here
it runs as a rehearsal: the real guard, the real runner and the real sense_host of the host
twin, with the launcher double of the earlier sprints in place of the receiver and the MPS
double in place of the daemon, on the small set of the Sprint 4.3 rehearsal. A rehearsal grades
every case and leaves the hardware gate open: this host has no GPU, no MPS daemon and no
receiver, so the tools of the adapter are doubles, ./build-demo.sh --check is not read, and the
second CUDA process is a client that the MPS double lists.

  * a rehearsal on a tree without a baseline deploys three times, two loops each: it writes the
    candidate record with its reference, passes static, built and deployed on the unchanged
    tree, catches each of the three seeded faults with the check that the card names, and
    deploys once more. The copy of the tree that held the faults is unchanged behind them, and
    no file of the checkout was written;
  * on a tree that holds a baseline nothing is written and the tree is checked against it;
  * a reference window whose logit is two millionths off, a count of the schedule that is not
    the one of the record and a scenario that does not function each fail the check deployed
    and name what differs, and a guard whose control failed seeds no fault;
  * a tree that does not deploy the demonstration is not recorded, and a host that is not free
    is not deployed on;
  * the driver refuses an output directory that exists and a configuration it cannot read.

It needs cmake, a C++17 compiler, NumPy, PyTorch and pybind11, as the rehearsals of the earlier
sprints do, and skips without them. It is of the demonstration suite: it runs what Sprints 0 to
4.5 built, and rule G9 freezes it with them.
"""

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_guard as guard  # noqa: E402
from ocudu_cuda_isac.evaluation import baseline as bl  # noqa: E402

CASES = ("lock", "write", "static", "built", "deployed", "faults", "again", "records")
NAMES = ["dsp_only", "capture_only", "ai_only", "concurrent", "reference_runtime", "time_slicing", "consumer_exit",
         "consumer_restart"]
STAGE = CASE43 = DRIVER = PROBLEM = ROOT_DIR = RUN = None


def setUpModule():
    global STAGE, CASE43, DRIVER, PROBLEM, ROOT_DIR
    import test_advisor_demo_driver as stage
    STAGE = stage
    stage.setUpModule()
    PROBLEM = stage.PROBLEM
    if PROBLEM is not None:
        return
    # The case of the Sprint 4.3 rehearsal gives its small profile and the doubles of its launcher.
    CASE43 = stage.DriverTests("test_a_rehearsal_runs_the_pass_then_the_loops_and_leaves_the_hardware_gate_open")
    CASE43.setUp()
    spec = importlib.util.spec_from_file_location("demo_guard_driver", ROOT / "tests/integration/demo_guard.py")
    DRIVER = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(DRIVER)
    ROOT_DIR = stage.ROOT_DIR.parent / "s47"
    ROOT_DIR.mkdir()


def tearDownModule():
    if RUN is not None:
        RUN["scratch"].cleanup()
    if CASE43 is not None:
        CASE43.doCleanups()
    if STAGE is not None:
        STAGE.tearDownModule()


def settings_of():
    """The configuration of the gate at the size of a rehearsal: four windows of one validation pair per visit."""
    settings = json.loads((ROOT / "configs/integration/demo_guard.json").read_text(encoding="ascii"))
    settings["expect"]["min_reference_windows"] = 2
    return settings


def drive(scratch, name="out", settings=None, extra=(), baseline=None, fault=None, environment=None):
    """One run of the driver as a rehearsal, on the doubles of the Sprint 4.3 rehearsal."""
    out, config = Path(scratch) / name, Path(scratch) / f"{name}-config.json"
    settings = copy.deepcopy(settings or settings_of())
    path = Path(scratch) / f"{name}-profile.json"
    path.write_text(json.dumps(CASE43.profile))
    settings["profile"] = str(path)
    # A tree without a baseline, whatever the checkout holds: the record of a rehearsal is never the one of the tree.
    settings["baseline"] = str(baseline or Path(scratch) / f"{name}-no-baseline.json")
    config.write_text(json.dumps(settings))
    arguments = ["--config", str(config), "--output-dir", str(out), "--rehearsal", "--core-build",
                 str(STAGE.STAGE.STAGE.BUILD), "--s35-run", str(STAGE.STAGE.STAGE.STAGE.reference["out"]), *extra]
    said, errors, status = io.StringIO(), io.StringIO(), None
    kept = {key: os.environ.get(key) for key in (environment or {})}
    os.environ.update(environment or {})
    try:
        with CASE43.doubles(fault), contextlib.redirect_stdout(said), contextlib.redirect_stderr(errors):
            try:
                status = DRIVER.main(arguments)
            except SystemExit as stop:
                status = stop.code
    finally:
        for key, value in kept.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    made = {"status": status, "out": out, "said": said.getvalue(), "errors": errors.getvalue(), "grade": None,
            "failed": None}
    if (out / "grade.json").is_file():
        made["grade"] = json.loads((out / "grade.json").read_text())
        made["failed"] = [f"{item['case']} {item['check']}: {item['detail']}" for item in made["grade"]["results"]
                          if not item["passed"]]
    return made


def passing():
    """The one rehearsal that writes a record and passes: every case of this module reads it or a copy of its record."""
    global RUN
    if RUN is None:
        scratch = tempfile.TemporaryDirectory(dir=ROOT_DIR)
        RUN = dict(drive(scratch.name), scratch=scratch)
    return RUN


class DriverTests(unittest.TestCase):
    def setUp(self):
        if PROBLEM is not None:
            self.skipTest(PROBLEM)
        scratch = tempfile.TemporaryDirectory(dir=ROOT_DIR)
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def lines(self, run, case):
        return [line for line in (run["out"] / "grade.txt").read_text(encoding="ascii").splitlines()
                if line[6:].startswith(f"S4.7 {case} ")]

    def test_a_rehearsal_writes_the_record_and_passes_every_case_and_leaves_the_hardware_gate_open(self):
        run = passing()
        self.assertEqual(run["status"], 0, run["said"][-6000:] + run["errors"][-2000:])
        grade, out = run["grade"], run["out"]
        self.assertEqual((grade["schema"], grade["selector"], grade["judgment"], grade["cases"], grade["cases_passed"],
                          grade["checks_failed"], grade["rehearsal"]),
                         ("integration-grade/demo_guard/v1", "demo_guard", "pass", 8, 8, 0, True))
        # A rehearsal grades every case and closes nothing: the gate of the sprint is the DGX Spark.
        self.assertEqual(grade["hardware_gate"], "open: a rehearsal runs no receiver, no kernel on a device and no MPS "
                                                 "daemon")
        self.assertEqual(sorted({item["case"] for item in grade["results"]}), sorted(CASES))
        self.assertIn("demo_guard: 8 of 8 cases", run["said"])
        self.assertIn("judgment pass, hardware gate open", run["said"])
        # ---- The candidate record: written once, into the output directory, and never into the checkout.
        record, sha256 = bl.load_record(out / "baseline.json")
        self.assertEqual(grade["baseline"], {"version": 1, "sha256": sha256, "written_by_this_gate": True})
        self.assertEqual((record["schema"], record["version"], record["previous"]), ("demo-baseline/v1", 1, None))
        self.assertEqual(record["launch"]["order"], NAMES)
        hardware = record["hardware"]
        self.assertEqual(sorted(hardware), ["counts", "deployment", "engine", "episodes", "host", "inputs", "launch",
                                            "medians", "model", "reference", "runtime", "schedule", "schemas", "tools",
                                            "units"])
        self.assertEqual((hardware["host"]["rehearsal"], hardware["deployment"]["loops"],
                          hardware["deployment"]["graded_loop"], hardware["deployment"]["operation"],
                          hardware["deployment"]["kpi"], hardware["deployment"]["page"]),
                         (True, 2, 1, "continuous", True, False))
        self.assertEqual(sorted(hardware["counts"]), sorted(NAMES))
        self.assertEqual(sorted(hardware["launch"]), sorted(NAMES))
        self.assertEqual(hardware["counts"]["concurrent"]["radio.tb.cuda.scheduled"], 12)
        self.assertEqual(hardware["counts"]["concurrent"]["sensing.cusense_like.windows.eligible"], 4)
        # What the offered schedule fixes is the same in every deployment of a tree. The replay plan names its
        # run and the place of its files, so its hash is of one deployment and is not recorded.
        self.assertEqual(sorted(hardware["schedule"]), ["duration_us", "offered_sha256", "opportunities"])
        self.assertEqual(hardware["schedule"]["opportunities"], 12)
        # The launch specification of a visit holds no path of its deployment: the visit, the loop and the
        # deployment are names, so that two deployments of one tree give the same specification.
        launch = json.dumps(hardware["launch"])
        self.assertNotIn(str(out), launch)
        self.assertIn('"@visit/sensor"', launch)
        self.assertIn('"@deployment/loops/@loop/capture_only/tail-o3"', launch)
        # The reference: the kept O3 records of the capture-only visit of the graded loop, copied beside the
        # record, with the digest of the input, the logit and the cell of each window that sense_host scored.
        reference = hardware["reference"]
        self.assertEqual((reference["scenario"], reference["visit"], len(reference["windows"])), ("capture_only",
                                                                                                 "0001/capture_only", 4))
        records = Path(reference["directory"])
        self.assertEqual(records.resolve(), (out / "write/reference/records").resolve())
        self.assertEqual(guard.archive_sha256(records), (reference["sha256"], reference["files"]))
        self.assertEqual(len(list(records.glob("*.obs"))), reference["files"] - 1)
        for window in reference["windows"]:
            self.assertEqual(sorted(window), ["cell", "id", "input_sha256", "logit"])
            self.assertRegex(window["input_sha256"], "^[0-9a-f]{64}$")
        self.assertEqual(sorted(hardware["units"]), ["clutter", "detector", "ingest", "input", "model", "normalizer",
                                                     "smoothing", "symbols", "window"])
        self.assertEqual(hardware["medians"]["tripwires_us"], {"pusch_service": 30.0, "cusense_boundary": 50.0})
        # ---- Three deployments, two loops each, and the host given back behind each.
        for name in ("write", "deployed", "again"):
            manifest = json.loads((out / name / "deployment/manifest.json").read_text())
            self.assertEqual((manifest["exit_status"], manifest["loops"]["complete"], manifest["visits"]["functions"]),
                             (0, 2, 16), name)
        self.assertFalse((out / "host" / bl.STUDY_STATE).exists())
        self.assertFalse((ROOT / bl.STUDY_STATE).exists() and str(out) in (ROOT / bl.STUDY_STATE).read_text())
        # ---- The lines of each case, as the gate prints them.
        said = (out / "grade.txt").read_text(encoding="ascii")
        self.assertTrue(said.isascii())
        for line in ("PASS  S4.7 lock free: this host is free for a deployment of the guard",
                     "PASS  S4.7 write deployment: python scripts/run_demo.py --loops 2 --kpi on --gui off deployed the "
                     "accepted tree",
                     "PASS  S4.7 write reference: the 13 files that obs_tail kept of the O3 ring in 0001/capture_only are "
                     "the reference",
                     "PASS  S4.7 write record: baseline.json is version 1 of demo-baseline/v1",
                     "PASS  S4.7 static frozen: the 10 files that rule G2 freezes have the bytes of the baseline",
                     "PASS  S4.7 static native: ", "PASS  S4.7 static suite: ", "PASS  S4.7 static recipes: ",
                     "PASS  S4.7 static schemas: ", "PASS  S4.7 static launch: ", "PASS  S4.7 static shared: ",
                     "NOTE  S4.7 static tag: rehearsal: this record is not the baseline of the checkout",
                     "NOTE  S4.7 built check: rehearsal: ./build-demo.sh --check and the receipt of the adapter are not "
                     "read on a host without the builds",
                     "PASS  S4.7 built core: ", "PASS  S4.7 built units: sense_host --registry names the 9 units",
                     "PASS  S4.7 built inputs: the recorded inputs are where the baseline names them, with its bytes",
                     "PASS  S4.7 deployed loops: python scripts/run_demo.py --loops 2 --kpi on --gui off deployed 16 "
                     "visits: each of 8 scenarios functions in the warm-up loop and in the graded loop, in list order",
                     "PASS  S4.7 deployed counts: the 78 counts that the schedule and the entries fix are those of the "
                     "baseline in each of 8 scenarios of the graded loop",
                     "PASS  S4.7 deployed schemas: the 12 files of a deployment and of a visit name the schemas of the "
                     "baseline",
                     "PASS  S4.7 deployed launch: the launch specification of each of 8 visits of the graded loop is the "
                     "one that the baseline holds of its scenario",
                     "PASS  S4.7 deployed replay: sense_host of this tree scored the 4 windows of the reference records",
                     "4 were given the input of the baseline, by its digest, and each has the logit of the baseline within "
                     "1e-06, the largest difference 0, and its location cell",
                     "NOTE  S4.7 deployed medians: recorded and not graded, concurrent of the graded loop",
                     "Nothing fails here: no level is calibrated",
                     "PASS  S4.7 faults copy: the faults of the tree are seeded in a copy of the tree (faults/tree)",
                     "PASS  S4.7 faults source: a changed comment in native/sense_core/host/sense_host.cpp: static reports "
                     "it as amended",
                     "PASS  S4.7 faults profile: \"cadence_hz\": 2 became \"cadence_hz\": 4 in the profile: static names "
                     "the file",
                     "PASS  S4.7 faults client: a second CUDA process on the GPU",
                     "PASS  S4.7 again loops: ", "PASS  S4.7 again replay: ",
                     "PASS  S4.7 records record: demo_guard.json holds the hash of the baseline"):
            self.assertIn(line, said)
        self.assertNotIn("FAIL  ", said)
        # No latency is graded: a median is a NOTE, in the check deployed and behind the faults.
        self.assertEqual([line[:4] for line in self.lines(run, "deployed") if " medians: " in line], ["NOTE"])
        self.assertEqual([line[:4] for line in self.lines(run, "again") if " medians: " in line], ["NOTE"])

    def test_the_record_of_the_gate_names_each_fault_with_the_check_that_caught_it(self):
        run = passing()
        self.assertEqual(run["status"], 0, run["failed"])
        out = run["out"]
        made = json.loads((out / "demo_guard.json").read_text(encoding="ascii"))
        self.assertEqual((made["schema"], made["selector"], made["graded"], made["rehearsal"]),
                         ("demo-guard/v1", "demo_guard", False, True))
        self.assertEqual((made["baseline"]["sha256"], made["baseline"]["version"], made["baseline"]["written_by_this_gate"],
                          made["baseline"]["file"], made["baseline"]["in_the_tree"]),
                         (run["grade"]["baseline"]["sha256"], 1, True, "baseline.json", "experiments/demo/baseline.json"))
        self.assertEqual(sorted(made["checks"]), ["again", "built", "deployed", "static"])
        for name, check in made["checks"].items():
            self.assertTrue(check["passed"], name)
            self.assertTrue(check["lines"], name)
            self.assertFalse([line for line in check["lines"] if line.startswith("fail ")], name)
        self.assertEqual({item["fault"]: item["caught_by"] for item in made["faults"]},
                         {"source": ["static", "built"], "profile": ["static"], "client": ["lock"]})
        self.assertEqual(run["grade"]["faults_caught"], {"source": ["static", "built"], "profile": ["static"],
                                                         "client": ["lock"]})
        by = {item["fault"]: item for item in made["faults"]}
        self.assertIn("amended: native/sense_core/host/sense_host.cpp (other bytes). Rule G3", by["source"]["static"])
        self.assertIn("the sources changed since the build, first: host/sense_host.cpp", by["source"]["built"])
        self.assertIn("amended: experiments/demo/profile.json (other bytes). Rule G2 freezes these files",
                      by["profile"]["static"])
        self.assertIn("the MPS server lists the client(s) 1: the GPU is in use", by["client"]["lock"])
        self.assertEqual(made["reference"]["windows"], 4)
        self.assertEqual(sorted(made["deployments"]), ["again", "deployed", "write"])
        self.assertEqual(made["medians_us"]["scenario"], "concurrent")
        for key in ("baseline", "deployed", "again"):
            self.assertEqual(sorted(made["medians_us"][key]), ["cusense_boundary", "first_sample_to_decision",
                                                               "pusch_service"])
        self.assertEqual(made["tag"]["name"], "demo-baseline-1")
        self.assertEqual(made["tag"]["command"], 'git tag -a demo-baseline-1 -m "Baseline 1 of the accepted demonstration"')
        manifest = json.loads((out / "manifest.json").read_text(encoding="ascii"))
        self.assertEqual((manifest["rehearsal"], manifest["files"]),
                         (True, ["demo_guard.json", "baseline.json", "grade.json", "grade.txt", "comparison.json"]))
        # ---- The faults of the tree were seeded in a copy, each alone, and the copy is the tree again behind them.
        tree = out / "faults/tree"
        for name in ("native/sense_core/host/sense_host.cpp", "experiments/demo/profile.json"):
            self.assertEqual((tree / name).read_bytes(), (ROOT / name).read_bytes(), name)
        self.assertEqual(bl.snapshot(tree), bl.snapshot(ROOT))
        states = {label: {item["name"]: item["state"] for item in json.loads((out / f"faults/static-{label}.json").read_text())}
                  for label in ("clean", "source", "source-reverted", "profile", "profile-reverted")}
        self.assertEqual((states["source"]["native"], states["source"]["frozen"]), ("fail", "pass"))
        self.assertEqual((states["profile"]["frozen"], states["profile"]["native"]), ("fail", "pass"))
        for label in ("clean", "source-reverted", "profile-reverted"):
            self.assertNotIn("fail", states[label].values(), label)
        self.assertEqual([item["state"] for item in json.loads((out / "faults/client/lock.json").read_text())
                          if item["name"] == "mps"], ["fail"])

    def test_the_readers_of_the_gate_read_what_the_driver_wrote(self):
        # What scripts/accept_s4_7.sh runs on the files of the driver, taken from the script and run as the gate
        # runs it, on the files that the driver wrote here. A rehearsal closes nothing: each reader says so, and
        # reads the same files as those of the hardware once they say that they are.
        run = passing()
        self.assertEqual(run["status"], 0, run["failed"])
        out, text = run["out"], (ROOT / "scripts/accept_s4_7.sh").read_text(encoding="ascii")
        sha256 = run["grade"]["baseline"]["sha256"]

        def between(opening, closing):
            first = text.index(opening) + len(opening)
            return text[first:text.index(closing, first)]

        def read(code, path):
            return subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=60)

        # ---- The grade.
        code = between("counts=$(\"$python\" -c '", "' \"$out/grade.json\"")
        done = read(code, out / "grade.json")
        self.assertEqual((done.returncode, done.stdout.strip(), done.stderr),
                         (1, f"8 of 8 cases, 30 of 30 checks, judgment pass, hardware gate open, baseline version 1 "
                             f"{sha256[:16]}", ""))
        grade = dict(run["grade"], rehearsal=False, hardware_gate="closed")
        (self.scratch / "grade.json").write_text(json.dumps(grade))
        done = read(code, self.scratch / "grade.json")
        self.assertEqual((done.returncode, done.stdout.strip()),
                         (0, f"8 of 8 cases, 30 of 30 checks, judgment pass, hardware gate closed, baseline version 1 "
                             f"{sha256[:16]}"))
        # ---- The record of the card.
        code = between("record=$(\"$python\" -c '", "' \"$out\" \\\n        2>")
        done = read(code, out)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("the record is that of a rehearsal", done.stderr)
        record = json.loads((out / "demo_guard.json").read_text(encoding="ascii"))
        (self.scratch / "demo_guard.json").write_text(json.dumps(dict(record, rehearsal=False)))
        done = read(code, self.scratch)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        said = done.stdout.strip()
        self.assertTrue(said.startswith(
            f"demo_guard.json holds the baseline, version 1, {sha256[:16]}, written by this gate; the lines of static, "
            "built and deployed on the unchanged tree and of deployed once more, 28 lines, all passed; the three seeded "
            "faults, each caught by the check that the card names"), said)
        self.assertIn("the reference of 13 files and 4 windows of 0001/capture_only; medians of concurrent in us, recorded "
                      "and not graded, baseline / deployed / again: PUSCH service ", said)
        self.assertTrue(said.endswith("the tree takes the tag demo-baseline-1 once the record is committed"), said)
        # ---- The third reader: sha256sum, grep, find, wc and cmp on the record, the reference and the copy.
        block = textwrap.dedent(between("    # wc and cmp, on the record in force, on the reference and on the copy that "
                                        "held the faults.\n", "\n    # No tracked file is written by this gate"))
        script = ("set -uo pipefail\npass() { echo \"PASS  $*\"; }\nfail() { echo \"FAIL  $*\"; }\ndetail() { :; }\n"
                  f"run_dir={self.scratch}\nout={out}\nbaseline={self.scratch / 'no-baseline.json'}\nheld=0\n" + block + "\n")
        done = subprocess.run(["bash", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.stderr, "")
        self.assertTrue(done.stdout.startswith(
            "PASS  S4.7 a third reader, with sha256sum, grep, find, wc and cmp: the baseline in force has the hash "
            f"{sha256[:16]}, which demo_guard.json names; it holds 4 reference windows with the digest of their input, as "
            "the record says; the reference records lie under "), done.stdout)
        self.assertIn("13 files, 12 of them records of the ring; and the two files that held a seeded fault are, in the "
                      "copy, the bytes of the tree again", done.stdout)

    def test_a_logit_two_millionths_off_and_a_count_that_is_not_of_the_record_fail_deployed_and_seed_no_fault(self):
        run = passing()
        self.assertEqual(run["status"], 0, run["failed"])
        # The record of the passing run is the baseline in force here, with two values that this tree does not
        # give: the logit of one reference window, and one count that the schedule fixes.
        record, _ = bl.load_record(run["out"] / "baseline.json")
        record = copy.deepcopy(record)
        window = record["hardware"]["reference"]["windows"][1]
        window["logit"] += 2e-6
        record["hardware"]["counts"]["concurrent"]["radio.tb.cuda.scheduled"] += 1
        held = self.scratch / "held.json"
        sha256 = bl.write_record(held, record)
        made = drive(self.scratch, baseline=held)
        self.assertEqual(made["status"], 1, made["said"][-3000:])
        said = (made["out"] / "grade.txt").read_text(encoding="ascii")
        # A baseline is written once: the one that the tree holds is in force, and the gate writes none.
        self.assertIn(f"PASS  S4.7 write in force: the tree holds version 1 of demo-baseline/v1, {sha256[:16]}", said)
        self.assertIn("a baseline is written once, so this gate writes none and checks the tree against the one in force",
                      said)
        self.assertFalse((made["out"] / "baseline.json").exists())
        self.assertFalse((made["out"] / "write").exists())
        self.assertEqual(made["grade"]["baseline"], {"version": 1, "sha256": sha256, "written_by_this_gate": False})
        # The static part and the builds are those of the record: both checks pass.
        self.assertEqual([line for line in self.lines(made, "static") + self.lines(made, "built")
                          if line.startswith("FAIL")], [])
        failed = [line for line in self.lines(made, "deployed") if line.startswith("FAIL")]
        self.assertEqual(len(failed), 2, failed)
        self.assertIn("FAIL  S4.7 deployed counts: concurrent: radio.tb.cuda.scheduled is 12 and the baseline holds 13. "
                      "Rule G8: the counts that the schedule fixes do not change", failed[0])
        self.assertIn(f"FAIL  S4.7 deployed replay: window {window['id']}: the same input gives the logit", failed[1])
        self.assertIn("2e-06 apart. Rule G3: sense_host is held by its behavior", failed[1])
        # The tree functions, and says so: what failed is the comparison with the record.
        self.assertIn("PASS  S4.7 deployed loops: ", said)
        # A guard whose control failed has shown nothing of a fault: none is seeded, and no record is written.
        for case in ("faults", "again", "records"):
            self.assertEqual(self.lines(made, case),
                             [f"FAIL  S4.7 {case} control: the unchanged tree did not pass the check deployed: the guard "
                              "has no control, and no fault is seeded"])
        self.assertFalse((made["out"] / "faults").exists())
        self.assertFalse((made["out"] / "again").exists())
        self.assertFalse((made["out"] / "demo_guard.json").exists())
        self.assertEqual((made["grade"]["judgment"], made["grade"]["cases_passed"], made["grade"]["faults_caught"]),
                         ("fail", 4, {}))

    def test_a_tree_that_does_not_deploy_the_demonstration_is_not_recorded(self):
        # The receiver of one scenario ends with a status: its visits do not function, in either loop.
        made = drive(self.scratch, fault="dsp_only:receiver-exit")
        self.assertEqual(made["status"], 1, made["said"][-3000:])
        failed = [line for line in self.lines(made, "write") if line.startswith("FAIL")]
        self.assertEqual(len(failed), 1, failed)
        self.assertIn("FAIL  S4.7 write driver: GuardError: the tree does not deploy the demonstration, and nothing is "
                      "recorded: ", failed[0])
        self.assertIn("0000/dsp_only does not function: it fails at", failed[0])
        self.assertFalse((made["out"] / "baseline.json").exists())
        self.assertFalse((made["out"] / "write/reference").exists())
        self.assertIsNone(made["grade"]["baseline"])
        for case in CASES[2:]:
            self.assertEqual(self.lines(made, case),
                             [f"FAIL  S4.7 {case} control: no baseline is in force: the tree did not deploy the "
                              "demonstration, or its record could not be written"])
        # The host was given back although the deployment failed.
        self.assertFalse((made["out"] / "host" / bl.STUDY_STATE).exists())
        self.assertEqual(made["grade"]["cases_passed"], 1)

    def test_a_host_that_is_not_free_is_not_deployed_on(self):
        # The MPS daemon lists a client that no deployment of the guard started.
        made = drive(self.scratch, environment={"MPS_PACING_FAULT": "foreign-client"})
        self.assertEqual(made["status"], 1, made["said"][-3000:])
        lines = self.lines(made, "lock")
        self.assertEqual(len(lines), 1)
        self.assertIn("FAIL  S4.7 lock free: the MPS server lists the client(s) 1: the GPU is in use", lines[0])
        for case in CASES[1:]:
            self.assertEqual(self.lines(made, case),
                             [f"FAIL  S4.7 {case} control: this host is not free: nothing is deployed beside a deployment, "
                              "a client of the MPS daemon or a run of the study"])
        self.assertEqual(sorted(path.name for path in made["out"].iterdir()),
                         ["comparison.json", "grade.json", "grade.txt", "manifest.json"])
        self.assertEqual((made["grade"]["cases_passed"], made["grade"]["hardware_gate"][:4]), (0, "open"))

    def test_the_driver_refuses_what_it_cannot_grade(self):
        (self.scratch / "there").mkdir()
        made = drive(self.scratch, name="there")
        self.assertEqual(made["status"], 2)
        self.assertIn("already exists. Evidence is never overwritten.", made["errors"])
        self.assertEqual(list((self.scratch / "there").iterdir()), [])
        for change, message in ((lambda settings: settings.update(loops=4),
                                 "loops is 2: the check deployed runs one warm-up loop and one graded loop"),
                                (lambda settings: settings["faults"].pop("client"),
                                 "faults names source with file and append, profile with find and replace, and client "
                                 "with ready_timeout_s"),
                                (lambda settings: settings["faults"]["source"].update(file="scripts/run_demo.py"),
                                 "the source fault changes a file of a native tree"),
                                (lambda settings: settings["faults"]["profile"].update(replace='"cadence_hz": 2'),
                                 "the profile fault changes one value of the profile of the tree"),
                                (lambda settings: settings["expect"].update(scenarios=0),
                                 "expect names scenarios and min_reference_windows, each a positive integer"),
                                (lambda settings: settings.update(reason=" "),
                                 "reason says why the record is written"),
                                (lambda settings: settings.update(selector="advisor_demo"),
                                 "the configuration must be a integration-config/demo_guard/v1 object with exactly"),
                                (lambda settings: settings.update(extra=1),
                                 "the configuration must be a integration-config/demo_guard/v1 object with exactly")):
            settings = settings_of()
            change(settings)
            made = drive(self.scratch, name="refused", settings=settings)
            self.assertEqual(made["status"], 2, message)
            self.assertIn(message, made["errors"])
            self.assertFalse((self.scratch / "refused").exists())
        # The configuration of the gate is the one that this module reads, at the size of the DGX Spark.
        config = json.loads((ROOT / "configs/integration/demo_guard.json").read_text(encoding="ascii"))
        self.assertEqual((config["schema"], config["selector"], config["profile"], config["baseline"], config["loops"],
                          config["expect"]),
                         ("integration-config/demo_guard/v1", "demo_guard", "experiments/demo/profile.json",
                          "experiments/demo/baseline.json", 2, {"scenarios": 8, "min_reference_windows": 150}))
        self.assertEqual(config["faults"]["source"]["file"], "native/sense_core/host/sense_host.cpp")
        self.assertEqual((config["faults"]["profile"]["find"], config["faults"]["profile"]["replace"]),
                         ('"cadence_hz": 2', '"cadence_hz": 4'))
        self.assertEqual((ROOT / "experiments/demo/profile.json").read_text(encoding="ascii")
                         .count(config["faults"]["profile"]["find"]), 1)


if __name__ == "__main__":
    unittest.main()
