#!/usr/bin/env python3
"""The Sprint 4.3 integration driver on stand-in controls: python tests/unit/test_advisor_demo_driver.py -v

The driver, tests/integration/advisor_demo.py, is a hardware command. Here it runs as a
rehearsal. The control is a Sprint 4.2 run that the driver of that sprint grades on the doubles
of its own driver tests (tests/unit/test_demo_scorecard_driver.py), which names a rehearsed
Sprint 4.1 run and the stand-in Sprint 3.5 run behind it. The runner, scripts/run_demo.py, is the
real one, and so are the loop of the deployment, the specification of every launch, the readers,
both reductions and every check of the driver. What stands in is the launcher and the processes
of a visit (tests/unit/advisor_demo_double.py): the launcher double of Sprint 4.1 with the real
sense_host of the host twin of the core, on a clock that moves by 20 s from visit to visit, with
the decisions of a visit on the clock of its receiver.

The rehearsal runs the pass in the operation test and then the loops of the operation continuous
on the small set, one validation pair, twelve releases and four windows per visit. It grades
every case, writes advisor_demo.json and leaves its hardware gate open, and each injected fault
must fail the check that names it. A pass in which one scenario does not function is not looped.

It needs cmake, a C++17 compiler, NumPy, PyTorch and pybind11, and no CUDA and no MPS.
"""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import advisor_demo_double as double  # noqa: E402

CASES = ("control", "test", "continuous", "one_path", "replay", "gates", "faults", "records")
CHECKS = 20
NAMES = ["dsp_only", "capture_only", "ai_only", "concurrent", "reference_runtime", "time_slicing", "consumer_exit",
         "consumer_restart"]
AFTER_TEST = [f"{case} control" for case in CASES[2:]]
STAGE = CASE42 = S42_RUN = DRIVER = PROBLEM = ROOT_DIR = None


def setUpModule():
    global STAGE, CASE42, S42_RUN, DRIVER, PROBLEM, ROOT_DIR
    import test_demo_scorecard_driver as stage
    STAGE = stage
    stage.setUpModule()
    PROBLEM = stage.PROBLEM
    if PROBLEM is not None:
        return
    # The stand-in for the accepted Sprint 4.2 run: the driver of that sprint on its own stand-in control.
    CASE42 = stage.DriverTests("test_a_rehearsal_reduces_every_case_and_leaves_the_hardware_gate_open")
    CASE42.setUp()
    made = CASE42.drive("accepted")
    assert made["status"] == 0, made["failed"]
    S42_RUN = made["out"]
    import importlib.util
    spec = importlib.util.spec_from_file_location("advisor_demo_driver", ROOT / "tests/integration/advisor_demo.py")
    DRIVER = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(DRIVER)
    ROOT_DIR = stage.STAGE.STAGE.root / "s43"
    ROOT_DIR.mkdir()


def tearDownModule():
    if CASE42 is not None:
        CASE42.doCleanups()
    if STAGE is not None:
        STAGE.tearDownModule()


class DriverTests(unittest.TestCase):
    def setUp(self):
        if PROBLEM is not None:
            self.skipTest(PROBLEM)
        scratch = tempfile.TemporaryDirectory(dir=ROOT_DIR)
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        launcher = STAGE.CASE  # the driver case of Sprint 4.1: its small configuration and its adapter receipt
        self.launch_config = self.scratch / "mps_pacing.json"
        self.launch_config.write_text(json.dumps(launcher.settings))
        self.profile = json.loads((ROOT / "experiments/demo/profile.json").read_text(encoding="ascii"))
        self.profile["deployment"]["launch_config"] = str(self.launch_config)
        for entry in self.profile["scenarios"]["list"]:
            entry["episodes"]["pairs"] = 1
        self.settings = json.loads((ROOT / "configs/integration/advisor_demo.json").read_text(encoding="ascii"))
        # The small deployment: the warm-up loop and two loops behind it, which is two wraps.
        self.settings["continuous"]["loops"] = 3
        self.settings["expect"]["min_loops_after_warmup"] = 2

    @contextlib.contextmanager
    def doubles(self, fault=None, recount=None):
        """The launcher and the adapter receipt of a rehearsal in place of the real ones, and one fault or none."""
        run_demo = DRIVER.run_demo
        import native_adapter
        saved = (native_adapter.verified_receipt, run_demo.run_m1.launch, run_demo.run_m1.Mps, run_demo.RECOUNT)
        native_adapter.verified_receipt = lambda build: STAGE.CASE.receipt()
        run_demo.run_m1.launch, run_demo.run_m1.Mps = double.launch, double.Mps
        if recount is not None:
            run_demo.RECOUNT = recount
        kept = os.environ.pop("ADVISOR_DEMO_FAULT", None)
        if fault:
            os.environ["ADVISOR_DEMO_FAULT"] = fault
        affinity = os.sched_getaffinity(0)
        try:
            yield run_demo
        finally:
            native_adapter.verified_receipt, run_demo.run_m1.launch, run_demo.run_m1.Mps, run_demo.RECOUNT = saved
            os.environ.pop("ADVISOR_DEMO_FAULT", None)
            if kept is not None:
                os.environ["ADVISOR_DEMO_FAULT"] = kept
            os.sched_setaffinity(0, affinity)

    def write_profile(self, name="profile", profile=None):
        path = self.scratch / f"{name}.json"
        path.write_text(json.dumps(profile or self.profile))
        return path

    def drive(self, name="out", fault=None, settings=None, profile=None, extra=(), recount=None, s42_run=None):
        out, config = self.scratch / name, self.scratch / f"{name}-config.json"
        settings = copy.deepcopy(settings or self.settings)
        settings["profile"] = str(self.write_profile(f"{name}-profile", profile))
        config.write_text(json.dumps(settings))
        arguments = ["--config", str(config), "--s42-run", str(s42_run or S42_RUN), "--output-dir", str(out),
                     "--rehearsal", "--core-build", str(STAGE.STAGE.BUILD), *extra]
        said, errors, status = io.StringIO(), io.StringIO(), None
        with self.doubles(fault, recount), contextlib.redirect_stdout(said), contextlib.redirect_stderr(errors):
            try:
                status = DRIVER.main(arguments)
            except SystemExit as stop:
                status = stop.code
        made = {"status": status, "out": out, "said": said.getvalue(), "errors": errors.getvalue(), "grade": None,
                "failed": None}
        if (out / "grade.json").is_file():
            made["grade"] = json.loads((out / "grade.json").read_text())
            made["failed"] = [f"{item['case']} {item['check']}" for item in made["grade"]["results"] if not item["passed"]]
        return made

    def deploy(self, name, arguments=(), fault=None, profile=None):
        """One deployment by the runner alone, as a rehearsal. Returns (status, directory, output, errors)."""
        out = self.scratch / name
        said, errors, status = io.StringIO(), io.StringIO(), None
        with self.doubles(fault) as run_demo, contextlib.redirect_stdout(said), contextlib.redirect_stderr(errors):
            try:
                status = run_demo.main(["--output-dir", str(out), "--profile", str(self.write_profile(name, profile)),
                                        "--rehearsal", "--core-build", str(STAGE.STAGE.BUILD), "--s35-run",
                                        str(STAGE.STAGE.STAGE.reference["out"]), *arguments])
            except SystemExit as stop:
                status = stop.code
        return status, out, said.getvalue(), errors.getvalue()

    def test_a_rehearsal_runs_the_pass_then_the_loops_and_leaves_the_hardware_gate_open(self):
        run = self.drive()
        self.assertEqual(run["status"], 0, run["said"][-4000:] + run["errors"][-2000:])
        grade, out = run["grade"], run["out"]
        self.assertEqual((grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks"], grade["checks_failed"],
                          grade["rehearsal"], grade["levels_status"], grade["loops"], grade["closes_ticket"]),
                         ("pass", 8, 8, CHECKS, 0, True, "proposed", 3, False))
        self.assertTrue(grade["hardware_gate"].startswith("open: a rehearsal runs no receiver"))
        self.assertEqual((grade["operations"], grade["exit_statuses"]), (["test", "continuous"], {"test": 0, "continuous": 0}))
        self.assertEqual(grade["not_built"], {})
        self.assertEqual(tuple(dict.fromkeys(item["case"] for item in grade["results"])), CASES)
        lines = (out / "grade.txt").read_text()
        self.assertEqual(lines.count("PASS  S4.3 "), CHECKS)
        self.assertNotIn("FAIL  ", lines)
        for text in (
                "holds an ordered list of 8 scenarios with the status proposed",
                "dsp_only (control), capture_only (control), ai_only (control), concurrent (graded), reference_runtime "
                "(control), time_slicing (control), consumer_exit (diagnostic), consumer_restart (diagnostic)",
                "the operation of a deployment that names none is continuous; every scenario replays 1 validation pairs",
                "the service levels are those of the accepted scorecard, proposed, so no held-out episode is read; the "
                "continuous deployment of this gate runs 3 loops, 2 after the warm-up",
                "python scripts/run_demo.py --operation test launched 8 visits, every scenario of the list exactly once "
                "and in list order: " + ", ".join(NAMES),
                "every scenario functions: 8 of 8 passed the checks launch, streams, reconciled, recount, kpi, in that "
                "order, and the runner ended with status 0. No check is reported as not built: since Sprint 4.4 the check "
                "kpi compares the counts that the KPI stream holds of a visit with its scorecard",
                "84 of 84 released blocks of the scenarios with a receiver decoded to their original bytes",
                "concurrent mps (producer and sensor), native on host_reference",
                "time_slicing time_slicing, native on host_reference",
                "reference_runtime mps (producer and sensor), reference on torch",
                "the deployment offers the schedule of the accepted Sprint 4.1 run, 12 releases",
                "For 8 scenarios the scorecard of the visit names the counts that the accepted scorecard names for the "
                "launch of the same arm",
                "python scripts/run_demo.py --loops 3, which names no operation and so runs continuous, launched 24 "
                "visits: every scenario in list order in each of 3 loops, and after the last scenario the first again, "
                "2 wrap(s). Loop 0 warms the host and is labeled so; 2 loop(s) follow it, the graded loops 1, 2",
                "24 of 24 visits were reduced by the scorecard, counted again by the second reduction and reconcile "
                "every declared opportunity once; none was interrupted, none failed",
                "23 transitions between 24 visits were measured on the host clock",
                "against a bound of 30 s (proposed): 0 beyond it",
                "the 2 graded loops hold 16 visits and span",
                "They keep every raw record",
                "An operation is a row of rules of one loop",
                "the launch specification of each of 8 scenarios in the pass is the specification of each of its 24 "
                "visits of the continuous deployment",
                "the deployment in the operation test was replayed without hardware: 8 visits were counted again",
                "the deployment in the operation continuous was replayed without hardware: 24 visits were counted again",
                "the three gates read the scorecard of the concurrent visit of each of 2 graded loops, never of a pool, "
                "beside its controls dsp_only, capture_only, ai_only in the same loop. The service levels are proposed: "
                "no gate is graded, and the counts are recorded",
                "The entries are 2 validation realizations: no held-out episode was read",
                "S4.3 faults consumer_exit: in each of 4 visits the sensor was ended while the receiver ran",
                "S4.3 faults consumer_restart: in each of 4 visits",
                "its live file keeps the 1 to 1 decisions it had published",
                "advisor_demo.json holds both deployments with their visits"):
            self.assertIn(text, lines, text)
        self.assertEqual(lines.count("NOTE  S4.3 continuous not attached by this gate: the page of a deployment is built "
                                     "since Sprint 4.5, and the gate of that sprint attaches it from a second machine"), 1)
        self.assertIn("is graded by the gate of Sprint 4.4, on the KPI stream of a deployment, and not by this one", lines)
        # ---- The pass came first, and the loops ran only behind it.
        once, loop = out / "test", out / "continuous"
        first, second = (json.loads((where / "deployment.json").read_text()) for where in (once, loop))
        self.assertLess(json.loads((once / "manifest.json").read_text())["t_end_ns"], second["t_start_ns"])
        self.assertEqual((first["operation"], second["operation"], first["loops"], second["loops"],
                          first["graded_loops"], second["graded_loops"]), ("test", "continuous", 1, 3, [], [1, 2, 3]))
        self.assertTrue(first["prepared"]["rehearsal"] and first["prepared"]["live_decisions"])
        self.assertEqual(first["prepared"]["model"]["entry"], "cusense_cnn")
        self.assertIn("PASS  S4.3 prepare schedule plans: two plans of version 4", (once / "prepare.txt").read_text())
        self.assertIn("NOTE  S4.3 prepare control rehearsal: no Sprint 3.6 run and no engine", (once / "prepare.txt").read_text())
        # ---- A visit: one directory, the specification of its launch, its record, its rows, its scorecard.
        # (The double of the receiver keeps a cache beside the directory of a launch: a hidden directory.)
        self.assertEqual(sorted(path.name for path in (once / "loops/0000").iterdir() if not path.name.startswith(".")),
                         sorted(NAMES))
        self.assertEqual(sorted(path.name for path in (loop / "loops").iterdir()), ["0000", "0001", "0002"])
        for where in (once / "loops/0000/concurrent", loop / "loops/0002/concurrent"):
            spec = json.loads((where / "spec.json").read_text())
            self.assertEqual((spec["schema"], json.loads((where / "launch.json").read_text())["schema"],
                              json.loads((where / "rows.json").read_text())["schema"],
                              json.loads((where / "scorecard.json").read_text())["schema"],
                              json.loads((where / "recount.json").read_text())["schema"],
                              json.loads((where / "visit.json").read_text())["schema"]),
                             ("m1-arm/v1", "m1-launch/v1", "demo-rows/v1", "demo-scorecard-arm/v1", "demo-recount/v1",
                              "demo-visit/v1"))
            # A deployment adds one thing to the specification of the accepted gate: the live file of the sensor.
            sensor = [process for process in spec["consumers"] if process["kind"] == "sense_host"][0]["command"]
            self.assertEqual(sensor[-2:], ["--live", str(where / "live/sensor.jsonl")])
            self.assertEqual((spec["producer"]["env"], len((where / "live/sensor.jsonl").read_text().splitlines())), ({}, 4))
        visit = json.loads((loop / "loops/0001/concurrent/visit.json").read_text())
        self.assertEqual((visit["verdict"], visit["warmup"], visit["graded_loop"], visit["not_built"], visit["role"],
                          visit["run_id"], visit["gates"]["verdict"], len(visit["episodes"])),
                         ("functions", False, True, [], "graded", "continuous", "not_graded", 2))
        self.assertEqual([(check["check"], check["state"]) for check in visit["checks"]],
                         [("launch", "passed"), ("streams", "passed"), ("reconciled", "passed"), ("recount", "passed"),
                          ("kpi", "passed")])
        # The check kpi of a visit read the record that the aggregator of the deployment wrote of it (Sprint 4.4).
        self.assertRegex(visit["checks"][-1]["detail"],
                         r"the KPI stream holds the \d+ integer counts of the scorecard of this visit and agrees on every "
                         r"one, in record \d+ of kpi\.jsonl, written by the aggregator while the deployment runs")
        for where in (once, loop):
            self.assertTrue((where / "kpi.jsonl").is_file() and (where / "kpi.log").is_file(), where)
        # The known answer of the model of the double: 1,706.021 us from the first contributing sample.
        self.assertAlmostEqual(visit["figures"]["sensing"]["cusense_like"]["latency_us"]["p50"], 1706.021, places=3)
        self.assertEqual((visit["counts"]["radio.releases.offered"], visit["counts"]["sensing.cusense_like.windows.timely"],
                          visit["transition"]["wrap"], visit["transition"]["basis"]), (12, 4, False, "process"))
        # On the clock of the double a visit starts 20 s after the one before it, and a schedule spans 17 ms.
        wrap = json.loads((loop / "loops/0001/dsp_only/visit.json").read_text())["transition"]
        self.assertEqual((wrap["wrap"], wrap["from"], wrap["basis"], wrap["ms"], wrap["within"]),
                         (True, "0000/consumer_restart", "release", 19983.0, True))
        # ---- The record of the card: both deployments, the pooled scorecards of the graded loops, and what is open.
        record = json.loads((out / "advisor_demo.json").read_text())
        self.assertEqual((record["schema"], record["graded"], record["rehearsal"], record["closes_ticket"],
                          record["default_operation"], record["levels_status"]),
                         ("advisor-demo/v1", False, True, False, "continuous", "proposed"))
        self.assertEqual(set(record["deployments"]), {"test", "continuous"})
        self.assertEqual((record["deployments"]["continuous"]["loops"]["wraps"],
                          record["deployments"]["continuous"]["loops"]["graded"],
                          record["deployments"]["test"]["loops"]["wraps"]), (2, [1, 2], 0))
        pooled = record["graded_loops"]["pooled_by_scenario"]
        self.assertEqual((sorted(pooled), pooled["concurrent"]["pooled"], pooled["concurrent"]["runs"],
                          pooled["concurrent"]["radio"]["jobs"]["offered"], pooled["ai_only"]["acquisition"]),
                         (sorted(NAMES), 2, ["0001/concurrent", "0002/concurrent"], 24, "standalone_replay"))
        self.assertEqual(len(record["open"]), 3)
        self.assertEqual((record["known_answers"]["compared"], record["known_answers"]["differences"]), (NAMES, []))
        self.assertEqual(json.loads((out / "manifest.json").read_text())["deployments"],
                         {"test": "test", "continuous": "continuous"})
        # ---- The terminal report replays the finished deployment without hardware, at both depths.
        show = DRIVER.show_demo
        for depth, said in (("counts", "Replay (counts), without hardware: 24 visit(s) counted again from their raw files"),
                            ("scorecard", "Replay (scorecard), without hardware: 24 visit(s) reduced again, each to the "
                                          "scorecard it archived")):
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                status = show.main([str(loop), "--verify", depth])
            self.assertEqual(status, 0, text.getvalue()[-2000:])
            self.assertIn(said + ", 0 kept by their scorecard alone after the declared retention, 0 problem(s)", text.getvalue())
        self.assertEqual((loop / "report.txt").read_text().splitlines()[0],
                         "Deployment continuous: operation continuous, 8 scenario(s) per loop (" + ", ".join(NAMES)
                         + f"), list {second['scenarios_sha256'][:16]} (proposed), service levels proposed, a rehearsal on "
                         "doubles")
        # ---- The readers of the gate runner, scripts/accept_s4_3.sh, on this deployment: the record with the standard
        # library alone, and a third reader with grep and wc on the raw files of one concurrent visit of a graded loop.
        gate = (ROOT / "scripts/accept_s4_3.sh").read_text(encoding="ascii")
        first = gate.index("record=$(\"$python\" -c '") + len("record=$(\"$python\" -c '")
        reader = gate[first:gate.index("' \"$out\" 2>", first)]
        copy_of = self.scratch / "record"
        copy_of.mkdir()
        done = subprocess.run([sys.executable, "-c", reader, str(out)], capture_output=True, text=True, timeout=120)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("the record is graded, is that of a rehearsal", done.stderr)
        (copy_of / "advisor_demo.json").write_text(json.dumps(dict(record, rehearsal=False)))
        done = subprocess.run([sys.executable, "-c", reader, str(copy_of)], capture_output=True, text=True, timeout=120)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        # (A transition into or out of the standalone replay is measured between processes: its length is not asserted.)
        for said in ("advisor_demo.json holds the pass and the loops of one runner: 8 of 8 scenarios function in the "
                     "operation test; the operation continuous ran 24 visits in 3 loops with 2 wraps, 16 of them in the 2 "
                     "graded loops, none failed and none interrupted; transitions ",
                     " s at most and 20.0 s at most across a wrap against 30 s (proposed), 0 beyond it; concurrent visits "
                     "of the graded loops, pooled for this line only, proposed levels: 24 of 24 jobs within their release "
                     "plus 500 us, 24 of 24 blocks decoded to their original bytes, timely presence ",
                     " by window, first contributing sample to decision, median / 99th percentile in us: 1706.0 / 1706.0 "
                     "over 8 windows against 5000 us; the three gates of 2 graded visits are not_graded; the check kpi "
                     "passed in every visit; \"graded\": false, \"closes_ticket\": false"):
            self.assertIn(said, done.stdout)
        first = gate.index("    if [[ -n \"$visit\" && -f \"$visit/visit.json\" ]]; then\n")
        third = gate[gate.index("\n", first) + 1:gate.index("        if [[ -n \"$shown\" ]] && (( ${releases:-0} > 0 )); then")]
        (self.scratch / "third").mkdir()
        done = subprocess.run(["bash", "-c", third + 'printf "%s" "$shown"\n'], capture_output=True, text=True, timeout=120,
                              env=dict(os.environ, python=sys.executable, visit=str(loop / "loops/0001/concurrent"),
                                       run_dir=str(self.scratch / "third")))
        self.assertEqual(done.returncode, 0, done.stderr)
        ahead, matched = visit["counts"]["radio.lead_in.decodes"], visit["counts"]["radio.tb.cuda.bytes_matched"]
        self.assertTrue(ahead > 0 and matched > 0)
        self.assertEqual(done.stdout,
                         f"12 releases in pacing/releases.jsonl, 0 of them skipped, 12 decoded radio records, {ahead} decodes "
                         "of a lead-in in a file of their own, 12 decision lines of which 4 are scored, and "
                         f"{matched} bytes in the decoded blocks; the live file of the sensor holds 4 lines, one per scored "
                         "window", (self.scratch / "third/recovered.log").read_text())
        # ---- Everything the gate runner does behind its driver, run as the gate runs it: its own functions and its
        # own lines, on this deployment. A rehearsal cannot close the gate: the grade and the record are refused,
        # and the third reader, the replay and the listing of the control pass.
        prelude = gate[gate.index('summary="$run_dir/summary.txt"'):gate.index('venv_bin="$PWD/isac/bin"')]
        behind = gate[gate.index('    out="$run_dir/advisor_demo"'):gate.index('else\n    note "SKIP  S4.3 integration driver')]

        def lines_of_the_gate(name):
            where = self.scratch / name
            where.mkdir()
            (where / "advisor_demo").symlink_to(out, target_is_directory=True)
            script = ("set -uo pipefail\n" + prelude + 'control=$1\nlisting "$control" > "$run_dir/control-before.txt"\n'
                      "status=0\ngrade_ok=0\n" + behind + 'echo "failed=$failed grade_ok=$grade_ok"\n')
            done = subprocess.run(["bash", "-c", script, "gate", str(S42_RUN)], capture_output=True, text=True,
                                  timeout=1200, cwd=ROOT, env=dict(os.environ, python=sys.executable, run_dir=str(where)))
            return done, (where / "summary.txt").read_text()

        def tally(text):
            lines = text.splitlines()
            return sum(line.startswith("PASS  S4.3 ") for line in lines), sum(line.startswith("FAIL  ") for line in lines)

        passing = ("PASS  S4.3 a third reader counts one concurrent visit of a graded loop with grep and wc and finds the "
                   "counts that the visit archived: 12 releases in pacing/releases.jsonl",
                   "PASS  S4.3 replay: python scripts/show_demo.py --verify scorecard reproduces the continuous deployment "
                   "without hardware: Replay (scorecard), without hardware: 24 visit(s) reduced again, each to the "
                   "scorecard it archived, 0 kept by their scorecard alone after the declared retention, 0 problem(s) "
                   "(show-demo.txt)",
                   "PASS  S4.3 control unchanged: the ")
        done, said = lines_of_the_gate("gate-rehearsal")
        self.assertEqual(done.stdout.splitlines()[-1], "failed=1 grade_ok=0", done.stderr[-2000:] + said[-3000:])
        for line in passing + (
                "FAIL  S4.3 integration grade: 8 of 8 cases, 20 of 20 checks, judgment pass, hardware gate open, operations "
                "test then continuous, service levels proposed, driver exit status 0 (advisor_demo/grade.json)",
                "FAIL  S4.3 record: advisor_demo.json is missing, graded, that of a rehearsal",
                "the record is graded, is that of a rehearsal, or names no scripted load"):
            self.assertIn(line, said)
        self.assertEqual(tally(said), (CHECKS + 3, 2), said[-3000:])
        # The same lines on the files a hardware run writes: a closed gate, and a record that is no rehearsal.
        (out / "grade.json").write_text(json.dumps(dict(grade, hardware_gate="closed", rehearsal=False)))
        (out / "advisor_demo.json").write_text(json.dumps(dict(record, rehearsal=False)))
        done, said = lines_of_the_gate("gate-hardware")
        self.assertEqual(done.stdout.splitlines()[-1], "failed=0 grade_ok=1", done.stderr[-2000:] + said[-3000:])
        for line in passing + (
                "PASS  S4.3 integration grade: 8 of 8 cases, 20 of 20 checks, judgment pass, hardware gate closed, "
                "operations test then continuous, service levels proposed (advisor_demo/grade.json)",
                "PASS  S4.3 record, written and not graded: advisor_demo.json holds the pass and the loops of one runner: "
                "8 of 8 scenarios function in the operation test"):
            self.assertIn(line, said)
        self.assertEqual(tally(said), (CHECKS + 5, 0), said[-3000:])
        # A decoded block that changed after the deployment: the replay names the visit, and its status is not zero.
        block = sorted((loop / "loops/0002/dsp_only/native/radio").glob("*.bin"))[0]
        block.write_bytes(b"other bytes")
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            status = show.main([str(loop), "--verify", "counts", "--visit", "0002/dsp_only"])
        self.assertEqual(status, 1)
        self.assertIn("0002/dsp_only: radio.tb.cuda.", text.getvalue())

    def test_each_injected_fault_fails_the_check_that_names_it_and_a_failed_pass_is_not_looped(self):
        for fault, check, said, beside in (
                ("concurrent:no-client", "launch", "the launch carries the label refused and the entry names mps",
                 ["test labels"]),
                ("dsp_only:receiver-exit", "launch", "the producer process ended with status 3", []),
                ("concurrent:no-decisions", "streams", "an output does not verify", []),
                ("capture_only:extra-release", "streams", "an output does not verify", []),
                ("dsp_only:other-bytes", "reconciled", "1 block(s) of the cuda processor passed their CRC with other "
                                                       "bytes than the original", ["test decodes"])):
            with self.subTest(fault=fault):
                run = self.drive(fault.replace(":", "-"), fault)
                scenario = fault.split(":")[0]
                self.assertEqual(run["status"], 1, fault)
                self.assertEqual(run["failed"], ["test verdicts"] + beside + AFTER_TEST, fault)
                self.assertEqual((run["grade"]["judgment"], run["grade"]["exit_statuses"]), ("fail", {"test": 1}))
                # The pass did not stop at the scenario that fails: all eight were launched, and seven function.
                manifest = json.loads((run["out"] / "test/manifest.json").read_text())
                rows = {row["scenario"]: row for row in manifest["scenarios"]}
                self.assertEqual((manifest["visits"]["launched"], manifest["visits"]["fails"], rows[scenario]["verdict"],
                                  rows[scenario]["first_failed"]), (8, 1 if scenario != "capture_only" else 2, "fails", check),
                                 fault)
                self.assertIn(said, rows[scenario]["detail"], fault)
                lines = (run["out"] / "grade.txt").read_text()
                self.assertIn(f"first {scenario} at {check}", lines)
                # A list of which one scenario does not function is not looped.
                self.assertFalse((run["out"] / "continuous").exists(), fault)
                self.assertIn("the pass in the operation test did not show every scenario to function: the continuous "
                              "deployment is not started", lines)
        # The scenario that replays the records of capture_only fails with it, and says why.
        manifest = json.loads((self.scratch / "capture_only-extra-release/test/manifest.json").read_text())
        rows = {row["scenario"]: row for row in manifest["scenarios"]}
        self.assertEqual((rows["ai_only"]["first_failed"], rows["concurrent"]["verdict"]), ("launch", "functions"))
        self.assertIn("the scenario capture_only kept no records of the O3 ring in this loop: nothing is replayed",
                      rows["ai_only"]["detail"])

    def test_a_second_reduction_that_counts_otherwise_fails_the_recount_of_every_visit(self):
        other = self.scratch / "recount_other.py"
        source = (ROOT / "src/ocudu_cuda_isac/evaluation/recount.py").read_text(encoding="ascii")
        marker = '    return {"schema": SCHEMA, "label": request.get("label"), "counts": {name: int(counts[name]) for name in sorted(counts)}}'
        self.assertIn(marker, source)
        other.write_text(source.replace(marker, '    counts[sorted(counts)[0]] += 1\n' + marker))
        run = self.drive("recount", recount=other)
        self.assertEqual((run["status"], run["failed"]), (1, ["test verdicts"] + AFTER_TEST))
        manifest = json.loads((run["out"] / "test/manifest.json").read_text())
        self.assertEqual({row["first_failed"] for row in manifest["scenarios"]}, {"recount"})
        self.assertRegex(manifest["scenarios"][0]["detail"], r"^\S+: \d+ against \d+$")

    def test_a_transition_beyond_a_proposed_bound_is_recorded_and_fails_nothing(self):
        run = self.drive("late", "ai_only:late-start")
        self.assertEqual((run["status"], run["failed"]), (0, []), run["said"][-3000:])
        lines = (run["out"] / "grade.txt").read_text()
        # In each of the three visits of ai_only the clock starts 60 s late: the transition to it passes 30 s.
        self.assertIn("against a bound of 30 s (proposed): 3 beyond it, which a proposed bound records and does not fail",
                      lines)
        manifest = json.loads((run["out"] / "continuous/manifest.json").read_text())
        self.assertEqual((manifest["transitions"]["beyond_the_bound"], manifest["transitions"]["status"],
                          manifest["exit_status"]), (3, "proposed", 0))
        late = [item for item in manifest["transitions"]["list"] if not item["within"]]
        self.assertEqual({item["to"].split("/")[1] for item in late}, {"ai_only"})

    def test_the_runner_alone_runs_a_part_of_the_list_and_refuses_what_cannot_start(self):
        # A part of the list, in list order, in the operation test.
        status, out, said, errors = self.deploy("part", ["--operation", "test", "--scenario", "concurrent", "--scenario",
                                                         "dsp_only", "--live", "off"])
        self.assertEqual(status, 0, said[-2000:] + errors)
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual((manifest["visited"], manifest["visits"]["functions"], manifest["operation"]),
                         (["dsp_only", "concurrent"], 2, "test"))
        # Without the live file the specification of a launch is the one of the accepted gate, and nothing else.
        spec = json.loads((out / "loops/0000/concurrent/spec.json").read_text())
        self.assertNotIn("--live", [word for process in spec["consumers"] for word in process["command"]])
        self.assertFalse((out / "loops/0000/concurrent/live").exists())
        self.assertFalse(json.loads((out / "deployment.json").read_text())["prepared"]["live_decisions"])
        self.assertIn("run_demo: deployment part: operation test, 2 scenario(s) per loop (dsp_only, concurrent), one pass", said)
        # ---- A signal at the terminal, through the handler of the runner. The first one lets the visit in flight
        # end with its reduction and starts no other one. A second one interrupts the visit: it is in no count.
        before = signal.getsignal(signal.SIGINT)
        part = ["--loops", "2", "--scenario", "dsp_only", "--scenario", "concurrent"]
        status, out, said, errors = self.deploy("stopped", part, fault="dsp_only:signal")
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual((status, manifest["ended"], manifest["stop_reason"], manifest["visits"]["launched"],
                          manifest["visits"]["functions"], manifest["visits"]["interrupted"], manifest["exit_status"]),
                         (0, "stop", "signal SIGINT", 1, 1, 0, 0), said[-2000:] + errors)
        self.assertIn("run_demo: SIGINT: the visit in flight ends and no other one starts. A second signal interrupts it.",
                      said)
        self.assertEqual(json.loads((out / "loops/0000/dsp_only/visit.json").read_text())["verdict"], "functions")
        self.assertFalse((out / "loops/0000/concurrent").exists())
        status, out, said, errors = self.deploy("interrupted", part, fault="dsp_only:signal-twice")
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual((status, manifest["ended"], manifest["visits"]["launched"], manifest["visits"]["counted"],
                          manifest["visits"]["interrupted"], manifest["exit_status"]), (1, "interrupt", 1, 0, 1, 1),
                         said[-2000:] + errors)
        visit = json.loads((out / "loops/0000/dsp_only/visit.json").read_text())
        self.assertEqual((visit["state"], visit["verdict"], visit["counts"]), ("interrupted", None, None))
        self.assertIn("interrupted: SIGINT, a second time", visit["problem"])
        self.assertIn("0000/dsp_only  1 of 2  interrupted: it is in no count", said)
        # The handlers were those of the runner for the time of a deployment, and the ones before it are back.
        self.assertIs(signal.getsignal(signal.SIGINT), before)
        # ---- What cannot start is refused before a directory exists.
        for arguments, message in (
                (["--operation", "test", "--loops", "2"], "the operation test runs every scenario exactly once: it takes "
                                                          "no --loops and no --duration"),
                (["--scenario", "ai_only"], "the scenario ai_only replays the records that capture_only keeps in the same "
                                            "loop: select both"),
                (["--scenario", "walk"], "unknown scenario 'walk'"),
                (["--loops", "0"], "--loops is an integer of at least 1")):
            status, out, said, errors = self.deploy("refused", arguments)
            self.assertEqual((status, out.exists()), (2, False), arguments)
            self.assertIn(message, errors)
        held = copy.deepcopy(self.profile)
        for entry in held["scenarios"]["list"]:
            entry["episodes"]["group"] = "held_out"
        status, out, said, errors = self.deploy("refused", ["--operation", "test"], profile=held)
        self.assertEqual((status, out.exists()), (2, False))
        self.assertIn("replays held-out episodes, and the service levels are proposed: no held-out realization is read",
                      errors)
        later = copy.deepcopy(self.profile)
        later["scenarios"]["list"][3]["axes"]["sensor_release"] = "after_radio"
        status, out, said, errors = self.deploy("refused", ["--operation", "test"], profile=later)
        self.assertEqual((status, out.exists()), (2, False))
        self.assertIn("names the release after_radio, which needs the calibrated remaining service time of Sprint 4.6",
                      errors)
        twice = copy.deepcopy(self.profile)
        twice["scenarios"]["list"].append(dict(copy.deepcopy(twice["scenarios"]["list"][0]), name="tap_off"))
        status, out, said, errors = self.deploy("refused", ["--operation", "test"], profile=twice)
        self.assertEqual((status, out.exists()), (2, False))
        self.assertIn("the scenarios dsp_only and tap_off have equal arm, axes and episodes", errors)

    def test_setup_errors_leave_no_evidence(self):
        def refused(message, **options):
            run = self.drive("refused", **options)
            self.assertEqual(run["status"], 2)
            self.assertIn(message, run["errors"])
            self.assertFalse(run["out"].exists())

        few = copy.deepcopy(self.settings)
        few["continuous"]["loops"] = 1
        refused("the continuous deployment has no loop after its warm-up", settings=few)
        other = copy.deepcopy(self.settings)
        other["expect"]["min_duration_s"] = 60
        refused("and expect: min_loops_after_warmup, min_wraps", settings=other)
        refused("holds no grade of the Sprint 4.2 driver", s42_run=self.scratch)
        refused("--loops names the warm-up loop and one loop after it at least", extra=("--loops", "1"))
        (self.scratch / "refused").mkdir()
        run = self.drive("refused")
        self.assertEqual(run["status"], 2)
        self.assertIn("Evidence is never overwritten", run["errors"])
        # A control that is not graded pass, and loops that give too few wraps: graded, and nothing is deployed.
        failed = STAGE.double.copy_run(S42_RUN, self.scratch / "failed-s42")
        grade = json.loads((failed / "grade.json").read_text())
        (failed / "grade.json").write_text(json.dumps(dict(grade, judgment="fail")))
        run = self.drive("failed", s42_run=failed)
        self.assertEqual((run["status"], run["failed"]), (1, ["control run"] + [f"{case} control" for case in CASES[1:]]))
        self.assertFalse((run["out"] / "test").exists())
        run = self.drive("short", extra=("--loops", "2"))
        self.assertEqual((run["status"], run["failed"][0]), (1, "control profile"))
        self.assertIn("2 loops give 1 loop(s) after the warm-up and 1 wrap(s): the gate needs 2 and 2",
                      (run["out"] / "grade.txt").read_text())


if __name__ == "__main__":
    unittest.main()
