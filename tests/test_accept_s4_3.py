"""Check the Sprint 4.3 gate runner where it decides before anything is deployed. No compiler, NumPy or GPU is needed."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/accept_s4_3.sh"
NAMES = ["dsp_only", "capture_only", "ai_only", "concurrent", "reference_runtime", "time_slicing", "consumer_exit",
         "consumer_restart"]


def snippet(text, opening, closing):
    """The Python that the gate passes to its interpreter between two marks of the script."""
    first = text.index(opening) + len(opening)
    return text[first:text.index(closing, first)]


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "value": numerator / denominator if denominator else None,
            "undefined": None if denominator else "no eligible case"}


def record(loops=4):
    """A record of the shape the driver writes: a pass of eight scenarios and four loops of them."""
    gates = {"verdict": "not_graded", "graded": False, "gates": []}

    def visit(loop, name):
        graded = 1 <= loop <= 3
        return {"visit": f"{loop:04d}/{name}", "loop": loop, "scenario": name, "state": "ended", "verdict": "functions",
                "role": "graded" if name == "concurrent" else "control", "graded_loop": graded, "not_built": [],
                "gates": dict(gates) if name == "concurrent" else None}

    def deployment(operation, count):
        visits = [visit(loop, name) for loop in range(count) for name in NAMES]
        return {"operation": operation, "exit_status": 0, "visits": visits, "not_built": {},
                "scenarios": [{"scenario": name, "verdict": "functions"} for name in NAMES],
                "loops": {"complete": count, "wraps": count - 1, "graded": [loop for loop in range(1, count)][:3]},
                "transitions": {"largest_ms": 14200.0, "largest_wrap_ms": 13900.0, "bound_ms": 30000, "status": "proposed",
                                "beyond_the_bound": 0}}

    card = {"radio": {"allowance_us": 500, "jobs": {"within_allowance": ratio(2880, 2880)},
                      "backends": {"cuda": {"scheduled": 2880, "outcomes": {"decoded": 2880}}}},
            "sensing": {"cusense_like": {
                "presence": {"windows": {"target_present": {"timely_presence": ratio(480, 480)},
                                         "target_absent": {"false_alert": ratio(18, 480)}}},
                "latency": {"first_sample_to_decision": {"count": 960, "p50_us": 1760.5, "p99_us": 1879.0}},
                "deadline": {"us": 5000.0}}}}
    return {"schema": "advisor-demo/v1", "graded": False, "rehearsal": False, "closes_ticket": False,
            "open": ["the page"], "load": {"scripted": True}, "levels_status": "proposed",
            "scenarios": {"list": [{"name": name} for name in NAMES]},
            "deployments": {"test": deployment("test", 1), "continuous": deployment("continuous", loops)},
            "graded_loops": {"pooled_by_scenario": {"concurrent": card}}}


class AcceptS43Tests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "checkout"
        (self.root / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPT, self.root / "scripts/accept_s4_3.sh")

    def run_gate(self, *arguments):
        return subprocess.run(["bash", str(self.root / "scripts/accept_s4_3.sh"), *arguments], capture_output=True,
                              text=True, timeout=120)

    def interpreter(self):
        """An interpreter that fails every command: no test runs, no build verifies and no driver writes a grade."""
        (self.root / "isac/bin").mkdir(parents=True)
        (self.root / "isac/bin/python").write_text("#!/bin/sh\nexit 1\n")
        (self.root / "isac/bin/python").chmod(0o755)

    def control(self, name, verdict="Sprint 4.2: ACCEPTED on this DGX Spark. The launches of the accepted Sprint 4.1\n",
                record=True):
        where = self.root / "results/runs" / name
        (where / "demo_scorecard").mkdir(parents=True)
        (where / "summary.txt").write_text("PASS  committed tree\n" + verdict)
        (where / "demo_scorecard/grade.json").write_text("{}\n")
        (where / "demo_scorecard/manifest.json").write_text("{}\n")
        if record:
            (where / "demo_scorecard/demo_scorecard.json").write_text("{}\n")
        return where

    def test_usage(self):
        done = self.run_gate("--help")
        self.assertEqual(done.returncode, 0)
        for word in ("--run-dir", "--s42-run", "--loops", "--core-build", "make accept-s4.2", "make adapter-build-o3",
                     "make core-build", "nvidia-cuda-mps-control", "the warm-up loop included"):
            self.assertIn(word, done.stdout)
        for arguments in (("--unknown",), ("--run-dir",), ("--s42-run",), ("--loops",), ("--loops", "four"),
                          ("--s41-run", "x")):
            done = self.run_gate(*arguments)
            self.assertEqual(done.returncode, 2, arguments)
            self.assertIn("Usage:", done.stderr)

    def test_without_the_environment_nothing_runs_and_evidence_is_never_overwritten(self):
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 2)
        self.assertIn("Run 'make env' first", done.stderr)
        self.assertFalse((self.root / "run").exists())
        self.interpreter()
        (self.root / "run").mkdir()
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 2)
        self.assertIn("Evidence is never overwritten", done.stderr)

    def test_a_host_without_builds_and_without_a_control_is_not_accepted_and_nothing_is_deployed(self):
        self.interpreter()
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 1)
        said = (self.root / "run/summary.txt").read_text()
        for line in ("FAIL  S4.3 unit gate, run directly: python tests/unit/test_advisor_demo.py",
                     "FAIL  S4.3 driver on stand-in controls, run directly: python tests/unit/test_advisor_demo_driver.py",
                     "FAIL  S4.3 adapter: build/ocudu-adapter-o3 does not verify against its receipt and the tree. Build it "
                     "as Sprint 4.1 did: make adapter-build-o3",
                     "does not verify against its receipt and the tree. Build it as Sprint 3.6 did: make core-build",
                     "FAIL  S4.3 control: no Sprint 4.2 verdict ACCEPTED on this DGX Spark with its scorecard in "
                     "results/runs/s42-*",
                     "Run 'make accept-s4.2' on this host first, or name its run with --s42-run.",
                     "SKIP  S4.3 integration driver, record, third reader and replay: no adapter, no core, no MPS or no "
                     "control"):
            self.assertIn(line, said)
        self.assertTrue(said.rstrip().endswith("Sprint 4.3: NOT ACCEPTED on this host"))
        self.assertNotIn("Sprint 4.3: ACCEPTED", said)
        self.assertFalse((self.root / "run/advisor_demo").exists())

    def test_the_control_is_the_newest_run_that_sprint_4_2_accepted(self):
        self.interpreter()
        # Four runs: one accepted, a newer one that failed, a newer one without its scorecard, and one that only
        # names the verdict in a line that is not the verdict.
        self.control("s42-spark-20261129T223630Z")
        self.control("s42-spark-20261130T000000Z", "FAIL  S4.2 reduce launches\nSprint 4.2: NOT ACCEPTED on this host\n")
        self.control("s42-spark-20261130T010000Z", record=False)
        self.control("s42-spark-20261130T020000Z", "NOTE  the run before this one said Sprint 4.2: ACCEPTED on this DGX Spark\n")
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 1)
        said = (self.root / "run/summary.txt").read_text()
        self.assertIn("PASS  S4.3 control: the Sprint 4.2 run s42-spark-20261129T223630Z is ACCEPTED on this DGX Spark and "
                      "holds its scorecard and its manifest (demo_scorecard/demo_scorecard.json, 3 files under "
                      "demo_scorecard)", said)
        # The builds of this checkout do not verify with an interpreter that fails: nothing is deployed.
        self.assertIn("SKIP  S4.3 integration driver, record, third reader and replay", said)
        self.assertFalse((self.root / "run/advisor_demo").exists())
        # A run that is named is the control or nothing is: a run that failed is refused by name.
        done = self.run_gate("--run-dir", str(self.root / "named"), "--s42-run",
                             str(self.root / "results/runs/s42-spark-20261130T000000Z"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S4.3 control: no Sprint 4.2 verdict ACCEPTED on this DGX Spark with its scorecard in "
                      + str(self.root / "results/runs/s42-spark-20261130T000000Z"),
                      (self.root / "named/summary.txt").read_text())

    def test_the_gate_runs_what_the_plan_names(self):
        text = SCRIPT.read_text(encoding="ascii")
        for needed in ("tests/unit/test_advisor_demo.py -v", "tests/unit/test_advisor_demo_driver.py -v",
                       "tests/integration/advisor_demo.py --config configs/integration/advisor_demo.json --s42-run",
                       "--output-dir \"$run_dir/advisor_demo\"", "${loops:+--loops \"$loops\"}", "advisor_demo.json",
                       "scripts/show_demo.py \"$out/continuous\" --verify scorecard", "pacing/releases.jsonl",
                       "radio/radio.jsonl", "sensor/decisions.jsonl", "live/sensor.jsonl",
                       "scripts/native_adapter.py verify --o3", "scripts/native_core.py verify --build-dir",
                       "scripts/check_pins.py --worktrees", "accepted \"$candidate\" '4\\.2'"):
            self.assertIn(needed, text)
        # This sprint changes no native source: the gate verifies the builds and builds nothing.
        for refused in ("native_adapter.py build", "native_core.py build", "native_ocudu.py", "make_episodes",
                        "--rehearsal", "mps start"):
            self.assertNotIn(refused, text)
        # A rehearsal cannot close the gate, and neither can a pass without the loops behind it.
        self.assertIn('grade["hardware_gate"] == "closed" and grade["rehearsal"] is False', text)
        self.assertIn('grade["operations"] == ["test", "continuous"] and grade["exit_statuses"] == {"test": 0, '
                      '"continuous": 0}', text)
        self.assertIn('record["graded"] is not False or record["rehearsal"] is not False', text)
        self.assertIn("if (( failed || ! grade_ok )); then", text)
        config = json.loads((ROOT / "configs/integration/advisor_demo.json").read_text(encoding="ascii"))
        self.assertEqual((config["schema"], config["selector"], config["continuous"], config["expect"]),
                         ("integration-config/advisor_demo/v1", "advisor_demo", {"loops": 4},
                          {"min_loops_after_warmup": 3, "min_wraps": 2}))
        self.assertEqual(sorted(config["known_answers"]), sorted(NAMES))
        # The verdict says what is accepted and what is not, and names what follows.
        self.assertIn("What is accepted is the build of the ticket, on validation entries", text)
        self.assertIn("and then the graded showing on the held-out episodes, which closes S4.3.\"", text)
        # The third reader counts lines that the native tool writes without a space after the colon, and lines
        # that a Python writer puts one in.
        for pattern in ("""grep -cE '"schema": ?"pace-release/v1"'""", """grep -cE '"outcome": ?"skipped"'""",
                        """grep -cE '"outcome": ?"decoded"'""", """grep -cE '"schema": ?"pace-lead-in/v1"'""",
                        """grep -cE '"status": ?"ok"'"""):
            self.assertIn(pattern, text)

    def test_the_record_is_read_with_its_counts_and_a_record_that_was_not_written_is_named(self):
        # What the gate runs on the record of the driver, taken from the script and run as the gate runs it.
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "record=$(\"$python\" -c '", "' \"$out\" 2>")
        self.assertNotIn("'", code)

        def read(made):
            where = Path(tempfile.mkdtemp(dir=self.root))
            if made is not None:
                (where / "advisor_demo.json").write_text(json.dumps(made), encoding="ascii")
            return subprocess.run([sys.executable, "-c", code, str(where)], capture_output=True, text=True, timeout=60)

        done = read(record())
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(done.stdout.strip(),
                         "advisor_demo.json holds the pass and the loops of one runner: 8 of 8 scenarios function in the "
                         "operation test; the operation continuous ran 32 visits in 4 loops with 3 wraps, 24 of them in "
                         "the 3 graded loops, none failed and none interrupted; transitions 14.2 s at most and 13.9 s at "
                         "most across a wrap against 30 s (proposed), 0 beyond it; concurrent visits of the graded loops, "
                         "pooled for this line only, proposed levels: 2880 of 2880 jobs within their release plus 500 us, "
                         "2880 of 2880 blocks decoded to their original bytes, timely presence 480 of 480 and false "
                         "alerts 18 of 480 by window, first contributing sample to decision, median / 99th percentile in "
                         "us: 1760.5 / 1879.0 over 960 windows against 5000 us; the three gates of 3 graded visits are "
                         "not_graded; the check kpi passed in every visit; \"graded\": false, \"closes_ticket\": "
                         "false")

        def broken(change, message):
            made = record()
            change(made)
            done = read(made)
            self.assertEqual((done.returncode, done.stdout), (1, ""), message)
            self.assertIn(message, done.stderr)
            self.assertNotIn("Traceback", done.stderr)

        broken(lambda made: made.update(graded=True), "the record is graded, is that of a rehearsal")
        broken(lambda made: made.update(rehearsal=True), "the record is graded, is that of a rehearsal")
        broken(lambda made: made.update(closes_ticket=True), "the record calls the ticket closed")
        broken(lambda made: made["deployments"].pop("continuous"), "the record does not hold the pass and the loops")
        broken(lambda made: made["deployments"]["test"]["scenarios"][2].update(verdict="fails"),
               "the pass did not run every scenario once in list order, or a scenario does not function")
        broken(lambda made: made["deployments"]["test"]["visits"].pop(), "the pass did not run every scenario once")
        broken(lambda made: made["deployments"]["continuous"]["loops"].update(wraps=1),
               "the continuous deployment wrapped less than twice")
        broken(lambda made: made["deployments"]["continuous"]["visits"][9].update(state="interrupted", verdict=None),
               "or a visit failed or was interrupted")
        broken(lambda made: made["deployments"]["continuous"]["visits"][9].update(not_built=["kpi"]),
               "a visit reports a check as not built: every check of a verdict is built since Sprint 4.4")
        broken(lambda made: made["deployments"]["test"].update(not_built={"kpi": "S4.4 kpi_stream"}),
               "a visit reports a check as not built")
        broken(lambda made: made["deployments"]["continuous"]["visits"][11].update(gates=None),
               "a graded loop holds no concurrent visit whose gates were read beside its controls")
        broken(lambda made: made["deployments"]["continuous"]["visits"][11]["gates"].update(verdict="refused"),
               "a graded loop holds no concurrent visit whose gates were read beside its controls")
        broken(lambda made: made["deployments"]["continuous"]["visits"][11]["gates"].update(graded=True, verdict="pass"),
               "a gate was graded under proposed service levels")
        # A driver that failed a case before its last one wrote no record: the gate says so, in one sentence.
        done = read(None)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("advisor_demo.json was not written. The driver writes it in its last case, records", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_the_grade_closes_the_gate_only_with_both_operations_on_the_hardware(self):
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "counts=$(\"$python\" -c '", "' \"$out/grade.json\"")
        self.assertNotIn("'", code)
        grade = {"judgment": "pass", "cases": 8, "cases_passed": 8, "checks": 22, "checks_passed": 22, "checks_failed": 0,
                 "hardware_gate": "closed", "rehearsal": False, "operations": ["test", "continuous"],
                 "exit_statuses": {"test": 0, "continuous": 0}, "levels_status": "proposed"}
        path = self.root / "grade.json"

        def read(**changes):
            path.write_text(json.dumps(dict(grade, **changes)), encoding="ascii")
            return subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=60)

        done = read()
        self.assertEqual((done.returncode, done.stdout.strip()),
                         (0, "8 of 8 cases, 22 of 22 checks, judgment pass, hardware gate closed, operations test then "
                             "continuous, service levels proposed"))
        for changes in ({"hardware_gate": "open: a rehearsal runs no receiver", "rehearsal": True},
                        {"operations": ["test"], "exit_statuses": {"test": 0}},
                        {"exit_statuses": {"test": 0, "continuous": 1}}, {"checks_failed": 1, "judgment": "fail"}):
            self.assertEqual(read(**changes).returncode, 1, changes)

    def test_the_third_reader_compares_its_counts_with_the_visit(self):
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "shown=$(\"$python\" -c '", "' \\\n            \"$visit/visit.json\"")
        self.assertNotIn("'", code)
        counts = {"radio.releases.offered": 960, "radio.releases.skipped": 0, "radio.tb.cuda.decoded": 960,
                  "radio.lead_in.decodes": 6, "sensing.cusense_like.lines": 960, "sensing.cusense_like.windows.scored": 320,
                  "radio.tb.cuda.bytes_matched": 1168320}
        path = self.root / "visit.json"
        path.write_text(json.dumps({"counts": counts}), encoding="ascii")

        def read(*found):
            return subprocess.run([sys.executable, "-c", code, str(path), *map(str, found)], capture_output=True, text=True,
                                  timeout=60)

        done = read(960, 0, 960, 6, 960, 320, 1168320, 320)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(done.stdout.strip(),
                         "960 releases in pacing/releases.jsonl, 0 of them skipped, 960 decoded radio records, 6 decodes "
                         "of a lead-in in a file of their own, 960 decision lines of which 320 are scored, and 1168320 "
                         "bytes in the decoded blocks; the live file of the sensor holds 320 lines, one per scored window")
        # A deployment without the live file has none to count, and the other counts stand.
        done = read(960, 0, 960, 6, 960, 320, 1168320, "")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("live file", done.stdout)
        # A count that differs is named with both values, and nothing is printed that the gate could pass on.
        done = read(960, 0, 959, 6, 960, 320, 1167103, 319)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("radio.tb.cuda.decoded: 959 by grep and wc against 960 in the visit; radio.tb.cuda.bytes_matched: "
                      "1167103 by grep and wc against 1168320 in the visit; the live file holds 319 lines and the sensor "
                      "scored 320 windows", done.stderr)


if __name__ == "__main__":
    unittest.main()
