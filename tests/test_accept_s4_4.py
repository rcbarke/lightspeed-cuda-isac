"""Check the Sprint 4.4 gate runner where it decides before anything is deployed. No compiler, NumPy or GPU is needed."""

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/accept_s4_4.sh"
NAMES = ["dsp_only", "capture_only", "ai_only", "concurrent", "reference_runtime", "time_slicing", "consumer_exit",
         "consumer_restart"]


def snippet(text, opening, closing):
    """The Python that the gate passes to its interpreter between two marks of the script."""
    first = text.index(opening) + len(opening)
    return text[first:text.index(closing, first)]


def records(loops=4):
    """The two records of the shape the driver writes: a pass of eight scenarios and four loops of them."""
    def feed(count):
        return {"records": count, "stale_records": 0, "first_stale": None, "faults": 0, "by_fault": {},
                "largest_age_s": 84.5, "feed_max_age_s": 180, "largest_transition_s": 9.5, "transition_max_s": 30.0,
                "largest_visit_s": 11.5, "visit_max_s": 120, "stale_timeout_s": 5, "ended": "manifest"}

    def stream(key, visits, count):
        return {"directory": key, "stream": f"{key}/kpi.jsonl", "records": count, "exit_status": 0,
                "visits": {"started": visits, "counted": visits, "functions": visits, "fails": 0, "interrupted": 0,
                           "not_reduced": 0}, "feed": feed(count)}

    def entry(deployment, loop, name, live=True):
        side = {"names": 145, "equal": True, "differing": [], "pruned": False}
        return {"deployment": deployment, "visit": f"{loop:04d}/{name}", "scenario": name, "scorecard": 145,
                "live": dict(side) if live else None, "replay": dict(side), "live_equals_replay": True if live else None,
                "equal": True}

    entries = [entry("test", 0, name) for name in NAMES] \
        + [entry("continuous", loop, name) for loop in range(loops) for name in NAMES] \
        + [entry("s43-test", 0, name, live=False) for name in NAMES] \
        + [entry("s43-continuous", loop, name, live=False) for loop in range(4) for name in NAMES]
    samplers = {key: {"records": 500, "of": 512, "first_reason": None} for key in ("gpu", "mps", "cpu", "memory")}
    record = {
        "schema": "kpi-stream/v1", "graded": False, "rehearsal": False, "load": {"scripted": True},
        "streams": {"test": stream("test", 8, 176), "continuous": stream("continuous", 8 * loops, 512)},
        "continuous": {"loops": loops, "wraps": loops - 1, "visits": 8 * loops, "feed": feed(512), "samplers": samplers,
                       "measurements": {"lacking": [], "complete_from_seq": 61, "end_of_warmup_seq": 131,
                                        "records_behind": 450, "wraps_behind": 3}},
        "inventory": {"cost": {"continuous": {"pid": 4242, "cpu_s": 3.25, "wall_s": 256.0, "cpu_share": 0.0127,
                                              "cpus": [0, 1, 2, 10, 11, 12, 13, 14], "cuda_visible_devices": "",
                                              "maps_cuda": False}},
                      "processes": {"continuous": {"pid": 4242, "clients": [5001, 5002], "compute": [5001, 5002],
                                                   "launched": [5001, 5002, 5003]}}}}
    parity = {"schema": "kpi-parity/v1", "rehearsal": False, "equal": True, "visits": len(entries), "entries": entries}
    return record, parity


class AcceptS44Tests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "checkout"
        (self.root / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPT, self.root / "scripts/accept_s4_4.sh")

    def run_gate(self, *arguments):
        return subprocess.run(["bash", str(self.root / "scripts/accept_s4_4.sh"), *arguments], capture_output=True,
                              text=True, timeout=120)

    def interpreter(self):
        """An interpreter that fails every command: no test runs, no build verifies and no driver writes a grade."""
        (self.root / "isac/bin").mkdir(parents=True)
        (self.root / "isac/bin/python").write_text("#!/bin/sh\nexit 1\n")
        (self.root / "isac/bin/python").chmod(0o755)

    def control(self, name, verdict="Sprint 4.3: ACCEPTED on this DGX Spark. The demonstration is deployed by one runner\n",
                deployments=("test", "continuous")):
        where = self.root / "results/runs" / name
        (where / "advisor_demo").mkdir(parents=True)
        (where / "summary.txt").write_text("PASS  committed tree\n" + verdict)
        (where / "advisor_demo/grade.json").write_text("{}\n")
        (where / "advisor_demo/manifest.json").write_text("{}\n")
        for key in deployments:
            (where / "advisor_demo" / key).mkdir()
            (where / "advisor_demo" / key / "manifest.json").write_text("{}\n")
        return where

    def test_usage(self):
        done = self.run_gate("--help")
        self.assertEqual(done.returncode, 0)
        for word in ("--run-dir", "--s43-run", "--loops", "--core-build", "make accept-s4.3", "make adapter-build-o3",
                     "make core-build", "nvidia-cuda-mps-control and nvidia-smi", "the warm-up loop included",
                     "configs/integration/kpi_stream.json"):
            self.assertIn(word, done.stdout)
        for arguments in (("--unknown",), ("--run-dir",), ("--s43-run",), ("--loops",), ("--loops", "four"),
                          ("--s42-run", "x")):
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
        for line in ("FAIL  S4.4 unit gate, run directly: python tests/unit/test_kpi_stream.py",
                     "FAIL  S4.4 driver on stand-in controls, run directly: python tests/unit/test_kpi_stream_driver.py",
                     "FAIL  S4.4 adapter: build/ocudu-adapter-o3 does not verify against its receipt and the tree. Build it "
                     "as Sprint 4.1 did: make adapter-build-o3",
                     "does not verify against its receipt and the tree. Build it as Sprint 3.6 did: make core-build",
                     "FAIL  S4.4 control: no Sprint 4.3 verdict ACCEPTED on this DGX Spark with its two deployments in "
                     "results/runs/s43-*",
                     "Run 'make accept-s4.3' on this host first, or name its run with --s43-run.",
                     "SKIP  S4.4 integration driver, records, third reader and verify: no adapter, no core, no samplers, no "
                     "control or no stream of the accepted deployment"):
            self.assertIn(line, said)
        self.assertTrue(said.rstrip().endswith("Sprint 4.4: NOT ACCEPTED on this host"))
        self.assertNotIn("Sprint 4.4: ACCEPTED", said)
        self.assertFalse((self.root / "run/kpi_stream").exists())

    def test_the_control_is_the_newest_run_that_sprint_4_3_accepted_and_its_stream_is_derived_first(self):
        self.interpreter()
        # Four runs: one accepted, a newer one that failed, a newer one without its loops, and one that only names
        # the verdict in a line that is not the verdict.
        self.control("s43-spark-20261130T020053Z")
        self.control("s43-spark-20261130T030000Z", "FAIL  S4.3 test pass\nSprint 4.3: NOT ACCEPTED on this host\n")
        self.control("s43-spark-20261130T040000Z", deployments=("test",))
        self.control("s43-spark-20261130T050000Z", "NOTE  the run before this one said Sprint 4.3: ACCEPTED on this DGX Spark\n")
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 1)
        said = (self.root / "run/summary.txt").read_text()
        self.assertIn("PASS  S4.4 control: the Sprint 4.3 run s43-spark-20261130T020053Z is ACCEPTED on this DGX Spark and "
                      "holds its two deployments with their manifests (advisor_demo/test, advisor_demo/continuous, 4 "
                      "files under advisor_demo)", said)
        # The stream of the accepted deployment is derived before anything is deployed. With an interpreter that
        # fails it cannot be: the gate says so, and nothing is deployed beside a stream that cannot count.
        self.assertIn("FAIL  S4.4 the accepted deployment, replayed without hardware: the stream of "
                      "advisor_demo/continuous could not be derived", said)
        self.assertIn("SKIP  S4.4 integration driver, records, third reader and verify", said)
        self.assertFalse((self.root / "run/kpi_stream").exists())
        # A run that is named is the control or nothing is: a run that failed is refused by name.
        done = self.run_gate("--run-dir", str(self.root / "named"), "--s43-run",
                             str(self.root / "results/runs/s43-spark-20261130T030000Z"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S4.4 control: no Sprint 4.3 verdict ACCEPTED on this DGX Spark with its two deployments in "
                      + str(self.root / "results/runs/s43-spark-20261130T030000Z"),
                      (self.root / "named/summary.txt").read_text())

    def test_the_gate_runs_what_the_plan_names(self):
        text = SCRIPT.read_text(encoding="ascii")
        for needed in ("tests/unit/test_kpi_stream.py -v", "tests/unit/test_kpi_stream_driver.py -v",
                       "tests/integration/kpi_stream.py --config configs/integration/kpi_stream.json --s43-run",
                       "--output-dir \"$run_dir/kpi_stream\"", "${loops:+--loops \"$loops\"}", "kpi_stream.json",
                       "kpi_parity.json", "-m ocudu_cuda_isac.telemetry --run-dir \"$control/continuous\" --replay",
                       "-m ocudu_cuda_isac.telemetry --run-dir \"$out/continuous\" --verify", "pacing/releases.jsonl",
                       "radio/radio.jsonl", "sensor/decisions.jsonl", "live/sensor.jsonl", "continuous/kpi.jsonl",
                       "scripts/native_adapter.py verify --o3", "scripts/native_core.py verify --build-dir",
                       "scripts/check_pins.py --worktrees", "accepted \"$candidate\" '4\\.3'",
                       "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"):
            self.assertIn(needed, text)
        # This sprint changes no native source: the gate verifies the builds and builds nothing.
        for refused in ("native_adapter.py build", "native_core.py build", "native_ocudu.py", "make_episodes",
                        "--rehearsal", "mps start"):
            self.assertNotIn(refused, text)
        # A rehearsal cannot close the gate, and neither can a pass without the loops behind it.
        self.assertIn('grade["hardware_gate"] == "closed" and grade["rehearsal"] is False', text)
        self.assertIn('grade["operations"] == ["test", "continuous"] and all(status == 0 for status in '
                      'grade["exit_statuses"].values())', text)
        self.assertIn('record["rehearsal"] is not False or parity["rehearsal"] is not False', text)
        self.assertIn("if (( failed || ! grade_ok )); then", text)
        # The driver runs only behind the builds, the samplers, the control and the stream of the accepted deployment.
        self.assertIn('if (( adapter_ok && core_ok && mps_ok && replay_ok )) && [[ -n "$s43_run" ]]; then', text)
        config = json.loads((ROOT / "configs/integration/kpi_stream.json").read_text(encoding="ascii"))
        self.assertEqual((config["schema"], config["selector"], config["continuous"], config["expect"]),
                         ("integration-config/kpi_stream/v1", "kpi_stream", {"loops": 4},
                          {"min_loops_after_warmup": 3, "min_wraps": 2, "cadence_hz": 2}))
        # The verdict says what is graded and what is not, and names what follows.
        self.assertIn("What is graded is that the stream counts what the scorecard counts and that the feed has no fault", text)
        self.assertIn("the stream is derived, no latency and no detection rate is graded from it", text)
        self.assertIn("and then the graded showing on the held-out episodes, which closes S4.3.\"", text)
        # The third reader counts lines that the native tool writes without a space after the colon, and lines
        # that a Python writer puts one in.
        for pattern in ("""grep -cE '"schema": ?"pace-release/v1"'""", """grep -cE '"outcome": ?"skipped"'""",
                        """grep -cE '"outcome": ?"decoded"'""", """grep -cE '"schema": ?"pace-lead-in/v1"'""",
                        """grep -cE '"status": ?"ok"'""", """grep -cE '"state": ?"stale"'""",
                        """grep -cE '"phase": ?"ended"'"""):
            self.assertIn(pattern, text)
        make = (ROOT / "Makefile").read_text(encoding="ascii")
        self.assertIn("accept-s4.4:\n\tbash scripts/accept_s4_4.sh $(if $(S43_RUN),--s43-run $(S43_RUN)) "
                      "$(if $(LOOPS),--loops $(LOOPS))\n", make)

    def test_the_records_are_read_with_their_counts_and_a_fault_of_the_feed_is_named(self):
        # What the gate runs on the records of the driver, taken from the script and run as the gate runs it.
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "record=$(\"$python\" -c '", "' \"$out\" \\\n        2>")
        self.assertNotIn("'", code)

        def read(made, names=("kpi_stream.json", "kpi_parity.json")):
            where = Path(tempfile.mkdtemp(dir=self.root))
            for name, value in zip(("kpi_stream.json", "kpi_parity.json"), made):
                if name in names:
                    (where / name).write_text(json.dumps(value), encoding="ascii")
            return subprocess.run([sys.executable, "-c", code, str(where)], capture_output=True, text=True, timeout=60)

        done = read(records())
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(done.stdout.strip(),
                         "kpi_stream.json and kpi_parity.json hold the feed of the pass and of the loops: 176 and 512 "
                         "records; 32 visits counted in 4 loops with 3 wraps, none failed, none interrupted and none "
                         "twice; 80 entries of three counts, 40 of them of this gate with its live stream, every one "
                         "equal; 0 faults of the feed and 0 stale records; the oldest held value 84.5 s against 180 s, the "
                         "longest transition 9.5 s against 30 s, the longest visit 11.5 s against 120 s; every record from "
                         "record 61 on holds "
                         "a radio and a sensing value, 450 records through 3 wraps; samples of the GPU in 500 of 512 "
                         "records, of the MPS client list in 500 and of the PHY CPU set in 500; the aggregator 4242 used "
                         "3.25 s of CPU in 256.0 s, 1.27 percent of one CPU, on the CPUs 0,1,2,10,11,12,13,14, with no "
                         "visible device")

        def broken(change, message):
            made = copy.deepcopy(records())
            change(*made)
            done = read(made)
            self.assertEqual((done.returncode, done.stdout), (1, ""), message)
            self.assertIn(message, done.stderr)
            self.assertNotIn("Traceback", done.stderr)

        broken(lambda record, parity: record.update(rehearsal=True), "a record is that of a rehearsal")
        broken(lambda record, parity: parity.update(rehearsal=True), "a record is that of a rehearsal")
        broken(lambda record, parity: record["streams"].pop("continuous"),
               "the record does not hold the stream of the pass and the stream of the loops")
        broken(lambda record, parity: record["streams"]["continuous"].update(exit_status=1),
               "a deployment did not end with status 0")
        broken(lambda record, parity: record["streams"]["continuous"]["visits"].update(interrupted=1),
               "or a visit failed, was interrupted or was not counted")
        broken(lambda record, parity: record["streams"]["continuous"]["visits"].update(not_reduced=1),
               "or a visit failed, was interrupted or was not counted")
        # A count that disagrees with the scorecard fails the gate, in the live stream and in a replay.
        broken(lambda record, parity: parity.update(equal=False), "a count of a stream disagrees with a scorecard")
        broken(lambda record, parity: parity["entries"][11].update(equal=False),
               "a count of a stream disagrees with a scorecard")
        broken(lambda record, parity: parity["entries"][11].update(live_equals_replay=False),
               "a count of a stream disagrees with a scorecard")
        broken(lambda record, parity: parity["entries"][11]["live"].update(names=144),
               "a count of a stream disagrees with a scorecard")
        broken(lambda record, parity: parity["entries"].pop(11), "or a visit of this gate has no entry with a live stream")
        broken(lambda record, parity: parity["entries"][70].update(equal=False),
               "a count of a stream disagrees with a scorecard")
        # A fault of the feed fails the gate, as a count does.
        broken(lambda record, parity: record["streams"]["continuous"]["feed"].update(faults=1),
               "the feed counted a fault, holds a stale record")
        broken(lambda record, parity: record["streams"]["continuous"]["feed"].update(stale_records=3),
               "the feed counted a fault, holds a stale record")
        broken(lambda record, parity: record["streams"]["continuous"]["feed"].update(ended="signal"),
               "or did not end with the manifest of its deployment")
        broken(lambda record, parity: record["streams"]["test"]["feed"].update(faults=1), "the feed counted a fault")
        broken(lambda record, parity: record["continuous"]["measurements"].update(lacking=[77]),
               "a record behind the first visit lacks a radio or a sensing value")
        broken(lambda record, parity: record["continuous"]["measurements"].update(complete_from_seq=140),
               "a record behind the first visit lacks a radio or a sensing value")
        broken(lambda record, parity: record["inventory"]["processes"]["continuous"].update(clients=[4242, 5001]),
               "or is in an inventory of a launch")
        broken(lambda record, parity: record["inventory"]["cost"]["continuous"].update(cuda_visible_devices="0"),
               "the aggregator had a visible device")
        broken(lambda record, parity: record["inventory"]["cost"]["continuous"].update(maps_cuda=True),
               "maps a CUDA library")
        # A visit of an archived run that no replay could count is null and fails nothing: its raw records are gone.
        made = copy.deepcopy(records())
        made[1]["entries"][70].update(equal=None)
        self.assertEqual(read(made).returncode, 0)
        # A driver that failed a case before its last ones wrote no record: the gate says so, in one sentence.
        for names, missing in (((), "kpi_stream.json"), (("kpi_stream.json",), "kpi_parity.json")):
            done = read(records(), names)
            self.assertEqual((done.returncode, done.stdout), (1, ""))
            self.assertIn(f"{missing} was not written. The driver writes kpi_parity.json in its case replay", done.stderr)
            self.assertNotIn("Traceback", done.stderr)

    def test_the_grade_closes_the_gate_only_with_both_operations_on_the_hardware(self):
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "counts=$(\"$python\" -c '", "' \"$out/grade.json\"")
        self.assertNotIn("'", code)
        statuses = {"test": 0, "continuous": 0, "impact/00-feed_on": 0, "impact/01-feed_off": 0}
        grade = {"judgment": "pass", "cases": 7, "cases_passed": 7, "checks": 18, "checks_passed": 18, "checks_failed": 0,
                 "hardware_gate": "closed", "rehearsal": False, "operations": ["test", "continuous"],
                 "exit_statuses": statuses, "feed_status": "proposed"}
        path = self.root / "grade.json"

        def read(**changes):
            path.write_text(json.dumps(dict(grade, **changes)), encoding="ascii")
            return subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=60)

        done = read()
        self.assertEqual((done.returncode, done.stdout.strip()),
                         (0, "7 of 7 cases, 18 of 18 checks, judgment pass, hardware gate closed, operations test then "
                             "continuous, settings of the feed proposed"))
        for changes in ({"hardware_gate": "open: a rehearsal runs no receiver", "rehearsal": True},
                        {"operations": ["test"], "exit_statuses": {"test": 0}},
                        {"exit_statuses": dict(statuses, continuous=1)},
                        {"exit_statuses": dict(statuses, **{"impact/01-feed_off": 1})},
                        {"checks_failed": 1, "judgment": "fail"}):
            self.assertEqual(read(**changes).returncode, 1, changes)

    def test_the_third_reader_compares_its_counts_with_the_live_stream(self):
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "shown=$(\"$python\" -c '", "' \\\n            \"$stream\"")
        self.assertNotIn("'", code)
        counts = {"radio.releases.offered": 960, "radio.releases.skipped": 0, "radio.tb.cuda.decoded": 960,
                  "radio.lead_in.decodes": 6, "sensing.cusense_like.lines": 960, "sensing.cusense_like.windows.scored": 320}
        path = self.root / "kpi.jsonl"
        lines = [{"seq": 0}, {"seq": 1, "reduced": [{"visit": "0000/concurrent", "counts": dict(counts, **{
            "radio.releases.skipped": 23})}]},
                 {"seq": 2, "reduced": [{"visit": "0001/concurrent", "counts": counts}]},
                 {"seq": 3, "visit_ended": [{"visit": "0001/concurrent", "live_decisions": 320}]}]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="ascii")

        def read(*found):
            return subprocess.run([sys.executable, "-c", code, str(path), *map(str, found)], capture_output=True, text=True,
                                  timeout=60)

        done = read(960, 0, 960, 6, 960, 320, 320, 512, 0, 1)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(done.stdout.strip(),
                         "960 releases in pacing/releases.jsonl, 0 of them skipped, 960 decoded radio records, 6 decodes of "
                         "a lead-in in a file of their own, 960 decision lines of which 320 are scored: the counts of "
                         "record 2 of kpi.jsonl; the live file of the sensor holds 320 lines, and the stream read 320 "
                         "decisions of it while the visit ran; kpi.jsonl holds 512 lines, none with the state stale and "
                         "one of the phase ended, the last")
        for found, message in (((960, 0, 959, 6, 960, 320, 320, 512, 0, 1),
                                "radio.tb.cuda.decoded: 959 by grep and wc against 960 in the stream"),
                               ((960, 0, 960, 6, 960, 320, 319, 512, 0, 1),
                                "the live file holds 319 lines and the stream read 320 decisions of it"),
                               ((960, 0, 960, 6, 960, 320, 320, 512, 2, 1),
                                "the stream holds 512 lines, 2 of them stale and 1 of the phase ended"),
                               ((960, 0, 960, 6, 960, 320, 320, 512, 0, 0),
                                "the stream holds 512 lines, 0 of them stale and 0 of the phase ended")):
            done = read(*found)
            self.assertEqual((done.returncode, done.stdout), (1, ""), message)
            self.assertIn(message, done.stderr)
        path.write_text(json.dumps(lines[0]) + "\n", encoding="ascii")
        done = read(960, 0, 960, 6, 960, 320, 320, 512, 0, 1)
        self.assertEqual(done.returncode, 1)
        self.assertIn("the stream holds no record that reduced the visit 0001/concurrent", done.stderr)


if __name__ == "__main__":
    unittest.main()
