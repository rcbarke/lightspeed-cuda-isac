"""Check the Sprint 4.2 gate runner where it decides before anything is reduced. No compiler, NumPy or GPU is needed."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/accept_s4_2.sh"


def snippet(text, opening, closing):
    """The Python that the gate passes to its interpreter between two marks of the script."""
    first = text.index(opening) + len(opening)
    return text[first:text.index(closing, first)]


def summary(count, value):
    return {"count": count, "p50_us": value, "p95_us": value, "p99_us": value, "max_us": value, "undefined": None}


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator, "value": numerator / denominator if denominator else None,
            "undefined": None if denominator else "no eligible case"}


def record():
    """A record of the shape the driver writes, with the counts of the accepted Sprint 4.1 run."""
    def card(arm, acquisition, runs, radio=True, sensing=True):
        made = {"arm": arm, "graded": False, "acquisition": acquisition, "runs": runs, "pooled": len(runs),
                "reconciliation": {"problems": []}, "radio": None, "sensing": {}}
        if radio:
            made["radio"] = {
                "allowance_us": 500, "time_base": {"seconds": 14.4},
                "jobs": {"within_allowance": ratio(2880, 2880)},
                "backends": {"cuda": {"scheduled": 2880, "outcomes": {"decoded": 2880}, "bytes_checked": 3504960,
                                      "correctness_failures": 0, "inconsistent_records": 0,
                                      "goodput": {"goodput_bit_s": 1947200.0}}}}
        if sensing:
            made["sensing"] = {"cusense_like": {
                "windows": {"eligible": 960, "states": {"timely": 960, "late": 0, "dropped": 0, "invalid": 0, "missing": 0}},
                "presence": {"windows": {"target_present": {"timely_presence": ratio(480, 480)},
                                         "target_absent": {"false_alert": ratio(16, 480)}}},
                "latency": {"first_sample_to_decision": summary(960, 1761.2)}, "deadline": {"us": 5000.0}}}
        return made

    launches = {f"r{k}-{arm}": card(arm, kind, [f"r{k}-{arm}"], arm != "ai_only", arm in ("ai_only", "concurrent"))
                for k in range(3) for arm, kind in (("dsp_only", "none"), ("capture_only", "none"),
                                                    ("ai_only", "standalone_replay"), ("concurrent", "live"))}
    return {"schema": "demo-scorecard/v1", "graded": False, "rehearsal": False, "load": {"scripted": True},
            "levels": {"status": "proposed", "clock_map": "release_is_slot_end"}, "clock": {"map": "release_is_slot_end"},
            "arms": {"dsp_only": card("dsp_only", "none", ["r0-dsp_only", "r1-dsp_only", "r2-dsp_only"], sensing=False),
                     "capture_only": card("capture_only", "none", ["r0-capture_only"], sensing=False),
                     "ai_only": card("ai_only", "standalone_replay", ["r0-ai_only"], radio=False),
                     "concurrent": card("concurrent", "live", ["r0-concurrent", "r1-concurrent", "r2-concurrent"])},
            "launches": launches,
            "independent": {"differences": [], "failed": [], "names": 1404, "launches": len(launches)},
            "cold_start": {"label": "warm", "runs": 9, "decodes": 54, "first_use_in_schedule": 0}}


class AcceptS42Tests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "checkout"
        (self.root / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPT, self.root / "scripts/accept_s4_2.sh")

    def run_gate(self, *arguments):
        return subprocess.run(["bash", str(self.root / "scripts/accept_s4_2.sh"), *arguments], capture_output=True,
                              text=True, timeout=120)

    def interpreter(self):
        """An interpreter that fails every command: no test runs and no driver writes a grade."""
        (self.root / "isac/bin").mkdir(parents=True)
        (self.root / "isac/bin/python").write_text("#!/bin/sh\nexit 1\n")
        (self.root / "isac/bin/python").chmod(0o755)

    def control(self, name, verdict="Sprint 4.1: ACCEPTED on this DGX Spark. The receiver and the sensor run as two\n",
                record=True):
        where = self.root / "results/runs" / name
        (where / "mps_pacing/arms/r0-concurrent").mkdir(parents=True)
        (where / "summary.txt").write_text("PASS  committed tree\n" + verdict)
        (where / "mps_pacing/grade.json").write_text("{}\n")
        if record:
            (where / "mps_pacing/mps_pacing.json").write_text("{}\n")
        return where

    def test_usage(self):
        done = self.run_gate("--help")
        self.assertEqual(done.returncode, 0)
        for word in ("--run-dir", "--s41-run", "make accept-s4.1", "make env-full", "No GPU work is started"):
            self.assertIn(word, done.stdout)
        for arguments in (("--unknown",), ("--run-dir",), ("--s41-run",), ("--s36-run", "x")):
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

    def test_a_host_without_a_control_is_not_accepted(self):
        self.interpreter()
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 1)
        said = (self.root / "run/summary.txt").read_text()
        self.assertIn("FAIL  S4.2 unit gate, run directly: python tests/unit/test_demo_scorecard.py", said)
        self.assertIn("FAIL  S4.2 driver on a stand-in control, run directly: python tests/unit/test_demo_scorecard_driver.py",
                      said)
        self.assertIn("FAIL  S4.2 control: no Sprint 4.1 verdict ACCEPTED on this DGX Spark with its record in "
                      "results/runs/s41-*", said)
        self.assertIn("Run 'make accept-s4.1' on this host first, or name its run with --s41-run.", said)
        self.assertIn("SKIP  S4.2 integration driver, record and third reader: no control", said)
        self.assertTrue(said.rstrip().endswith("Sprint 4.2: NOT ACCEPTED on this host"))
        self.assertNotIn("Sprint 4.2: ACCEPTED", said)
        self.assertFalse((self.root / "run/demo_scorecard").exists())

    def test_the_control_is_the_newest_run_that_sprint_4_1_accepted_and_it_is_left_as_it_was(self):
        self.interpreter()
        # Four runs: one accepted, a newer one that failed, a newer one without its record, and one that only
        # names the verdict in a line that is not the verdict.
        self.control("s41-spark-20261123T140213Z")
        self.control("s41-spark-20261123T161419Z", "FAIL  S4.1 concurrent same decisions\nSprint 4.1: NOT ACCEPTED on this host\n")
        self.control("s41-spark-20261123T222740Z", record=False)
        self.control("s41-spark-20261124T000000Z", "NOTE  the run before this one said Sprint 4.1: ACCEPTED on this DGX Spark\n")
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 1)
        said = (self.root / "run/summary.txt").read_text()
        self.assertIn("PASS  S4.2 control: the Sprint 4.1 run s41-spark-20261123T140213Z is ACCEPTED on this DGX Spark and "
                      "holds its record and its launches (mps_pacing/mps_pacing.json, 2 files under mps_pacing)", said)
        # The driver of this checkout is an interpreter that fails: nothing is graded, and the gate says so.
        self.assertIn("FAIL  S4.2 integration driver produced no graded checks (see demo-scorecard.log)", said)
        self.assertIn("FAIL  S4.2 record: demo_scorecard.json is missing", said)
        self.assertIn("FAIL  S4.2 a third reader: the control holds no launch r0-concurrent, or no record was written", said)
        self.assertIn("PASS  S4.2 control unchanged: the 2 files of the Sprint 4.1 run have the names, sizes and "
                      "modification times they had before the reduction", said)
        self.assertTrue(said.rstrip().endswith("Sprint 4.2: NOT ACCEPTED on this host"))
        # A run that is named is the control or nothing is: a run that failed is refused by name.
        done = self.run_gate("--run-dir", str(self.root / "named"), "--s41-run",
                             str(self.root / "results/runs/s41-spark-20261123T161419Z"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S4.2 control: no Sprint 4.1 verdict ACCEPTED on this DGX Spark with its record in "
                      + str(self.root / "results/runs/s41-spark-20261123T161419Z"),
                      (self.root / "named/summary.txt").read_text())

    def test_a_file_written_into_the_control_is_found(self):
        # The listing that the gate compares: names, sizes and modification times, sorted.
        text = SCRIPT.read_text(encoding="ascii")
        self.assertIn("(cd -- \"$1\" && find . -type f -printf '%p %s %T@\\n' | LC_ALL=C sort)", text)
        where = self.control("s41-spark-20261123T140213Z") / "mps_pacing"

        def listing():
            return subprocess.run("find . -type f -printf '%p %s %T@\\n' | LC_ALL=C sort", shell=True, cwd=where,
                                  capture_output=True, text=True).stdout

        before = listing()
        self.assertEqual(len(before.splitlines()), 2)
        self.assertEqual(listing(), before)
        (where / "arms/r0-concurrent/new.json").write_text("{}\n")
        self.assertEqual(len(listing().splitlines()), 3)
        (where / "arms/r0-concurrent/new.json").unlink()
        self.assertEqual(listing(), before)
        (where / "grade.json").write_text('{"judgment": "pass"}\n')
        self.assertNotEqual(listing(), before)

    def test_the_gate_runs_what_the_plan_names(self):
        text = SCRIPT.read_text(encoding="ascii")
        for needed in ("tests/unit/test_demo_scorecard.py -v", "tests/unit/test_demo_scorecard_driver.py -v",
                       "tests/integration/demo_scorecard.py --config configs/integration/demo_scorecard.json --s41-run",
                       "--output-dir \"$run_dir/demo_scorecard\"", "demo_scorecard.json", "pacing/releases.jsonl",
                       "radio/radio.jsonl", "sensor/decisions.jsonl", "scripts/check_pins.py --worktrees",
                       "accepted \"$candidate\" '4\\.1'"):
            self.assertIn(needed, text)
        # The gate is offline: it builds nothing, launches nothing and starts no MPS daemon.
        for refused in ("native_adapter.py", "native_core.py", "native_ocudu.py", "run_m1.py", "mps start", "make_episodes",
                        "--rehearsal", "nvidia-smi"):
            self.assertNotIn(refused, text)
        # A rehearsal cannot close the gate: the script requires a closed hardware gate of a run that was none.
        self.assertIn('grade["hardware_gate"] == "closed" and grade["rehearsal"] is False', text)
        self.assertIn('record["graded"] is not False or record["rehearsal"] is not False', text)
        self.assertIn("if (( failed || ! grade_ok )); then", text)
        config = json.loads((ROOT / "configs/integration/demo_scorecard.json").read_text(encoding="ascii"))
        self.assertEqual((config["schema"], config["selector"], config["control"], config["service_levels"]["status"]),
                         ("integration-config/demo_scorecard/v1", "demo_scorecard", {"mps_pacing": "mps_pacing"},
                          "proposed"))
        # The third reader counts lines that the native tool writes without a space after the colon, and
        # lines that a Python writer puts one in.
        for pattern in ("""grep -cE '"schema": ?"pace-release/v1"'""", """grep -cE '"outcome": ?"skipped"'""",
                        """grep -cE '"outcome": ?"decoded"'""", """grep -cE '"schema": ?"pace-lead-in/v1"'""",
                        """grep -cE '"status": ?"ok"'"""):
            self.assertIn(pattern, text)
        lines = self.root / "decisions.jsonl"
        lines.write_text('{"schema":"cusense-decision/v1","status":"ok"}\n{"schema": "cusense-decision/v1", "status": '
                         '"ok"}\n{"schema": "cusense-decision/v1", "status": "insufficient_history"}\n')
        counted = subprocess.run(["grep", "-cE", '"status": ?"ok"', str(lines)], capture_output=True, text=True)
        self.assertEqual(counted.stdout.strip(), "2")
        self.assertEqual(subprocess.run(["grep", "-c", "", str(lines)], capture_output=True, text=True).stdout.strip(), "3")
        # The bytes of the decoded blocks are those of the files that the radio records name: a file beside them,
        # and a record without a decoded block, add nothing.
        pipeline = ("grep -oE '\"decoded_file\": ?\"[^\"]+\"' radio.jsonl \\\n"
                    "            | sed -E 's/.*\"([^\"]+)\"$/\\1/' | xargs -r cat 2>> \"$run_dir/recovered.log\" | wc -c")
        self.assertIn(pipeline, text)
        radio = self.root / "radio"
        radio.mkdir()
        (radio / "0000.cuda.bin").write_bytes(b"a" * 1217)
        (radio / "0001.cuda.bin").write_bytes(b"b" * 1217)
        (radio / "grid.bin").write_bytes(b"c" * 4096)
        (radio / "radio.jsonl").write_text('{"decoded_file":"0000.cuda.bin","outcome":"decoded"}\n{"decoded_file": '
                                           '"0001.cuda.bin", "outcome": "decoded"}\n{"decoded_file": null, "outcome": '
                                           '"not_dispatched"}\n')
        counted = subprocess.run("grep -oE '\"decoded_file\": ?\"[^\"]+\"' radio.jsonl | sed -E 's/.*\"([^\"]+)\"$/\\1/' "
                                 "| xargs -r cat | wc -c", shell=True, cwd=radio, capture_output=True, text=True)
        self.assertEqual(counted.stdout.strip(), "2434")
        # The verdict names what follows: the calibration, and the showing after it.
        self.assertIn("Next:\" \\\n    \"S4.6, which calibrates them on these arms, and S4.3 after it.\"", text)

    def test_the_record_is_read_with_its_counts_and_a_record_that_was_not_written_is_named(self):
        # What the gate runs on the record of the driver, taken from the script and run as the gate runs it.
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "record=$(\"$python\" -c '", "' \"$out\" 2>")
        self.assertNotIn("'", code)

        def read(made):
            where = Path(tempfile.mkdtemp(dir=self.root))
            if made is not None:
                (where / "demo_scorecard.json").write_text(json.dumps(made), encoding="ascii")
            return subprocess.run([sys.executable, "-c", code, str(where)], capture_output=True, text=True, timeout=60)

        done = read(record())
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(done.stdout.strip(),
                         "demo_scorecard.json holds 4 arms and 12 launches under proposed service levels, clock map "
                         "release_is_slot_end; concurrent arm of 3 runs: 2880 of 2880 jobs within their release plus 500 "
                         "us, 2880 of 2880 blocks decoded to their original bytes with 3504960 bytes checked, goodput "
                         "1947200 bit/s over 14.400 s of offered schedule; 960 declared windows: 960 timely, 0 late, 0 "
                         "dropped, 0 invalid, 0 missing; timely presence 480 of 480, false alerts 16 of 480; first "
                         "contributing sample to decision, median / 95th / 99th percentile in us: 1761.2 / 1761.2 / "
                         "1761.2 over 960 windows against 5000 us; the cold start apart, labeled warm, from 9 runs: 54 "
                         "decodes of a lead-in and 0 releases that are the first use of their receiver; the second "
                         "reduction agrees on 1404 integer counts of 12 launches; \"graded\": false")

        def broken(change, message):
            made = record()
            change(made)
            done = read(made)
            self.assertEqual((done.returncode, done.stdout), (1, ""), message)
            self.assertIn(message, done.stderr)
            self.assertNotIn("Traceback", done.stderr)

        broken(lambda made: made.update(graded=True), "the record is graded, is that of a rehearsal")
        broken(lambda made: made.update(rehearsal=True), "the record is graded, is that of a rehearsal")
        broken(lambda made: made["levels"].update(status="measured"), "the service levels of the record carry no status")
        broken(lambda made: made["clock"].update(map="release_is_slot_start"), "its clock map is not the one of its levels")
        broken(lambda made: made["arms"].pop("ai_only"), "the record lacks the arm ai_only, or grades it")
        broken(lambda made: made["arms"]["concurrent"].update(graded=True), "the record lacks the arm concurrent, or grades it")
        broken(lambda made: made["launches"]["r1-concurrent"]["reconciliation"].update(problems=["offered releases"]),
               "an opportunity does not reconcile once in r1-concurrent")
        broken(lambda made: made["launches"]["r2-dsp_only"]["radio"]["backends"]["cuda"].update(correctness_failures=1),
               "1 transport block(s) passed their CRC with other bytes")
        broken(lambda made: made["independent"].update(differences=["r0-concurrent: radio.releases.offered: 960 against 961"]),
               "the second reduction disagrees with the scorecard")
        broken(lambda made: made["independent"].update(launches=11), "or did not count every launch")
        broken(lambda made: made["arms"]["ai_only"].update(acquisition="live"),
               "the standalone replay is not kept apart from the concurrent acquisition")
        # An arm in which no window was scored states no latency: the reader prints that there is none.
        quiet = record()
        quiet["arms"]["concurrent"]["sensing"]["cusense_like"]["latency"]["first_sample_to_decision"] = {
            "count": 0, "p50_us": None, "p95_us": None, "p99_us": None, "max_us": None, "undefined": "no sample"}
        quiet["arms"]["concurrent"]["sensing"]["cusense_like"]["presence"]["windows"]["target_absent"]["false_alert"] = ratio(0, 0)
        done = read(quiet)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("false alerts undefined; first contributing sample to decision, median / 95th / 99th percentile in "
                      "us: none / none / none over 0 windows", done.stdout)
        # A driver that failed a case before its last one wrote no record: the gate says so, in one sentence.
        done = read(None)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("demo_scorecard.json was not written. The driver writes it in its last case, records", done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_the_third_reader_compares_its_counts_with_the_record(self):
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "shown=$(\"$python\" -c '", "' \"$out/demo_scorecard.json\"")
        self.assertNotIn("'", code)
        counts = {"radio.releases.offered": 960, "radio.releases.skipped": 0, "radio.tb.cuda.decoded": 960,
                  "radio.lead_in.decodes": 6, "sensing.cusense_like.lines": 960, "sensing.cusense_like.windows.scored": 320,
                  "radio.tb.cuda.bytes_matched": 1168320}
        path = self.root / "demo_scorecard.json"
        path.write_text(json.dumps({"launches": {"r0-concurrent": {"counts": counts}}}), encoding="ascii")

        def read(*found):
            return subprocess.run([sys.executable, "-c", code, str(path), *map(str, found)], capture_output=True, text=True,
                                  timeout=60)

        done = read(960, 0, 960, 6, 960, 320, 1168320)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(done.stdout.strip(),
                         "960 releases in pacing/releases.jsonl, 0 of them skipped, 960 decoded radio records, 6 decodes "
                         "of a lead-in in a file of their own, 960 decision lines of which 320 are scored, and 1168320 "
                         "bytes in the decoded blocks")
        # A count that differs is named with both values, and nothing is printed that the gate could pass on.
        done = read(960, 0, 959, 6, 960, 320, 1167103)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("radio.tb.cuda.decoded: 959 by grep and wc against 960 in the record; radio.tb.cuda.bytes_matched: "
                      "1167103 by grep and wc against 1168320 in the record", done.stderr)
        # A run without a lead-in has no file of one: the count is zero on both sides.
        counts["radio.lead_in.decodes"] = 0
        path.write_text(json.dumps({"launches": {"r0-concurrent": {"counts": counts}}}), encoding="ascii")
        self.assertEqual(read(960, 0, 960, "", 960, 320, 1168320).returncode, 0)


if __name__ == "__main__":
    unittest.main()
