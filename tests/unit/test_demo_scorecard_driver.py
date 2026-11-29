#!/usr/bin/env python3
"""The Sprint 4.2 integration driver on a stand-in control: python tests/unit/test_demo_scorecard_driver.py -v

The driver, tests/integration/demo_scorecard.py, reduces an accepted Sprint 4.1 run and starts no
process of the testbed. Here it runs as a rehearsal. The control is a Sprint 4.1 run that the
driver of that sprint grades on the doubles of its own driver tests
(tests/unit/test_mps_pacing_driver.py): twelve releases and four windows per arm, two
repetitions, two fault arms, a control under time slicing and one on the reference runtime.

A stand-in of that kind has three clocks, so tests/unit/demo_scorecard_double.py puts the
decisions of a copy on the clock of its paced receiver by a fixed model of the path behind a
release. Every latency of the scorecard then has a known answer: 1,706.021 us from the first
contributing sample of a cuSense-like window to its decision, of which 1,354.427 us are the
acquisition. The readers, both reductions and every check of the driver are the real ones. The
rehearsal grades every case, writes demo_scorecard.json and leaves its hardware gate open, and
each injected fault must fail the check that names it. A decision that is late is no fault: it
is counted as late by both reductions, and nothing fails. A second stand-in holds one window
that two decodes score on both sides of the threshold: it is counted as published in each arm,
inside the band, and without a band the check of the band fails.

It needs cmake, a C++17 compiler, NumPy, PyTorch and pybind11, and no CUDA and no MPS.
"""

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_scorecard_double as double  # noqa: E402

CASES = ("control", "reduce", "dsp_only", "capture_only", "concurrent", "standalone", "pairs", "faults", "cold_start",
         "independent", "records")
CHECKS = 39
AFTER_CONTROL = [f"{case} control" for case in CASES[1:]]
AFTER_REDUCE = [f"{case} control" for case in CASES[2:]]
# The known answer of the model of the double, in us: three slots from the first reference symbol of the first to
# the decision behind the last one, and the same without the first slot's part ahead of its release.
LATENCY_US, ACQUISITION_US, FROM_FIRST_RELEASE_US = 1706.021, 1354.427, 1280.24
STAGE = CASE = RUN = FLIP = DRIVER = PROBLEM = ROOT_DIR = None


def setUpModule():
    global STAGE, CASE, RUN, FLIP, DRIVER, PROBLEM, ROOT_DIR
    import test_mps_pacing_driver as stage
    STAGE = stage
    stage.setUpModule()
    PROBLEM = stage.PROBLEM
    if PROBLEM is not None:
        return
    # The stand-in for the accepted Sprint 4.1 run: the driver of that sprint on the doubles of its tools.
    CASE = stage.DriverTests("test_a_rehearsal_grades_every_case_and_leaves_the_hardware_gate_open")
    CASE.setUp()
    made = CASE.drive()
    assert made["status"] == 0, made["failed"]
    RUN = made["out"]
    # A second one, of one repetition, in which one window is scored on both sides of the threshold by two decodes.
    made = CASE.drive("flip", "threshold-flip", CASE.small())
    assert made["status"] == 0, made["failed"]
    FLIP = made["out"]
    spec = importlib.util.spec_from_file_location("demo_scorecard_driver", ROOT / "tests/integration/demo_scorecard.py")
    DRIVER = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(DRIVER)
    ROOT_DIR = stage.STAGE.root / "s42"
    ROOT_DIR.mkdir()


def tearDownModule():
    if CASE is not None:
        CASE.doCleanups()
    if STAGE is not None:
        STAGE.tearDownModule()


def edit(path, change):
    value = json.loads(Path(path).read_text(encoding="ascii"))
    change(value)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


class DriverTests(unittest.TestCase):
    def setUp(self):
        if PROBLEM is not None:
            self.skipTest(PROBLEM)
        scratch = tempfile.TemporaryDirectory(dir=ROOT_DIR)
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.settings = json.loads((ROOT / "configs/integration/demo_scorecard.json").read_text(encoding="ascii"))

    def control(self, name, source=None):
        """A copy of a stand-in run with its decisions on the clock of its receiver."""
        return double.reclock(double.copy_run(source or RUN, self.scratch / f"{name}-s41"))

    def drive(self, name="out", changes=(), settings=None, source=None, run=None, recount=None, rehearsal=True):
        run = run or self.control(name, source)
        for change in changes:
            change(run)
        out, config = self.scratch / name, self.scratch / f"{name}.json"
        config.write_text(json.dumps(settings or self.settings))
        arguments = ["--config", str(config), "--s41-run", str(run), "--output-dir", str(out)]
        saved = DRIVER.RECOUNT
        if recount is not None:
            DRIVER.RECOUNT = recount
        said, errors, status = io.StringIO(), io.StringIO(), None
        try:
            with contextlib.redirect_stdout(said), contextlib.redirect_stderr(errors):
                try:
                    status = DRIVER.main(arguments + (["--rehearsal"] if rehearsal else []))
                except SystemExit as stop:
                    status = stop.code
        finally:
            DRIVER.RECOUNT = saved
        made = {"status": status, "out": out, "run": run, "said": said.getvalue(), "errors": errors.getvalue(),
                "grade": None, "failed": None}
        if (out / "grade.json").is_file():
            made["grade"] = json.loads((out / "grade.json").read_text())
            made["failed"] = [f"{item['case']} {item['check']}" for item in made["grade"]["results"] if not item["passed"]]
        return made

    def with_levels(self, **changes):
        settings = copy.deepcopy(self.settings)
        for path, value in changes.items():
            where = settings["service_levels"]
            *parents, last = path.split("__")
            for key in parents:
                where = where[key]
            where[last] = value
        return settings

    def test_a_rehearsal_reduces_every_case_and_leaves_the_hardware_gate_open(self):
        run = self.drive()
        self.assertEqual(run["status"], 0, run["said"][-3000:] + run["errors"][-2000:])
        grade, out = run["grade"], run["out"]
        self.assertEqual((grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks"], grade["checks_failed"],
                          grade["rehearsal"], grade["levels_status"], grade["clock_map"], grade["s41_run"]),
                         ("pass", 11, 11, CHECKS, 0, True, "proposed", "release_is_slot_end", "out-s41"))
        self.assertTrue(grade["hardware_gate"].startswith("open: a rehearsal reduces a stand-in run"))
        self.assertTrue(grade["graded_latency"].startswith("none: the deadlines and the allowance are proposed"))
        self.assertEqual(tuple(dict.fromkeys(item["case"] for item in grade["results"])), CASES)
        lines = (out / "grade.txt").read_text()
        self.assertEqual(lines.count("PASS  S4.2 "), CHECKS)
        self.assertNotIn("FAIL  ", lines)
        for text in (
                "12 opportunities of 2 realizations, one release each, with an allowance of 500 us and a lead-in of 6 "
                "decodes 10000 us ahead",
                "are proposed: a radio job is graded against its release plus the 500 us its run was configured with; "
                "the sensing deadlines from the first contributing sample are 5000 us for cusense_like, 50000 us for "
                "delay_doppler; the clock map is release_is_slot_end; a window within 0.05 of the threshold logit is "
                "counted as published and listed",
                "1 with a target and 1 without, from 2 validation realizations; it is evaluator-only and was read after "
                "every decision of the run was written (truth.json); no held-out entry is read while the levels are "
                "proposed",
                "12 launches of the run were read with the readers of the sprints that wrote them and reduced to rows: "
                "2 of dsp_only, 2 of capture_only, 2 of ai_only, 2 of concurrent, 2 with a fault and 2 as controls that "
                "are pooled with none of them (reference-0, time_slicing-0); not reduced: warmup-0 (a warm-up)",
                "120 offered releases, 120 scheduled transport blocks and 42 declared windows of 12 launches each end in "
                "exactly one state, under a unique key",
                "S4.2 dsp_only counts: 2 repetitions pooled, each offered the 12 releases of the one schedule: 24 offered "
                "releases, 24 on time, 0 late, 0 skipped, 0 overruns, 24 within the allowance, 24 scheduled blocks, 24 "
                "decoded, 24 resident, 24 service samples. Every count is the one mps_pacing.json of Sprint 4.1 holds",
                "the evaluator compared 29208 decoded bytes of 24 CRC passes with the original blocks and found 29208 "
                "equal: 24 of 24 scheduled blocks decoded, 0 CRC passes with other bytes",
                "24 of 24 offered jobs were done within their release plus 500 us (proposed, inclusive): 0 overran, 0 "
                "were skipped and 0 never finished, and each of those stays in the denominator",
                "Receiver goodput 6676114 bit/s of 6676114 bit/s offered, over 0.035000 s of offered schedule: 233664 "
                "correct payload bits of 24 blocks, each counted once under its key",
                "S4.2 dsp_only observer off: the arm holds no observation and no decision",
                "stage O2: 24 eligible for 24 released jobs, 24 published, 0 dropped, 24 released, 0 reclaimed, 0 "
                "pending; stage O3: 24 eligible for 24 released jobs, 24 published",
                "S4.2 concurrent windows: 8 windows are declared by the offered schedule, 4 per repetition, and each is "
                "in exactly one state: 8 timely, 0 late, 0 dropped, 0 invalid and 0 missing, from 24 decision lines of "
                "which 16 report a window that is filling; the scored windows and the lines are those of the record",
                "timely presence 4 of 4: 4 timely positives, 0 late positives, 0 negatives, 0 dropped, 0 invalid and 0 "
                "missing",
                "under the clock map release_is_slot_end: 1706.0 us in the median, 1706.0 us at the 95th and 1706.0 us "
                "at the 99th percentile, 1706.0 us at most, over 8 scored windows, against a deadline of 5000 us "
                "(proposed). Of it 1354.4 us are the acquisition, which the schedule fixes, and 351.6 us follow the last "
                "sample. The parts of every window add up to its latency in whole nanoseconds, medians in us: "
                "acquisition 1354.4; slot_remainder 71.4; receiver 150.0; publication 0.8; ring 0.4; hold 1.0; ingest "
                "13.0; kernels 6.0; engine 96.0; collect 13.0. No decision precedes its last sample, and the radio clock "
                "and the host clock agree on every acquisition within 0 ns",
                "follows from the same rows without a clock map and equals the record in each of 2 repetitions: 1280.2 "
                "us in the median and 1280.2 us at the 99th percentile of the slowest one. From the first contributing "
                "sample it is 425.8 us more in the median: the release of a slot is the end of that slot",
                "S4.2 concurrent delay_doppler windows: 4 windows are declared by the offered schedule, 2 per repetition, "
                "and each is in exactly one state: 4 timely",
                "from the first sample to the decision 6433.2 us in the median over 4 windows, of which 5033.3 us are "
                "the acquisition, against a deadline of 50000 us (proposed)",
                "the arm is labeled standalone_replay: no receiver ran, sense_feed published 24 of 24 buffered records "
                "and its latencies use the clock map ready_is_last_sample. It is never pooled with the concurrent "
                "acquisition",
                "8 windows were scored in both arms from two decodes of the same grids. Compared by the input each "
                "sensor was given, as `decisions` of mps_pacing.json holds it: 8 on the same input bytes, 8 of them with "
                "the same logit bit for bit; 0 on two decodes that differ, none beyond the declared tolerance; 8 decide "
                "alike and 0 flip(s) lie at the threshold. No count of this gate asks two decodes for equal decisions",
                "4 pairs of launches of one repetition, the tap off against the tap on: 48 transport blocks joined by "
                "key, each offered the same original block in both arms; 48 decoded in both, 48 of them to the same "
                "bytes by the evaluator's own digests",
                "S4.2 faults consumer_exit: 12 releases were offered and 12 released",
                "Of 12 estimates 8 were published and 4 dropped, 0 reclaimed and 0 pending: each is counted, as in the "
                "record. sense_host writes its decisions when it ends, and the one that was killed left none: 4 of 4 "
                "declared windows are missing, timely presence is 0 of 2, and the false-alert share among scored "
                "windows is undefined, not zero",
                "the cold start is a row of its own, from pacing/lead_in.jsonl of 6 runs: 36 of 36 decodes of the "
                "lead-in gave their original bytes, done 3813.5 us or more before the first release. By decode, in the "
                "median: 1310.0, 236.0, 200.5, 185.2, 181.0, 180.5 us. Behind it the first release of a schedule took "
                "200.0 us",
                "in r0-dsp_only the 6 decodes of the lead-in carry the keys of 6 opportunities that are also released: "
                "joined by key over both files those would count twice. The scorecard counts 12 releases for 12 "
                "opportunities, and refuses the joined files",
                "a run without a lead-in is a cold run and is never pooled with a warm one",
                "evaluation/recount.py counted each of 12 launches again from its raw files, in an interpreter of its "
                "own, with no code of the scorecard and of no reader: the two reductions name the same",
                "demo_scorecard.json holds the pooled scorecard of 4 arms and the scorecard of each of 12 launches",
                "each is stated as undefined with its reason, and none as zero or one"):
            self.assertIn(text, lines, text)
        # ---- The record: the arms, the launches, the levels with their status, and nothing graded.
        record = json.loads((out / "demo_scorecard.json").read_text())
        self.assertEqual((record["schema"], record["graded"], record["rehearsal"], record["levels"]["status"],
                          record["clock"]["map"], record["clock"]["standalone_replay"]),
                         ("demo-scorecard/v1", False, True, "proposed", "release_is_slot_end", "ready_is_last_sample"))
        self.assertEqual(record["levels"], self.settings["service_levels"])
        self.assertEqual((record["load"]["scripted"], record["truth"]["evaluator_only"], record["truth"]["realizations"]),
                         (True, True, 2))
        self.assertEqual((set(record["arms"]), sorted(record["launches"])),
                         ({"dsp_only", "capture_only", "ai_only", "concurrent"},
                          ["consumer_exit-0", "consumer_restart-0", "r0-ai_only", "r0-capture_only", "r0-concurrent",
                           "r0-dsp_only", "r1-ai_only", "r1-capture_only", "r1-concurrent", "r1-dsp_only", "reference-0",
                           "time_slicing-0"]))
        self.assertEqual(record["faults"], {"consumer_exit": "consumer_exit-0", "consumer_restart": "consumer_restart-0"})
        for card in list(record["arms"].values()) + list(record["launches"].values()):
            self.assertEqual((card["schema"], card["graded"], card["reconciliation"]["problems"]),
                             ("demo-scorecard-arm/v1", False, []))
            self.assertTrue(all(type(value) is int for value in card["counts"].values()))
        beside = record["arms"]["concurrent"]
        self.assertEqual((beside["pooled"], beside["runs"], beside["acquisition"], beside["cold"]),
                         (2, ["r0-concurrent", "r1-concurrent"], "live", False))
        counts = beside["counts"]
        self.assertEqual({name: counts[name] for name in (
            "radio.releases.offered", "radio.jobs.within_allowance", "radio.tb.cuda.scheduled", "radio.tb.cuda.decoded",
            "radio.tb.cuda.bytes_checked", "radio.tb.cuda.bytes_matched", "radio.tb.cuda.correctness_failures",
            "radio.lead_in.decodes", "radio.first_use_in_schedule", "observations.o2.published",
            "observations.o3.published", "sensing.cusense_like.windows.eligible", "sensing.cusense_like.windows.timely",
            "sensing.cusense_like.windows.missing", "sensing.cusense_like.windows.target_present.timely_positive",
            "sensing.cusense_like.windows.target_absent.eligible", "sensing.delay_doppler.windows.eligible",
            "sensing.delay_doppler.windows.timely")},
            {"radio.releases.offered": 24, "radio.jobs.within_allowance": 24, "radio.tb.cuda.scheduled": 24,
             "radio.tb.cuda.decoded": 24, "radio.tb.cuda.bytes_checked": 29208, "radio.tb.cuda.bytes_matched": 29208,
             "radio.tb.cuda.correctness_failures": 0, "radio.lead_in.decodes": 12, "radio.first_use_in_schedule": 0,
             "observations.o2.published": 24, "observations.o3.published": 24, "sensing.cusense_like.windows.eligible": 8,
             "sensing.cusense_like.windows.timely": 8, "sensing.cusense_like.windows.missing": 0,
             "sensing.cusense_like.windows.target_present.timely_positive": 4,
             "sensing.cusense_like.windows.target_absent.eligible": 4, "sensing.delay_doppler.windows.eligible": 4,
             "sensing.delay_doppler.windows.timely": 4})
        # ---- The latency of the model of the double, to the nanosecond, with its parts and its sample counts.
        sensing = beside["sensing"]["cusense_like"]
        latency = sensing["latency"]
        whole = latency["first_sample_to_decision"]
        self.assertEqual((whole["count"], whole["p50_us"], whole["p99_us"], whole["max_us"], whole["min_us"]),
                         (8, LATENCY_US, LATENCY_US, LATENCY_US, LATENCY_US))
        self.assertEqual(whole["resolved"], {"p50": True, "p95": False, "p99": False, "p999": False})
        self.assertIsNone(whole["p999_us"])
        self.assertEqual((latency["acquisition"]["p50_us"], latency["post_window"]["p50_us"],
                          latency["release_of_first_slot_to_decision"]["p50_us"], latency["sensor_boundary"]["p50_us"],
                          latency["largest_clock_residual_ns"]),
                         (ACQUISITION_US, 351.594, FROM_FIRST_RELEASE_US, 129.0, 0))
        self.assertEqual({part: found["p50_us"] for part, found in latency["parts"].items()},
                         {"acquisition": ACQUISITION_US, "slot_remainder": 71.354, "receiver": 150.04, "publication": 0.8,
                          "ring": 0.4, "hold": 1.0, "ingest": 13.0, "kernels": 6.0, "engine": 96.0, "collect": 13.0})
        self.assertAlmostEqual(sum(found["p50_us"] for found in latency["parts"].values()), LATENCY_US, places=6)
        # The sensor decides before the receiver is done with the job of the last slot: an interval that is
        # reported as it is, and no part of a latency.
        self.assertLess(latency["after_radio_job_of_last_slot"]["p50_us"], 0.0)
        self.assertEqual((sensing["deadline"]["us"], sensing["deadline"]["status"], sensing["clock_map"]),
                         (5000.0, "proposed", "release_is_slot_end"))
        other = beside["sensing"]["delay_doppler"]["latency"]
        self.assertEqual((other["first_sample_to_decision"]["p50_us"], other["acquisition"]["p50_us"],
                          {part: found["p50_us"] for part, found in other["parts"].items()}),
                         (6433.221, 5033.333, {"acquisition": 5033.333, "slot_remainder": 392.448, "receiver": 7.04,
                                               "publication": 0.4, "front_end": 700.0, "model": 300.0}))
        # ---- The standalone replay: no receiver, its own clock map, and never a row of the concurrent arm.
        alone = record["arms"]["ai_only"]
        self.assertEqual((alone["acquisition"], alone["radio"], alone["cold_start"], alone["clock"]["map"]),
                         ("standalone_replay", None, None, "ready_is_last_sample"))
        self.assertEqual((alone["sensing"]["cusense_like"]["latency"]["first_sample_to_decision"]["p50_us"],
                          alone["observations"]["feed"]["ended"], alone["counts"]["sensing.cusense_like.windows.timely"]),
                         (1484.627, {"published": 24, "dropped": 0}, 8))
        self.assertEqual(record["decisions"], {"joined": 8, "agree": 8, "same_input": 8, "same_input_same_logit": 8,
                                               "same_input_same_map": 8, "other_input": 0, "beyond_tolerance": 0,
                                               "flips_at_threshold": 0})
        # ---- An arm without a receiver's observer and an arm whose sensor was killed: undefined, never zero.
        quiet = record["arms"]["dsp_only"]
        self.assertEqual((quiet["observations"], quiet["sensing"], quiet["radio"]["time_base"]["seconds"],
                          quiet["radio"]["jobs"]["states"]),
                         ({}, {}, 0.035, {"within_allowance": 24, "overrun": 0, "skipped": 0, "unfinished": 0}))
        killed = record["launches"]["consumer_exit-0"]
        windows = killed["sensing"]["cusense_like"]
        self.assertEqual((windows["windows"]["states"], windows["latency"]["first_sample_to_decision"]["undefined"],
                          windows["presence"]["windows"]["target_absent"]["false_alert_among_observed"]["value"],
                          windows["presence"]["windows"]["target_present"]["timely_presence"]["value"],
                          killed["identity"]["fault"], killed["observations"]["o3"]["ended"]["dropped"]),
                         ({"timely": 0, "late": 0, "dropped": 0, "invalid": 0, "missing": 4}, "no sample", None, 0.0,
                          "consumer_exit", 4))
        # ---- The cold start as its own row, and the second reduction.
        cold = record["cold_start"]
        self.assertEqual((cold["apart"], cold["label"], cold["source"], cold["runs"], cold["decodes"], cold["decoded"],
                          cold["first_use_in_schedule"], cold["in_statistics_of_the_schedule"],
                          [found["p50_us"] for found in cold["by_decode"]["cuda"]], cold["lead_in"]),
                         (True, "warm", "pacing/lead_in.jsonl", 6, 36, 36, 0, 0,
                          [1310.0, 236.0, 200.5, 185.25, 181.0, 180.5], {"releases": 6, "lead_us": 10000}))
        found = record["independent"]
        self.assertEqual((found["launches"], found["differences"], found["failed"]), (12, [], []))
        self.assertGreater(found["names"], 1000)
        for label, card in record["launches"].items():
            again = json.loads((out / "recount" / f"{label}.json").read_text())
            self.assertEqual((again["schema"], again["counts"]), ("demo-recount/v1", card["counts"]), label)
            rows = json.loads((out / "rows" / f"{label}.json").read_text())
            self.assertEqual((rows["schema"], rows["label"]), ("demo-rows/v1", label))
        # ---- The truth is the evaluator's file, the manifest names what reduced the run, and nothing is overwritten.
        truth = json.loads((out / "truth.json").read_text())
        self.assertEqual(sorted(item["label"] for item in truth.values()), [0, 1])
        self.assertEqual({item["split"] for item in truth.values()}, {"validation"})
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual((manifest["schema"], manifest["rehearsal"], manifest["s41_run"], len(manifest["launches"]),
                          manifest["axes"]["evaluation"]),
                         ("integration-manifest/demo_scorecard/v1", True, str(run["run"]), 12,
                          "offline, after the run: no process of this gate holds a CUDA context"))
        self.assertEqual(manifest["scorecard_sha256"],
                         DRIVER.digest(ROOT / "src/ocudu_cuda_isac/evaluation/demo.py"))
        before = (out / "grade.json").read_bytes()
        again = self.drive(run=run["run"])
        self.assertEqual(again["status"], 2)
        self.assertIn("already exists. Evidence is never overwritten.", again["errors"])
        self.assertEqual((out / "grade.json").read_bytes(), before)

    def test_a_late_decision_is_counted_as_late_by_both_reductions_and_fails_nothing(self):
        # One decision of r0-concurrent is published 6 ms later: 7,706.021 us after its first sample, past 5,000 us.
        run = self.drive("late", [double.late_window])
        self.assertEqual((run["status"], run["failed"]), (0, []), run["said"][-3000:] + run["errors"][-2000:])
        record = json.loads((run["out"] / "demo_scorecard.json").read_text())
        sensing = record["arms"]["concurrent"]["sensing"]["cusense_like"]
        self.assertEqual(sensing["windows"]["states"], {"timely": 7, "late": 1, "dropped": 0, "invalid": 0, "missing": 0})
        self.assertEqual((sensing["windows"]["timely"]["numerator"], sensing["windows"]["timely"]["denominator"],
                          sensing["latency"]["first_sample_to_decision"]["max_us"],
                          sensing["latency"]["first_sample_to_decision"]["p50_us"]), (7, 8, 7706.021, LATENCY_US))
        rows = json.loads((run["out"] / "rows" / "r0-concurrent.json").read_text())["sensing"]["cusense_like"]["rows"]
        late, = [row for row in rows if row["state"] == "late"]
        self.assertEqual((late["latency_ns"], late["deadline_ns"], late["parts_ns"]["collect"]),
                         (7_706_021, 5_000_000, 6_013_000))
        sides = sensing["presence"]["windows"]
        if late["label"] == 1:
            # A positive that is late is no success: it leaves the numerator and stays in the denominator.
            self.assertEqual((sides["target_present"]["timely_presence"]["numerator"],
                              sides["target_present"]["timely_presence"]["denominator"],
                              sides["target_present"]["late_positive"] + sides["target_present"]["late_negative"]), (3, 4, 1))
        else:
            # A positive without a target is a false alert whenever it was published.
            self.assertEqual((sides["target_absent"]["late_positive"] + sides["target_absent"]["late_negative"],
                              sides["target_absent"]["false_alert"]["denominator"],
                              sides["target_present"]["timely_presence"]["numerator"]), (1, 4, 4))
        again = json.loads((run["out"] / "recount" / "r0-concurrent.json").read_text())["counts"]
        self.assertEqual((again["sensing.cusense_like.windows.late"], again["sensing.cusense_like.windows.timely"]), (1, 3))
        self.assertIn("8 windows are declared by the offered schedule, 4 per repetition, and each is in exactly one "
                      "state: 7 timely, 1 late", (run["out"] / "grade.txt").read_text())

    def test_each_injected_fault_fails_the_check_that_names_it(self):
        def other_cold(run):
            edit(run / "mps_pacing.json", lambda record: record["cold_start"]["by_decode_us"][0].update(p50_us=1311.0))

        def other_fault(run):
            edit(run / "mps_pacing.json", lambda record: record["faults"]["consumer_exit"].update(released=11))

        def other_scores(run):
            edit(run / "mps_pacing.json", lambda record: record["decisions"].update(same_input=7, other_input=1))

        def entry(record, arm, label):
            found, = [item for item in record["arms"][arm] if item["label"] == label]
            return found

        def other_account(run):
            edit(run / "mps_pacing.json",
                 lambda record: entry(record, "capture_only", "r0-capture_only")["arrivals"]["o3"].update(dropped=1))

        def other_windows(run):
            edit(run / "mps_pacing.json",
                 lambda record: entry(record, "concurrent", "r0-concurrent")["sensor"]["counts"].update(scored=3))

        for name, changes, settings, wanted in (
                # The control: a run that was not accepted, a plan that changed, another allowance, held-out entries.
                ("not-accepted", [double.not_accepted], None, ["control run"] + AFTER_CONTROL),
                ("stale-plan", [double.stale_plan], None, ["control plans"] + AFTER_CONTROL),
                ("other-allowance", [], self.with_levels(radio__allowance_us=400), ["control levels"] + AFTER_CONTROL),
                ("held-out", [lambda run: double.swap_split(run, self.scratch / "held-out-split")], None,
                 ["control truth"] + AFTER_CONTROL),
                # The reduction: a decision before its cause, under the map of the run and under the one Sprint 4.1 named.
                ("early-decision", [double.early_decision], None, ["reduce launches"] + AFTER_REDUCE),
                ("slot-start", [], self.with_levels(clock_map="release_is_slot_start"), ["reduce launches"] + AFTER_REDUCE),
                # The counts of the record, the bytes of a block, the accounts of the rings, the latency of the record.
                ("other-record", [double.other_record], None, ["dsp_only counts"]),
                ("other-bytes", [double.other_bytes], None, ["dsp_only counts", "dsp_only bytes"]),
                ("other-account", [other_account], None, ["capture_only observations"]),
                ("other-windows", [other_windows], None, ["concurrent windows"]),
                ("other-latency", [double.other_latency], None, ["concurrent read back"]),
                ("other-scores", [other_scores], None, ["standalone scores"]),
                ("other-fault", [other_fault], None, ["faults consumer_exit"]),
                ("other-cold", [other_cold], None, ["cold_start apart"])):
            with self.subTest(fault=name):
                run = self.drive(name, changes, settings)
                self.assertEqual(run["status"], 1, name)
                self.assertEqual(run["failed"], wanted, name)
                self.assertEqual((run["grade"]["judgment"], run["grade"]["hardware_gate"].split(":")[0]), ("fail", "open"))
        said = {name: (self.scratch / name / "grade.txt").read_text() for name in (
            "early-decision", "slot-start", "other-bytes", "other-allowance", "held-out", "other-record")}
        self.assertIn("could not be reduced, first r0-concurrent: ScorecardError: negative latency: the window",
                      said["early-decision"])
        # Under the map that Sprint 4.1 named, the last reference symbol of a window would end 428.646 us after the
        # release of its last slot, and the model of the double publishes the decision 280.240 us after it.
        self.assertRegex(said["slot-start"], r"negative latency: the window \S+ has the mark receiver 278606 ns before "
                                             r"acquisition, under the clock map release_is_slot_start")
        self.assertIn("1 block(s) passed their CRC with other bytes than the original, 1 radio record(s) contradict the "
                      "evaluator's comparison", said["other-bytes"])
        self.assertIn("decoded: 23 against 24 in the record", said["other-bytes"])
        self.assertIn("the levels name an allowance of 400 us and the plans 500 us", said["other-allowance"])
        self.assertIn("2 held-out realization(s) would be read while the service levels are proposed", said["held-out"])
        self.assertIn("decoded: 24 against 25 in the record", said["other-record"])
        # A block with other bytes is one correctness failure in both reductions: they still agree with each other.
        other = json.loads((self.scratch / "other-bytes" / "recount" / "r0-dsp_only.json").read_text())["counts"]
        self.assertEqual((other["radio.tb.cuda.correctness_failures"], other["radio.tb.cuda.payload_mismatch"],
                          other["radio.tb.cuda.decoded"], other["radio.tb.cuda.bytes_matched"]), (1, 1, 11, 11 * 1217))
        # Held-out entries are read once the levels are calibrated: the same run then passes its control.
        run = self.drive("held-out-calibrated", [lambda run: double.swap_split(run, self.scratch / "calibrated-split")],
                         self.with_levels(status="calibrated"))
        self.assertEqual((run["status"], run["failed"]), (0, []))
        self.assertIn("2 held-out realizations are read under calibrated levels", (run["out"] / "grade.txt").read_text())

    def test_a_second_reduction_that_counts_otherwise_fails_the_independent_case(self):
        # A reduction that counts one release more, and one that ends without a count.
        more = self.scratch / "recount_one_more.py"
        more.write_text(
            "import importlib.util, json, sys\n"
            f"spec = importlib.util.spec_from_file_location('recount', {str(DRIVER.RECOUNT)!r})\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "found = module.recount(json.loads(open(sys.argv[2], encoding='ascii').read()))\n"
            "if 'radio.releases.offered' in found['counts']:\n"
            "    found['counts']['radio.releases.offered'] += 1\n"
            "print(json.dumps(found, sort_keys=True))\n")
        run = self.drive("one-more", recount=more)
        self.assertEqual((run["status"], run["failed"]), (1, ["independent counts"]))
        lines = (run["out"] / "grade.txt").read_text()
        self.assertRegex(lines, r"FAIL  S4\.2 independent counts: \S+: radio\.releases\.offered: 12 against 13")
        ended = self.scratch / "recount_ended.py"
        ended.write_text("import sys\nsys.stderr.write('recount: no request\\n')\nsys.exit(2)\n")
        run = self.drive("ended", recount=ended)
        self.assertEqual((run["status"], run["failed"]), (1, ["independent counts"]))
        self.assertIn("status 2: recount: no request", (run["out"] / "grade.txt").read_text())

    def test_a_flip_at_the_threshold_is_counted_as_published_in_each_arm_and_listed(self):
        # One window is scored 1e-3 above the threshold beside the receiver and 1e-3 below it alone: two decodes
        # of one grid, as the Spark measured it in s41-spark-ecf8-20261123T161419Z.
        run = self.drive("flip", source=FLIP)
        self.assertEqual((run["status"], run["failed"]), (0, []), run["said"][-3000:] + run["errors"][-2000:])
        record = json.loads((run["out"] / "demo_scorecard.json").read_text())
        self.assertEqual((record["decisions"]["joined"], record["decisions"]["agree"], record["decisions"]["other_input"],
                          record["decisions"]["flips_at_threshold"]), (4, 3, 1, 1))
        measured = json.loads((run["out"] / "comparison.json").read_text())["standalone"]
        flip, = measured["flips"]
        self.assertAlmostEqual(flip["margins"][0], 1e-3, places=9)
        self.assertAlmostEqual(flip["margins"][1], -1e-3, places=9)
        live, replayed = measured["positives"]["concurrent"], measured["positives"]["ai_only"]
        # One positive more beside the receiver, each count as it was published, each inside the bounds of the other.
        self.assertEqual(live[0] - replayed[0], 1)
        self.assertTrue(replayed[1] <= live[0] <= replayed[2] and live[1] <= replayed[0] <= live[2])
        beside = record["arms"]["concurrent"]["sensing"]["cusense_like"]
        alone = record["arms"]["ai_only"]["sensing"]["cusense_like"]
        self.assertGreaterEqual(min(beside["band"]["in_band"], alone["band"]["in_band"]), 1)
        positives = lambda sensing: sum(sensing["presence"]["windows"][side][name] for side, name in (  # noqa: E731
            ("target_present", "timely_positive"), ("target_present", "late_positive"), ("target_absent", "positive")))
        self.assertEqual(positives(beside) - positives(alone), 1)
        lines = (run["out"] / "grade.txt").read_text()
        self.assertIn("3 decide alike and 1 flip(s) lie at the threshold. No count of this gate asks two decodes for "
                      "equal decisions", lines)
        self.assertIn("each count lies inside the bounds of the other, and every flip of the record lies inside the band",
                      lines)
        # Without a band the same run fails the check of the band, and nothing else: the two counts differ, and
        # nothing says by how much they may.
        run = self.drive("no-band", settings=self.with_levels(threshold_band__logit=0.0), source=FLIP)
        self.assertEqual((run["status"], run["failed"]), (1, ["standalone band"]))
        self.assertIn("1 flip(s) of the record lie outside the band of 0.0", (run["out"] / "grade.txt").read_text())

    def test_setup_errors_leave_no_evidence(self):
        run = self.control("setup")
        for name, change, message in (
                ("no-field", lambda settings: settings.pop("expect"), "must be a integration-config/demo_scorecard/v1 object"),
                ("no-status", lambda settings: settings["service_levels"].pop("status"), "service levels are a"),
                ("other-map", lambda settings: settings["service_levels"].update(clock_map="ready_is_last_sample"),
                 "service_levels.clock_map places a sample by the release of its slot"),
                ("other-arms", lambda settings: settings["arms"].update(graded=["concurrent"]), "arms.graded names"),
                ("no-fault", lambda settings: settings["arms"].update(faults=[]), "arms.graded names"),
                ("tolerance", lambda settings: settings["expect"].update(read_back_tolerance_us=1.0),
                 "a value of expect is outside its range"),
                ("repetitions", lambda settings: settings["expect"].update(min_repetitions=0),
                 "a value of expect is outside its range")):
            with self.subTest(setup=name):
                settings = copy.deepcopy(self.settings)
                change(settings)
                made = self.drive(name, settings=settings, run=run)
                self.assertEqual(made["status"], 2, name)
                self.assertIn(message, made["errors"], name)
                self.assertFalse(made["out"].exists(), name)
        # A directory that holds no grade of the Sprint 4.1 driver is no run of it.
        empty = self.scratch / "empty"
        empty.mkdir()
        made = self.drive("no-run", run=empty)
        self.assertEqual(made["status"], 2)
        self.assertIn("holds no grade of the Sprint 4.1 driver: name the run directory of 'make accept-s4.1'", made["errors"])
        self.assertFalse(made["out"].exists())
        # A run with too few repetitions is evidence of a failed gate, not a setup error.
        settings = copy.deepcopy(self.settings)
        settings["expect"]["min_repetitions"] = 3
        made = self.drive("few", settings=settings, run=run)
        self.assertEqual((made["status"], made["failed"]), (1, ["reduce launches"] + AFTER_REDUCE))
        self.assertIn("the run holds fewer than 3 clean repetition(s) of dsp_only, capture_only, ai_only, concurrent",
                      (made["out"] / "grade.txt").read_text())

    def test_a_run_that_was_only_rehearsed_does_not_stand_in_without_being_named_a_rehearsal(self):
        # Without --rehearsal the control must be a run with a closed hardware gate: a rehearsed one is refused.
        made = self.drive("real", rehearsal=False)
        self.assertEqual((made["status"], made["failed"]), (1, ["control run"] + AFTER_CONTROL))
        self.assertEqual((made["grade"]["hardware_gate"], made["grade"]["rehearsal"]), ("open", False))
        # A run that Sprint 4.1 accepted on hardware closes the gate of this sprint when every check passes. The
        # copy below is such a run by its records only, which is all this gate reads of it.
        run = self.control("closed")
        edit(run / "grade.json", lambda grade: grade.update(hardware_gate="closed", rehearsal=False))
        edit(run / "mps_pacing.json", lambda record: record.update(rehearsal=False))
        made = self.drive("closed", run=run, rehearsal=False)
        self.assertEqual((made["status"], made["failed"]), (0, []), made["said"][-3000:] + made["errors"][-2000:])
        self.assertEqual((made["grade"]["hardware_gate"], made["grade"]["rehearsal"], made["grade"]["checks"]),
                         ("closed", False, CHECKS))
        # Beside a summary of its gate that does not end ACCEPTED, the same records are refused.
        (run / "summary.txt").write_text("FAIL  S4.1 mps daemon: no server\nSprint 4.1: NOT ACCEPTED\n")
        made = self.drive("not-accepted", run=run, rehearsal=False)
        self.assertEqual(made["failed"][0], "control run")
        self.assertIn("its gate did not end ACCEPTED on this DGX Spark", (made["out"] / "grade.txt").read_text())


if __name__ == "__main__":
    unittest.main()
