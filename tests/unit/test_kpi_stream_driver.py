"""Sprint 4.4 driver on stand-in controls (selector kpi_stream): python tests/unit/test_kpi_stream_driver.py

tests/integration/kpi_stream.py is the driver that make accept-s4.4 runs on the DGX Spark. Here
it runs as a rehearsal: the real runner, the real aggregator as a process of its own, the real
sense_host of the host twin, and the launcher double of the earlier sprints in place of the
receiver, on a stand-in for the accepted Sprint 4.3 run that the driver of that sprint produces
in the same rehearsal. A rehearsal grades every case and leaves the hardware gate open: this
host has no GPU, no MPS daemon and no receiver, so the GPU and MPS samplers are null with a
reason in every record, and nothing of it is a showing.

  * a rehearsal passes the seven cases: the pass and the loops beside the aggregator, the replay
    of the four deployments with kpi_parity.json, the inventory, the short passes of the impact
    case and the records;
  * a count of a scorecard that differs from the stream fails the parity of the replay and
    names the count with both values;
  * a stale record fails the feed, and a record without a sensing value fails the measurements;
  * the note of the impact case gives the difference of two arms beside the most that two
    passes of one arm differ by, on the medians of the first run of the gate on the Spark;
  * the driver refuses an output directory that exists, a run that is no Sprint 4.3 run and a
    configuration it cannot read, and a control that did not pass blocks every case behind it.

It needs cmake, a C++17 compiler, NumPy, PyTorch and pybind11, as the rehearsals of the earlier
sprints do, and skips without them.
"""

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

CASES = ("control", "test", "continuous", "replay", "inventory", "impact", "records")
CHECKS = 18
NAMES = ["dsp_only", "capture_only", "ai_only", "concurrent", "reference_runtime", "time_slicing", "consumer_exit",
         "consumer_restart"]
STAGE = CASE43 = S43_RUN = DRIVER = PROBLEM = ROOT_DIR = RUN = None


def setUpModule():
    global STAGE, CASE43, S43_RUN, DRIVER, PROBLEM, ROOT_DIR
    import test_advisor_demo_driver as stage
    STAGE = stage
    stage.setUpModule()
    PROBLEM = stage.PROBLEM
    if PROBLEM is not None:
        return
    # The stand-in for the accepted Sprint 4.3 run: the driver of that sprint on its own stand-in control, with
    # the pass and two loops, which is one wrap.
    CASE43 = stage.DriverTests("test_a_rehearsal_runs_the_pass_then_the_loops_and_leaves_the_hardware_gate_open")
    CASE43.setUp()
    settings = copy.deepcopy(CASE43.settings)
    settings["continuous"]["loops"] = 2
    settings["expect"].update(min_loops_after_warmup=1, min_wraps=1)
    made = CASE43.drive("accepted", settings=settings)
    assert made["status"] == 0, made["failed"]
    S43_RUN = made["out"]
    spec = importlib.util.spec_from_file_location("kpi_stream_driver", ROOT / "tests/integration/kpi_stream.py")
    DRIVER = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(DRIVER)
    ROOT_DIR = stage.ROOT_DIR.parent / "s44"
    ROOT_DIR.mkdir()


def tearDownModule():
    if RUN is not None:
        RUN["scratch"].cleanup()
    if CASE43 is not None:
        CASE43.doCleanups()
    if STAGE is not None:
        STAGE.tearDownModule()


def settings_of():
    """The configuration of the gate at the size of a rehearsal: three loops, and each arm of the impact case once."""
    settings = json.loads((ROOT / "configs/integration/kpi_stream.json").read_text(encoding="ascii"))
    settings["continuous"]["loops"] = 3
    settings["expect"]["min_loops_after_warmup"] = 2
    settings["impact"]["order"] = ["feed_on", "feed_off", "live_off"]
    return settings


def drive(scratch, name="out", settings=None, profile=None, extra=(), s43_run=None):
    """One run of the driver as a rehearsal, on the doubles of the Sprint 4.3 rehearsal."""
    out, config = Path(scratch) / name, Path(scratch) / f"{name}-config.json"
    settings = copy.deepcopy(settings or settings_of())
    path = Path(scratch) / f"{name}-profile.json"
    path.write_text(json.dumps(profile or CASE43.profile))
    settings["profile"] = str(path)
    config.write_text(json.dumps(settings))
    arguments = ["--config", str(config), "--s43-run", str(s43_run or S43_RUN), "--output-dir", str(out), "--rehearsal",
                 "--core-build", str(STAGE.STAGE.STAGE.BUILD), *extra]
    said, errors, status = io.StringIO(), io.StringIO(), None
    with CASE43.doubles(), contextlib.redirect_stdout(said), contextlib.redirect_stderr(errors):
        try:
            status = DRIVER.main(arguments)
        except SystemExit as stop:
            status = stop.code
    made = {"status": status, "out": out, "said": said.getvalue(), "errors": errors.getvalue(), "grade": None,
            "failed": None}
    if (out / "grade.json").is_file():
        made["grade"] = json.loads((out / "grade.json").read_text())
        made["failed"] = [f"{item['case']} {item['check']}: {item['detail']}" for item in made["grade"]["results"]
                          if not item["passed"]]
    return made


def passing():
    """The one rehearsal that passes: every case of this module reads it or a copy of a part of it."""
    global RUN
    if RUN is None:
        scratch = tempfile.TemporaryDirectory(dir=ROOT_DIR)
        RUN = dict(drive(scratch.name), scratch=scratch)
    return RUN


class Arguments:
    """What a case of the driver reads of its command line."""
    rehearsal, loops, adapter_build, core_build, s43_run = True, None, None, None, None


class Passes:
    """The short passes of a recorded session in place of deployments: no process runs.

    deploy() leaves what the impact case reads of a pass: the scorecard of each scenario with the
    median it had in that pass, and what the deployment was prepared with.
    """

    def __init__(self, out, config, service, boundary, failing=()):
        self.out, self.config, self.bundles = Path(out), config, {}
        self.service, self.boundary, self.failing, self.passes = service, boundary, failing, 0

    def deploy(self, name, extra):
        arm, position = name.split("-", 1)[1], self.passes
        self.passes += 1
        if arm in self.failing:
            return 1
        visits = []
        for scenario in self.config["impact"]["scenarios"]:
            card = {"radio": {"backends": {"cuda": {"service": {"p50_us": self.service[scenario][position], "p99_us": 250.0,
                                                                "count": 960},
                                                    "outcomes": {"decoded": 960}, "scheduled": 960}},
                              "jobs": {"within_allowance": {"numerator": 960, "denominator": 960}, "states": {"skipped": 0}}}}
            if scenario in self.boundary:
                times = {"p50_us": self.boundary[scenario][position], "p99_us": 400.0, "count": 320}
                card["sensing"] = {"cusense_like": {"windows": {"states": {"timely": 320}, "eligible": 320},
                                                    "latency": {"sensor_boundary": times, "post_window": times,
                                                                "first_sample_to_decision": times}}}
            where = self.out / name / "loops/0000" / scenario
            where.mkdir(parents=True)
            (where / DRIVER.dep.CARD_FILE).write_text(json.dumps(card))
            visits.append({"scenario": scenario, "directory": f"loops/0000/{scenario}", "verdict": "functions",
                           "first_failed": None})
        self.bundles[name] = types.SimpleNamespace(
            manifest={}, directory=self.out / name, ended=lambda: visits,
            start={"prepared": {"kpi": {"aggregator": arm == "feed_on"}, "live_decisions": arm != "live_off"}})
        return 0


class DriverTests(unittest.TestCase):
    def setUp(self):
        if PROBLEM is not None:
            self.skipTest(PROBLEM)
        scratch = tempfile.TemporaryDirectory(dir=ROOT_DIR)
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def test_a_rehearsal_grades_every_case_and_leaves_the_hardware_gate_open(self):
        run = passing()
        self.assertEqual(run["status"], 0, run["said"][-6000:] + run["errors"][-2000:])
        grade, out = run["grade"], run["out"]
        self.assertEqual((grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks"], grade["checks_failed"],
                          grade["rehearsal"], grade["feed_status"], grade["loops"]),
                         ("pass", 7, 7, CHECKS, 0, True, "proposed", 3))
        self.assertTrue(grade["hardware_gate"].startswith("open: a rehearsal runs no receiver"))
        self.assertEqual((grade["operations"], grade["exit_statuses"], grade["not_built"]),
                         (["test", "continuous"], {"test": 0, "continuous": 0, "impact/00-feed_on": 0,
                                                   "impact/01-feed_off": 0, "impact/02-live_off": 0},
                          {"page": "S4.5 live_gui"}))
        self.assertEqual(tuple(dict.fromkeys(item["case"] for item in grade["results"])), CASES)
        lines = (out / "grade.txt").read_text()
        self.assertEqual(lines.count("PASS  S4.4 "), CHECKS)
        self.assertNotIn("FAIL  ", lines)
        for text in (
                "S4.4 control run: the Sprint 4.3 driver graded accepted as pass, 8 of 8 cases",
                "it archived the deployments continuous, test with 24 scorecards of a visit, 2 of them beside an "
                "aggregator: this gate replays them; rehearsal: a rehearsed run stands in for an accepted one",
                "declares the feed of a deployment (proposed): the aggregator runs beside every deployment, appends a "
                "record every 0.5 s, which is the aggregation window of the page, holds a value of a finished visit for "
                "180 s at most, calls a sampler that delivered stopped after 5 s, and joins the counts that need the "
                "truth of the entries for finished_visits; a deployment declares 30 s for a transition and 120 s for a "
                "visit (proposed); the list holds 8 scenarios, and the continuous deployment of this gate runs 3 loops, "
                "2 after the warm-up",
                "python scripts/run_demo.py --operation test launched 8 visits beside the aggregator, every scenario of "
                "the list exactly once and in list order, and ended with status 0: each of 8 scenarios passed the "
                "checks launch, streams, reconciled, recount, kpi, and the check kpi of each compared its scorecard "
                "with a record that the aggregator wrote into kpi.jsonl while the deployment ran",
                "The last record is the only one of the phase ended: it holds the verdict of every scenario, "
                + ", ".join(f"{name} functions" for name in NAMES) + ", as the manifest of the deployment does, and a "
                "reader waits for nothing behind it",
                "S4.4 test parity: for each of 8 visits the live stream holds every integer count of its scorecard",
                "python scripts/run_demo.py --loops 3 ran 24 visits beside the aggregator: every scenario in list order "
                "in each of 3 loops, 2 after the warm-up, with 2 wrap(s) from the last scenario to the first",
                "S4.4 continuous feed: no record of the feed is stale:",
                "against 180 s declared; the longest transition, from the end of one schedule to the start of the next "
                "as the feed saw them, took ",
                "against 30 s; the longest visit ",
                "S4.4 continuous measurements: from the end of the first visit on every record holds a radio value, and "
                "from record ",
                "holds a measured value with its sample count for the radio and for every sensing branch of the list "
                "(radio since 0000/dsp_only; sensing.cusense_like since 0000/ai_only; sensing.delay_doppler since "
                "0000/concurrent), through every transition and through 2 wrap(s)",
                "S4.4 continuous counts: the stream counts what the scorecards count: for each of 24 visits every "
                "integer of its scorecard",
                "since the start the sum of all 24 scorecards",
                "Every visit has one record with its counts and one with its verdict: none is counted twice",
                "S4.4 continuous kinds: a record names the kind of each value.",
                "the sensor of the 6 fault visits was ended while the receiver ran, and the 1 to 1 decisions it had "
                "published are in the stream and in no decision file",
                "python -m ocudu_cuda_isac.telemetry --replay derived the stream of each of 4 finished deployments "
                "without hardware, on its recorded times and into a file of its own: test ",
                "kpi_parity.json has one entry per visit, 56: for each of the 32 visits of this gate the live stream, "
                "the replayed stream and the scorecard hold the same integer counts",
                "and for each of the 24 visits of the Sprint 4.3 run the replayed stream and the scorecard do, as the "
                "live stream of 24 of them does. The stream, the scorecard and the second reduction are three counts "
                "that share no code",
                "have the names, sizes and modification times they had before the replays",
                "A deployment of this gate holds the files of a deployment of Sprint 4.3 and two more at most: "
                "kpi.jsonl, the one file of the aggregator, and kpi.log",
                "S4.4 inventory process: the aggregator is neither an MPS client nor a GPU compute process: in the "
                "deployment test it was the process ",
                "CUDA_VISIBLE_DEVICES was the empty string for it, so no CUDA context can exist in it, and its last "
                "record says that it maps no CUDA library",
                "S4.4 inventory cost: the CPU cost of the aggregator is archived in the last record of each stream, "
                "recorded and not graded: test ",
                "S4.4 impact arms: 3 short passes of dsp_only, concurrent ran in one session in the order feed_on, "
                "feed_off, live_off",
                "S4.4 records record: kpi_stream.json holds the feed of both deployments"):
            self.assertIn(text, lines, text)
        self.assertEqual(lines.count("NOTE  S4.4 continuous rehearsal: this host has no GPU and no MPS daemon"), 1)
        self.assertEqual(lines.count("NOTE  S4.4 impact recorded and not graded, 1 pass(es) per arm, in us and in records: "
                                     "dsp_only: PUSCH service, median in us, aggregator on 250.0, off 250.0, and without "
                                     "the live file 250.0; feed_on against feed_off +0.0 in the mean, and no arm ran "
                                     "twice, so no two passes of one arm are compared"), 1)
        self.assertIn("concurrent: the ring of the estimates, with the live file and without it: deepest 0 against 0 "
                      "records, dropped for lack of a free record 0 against 0, reclaimed 0 against 0", lines)
        # ---- The streams of the two deployments, as a reader of the page will find them.
        kpi = DRIVER.kpi
        once, loop = kpi.open_stream(out / "test/kpi.jsonl"), kpi.open_stream(out / "continuous/kpi.jsonl")
        self.assertEqual((once.problems, loop.problems), ([], []))
        self.assertEqual(({record["operation"] for record in once.records}, {record["operation"] for record in loop.records},
                          {record["state"] for record in once.records + loop.records}),
                         ({"test"}, {"continuous"}, {"live"}))
        self.assertEqual(([row["scenario"] for row in once.ended["verdicts"]], once.ended["visits"]["counted"],
                          loop.ended["visits"], loop.ended["feed"]["faults"]),
                         (NAMES, 8, {"started": 24, "counted": 24, "functions": 24, "fails": 0, "interrupted": 0,
                                     "not_reduced": 0}, 0))
        first = loop.records[0]
        self.assertEqual(([item["name"] for item in first["axes"]["scenarios"]], first["axes"]["feed"],
                          first["axes"]["rehearsal"], first["axes"]["registry"]["model"]),
                         (NAMES, kpi.DEFAULT_SETTINGS, True, "cusense_cnn"))
        # A visit of the fault scenario shows the decisions of the sensor that was ended, from its live file.
        gone = loop.judged["0001/consumer_exit"]
        self.assertEqual((gone["counted"], gone["live_decisions"], gone["verdict"]), (True, 1, "functions"))
        # Its sensor left no decision file: the scorecard and the stream count every window of the branch as missing.
        counts = loop.reduced["0001/consumer_exit"]["counts"]
        self.assertEqual((counts["sensing.cusense_like.lines"], counts["sensing.cusense_like.windows.missing"],
                          counts["sensing.cusense_like.windows.eligible"]), (0, 4, 4))
        # The radio of the standalone replay is off, and shows the visit of the receiver before it.
        alone = [record for record in loop.records if (record["scenario"] or {}).get("name") == "ai_only" and record["loop"]]
        self.assertTrue(alone and all(record["radio"]["kind"] == "off" and record["radio"]["scenario"] == "capture_only"
                                      for record in alone))
        # ---- The record of the card and the parity of every visit.
        record = json.loads((out / "kpi_stream.json").read_text())
        self.assertEqual((record["schema"], record["graded"], record["rehearsal"], record["record_schema"],
                          sorted(record["streams"]), record["parity"]["equal"], record["parity"]["visits"],
                          record["parity"]["of_this_gate"], record["parity"]["with_live_stream"], len(record["open"])),
                         ("kpi-stream/v1", False, True, "kpi/v1", ["continuous", "test"], True, 56, 32, 56, 4))
        self.assertEqual((record["continuous"]["feed"]["faults"], record["continuous"]["feed"]["stale_records"],
                          record["continuous"]["feed"]["feed_max_age_s"], record["continuous"]["feed"]["transition_max_s"],
                          record["continuous"]["measurements"]["lacking"]), (0, 0, 180, 30.0, []))
        self.assertLess(record["continuous"]["feed"]["largest_age_s"], 180)
        self.assertLess(record["continuous"]["feed"]["largest_transition_s"], 30)
        parity = json.loads((out / "kpi_parity.json").read_text())
        self.assertEqual((parity["schema"], parity["equal"], len(parity["entries"]), parity["problems"]),
                         ("kpi-parity/v1", True, 56, []))
        # (The stand-in for the Sprint 4.3 run was rehearsed behind this sprint, so its deployments have a stream.)
        self.assertEqual({(item["deployment"], item["live"] is not None) for item in parity["entries"]},
                         {("test", True), ("continuous", True), ("s43-test", True), ("s43-continuous", True)})
        mine = [item for item in parity["entries"] if item["deployment"] == "continuous" and item["scenario"] == "concurrent"]
        self.assertEqual([(item["equal"], item["live_equals_replay"], item["live"]["names"] == item["scorecard"],
                           item["replay"]["names"] == item["scorecard"]) for item in mine], [(True, True, True, True)] * 3)
        # ---- The aggregator: a process of its own, off the GPU, with its cost.
        process = record["inventory"]["processes"]["continuous"]
        cost = record["inventory"]["cost"]["continuous"]
        self.assertEqual((process["pid"], cost["cuda_visible_devices"], cost["maps_cuda"], process["clients"]),
                         (cost["pid"], "", False, [4701, 4703]))
        self.assertNotIn(process["pid"], process["clients"] + process["compute"] + process["launched"])
        self.assertGreater(cost["records"], 20)
        # ---- The arms of the impact case: what each ran with, and the figures of each scenario.
        arms = record["impact"]["arms"]
        self.assertEqual((sorted(arms), record["impact"]["order"], arms["feed_on"]["runs"]),
                         (["feed_off", "feed_on", "live_off"], ["feed_on", "feed_off", "live_off"], ["impact/00-feed_on"]))
        self.assertEqual([(item["scenario"], item["figure"], item["arms"], item["difference"], item["spread"])
                          for item in record["impact"]["comparisons"]],
                         [("dsp_only", "radio.service_us.p50", ["feed_on", "feed_off"], 0.0, None),
                          ("concurrent", "radio.service_us.p50", ["feed_on", "feed_off"], 0.0, None),
                          ("concurrent", "sensing.boundary_us.p50", ["feed_off", "live_off"], 0.0, None),
                          ("concurrent", "sensing.boundary_us.p50", ["feed_on", "feed_off"], 0.0, None)])
        figures = arms["live_off"]["by_scenario"]["concurrent"][0]
        self.assertEqual((figures["radio"]["decoded"], figures["radio"]["service_us"]["p50"], figures["sensing"]["windows"],
                          figures["ring"]["dropped"], figures["ring"]["max_depth"]), ([12, 12], 250.0, [4, 4], 0, 0))
        self.assertTrue((out / "impact/00-feed_on/kpi.jsonl").is_file())
        self.assertFalse((out / "impact/01-feed_off/kpi.jsonl").exists())
        self.assertFalse((out / "impact/02-live_off/loops/0000/concurrent/live").exists())
        off = json.loads((out / "impact/01-feed_off/loops/0000/concurrent/visit.json").read_text())["checks"][-1]
        self.assertEqual(off["state"], "passed")
        self.assertIn("derived in this process from the files of the visit, as a replay derives them: the aggregator of "
                      "this deployment is off", off["detail"])
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual((manifest["schema"], manifest["files"], sorted(manifest["stream_sha256"])),
                         ("integration-manifest/kpi_stream/v1",
                          ["kpi_stream.json", "kpi_parity.json", "grade.json", "grade.txt", "comparison.json"],
                          ["__init__.py", "__main__.py", "aggregator.py", "feed.py", "follow.py", "kpi.py", "samplers.py",
                           "visit.py"]))

    def adopted(self, name="continuous"):
        """A copy of one deployment of the passing rehearsal, in a setup of the driver that holds nothing else."""
        run = passing()
        self.assertEqual(run["status"], 0, run["said"][-3000:])
        where = self.scratch / "out" / name
        shutil.copytree(run["out"] / name, where, symlinks=True)
        arguments = Arguments()
        setup = DRIVER.Setup(json.loads((run["out"].parent / "out-config.json").read_text()), self.scratch / "out", arguments)
        setup.profile = json.loads(Path(setup.config["profile"]).read_text())
        _, setup.scenarios, setup.bounds, _ = DRIVER.dep.of_profile(setup.profile)
        setup.adopt(name, where)
        return setup, where

    def test_a_count_that_disagrees_with_the_scorecard_fails_the_gate(self):
        setup, where = self.adopted()
        card = where / "loops/0001/concurrent/scorecard.json"
        changed = json.loads(card.read_text())
        changed["counts"]["radio.tb.cuda.decoded"] -= 1
        card.write_text(json.dumps(changed))
        grader = DRIVER.Grade()
        with contextlib.redirect_stdout(io.StringIO()):
            DRIVER.run_replay(setup, grader)
        results = {item["check"]: item for item in grader.results}
        self.assertEqual((results["streams"]["passed"], results["parity"]["passed"]), (False, False))
        self.assertIn("continuous 0001/concurrent, live stream: radio.tb.cuda.decoded: 12 in the stream against 11 in the "
                      "scorecard", results["parity"]["detail"])
        self.assertIn("python -m ocudu_cuda_isac.telemetry --verify ended with status 1: Problem: 0001/concurrent: "
                      "radio.tb.cuda.decoded: 12 in the stream against 11 in the scorecard", results["streams"]["detail"])
        parity = json.loads((setup.out / "kpi_parity.json").read_text())
        wrong = [item for item in parity["entries"] if not item["equal"]]
        self.assertEqual((parity["equal"], [item["visit"] for item in wrong], wrong[0]["live_equals_replay"],
                          wrong[0]["replay"]["differing"]),
                         (False, ["0001/concurrent"], True,
                          ["radio.tb.cuda.decoded: 12 in the stream against 11 in the scorecard"]))
        # The sums of the deployment are no longer those of its scorecards either.
        stream = setup.streams["continuous"]
        self.assertEqual(DRIVER.sums_problems(where, stream)[0], [
            "the counts since the start of the deployment are not the sum of its scorecards",
            "the counts of a loop are not the sum of the scorecards of its visits"])

    def test_a_control_of_before_the_stream_has_no_live_stream_and_is_replayed(self):
        # The run that Sprint 4.3 accepted was archived before the aggregator existed: its deployments hold no
        # stream. A replay is the only stream of them, and it has to hold the counts of their scorecards.
        setup, where = self.adopted()
        old = self.scratch / "s43"
        shutil.copytree(S43_RUN, old, symlinks=True)
        for path in list(old.rglob("kpi.jsonl")) + list(old.rglob("kpi.log")):
            path.unlink()
        setup.archived = {key: old / key for key in ("test", "continuous")}
        grader = DRIVER.Grade()
        with contextlib.redirect_stdout(io.StringIO()):
            measured = DRIVER.run_replay(setup, grader)
        results = {item["check"]: item for item in grader.results}
        self.assertEqual({key: item["passed"] for key, item in results.items()},
                         {"streams": True, "parity": True, "read_only": True}, [item["detail"] for item in grader.results])
        self.assertIn("s43-continuous, s43-test ran before the stream existed: a replay is the only stream of them",
                      results["streams"]["detail"])
        self.assertIn("and for each of the 24 visits of the Sprint 4.3 run the replayed stream and the scorecard do. The "
                      "stream, the scorecard and the second reduction are three counts that share no code",
                      results["parity"]["detail"])
        parity = json.loads((setup.out / "kpi_parity.json").read_text())
        self.assertEqual((parity["equal"], parity["visits"], parity["of_this_gate"], parity["with_live_stream"],
                          measured["equal"]), (True, 48, 24, 24, True))
        theirs = [item for item in parity["entries"] if item["deployment"] == "s43-continuous"]
        self.assertEqual((len(theirs), {item["live"] for item in theirs}, {item["live_equals_replay"] for item in theirs},
                          {item["equal"] for item in theirs}, {item["replay"]["names"] == item["scorecard"] for item in theirs}),
                         (16, {None}, {None}, {True}, {True}))
        # The replayed stream of a deployment of before the stream names no setting of a feed: the defaults stand in.
        replayed = DRIVER.kpi.open_stream(setup.out / "replay/s43-continuous.jsonl")
        self.assertEqual((replayed.problems, replayed.records[0]["axes"]["feed"], {item["source"] for item in replayed.records}),
                         ([], DRIVER.kpi.DEFAULT_SETTINGS, {"replay"}))

    def test_a_fault_of_the_feed_and_a_record_without_a_measurement_fail_the_gate(self):
        setup, where = self.adopted()
        kpi = DRIVER.kpi
        stream = setup.streams["continuous"]
        facts = DRIVER.feed_facts(stream)
        self.assertEqual((DRIVER.feed_problems(facts), facts["stale_records"], facts["ended"]), ([], 0, "manifest"))
        found = DRIVER.measurements(stream, 1)
        self.assertEqual((found["groups"], found["lacking"], found["radio_from_seq"] == found["first_verdict_seq"],
                          found["wraps_behind"]), (["radio", "sensing.cusense_like", "sensing.delay_doppler"], [], True, 2))
        self.assertLessEqual(found["complete_from_seq"], found["end_of_warmup_seq"])
        # ---- One record is stale: a transition that passed its bound, counted once.
        lines = [json.loads(text) for text in (where / "kpi.jsonl").read_text().splitlines()]
        at = found["complete_from_seq"] + 3
        lines[at].update(state="stale", stale=[{"fault": "transition", "subject": lines[at]["visit"],
                                                "detail": "no schedule has started 30.5 s after the one before ended"}])
        for line in lines[at:]:
            line["feed"].update(faults=1)
            line["feed"]["by_fault"]["transition"] = 1
        lines[-1]["ended"]["feed"].update(faults=1, by_fault=lines[-1]["feed"]["by_fault"])
        (self.scratch / "stale.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        stale = kpi.open_stream(self.scratch / "stale.jsonl")
        self.assertEqual(stale.problems, [])
        problems = DRIVER.feed_problems(DRIVER.feed_facts(stale))
        self.assertEqual(len(problems), 2)
        self.assertIn(f"1 record(s) are stale, first record {at}: transition, no schedule has started 30.5 s", problems[0])
        self.assertIn('the feed counted 1 fault(s): {"feed_age": 0, "sampler": 0, "transition": 1, "visit_duration": 0}',
                      problems[1])
        # ---- One record behind the first complete one shows no value of a sensing branch.
        lines = [json.loads(text) for text in (where / "kpi.jsonl").read_text().splitlines()]
        lines[at]["sensing"]["delay_doppler"].update(value=None, visit=None, scenario=None, age_s=None,
                                                     reason="nothing was measured")
        (self.scratch / "empty.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        self.assertEqual(DRIVER.measurements(kpi.open_stream(self.scratch / "empty.jsonl"), 1)["lacking"], [at])
        # ---- A stream that did not end with its deployment is no clean feed.
        (self.scratch / "cut.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines[:-1]))
        self.assertEqual(DRIVER.feed_problems(DRIVER.feed_facts(kpi.open_stream(self.scratch / "cut.jsonl"))),
                         ["the stream ended by None and not with the manifest of its deployment"])
        # ---- A value that is marked off while its scenario produces the stream is named.
        shown = DRIVER.kinds(stream, setup.bundles["continuous"].start)
        self.assertEqual((shown["wrong"], sorted(shown["off_from"])),
                         ([], ["ai_only", "capture_only", "consumer_exit", "consumer_restart", "dsp_only",
                               "reference_runtime"]))
        # The sensor of a fault scenario is ended: its cuSense-like values are those of the scenario before it. The
        # standalone replay has no delay-Doppler branch and shows that of the last scenario of the loop before.
        self.assertEqual((shown["off_from"]["consumer_exit"], shown["off_from"]["ai_only"]),
                         (["time_slicing"], ["consumer_restart"]))

    def test_the_driver_refuses_what_it_cannot_grade(self):
        scratch = self.scratch
        (scratch / "exists").mkdir()
        run = drive(scratch, "exists")
        self.assertEqual(run["status"], 2)
        self.assertIn("already exists. Evidence is never overwritten.", run["errors"])
        (scratch / "empty").mkdir()
        run = drive(scratch, "none", s43_run=scratch / "empty")
        self.assertEqual(run["status"], 2)
        self.assertIn("holds no grade of the Sprint 4.3 driver: name the run directory of 'make accept-s4.3'", run["errors"])
        for change, message in ((lambda made: made["impact"].update(order=["feed_on", "page_on"]), "impact.order lists"),
                                (lambda made: made.update(selector="advisor_demo"), "integration-config/kpi_stream/v1"),
                                (lambda made: made["continuous"].update(loops=1), "has no loop after its warm-up"),
                                (lambda made: made["expect"].pop("cadence_hz"), "and expect: cadence_hz")):
            settings = settings_of()
            change(settings)
            run = drive(scratch, "refused", settings=settings)
            self.assertEqual(run["status"], 2, message)
            self.assertIn(message, run["errors"])
            self.assertFalse((scratch / "refused").exists())
        # A control that did not pass blocks every case behind it, and nothing is deployed.
        failed = scratch / "s43-failed"
        shutil.copytree(S43_RUN, failed, ignore=shutil.ignore_patterns("loops", "plans", "evaluation", "impact"))
        grade = json.loads((failed / "grade.json").read_text())
        grade["judgment"] = "fail"
        (failed / "grade.json").write_text(json.dumps(grade))
        run = drive(scratch, "blocked", s43_run=failed)
        self.assertEqual((run["status"], run["grade"]["judgment"], run["grade"]["cases_passed"],
                          sorted(path.name for path in (scratch / "blocked").iterdir())),
                         (1, "fail", 0, ["comparison.json", "grade.json", "grade.txt", "manifest.json"]))
        self.assertIn("holds no Sprint 4.3 run that is graded pass with a closed gate", run["failed"][0])
        self.assertEqual(len(run["failed"]), 7)

    def test_the_impact_note_gives_a_difference_beside_what_one_arm_differs_from_itself(self):
        # The medians of the six short passes of the first run of this gate on the Spark, in the order they ran:
        # feed_on, feed_off, live_off, live_off, feed_off, feed_on.
        config = json.loads((ROOT / "configs/integration/kpi_stream.json").read_text(encoding="ascii"))
        setup = Passes(self.scratch / "out", config,
                       {"dsp_only": [192.56, 185.22, 184.58, 192.80, 184.64, 193.91],
                        "concurrent": [193.07, 190.18, 192.64, 192.59, 191.59, 190.34]},
                       {"concurrent": [151.3, 152.5, 154.1, 153.5, 156.2, 152.0]})
        grader = DRIVER.Grade()
        with contextlib.redirect_stdout(io.StringIO()):
            measured = DRIVER.run_impact(setup, grader)
        self.assertEqual((setup.passes, [item["passed"] for item in grader.results]), (6, [True]))
        note = grader.lines[-1]
        self.assertTrue(note.startswith("NOTE  S4.4 impact recorded and not graded, 2 pass(es) per arm"), note)
        # dsp_only starts no sensor, so feed_off and live_off ran one configuration, and its two passes without the
        # live file are 8.2 us apart. The aggregator on against off is 8.3 us: read by itself that is a cost of the
        # aggregator, and beside the 8.2 us it is what the session moved without any change.
        self.assertIn("dsp_only: PUSCH service, median in us, aggregator on 192.6 and 193.9, off 185.2 and 184.6, and "
                      "without the live file 184.6 and 192.8; feed_on against feed_off +8.3 in the mean, and two passes of "
                      "one arm differ by up to 8.2. ", note)
        self.assertIn("concurrent: PUSCH service, median in us, aggregator on 193.1 and 190.3, off 190.2 and 191.6, and "
                      "without the live file 192.6 and 192.6; feed_on against feed_off +0.8 in the mean, and two passes of "
                      "one arm differ by up to 2.7. ", note)
        self.assertRegex(note, r"concurrent: cuSense boundary, median in us, with the live file 152\.5 and 156\.2 and "
                               r"without it 154\.1 and 153\.5; beside the aggregator 151\.3 and 152\.0; feed_off against "
                               r"live_off \+0\.[56] in the mean, feed_on against feed_off -2\.7 in the mean, and two passes "
                               r"of one arm differ by up to 3\.7\. ")
        self.assertTrue(note.endswith("Two passes of one arm bound what a session moves by itself: a difference between "
                                      "two arms that is no larger is not resolved by these passes"), note[-200:])
        found = {(item["scenario"], item["figure"], tuple(item["arms"])): item for item in measured["comparisons"]}
        self.assertEqual(len(found), 4)
        for key, difference, spread in ((("dsp_only", "radio.service_us.p50", ("feed_on", "feed_off")), 8.305, 8.22),
                                        (("concurrent", "radio.service_us.p50", ("feed_on", "feed_off")), 0.82, 2.73),
                                        (("concurrent", "sensing.boundary_us.p50", ("feed_off", "live_off")), 0.55, 3.7),
                                        (("concurrent", "sensing.boundary_us.p50", ("feed_on", "feed_off")), -2.7, 3.7)):
            self.assertEqual(found[key]["unit"], "us")
            self.assertAlmostEqual(found[key]["difference"], difference, places=6, msg=key)
            self.assertAlmostEqual(found[key]["spread"], spread, places=6, msg=key)
        # One pass per arm, as a rehearsal runs them, compares no two passes of one arm, and says so.
        once = dict(config, impact=dict(config["impact"], order=["feed_on", "feed_off", "live_off"]))
        short, grader = Passes(self.scratch / "once", once, setup.service, {}), DRIVER.Grade()
        with contextlib.redirect_stdout(io.StringIO()):
            measured = DRIVER.run_impact(short, grader)
        self.assertIn("feed_on against feed_off +7.3 in the mean, and no arm ran twice, so no two passes of one arm are "
                      "compared", grader.lines[-1])
        self.assertNotIn("cuSense boundary", grader.lines[-1])
        self.assertEqual([item["spread"] for item in measured["comparisons"]], [None, None])
        # An arm whose passes failed has no figure, which is no difference of zero: the case fails and says which.
        lost, grader = Passes(self.scratch / "lost", config, setup.service, setup.boundary, ("feed_off",)), DRIVER.Grade()
        with contextlib.redirect_stdout(io.StringIO()):
            measured = DRIVER.run_impact(lost, grader)
        self.assertEqual((grader.results[0]["passed"], grader.results[0]["detail"]),
                         (False, "impact/01-feed_off: the pass ended with status 1; impact/04-feed_off: the pass ended "
                                 "with status 1"))
        self.assertIn("feed_on against feed_off without a figure, and two passes of one arm differ by up to 8.2",
                      grader.lines[-1])
        self.assertEqual(measured["comparisons"], [])

    def test_the_configuration_of_the_gate_names_the_loops_and_the_arms(self):
        config = DRIVER.load_config(ROOT / "configs/integration/kpi_stream.json")
        self.assertEqual((config["schema"], config["selector"], config["profile"], config["control"], config["continuous"],
                          config["expect"]),
                         ("integration-config/kpi_stream/v1", "kpi_stream", "experiments/demo/profile.json",
                          {"advisor_demo": "advisor_demo"}, {"loops": 4},
                          {"min_loops_after_warmup": 3, "min_wraps": 2, "cadence_hz": 2}))
        # Every arm twice in one session, mirrored, so that a drift of the session lies on both sides of a difference.
        self.assertEqual((config["impact"]["scenarios"], config["impact"]["order"]),
                         (["dsp_only", "concurrent"], ["feed_on", "feed_off", "live_off", "live_off", "feed_off", "feed_on"]))
        self.assertEqual(DRIVER.ARMS, {"feed_on": ("--kpi", "on", "--live", "on"), "feed_off": ("--kpi", "off", "--live", "on"),
                                       "live_off": ("--kpi", "off", "--live", "off")})
        profile = json.loads((ROOT / config["profile"]).read_text(encoding="ascii"))
        self.assertEqual(config["continuous"]["loops"],
                         profile["deployment"]["warmup_loops"] + profile["deployment"]["graded_loops"])
        self.assertEqual(profile["kpi_stream"]["cadence_hz"], config["expect"]["cadence_hz"])


if __name__ == "__main__":
    unittest.main()
