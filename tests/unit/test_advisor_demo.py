"""Sprint 4.3 unit gate (selector advisor_demo): python tests/unit/test_advisor_demo.py

The demonstration is deployed on one ordered list of scenarios in one of two operations, by one
runner. This gate checks the deployment on a fake launcher and a fake clock, with a known answer
for every count, and needs the standard library only:

  * "test" launches every scenario exactly once, in list order, and ends with status 0. With the
    second scenario failing it still launches the third, names the second with its first failed
    check and ends with status 1;
  * "continuous" with two loops launches six visits of three scenarios in the order 0, 1, 2, 0,
    1, 2 under the loops 0 and 1: the visit after the last scenario is the first scenario. With
    no flag the operation is continuous;
  * both operations are one loop: no statement compares the name of an operation, and a visit is
    given the same ticket in both;
  * no two visits share a directory, and a deployment directory that exists is refused;
  * a list with two entries of equal axes and episodes, an entry without a name and an unknown
    operation are refused before a process starts;
  * a stop during the second visit lets it end and starts no third one. An interrupt leaves the
    first visit complete and the second interrupted and in no count;
  * three consecutive failed visits end a deployment whose limit is three;
  * a visit of a loop that was pruned keeps its scorecard and names the hashes of what was
    removed, and a graded loop keeps every raw record;
  * a synthetic bundle with complete absent decisions on the thresholds passes with 8 of 10
    timely present positives, 2 of 10 absent alerts and 99 of 100 radio jobs within allowance.
    Flipping one of the limiting outcomes makes its gate fail;
  * a missing control, an unknown model and inconsistent run IDs are rejected;
  * replaying a finished bundle reproduces every scorecard without hardware;
  * every check of a verdict passes or fails: Sprint 4.4 built the last one, kpi, and none may be
    reported as not built any more; a proposed level grades nothing, and no held-out episode is
    read under proposed levels;
  * the tree: the files of the sprint are ASCII, the first list of the profile is what Sprint 4.1
    accepted, and the runner launches and reduces a visit with the code of the accepted gates.
"""

import contextlib
import copy
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import advisor_demo_double as double  # noqa: E402
import run_demo  # noqa: E402
from ocudu_cuda_isac.evaluation import demo  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402
from ocudu_cuda_isac.evaluation import recount  # noqa: E402
from ocudu_cuda_isac.evaluation.deployment import DeploymentError  # noqa: E402

NAMES = ["dsp_only", "capture_only", "concurrent"]


class Case(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.clock = double.Clock()

    def deploy(self, operation="test", name="demo", plan=None, scenarios=None, limits=None, bench=None, **options):
        """Run one deployment on the double. Returns (manifest, bench, deployment, lines)."""
        bench = bench or double.Bench(self.clock, plan)
        lines = []
        deployment = dep.Deployment(self.scratch / name, operation, scenarios or double.three(), limits or double.bounds(),
                                    bench, self.clock, announce=lines.append, **options)
        bench.deployment = deployment
        return deployment.run(), bench, deployment, lines

    def order(self, bench):
        return [(ticket["loop"], ticket["scenario"]) for ticket in bench.tickets]


class OperationTests(Case):
    def test_test_launches_every_scenario_once_in_list_order_and_ends_with_status_0(self):
        manifest, bench, _, lines = self.deploy("test")
        self.assertEqual(self.order(bench), [(0, name) for name in NAMES])
        self.assertEqual((manifest["operation"], manifest["ended"], manifest["exit_status"]), ("test", "test", 0))
        self.assertEqual((manifest["visits"]["launched"], manifest["visits"]["functions"], manifest["visits"]["fails"],
                          manifest["loops"]["complete"], manifest["loops"]["warmup"], manifest["loops"]["wraps"]),
                         (3, 3, 0, 1, 0, 0))
        # One verdict per scenario, and a pass is no loop that warms the host or that a gate reads.
        self.assertEqual([(row["scenario"], row["verdict"], row["first_failed"]) for row in manifest["scenarios"]],
                         [(name, "functions", None) for name in NAMES])
        self.assertEqual([(ticket["warmup"], ticket["graded_loop"]) for ticket in bench.tickets], [(False, False)] * 3)
        self.assertEqual((bench.prepared, bench.closed), (1, 1))
        self.assertIn("operation test, 3 scenario(s) per loop (dsp_only, capture_only, concurrent), one pass", lines[0])
        self.assertIn("every scenario of the pass ran once; 3 visit(s) counted, 3 function, 0 fail, 0 interrupted; exit "
                      "status 0", lines[-1])

    def test_a_scenario_that_fails_does_not_stop_the_pass_and_is_named_with_its_first_failed_check(self):
        manifest, bench, _, lines = self.deploy("test", plan={"capture_only": "fail:streams"})
        self.assertEqual(self.order(bench), [(0, name) for name in NAMES])
        self.assertEqual((manifest["exit_status"], manifest["visits"]["functions"], manifest["visits"]["fails"]), (1, 2, 1))
        rows = {row["scenario"]: row for row in manifest["scenarios"]}
        self.assertEqual((rows["capture_only"]["verdict"], rows["capture_only"]["first_failed"],
                          rows["capture_only"]["detail"]), ("fails", "streams", "the double failed this check"))
        self.assertEqual((rows["dsp_only"]["verdict"], rows["concurrent"]["verdict"]), ("functions", "functions"))
        self.assertIn("0000/capture_only  2 of 3  fails: streams: the double failed this check", "\n".join(lines))
        # The checks behind the one that failed were not run, and that is no pass.
        visit = json.loads((self.scratch / "demo/loops/0000/capture_only/visit.json").read_text())
        self.assertEqual([(item["check"], item["state"]) for item in visit["checks"]],
                         [("launch", "passed"), ("streams", "failed"), ("reconciled", "not_run"), ("recount", "not_run"),
                          ("kpi", "not_run")])
        # No number of failed scenarios ends a pass: all three fail, and all three are launched.
        manifest, bench, _, _ = self.deploy("test", "all", plan={name: "fail:launch" for name in NAMES},
                                            limits=double.bounds(max_consecutive_failed_visits=1))
        self.assertEqual((len(bench.tickets), manifest["ended"], manifest["exit_status"]), (3, "test", 1))

    def test_continuous_wraps_from_the_last_scenario_to_the_first(self):
        manifest, bench, _, lines = self.deploy("continuous", loops=2)
        self.assertEqual(self.order(bench), [(0, name) for name in NAMES] + [(1, name) for name in NAMES])
        self.assertEqual([ticket["visit"] for ticket in bench.tickets],
                         ["0000/dsp_only", "0000/capture_only", "0000/concurrent", "0001/dsp_only", "0001/capture_only",
                          "0001/concurrent"])
        self.assertEqual((manifest["ended"], manifest["exit_status"], manifest["loops"]["complete"],
                          manifest["loops"]["warmup"], manifest["loops"]["graded"], manifest["loops"]["wraps"]),
                         ("loops", 0, 2, 1, [1], 1))
        # The first loop warms the host and is labeled so. The loop behind it is a graded loop.
        self.assertEqual([(ticket["warmup"], ticket["graded_loop"]) for ticket in bench.tickets],
                         [(True, False)] * 3 + [(False, True)] * 3)
        # The scenario that follows the last one is the first one.
        self.assertEqual([ticket["next"] for ticket in bench.tickets], ["capture_only", "concurrent", "dsp_only"] * 2)
        moved = manifest["transitions"]
        self.assertEqual((moved["count"], moved["wraps"], moved["beyond_the_bound"]), (5, 1, 0))
        wrap = [item for item in moved["list"] if item["wrap"]]
        self.assertEqual([(item["from"], item["to"]) for item in wrap], [("0000/concurrent", "0001/dsp_only")])
        self.assertIn("0000/dsp_only [warm-up]  1 of 3  functions", lines[1])
        self.assertIn("operation continuous, 3 scenario(s) per loop (dsp_only, capture_only, concurrent), 2 loop(s)", lines[0])

    def test_with_no_flag_the_operation_is_continuous(self):
        self.assertEqual((dep.DEFAULT_OPERATION, dep.OPERATIONS), ("continuous", ("continuous", "test")))
        profile = json.loads((ROOT / "experiments/demo/profile.json").read_text(encoding="ascii"))
        self.assertEqual((profile["operation"], dep.of_profile(profile)[0]), ("continuous", "continuous"))
        args = run_demo.build_parser().parse_args([])
        self.assertEqual((args.operation, args.loops, args.duration, args.scenario), (None, None, None, None))
        # The runner with no flag deploys the operation of the profile, and loops until it is stopped.
        bench = double.Bench(self.clock, plan={(1, "dsp_only"): "stop"})
        bench.operation, bench.scenarios, bench.bounds = profile["operation"], double.three(), double.bounds()
        bench.levels, bench.gates, bench.launch_config = double.levels(), None, None
        out, said = self.scratch / "noflag", io.StringIO()

        with contextlib.redirect_stdout(said):
            # The deployment is reached through the bench of the double, which asks it to stop in the second loop.
            original = dep.Deployment.run

            def run(deployment):
                bench.deployment = deployment
                return original(deployment)

            dep.Deployment.run = run
            try:
                status = run_demo.main(["--output-dir", str(out)], bench=bench)
            finally:
                dep.Deployment.run = original
        self.assertEqual(status, 0, said.getvalue())
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual((manifest["operation"], manifest["ended"], manifest["visits"]["counted"]), ("continuous", "stop", 4))
        self.assertIn("Deployment noflag: operation continuous", (out / "report.txt").read_text())

    def test_both_operations_are_one_loop_and_a_visit_is_given_the_same_ticket(self):
        _, once, _, _ = self.deploy("test", "once")
        _, loop, _, _ = self.deploy("continuous", "loop", loops=2, limits=double.bounds(warmup_loops=0))
        strip = lambda ticket: {key: value for key, value in ticket.items()  # noqa: E731
                                if key not in ("operation", "directory", "graded_loop")}
        self.assertEqual([strip(ticket) for ticket in once.tickets], [strip(ticket) for ticket in loop.tickets[:3]])
        self.assertEqual([ticket["directory"].relative_to(self.scratch / "once") for ticket in once.tickets],
                         [ticket["directory"].relative_to(self.scratch / "loop") for ticket in loop.tickets[:3]])
        # An operation is a row of rules. The loop reads the row and never compares the name of an operation, so
        # what a pass shows to function is what a loop runs.
        self.assertEqual(set(dep.OPERATION_RULES), set(dep.OPERATIONS))
        self.assertEqual({name: (rule["loops"], rule["warmup"], rule["failure_limit"], rule["end"], rule["clean_ends"],
                                 rule["every_scenario"]) for name, rule in dep.OPERATION_RULES.items()},
                         {"continuous": (None, True, True, "loops", ["loops", "duration", "stop"], False),
                          "test": (1, False, False, "test", ["test"], True)})
        for path in ("src/ocudu_cuda_isac/evaluation/deployment.py", "scripts/run_demo.py"):
            code = (ROOT / path).read_text(encoding="ascii").split('"""', 2)[2]
            self.assertEqual(re.findall(r'operation\s*[!=]=|[!=]=\s*"(?:test|continuous)"|in \("test"|in \("continuous"',
                                        code), [], path)
        # The runner has one visit, and the deployment calls it for both.
        runner = (ROOT / "scripts/run_demo.py").read_text(encoding="ascii")
        self.assertEqual((runner.count("    def visit(self, ticket):"), runner.count("run_m1.launch(")), (1, 1))

    def test_no_two_visits_share_a_directory_and_an_existing_deployment_is_refused(self):
        manifest, bench, _, _ = self.deploy("continuous", loops=3)
        places = [ticket["directory"] for ticket in bench.tickets]
        self.assertEqual((len(places), len(set(places))), (9, 9))
        self.assertEqual(sorted(path.relative_to(self.scratch / "demo").as_posix()
                                for path in (self.scratch / "demo/loops").glob("*/*")),
                         sorted(f"loops/{loop:04d}/{name}" for loop in range(3) for name in NAMES))
        self.assertEqual([item["directory"] for item in manifest["visits"]["list"]][:4],
                         ["loops/0000/dsp_only", "loops/0000/capture_only", "loops/0000/concurrent", "loops/0001/dsp_only"])
        # A wrap overwrites nothing, and a second deployment into the directory is refused before it prepares.
        again = double.Bench(self.clock)
        with self.assertRaisesRegex(DeploymentError, "already exists. Evidence is never overwritten"):
            dep.Deployment(self.scratch / "demo", "test", double.three(), double.bounds(), again, self.clock).run()
        self.assertEqual((again.prepared, again.tickets), (0, []))
        said, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as stop:
            run_demo.main(["--output-dir", str(self.scratch / "demo")], bench=again)
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("already exists. Evidence is never overwritten", errors.getvalue())

    def test_a_stop_lets_the_visit_in_flight_end_and_an_interrupt_leaves_it_in_no_count(self):
        # A stop during the second visit: it ends and is counted, and no third one starts.
        manifest, bench, _, _ = self.deploy("continuous", "stop", plan={(0, "capture_only"): "stop"})
        self.assertEqual(self.order(bench), [(0, "dsp_only"), (0, "capture_only")])
        self.assertEqual((manifest["ended"], manifest["stop_reason"], manifest["visits"]["counted"],
                          manifest["visits"]["interrupted"], manifest["exit_status"]),
                         ("stop", "the test asked for a stop", 2, 0, 0))
        # An interrupt during the second visit: the first one is complete, the second is interrupted and in no count.
        manifest, bench, _, lines = self.deploy("continuous", "interrupt", plan={(0, "capture_only"): "interrupt"})
        self.assertEqual(self.order(bench), [(0, "dsp_only"), (0, "capture_only")])
        self.assertEqual((manifest["ended"], manifest["visits"]["launched"], manifest["visits"]["counted"],
                          manifest["visits"]["functions"], manifest["visits"]["interrupted"], manifest["exit_status"]),
                         ("interrupt", 2, 1, 1, 1, 1))
        listed = {item["visit"]: item for item in manifest["visits"]["list"]}
        self.assertEqual((listed["0000/dsp_only"]["state"], listed["0000/dsp_only"]["verdict"]), ("ended", "functions"))
        self.assertEqual((listed["0000/capture_only"]["state"], listed["0000/capture_only"]["verdict"]), ("interrupted", None))
        self.assertEqual(manifest["scenarios"][1], {"scenario": "capture_only", "role": "control", "visits": 0,
                                                    "functions": 0, "fails": 0, "verdict": None, "first_failed": None,
                                                    "detail": None})
        self.assertEqual((manifest["loops"]["records"][0]["complete"], manifest["loops"]["records"][0]["visits"],
                          manifest["loops"]["records"][0]["interrupted"]), (False, 1, 1))
        self.assertIn("0000/capture_only  2 of 3  interrupted: it is in no count", "\n".join(lines))
        # No transition is measured to or from a visit that was interrupted.
        self.assertEqual(manifest["transitions"]["count"], 0)
        # A pass that is stopped did not run every scenario once: its status is not zero.
        manifest, _, _, _ = self.deploy("test", "pass", plan={(0, "dsp_only"): "stop"})
        self.assertEqual((manifest["ended"], manifest["unvisited"], manifest["exit_status"]),
                         ("stop", ["capture_only", "concurrent"], 1))

    def test_three_consecutive_failed_visits_end_a_deployment_whose_limit_is_three(self):
        plan = {(1, "capture_only"): "fail:launch", (1, "concurrent"): "fail:reconciled", (2, "dsp_only"): "fail:recount"}
        manifest, bench, _, _ = self.deploy("continuous", plan=plan)
        self.assertEqual(self.order(bench)[-3:], [(1, "capture_only"), (1, "concurrent"), (2, "dsp_only")])
        self.assertEqual((len(bench.tickets), manifest["ended"], manifest["exit_status"], manifest["visits"]["fails"]),
                         (7, "failure_limit", 1, 3))
        self.assertEqual(manifest["ended_because"], "the declared number of consecutive visits failed")
        # A visit that functions between two failed ones starts the count again: the deployment runs on.
        plan = {(0, "dsp_only"): "fail:launch", (0, "capture_only"): "fail:launch", (1, "dsp_only"): "fail:launch",
                (1, "capture_only"): "fail:launch"}
        manifest, bench, _, _ = self.deploy("continuous", "on", plan=plan, loops=2)
        self.assertEqual((len(bench.tickets), manifest["ended"], manifest["visits"]["fails"], manifest["exit_status"]),
                         (6, "loops", 4, 1))

    def test_loops_and_a_duration_bound_a_continuous_deployment_and_a_pass_takes_neither(self):
        # A visit of the double takes 6 s to launch and 4 s to reduce: the fourth visit would start after 30 s.
        manifest, bench, _, _ = self.deploy("continuous", duration_s=25)
        self.assertEqual((len(bench.tickets), manifest["ended"], manifest["ended_because"], manifest["exit_status"]),
                         (3, "duration", "the declared duration passed", 0))
        for options in ({"loops": 2}, {"duration_s": 60}):
            with self.assertRaisesRegex(DeploymentError, "runs every scenario exactly once: it takes no --loops and no "
                                                         "--duration"):
                self.deploy("test", "refused", **options)
        for options, message in (({"loops": 0}, "--loops is an integer of at least 1"),
                                 ({"duration_s": 0}, "--duration is a positive number")):
            with self.assertRaisesRegex(DeploymentError, message):
                self.deploy("continuous", "refused", **options)
        self.assertFalse((self.scratch / "refused").exists())

    def test_a_part_of_the_list_runs_in_list_order(self):
        manifest, bench, _, _ = self.deploy("test", selected=["concurrent", "dsp_only"])
        self.assertEqual(self.order(bench), [(0, "dsp_only"), (0, "concurrent")])
        self.assertEqual((manifest["visited"], manifest["exit_status"], [ticket["of"] for ticket in bench.tickets]),
                         (["dsp_only", "concurrent"], 0, [2, 2]))
        start = json.loads((self.scratch / "demo/deployment.json").read_text())
        self.assertEqual((start["selection"], [entry["name"] for entry in start["scenarios"]["list"]]),
                         (["dsp_only", "concurrent"], NAMES))
        profile = json.loads((ROOT / "experiments/demo/profile.json").read_text(encoding="ascii"))
        for names, message in ((["walk"], "unknown scenario 'walk': the list holds dsp_only"),
                               (["dsp_only", "dsp_only"], "a scenario is selected once"),
                               (["ai_only"], "the scenario ai_only replays the records that capture_only keeps in the "
                                             "same loop: select both")):
            with self.assertRaisesRegex(DeploymentError, message):
                dep.select(profile["scenarios"], names)
        self.assertEqual([entry["name"] for entry in dep.select(profile["scenarios"], ["ai_only", "capture_only"])],
                         ["capture_only", "ai_only"])


class ScenarioTests(Case):
    def profile(self):
        return json.loads((ROOT / "experiments/demo/profile.json").read_text(encoding="ascii"))

    def test_the_first_list_is_what_sprint_4_1_accepted(self):
        profile = self.profile()
        operation, scenarios, limits, gates = dep.of_profile(profile)
        listed = scenarios["list"]
        self.assertEqual((scenarios["schema"], scenarios["status"], limits["status"], gates["status"]),
                         ("demo-scenarios/v1", "proposed", "proposed", "proposed"))
        self.assertEqual([(entry["name"], entry["arm"], entry["role"]) for entry in listed],
                         [("dsp_only", "dsp_only", "control"), ("capture_only", "capture_only", "control"),
                          ("ai_only", "ai_only", "control"), ("concurrent", "concurrent", "graded"),
                          ("reference_runtime", "concurrent_reference", "control"),
                          ("time_slicing", "concurrent", "control"), ("consumer_exit", "concurrent", "diagnostic"),
                          ("consumer_restart", "concurrent", "diagnostic")])
        asked = {entry["name"]: dep.launch_arguments(entry) for entry in listed}
        self.assertEqual({name: (found["sharing"], found["control"], found["fault"]) for name, found in asked.items()},
                         {"dsp_only": ("mps", "mps_default", None), "capture_only": ("mps", "mps_default", None),
                          "ai_only": ("mps", "mps_default", None), "concurrent": ("mps", "mps_default", None),
                          "reference_runtime": ("mps", "mps_default", None),
                          "time_slicing": ("time_slicing", "mps_default", None),
                          "consumer_exit": ("mps", "mps_default", "consumer_exit"),
                          "consumer_restart": ("mps", "mps_default", "consumer_restart")})
        by_name = {entry["name"]: entry for entry in listed}
        self.assertEqual(dep.expected_processes(by_name["concurrent"]),
                         {"producer": "pilot_ls", "sensor": "sense_host", "o2": "presence"})
        self.assertEqual(dep.expected_processes(by_name["reference_runtime"]),
                         {"producer": "pilot_ls", "sensor": "cusense", "o2": "obs_tail"})
        self.assertEqual(dep.expected_processes(by_name["capture_only"]),
                         {"producer": "pilot_ls", "o3": "obs_tail", "o2": "obs_tail"})
        self.assertEqual(dep.expected_processes(by_name["ai_only"]), {"producer": "sense_feed", "sensor": "sense_host"})
        self.assertEqual(dep.expected_processes(by_name["dsp_only"]), {"producer": "pilot_ls"})
        self.assertEqual(dep.expected_processes(by_name["consumer_restart"])["takeover"], "obs_tail")
        self.assertEqual([dep.expected_label(by_name[name]) for name in ("concurrent", "time_slicing")], ["mps", "time_slicing"])
        # What a scenario produces and what it does not. A sensor that a fault ends writes no decision file.
        self.assertEqual(by_name["dsp_only"]["streams"], {"produces": ["radio"], "off": [
            "o2", "o3", "feed", "decisions.cusense_like", "decisions.delay_doppler"]})
        self.assertEqual(by_name["ai_only"]["streams"]["produces"], ["feed", "decisions.cusense_like"])
        self.assertEqual(by_name["concurrent"]["streams"], {"produces": [
            "radio", "o2", "o3", "decisions.cusense_like", "decisions.delay_doppler"], "off": ["feed"]})
        self.assertEqual(by_name["consumer_exit"]["streams"]["off"], ["feed", "decisions.cusense_like"])
        self.assertEqual((by_name["ai_only"]["replays"], by_name["concurrent"]["controls"]),
                         ("capture_only", ["dsp_only", "capture_only", "ai_only"]))
        # Every scenario replays the validation entries of the accepted run, on its launch configuration.
        paced = json.loads((ROOT / limits["launch_config"]).read_text(encoding="ascii"))
        self.assertEqual({json.dumps(entry["episodes"], sort_keys=True) for entry in listed},
                         {json.dumps(paced["episodes"], sort_keys=True)})
        levels = json.loads((ROOT / limits["levels_config"]).read_text(encoding="ascii"))["service_levels"]
        self.assertEqual((levels["status"], dep.check_readable(scenarios, levels["status"])), ("proposed", scenarios))
        # The bounds of a deployment are proposals of the profile until Sprint 4.6 measures them.
        self.assertEqual((limits["warmup_loops"], limits["graded_loops"], profile["paired_runs"]["repetitions"],
                          limits["graded_span_min_s"], limits["max_consecutive_failed_visits"], limits["live_decisions"]),
                         (1, 3, 3, 60, 3, True))
        self.assertEqual(limits["retention"], {"raw_loops": 8, "removes": ["decoded_blocks", "record_archives"]})
        self.assertEqual((gates["present_episodes"], gates["absent_episodes"], gates["min_timely_positives"],
                          gates["max_false_alerts"], gates["min_jobs_within_allowance"], gates["branch"]),
                         (10, 10, 8, 2, {"numerator": 99, "denominator": 100}, profile["sensing"]["graded_presence_branch"]))
        self.assertEqual((gates["minimum_timely_positives"], gates["maximum_false_alarms"],
                          gates["minimum_fraction_phy_jobs_within_configured_allowance"]), (8, 2, 0.99))
        self.assertEqual((profile["mode"], operation), ("one_spark_mps", "continuous"))

    def test_a_list_is_refused_before_a_process_starts(self):
        def changed(change):
            scenarios = double.three()
            change(scenarios["list"])
            return scenarios

        def twice(listed):
            listed.append(dict(copy.deepcopy(listed[0]), name="tap_off"))

        def other_axis(listed):
            listed[2]["axes"]["gpu_sharing"] = "mig"

        def other_runtime(listed):
            listed[0]["axes"]["runtime"]["cusense_like"] = "native"

        def other_streams(listed):
            listed[0]["streams"] = {"produces": ["radio", "o2"], "off": listed[0]["streams"]["off"][1:]}

        def other_episodes(listed):
            listed[1]["episodes"]["pairs"] = 2

        def replay(listed):
            listed.insert(0, double.scenario("ai_only", "ai_only", "control", replays="capture_only",
                                             runtime={"cusense_like": "native", "delay_doppler": "off"}))

        cases = (
            (twice, "the scenarios dsp_only and tap_off have equal arm, axes and episodes: they are one scenario"),
            (lambda listed: listed[1].pop("name"), "scenario 1 has no name"),
            (lambda listed: listed[1].update(name=""), "scenario 1 has no name"),
            (lambda listed: listed[1].update(name="Capture Only"), "its name is a directory"),
            (lambda listed: listed[1].update(name="dsp_only"), "two scenarios are named dsp_only"),
            (lambda listed: listed[1].update(arm="capture"), "names the unknown arm 'capture'"),
            (lambda listed: listed[1].update(role="warmup"), "is graded or control or diagnostic"),
            (lambda listed: listed[1].update(notes="x"), "the scenario capture_only names exactly: name, arm, role"),
            (other_axis, "names the unknown entry 'mig' on the axis gpu_sharing"),
            (other_runtime, "the arm dsp_only runs the cuSense-like branch as off"),
            (other_streams, "runs the arm dsp_only, which produces radio and nothing else"),
            (other_episodes, "replays other episodes than dsp_only: the scenarios of one list replay the same entries"),
            (replay, "replays the records of 'capture_only', which is no scenario of the arm capture_only before it"),
            (lambda listed: listed[2].update(controls=[]), "a graded scenario names its controls"),
            (lambda listed: listed[0].update(controls=["capture_only"]), "no other scenario names one"),
            (lambda listed: listed[2].update(controls=["dsp_only", "ai_only"]),
             "missing control: the graded scenario concurrent names the control 'ai_only'"),
            (lambda listed: listed[2]["axes"].update(fault="consumer_exit"), "produces radio, o2, o3, "
                                                                             "decisions.delay_doppler and nothing else"),
            (lambda listed: listed[1]["axes"].update(fault="consumer_exit"), "a fault ends the sensor of the arm concurrent"),
            (lambda listed: listed[2]["axes"].update(sensor_release="after_radio", gpu_sharing="mps_priority"),
             "one control at a time"),
            (lambda listed: listed.clear(), "a deployment runs one scenario at least"))
        for change, message in cases:
            bench = double.Bench(self.clock)
            with self.assertRaisesRegex(DeploymentError, message):
                self.deploy("test", "refused", scenarios=changed(change), bench=bench)
            self.assertEqual((bench.prepared, bench.tickets, (self.scratch / "refused").exists()), (0, [], False), message)
        bench = double.Bench(self.clock)
        with self.assertRaisesRegex(DeploymentError, "unknown operation 'walk': an operation is continuous or test"):
            self.deploy("walk", "refused", bench=bench)
        with self.assertRaisesRegex(DeploymentError, "scenarios are a demo-scenarios/v1 object"):
            self.deploy("test", "refused", scenarios={"schema": "demo-scenarios/v1", "list": []}, bench=bench)
        self.assertEqual((bench.prepared, (self.scratch / "refused").exists()), (0, False))
        # The command line refuses an unknown operation before anything is read.
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as stop:
            run_demo.main(["--operation", "walk", "--output-dir", str(self.scratch / "refused")])
        self.assertEqual((stop.exception.code, (self.scratch / "refused").exists()), (2, False))
        self.assertIn("invalid choice: 'walk'", errors.getvalue())

    def test_no_held_out_episode_is_read_under_proposed_levels(self):
        held = double.three(group="held_out")
        with self.assertRaisesRegex(DeploymentError, "the scenario dsp_only replays held-out episodes, and the service "
                                                     "levels are proposed: no held-out realization is read"):
            self.deploy("test", "held", scenarios=held)
        self.assertFalse((self.scratch / "held").exists())
        manifest, _, _, _ = self.deploy("test", "held", scenarios=held, levels_status="calibrated")
        self.assertEqual((manifest["levels_status"], manifest["exit_status"], manifest["open"]), ("calibrated", 0, []))
        with self.assertRaisesRegex(DeploymentError, 'the status of service levels is "proposed" or "calibrated"'):
            dep.check_readable(held, "measured")

    def test_a_scenario_names_what_the_launcher_of_sprint_4_1_runs(self):
        sliced = double.scenario("sliced", "concurrent", "control", sharing="time_slicing", runtime=double.BOTH)
        self.assertEqual(dep.launch_arguments(sliced), {"arm": "concurrent", "sharing": "time_slicing",
                                                        "control": "mps_default", "fault": None})
        priority = double.scenario("priority", "concurrent", "control", sharing="mps_priority", runtime=double.BOTH)
        self.assertEqual(dep.launch_arguments(priority)["control"], "mps_priority")
        later = double.scenario("later", "concurrent", "control", runtime=double.BOTH)
        later["axes"]["sensor_release"] = "after_radio"
        self.assertEqual(dep.launch_arguments(dep.check_scenario(later)), {
            "arm": "concurrent", "sharing": "mps", "control": "release_after_radio", "fault": None})
        tail = double.scenario("tail", "concurrent", "control", runtime={"cusense_like": "native", "delay_doppler": "off"})
        self.assertEqual((dep.expected_processes(tail)["o2"], tail["streams"]["produces"]),
                         ("obs_tail", ["radio", "o2", "o3", "decisions.cusense_like"]))
        # The entries of the launcher of Sprint 4.1 are the entries of a scenario.
        from ocudu_cuda_isac.episodes import mps_pacing as mp
        self.assertEqual((dep.ARMS, set(dep.FAULTS[1:])), (mp.ARMS, set(run_demo.run_m1.FAULTS)))
        self.assertLessEqual({dep.launch_arguments(entry)["control"] for entry in (sliced, priority, later, tail)},
                             set(mp.CONTROLS))
        self.assertEqual(dep.BRANCHES, demo.BRANCHES)

    def test_the_bounds_and_the_gates_of_a_deployment_are_checked(self):
        for change, message in (
                (lambda b: b.update(status="measured"), 'is "proposed" or "calibrated"'),
                (lambda b: b.update(graded_loops=0), "graded_loops is an integer of at least 1"),
                (lambda b: b.update(transition_max_ms=0), "transition_max_ms is a positive number"),
                (lambda b: b.update(max_consecutive_failed_visits=0), "max_consecutive_failed_visits is an integer"),
                (lambda b: b["retention"].update(removes=["logs"]), "retention names raw_loops and removes"),
                (lambda b: b["retention"].update(raw_loops=0), "retention.raw_loops is an integer of at least 1"),
                (lambda b: b.update(live_decisions="yes"), "live_decisions is true or false"),
                (lambda b: b.pop("visit_max_s"), "are a demo-deployment-bounds/v1 object with exactly")):
            limits = double.bounds()
            change(limits)
            with self.assertRaisesRegex(DeploymentError, message):
                dep.check_bounds(limits)
        for change, message in (
                (lambda g: g.update(min_timely_positives=11), "a count gate lies inside its denominator"),
                (lambda g: g.update(branch="angle"), "grade one branch of"),
                (lambda g: g.update(min_jobs_within_allowance=0.99), "is a share of two integers"),
                (lambda g: g.update(min_jobs_within_allowance={"numerator": 101, "denominator": 100}), "a share of one at most"),
                (lambda g: g.update(band="ignore"), "the gates declare how a missing absent decision"),
                (lambda g: g.pop("scope"), "are a demo-gates/v1 object that names")):
            rules = double.gates()
            change(rules)
            with self.assertRaisesRegex(DeploymentError, message):
                dep.check_gates(rules)
        profile = self.profile()
        profile["paired_runs"]["repetitions"] = 5
        with self.assertRaisesRegex(DeploymentError, "paired_runs.repetitions is the number of graded loops"):
            dep.of_profile(profile)
        with self.assertRaisesRegex(DeploymentError, "the profile names no 'scenarios'"):
            dep.of_profile({"operation": "test"})


class VerdictTests(Case):
    def test_a_scenario_functions_when_no_check_failed_and_no_check_may_be_reported_as_not_built(self):
        made = dep.verdict_of(double.passed())
        self.assertEqual((made["verdict"], made["first_failed"], made["not_built"]), ("functions", None, []))
        self.assertEqual([(item["check"], item["state"]) for item in made["checks"]],
                         [("launch", "passed"), ("streams", "passed"), ("reconciled", "passed"), ("recount", "passed"),
                          ("kpi", "passed")])
        for check in dep.CHECKS:
            failed = dep.verdict_of(double.failing(check))
            self.assertEqual((failed["verdict"], failed["first_failed"]), ("fails", check))
        # Only a check that a later sprint builds may be reported as not built. Sprint 4.4 built the last one, the
        # comparison of the KPI stream with the scorecard: every check passes or fails, and a visit that reports
        # one as not built is refused.
        self.assertEqual(dep.BUILT_LATER, {})
        for check in dep.CHECKS:
            with self.assertRaisesRegex(DeploymentError, f"the check {check} is built: it passes or it fails"):
                dep.check_result("not_built", check, "skipped")
            with self.assertRaisesRegex(DeploymentError, f"the check {check} is built: it passes or it fails"):
                dep.verdict_of(double.passed()[:-1] + [{"check": check, "state": "not_built", "detail": "later"}]
                               if check == "kpi" else [{"check": check, "state": "not_built", "detail": "later"}])
        with self.assertRaisesRegex(DeploymentError, "a check is one of launch, streams, reconciled, recount, kpi"):
            dep.check_result("passed", "page", "shown")
        with self.assertRaisesRegex(DeploymentError, "in one of the states passed, failed, not_built, not_run"):
            dep.check_result("skipped", "launch", "")

    def test_a_check_that_was_not_reported_fails(self):
        some = double.passed()[:2]
        made = dep.verdict_of(some)
        self.assertEqual((made["verdict"], made["first_failed"]), ("fails", "reconciled"))
        self.assertEqual(made["checks"][2], {"check": "reconciled", "state": "not_run", "detail": "the check was not reported"})
        self.assertEqual(dep.verdict_of(None)["first_failed"], "launch")
        with self.assertRaisesRegex(DeploymentError, "the check launch is reported twice"):
            dep.verdict_of(double.passed() + double.passed()[:1])
        # The manifest of a deployment names no check that is not built, and says what keeps the ticket open.
        manifest, _, _, _ = self.deploy("test")
        self.assertEqual((manifest["closes_ticket"], manifest["not_built"]), (False, {}))
        self.assertEqual(manifest["open"], [
            "the service levels are proposed: no gate is graded and no held-out episode is read"])
        self.assertEqual(sorted({name for item in manifest["visits"]["list"] for name in item["not_built"]}), [])

    def test_the_runner_judges_a_launch_by_what_its_entry_names(self):
        entry = double.three()["list"][2]

        def launch(**changes):
            processes = [{"role": role, "kind": kind, "status": 0, "log": f"{role}.log", "ended_by": "itself",
                          "maps_python": False if kind == "sense_host" else None}
                         for role, kind in (("sensor", "sense_host"), ("o2", "presence"), ("producer", "pilot_ls"))]
            made = {"problems": [], "processes": processes, "fault": None,
                    "sharing": {"label": "mps", "verified": True, "reason": None, "context_before_receiver": True,
                                "proof": {"server": 900, "roles": {"producer": 3, "sensor": 2}}},
                    "order": [{"event": "started", "role": "sensor"}, {"event": "ready", "role": "sensor"},
                              {"event": "started", "role": "o2"}, {"event": "started", "role": "producer"}]}
            made.update(changes)
            return made

        wrong, said = run_demo.launch_check(entry, launch(), False)
        self.assertEqual(wrong, [])
        self.assertEqual(said, "3 process(es) as the entry names them: o2 presence, producer pilot_ls, sensor sense_host; "
                               "label mps on one reading of the client list that names producer and sensor as client(s) "
                               "of the server 900; the sensor was warm and a client before the receiver started")
        refused = launch(sharing={"label": "refused", "verified": False, "context_before_receiver": False, "proof": None,
                                  "reason": "the sensor process 2 is not a client of the MPS server 900"})
        self.assertIn("the launch carries the label refused and the entry names mps: the sensor process 2 is not a client",
                      run_demo.launch_check(entry, refused, False)[0][0])
        unproven = launch(sharing={"label": "mps", "verified": False, "context_before_receiver": None, "proof": None,
                                   "reason": "no reading of the client list was taken while the producer ran"})
        self.assertIn("the label MPS is not proven by a reading of the client list",
                      run_demo.launch_check(entry, unproven, False)[0][0])
        exited = launch()
        exited["processes"][2]["status"] = 3
        self.assertEqual(run_demo.launch_check(entry, exited, False)[0], ["the producer process ended with status 3 "
                                                                         "(producer.log)"])
        other = launch()
        other["processes"][1]["kind"] = "obs_tail"
        self.assertIn("the launch names the processes o2 obs_tail, producer pilot_ls, sensor sense_host and the entry o2 "
                      "presence, producer pilot_ls, sensor sense_host", run_demo.launch_check(entry, other, False)[0][0])
        late = launch(order=[{"event": "started", "role": "producer"}, {"event": "ready", "role": "sensor"}])
        self.assertIn("the sensor was not ready", run_demo.launch_check(entry, late, False)[0][0])
        # A fault scenario: the sensor is ended, the receiver is never signalled, and that is its launch.
        fault = double.scenario("consumer_exit", "concurrent", "diagnostic", fault="consumer_exit", runtime=double.BOTH)
        killed = launch(fault={"kind": "consumer_exit", "after_ms": 700, "producer_alive_after": True,
                               "clock": "schedule_start"})
        killed["processes"][0].update(status=-9, ended_by="fault")
        wrong, said = run_demo.launch_check(fault, killed, False)
        self.assertEqual(wrong, [])
        self.assertIn("the sensor was ended 700 ms after the start of the offered schedule and the receiver ended by itself", said)
        self.assertIn("the fault consumer_exit was not applied as planned", run_demo.launch_check(fault, launch(), False)[0][0])
        # A control under time slicing carries that label and never MPS.
        sliced = double.scenario("time_slicing", "concurrent", "control", sharing="time_slicing", runtime=double.BOTH)
        outside = launch(sharing={"label": "time_slicing", "verified": False, "context_before_receiver": None,
                                  "proof": None, "reason": "a labeled control"})
        wrong, said = run_demo.launch_check(sliced, outside, False)
        self.assertEqual((wrong, said.endswith("label time_slicing, a labeled control outside the daemon")), ([], True))
        self.assertIn("the launch carries the label mps and the entry names time_slicing",
                      run_demo.launch_check(sliced, launch(), False)[0][0])


class GateTests(Case):
    def card(self, status="calibrated", **limiting):
        run, changes = double.showing(**limiting)
        return double.card_of(run, changes, double.levels(status))

    def verdicts(self, **limiting):
        found = dep.count_gates(self.card(**limiting)[1], double.gates())
        return found["verdict"], {item["gate"]: item["verdict"] for item in found["gates"]}

    def test_the_synthetic_bundle_passes_on_its_thresholds_and_one_flipped_outcome_fails_its_gate(self):
        rows, card = self.card()
        found = dep.count_gates(card, double.gates())
        self.assertEqual((found["verdict"], found["graded"], found["branch"], found["run"]),
                         ("pass", True, "cusense_like", "0001/concurrent"))
        by_name = {item["gate"]: item for item in found["gates"]}
        self.assertEqual(tuple(by_name), dep.GATE_NAMES)
        self.assertEqual({name: (item["verdict"], item["numerator"], item["denominator"]) for name, item in by_name.items()},
                         {"timely_presence": ("pass", 8, 10), "false_alert": ("pass", 2, 10),
                          "jobs_within_allowance": ("pass", 99, 100)})
        self.assertEqual((by_name["false_alert"]["valid_absent_decisions"], by_name["false_alert"]["unobserved"]), (10, 0))
        self.assertEqual(by_name["jobs_within_allowance"]["reason"],
                         "99 of 100 offered jobs within their release plus 500 us, 99 of 100 needed")
        # One limiting outcome flipped: its gate fails, and the two others stand.
        self.assertEqual(self.verdicts(timely_positives=7),
                         ("fail", {"timely_presence": "fail", "false_alert": "pass", "jobs_within_allowance": "pass"}))
        self.assertEqual(self.verdicts(false_alerts=3),
                         ("fail", {"timely_presence": "pass", "false_alert": "fail", "jobs_within_allowance": "pass"}))
        self.assertEqual(self.verdicts(jobs_late=2),
                         ("fail", {"timely_presence": "pass", "false_alert": "pass", "jobs_within_allowance": "fail"}))
        # The share of the radio gate is compared in whole numbers: 99 of 100 is no rounding of 0.99.
        self.assertEqual(self.verdicts(jobs_late=0)[0], "pass")
        # The outcomes of the episodes that a showing lists: one selected window each, before its outcome is known.
        listed = dep.episode_outcomes(rows, "cusense_like")
        self.assertEqual((len(listed), sum(item["label"] for item in listed),
                          sum(bool(item["present"]) and item["label"] == 1 for item in listed),
                          sum(bool(item["present"]) and item["label"] == 0 for item in listed)), (20, 10, 8, 2))
        self.assertEqual({item["state"] for item in listed}, {"timely"})
        self.assertEqual(dep.episode_outcomes(rows, "delay_doppler"), [])

    def test_a_missing_absent_decision_and_a_window_in_the_band_make_a_gate_inconclusive(self):
        # Two alerts and one absent decision that is missing: an unobserved alert could change the verdict.
        self.assertEqual(self.verdicts(false_alerts=2, absent_missing=1),
                         ("inconclusive", {"timely_presence": "pass", "false_alert": "inconclusive",
                                           "jobs_within_allowance": "pass"}))
        found = dep.count_gates(self.card(false_alerts=2, absent_missing=1)[1], double.gates())["gates"][1]
        self.assertEqual((found["valid_absent_decisions"], found["unobserved"], found["reason"]),
                         (9, 1, "2 false alerts and 1 absent decisions that are missing: an unobserved alert could pass 2"))
        # One alert and one missing: no reading of the missing one passes the limit.
        self.assertEqual(self.verdicts(false_alerts=1, absent_missing=1)[0], "pass")
        # Three alerts fail whatever is missing.
        self.assertEqual(self.verdicts(false_alerts=3, absent_missing=2)[1]["false_alert"], "fail")
        # A window in the band of the threshold is counted as published. With bounds on both sides of the limit
        # the gate is inconclusive by the declared rule, and decided as published by the other one.
        self.assertEqual(self.verdicts(timely_positives=7, in_band_present=1)[1]["timely_presence"], "inconclusive")
        self.assertEqual(self.verdicts(false_alerts=2, in_band_absent=1)[1]["false_alert"], "inconclusive")
        self.assertEqual(self.verdicts(timely_positives=8, in_band_present=1)[1]["timely_presence"], "pass")
        self.assertEqual(self.verdicts(false_alerts=1, in_band_absent=1)[1]["false_alert"], "pass")
        published = double.gates(band="as_published")
        card = self.card(timely_positives=7, in_band_present=1)[1]
        self.assertEqual(dep.count_gates(card, published)["gates"][0]["verdict"], "fail")
        self.assertEqual(dep.count_gates(self.card(false_alerts=2, in_band_absent=1)[1], published)["gates"][1]["verdict"],
                         "pass")
        self.assertEqual(dep.count_gates(card, double.gates())["gates"][0]["bounds"],
                         {"as_published": 7, "at_least": 7, "at_most": 8})

    def test_a_proposed_level_grades_nothing(self):
        proposed = self.card("proposed")[1]
        for rules, card, graded, reason in (
                (double.gates(), proposed, True, "the service levels are proposed and the gates calibrated"),
                (double.gates("proposed"), self.card()[1], True, "the service levels are calibrated and the gates proposed"),
                (double.gates(), self.card()[1], False, "the visit is of no graded loop")):
            found = dep.count_gates(card, rules, graded=graded)
            self.assertEqual((found["verdict"], found["graded"]), ("not_graded", False))
            self.assertIn(reason, found["reason"])
            # The counts are stated with their denominators and decide nothing.
            self.assertEqual([(item["verdict"], item["numerator"], item["denominator"]) for item in found["gates"]],
                             [("not_graded", 8, 10), ("not_graded", 2, 10), ("not_graded", 99, 100)])
        # Under proposed levels a failing count is no failed gate either, and other denominators are no refusal.
        self.assertEqual(dep.count_gates(self.card("proposed", timely_positives=3)[1], double.gates())["verdict"], "not_graded")
        twelve = double.gates(present_episodes=12, min_timely_positives=9)
        self.assertEqual(dep.count_gates(proposed, twelve)["verdict"], "not_graded")
        with self.assertRaisesRegex(DeploymentError, "the gates are declared on 12 target-present and 10 target-absent "
                                                     "episodes, and the scorecard holds 10 and 10"):
            dep.count_gates(self.card()[1], twelve)
        # A gate reads the scorecard of one visit, never of a pool, and never a card without a receiver or truth.
        run, changes = double.showing()
        first = double.card_of(run, changes, double.levels("calibrated"), label="0001/concurrent")[0]
        second = double.card_of(run, changes, double.levels("calibrated"), label="0002/concurrent")[0]
        with self.assertRaisesRegex(DeploymentError, "a gate reads the scorecard of one visit, never of a pool"):
            dep.count_gates(demo.scorecard([first, second]), double.gates())
        tap_off = double.card_of(run, changes, double.levels("calibrated"), arm="dsp_only")[1]
        with self.assertRaisesRegex(DeploymentError, "holds no receiver or no decision of the branch cusense_like"):
            dep.count_gates(tap_off, double.gates())

    def test_a_gate_reads_a_graded_visit_only_beside_its_controls(self):
        listed = double.three()["list"]
        passing = {"verdict": "pass", "graded": True, "reason": None}

        def visits(controls=("dsp_only", "capture_only"), broken=(), graded="functions"):
            made = [{"scenario": name, "visit": f"0001/{name}", "verdict": "fails" if name in broken else "functions",
                     "gates": None} for name in controls]
            return made + [{"scenario": "concurrent", "visit": "0001/concurrent", "verdict": graded, "gates": passing}]

        self.assertEqual(dep.loop_gates(visits(), listed), [{"visit": "0001/concurrent", "verdict": "pass", "graded": True,
                                                             "controls": ["dsp_only", "capture_only"], "reason": None}])
        missing = dep.loop_gates(visits(controls=("dsp_only",)), listed)[0]
        self.assertEqual((missing["verdict"], missing["reason"]),
                         ("refused", "missing control: the loop holds no visit of capture_only"))
        broken = dep.loop_gates(visits(broken=("dsp_only",)), listed)[0]
        self.assertEqual((broken["verdict"], broken["reason"]),
                         ("refused", "missing control: dsp_only does not function in this loop"))
        self.assertEqual(dep.loop_gates(visits(graded="fails"), listed)[0]["reason"],
                         "the graded visit does not function: no gate reads it")
        self.assertEqual(dep.loop_gates(visits()[:2], listed), [])


class BundleTests(Case):
    """A deployment whose visits write what a paced launch writes, in the formats the tools write."""

    def bundle(self, name="demo", operation="continuous", loops=2, status="calibrated", limits=None, show=None, plan=None,
               selected=None):
        bench = double.Bench(self.clock, plan, records=True, levels=double.levels(status),
                             showing=show if show is not None else {})
        manifest, bench, deployment, _ = self.deploy(
            operation, name, bench=bench, limits=limits or double.bounds(warmup_loops=1, graded_loops=1),
            levels_status=status, gates=double.gates(status), selected=selected,
            **({"loops": loops} if operation == "continuous" else {}))
        return manifest, self.scratch / name

    def rewrite(self, path, change):
        lines = [json.loads(line) for line in Path(path).read_text().splitlines()]
        change(lines)
        Path(path).write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines))

    def test_the_gates_of_a_deployment_read_the_graded_visit_of_a_graded_loop(self):
        manifest, where = self.bundle()
        bundle = dep.open_bundle(where, double.MODEL["entry"])
        graded = [item for item in bundle.visits if item["scenario"] == "concurrent"]
        self.assertEqual([(item["loop"], item["warmup"], item["graded_loop"], item["gates"]["verdict"]) for item in graded],
                         [(0, True, False, "not_graded"), (1, False, True, "pass")])
        self.assertEqual(graded[0]["gates"]["reason"], "the visit is of no graded loop")
        self.assertEqual([(gate["gate"], gate["numerator"], gate["denominator"]) for gate in graded[1]["gates"]["gates"]],
                         [("timely_presence", 8, 10), ("false_alert", 2, 10), ("jobs_within_allowance", 99, 100)])
        self.assertEqual((len(graded[1]["episodes"]), graded[1]["counts"]["radio.releases.offered"],
                          graded[1]["counts"]["sensing.cusense_like.episodes.target_present.timely_positive"]), (20, 100, 8))
        self.assertEqual([record["gates"] for record in bundle.loops][1],
                         [{"visit": "0001/concurrent", "controls": ["dsp_only", "capture_only"], "verdict": "pass",
                           "graded": True, "reason": None}])
        # A control has no gate, and the same deployment under proposed levels grades none.
        self.assertTrue(all(item["gates"] is None for item in bundle.visits if item["scenario"] != "concurrent"))
        _, proposed = self.bundle("proposed", status="proposed")
        self.assertEqual({item["gates"]["verdict"] for item in dep.open_bundle(proposed).visits
                          if item["scenario"] == "concurrent"}, {"not_graded"})
        # A pass in the operation test grades no service level, whatever the status of the levels.
        _, once = self.bundle("once", operation="test")
        self.assertEqual({item["gates"]["verdict"] for item in dep.open_bundle(once).visits if item["gates"]}, {"not_graded"})
        # A failed limiting outcome is a failed gate of that visit, and the deployment still ran.
        manifest, failed = self.bundle("failed", show={"false_alerts": 3})
        self.assertEqual((manifest["exit_status"], [item["gates"]["verdict"] for item in manifest["visits"]["list"]
                                                    if item["gates"]]), (0, ["not_graded", "fail"]))

    def test_a_missing_control_an_unknown_model_and_inconsistent_run_ids_are_rejected(self):
        _, where = self.bundle()
        models = (double.MODEL["entry"],)
        self.assertEqual(dep.open_bundle(where, models).problems, [])
        # ---- A missing control: the graded visit of a graded loop without one of its controls in the loop.
        _, missing = self.bundle("missing", selected=["dsp_only", "concurrent"])
        with self.assertRaisesRegex(DeploymentError, "missing control: the loop holds no visit of capture_only: the gates "
                                                     "of 0001/concurrent are read beside dsp_only, capture_only"):
            dep.open_bundle(missing, models)
        loose = dep.open_bundle(missing, models, strict=False)
        self.assertEqual((len(loose.problems), loose.loops[1]["gates"][0]["verdict"]), (1, "refused"))
        _, broken = self.bundle("broken", plan={(1, "dsp_only"): "fail:streams"})
        with self.assertRaisesRegex(DeploymentError, "missing control: dsp_only does not function in this loop"):
            dep.open_bundle(broken, models)
        # ---- An unknown model: an entry that is not registered, and a visit scored by another artifact.
        with self.assertRaisesRegex(DeploymentError, "unknown model: the deployment names the model 'cusense_cnn', and "
                                                     "the registry holds gru, linear"):
            dep.open_bundle(where, ("linear", "gru"))
        _, other = self.bundle("other")
        self.rewrite(other / "visits.jsonl", lambda lines: lines[5].update(artifact_sha256="cd" * 32))
        with self.assertRaisesRegex(DeploymentError, "unknown model: the visit 0001/concurrent was scored by the artifact "
                                                     "cdcdcdcdcdcdcdcd, and the deployment froze abababababababab"):
            dep.open_bundle(other, models)
        # ---- Inconsistent run IDs: a visit of another deployment, records of another run, another manifest.
        _, mixed = self.bundle("mixed")
        self.rewrite(mixed / "visits.jsonl", lambda lines: lines[2].update(deployment="demo"))
        with self.assertRaisesRegex(DeploymentError, "inconsistent run IDs: the visit '0000/concurrent' names the "
                                                     "deployment 'demo' and the directory holds 'mixed'"):
            dep.open_bundle(mixed, models)
        _, records = self.bundle("records")
        self.rewrite(records / "visits.jsonl", lambda lines: lines[4].update(run_id="s41-spark-001"))
        with self.assertRaisesRegex(DeploymentError, "inconsistent run IDs: the records of the visit 0001/capture_only "
                                                     "name the run 's41-spark-001' and the deployment is 'records'"):
            dep.open_bundle(records, models)
        _, renamed = self.bundle("renamed")
        manifest = json.loads((renamed / "manifest.json").read_text())
        (renamed / "manifest.json").write_text(json.dumps(dict(manifest, run_id="other")))
        with self.assertRaisesRegex(DeploymentError, "inconsistent run IDs: the manifest names the deployment 'other'"):
            dep.open_bundle(renamed, models)
        # ---- Two visits in one directory, and a directory that holds no deployment.
        _, shared = self.bundle("shared")
        self.rewrite(shared / "visits.jsonl", lambda lines: lines[1].update(directory=lines[0]["directory"]))
        with self.assertRaisesRegex(DeploymentError, "two visits share the directory loops/0000/dsp_only"):
            dep.open_bundle(shared, models)
        with self.assertRaisesRegex(DeploymentError, "holds no deployment"):
            dep.open_bundle(self.scratch / "nowhere")
        # A last line that is still being written is not parsed.
        with open(where / "visits.jsonl", "a") as stream:
            stream.write('{"schema": "demo-visit/v1", "deploy')
        self.assertEqual(len(dep.open_bundle(where, models).visits), 6)

    def reduce(self, bundle, visit):
        entry = bundle.entry(visit["scenario"])
        return double.reduce_visit(bundle.directory / visit["directory"], visit["visit"], entry["arm"],
                                   double.levels(bundle.start["levels_status"]))[1]

    def test_replaying_a_finished_bundle_reproduces_every_scorecard_without_hardware(self):
        _, where = self.bundle()
        bundle = dep.open_bundle(where)
        found = dep.replay_problems(bundle, self.reduce)
        self.assertEqual((found["problems"], found["pruned"], len(found["replayed"])), ([], [], 6))
        # The scorecard of a visit is in its directory with the hash its visit names, and so are its rows.
        for visit in bundle.ended():
            card = json.loads((where / visit["directory"] / "scorecard.json").read_text())
            self.assertEqual((dep.sha256_of(card), card["runs"], card["counts"]),
                             (visit["scorecard_sha256"], [visit["visit"]], visit["counts"]))
            self.assertEqual(json.loads((where / visit["directory"] / "rows.json").read_text())["label"], visit["visit"])
            # The second reduction counts the same visit from its raw files, with no code of the scorecard.
            request = json.loads((where / visit["directory"] / "recount.request.json").read_text())
            counted = recount.recount(request)["counts"]
            self.assertEqual(demo.compare_counts(visit["counts"], counted, sorted(set(visit["counts"]) | set(counted))), [])
        # A raw file that changed after the deployment is found by the replay, with the visit and the count.
        place = where / "loops/0001/concurrent"
        lines = (place / "sensor/decisions.jsonl").read_text().splitlines()
        (place / "sensor/decisions.jsonl").write_text("\n".join(lines[:-3]) + "\n")
        found = dep.replay_problems(dep.open_bundle(where), self.reduce)
        self.assertEqual(len(found["problems"]), 1)
        self.assertRegex(found["problems"][0], r"^0001/concurrent: the replay counts sensing\.cusense_like\.\S+ otherwise: "
                                               r"\d+ against \d+$")
        block = next((where / "loops/0000/dsp_only/native/radio").glob("*.bin"))
        block.write_bytes(b"other bytes")
        found = dep.replay_problems(dep.open_bundle(where), self.reduce, visits=["0000/dsp_only"])
        self.assertEqual((found["replayed"], len(found["problems"])), (["0000/dsp_only"], 1))
        self.assertIn("0000/dsp_only: the replay counts radio.tb.cuda.", found["problems"][0])
        # A raw file that is gone is a problem of its visit, and the other visits are replayed.
        (where / "loops/0001/dsp_only/native/pacing/releases.jsonl").unlink()
        found = dep.replay_problems(dep.open_bundle(where), self.reduce, visits=["0001/dsp_only", "0001/capture_only"])
        self.assertEqual((found["replayed"], len(found["problems"])), (["0001/capture_only"], 1))
        self.assertIn("0001/dsp_only: FileNotFoundError", found["problems"][0])

    def test_a_pruned_visit_keeps_its_scorecard_and_names_the_hashes_of_what_was_removed(self):
        limits = double.bounds(warmup_loops=1, graded_loops=1, retention={"raw_loops": 1, "removes": [
            "decoded_blocks", "record_archives"]})
        manifest, where = self.bundle(loops=4, limits=limits)
        retention = manifest["retention"]
        # After loop k the loops up to k - 1 may be pruned. Loop 1 is graded and keeps every raw record, and the
        # newest complete loop is never touched.
        self.assertEqual((retention["pruned_loops"], retention["graded_loops_keep_every_raw_record"],
                          sorted({item["loop"] for item in retention["removals"]})), ([0, 2], True, [0, 2]))
        self.assertEqual(sorted(item["visit"] for item in retention["removals"]),
                         sorted(f"{loop:04d}/{name}" for loop in (0, 2) for name in NAMES))
        for loop, kept in ((0, False), (1, True), (2, False), (3, True)):
            place = where / f"loops/{loop:04d}"
            self.assertEqual((bool(list((place / "dsp_only/native/radio").glob("*.bin"))),
                              bool(list((place / "capture_only/tail-o3").glob("*.obs")))), (kept, kept), loop)
            # What is no decoded block and no record archive stays: the accounts, the decisions, the scorecard.
            for name in ("dsp_only/native/radio/radio.jsonl", "dsp_only/native/pacing/releases.jsonl",
                         "concurrent/sensor/decisions.jsonl", "concurrent/scorecard.json", "concurrent/rows.json"):
                self.assertTrue((place / name).is_file(), name)
            self.assertEqual((place / "dsp_only/removed.json").is_file(), not kept)
        removed = json.loads((where / "loops/0000/capture_only/removed.json").read_text())
        self.assertEqual((removed["schema"], removed["kinds"], removed["files"]),
                         ("demo-removal/v1", ["decoded_blocks", "record_archives"], 200))
        self.assertEqual(sorted({Path(item["path"]).parts[0] for item in removed["removed"]}), ["native", "tail-o3"])
        self.assertTrue(all(len(item["sha256"]) == 64 and item["bytes"] > 0 for item in removed["removed"]))
        self.assertEqual(removed["sha256"], dep.sha256_of(removed["removed"]))
        self.assertEqual(removed["kept"]["scorecard.json"], dep.file_sha256(where / "loops/0000/capture_only/scorecard.json"))
        visits = {item["visit"]: item for item in manifest["visits"]["list"]}
        self.assertEqual((visits["0000/capture_only"]["retention"]["files"], visits["0000/capture_only"]["retention"]["sha256"],
                          visits["0001/capture_only"]["retention"]), (200, removed["sha256"], None))
        self.assertEqual([len(record["removed"]) for record in manifest["loops"]["records"]], [0, 3, 0, 3])
        # A pruned visit keeps its scorecard, and a replay reduces the visits whose raw records are kept.
        bundle = dep.open_bundle(where)
        found = dep.replay_problems(bundle, self.reduce)
        self.assertEqual((found["problems"], len(found["pruned"]), len(found["replayed"])), ([], 6, 6))
        card = json.loads((where / "loops/0002/concurrent/scorecard.json").read_text())
        self.assertEqual(dep.sha256_of(card), {item["visit"]: item for item in bundle.visits}["0002/concurrent"]["scorecard_sha256"])
        self.assertIn("Retention: the raw records of 6 visit(s) of the loops 0, 2 were removed",
                      "\n".join(dep.report_lines(bundle)))
        # A removal is recorded once and is no overwrite, and nothing is removed before the scorecard exists.
        with self.assertRaisesRegex(DeploymentError, "was pruned already: a removal is recorded once"):
            dep.prune_visit(where / "loops/0000/capture_only", ["decoded_blocks"])
        bare = self.scratch / "bare"
        (bare / "native/radio").mkdir(parents=True)
        (bare / "native/radio/0000.cuda.bin").write_bytes(b"block")
        with self.assertRaisesRegex(DeploymentError, "holds no rows.json: nothing of a visit is removed before its rows"):
            dep.prune_visit(bare, ["decoded_blocks"])
        self.assertTrue((bare / "native/radio/0000.cuda.bin").is_file())
        self.assertEqual(dep.removable(where / "loops/0003/capture_only", ["record_archives"])[:2],
                         ["tail-o3/000000.obs", "tail-o3/000001.obs"])
        # A pass keeps everything, and so does a deployment whose retention removes nothing.
        _, once = self.bundle("once", operation="test", limits=limits)
        self.assertEqual(json.loads((once / "manifest.json").read_text())["retention"]["removals"], [])

    def test_the_manifest_archives_the_list_the_visits_the_transitions_and_the_retention(self):
        manifest, where = self.bundle(loops=3, limits=double.bounds(warmup_loops=1, graded_loops=2, transition_max_ms=9000,
                                                                    visit_max_s=5))
        start = json.loads((where / "deployment.json").read_text())
        self.assertEqual((start["schema"], start["operation"], start["visited"], start["loops"], start["graded_loops"],
                          start["scenarios_sha256"], start["checks"], start["layout"]),
                         ("demo-deployment/v1", "continuous", NAMES, 3, [1, 2], dep.sha256_of(double.three()),
                          list(dep.CHECKS), "loops/<loop>/<scenario>, one directory per visit"))
        self.assertEqual((start["prepared"]["model"], start["default_operation"], start["operation_rule"]["end"]),
                         (double.MODEL, "continuous", "loops"))
        self.assertEqual((manifest["schema"], manifest["scenarios_sha256"], manifest["bounds_sha256"]),
                         ("demo-deployment-manifest/v1", start["scenarios_sha256"], start["bounds_sha256"]))
        # Three loops of three scenarios hold eight transitions, two of them wraps. On the clock of the double the
        # last release of a visit lies 2 s before the end of its launch, its reduction takes 4 s, and the first
        # release of the next visit lies 2 s in.
        moved = manifest["transitions"]
        self.assertEqual((moved["count"], moved["wraps"], moved["bound_ms"], moved["status"], moved["beyond_the_bound"],
                          moved["largest_ms"], moved["largest_wrap_ms"]), (8, 2, 9000, "proposed", 0, 8000.0, 8000.0))
        self.assertEqual({item["basis"] for item in moved["list"]}, {"release"})
        # A visit of the double takes 10 s with its reduction, against 5 s declared: it is beyond its bound, which
        # is proposed, so nothing fails. Sprint 4.6 calibrates the bound.
        self.assertEqual((manifest["durations"]["beyond_the_bound"], manifest["durations"]["largest_s"],
                          manifest["durations"]["status"], manifest["exit_status"]), (9, 10.0, "proposed", 0))
        self.assertEqual(manifest["visits"]["list"][0]["phases"], {"launch_s": 6.0, "reduce_s": 4.0, "recount_s": 0.0})
        # The graded loops span from the first release of the first to the last release of the last.
        self.assertEqual((manifest["loops"]["graded"], manifest["loops"]["graded_span_s"]), ([1, 2], 52.0))
        listed = manifest["visits"]["list"]
        self.assertEqual(len(listed), 9)
        self.assertEqual(set(listed[0]), {"visit", "loop", "position", "scenario", "role", "directory", "warmup",
                                          "graded_loop", "state", "verdict", "first_failed", "detail", "not_built", "said",
                                          "scorecard_sha256", "gates", "transition", "duration", "phases", "retention",
                                          "problem"})
        self.assertEqual(len((where / "visits.jsonl").read_text().splitlines()), 9)
        self.assertEqual(len((where / "loops.jsonl").read_text().splitlines()), 3)
        # A transition beyond its bound is counted with its visits.
        slow = double.Bench(self.clock, records=False, gap_s=30.0)
        manifest, _, _, _ = self.deploy("continuous", "slow", bench=slow, loops=2)
        self.assertEqual((manifest["transitions"]["beyond_the_bound"], manifest["transitions"]["largest_ms"]), (5, 34000.0))
        # The report of a deployment is written from its files alone.
        text = "\n".join(dep.report_lines(dep.open_bundle(where)))
        for line in ("Deployment demo: operation continuous, 3 scenario(s) per loop (dsp_only, capture_only, concurrent)",
                     "Ended: the declared number of loops ran. 3 complete loop(s), 1 of them warm-up, 2 graded, 2 wrap(s) "
                     "from the last scenario to the first. 9 visit(s) counted: 9 function, 0 fail; 0 interrupted and in "
                     "no count. Exit status 0.",
                     "Transitions, last release of a visit to the first release of the next: 8, largest 8.0 s, largest "
                     "across a wrap 8.0 s, against 9 s (proposed): 0 beyond it. Visits beyond 5 s (proposed): 9.",
                     "  0000/dsp_only [warm-up]: functions. 99 of 100 jobs within 500 us (calibrated), 0 skipped; 100 of "
                     "100 blocks decoded to their original bytes",
                     "  0001/concurrent [graded loop]: functions.",
                     "      gates pass: timely_presence 8 of 10 pass; false_alert 2 of 10 pass; jobs_within_allowance 99 "
                     "of 100 pass",
                     "      gates not_graded (the visit is of no graded loop): timely_presence 8 of 10; false_alert 2 of "
                     "10; jobs_within_allowance 99 of 100",
                     "  concurrent (graded, arm concurrent): 3 of 3 visit(s) function"):
            self.assertIn(line, text)
        self.assertNotIn("The service levels are", text)
        self.assertNotIn("is not built", text)

    def test_a_deployment_of_before_the_stream_is_reported_as_what_it_recorded(self):
        # A deployment that Sprint 4.3 accepted reported the check kpi as not built, with the sprint that builds it.
        # It is read, reported and replayed as it was archived: the check is built today, and it was not then.
        _, where = self.bundle()
        start = json.loads((where / "deployment.json").read_text())
        start["not_built"] = {"kpi": "S4.4 kpi_stream"}
        (where / "deployment.json").write_text(json.dumps(start))
        lines = [json.loads(text) for text in (where / "visits.jsonl").read_text().splitlines()]
        for line in lines:
            line["not_built"] = ["kpi"]
            line["checks"][-1].update(state="not_built", detail="S4.4 builds the KPI stream")
        (where / "visits.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        bundle = dep.open_bundle(where)
        self.assertEqual(bundle.problems, [])
        text = "\n".join(dep.report_lines(bundle))
        self.assertIn("  The check kpi is not built (S4.4 kpi_stream): it is reported as not built and never as passed", text)
        self.assertEqual({item["verdict"] for item in bundle.ended()}, {"functions"})

    def test_a_deployment_that_did_not_end_by_itself_is_read_without_its_manifest(self):
        _, where = self.bundle()
        (where / "manifest.json").unlink()
        bundle = dep.open_bundle(where)
        self.assertEqual((bundle.manifest, len(bundle.ended())), (None, 6))
        self.assertIn("No manifest: the deployment did not end by itself. 6 visit(s) ended and are listed.",
                      dep.report_lines(bundle))
        found = dep.replay_problems(bundle, self.reduce)
        self.assertEqual((found["problems"], len(found["replayed"])), ([], 6))


class TreeTests(unittest.TestCase):
    FILES = ("src/ocudu_cuda_isac/evaluation/deployment.py", "scripts/run_demo.py", "scripts/show_demo.py",
             "tests/unit/test_advisor_demo.py", "tests/unit/advisor_demo_double.py",
             "tests/unit/test_advisor_demo_driver.py", "tests/integration/advisor_demo.py", "tests/test_accept_s4_3.py",
             "scripts/accept_s4_3.sh", "configs/integration/advisor_demo.json", "experiments/demo/profile.json",
             "experiments/demo/PROTOCOL.md", "docs/interfaces/ADVISOR_DEMO.md", "Makefile")

    def test_files_are_ascii_and_do_not_name_the_project(self):
        # The working name lives on line 1 of the top-level README and nowhere else.
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for relative in self.FILES:
            data = (ROOT / relative).read_bytes()
            self.assertTrue(data.isascii(), relative)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), relative)
        # The gates of the earlier sprints keep their lines: this sprint adds a gate and two targets and changes none.
        makefile = (ROOT / "Makefile").read_text(encoding="ascii")
        for line in ("accept-s4.2:\n\tbash scripts/accept_s4_2.sh $(if $(S41_RUN),--s41-run $(S41_RUN))\n",
                     "accept-s4.3:\n\tbash scripts/accept_s4_3.sh $(if $(S42_RUN),--s42-run $(S42_RUN)) "
                     "$(if $(LOOPS),--loops $(LOOPS))\n",
                     "demo:\n\tisac/bin/python scripts/run_demo.py $(DEMO)\n",
                     "demo-test:\n\tisac/bin/python scripts/run_demo.py --operation test $(DEMO)\n"):
            self.assertIn(line, makefile)

    def imports(self, path):
        import ast
        found = []
        for node in ast.walk(ast.parse((ROOT / path).read_text(encoding="ascii"))):
            if isinstance(node, ast.Import):
                found += [(0, alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                found.append((node.level, node.module or ""))
        return found

    def test_the_deployment_starts_no_process_and_the_runner_runs_the_code_of_the_accepted_gates(self):
        # The loop of a deployment imports the standard library and nothing else: no launcher, no reader, no clock.
        for level, name in self.imports("src/ocudu_cuda_isac/evaluation/deployment.py"):
            self.assertEqual(level, 0, name)
            self.assertIn(name.split(".")[0], sys.stdlib_module_names, name)
        loop = (ROOT / "src/ocudu_cuda_isac/evaluation/deployment.py").read_text(encoding="ascii")
        for refused in ("subprocess", "import time", "run_m1", "Popen", "monotonic(", "time_ns("):
            self.assertNotIn(refused, loop.split('"""', 2)[2], refused)
        # A visit is launched from the specification of the accepted Sprint 4.1 gate and reduced by the code of the
        # accepted Sprint 4.2 gate. The runner holds no second implementation of either.
        runner = (ROOT / "scripts/run_demo.py").read_text(encoding="ascii")
        for needed in ('ROOT / "tests" / "integration" / "mps_pacing.py"', 'ROOT / "tests" / "integration" / "demo_scorecard.py"',
                       "self.gate.build_spec(setup, item, feed)", "gate.run_build(setup, grader)", "gate.run_control(setup, grader",
                       "gate.run_mps(setup, grader)", "gate.run_schedule(setup, grader)", "self.gate.open_launch(self.setup, item)",
                       "self.gate.reduce_launch(self.setup, item)", '"-I", str(RECOUNT)', 'process["command"] += ["--live"',
                       'checks["kpi"] = self.kpi_check(ticket, card, where)'):
            self.assertIn(needed, runner, needed)
        for refused in ("reduce_radio(", "reduce_sensing(", "sense_host_command(", "receiver_command(", "Popen("):
            self.assertNotIn(refused, runner, refused)
        self.assertEqual(run_demo.KNOWN_MODELS, ("cusense_cnn",))
        # The two accepted gates and the launcher are files of earlier sprints: this sprint reads them and edits none.
        for path in run_demo.DRIVERS.values():
            self.assertTrue(path.is_file(), path)
        # The report and the replay start nothing either.
        show = (ROOT / "scripts/show_demo.py").read_text(encoding="ascii")
        for refused in ("run_m1.launch", "Popen(", "CUDA_MPS", "Bench("):
            self.assertNotIn(refused, show, refused)

    def test_the_gate_takes_its_scenarios_from_the_profile_and_its_controls_from_the_accepted_runs(self):
        config = json.loads((ROOT / "configs/integration/advisor_demo.json").read_text(encoding="ascii"))
        self.assertEqual((config["schema"], config["selector"], config["profile"]),
                         ("integration-config/advisor_demo/v1", "advisor_demo", "experiments/demo/profile.json"))
        self.assertEqual(config["control"], {"demo_scorecard": "demo_scorecard", "mps_pacing": "mps_pacing"})
        profile = json.loads((ROOT / config["profile"]).read_text(encoding="ascii"))
        limits = profile["deployment"]
        # The continuous deployment of the gate runs the warm-up loop and the graded loops of the profile, which is
        # three loops after the warm-up and three wraps.
        self.assertEqual((config["continuous"]["loops"], config["expect"]["min_loops_after_warmup"], config["expect"]["min_wraps"]),
                         (limits["warmup_loops"] + limits["graded_loops"], 3, 2))
        self.assertGreaterEqual(config["continuous"]["loops"] - limits["warmup_loops"], config["expect"]["min_loops_after_warmup"])
        driver = (ROOT / "tests/integration/advisor_demo.py").read_text(encoding="ascii")
        for needed in ('"--operation", "test"', "run_demo.main(", "dep.open_bundle(", "dep.replay_problems(",
                       "run_demo.Reducer.of(", '"not_built"'):
            self.assertIn(needed, driver, needed)


if __name__ == "__main__":
    unittest.main()
