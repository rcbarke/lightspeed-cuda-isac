"""Sprint 4.5 driver on stand-in controls (selector live_gui): python tests/unit/test_live_gui_driver.py

tests/integration/live_gui.py is the driver that make accept-s4.5 runs on the DGX Spark. Here it
runs as a rehearsal: the real runner, the real aggregator and the real page server, each as a
process of its own, the real sense_host of the host twin, and the launcher double of the earlier
sprints in place of the receiver, on a stand-in for the accepted Sprint 4.4 run that the driver
of that sprint produces in the same rehearsal. A reader in a thread stands in for each browser,
and a program that writes a picture for the browser that draws the screens. A rehearsal grades
every case and leaves the hardware gate open: this host has no GPU, no MPS daemon, no receiver
and no browser, and nothing of it is a showing.

  * a rehearsal passes the eight cases: the replay of the two recorded streams through the page
    server, the pass and the loops with the page attached, the inventory, the three arms of the
    impact case with gui_impact.json, the screens and the records;
  * a stream that was changed behind its server, a frame that prints n/a behind the first visit,
    a wrap that the timeline does not mark and a viewer that is not where it said it is are each
    named by the function of the driver that reads them;
  * the windows whose last record waited for the consumer are counted from the decision lines of
    a visit, and the clients of the GPU are read from the listing of the driver;
  * a rehearsal reads no listing tool of its host: a double answers behind each arm, so the case
    is the same on a host with a GPU and on one without, and what the readings say is worded
    for a host without a listing, for one whose desktop holds a browser in every arm, and for
    one where the arm on the host adds it;
  * a deployment whose viewer never attaches deploys nothing, fails its case and blocks the
    cases behind it;
  * the driver refuses an output directory that exists, a run that is no Sprint 4.4 run, a
    configuration it cannot read and a host that cannot draw a picture, and a control that did
    not pass blocks every case behind it.

It needs cmake, a C++17 compiler, NumPy, PyTorch and pybind11, as the rehearsals of the earlier
sprints do, and skips without them.
"""

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_gui_double as double  # noqa: E402

CASES = ("control", "replay", "test", "continuous", "inventory", "impact", "screens", "records")
CHECKS = 22
NAMES = ["dsp_only", "capture_only", "ai_only", "concurrent", "reference_runtime", "time_slicing", "consumer_exit",
         "consumer_restart"]
ARMS = ["page_off", "page_remote", "page_local"]
STAGE = S44_RUN = DRIVER = PROBLEM = ROOT_DIR = RUN = None


def setUpModule():
    global STAGE, S44_RUN, DRIVER, PROBLEM, ROOT_DIR
    import test_kpi_stream_driver as stage
    STAGE = stage
    stage.setUpModule()
    PROBLEM = stage.PROBLEM
    if PROBLEM is not None:
        return
    ROOT_DIR = stage.ROOT_DIR.parent / "s45"
    ROOT_DIR.mkdir()
    # The stand-in for the accepted Sprint 4.4 run: the driver of that sprint on its own stand-in control, with the
    # pass and two loops, which is one wrap, and no arm of its impact case.
    settings = stage.settings_of()
    settings["continuous"]["loops"] = 2
    settings["expect"].update(min_loops_after_warmup=1, min_wraps=1)
    settings["impact"]["order"] = []
    made = stage.drive(ROOT_DIR, "accepted", settings=settings)
    assert made["status"] == 0, made["failed"]
    S44_RUN = made["out"]
    spec = importlib.util.spec_from_file_location("live_gui_driver", ROOT / "tests/integration/live_gui.py")
    DRIVER = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(DRIVER)


def tearDownModule():
    if RUN is not None:
        RUN["scratch"].cleanup()
    if STAGE is not None:
        STAGE.tearDownModule()


def settings_of():
    """The configuration of the gate at the size of a rehearsal: two loops, and each arm of the impact case once."""
    settings = json.loads((ROOT / "configs/integration/live_gui.json").read_text(encoding="ascii"))
    settings["continuous"]["loops"] = 2
    settings["expect"].update(min_loops_after_warmup=1, min_wraps=1)
    settings["impact"].update(order=list(ARMS), loops=3)
    return settings


def drive(scratch, name="out", settings=None, profile=None, extra=(), s44_run=None, browser="draws", listing=None):
    """One run of the driver as a rehearsal, on the doubles of the Sprint 4.3 rehearsal.

    Nothing of the run is read from a tool of this host: the launcher, the browser that draws and
    the listing of the GPU are doubles, so the run is the same on a development host and on the
    DGX Spark.
    """
    out, config = Path(scratch) / name, Path(scratch) / f"{name}-config.json"
    settings = copy.deepcopy(settings or settings_of())
    listing = listing or double.Listing(settings["impact"]["order"])
    path = Path(scratch) / f"{name}-profile.json"
    path.write_text(json.dumps(profile or STAGE.CASE43.profile))
    settings["profile"] = str(path)
    config.write_text(json.dumps(settings))
    arguments = ["--config", str(config), "--s44-run", str(s44_run or S44_RUN), "--output-dir", str(out), "--rehearsal",
                 "--core-build", str(STAGE.STAGE.STAGE.STAGE.BUILD), *extra]
    said, errors, status = io.StringIO(), io.StringIO(), None
    with STAGE.CASE43.doubles(), named_browser(scratch, name, browser), \
            mock.patch.object(DRIVER, "gpu_clients", listing), contextlib.redirect_stdout(said), \
            contextlib.redirect_stderr(errors):
        try:
            status = DRIVER.main(arguments)
        except SystemExit as stop:
            status = stop.code
    made = {"status": status, "out": out, "said": said.getvalue(), "errors": errors.getvalue(), "grade": None,
            "failed": None, "listing": listing}
    if (out / "grade.json").is_file():
        made["grade"] = json.loads((out / "grade.json").read_text())
        made["failed"] = [f"{item['case']} {item['check']}: {item['detail']}" for item in made["grade"]["results"]
                          if not item["passed"]]
    return made


def named_browser(scratch, name, browser):
    """The browser that draws the screens, named for one run alone: a program that writes a picture, or none."""
    tools = Path(scratch) / f"{name}-tools"
    tools.mkdir(exist_ok=True)
    path = str(tools / "no-such-browser") if browser == "missing" else \
        double.browser(tools, works=browser == "draws")[0]
    return mock.patch.dict(os.environ, {DRIVER.screens.BROWSER_VARIABLE: path})


def passing():
    """The one rehearsal that passes: every case of this module reads it or a copy of a part of it."""
    global RUN
    if RUN is None:
        scratch = tempfile.TemporaryDirectory(dir=ROOT_DIR)
        RUN = dict(drive(scratch.name), scratch=scratch)
    return RUN


def bundle_of(run, key):
    return DRIVER.dep.open_bundle(run["out"] / key, DRIVER.run_demo.KNOWN_MODELS, strict=False)


LISTING = """
    Processes
        GPU instance ID                   : N/A
        Compute instance ID               : N/A
        Process ID                        : 2468
            Type                          : G
            Name                          : /usr/lib/xorg/Xorg
            Used GPU Memory               : 181 MiB
        GPU instance ID                   : N/A
        Compute instance ID               : N/A
        Process ID                        : 4012
            Type                          : C+G
            Name                          : /snap/firefox/5187/usr/lib/firefox/firefox
            Used GPU Memory               : 312 MiB
        GPU instance ID                   : N/A
        Compute instance ID               : N/A
        Process ID                        : 9001
            Type                          : C
            Name                          : pilot_ls
            Used GPU Memory               : 950 MiB
"""


class DriverTests(unittest.TestCase):
    def setUp(self):
        if PROBLEM is not None:
            self.skipTest(PROBLEM)
        scratch = tempfile.TemporaryDirectory(dir=ROOT_DIR)
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        # A case leaves the process as it found it: the suite runs every file in this one.
        before = (dict(os.environ), os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None)
        self.addCleanup(lambda: self.assertEqual(
            (dict(os.environ), os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None), before))

    def test_a_rehearsal_grades_every_case_and_leaves_the_hardware_gate_open(self):
        run = passing()
        self.assertEqual(run["status"], 0, run["said"][-6000:] + run["errors"][-2000:])
        grade, out = run["grade"], run["out"]
        self.assertEqual((grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks"], grade["checks_failed"],
                          grade["rehearsal"], grade["page_status"], grade["loops"], grade["viewers"], grade["pictures"]),
                         ("pass", 8, 8, CHECKS, 0, True, "proposed", 2, "stand-in", "required"))
        self.assertTrue(grade["hardware_gate"].startswith("open: a rehearsal runs no receiver"))
        self.assertEqual((grade["operations"], grade["exit_statuses"]),
                         (["test", "continuous"], {"test": 0, "continuous": 0, "impact/00-page_off": 0,
                                                   "impact/01-page_remote": 0, "impact/02-page_local": 0}))
        self.assertEqual(tuple(dict.fromkeys(item["case"] for item in grade["results"])), CASES)
        lines = (out / "grade.txt").read_text()
        self.assertEqual(lines.count("PASS  S4.5 "), CHECKS)
        self.assertNotIn("FAIL  ", lines)
        for text in (
                "S4.5 control run: the Sprint 4.4 driver graded accepted as pass, 7 of 7 cases",
                "it archived the deployments continuous, test with their streams,",
                "this gate plays them through the page server before it deploys anything; rehearsal: a rehearsed run "
                "stands in for an accepted one",
                "declares the page server of a deployment (proposed): it binds to 127.0.0.1, which is this host alone, on "
                "port 8765; it sends 10 frames per second at most, of the schema gui-frame/v1; the timeline holds 60 s; "
                "the evaluator overlay is off; and a deployment starts it only when it is told to, with --gui on. The "
                "aggregator that writes the stream runs beside every deployment, at 2 records per second.",
                "a deployment waits 60 s for its viewer, the list holds 8 scenarios, and the continuous deployment runs 2 "
                "loops, 1 after the warm-up",
                "python scripts/serve_gui.py --replay DIR --operation test --speed 4 played each stream of the Sprint 4.4 "
                "run once, without hardware, and a viewer read it as a browser does: continuous, ",
                "with one reconnect behind 6 events, which resumed with Last-Event-ID",
                "The IDs are those of the records behind the token of their stream, in order and none twice; every frame "
                "that was read has the bytes that the logic of the page gives for its record; the digest that each "
                "server chained over the frames it sent is the one that the stream gives again",
                "the last frame is marked as the last, and a viewer that holds it is told to stop asking",
                "S4.5 replay picture: on the recorded streams the page shows what the card asks: continuous: from record ",
                "frames prints n/a and none holds an empty panel; 15 scenario boundaries and 1 wrap(s) are marked on the "
                "timeline of the frame in which they happen; 0 frames grey a panel, for 0 stale records; the last frame "
                "is the table of verdicts",
                "S4.5 replay wrap: with no --operation the server takes continuous: the recording of test, ",
                "beyond every ID of the first time through, under the label Replay with a replay loop of 1, and no frame "
                "was marked as the last: a showing without the hardware always has a picture",
                "S4.5 replay read_only: the ",
                "files of the Sprint 4.4 run have the names, sizes and modification times they had before the replays: a "
                "page server opens the stream for reading and writes no file",
                "python scripts/run_demo.py --operation test --gui on launched 8 visits beside the page server, every "
                "scenario of the list exactly once and in list order, and ended with status 0: each of 8 scenarios "
                "passed the checks launch, streams, reconciled, recount, kpi",
                "S4.5 test attached: the manifest of the deployment records its page under bench.page: a server ran "
                "beside it, the process ",
                "and took viewers that say they are remote. The deployment waited ",
                "and 1 attached: viewer 1 said remote, came from 127.0.0.1:",
                "Viewers that said something else were refused 0 time(s); these viewers are stand-ins and no browser",
                "S4.5 test frames: the server read ",
                "is the one that the logic of the page gives again from kpi.jsonl: every number that a viewer was sent "
                "can be made again from the stream. It sent ",
                "frames per second in the mean against 10 at most",
                "S4.5 test verdicts: the page of the pass ends on a table with one row per scenario, 8: its verdict, its "
                "counts and the first check that failed, " + ", ".join(f"{name} functions" for name in NAMES)
                + ", as the manifest of the deployment holds them. That frame is marked as the last, and the page closes "
                "its connection on it and waits for no further event.",
                "python scripts/run_demo.py --loops 2 --gui on ran 16 visits beside the page server: every scenario in "
                "list order in each of 2 loops, 1 after the warm-up, with 1 wrap(s) from the last scenario to the first",
                "S4.5 continuous picture: in the operation continuous the page always shows measurements: from record ",
                "frames prints n/a and none holds an empty panel, through every transition and through 1 wrap(s); the "
                "three tiles keep the values of the newest visit that measured them. A panel is greyed only where the "
                "stream says stale: 0 frames for 0 stale records. The timeline marks each of 15 scenario boundaries and "
                "each of 1 wraps in the frame in which it happens",
                "S4.5 inventory process: the page server is neither an MPS client nor a GPU compute process: in the "
                "deployment test it was the process ",
                "CUDA_VISIBLE_DEVICES was the empty string for it, so no CUDA context can exist in it, and its last word "
                "says that it maps no CUDA library; it listened on this host alone",
                "S4.5 inventory files: the page server opened two files, both for reading: gui/index.html and kpi.jsonl "
                "of its deployment, which the aggregator writes and no timed process does. It wrote none. A deployment "
                "of this gate holds the files of a deployment of Sprint 4.4 and one more, gui.log",
                "S4.5 inventory cost: the CPU cost of the page server is archived in its last word, recorded and not "
                "graded: test ",
                "S4.5 impact arms: 3 short deployments of dsp_only, concurrent ran in the operation continuous, which is "
                "the operation that is shown, 3 loops each and in one session, in the order page_off, page_remote, "
                "page_local",
                "the manifest of each deployment records who was attached: impact/00-page_off no server; "
                "impact/01-page_remote remote; impact/02-page_local local; these viewers are stand-ins and no browser",
                "S4.5 screens pages: python scripts/serve_gui.py --live DIR --screens OUT wrote the page of the "
                "continuous deployment for every scenario of the list, 8, each at the record in which its newest visit "
                "got its verdict, one at the newest wrap from the last scenario to the first, and one at the end; and "
                "of the pass the table of verdicts with the page of each scenario: 10 and 9 pages.",
                "Each was made again from the stream of its deployment and has the same bytes, and a replay of that "
                "stream prints the same figures under the label Replay",
                "S4.5 screens pictures: 19 pictures, one of every page, drawn by ",
                "S4.5 records record: live_gui.json holds, for the pass and for the loops, who attached to the page and "
                "from where",
                "gui_impact.json holds the 3 deployments of the three arms. Open: the magnitude of the estimate across "
                "the band"):
            self.assertIn(text, lines, text)
        # The note of the impact case: medians behind the warm-up loop, the tail over every visit, and the GPU.
        self.assertEqual(lines.count(
            "NOTE  S4.5 impact recorded and not graded, 1 deployment(s) per arm, in us: dsp_only: PUSCH service, median "
            "in us, page off 250.0 and 250.0, remote 250.0 and 250.0, local 250.0 and 250.0; page_remote against "
            "page_off +0.0 in the mean, page_local against page_off +0.0 in the mean, and two visits of one arm differ "
            "by up to 0.0."), 1)
        for text in ("concurrent: cuSense boundary, median in us, page off 129.0 and 129.0, remote 129.0 and 129.0, local "
                     "129.0 and 129.0",
                     "the tail, over every visit of an arm with its warm-up loop: page_off 0 of 12 scored windows whose "
                     "last record waited more than 100 us for the consumer, in 0 of 3 visits, 0 of them over 1 ms, the "
                     "largest 0.4 us, and 0 late window(s)",
                     "the graphics clients of the GPU, as nvidia-smi -q lists them behind each deployment, with a reader "
                     "in place of the browser of each arm: page_off 2 (Xorg, gnome-shell); page_remote 2 (Xorg, "
                     "gnome-shell); page_local 3 (Xorg, firefox, gnome-shell); the arm on this host lists firefox, which "
                     "the arm without a page does not",
                     "A wait of the last record is the time from its publication on the ring to the moment the sensor "
                     "saw it, from the marks of the decision lines"):
            self.assertIn(text, lines, text)
        # ---- What a deployment with a page leaves, and what its manifest says of it.
        for key, where in (("test", "remote"), ("continuous", "remote"), ("impact/01-page_remote", "remote"),
                           ("impact/02-page_local", "local")):
            manifest = json.loads((out / key / "manifest.json").read_text())
            page = manifest["bench"]["page"]
            self.assertEqual((page["server"], page["attached"], page["viewers"], page["viewer"], page["expect"],
                              page["loopback"], page["files_written"], [item["declared"] for item in page["attachments"]]),
                             (True, True, [where], where, where, True, [], [where]), key)
            events = [json.loads(line) for line in (out / key / "gui.log").read_text().splitlines()]
            self.assertEqual((events[0]["event"], events[-1]["event"], events[-1]["ended"], events[-1]["reason"]),
                             ("listening", "ended", True, "signal"), key)
            start = json.loads((out / key / "deployment.json").read_text())["prepared"]["page"]
            self.assertEqual((start["server"], start["viewer"], start["reads"], start["waited"]["attached"],
                              start["process"]["env"], start["process"]["url"].endswith(f"/?viewer={where}")),
                             (True, where, "kpi.jsonl", 1, {"CUDA_VISIBLE_DEVICES": ""}, True), key)
        # The page of the second machine kept asking the server that took pages of this host, and was refused.
        local = json.loads((out / "impact/02-page_local/manifest.json").read_text())["bench"]["page"]
        self.assertGreater(local["refused"]["remote"], 0)
        off = json.loads((out / "impact/00-page_off/manifest.json").read_text())["bench"]["page"]
        self.assertEqual((off, (out / "impact/00-page_off/gui.log").exists(), (out / "impact/00-page_off/kpi.jsonl").is_file()),
                         ({"server": False, "attached": False, "viewers": [], "viewer": "none",
                           "said": "no page server ran beside this deployment"}, False, True))
        # ---- The record of the card.
        record = json.loads((out / "live_gui.json").read_text())
        self.assertEqual((record["schema"], record["graded"], record["rehearsal"], record["frame_schema"],
                          record["record_schema"], record["panels"], sorted(record["deployments"]), len(record["open"]),
                          record["viewers"]["kind"], record["page"]["file"], sorted(record["replayed"])),
                         ("live-gui/v1", False, True, "gui-frame/v1", "kpi/v1",
                          ["radio", "estimate", "sensing", "system", "timeline"], ["continuous", "test"], 5, "stand-in",
                          "gui/index.html", ["s44-continuous", "s44-test"]))
        for key, item in record["deployments"].items():
            shown, server = item["shown"], item["server"]
            # A tick sends the newest frame, so a host that was busy for a tick leaves a frame unsent: what is fixed
            # is that every frame was sent or is named, not that none was left.
            self.assertEqual((shown["chain"]["equal"], shown["chain"]["emitted"] + shown["chain"]["coalesced"],
                              shown["null_frames"], shown["empty_frames"], shown["unmarked"], shown["greyed_frames"],
                              shown["final"], shown["table_final"], server["ended"], server["files_written"],
                              server["process"]["cuda_visible_devices"], server["process"]["maps_cuda"]),
                             (True, shown["frames"], 0, 0, 0, 0, True, True, True, [], "", False), key)
            self.assertEqual(shown["chain"]["sha256"], shown["chain"]["regenerated_sha256"])
            self.assertEqual([str(Path(path).resolve()) for path in server["files_read"]],
                             [str((ROOT / "gui/index.html").resolve()), str((out / key / "kpi.jsonl").resolve())])
        # The record in which the first visit is counted depends on how fast the host launches it: it is one of the
        # first, and the wraps and the boundaries follow from the list alone.
        loops = record["deployments"]["continuous"]["shown"]
        self.assertEqual((loops["wraps"], loops["scenario_boundaries"]), (1, 15))
        self.assertIn(loops["first_visit_seq"], (1, 2, 3))
        process = record["inventory"]["processes"]["continuous"]
        self.assertNotIn(process["pid"], process["clients"] + process["compute"] + process["launched"])
        self.assertEqual(process["clients"], [4701, 4703])
        # ---- The arms of the impact case.
        impact = json.loads((out / "gui_impact.json").read_text())
        self.assertEqual((impact["schema"], impact["graded"], impact["rehearsal"], impact["operation"], impact["loops"],
                          impact["order"], impact["gap_us"], sorted(impact["arms"]), len(impact["runs"])),
                         ("gui-impact/v1", False, True, "continuous", 3, ARMS, 100, sorted(ARMS), 3))
        # The listing was read once behind each arm, from the double and not from a tool of this host.
        desktop = ["Xorg", "gnome-shell"]
        self.assertEqual([(run["arm"], run["page"]["server"], run["page"]["viewers"], len(run["visits"]),
                           run["graphics_clients"]) for run in impact["runs"]],
                         [("page_off", False, [], 6, desktop), ("page_remote", True, ["remote"], 6, desktop),
                          ("page_local", True, ["local"], 6, ["Xorg", "firefox", "gnome-shell"])])
        self.assertEqual((run["listing"].calls, impact["graphics_clients_added_on_this_host"],
                          [item["pid"] for item in impact["runs"][2]["gpu_clients"]["clients"]]),
                         (3, ["firefox"], ["3312", "3540", "4102"]))
        arm = impact["arms"]["page_local"]
        self.assertEqual((arm["viewer"], arm["runs"], arm["visits"], arm["visits_with_a_sensor"], arm["windows"],
                          arm["gap_windows"], arm["over_1_ms"], arm["late_windows"], arm["service_p50_us"],
                          arm["boundary_p50_us"]),
                         ("local", ["impact/02-page_local"], 6, 3, 12, 0, 0, 0,
                          {"dsp_only": [250.0, 250.0], "concurrent": [250.0, 250.0]},
                          {"dsp_only": [], "concurrent": [129.0, 129.0]}))
        visit = impact["runs"][2]["visits"][3]
        self.assertEqual((visit["visit"], visit["warmup"], visit["waits"]["source"], visit["waits"]["windows"],
                          visit["waits"]["largest_us"], visit["sensing"]["late"], visit["radio"]["service_us"]["p50"]),
                         ("0001/concurrent", False, "sensor/decisions.jsonl", 4, 0.4, 0, 250.0))
        self.assertEqual([(item["scenario"], item["figure"], item["arms"], item["difference"], item["spread"])
                          for item in impact["comparisons"]],
                         [("dsp_only", "radio.service_us.p50", ["page_remote", "page_off"], 0.0, 0.0),
                          ("dsp_only", "radio.service_us.p50", ["page_local", "page_off"], 0.0, 0.0),
                          ("concurrent", "radio.service_us.p50", ["page_remote", "page_off"], 0.0, 0.0),
                          ("concurrent", "radio.service_us.p50", ["page_local", "page_off"], 0.0, 0.0),
                          ("concurrent", "sensing.boundary_us.p50", ["page_remote", "page_off"], 0.0, 0.0),
                          ("concurrent", "sensing.boundary_us.p50", ["page_local", "page_off"], 0.0, 0.0)])
        # ---- The screens: a page per scenario, the wrap, the end, and the table of verdicts of the pass.
        wanted = [f"{position + 1:02d}-{name}" for position, name in enumerate(NAMES)]
        self.assertEqual((record["screens"]["continuous"]["names"], record["screens"]["test"]["names"]),
                         (wanted + ["wrap", "ended"], wanted + ["verdicts"]))
        index = json.loads((out / "screens/continuous/screens.json").read_text())
        self.assertEqual((index["schema"], index["mode"], index["pictures"], index["records"],
                          index["stream_sha256"]),
                         ("gui-screens/v1", "live", 10, record["deployments"]["continuous"]["shown"]["frames"],
                          record["deployments"]["continuous"]["stream_sha256"]))
        self.assertIn("scripts/serve_gui.py --live STREAM --snapshot SEQ --output FILE writes the same bytes again",
                      index["rule"])
        table = (out / "screens/test/verdicts.html").read_text(encoding="ascii")
        self.assertIn("window.FRAME = {", table)
        self.assertIn('"table_final":true', table)
        self.assertEqual((out / "screens/test/verdicts.png").read_bytes(), double.PNG)
        # A screen is written again from the stream by the command that its index names, with the same bytes.
        wrap = next(item for item in index["screens"] if item["name"] == "wrap")
        again = DRIVER.serve_gui("--live", out / "continuous", "--snapshot", wrap["seq"], "--output",
                                 self.scratch / "again.html")
        self.assertEqual((again.returncode, (self.scratch / "again.html").read_bytes()),
                         (0, (out / "screens/continuous/wrap.html").read_bytes()), again.stderr)
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual((manifest["schema"], manifest["rehearsal"], sorted(manifest["deployments"]), manifest["files"],
                          sorted(manifest["page_sha256"])),
                         ("integration-manifest/live_gui/v1", True,
                          ["continuous", "impact/00-page_off", "impact/01-page_remote", "impact/02-page_local", "test"],
                          ["live_gui.json", "gui_impact.json", "grade.json", "grade.txt", "comparison.json"],
                          ["__init__.py", "__main__.py", "frame.py", "index.html", "screens.py", "server.py", "source.py"]))

    def test_frames_that_are_not_those_of_their_stream_are_named(self):
        run = passing()
        records = DRIVER.sources.read_recording(run["out"] / "test")
        word = DRIVER.page_server.said_of(run["out"] / "test" / "gui.log", "ended")[-1]
        facts, problems = DRIVER.chain_facts(records, word, False)
        self.assertEqual((problems, facts["equal"], facts["emitted"], facts["coalesced"]), ([], True, len(records), 0))
        # A stream that was changed behind its server gives another digest: the frames sent are not its frames.
        changed = copy.deepcopy(records)
        changed[0]["axes"]["levels_status"] = "accepted"
        facts, problems = DRIVER.chain_facts(changed, word, False)
        self.assertEqual(facts["equal"], False)
        self.assertIn("the frames that the server sent are not those that the stream gives: its digest is "
                      f"{word['frames']['sha256'][:16]} over {len(records)} frame(s)", problems[0])
        # So does a server that was told to send the evaluator overlay, read as one that was not.
        self.assertEqual(DRIVER.chain_facts(records, word, True)[0]["equal"], False)
        # A stream that holds more records than the server read.
        facts, problems = DRIVER.chain_facts(records + [records[-1]], word, False)
        self.assertIn(f"the server read {len(records)} record(s), rejected 0 and made a frame of {len(records)}, and the "
                      f"stream holds {len(records) + 1}", problems[0])
        # A tick sends the newest frame only. A frame that it left unsent is named and is in neither digest.
        digest, count = DRIVER.page_server.digest_of(records, False, "live", None, [5])
        late = copy.deepcopy(word)
        late["frames"].update(sha256=digest, emitted=count)
        late["records"].update(coalesced=1, coalesced_first=[5])
        facts, problems = DRIVER.chain_facts(records, late, False)
        self.assertEqual((problems, facts["equal"], facts["emitted"], facts["unsent"]), ([], True, len(records) - 1, [5]))
        # A server that left more frames unsent than it names cannot be checked, and that is said.
        late["records"].update(coalesced=70)
        late["frames"].update(emitted=len(records) - 70)
        self.assertIn("the server left 70 frame(s) unsent and names 1 of them: the digest of what it sent cannot be made "
                      "again", DRIVER.chain_facts(records, late, False)[1])

    def test_the_picture_of_a_stream_is_read_frame_by_frame(self):
        run = passing()
        records, made, evaluator = DRIVER.frames_of_deployment(bundle_of(run, "continuous"))
        facts, problems = DRIVER.picture_facts(records, made)
        self.assertEqual((problems, evaluator, facts["frames"], facts["null_frames"], facts["empty_frames"],
                          facts["wraps"], facts["unmarked"], facts["final"], facts["table_final"]),
                         ([], False, len(records), 0, 0, 1, 0, True, True))
        first = facts["first_visit_seq"]
        # Before the first visit is counted a figure that nothing has measured prints n/a, and that is no fault.
        self.assertIn(DRIVER.frames.NULL, DRIVER.frames.texts(made[0]))
        # Behind it a frame that prints n/a is named, and so is a panel without a line.
        broken = copy.deepcopy(made)
        broken[first + 3]["tiles"][0]["value"] = DRIVER.frames.NULL
        broken[first + 5]["panels"]["radio"]["rows"] = []
        told = DRIVER.picture_facts(records, broken)[1]
        self.assertEqual(told[:2], [f"1 frame(s) behind the first visit print n/a, first that of record {first + 3}",
                                    f"1 frame(s) behind the first visit hold an empty panel, first that of record "
                                    f"{first + 5}"])
        # A wrap that the timeline does not mark, and a scenario boundary.
        wrap = next(record["seq"] for before, record in zip(records, records[1:]) if record["loop"] > before["loop"])
        broken = copy.deepcopy(made)
        timeline = broken[wrap]["panels"]["timeline"]
        timeline["marks"] = [mark for mark in timeline["marks"] if mark["seq"] != wrap]
        told = DRIVER.picture_facts(records, broken)[1]
        self.assertEqual(told, [f"record {wrap}: the scenario dsp_only begins and the timeline marks none",
                                f"record {wrap}: loop 1 begins and the timeline marks no wrap"])
        # A panel is greyed where the stream says stale, and only there.
        broken = copy.deepcopy(made)
        broken[first + 2]["panels"]["system"]["stale"] = True
        self.assertEqual(DRIVER.picture_facts(records, broken)[1],
                         [f"1 frame(s) grey a panel where the stream is not stale, or grey none where it is, first that of "
                          f"record {first + 2}"])
        stale = copy.deepcopy(records)
        stale[first + 2]["state"] = "stale"
        self.assertEqual(len(DRIVER.picture_facts(stale, made)[1]), 1)
        # A stream without a counted visit shows no measurement at all.
        self.assertEqual(DRIVER.picture_facts(records[:first], made[:first])[1],
                         ["no record of the stream holds a counted visit"])

    def test_a_viewer_is_recorded_where_it_said_it_is(self):
        run = passing()
        remote = json.loads((run["out"] / "impact/01-page_remote/manifest.json").read_text())["bench"]["page"]
        local = json.loads((run["out"] / "impact/02-page_local/manifest.json").read_text())["bench"]["page"]
        off = json.loads((run["out"] / "impact/00-page_off/manifest.json").read_text())["bench"]["page"]
        problems = DRIVER.attachment_problems
        self.assertEqual((problems(remote, "remote", True), problems(local, "local", True)), ([], []))
        self.assertEqual(problems(remote, "local", True), ["no viewer that said it is local attached",
                                                           "a viewer attached that said it is remote"])
        self.assertEqual(problems(off, "remote", True),
                         ["the manifest records no page server with a viewer attached: no page server ran beside this "
                          "deployment"])
        # What this host sees of a connection is compared with what the viewer said. A tunnel ends in the SSH
        # daemon, and a browser of this host in itself.
        def seen(page, kind, name):
            made = copy.deepcopy(page)
            made["attachments"][0]["observed"].update(kind=kind, name=name)
            return made

        self.assertEqual(problems(seen(remote, "forwarded", "sshd-session"), "remote", False), [])
        self.assertEqual(problems(seen(remote, "unreadable", None), "remote", False), [])
        self.assertEqual(problems(seen(remote, "browser", "firefox"), "remote", False),
                         ["viewer 1 said it is remote, and its connection comes from the browser firefox on this host"])
        self.assertEqual(problems(seen(local, "browser", "firefox"), "local", False), [])
        self.assertEqual(problems(seen(local, "forwarded", "sshd"), "local", False),
                         ["viewer 1 said it is local, and its connection comes through the SSH daemon"])
        # A stand-in is a process of this host whatever it says: nothing is asked of where it is.
        self.assertEqual(problems(seen(remote, "browser", "firefox"), "remote", True), [])
        wide = dict(remote, loopback=False, bind="0.0.0.0")
        self.assertEqual(problems(wide, "remote", True), ["the server was bound to 0.0.0.0, which is not this host alone"])
        self.assertIn("viewer 1 said remote, came from 127.0.0.1:", DRIVER.seen_of(remote["attachments"]))
        self.assertIn("which the process python", DRIVER.seen_of(remote["attachments"]))
        self.assertEqual(DRIVER.seen_of([]), "none")

    def test_the_waits_of_a_visit_and_the_clients_of_the_gpu_are_read_from_their_records(self):
        visit = self.scratch / "visit"
        (visit / "sensor").mkdir(parents=True)
        (visit / "live").mkdir()

        def line(publish, seen, decided=True):
            return json.dumps({"t_publish_ns": publish, "t_decision_ns": seen + 120_000 if decided else None,
                               "marks": {"t_notify_ns": seen} if decided else None}) + "\n"

        # Four scored windows: the consumer saw the last record after 0.4, 0.5, 150 and 2,500 us. Two lines fill
        # a window and decide nothing, and the last line is still being written.
        text = line(1_000_000, 1_000_400) + line(2_000_000, None, False) + line(3_000_000, 3_000_500) \
            + line(4_000_000, 4_150_000) + line(5_000_000, None, False) + line(6_000_000, 8_500_000) \
            + line(7_000_000, 7_000_300).rstrip("\n")[:-9]
        (visit / "sensor/decisions.jsonl").write_text(text)
        self.assertEqual(DRIVER.waits_of(visit, 100),
                         {"source": "sensor/decisions.jsonl", "windows": 4, "gap_windows": 2, "over_1_ms": 1,
                          "gap_us": 100, "median_us": 0.5, "largest_us": 2500.0})
        self.assertEqual(DRIVER.waits_of(visit, 200)["gap_windows"], 1)
        # A sensor that was ended left no decision file: its live file holds the decisions it published.
        (visit / "sensor/decisions.jsonl").unlink()
        (visit / "live/sensor.jsonl").write_text(line(1_000_000, 1_000_400))
        self.assertEqual((DRIVER.waits_of(visit, 100)["source"], DRIVER.waits_of(visit, 100)["windows"]),
                         ("live/sensor.jsonl", 1))
        # A visit without a sensor has no wait.
        self.assertIsNone(DRIVER.waits_of(self.scratch, 100))
        # The clients of the GPU, as the driver lists them: graphics clients are what a browser of this host adds.
        reading = DRIVER.gpu_clients(run=lambda command, **options: types.SimpleNamespace(returncode=0, stdout=LISTING))
        self.assertEqual((reading["reason"], [(item["pid"], item["type"]) for item in reading["clients"]]),
                         (None, [("2468", "G"), ("4012", "C+G"), ("9001", "C")]))
        self.assertEqual(DRIVER.graphics_of(reading), ["Xorg", "firefox"])
        failed = DRIVER.gpu_clients(run=lambda command, **options: types.SimpleNamespace(returncode=9, stdout=""))
        self.assertEqual((failed, DRIVER.graphics_of(failed)),
                         ({"clients": None, "reason": "nvidia-smi -q ended with status 9"}, None))

        def missing(command, **options):
            raise FileNotFoundError("nvidia-smi")

        self.assertIn("nvidia-smi -q did not run: FileNotFoundError", DRIVER.gpu_clients(run=missing)["reason"])

    def test_the_readings_of_the_listing_are_worded_for_the_host_they_come_from(self):
        def runs_of(readings):
            return [{"arm": arm, "gpu_clients": reading, "graphics_clients": DRIVER.graphics_of(reading)}
                    for arm, reading in readings]

        def on(arms, silent=(), browser_everywhere=False):
            listing = double.Listing(arms, silent)
            made = []
            for arm in arms:
                reading = listing()
                if browser_everywhere and reading["clients"] is not None and arm != "page_local":
                    pid, kind, name, memory = double.Listing.BROWSER
                    reading["clients"].append({"pid": pid, "type": kind, "name": name, "used_gpu_memory": memory})
                made.append((arm, reading))
            return runs_of(made)

        # A development host: no listing tool, so no arm has a reading, and the note says why.
        none = {"clients": None, "reason": "nvidia-smi -q did not run: FileNotFoundError: nvidia-smi"}
        runs = runs_of([(arm, dict(none)) for arm in ARMS])
        self.assertEqual((DRIVER.clients_said(runs, True), DRIVER.clients_added(runs)),
                         ("the clients of the GPU: this host gave no reading, nvidia-smi -q did not run: "
                          "FileNotFoundError: nvidia-smi", None))
        # The DGX Spark in its rehearsal of 2026-12-01: the desktop held a browser already, in every arm. The arm on
        # the host then adds no client, and the note says that too.
        runs = on(ARMS, browser_everywhere=True)
        self.assertEqual((DRIVER.clients_said(runs, True), DRIVER.clients_added(runs)),
                         ("the graphics clients of the GPU, as nvidia-smi -q lists them behind each deployment, with a "
                          "reader in place of the browser of each arm: page_off 3 (Xorg, firefox, gnome-shell); "
                          "page_remote 3 (Xorg, firefox, gnome-shell); page_local 3 (Xorg, firefox, gnome-shell); the arm "
                          "on this host lists no client that the arm without a page does not", []))
        # The gate with its browsers: two deployments per arm, and the browser of the host is open behind its arms only.
        order = ["page_off", "page_remote", "page_local", "page_local", "page_remote", "page_off"]
        runs = on(order)
        self.assertEqual((DRIVER.clients_said(runs, False), DRIVER.clients_added(runs)),
                         ("the graphics clients of the GPU, as nvidia-smi -q lists them behind each deployment, while the "
                          "browser of its arm is still open: page_off 2 (Xorg, gnome-shell) and 2 (Xorg, gnome-shell); "
                          "page_remote 2 (Xorg, gnome-shell) and 2 (Xorg, gnome-shell); page_local 3 (Xorg, firefox, "
                          "gnome-shell) and 3 (Xorg, firefox, gnome-shell); the arm on this host lists firefox, which the "
                          "arm without a page does not", ["firefox"]))
        # A tool that did not answer behind one arm: that arm has no reading, and nothing is concluded without the
        # two arms that are compared.
        runs = on(ARMS, silent=("page_off",))
        self.assertEqual((DRIVER.clients_said(runs, True), DRIVER.clients_added(runs)),
                         ("the graphics clients of the GPU, as nvidia-smi -q lists them behind each deployment, with a "
                          "reader in place of the browser of each arm: page_off no reading; page_remote 2 (Xorg, "
                          "gnome-shell); page_local 3 (Xorg, firefox, gnome-shell)", None))
        # A host without a graphics client, and a gate that ran no arm.
        empty = runs_of([(arm, {"clients": [{"pid": "9001", "type": "C", "name": "pilot_ls"}], "reason": None})
                         for arm in ARMS])
        self.assertIn("page_off 0 (none); page_remote 0 (none); page_local 0 (none); the arm on this host lists no client",
                      DRIVER.clients_said(empty, False))
        self.assertEqual(DRIVER.clients_said([], False), "the clients of the GPU: no deployment ran")

    def test_screens_without_a_picture_fail_the_gate_and_png_off_leaves_it_open(self):
        run = passing()
        bundles = {key: bundle_of(run, key) for key in ("continuous", "test")}

        def screens(name, png, browser):
            setup = types.SimpleNamespace(out=self.scratch / name, args=types.SimpleNamespace(png=png), bundles=bundles,
                                          names=lambda: list(NAMES), screens={})
            setup.out.mkdir()
            grader = DRIVER.Grade()
            with named_browser(self.scratch, name, browser), contextlib.redirect_stdout(io.StringIO()):
                made = DRIVER.run_screens(setup, grader)
            return made, grader

        # A browser that draws nothing: the pages are there, and the gate has no picture of them.
        made, grader = screens("broken", "required", "fails")
        self.assertEqual([(item["check"], item["passed"]) for item in grader.results], [("pages", False), ("pictures", False)])
        self.assertIn("continuous: 10 page(s) have no picture: chromium drew no picture (status 1: this browser draws "
                      "nothing)", grader.results[0]["detail"])
        self.assertTrue((self.scratch / "broken/screens/continuous/wrap.html").is_file())
        # --png off: the pages alone, and a note in place of the check.
        made, grader = screens("off", "off", "missing")
        self.assertEqual([(item["check"], item["passed"]) for item in grader.results], [("pages", True)])
        self.assertEqual((made["continuous"]["pictures"], made["test"]["pictures"], len(made["test"]["names"])), (0, 0, 9))
        self.assertIn("NOTE  S4.5 screens --png off: the pages are archived and no picture of them was drawn, so the "
                      "hardware gate stays open", grader.lines[-1])
        self.assertEqual(sorted(path.suffix for path in (self.scratch / "off/screens/test").iterdir()),
                         [".html"] * 9 + [".json"])
        # The driver writes nothing into a deployment: a screen directory inside one is refused by the tool.
        done = DRIVER.serve_gui("--live", run["out"] / "test", "--screens", run["out"] / "test" / "screens")
        self.assertEqual(done.returncode, 2)
        self.assertIn("a tool of the page writes nothing into a deployment", done.stderr)

    def test_a_deployment_whose_viewer_never_attaches_deploys_nothing_and_blocks_what_is_behind_it(self):
        # No browser is opened: the stand-ins of this run ask for nothing.
        with mock.patch.object(DRIVER.StandIn, "run", lambda self: None):
            run = drive(self.scratch, "alone", extra=("--viewer-wait", "2"))
        self.assertEqual(run["status"], 1)
        self.assertIn("run_demo: the deployment was told to wait for a viewer, and after 2 s no such page attached: "
                      "nothing was deployed", run["errors"])
        grade = run["grade"]
        self.assertEqual((grade["judgment"], grade["cases_passed"], grade["cases_failed"], grade["exit_statuses"]),
                         ("fail", 2, 6, {"test": 2}))
        self.assertIn("test pass: the runner ended with status 2 and left no deployment", run["failed"][0])
        self.assertEqual([text.split(":")[0] for text in run["failed"][1:]],
                         [f"{case} control" for case in CASES[3:]])
        self.assertIn("the pass in the operation test did not show every scenario to function with the page attached: "
                      "the continuous deployment is not started", run["failed"][1])
        # Nothing was deployed: no visit, no stream, and the page server of the deployment was ended.
        left = run["out"] / "test"
        self.assertEqual(sorted(path.name for path in left.iterdir() if path.is_file()), ["gui.log", "prepare.txt"])
        self.assertFalse((left / "loops").exists())
        events = [json.loads(line)["event"] for line in (left / "gui.log").read_text().splitlines()]
        self.assertEqual((events[0], events[-1], "attached" in events), ("listening", "ended", False))
        for name in ("live_gui.json", "gui_impact.json", "screens"):
            self.assertFalse((run["out"] / name).exists(), name)

    def test_setup_errors_leave_no_evidence_and_a_failed_control_blocks_every_case(self):
        settings = settings_of()
        # An output directory that exists, a run that is no Sprint 4.4 run, and a host that draws no picture.
        (self.scratch / "there").mkdir()
        run = drive(self.scratch, "there")
        self.assertEqual(run["status"], 2)
        self.assertIn("already exists. Evidence is never overwritten", run["errors"])
        (self.scratch / "empty").mkdir()
        run = drive(self.scratch, "no-run", s44_run=self.scratch / "empty")
        self.assertEqual((run["status"], run["out"].exists()), (2, False))
        self.assertIn("holds no grade of the Sprint 4.4 driver: name the run directory of 'make accept-s4.4'", run["errors"])
        run = drive(self.scratch, "no-browser", browser="missing")
        self.assertEqual((run["status"], run["out"].exists()), (2, False))
        self.assertIn("no picture can be drawn: GUI_BROWSER names", run["errors"])
        self.assertIn("--png off archives the pages alone and leaves the hardware gate open", run["errors"])
        for extra, message in ((("--loops", "1"), "--loops names the warm-up loop and one loop after it at least"),
                               (("--viewer-wait", "0"), "--viewer-wait is a number of seconds above zero")):
            run = drive(self.scratch, "refused", extra=extra)
            self.assertEqual((run["status"], run["out"].exists()), (2, False), extra)
            self.assertIn(message, run["errors"])
        # A configuration that the driver cannot read.
        path = self.scratch / "config.json"

        def refused(change, message):
            made = copy.deepcopy(settings)
            change(made)
            path.write_text(json.dumps(made))
            with self.assertRaisesRegex(DRIVER.ConfigError, message):
                DRIVER.load_config(path)

        refused(lambda made: made.update(selector="kpi_stream"), "must be a integration-config/live_gui/v1 object")
        refused(lambda made: made.pop("viewer"), "must be a integration-config/live_gui/v1 object")
        refused(lambda made: made["viewer"].pop("port"), "viewer the port of the page server")
        refused(lambda made: made["continuous"].update(loops=1), "has no loop after its warm-up")
        refused(lambda made: made["impact"].update(loops=1), "has no loop after its warm-up")
        refused(lambda made: made["viewer"].update(wait_s=0), "are numbers above zero")
        refused(lambda made: made["replay"].update(speed=True), "are numbers above zero")
        refused(lambda made: made["impact"].update(order=["page_off", "page_remote"]),
                "each of page_off, page_remote, page_local once at least, or is empty")
        refused(lambda made: made["impact"].update(order=["page_off", "feed_on"]), "each of page_off, page_remote")
        refused(lambda made: made["impact"].update(scenarios=[]), "lists the scenarios of a short deployment by name")
        path.write_text("{")
        with self.assertRaisesRegex(DRIVER.ConfigError, "cannot read the configuration"):
            DRIVER.load_config(path)
        path.write_text(json.dumps(dict(settings, impact=dict(settings["impact"], order=[]))))
        self.assertEqual(DRIVER.load_config(path)["impact"]["order"], [])
        # The configuration of the gate itself: four loops, the three arms mirrored, a wait of ten minutes.
        gate = DRIVER.load_config(ROOT / "configs/integration/live_gui.json")
        self.assertEqual((gate["continuous"], gate["viewer"], gate["replay"], gate["expect"], gate["impact"]),
                         ({"loops": 4}, {"port": 8765, "wait_s": 600}, {"speed": 4},
                          {"min_loops_after_warmup": 3, "min_wraps": 2, "display_hz_max": 10},
                          {"scenarios": ["dsp_only", "concurrent"], "loops": 2, "gap_us": 100,
                           "order": ["page_off", "page_remote", "page_local", "page_local", "page_remote", "page_off"]}))
        # A control that did not pass: nothing is replayed and nothing is deployed.
        failed = self.scratch / "failed"
        failed.mkdir()
        grade = json.loads((S44_RUN / "grade.json").read_text())
        (failed / "grade.json").write_text(json.dumps(dict(grade, judgment="fail")))
        shutil.copy(S44_RUN / "manifest.json", failed / "manifest.json")
        run = drive(self.scratch, "blocked", s44_run=failed)
        self.assertEqual((run["status"], run["grade"]["cases_passed"], run["grade"]["exit_statuses"]), (1, 0, {}))
        self.assertIn("control run: ", run["failed"][0])
        self.assertIn("holds no Sprint 4.4 run that is graded pass with a closed gate", run["failed"][0])
        self.assertEqual([text.split(":")[0] for text in run["failed"][1:]], [f"{case} control" for case in CASES[1:]])
        self.assertEqual(sorted(path.name for path in run["out"].iterdir()),
                         ["comparison.json", "grade.json", "grade.txt", "manifest.json"])

    def test_a_person_is_told_when_to_open_and_when_to_close_a_browser(self):
        said = []
        viewers = DRIVER.Viewers("browser", 8765, say=said.append)
        # The order of the gate: the pass and the loops from the second machine, then the six arms.
        for where in ("remote", "remote", None, "remote", "local", "local", "remote", None):
            viewers.want(where)
        viewers.close_local()
        viewers.close()
        self.assertEqual(len(said), 3)
        self.assertIn("live_gui: HAND  on a second machine, keep `ssh -N -L 8765:127.0.0.1:8765 ", said[0])
        self.assertIn("When the next deployment says that it waits for a page, open http://127.0.0.1:8765/?viewer=remote "
                      "in a browser there, once. Leave that page open until the gate ends: it attaches by itself to "
                      "every later deployment that takes it", said[0])
        self.assertIn("live_gui: HAND  the next deployment takes a page on this host, the one that runs the gate. When it "
                      "says that it waits, open http://127.0.0.1:8765/?viewer=local in a browser here", said[1])
        self.assertIn("live_gui: HAND  now close the page http://127.0.0.1:8765/?viewer=local on this host, and quit its "
                      "browser if nothing else needs it: a browser that stays open stays a graphics client of the GPU. The "
                      "next deployment waits until the page has stopped asking", said[2])
        self.assertEqual(viewers.describe()["remote"],
                         f"a browser on a second machine, through ssh -N -L 8765:127.0.0.1:8765 {DRIVER.platform.node()}")
        # A command that the driver starts for the arm on this host is given the address, and is ended behind it.
        marker = self.scratch / "opened.txt"
        tool = self.scratch / "browser.sh"
        tool.write_text(f"#!/bin/sh\necho \"$1\" > {marker}\nexec sleep 60\n")
        tool.chmod(0o755)
        said.clear()
        port = DRIVER.free_port()
        viewers = DRIVER.Viewers("browser", port, local_browser=str(tool), say=said.append, wait_s=20)
        viewers.want("local")
        # A page is loaded from the server of its arm, so the command is started when that server answers.
        DRIVER.time.sleep(0.6)
        self.assertEqual((viewers.browser, marker.exists()), (None, False))
        records, _, _ = double.recording(self.scratch, "test", name="arm")
        served = DRIVER.page_server.Served(DRIVER.sources.Recorded(records, "test"), port=port).start()
        self.addCleanup(lambda: served.close("test"))
        for _ in range(200):
            if marker.is_file() and marker.read_text().strip():
                break
            DRIVER.time.sleep(0.05)
        self.assertEqual(marker.read_text().strip(), f"http://127.0.0.1:{port}/?viewer=local")
        process = viewers.browser
        viewers.want("local")
        self.assertIs(viewers.browser, process)
        viewers.want("remote")
        self.assertEqual((viewers.browser, process.poll() is not None), (None, True))
        self.assertIn("the browser of this host is started", said[0])
        viewers.close()
        # Stand-ins are readers in threads of the driver: one for each place, started and stopped as an arm needs.
        port = DRIVER.free_port()
        viewers = DRIVER.Viewers("stand-in", port)
        viewers.want("remote")
        self.assertEqual(sorted(viewers.tabs), ["remote"])
        viewers.want("local")
        self.assertEqual(sorted(viewers.tabs), ["local", "remote"])
        viewers.want(None)
        self.assertEqual(sorted(viewers.tabs), ["remote"])
        self.assertEqual(viewers.facts(), {"remote": {"attached": 0, "frames": 0, "refused": 0}})
        viewers.close()
        self.assertEqual(viewers.tabs, {})


if __name__ == "__main__":
    unittest.main()
