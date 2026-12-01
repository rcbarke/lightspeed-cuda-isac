"""Check the Sprint 4.5 gate runner where it decides before anything is deployed. No compiler, NumPy or GPU is needed."""

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/accept_s4_5.sh"
NAMES = ["dsp_only", "capture_only", "ai_only", "concurrent", "reference_runtime", "time_slicing", "consumer_exit",
         "consumer_restart"]
ORDER = ["page_off", "page_remote", "page_local", "page_local", "page_remote", "page_off"]
VIEWERS = {"page_off": [], "page_remote": ["remote"], "page_local": ["local"]}


def snippet(text, opening, closing):
    """The Python that the gate passes to its interpreter between two marks of the script."""
    first = text.index(opening) + len(opening)
    return text[first:text.index(closing, first)]


def records(loops=4):
    """The two records of the shape the driver writes: a pass and four loops with the page attached, and six arms."""
    def deployment(key, frames, wraps):
        return {"directory": key, "exit_status": 0,
                "page": {"server": True, "attached": True, "viewers": ["remote"], "viewer": "remote", "loopback": True,
                         "attachments": [{"number": 1, "declared": "remote"}]},
                "shown": {"chain": {"equal": True, "emitted": frames, "coalesced": 0}, "null_frames": 0, "empty_frames": 0,
                          "unmarked": 0, "behind_first_visit": frames - 61, "wraps": wraps},
                "server": {"pid": 4343, "ended": True, "files_written": [],
                           "process": {"cpu_s": 2.75, "wall_s": 310.0, "cpu_share": 0.0089,
                                       "cpus": [0, 1, 2, 10, 11, 12, 13, 14], "cuda_visible_devices": "",
                                       "maps_cuda": False}}}

    pages = [f"{position + 1:02d}-{name}" for position, name in enumerate(NAMES)]
    seen = {"pid": 4343, "clients": [5001, 5002], "compute": [5001, 5002], "launched": [5001, 5002, 5003],
            "sampled_clients": [5001, 5002]}
    record = {"schema": "live-gui/v1", "graded": False, "rehearsal": False, "load": {"scripted": True},
              "viewers": {"kind": "browser"},
              "deployments": {"test": deployment("test", 152, 0), "continuous": deployment("continuous", 611, loops - 1)},
              "inventory": {"processes": {"test": dict(seen), "continuous": dict(seen)}},
              "screens": {"continuous": {"names": pages + ["wrap", "ended"], "pictures": 10},
                          "test": {"names": pages + ["verdicts"], "pictures": 9}}}
    arms = {name: {"viewer": viewer, "runs": [f"impact/{position:02d}-{arm}" for position, arm in enumerate(ORDER)
                                              if arm == name],
                   "windows": 1280, "gap_windows": gaps, "late_windows": 0}
            for name, viewer, gaps in (("page_off", "none", 0), ("page_remote", "remote", 1), ("page_local", "local", 3))}
    impact = {"schema": "gui-impact/v1", "graded": False, "rehearsal": False, "operation": "continuous", "gap_us": 100,
              "viewers": {"kind": "browser"}, "arms": arms,
              "runs": [{"arm": arm, "directory": f"impact/{position:02d}-{arm}",
                        "page": {"server": arm != "page_off", "viewers": list(VIEWERS[arm])}}
                       for position, arm in enumerate(ORDER)]}
    return record, impact


class AcceptS45Tests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "checkout"
        (self.root / "scripts").mkdir(parents=True)
        shutil.copy(SCRIPT, self.root / "scripts/accept_s4_5.sh")

    def run_gate(self, *arguments):
        return subprocess.run(["bash", str(self.root / "scripts/accept_s4_5.sh"), *arguments], capture_output=True,
                              text=True, timeout=120)

    def interpreter(self):
        """An interpreter that fails every command: no test runs, no build verifies and no driver writes a grade."""
        (self.root / "isac/bin").mkdir(parents=True)
        (self.root / "isac/bin/python").write_text("#!/bin/sh\nexit 1\n")
        (self.root / "isac/bin/python").chmod(0o755)

    def control(self, name, verdict="Sprint 4.4: ACCEPTED on this DGX Spark. One aggregator follows a deployment\n",
                streams=("test", "continuous")):
        where = self.root / "results/runs" / name
        (where / "kpi_stream").mkdir(parents=True)
        (where / "summary.txt").write_text("PASS  committed tree\n" + verdict)
        (where / "kpi_stream/grade.json").write_text("{}\n")
        (where / "kpi_stream/manifest.json").write_text("{}\n")
        for key in streams:
            (where / "kpi_stream" / key).mkdir()
            (where / "kpi_stream" / key / "kpi.jsonl").write_text("{}\n")
        return where

    def test_usage(self):
        done = self.run_gate("--help")
        self.assertEqual(done.returncode, 0)
        for word in ("--run-dir", "--s44-run", "--loops", "--png required|off", "--viewers browser|stand-in",
                     "--viewer-wait SECONDS", "--local-browser COMMAND", "--port N", "--core-build", "make accept-s4.4",
                     "make adapter-build-o3", "make core-build", "nvidia-cuda-mps-control and nvidia-smi",
                     "chromium or firefox", "GUI_BROWSER", "ssh -N -L 8765:127.0.0.1:8765 HOST",
                     "http://127.0.0.1:8765/?viewer=remote", "the warm-up loop included",
                     "configs/integration/live_gui.json", "either leaves the gate open"):
            self.assertIn(word, done.stdout)
        for arguments in (("--unknown",), ("--run-dir",), ("--s44-run",), ("--loops",), ("--loops", "four"),
                          ("--png", "maybe"), ("--viewers", "nobody"), ("--viewer-wait", "soon"), ("--port", "http"),
                          ("--local-browser",), ("--s43-run", "x")):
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
        for line in ("FAIL  S4.5 unit gate, run directly: python tests/unit/test_live_gui.py",
                     "FAIL  S4.5 driver on stand-in controls, run directly: python tests/unit/test_live_gui_driver.py",
                     "FAIL  S4.5 page: gui/index.html is missing, is not ASCII, names a resource outside the host, or the "
                     "fixture made no frame",
                     "FAIL  S4.5 pictures: no browser of this host drew the page of the fixture. Install chromium or "
                     "firefox, or name one with GUI_BROWSER; --png off archives the pages alone and leaves the gate open",
                     "FAIL  S4.5 adapter: build/ocudu-adapter-o3 does not verify against its receipt and the tree. Build it "
                     "as Sprint 4.1 did: make adapter-build-o3",
                     "does not verify against its receipt and the tree. Build it as Sprint 3.6 did: make core-build",
                     "FAIL  S4.5 control: no Sprint 4.4 verdict ACCEPTED on this DGX Spark with its two streams in "
                     "results/runs/s44-*",
                     "Run 'make accept-s4.4' on this host first, or name its run with --s44-run.",
                     "SKIP  S4.5 integration driver, records, third reader and verify: no adapter, no core, no listing of "
                     "the GPU, no control, no frames of the accepted stream or no browser that draws a picture"):
            self.assertIn(line, said)
        self.assertTrue(said.rstrip().endswith("Sprint 4.5: NOT ACCEPTED on this host"))
        self.assertNotIn("Sprint 4.5: ACCEPTED", said)
        self.assertNotIn("HAND  ", said)
        self.assertFalse((self.root / "run/live_gui").exists())
        # --png off asks for no browser, says that the gate stays open, and is still no acceptance.
        done = self.run_gate("--run-dir", str(self.root / "off"), "--png", "off")
        self.assertEqual(done.returncode, 1)
        said = (self.root / "off/summary.txt").read_text()
        self.assertIn("NOTE  S4.5 pictures: --png off. The pages of the screens are archived and no picture of them is "
                      "drawn: the gate stays open", said)
        self.assertNotIn("FAIL  S4.5 pictures", said)

    def test_the_control_is_the_newest_run_that_sprint_4_4_accepted_and_its_stream_is_shown_first(self):
        self.interpreter()
        # Four runs: one accepted, a newer one that failed, a newer one without the stream of its loops, and one
        # that only names the verdict in a line that is not the verdict.
        self.control("s44-spark-20261130T192532Z")
        self.control("s44-spark-20261130T200000Z", "FAIL  S4.4 test pass\nSprint 4.4: NOT ACCEPTED on this host\n")
        self.control("s44-spark-20261130T210000Z", streams=("test",))
        self.control("s44-spark-20261130T220000Z", "NOTE  the run before this one said Sprint 4.4: ACCEPTED on this DGX Spark\n")
        done = self.run_gate("--run-dir", str(self.root / "run"))
        self.assertEqual(done.returncode, 1)
        said = (self.root / "run/summary.txt").read_text()
        self.assertIn("PASS  S4.5 control: the Sprint 4.4 run s44-spark-20261130T192532Z is ACCEPTED on this DGX Spark and "
                      "holds its two deployments with their streams (kpi_stream/test/kpi.jsonl, "
                      "kpi_stream/continuous/kpi.jsonl, 4 files under kpi_stream)", said)
        # The frames of the accepted stream are made before anything is deployed. With an interpreter that fails
        # they cannot be: the gate says so, and no page is attached to a deployment.
        self.assertIn("FAIL  S4.5 the accepted stream, shown without hardware: the frames of "
                      "kpi_stream/continuous/kpi.jsonl could not be made", said)
        self.assertIn("SKIP  S4.5 integration driver, records, third reader and verify", said)
        self.assertFalse((self.root / "run/live_gui").exists())
        # A run that is named is the control or nothing is: a run that failed is refused by name.
        done = self.run_gate("--run-dir", str(self.root / "named"), "--s44-run",
                             str(self.root / "results/runs/s44-spark-20261130T200000Z"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("FAIL  S4.5 control: no Sprint 4.4 verdict ACCEPTED on this DGX Spark with its two streams in "
                      + str(self.root / "results/runs/s44-spark-20261130T200000Z"),
                      (self.root / "named/summary.txt").read_text())

    def test_the_gate_runs_what_the_plan_names(self):
        text = SCRIPT.read_text(encoding="ascii")
        for needed in ("tests/unit/test_live_gui.py -v", "tests/unit/test_live_gui_driver.py -v",
                       "tests/integration/live_gui.py --config configs/integration/live_gui.json --s44-run",
                       "--output-dir \"$run_dir/live_gui\"", "${loops:+--loops \"$loops\"}", "--png \"$png\"",
                       "--viewers \"$viewers\"", "${viewer_wait:+--viewer-wait \"$viewer_wait\"}",
                       "${local_browser:+--local-browser \"$local_browser\"}", "${port:+--port \"$port\"}",
                       "live_gui.json", "gui_impact.json", "scripts/serve_gui.py --fixture --operation test --frames",
                       "scripts/serve_gui.py --fixture --operation test --screens \"$run_dir/fixture-screens\"",
                       "scripts/serve_gui.py --replay \"$control/continuous\" --operation test --frames",
                       "scripts/serve_gui.py --live \"$out/continuous\" --snapshot \"$seq\"",
                       "cmp -s \"$run_dir/wrap-again.html\" \"$out/screens/continuous/wrap.html\"",
                       "-m ocudu_cuda_isac.telemetry --run-dir \"$out/continuous\" --verify",
                       "continuous/kpi.jsonl", "continuous/gui.log", "screens/continuous/screens.json",
                       "sha256sum \"$stream\"", "89504e470d0a1a0a", "nvidia-smi -q",
                       "scripts/native_adapter.py verify --o3", "scripts/native_core.py verify --build-dir",
                       "scripts/check_pins.py --worktrees", "accepted \"$candidate\" '4\\.4'"):
            self.assertIn(needed, text)
        # This sprint changes no native source: the gate verifies the builds and builds nothing.
        for refused in ("native_adapter.py build", "native_core.py build", "native_ocudu.py", "make_episodes",
                        "--rehearsal", "mps start"):
            self.assertNotIn(refused, text)
        # A rehearsal cannot close the gate, and neither can stand-ins for the browsers or a run without pictures.
        self.assertIn('grade["hardware_gate"] == "closed" and grade["rehearsal"] is False', text)
        self.assertIn('grade["viewers"] == "browser" and grade["pictures"] == "required"', text)
        self.assertIn('grade["operations"] == ["test", "continuous"] and all(status == 0 for status in '
                      'grade["exit_statuses"].values())', text)
        self.assertIn('record["rehearsal"] is not False or impact["rehearsal"] is not False', text)
        self.assertIn("if (( failed || ! grade_ok )); then", text)
        # The driver runs only behind the builds, the listing of the GPU, the control, its frames and a browser that
        # draws, and what it asks of a person is shown on the terminal while its other lines go to its log.
        self.assertIn('if (( adapter_ok && core_ok && mps_ok && replay_ok && browser_ok )) && [[ -n "$s44_run" ]]; then',
                      text)
        self.assertIn("| tee \"$run_dir/live-gui.log\" | grep --line-buffered -E '^(live_gui: HAND|run_demo: page: )'", text)
        self.assertIn("status=${PIPESTATUS[0]}", text)
        self.assertIn('note "HAND  Now, on a second machine: start', text)
        self.assertIn("it attaches by itself to every later deployment", text)
        config = json.loads((ROOT / "configs/integration/live_gui.json").read_text(encoding="ascii"))
        self.assertEqual((config["schema"], config["selector"], config["continuous"], config["viewer"], config["expect"],
                          config["impact"]["order"]),
                         ("integration-config/live_gui/v1", "live_gui", {"loops": 4}, {"port": 8765, "wait_s": 600},
                          {"min_loops_after_warmup": 3, "min_wraps": 2, "display_hz_max": 10}, ORDER))
        # The verdict says what is graded and what is not, and names what follows.
        self.assertIn("What is graded is that the page shows what the stream holds and that its server", text)
        self.assertIn("the page is derived, no latency and no detection rate is graded from", text)
        self.assertIn("graded showing on the held-out episodes, which closes S4.3.\"", text)
        make = (ROOT / "Makefile").read_text(encoding="ascii")
        self.assertIn("accept-s4.5:\n\tbash scripts/accept_s4_5.sh $(if $(S44_RUN),--s44-run $(S44_RUN)) "
                      "$(if $(LOOPS),--loops $(LOOPS)) \\\n\t    $(if $(PNG),--png $(PNG)) "
                      "$(if $(WAIT),--viewer-wait $(WAIT)) $(if $(VIEWERS),--viewers $(VIEWERS)) \\\n\t    "
                      "$(if $(PORT),--port $(PORT)) $(if $(LOCAL_BROWSER),--local-browser \"$(LOCAL_BROWSER)\")\n", make)

    def test_the_page_is_one_file_that_names_no_resource_outside_the_host(self):
        # What the gate counts in the page, taken from the script and run as the gate runs it.
        text = SCRIPT.read_text(encoding="ascii")
        code = "outside=$(" + snippet(text, "outside=$(", "\nif [[ -f \"$page\" ]]") + "\necho \"$outside\"\n"

        def count(page):
            done = subprocess.run(["bash", "-c", f"page={page}\n{code}"], capture_output=True, text=True, timeout=60)
            return done.stdout.strip()

        self.assertEqual(count(ROOT / "gui/index.html"), "0")
        page = (ROOT / "gui/index.html").read_text(encoding="ascii")
        for added in ('<script src="https://cdn.example.org/chart.js"></script>', '<link rel="stylesheet" href="page.css">',
                      "<style>@import url(fonts.css);</style>", '<img src="logo.png">',
                      '<script>fetch("//metrics.example.org/beacon")</script>', '<iframe src="other.html"></iframe>'):
            other = self.root / "page.html"
            other.write_text(page.replace("</body>", added + "\n</body>"), encoding="ascii")
            self.assertEqual(count(other), "1", added)
        # The one address in the page is the name of the SVG namespace: the script allows that line and no other.
        self.assertEqual(page.count("http://"), 1)
        self.assertIn('var NS = "http://www.w3.org/2000/svg";', page)
        self.assertNotIn("https://", page)

    def test_the_records_are_read_with_their_viewers_and_a_frame_that_is_not_of_its_stream_is_named(self):
        # What the gate runs on the records of the driver, taken from the script and run as the gate runs it.
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "record=$(\"$python\" -c '", "' \"$out\" \\\n        2>")
        self.assertNotIn("'", code)

        def read(made, names=("live_gui.json", "gui_impact.json")):
            where = Path(tempfile.mkdtemp(dir=self.root))
            for name, value in zip(("live_gui.json", "gui_impact.json"), made):
                if name in names:
                    (where / name).write_text(json.dumps(value), encoding="ascii")
            return subprocess.run([sys.executable, "-c", code, str(where)], capture_output=True, text=True, timeout=60)

        done = read(records())
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(done.stdout.strip(),
                         "live_gui.json and gui_impact.json hold the page of the pass and of the loops: 152 and 611 frames "
                         "sent, each with the digest that its stream gives again; a browser on the second machine was "
                         "attached to both, 1 and 1 attachment(s), and none on this host; behind the first visit none of "
                         "550 frames of the loops prints n/a or holds an empty panel, through 3 wrap(s); the page server "
                         "4343 used 2.75 s of CPU in 310.0 s, 0.89 percent of one CPU, on the CPUs 0,1,2,10,11,12,13,14, "
                         "with no visible device, and wrote no file; 6 deployments of the three arms under the operation "
                         "continuous, recorded and not graded: page_off 0 of 1280 windows over 100 us and 0 late, "
                         "page_remote 1 of 1280 windows over 100 us and 0 late, page_local 3 of 1280 windows over 100 us "
                         "and 0 late; 10 and 9 screens, each with its picture")

        def broken(change, message):
            made = copy.deepcopy(records())
            change(*made)
            done = read(made)
            self.assertEqual((done.returncode, done.stdout), (1, ""), message)
            self.assertIn(message, done.stderr)
            self.assertNotIn("Traceback", done.stderr)

        broken(lambda record, impact: record.update(rehearsal=True), "a record is that of a rehearsal")
        broken(lambda record, impact: impact.update(rehearsal=True), "a record is that of a rehearsal")
        broken(lambda record, impact: record["viewers"].update(kind="stand-in"),
               "the viewers of a record are stand-ins and no browser")
        broken(lambda record, impact: impact["viewers"].update(kind="stand-in"),
               "the viewers of a record are stand-ins and no browser")
        broken(lambda record, impact: record["deployments"].pop("continuous"),
               "the record does not hold the pass and the loops")
        broken(lambda record, impact: record["deployments"]["continuous"].update(exit_status=1),
               "the deployment continuous did not end with status 0")
        # Who was attached, and from where: a browser on this host beside the pass is not what the card asks.
        broken(lambda record, impact: record["deployments"]["test"]["page"].update(viewers=["local", "remote"]),
               "the manifest of test does not record a page that was attached from the second machine alone")
        broken(lambda record, impact: record["deployments"]["continuous"]["page"].update(attached=False, viewers=[]),
               "the manifest of continuous does not record a page that was attached from the second machine alone")
        broken(lambda record, impact: record["deployments"]["continuous"]["page"].update(loopback=False),
               "on a server bound to this host")
        # Every number on the page comes from the stream: frames that are not those of the stream fail the gate.
        broken(lambda record, impact: record["deployments"]["continuous"]["shown"]["chain"].update(equal=False),
               "the frames that the server of continuous sent are not those that its stream gives")
        broken(lambda record, impact: record["deployments"]["test"]["server"].update(ended=False),
               "or it did not send the last one")
        broken(lambda record, impact: record["deployments"]["continuous"]["shown"].update(null_frames=2),
               "a frame of continuous behind the first visit prints n/a or holds an empty panel")
        broken(lambda record, impact: record["deployments"]["continuous"]["shown"].update(empty_frames=1),
               "a frame of continuous behind the first visit prints n/a or holds an empty panel")
        broken(lambda record, impact: record["deployments"]["continuous"]["shown"].update(unmarked=1),
               "or a wrap is not marked")
        # The server stays off the GPU and out of the deployment.
        broken(lambda record, impact: record["deployments"]["continuous"]["server"]["process"].update(cuda_visible_devices="0"),
               "the page server of continuous had a visible device")
        broken(lambda record, impact: record["deployments"]["test"]["server"]["process"].update(maps_cuda=True),
               "maps a CUDA library or wrote a file")
        broken(lambda record, impact: record["deployments"]["test"]["server"].update(files_written=["kpi.jsonl"]),
               "maps a CUDA library or wrote a file")
        broken(lambda record, impact: record["inventory"]["processes"]["continuous"].update(clients=[4343, 5001]),
               "the page server of continuous is in an inventory of a launch")
        broken(lambda record, impact: record["inventory"]["processes"]["test"].update(sampled_clients=[4343]),
               "the page server of test is in an inventory of a launch")
        # The three arms, each as it is named.
        broken(lambda record, impact: impact["arms"].pop("page_local"), "gui_impact.json does not hold the three arms")
        broken(lambda record, impact: impact["arms"]["page_remote"].update(runs=[]),
               "gui_impact.json does not hold the three arms")
        broken(lambda record, impact: impact.update(operation="test"), "under the operation continuous")
        broken(lambda record, impact: impact["runs"][2]["page"].update(viewers=["remote"]),
               "impact/02-page_local ran with the viewers ['remote'] and not as its arm names")
        broken(lambda record, impact: impact["runs"][0]["page"].update(server=True),
               "impact/00-page_off ran with the viewers [] and not as its arm names")
        broken(lambda record, impact: impact["runs"][1]["page"].update(viewers=["local", "remote"]),
               "impact/01-page_remote ran with the viewers ['local', 'remote'] and not as its arm names")
        # The screens: every scenario, a wrap, the table of verdicts, and a picture of each.
        broken(lambda record, impact: record["screens"]["continuous"]["names"].remove("wrap"),
               "the screens do not hold every scenario, a wrap and the table of verdicts")
        broken(lambda record, impact: record["screens"]["test"]["names"].remove("verdicts"),
               "the screens do not hold every scenario, a wrap and the table of verdicts")
        broken(lambda record, impact: record["screens"]["continuous"].update(pictures=9), "each with its picture")
        # A driver that failed a case before its last ones wrote no record: the gate says so, in one sentence.
        for names, missing in (((), "live_gui.json"), (("live_gui.json",), "gui_impact.json")):
            done = read(records(), names)
            self.assertEqual((done.returncode, done.stdout), (1, ""))
            self.assertIn(f"{missing} was not written. The driver writes gui_impact.json in its case impact", done.stderr)
            self.assertNotIn("Traceback", done.stderr)

    def test_the_grade_closes_the_gate_only_with_browsers_and_pictures_on_the_hardware(self):
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "counts=$(\"$python\" -c '", "' \"$out/grade.json\"")
        self.assertNotIn("'", code)
        statuses = {"test": 0, "continuous": 0, "impact/00-page_off": 0, "impact/01-page_remote": 0}
        grade = {"judgment": "pass", "cases": 8, "cases_passed": 8, "checks": 22, "checks_passed": 22, "checks_failed": 0,
                 "hardware_gate": "closed", "rehearsal": False, "operations": ["test", "continuous"],
                 "exit_statuses": statuses, "viewers": "browser", "pictures": "required", "page_status": "proposed"}
        path = self.root / "grade.json"

        def read(**changes):
            path.write_text(json.dumps(dict(grade, **changes)), encoding="ascii")
            return subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True, text=True, timeout=60)

        done = read()
        self.assertEqual((done.returncode, done.stdout.strip()),
                         (0, "8 of 8 cases, 22 of 22 checks, judgment pass, hardware gate closed, operations test then "
                             "continuous, viewers browser, pictures required, settings of the page server proposed"))
        for changes in ({"hardware_gate": "open: a rehearsal runs no receiver", "rehearsal": True},
                        {"hardware_gate": "open: the viewers were stand-ins and no browser", "viewers": "stand-in"},
                        {"hardware_gate": "open: no picture of a screen was drawn", "pictures": "off"},
                        {"viewers": "stand-in"}, {"pictures": "off"},
                        {"operations": ["test"], "exit_statuses": {"test": 0}},
                        {"exit_statuses": dict(statuses, continuous=1)},
                        {"exit_statuses": dict(statuses, **{"impact/01-page_remote": 2})},
                        {"checks_failed": 1, "judgment": "fail"}):
            self.assertEqual(read(**changes).returncode, 1, changes)

    def test_the_pictures_of_the_fixture_are_counted_before_anything_is_deployed(self):
        text = SCRIPT.read_text(encoding="ascii")
        code = snippet(text, "drawn=$(\"$python\" -c '", "' \\\n        \"$run_dir/fixture-screens\"")
        self.assertNotIn("'", code)
        where = self.root / "fixture-screens"
        where.mkdir()

        def read(index):
            (where / "screens.json").write_text(json.dumps(index), encoding="ascii")
            return subprocess.run([sys.executable, "-c", code, str(where)], capture_output=True, text=True, timeout=60)

        screens = [{"name": "01-smoke_replay", "png": "01-smoke_replay.png", "png_reason": None},
                   {"name": "verdicts", "png": "verdicts.png", "png_reason": None}]
        done = read({"screens": screens, "pictures": 2, "browser": "/usr/bin/chromium"})
        self.assertEqual((done.returncode, done.stdout.strip()),
                         (0, "2 of 2 pages of the fixture as pictures, drawn by /usr/bin/chromium"))
        reason = "this host has none of chromium, chromium-browser, google-chrome, google-chrome-stable, firefox on PATH"
        done = read({"screens": [dict(item, png=None, png_reason=reason) for item in screens], "pictures": 0,
                     "browser": None})
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn(reason, done.stderr)
        done = read({"screens": [], "pictures": 0, "browser": None})
        self.assertEqual(done.returncode, 1)
        self.assertIn("the fixture has no screen", done.stderr)


if __name__ == "__main__":
    unittest.main()
