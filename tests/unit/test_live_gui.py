"""Sprint 4.5 unit gate (selector live_gui): python tests/unit/test_live_gui.py

The live page is a view of the kpi/v1 stream of a deployment. This gate checks the logic of the
page, the sources of its records and its server on recorded streams of the bench double of
Sprint 4.3 and on the smoke outputs of Sprint 0.3, with viewers that are plain connections, and
needs the standard library only: no browser, no GPU, no receiver.

  * a recorded KPI sequence is emitted in order with event IDs, and a reconnect with
    Last-Event-ID resumes with no duplicate;
  * a viewer that never reads leaves the memory of the server bounded and increments a counter
    of dropped frames, and neither it nor a viewer that is gone blocks the tick;
  * against a recorded stream the logic of the page marks a crossing of the threshold, greys a
    stale panel, prints "n/a" for a null metric and omits the evaluator overlay unless the page
    was started with it;
  * no request can write to the run directory or read outside the stream, and the server reads
    kpi.jsonl and no other file of a deployment;
  * against a recorded continuous stream of two scenarios and three loops the logic shows no
    empty panel and prints no "n/a" after the first visit, marks both wraps on the timeline,
    shows the age of every held value and greys a panel only where the stream says stale;
  * against a recorded test stream it ends on the table of verdicts and waits for no further
    event; a page that is left open asks with the ID of its last frame, is sent nothing by the
    server of the stream that ended, and attaches to the next server at its address;
  * the system panel shows the samples of a host with a GPU, and names what its driver does not
    report;
  * a replay in the operation continuous emits the first record after the last one with a new
    event ID and a replay loop of 1, a replay in the operation test closes the stream, and with
    no flag the server takes continuous;
  * the display rate is bounded at 10 frames per second, whatever the pace of the source;
  * the latency of a window is split by owner from values the stream holds, and the page names
    what it cannot split;
  * the fixture plays the smoke outputs of Sprint 0.3: four scheduled updates, one on time, one
    late, one dropped and one missing;
  * the page of one record is made again with the same bytes, and a picture of it needs a
    browser of the host;
  * the runner starts the server of the page off the GPU, waits for a viewer when it is told
    to, and says in the manifest of a deployment what attached and from where;
  * the process gives up the GPU and takes its CPUs by itself, and no case of this file changes
    the process that runs it;
  * the tree: the files of the sprint are ASCII, the page fetches nothing from outside the host
    and names only directories of this checkout, the server writes no file, and the settings of
    the page are those of the profile.
"""

import ast
import copy
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import types
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_gui_double as double  # noqa: E402
import run_demo  # noqa: E402
from ocudu_cuda_isac import replay as smoke  # noqa: E402
from ocudu_cuda_isac.evaluation.deployment import DeploymentError  # noqa: E402
from ocudu_cuda_isac.page import frame as frames  # noqa: E402
from ocudu_cuda_isac.page import screens  # noqa: E402
from ocudu_cuda_isac.page import server  # noqa: E402
from ocudu_cuda_isac.page import source as sources  # noqa: E402
from ocudu_cuda_isac.telemetry import kpi  # noqa: E402
from ocudu_cuda_isac.telemetry.kpi import KpiError  # noqa: E402

SCRATCH = RECORDED = None


def setUpModule():
    """Two recorded streams, once: a continuous deployment of three loops and a pass, of two scenarios each."""
    global SCRATCH, RECORDED
    SCRATCH = tempfile.TemporaryDirectory()
    RECORDED = {"continuous": double.recording(Path(SCRATCH.name) / "c", "continuous"),
                "test": double.recording(Path(SCRATCH.name) / "t", "test")}


def tearDownModule():
    SCRATCH.cleanup()


def process_state():
    """What no case may change of the process that runs it: (environment, CPUs)."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = None
    return dict(os.environ), cpus


def listing(directory):
    directory = Path(directory)
    return sorted((str(path.relative_to(directory)), path.stat().st_size, path.stat().st_mtime_ns)
                  for path in directory.rglob("*") if path.is_file())


def get(port, path, method="GET"):
    """One request to a server of this host: (status, headers, body)."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path)
        answer = connection.getresponse()
        return answer.status, dict(answer.getheaders()), answer.read()
    finally:
        connection.close()


class Case(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        # A case leaves its process as it found it: the cases of the other sprints run after these in one process.
        found = process_state()
        self.addCleanup(lambda: self.assertEqual(process_state(), found, "the case changed the process that ran it"))

    def records(self, operation="continuous"):
        return copy.deepcopy(RECORDED[operation][0])

    def frames(self, operation="continuous", **options):
        return list(server.frames_of(self.records(operation), **options))

    def viewer(self, *arguments, **options):
        """A viewer that is closed when its case ends."""
        made = double.Viewer(*arguments, **options)
        self.addCleanup(made.close)
        return made

    def serve(self, source, **options):
        """A server on a free port of this host whose tick the case calls: (served, clock)."""
        clock = options.pop("clock", None) or double.Clock()
        served = server.Served(source, port=options.pop("port", 0), clock=clock, **options).start()
        self.addCleanup(lambda: served.close("test") if not served.hub.closing else None)
        return served, clock

    def play(self, served, clock, viewer, ticks, step_s=0.5):
        """Tick a server and read what it sends to one viewer. Returns the events that were read."""
        made = []
        for _ in range(ticks):
            sent = served.tick()
            clock.advance(step_s)
            if sent:
                made += viewer.read(sent, timeout=5)
        return made


class PageTests(Case):
    def first_counted(self, made):
        return next(index for index, item in enumerate(made) if item["tiles"][0]["value"] != frames.NULL)

    def test_a_null_metric_prints_n_a_with_its_reason_before_the_first_visit_and_its_reason_in_a_word_after_it(self):
        made = self.frames()
        first = self.first_counted(made)
        self.assertGreater(first, 0)
        # Before the first visit has ended: every figure of a visit is "n/a", each with the reason of the stream.
        tile = made[0]["tiles"][0]
        self.assertEqual((tile["value"], tile["tone"], tile["sub"]),
                         ("n/a", "null", "starting: no visit of this deployment has ended yet"))
        row = made[0]["panels"]["radio"]["rows"][0]
        self.assertEqual((row["text"], row["tone"], row["sub"]),
                         ("n/a", "null", "starting: no visit of this deployment has ended yet"))
        self.assertIn("n/a", frames.texts(made[0]))
        # After it: no "n/a" anywhere, through every transition and both wraps. A value that does not exist prints
        # what its reason says in a word, with the reason beside it, and never zero.
        for item in made[first:]:
            self.assertNotIn(frames.NULL, frames.texts(item), item["seq"])
            self.assertEqual(frames.empty_panels(item), [], item["seq"])
        gpu = next(row for row in made[first]["panels"]["system"]["rows"] if row["label"] == "GPU")
        self.assertEqual((gpu["text"], gpu["tone"], gpu["sub"]), ("not sampled", "null", "replay: the host is not sampled"))
        o2 = next(row for row in made[first]["panels"]["system"]["rows"] if row["label"].startswith("Observer pilot LS"))
        self.assertEqual((o2["text"], o2["sub"]), ("none yet", "no visit that produces o2 has ended yet"))
        for text, starting, wanted in (("replay: the host is not sampled", False, "not sampled"),
                                       ("whatever a sampler says", False, "no value"), (None, False, "no value"),
                                       ("replay: the host is not sampled", True, "n/a")):
            self.assertEqual(frames.missing(text, starting), wanted)

    def test_continuous_marks_both_wraps_shows_the_age_of_every_held_value_and_greys_no_panel(self):
        records, made = self.records(), self.frames()
        wraps = [record["seq"] for before, record in zip(records, records[1:]) if record["loop"] > before["loop"]]
        self.assertEqual(len(wraps), 2)
        marked = sorted({mark["seq"] for item in made for mark in item["panels"]["timeline"]["marks"]
                         if mark["kind"] == "wrap"})
        self.assertEqual(marked, wraps)
        self.assertEqual([mark["text"] for mark in made[-1]["panels"]["timeline"]["marks"] if mark["kind"] == "wrap"],
                         ["loop 1", "loop 2"])
        # Every change of scenario is a boundary of the timeline, the first one included.
        changes = [records[0]["seq"]] + [record["seq"] for before, record in zip(records, records[1:])
                                         if record["scenario"]["name"] != before["scenario"]["name"]]
        self.assertEqual(sorted({mark["seq"] for item in made for mark in item["panels"]["timeline"]["marks"]
                                 if mark["kind"] == "scenario"}), changes)
        first = self.first_counted(made)
        for record, item in zip(records[first:], made[first:]):
            # A value of the kind visit names the visit it was reduced from and its age.
            radio = item["panels"]["radio"]
            self.assertEqual(radio["held"]["kind"], "visit")
            self.assertEqual(radio["held"]["text"],
                             f"from {record['radio']['visit']}, {frames.ago(record['radio']['age_s'])}")
            self.assertRegex(item["tiles"][0]["held"]["text"], r"^from \d{4}/\w+, \d+ s ago$")
            for name in frames.PANELS:
                self.assertFalse(item["panels"][name]["stale"], (item["seq"], name))
            self.assertEqual(item["header"]["badge"]["text"], "Replay")
        # The header says where the deployment is, and in what the scenario in effect differs from the first one.
        second = next(item for item in made if item["header"]["scenario"]["name"] == "dsp_only")
        self.assertEqual((second["header"]["scenario"]["position"], second["header"]["scenario"]["of"],
                          second["header"]["scenario"]["next"]), (2, 2, "concurrent"))
        self.assertEqual(second["header"]["scenario"]["differs"],
                         ["input_stage.cusense_like: off (first: o3_executed)", "runtime.cusense_like: off (first: native)"])
        self.assertEqual([fact["label"] for fact in second["header"]["facts"]],
                         ["Run", "Operation", "Loop", "Phase", "Record"])

    def test_a_value_that_the_scenario_in_effect_turns_off_is_drawn_muted_with_the_scenario_it_is_held_from(self):
        made = self.frames()
        item = next(item for item in made if item["header"]["scenario"]["name"] == "dsp_only")
        card = item["panels"]["sensing"]["branches"][0]
        self.assertEqual((card["key"], card["tone"], card["held"]["kind"]), ("cusense_like", "off", "off"))
        self.assertRegex(card["held"]["text"], r"^off in dsp_only: held from 0000/concurrent, \d+ s ago$")
        self.assertTrue(all(row["tone"] in ("off", "null") for row in card["rows"]))
        self.assertEqual(card["runtime"], frames.RUNTIMES["native"])
        self.assertEqual(card["input"], "on the receiver's own estimate (O3)")
        # While its own scenario is in effect the same value is drawn as held, not as off.
        later = next(item for item in made[made.index(item):] if item["header"]["scenario"]["name"] == "concurrent")
        self.assertEqual(later["panels"]["sensing"]["branches"][0]["tone"], "value")

    def test_a_panel_is_greyed_exactly_where_the_stream_says_stale(self):
        records = self.records()
        at = len(records) // 2
        for fault, subject, greyed in (("sampler", "gpu", ["system"]), ("feed_age", "radio", ["radio"]),
                                       ("feed_age", "sensing.cusense_like", ["sensing"]),
                                       ("feed_age", "system.ring.o3", ["estimate"]),
                                       ("transition", "0001/concurrent", ["radio", "estimate", "sensing", "timeline"]),
                                       ("visit_duration", "0001/concurrent", ["radio", "estimate", "sensing", "timeline"])):
            changed = copy.deepcopy(records)
            changed[at].update(state="stale", stale=[{"fault": fault, "subject": subject, "detail": f"{fault} of {subject}"}])
            self.assertEqual(kpi.record_problems(changed[at]), [])
            made = list(server.frames_of(changed))
            self.assertEqual(sorted(name for name in frames.PANELS if made[at]["panels"][name]["stale"]), sorted(greyed),
                             (fault, subject))
            self.assertEqual(made[at]["panels"][greyed[0]]["stale_detail"], f"{fault} of {subject}")
            self.assertEqual((made[at]["header"]["badge"]["text"], made[at]["header"]["badge"]["tone"]), ("Stale", "critical"))
            # The record before and the record behind it are not stale, and nothing of them is greyed.
            for other in (made[at - 1], made[at + 1]):
                self.assertFalse(any(other["panels"][name]["stale"] for name in frames.PANELS))
            self.assertEqual([mark["text"] for mark in made[at]["panels"]["timeline"]["marks"] if mark["kind"] == "stale"],
                             [fault])
            # A stale panel still holds its values: it is greyed, not emptied.
            self.assertEqual(frames.empty_panels(made[at]), [])

    def test_the_timeline_marks_a_crossing_of_the_threshold_when_the_decision_changes(self):
        records = self.records()
        live = [index for index, record in enumerate(records)
                if (record["sensing"]["live"]["value"] or {}).get("last") is not None]
        pairs = [(a, b) for a, b in zip(live, live[1:]) if b == a + 1
                 and records[a]["sensing"]["live"]["value"]["visit"] == records[b]["sensing"]["live"]["value"]["visit"]]
        self.assertTrue(pairs)
        before, after = pairs[0]

        def decide(index, logit):
            last = records[index]["sensing"]["live"]["value"]["last"]
            last.update(logit=logit, present=logit > last["threshold_logit"], margin=logit - last["threshold_logit"])
            return last["threshold_logit"]

        threshold = decide(before, -9.0)
        decide(after, -5.0)
        self.assertLess(-9.0, threshold)
        made = list(server.frames_of(records))
        marks = [mark for mark in made[after]["panels"]["timeline"]["marks"] if mark["kind"] == "crossing"]
        self.assertEqual([(mark["seq"], mark["text"]) for mark in marks],
                         [(records[after]["seq"], "the score crossed its threshold upwards: present")])
        timeline = made[after]["panels"]["timeline"]
        self.assertEqual((timeline["threshold"], timeline["score"][-1], timeline["present"][-1], timeline["score"][-2],
                          timeline["present"][-2]), (threshold, -5.0, True, -9.0, False))
        # Two decisions on one side of the threshold are no crossing, and neither are two visits.
        decide(after, -9.5)
        made = list(server.frames_of(records))
        self.assertEqual([mark for item in made for mark in item["panels"]["timeline"]["marks"]
                          if mark["kind"] == "crossing"], [])
        # The timeline holds the last 60 s and nothing older.
        page = frames.Page(timeline_s=2.0)
        short = [page.frame(record) for record in self.records()]
        self.assertTrue(all(min(item["panels"]["timeline"]["t"]) >= -2.0 for item in short))
        self.assertEqual(short[-1]["panels"]["timeline"]["t"][-1], 0.0)
        self.assertLessEqual(len(short[-1]["panels"]["timeline"]["t"]), 5)

    def test_the_evaluator_overlay_exists_only_in_a_page_that_was_started_with_it(self):
        records = self.records()
        self.assertTrue(any("evaluator" in record for record in records))
        without, with_it = list(server.frames_of(records)), list(server.frames_of(records, evaluator=True))
        for item in without:
            self.assertIsNone(item["panels"]["sensing"]["evaluator"])
            self.assertFalse(item["evaluator_view"])
            text = json.dumps(item)
            for word in ("False alerts", "Timely presence", "Position error", "target-present"):
                self.assertNotIn(word, text)
        shown = [item for item in with_it if item["panels"]["sensing"]["evaluator"] is not None]
        self.assertTrue(shown)
        overlay = shown[-1]["panels"]["sensing"]["evaluator"]
        self.assertEqual(overlay["rule"], "joined to the truth of the entries after the decisions of a finished visit "
                                          "were logged")
        rows = {row["label"]: row for row in overlay["cards"][0]["rows"]}
        self.assertEqual((rows["Timely presence by window"]["text"], rows["False alerts by window"]["text"],
                          rows["Timely presence by episode"]["text"]), ("2 of 2", "0 of 2", "1 of 1"))
        self.assertIn("2 eligible. Recorded beside the published figure and not graded.", rows["Position error"]["sub"])
        # Everything else of the two pages is the same.
        for one, other in zip(without, with_it):
            other = copy.deepcopy(other)
            other["panels"]["sensing"]["evaluator"], other["evaluator_view"] = None, False
            self.assertEqual(one, other)

    def test_the_window_is_split_by_owner_from_the_values_of_one_visit_and_names_what_it_cannot_split(self):
        records, made = self.records(), self.frames()
        index = next(index for index, record in enumerate(records)
                     if record["sensing"]["cusense_like"]["value"] is not None)
        record, window = records[index], made[index]["window"]
        latency = record["sensing"]["cusense_like"]["value"]["latency"]
        row = next(item for item in record["scenarios"] if item["scenario"] == "concurrent")
        service = row["last"]["headline"]["radio"]["service_us"]["p50"]
        show = window["showcase"]
        self.assertEqual((window["branch"], show["scenario"], show["visit"]),
                         ("cusense_like", "concurrent", record["sensing"]["cusense_like"]["visit"]))
        parts = {part["key"]: part for part in show["parts"]}
        # Air time is the acquisition, RAN the PUSCH service of the same visit, ISAC the notification to the
        # decision, and the rest what is left of the time after the last sample: all four are in the stream.
        self.assertEqual((parts["air"]["us"], parts["ran"]["us"], parts["isac"]["us"]),
                         (latency["acquisition"]["p50"], service, latency["sensor_boundary"]["p50"]))
        self.assertAlmostEqual(parts["rest"]["us"], latency["post_window"]["p50"] - service - parts["isac"]["us"])
        self.assertEqual((parts["air"]["us"], parts["ran"]["us"], parts["isac"]["us"]), (1354.427, 180.0, 129.0))
        self.assertEqual((parts["air"]["text"], parts["ran"]["text"], parts["isac"]["text"], parts["rest"]["text"]),
                         ("1,354.4 us", "180.0 us", "129.0 us", "42.6 us"))
        self.assertEqual([part["owner"] for part in show["parts"]], ["Air time", "RAN", "ISAC", "Not split"])
        self.assertAlmostEqual(sum(part["share"] for part in show["parts"]), 1.0)
        self.assertAlmostEqual(sum(part["after_share"] for part in show["parts"] if part["key"] != "air"), 1.0)
        self.assertEqual((parts["air"]["after_share_text"], parts["ran"]["share_text"], parts["ran"]["after_share_text"]),
                         (None, "10.6 percent", "51.2 percent"))
        self.assertEqual((show["total_us"], show["total_text"], show["count"], show["timely"], show["late"]),
                         (latency["first_sample_to_decision"]["p50"], "1,706.0 us", 4, "4 of 4", 0))
        self.assertEqual((window["deadline_us"], window["deadline_text"], window["scale_us"]),
                         (5000, "5,000 us (proposed)", 5000.0))
        self.assertEqual([item["key"] for item in window["legend"]], ["air", "ran", "isac", "rest"])
        said = " ".join(window["not_split"])
        for needed in ("the channel estimator inside it is not timed", "are one remainder here",
                       "Each part is a median of its own"):
            self.assertIn(needed, said)
        # While another scenario is in effect the split is still that of its visit, with an age that grows.
        ages = [item["window"]["showcase"]["age_s"] for item in made[index:index + 5]]
        self.assertEqual(ages, sorted(ages))
        self.assertTrue(all(item["window"]["showcase"]["visit"] == show["visit"] for item in made[index:index + 5]))
        self.assertRegex(show["held"], r"^from 0000/concurrent, \d+ s ago$")
        # The stages of the path carry the figures of the same values.
        path = made[index]["path"]
        self.assertEqual((path["pusch"]["text"], path["core"]["text"], path["decision"]["text"], path["tap"]["text"]),
                         ("180.0 us median service", "129.0 us median, notification to decision", "4 of 4 windows in time",
                          "12 of 12 estimates exported"))
        # A sensor that marks no notification has no ISAC part: what is behind the decode is not split, and says so.
        changed = self.records()
        for item in changed:
            value = item["sensing"]["cusense_like"]["value"]
            if value is not None:
                value["latency"]["sensor_boundary"] = kpi.summary([])
        other = list(server.frames_of(changed))[index]["window"]["showcase"]
        self.assertEqual([part["key"] for part in other["parts"]], ["air", "ran", "rest"])
        self.assertIn("this sensor marks no notification, so its part is not split", other["note"])
        # Before a window was reduced the place of the figure says so.
        self.assertEqual(made[0]["window"]["empty"], {"text": "n/a",
                                                      "reason": "starting: no visit of this deployment has ended yet"})

    def test_three_tiles_summarize_the_radio_the_decision_and_the_change_beside_the_sensor(self):
        made = self.frames()
        last = made[-2]
        radio, sensing, beside = last["tiles"]
        self.assertEqual((radio["key"], radio["value"], radio["label"]),
                         ("radio", "12 of 12", "Transport blocks decoded to the original bytes"))
        self.assertEqual(radio["sub"], "cuda PUSCH processor: CRC pass 12 of 12, payload mismatch 0")
        self.assertEqual((sensing["key"], sensing["value"]), ("sensing", "Absent"))
        self.assertIn("logit -10.500 against the frozen threshold -7.500. Median latency 1,706.0 us from the first sample "
                      "in concurrent, deadline 5,000 us (proposed).", sensing["sub"])
        self.assertEqual((beside["key"], beside["value"]), ("coexistence", "+0.0 us"))
        self.assertRegex(beside["sub"], r"^median 180\.0 us in 000\d/concurrent against 180\.0 us in 000\d/dsp_only\. Two "
                                        r"visits of one deployment: recorded, not graded\.$")
        # Until both scenarios have a visit the third tile holds no value and says which one it waits for.
        waiting = next(item for item in made if item["tiles"][0]["value"] != "n/a")
        self.assertEqual((waiting["tiles"][2]["value"], waiting["tiles"][2]["sub"]),
                         ("none yet", "no visit of dsp_only has ended yet"))
        # A block with other bytes than the original is no decoded block, and the tile says so.
        changed = self.records()
        backend = changed[-2]["radio"]["value"]["backends"]["cuda"]
        backend["outcomes"].update(decoded=11, payload_mismatch=1)
        backend["payload_mismatch"] = 1
        tile = list(server.frames_of(changed))[-2]["tiles"][0]
        self.assertEqual((tile["value"], tile["tone"]), ("11 of 12", "bad"))

    def test_the_test_stream_ends_on_the_table_of_verdicts_and_waits_for_no_further_event(self):
        records, made = self.records("test"), self.frames("test")
        self.assertEqual([item["final"] for item in made], [False] * (len(made) - 1) + [True])
        last = made[-1]
        self.assertEqual((last["phase"], last["operation"], last["program"]["table_final"]), ("ended", "test", True))
        self.assertTrue(all(not item["program"]["table_final"] for item in made[:-1]))
        rows = last["program"]["rows"]
        self.assertEqual([(row["position"], row["name"], row["verdict"], row["visits"], row["functions"], row["fails"],
                           row["first_failed"]) for row in rows],
                         [(1, "concurrent", {"text": "functions", "tone": "good"}, 1, 1, 0, None),
                          (2, "dsp_only", {"text": "functions", "tone": "good"}, 1, 1, 0, None)])
        self.assertEqual([(figure["label"], figure["text"]) for figure in rows[0]["figures"]],
                         [("decoded", "12 of 12"), ("jobs within the allowance", "12 of 12"),
                          ("PUSCH service, median", "180.0 us"), ("cusense_like windows timely", "4 of 4"),
                          ("cusense_like latency, median", "1,706.0 us")])
        self.assertEqual(last["program"]["tally"], "2 visit(s) counted: 2 function, 0 fail, 0 interrupted")
        self.assertEqual(last["program"]["caption"],
                         "One row per scenario, with its verdict, its counts and the first check that failed")
        self.assertEqual(last["header"]["ended"]["text"],
                         "The deployment ended (its manifest is written). The page waits for no further record.")
        self.assertFalse(any(row["current"] or row["next"] for row in rows))
        # A verdict that failed names its first failed check.
        failed = self.records("test")
        failed[-1]["ended"]["verdicts"][1].update(verdict="fails", first_failed="recount")
        row = list(server.frames_of(failed))[-1]["program"]["rows"][1]
        self.assertEqual((row["verdict"], row["first_failed"]), ({"text": "fails", "tone": "critical"}, "recount"))
        # The same recording that wraps is not final at its last record: its page waits for the next loop.
        looped = list(server.frames_of(records, mode="replay", operation="continuous"))
        self.assertFalse(looped[-1]["final"])
        self.assertEqual(looped[-1]["header"]["ended"]["text"],
                         "The deployment ended (its manifest is written). The recording starts again.")

    def test_a_frame_is_a_function_of_the_records_up_to_its_own(self):
        records = self.records()
        one = [server.encode(item) for item in server.frames_of(records)]
        other = [server.encode(item) for item in server.frames_of(self.records())]
        self.assertEqual(one, other)
        digest, count = server.digest_of(records)
        chained = "00" * 32
        for data in one:
            chained = server.chain(chained, data)
        self.assertEqual((digest, count), (chained, len(records)))
        self.assertTrue(all(data.isascii() and b"\n" not in data for data in one))
        self.assertEqual(json.loads(one[3])["schema"], "gui-frame/v1")
        # A page of another mode or with the overlay is another page, and its frames say which.
        self.assertNotEqual(server.digest_of(records, mode="replay")[0], digest)
        self.assertEqual({item["mode"] for item in server.frames_of(records, mode="replay")}, {"replay"})
        with self.assertRaisesRegex(KpiError, "a page shows a stream that is live, a replay or the fixture"):
            frames.Page(mode="tape")
        # A page that did not read the first record of its stream says what it cannot show.
        late = frames.Page().frame(records[20])
        self.assertIn("The first record of the stream was not read", late["header"]["notes"][0])

    def test_the_fixture_plays_the_smoke_outputs_of_sprint_0_3(self):
        episode = smoke.load_json(ROOT / "configs/smoke_replay.json")
        trace = smoke.load_json(ROOT / "configs/smoke_timing.json")
        records = sources.fixture_records(episode, trace)
        for record in records:
            self.assertEqual(kpi.record_problems(record), [], record["seq"])
        self.assertEqual(([record["seq"] for record in records], [record["phase"] for record in records].count("ended"),
                          {record["run_id"] for record in records}, {record["source"] for record in records}),
                         (list(range(len(records))), 1, {"fixture-s0.3-smoke"}, {"replay"}))
        made = list(server.frames_of(records, mode="fixture"))
        self.assertEqual({item["header"]["badge"]["text"] for item in made}, {"Fixture"})
        self.assertIn("synthetic times and inputs, no receiver, no GPU and no model", made[0]["header"]["badge"]["detail"])
        last = made[-1]
        card = last["panels"]["sensing"]["branches"][0]
        rows = {row["label"]: row for row in card["rows"]}
        # Four scheduled updates: one on time, one late, one dropped and one missing, as Sprint 0.3 counts them.
        self.assertEqual((card["title"], rows["Windows decided in time"]["text"]),
                         ("Publication trace of the smoke fixture", "1 of 4"))
        self.assertIn("1 late, 1 dropped, 1 missing, 0 invalid", rows["Windows decided in time"]["sub"])
        self.assertEqual(rows["First contributing sample to decision, deadline 100 us"]["text"], "100.0 / 100.0 us")
        self.assertEqual(last["tiles"][0]["sub"], "the fixture decodes nothing: it holds no receiver and no CRC")
        self.assertEqual(records[-1]["ended"]["counts"]["deployment"]["sensing.fixture_trace.windows.timely"], 2)
        # Each visit of the fixture ends with windows that were late or lost, and the timeline marks it.
        marks = last["panels"]["timeline"]["marks"]
        self.assertEqual([mark["kind"] for mark in marks], ["scenario", "overload", "wrap", "overload"])
        self.assertEqual(marks[1]["text"], "0000/smoke_replay: 3 window(s) late or lost")
        self.assertTrue(last["final"])
        source = sources.fixture(ROOT)
        self.assertEqual((source.mode, source.operation, source.count, source.describe()["path"]),
                         ("fixture", "continuous", len(records), None))
        # A trace that names another episode is refused as Sprint 0.3 refuses it.
        with self.assertRaisesRegex(smoke.ContractError, "trace episode/clock does not match ingress"):
            sources.fixture_records(episode, dict(trace, episode_id="other"))


    def test_the_system_panel_shows_the_samples_of_a_host_with_a_gpu_and_names_what_its_driver_does_not_report(self):
        records = double.as_live(self.records())
        at = next(index for index, record in enumerate(records) if (record.get("visits") or {}).get("counted")) + 2
        system = records[at]["system"]
        # What the aggregator samples on the DGX Spark, which the bench double of a development host never holds: the
        # GB10 shares the memory of its host, and its driver reports none of its own.
        system["gpu"].update(reason=None, value={
            "utilization_pct": 36.67, "memory_used_mib": None, "memory_total_mib": None, "power_w": 41.26,
            "temperature_c": 58.0, "not_reported": ["memory_used_mib", "memory_total_mib"], "age_s": 0.0, "restarts": 0})
        system["mps"].update(reason=None, value={"servers": [4600], "clients": [4701, 4703], "client_count": 2, "age_s": 0.0})
        system["thermal"].update(reason=None, value={"zones": 7, "max_c": 61.5, "min_c": 44.0})

        def rows(changed):
            made = list(server.frames_of(changed, mode="live"))[at]
            self.assertNotIn(frames.NULL, frames.texts(made))
            return {row["label"]: (row["text"], row["sub"]) for row in made["panels"]["system"]["rows"]}

        found = rows(records)
        self.assertEqual(found["GPU"], ("37 percent, 41.3 W, 58 C", "the driver reports no memory_used_mib, memory_total_mib"))
        self.assertEqual(found["MPS clients"], ("2", "process 4701, 4703; 1 server(s)"))
        self.assertEqual(found["Temperature"], ("61.5 C at most", "7 zone(s), coolest 44.0 C"))
        # A driver that reports the memory of its device, and one that reports nothing at all.
        system["gpu"]["value"].update(memory_used_mib=1024.0, memory_total_mib=8192.0, not_reported=[])
        self.assertEqual(rows(records)["GPU"], ("37 percent, 41.3 W, 58 C", "1,024 of 8,192 MiB in use"))
        system["gpu"]["value"].update({name: None for name in ("utilization_pct", "power_w", "temperature_c",
                                                                "memory_used_mib", "memory_total_mib")})
        self.assertEqual(rows(records)["GPU"][0], "no figure reported")
        # A daemon without a client: the list is empty, and that is a sample and no missing value.
        system["mps"]["value"].update(clients=[], client_count=0)
        self.assertEqual(rows(records)["MPS clients"], ("0", "no client attached; 1 server(s)"))


class SourceTests(Case):
    def test_a_recording_is_emitted_in_order_with_event_ids_and_a_test_replay_closes(self):
        records = self.records("test")
        source = sources.Recorded(records, "test")
        clock, got = double.Clock(), []
        self.assertEqual([item[2] for item in source.poll(clock())], [0])
        for _ in range(4 * len(records)):
            got += source.poll(clock.advance(0.25))
        made = [(record["seq"], loop, event, final) for record, loop, event, final in got]
        self.assertEqual(made, [(seq, None, seq, seq == len(records) - 1) for seq in range(1, len(records))])
        self.assertTrue(source.done)
        self.assertEqual(source.poll(clock.advance(60)), [])
        self.assertEqual((source.read, source.rejected, source.run_id), (len(records), 0, "demo"))
        # A record is due at its recorded time and not before it.
        again = sources.Recorded(records, "test")
        clock = double.Clock()
        again.poll(clock())
        self.assertEqual(again.poll(clock.advance(0.49)), [])
        self.assertEqual([item[2] for item in again.poll(clock.advance(0.02))], [1])
        # Faster than recorded: four records per recorded window.
        fast = sources.Recorded(records, "test", speed=4.0)
        clock = double.Clock()
        fast.poll(clock())
        self.assertEqual([item[2] for item in fast.poll(clock.advance(0.5))], [1, 2, 3, 4])
        for speed in (0, -1, True, "fast"):
            with self.assertRaisesRegex(KpiError, "--speed is a number above zero"):
                sources.Recorded(records, "test", speed=speed)

    def test_a_replay_in_continuous_wraps_with_a_new_event_id_and_a_replay_loop_of_1(self):
        records = self.records("test")
        # With no flag a recording is played in the operation continuous.
        source = sources.Recorded(records)
        self.assertEqual((source.operation, server.build_parser().parse_args(["--fixture"]).operation),
                         ("continuous", "continuous"))
        clock, got = double.Clock(), source.poll(double.Clock()())
        clock = double.Clock()
        source = sources.Recorded(records)
        got = source.poll(clock())
        for _ in range(3 * len(records)):
            got += source.poll(clock.advance(0.5))
        count = len(records)
        loops = [(record["seq"], loop, event, final) for record, loop, event, final in got]
        self.assertEqual(loops[:count], [(seq, 0, seq, False) for seq in range(count)])
        # The first record follows the last one with a new event ID and a replay loop of 1.
        self.assertEqual(loops[count], (0, 1, count, False))
        self.assertEqual(loops[count + 1], (1, 1, count + 1, False))
        self.assertEqual(loops[2 * count], (0, 2, 2 * count, False))
        self.assertFalse(source.done)
        self.assertTrue(all(not final for _, _, _, final in loops))
        with self.assertRaisesRegex(KpiError, "a recording is played in the operation continuous or test"):
            sources.Recorded(records, "demo")
        # A recording is played from its first record, without a gap.
        with self.assertRaisesRegex(KpiError, "record 0 carries the seq 1"):
            sources.Recorded(records[1:])
        with self.assertRaisesRegex(KpiError, "holds no complete record"):
            sources.Recorded([])
        broken = self.records("test")
        del broken[3]["state"]
        with self.assertRaisesRegex(KpiError, "record 3: state is None"):
            sources.Recorded(broken)

    def test_a_live_stream_is_read_as_it_grows_and_an_unfinished_line_is_left(self):
        records = self.records("test")
        lines = [json.dumps(record, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n" for record in records]
        where = self.scratch / "deployment"
        where.mkdir()
        source = sources.Live(where)
        self.assertEqual((source.path, source.poll(), source.opened), (where / "kpi.jsonl", [], False))
        self.assertIn("Waiting for the first record of", source.waiting_for())
        with open(source.path, "ab") as stream:
            stream.write(lines[0] + lines[1][:200])
            stream.flush()
            # One whole line and the first part of the next: the aggregator is in the middle of an append.
            self.assertEqual([item[2] for item in source.poll()], [0])
            self.assertEqual(source.poll(), [])
            stream.write(lines[1][200:] + b"not a record\n" + b'{"schema": "other/v1"}\n' + lines[2])
            stream.flush()
            self.assertEqual([item[2] for item in source.poll()], [1, 2])
            self.assertEqual((source.read, source.rejected, source.run_id, source.done), (3, 2, "demo", False))
            stream.write(b"".join(lines[3:]))
            stream.flush()
            got = source.poll()
        self.assertEqual([(item[2], item[1], item[3]) for item in got],
                         [(seq, None, seq == len(records) - 1) for seq in range(3, len(records))])
        self.assertTrue(source.done)
        self.assertEqual(source.poll(), [])
        # A stream of hours is read a piece at a time: no poll holds more of it than its piece.
        pieces = sources.Live(source.path, chunk_bytes=max(len(line) for line in lines) + 16)
        self.assertEqual(pieces.path, source.path)
        seen, polls = [], 0
        while not pieces.done:
            seen += [item[2] for item in pieces.poll()]
            polls += 1
            self.assertLess(polls, 10 * len(lines))
        self.assertEqual(seen, list(range(len(records))))
        self.assertGreater(polls, 2)
        # A recorded stream is named by its deployment or by its file. One that holds a line that is no record is
        # refused, and one that is missing says how to derive it.
        with self.assertRaisesRegex(KpiError, "holds 1 complete line.s. that are no JSON object"):
            sources.read_recording(where)
        self.assertEqual(len(sources.read_recording(RECORDED["test"][1])), len(records))
        with self.assertRaisesRegex(KpiError, "--replay --output FILE, and name that file"):
            sources.read_recording(self.scratch / "nothing")


class ServerTests(Case):
    def test_a_recorded_sequence_is_sent_in_order_with_event_ids_and_a_reconnect_resumes_without_a_duplicate(self):
        records = self.records("test")
        served, clock = self.serve(sources.Recorded(records, "test"))
        viewer = self.viewer(served.port, "remote")
        self.assertEqual(viewer.status, 200)
        got = self.play(served, clock, viewer, 6)
        self.assertEqual(viewer.numbers(), [0, 1, 2, 3, 4, 5])
        self.assertEqual([event["frame"]["seq"] for event in got], [0, 1, 2, 3, 4, 5])
        self.assertEqual({event["event"] for event in got}, {"frame"})
        token = viewer.ids()[0].rpartition("-")[0]
        self.assertEqual(viewer.ids(), [f"{token}-{seq}" for seq in range(6)])
        self.assertEqual(got[2]["frame"], list(server.frames_of(records, mode="replay"))[2])
        viewer.close()
        # The viewer is gone for three records and comes back with the ID of the last event it read.
        for _ in range(3):
            served.tick()
            clock.advance(0.5)
        back = self.viewer(served.port, "remote", last_id=viewer.ids()[-1])
        back.read(3, timeout=5)
        self.assertEqual(back.numbers(), [6, 7, 8])
        self.play(served, clock, back, len(records))
        self.assertEqual(back.numbers(), list(range(6, len(records))))
        self.assertTrue(back.events[-1]["frame"]["final"])
        # The stream closes behind its last frame, and a viewer that holds it is told to stop asking.
        self.assertEqual(back.read(1, timeout=2), [])
        self.assertTrue(back.ended)
        self.assertEqual(self.viewer(served.port, "remote", last_id=back.ids()[-1]).status, 204)
        status = served.status()
        self.assertEqual((status["records"], status["ended"], status["attached"], status["ever"], status["dropped"]),
                         ({"read": len(records), "rejected": 0, "framed": len(records), "coalesced": 0,
                           "coalesced_first": []}, True, 0, 2, 0))
        self.assertEqual((status["frames"]["emitted"], status["frames"]["final_id"], status["frames"]["sha256"]),
                         (len(records), len(records) - 1, server.digest_of(records, mode="replay")[0]))
        first, second = status["attachments"]
        self.assertEqual((first["first_id"], first["last_id"], first["sent"], first["state"], first["declared"],
                          first["reason"]), (0, 5, 6, "detached", "remote", "the viewer closed its connection"))
        self.assertEqual((second["first_id"], second["last_id"], second["sent"], second["reason"]),
                         (6, len(records) - 1, len(records) - 6, "the stream ended: the viewer holds its last frame"))
        # A viewer that arrives after the end is sent the last frame, the table of verdicts, and nothing else.
        late = self.viewer(served.port)
        late.read(2, timeout=2)
        self.assertEqual((late.numbers(), late.events[0]["frame"]["program"]["table_final"], late.ended),
                         ([len(records) - 1], True, True))

    def test_a_page_that_is_left_open_follows_the_next_stream_at_its_address(self):
        records = self.records("test")
        served, clock = self.serve(sources.Recorded(records, "test"))
        port = served.port
        tab = double.Tab(port, "remote", retry_s=0.05)
        tab.start()
        self.addCleanup(tab.stop)

        def until(reached, served):
            deadline = time.monotonic() + 20
            while not reached() and time.monotonic() < deadline:
                served.tick()
                clock.advance(0.5)
                time.sleep(0.01)
            self.assertTrue(reached())

        until(lambda: tab.finals == 1, served)
        # The page keeps the last frame and asks again with its ID, in its address. The server of the stream that
        # ended sends it nothing and attaches nothing: the page waits for no further event of that stream.
        until(lambda: tab.told_to_stop >= 3, served)
        status = served.status()
        self.assertEqual((status["ever"], status["attached"], tab.attached, tab.frames >= len(records)), (1, 0, 1, True))
        last = f"{served.hub.token}-{len(records) - 1}"
        self.assertEqual(tab.last_id, last)
        self.assertEqual(self.viewer(port, "remote", after=last).status, 204)
        # The ID in the address counts as the one in the header does: a viewer that holds an earlier frame is sent
        # what is behind it, and none twice.
        behind = self.viewer(port, "remote", after=f"{served.hub.token}-{len(records) - 4}")
        behind.read(3, timeout=5)
        self.assertEqual(behind.numbers(), [len(records) - 3, len(records) - 2, len(records) - 1])
        # The next deployment starts its server on the same address. The page that was left open attaches to it by
        # itself, with the ID of a stream that this server does not know, and starts with its newest frame.
        served.close("test")
        other = [dict(record, run_id="the-next-deployment") for record in records]
        second, _ = self.serve(sources.Recorded(other, "test"), port=port, clock=clock)
        until(lambda: tab.attached == 2 and len(tab.runs) == 2, second)
        self.assertEqual(tab.runs, {records[0]["run_id"], "the-next-deployment"})
        self.assertNotEqual(second.hub.token, last.rpartition("-")[0])
        until(lambda: tab.finals == 2, second)
        self.assertEqual(tab.last_id, f"{second.hub.token}-{len(records) - 1}")

    def test_a_viewer_from_another_stream_or_without_an_id_starts_with_the_newest_frame(self):
        records = self.records()
        served, clock = self.serve(sources.Recorded(records, "test"))
        first = self.viewer(served.port)
        self.play(served, clock, first, 8)
        for last_id in (None, "ffffffff-3", "3", "nonsense"):
            viewer = self.viewer(served.port, last_id=last_id)
            viewer.read(1, timeout=2)
            self.assertEqual(viewer.numbers(), [7], last_id)
            viewer.close()
        # The ID of a frame names its stream: the token of a deployment and the number of its record.
        token = first.ids()[0].rpartition("-")[0]
        self.assertRegex(token, r"^[0-9a-f]{8}$")
        self.assertEqual(served.hub.token, token)
        newest = get(served.port, "/frame")
        self.assertEqual((newest[0], json.loads(newest[2])["seq"]), (200, 7))

    def test_a_viewer_that_never_reads_loses_frames_and_never_blocks_the_tick(self):
        records = self.records()
        served, clock = self.serve(sources.Recorded(records), queue_frames=4, backlog_frames=16, send_buffer=4096,
                                   write_timeout_s=60.0)
        silent, reader = double.Silent(served.port, "local"), self.viewer(served.port, "remote")
        self.addCleanup(silent.close)
        deadline = time.monotonic() + 5
        while served.hub.status()["attached"] < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        began, sent, got = time.monotonic(), 0, []
        for _ in range(6 * len(records)):
            now = served.tick()
            sent += now
            clock.advance(0.5)
            got += reader.read(now, timeout=5)
        took = time.monotonic() - began
        self.assertEqual(sent, 6 * len(records))
        # Hundreds of frames went to a viewer that reads none of them: the tick never waited for it.
        self.assertLess(took, 20.0)
        mine = next(viewer for viewer in served.hub.viewers if viewer.declared == "local")
        deadline = time.monotonic() + 5
        while mine.dropped == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        # Its queue holds four frames at most and the server sixteen for a reconnect: what it could not take is
        # dropped, oldest first, and counted.
        self.assertGreater(mine.dropped, 150)
        self.assertLessEqual(len(mine.queue), 4)
        self.assertLess(mine.sent, 20)
        # Every frame is in one place: sent, dropped, queued, or the one that waits in a write.
        self.assertIn(sent - (mine.sent + mine.dropped + len(mine.queue)), (0, 1))
        self.assertLessEqual(len(served.hub.backlog), 16)
        status = served.status()
        self.assertEqual((status["dropped"], status["queue_frames"], status["frames"]["held_for_reconnect"]),
                         (mine.dropped, 4, 16))
        # The viewer beside it lost nothing to it: it read every frame, in order.
        other = next(viewer for viewer in served.hub.viewers if viewer.declared == "remote")
        self.assertEqual((len(got), other.dropped, reader.numbers()), (sent, 0, list(range(sent))))
        # No more than eight viewers are taken, so the memory of all queues is bounded as well.
        self.assertEqual((served.hub.max_viewers, server.MAX_VIEWERS, server.QUEUE_FRAMES, server.BACKLOG_FRAMES), (8, 8, 8, 64))
        extra = [self.viewer(served.port) for _ in range(served.hub.max_viewers - 2)]
        self.addCleanup(lambda: [viewer.close() for viewer in extra])
        self.assertEqual({viewer.status for viewer in extra}, {200})
        refused = self.viewer(served.port)
        self.assertEqual(refused.status, 409)
        self.assertIn("8 viewers are attached, which is the most this server takes", json.loads(refused.body)["problem"])

    def test_a_viewer_that_takes_nothing_for_the_write_timeout_is_detached(self):
        records = self.records()
        served, clock = self.serve(sources.Recorded(records), queue_frames=4, send_buffer=4096, write_timeout_s=0.3)
        silent = double.Silent(served.port)
        self.addCleanup(silent.close)
        deadline = time.monotonic() + 5
        while not served.hub.viewers and time.monotonic() < deadline:
            time.sleep(0.01)
        for _ in range(3 * len(records)):
            served.tick()
            clock.advance(0.5)
        deadline = time.monotonic() + 10
        while served.hub.viewers and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(served.hub.viewers, [])
        record = served.status()["attachments"][0]
        self.assertEqual((record["state"], record["reason"], record["declared"]),
                         ("detached", "the viewer took nothing for 0.3 s", "unspecified"))
        self.assertGreater(record["dropped"], 0)
        # A viewer that closes its connection is detached as well, at the next frame at the latest.
        gone = self.viewer(served.port)
        gone.read(1, timeout=2)
        gone.close()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and served.hub.viewers:
            served.tick()
            clock.advance(0.5)
            time.sleep(0.02)
        self.assertEqual(served.hub.viewers, [])
        self.assertEqual(served.status()["attachments"][1]["reason"], "the viewer closed its connection")

    def test_the_display_rate_is_bounded_at_10_frames_per_second(self):
        records = self.records()
        # Fifty times the recorded pace: a hundred records per second arrive at a tick that runs ten times a second.
        served, clock = self.serve(sources.Recorded(records, "test", speed=50.0))
        viewer = self.viewer(served.port)
        sent, ticks = [], 0
        while not served.ended:
            sent.append(served.tick())
            clock.advance(1.0 / served.display_hz)
            ticks += 1
            self.assertLess(ticks, 100)
        self.assertEqual(max(sent), 1)
        status = served.status()
        self.assertEqual((status["display_hz_max"], status["records"]["read"], status["records"]["framed"]),
                         (10.0, len(records), len(records)))
        self.assertEqual(status["records"]["coalesced"], len(records) - sum(sent))
        self.assertGreater(status["records"]["coalesced"], len(records) // 2)
        # The frames that were not sent are named, so that the digest of those that were can be made again.
        unsent = status["records"]["coalesced_first"]
        self.assertEqual((len(unsent), set(unsent) & set(viewer.read(sum(sent), timeout=5) and viewer.numbers())),
                         (min(status["records"]["coalesced"], server.COALESCED_KEPT), set()))
        if status["records"]["coalesced"] <= server.COALESCED_KEPT:
            self.assertEqual(server.digest_of(records, mode="replay", unsent=unsent),
                             (status["frames"]["sha256"], status["frames"]["emitted"]))
        # Frames were lost and the picture was not: each frame is whole, and the last one is always sent.
        self.assertEqual(viewer.numbers(), sorted(viewer.numbers()))
        self.assertEqual((viewer.numbers()[-1], viewer.events[-1]["frame"]["final"]), (len(records) - 1, True))
        self.assertEqual(len(viewer.events[-1]["frame"]["panels"]["timeline"]["t"]), len(records))
        for rate in (0, 10.5, 60):
            with self.assertRaisesRegex(KpiError, "the display rate is above zero and at most 10 frames per second"):
                server.Served(sources.Recorded(records), port=0, display_hz=rate)
        self.assertEqual(server.DISPLAY_HZ, 10.0)

    def test_no_request_can_write_to_the_run_directory_or_read_outside_the_stream(self):
        _, path, directory = RECORDED["test"]
        where = self.scratch / "deployment"
        shutil.copytree(directory, where)
        shutil.copy(path, where / "kpi.jsonl")
        before = listing(where)
        served, clock = self.serve(sources.Live(where))
        served.tick()
        for request in ("/deployment.json", "/kpi.jsonl", "/loops/0000/concurrent/scorecard.json", "/../deployment.json",
                        "/%2e%2e/%2e%2e/etc/passwd", "//etc/passwd", "/gui/index.html", "/events/../status/x",
                        f"/?file={where}/manifest.json", "/frame/../../manifest.json"):
            status, _, body = get(served.port, request)
            if request.startswith("/?"):
                # A query names nothing: the page is the page.
                self.assertEqual((status, body), (200, served.page))
            else:
                self.assertEqual((status, body), (404, b"no such page: this server holds /, /events, /frame and /status\n"),
                                 request)
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            for request in ("/", "/events", "/kpi.jsonl", "/status"):
                status, headers, _ = get(served.port, request, method)
                self.assertEqual((status, headers["Allow"]), (405, "GET, HEAD"), (method, request))
        self.assertEqual(get(served.port, "/", "HEAD")[::2], (200, b""))
        status, headers, body = get(served.port, "/")
        self.assertEqual((status, body, headers["Cache-Control"], headers["Content-Type"]),
                         (200, (ROOT / "gui/index.html").read_bytes(), "no-store", "text/html; charset=utf-8"))
        self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
        self.assertIn("connect-src 'self'", headers["Content-Security-Policy"])
        viewer = self.viewer(served.port)
        viewer.read(1, timeout=2)
        viewer.close()
        said = json.loads(get(served.port, "/status")[2])
        # The server read two files, the page and the stream, wrote none, and nothing of the deployment changed.
        self.assertEqual((said["files_read"], said["files_written"], said["schema"], said["loopback"], said["bind"]),
                         ([str(ROOT / "gui/index.html"), str(where / "kpi.jsonl")], [], "gui-server/v1", True, "127.0.0.1"))
        self.assertEqual(listing(where), before)
        self.assertEqual(said["source"], {"mode": "live", "path": str(where / "kpi.jsonl"), "operation": None, "speed": None})

    def test_the_server_reads_the_stream_and_no_other_file_of_the_deployment(self):
        records, path, directory = RECORDED["test"]
        # A directory that holds the stream and nothing else of its deployment gives the page of the deployment.
        alone = self.scratch / "alone"
        alone.mkdir()
        shutil.copy(path, alone / "kpi.jsonl")
        served, clock = self.serve(sources.Live(alone))
        viewer = self.viewer(served.port)
        served.tick()
        got = viewer.read(1, timeout=2)
        self.assertEqual(got[-1]["frame"], list(server.frames_of(records, mode="live"))[-1])
        self.assertEqual(served.status()["records"], {"read": len(records), "rejected": 0, "framed": len(records),
                                                      "coalesced": len(records) - 1,
                                                      "coalesced_first": list(range(len(records) - 1))[:64]})
        # A page that is no page of this server is refused before anything is served.
        other = self.scratch / "other.html"
        other.write_text("<html></html>", encoding="ascii")
        with self.assertRaisesRegex(KpiError, "is no page of this server: it is ASCII and holds <!--FRAME-->"):
            server.Served(sources.Live(alone), page_file=other, port=0)
        with self.assertRaisesRegex(KpiError, "cannot read the page"):
            server.Served(sources.Live(alone), page_file=self.scratch / "none.html", port=0)
        with self.assertRaisesRegex(KpiError, r"cannot listen on 127\.0\.0\.1:%d" % served.port):
            server.Served(sources.Live(alone), port=served.port)

    def test_a_page_that_attaches_before_the_first_record_is_told_what_it_waits_for(self):
        records = double.as_live(self.records("test"))
        where = self.scratch / "deployment"
        where.mkdir()
        served, clock = self.serve(sources.Live(where))
        self.assertEqual(get(served.port, "/frame")[0], 404)
        served.tick()
        viewer = self.viewer(served.port, "remote")
        first = viewer.read(1, timeout=2)[0]
        self.assertEqual((first["id"], first["frame"]["waiting"], first["frame"]["state"], first["frame"]["panels"]),
                         (None, True, "waiting", None))
        self.assertEqual(first["frame"]["header"]["badge"]["text"], "Waiting")
        self.assertIn("Waiting for the first record of", first["frame"]["feed"]["text"])
        # A frame without a record is sent once, has no ID and is in no digest.
        for _ in range(5):
            served.tick()
        self.assertEqual(viewer.read(1, timeout=0.3), [])
        self.assertEqual(served.status()["frames"], {"emitted": 0, "sha256": "00" * 32, "final_id": None, "last_id": None,
                                                     "held_for_reconnect": 0})
        with open(where / "kpi.jsonl", "wb") as stream:
            stream.write(json.dumps(records[0]).encode("ascii") + b"\n")
        served.tick()
        got = viewer.read(1, timeout=2)
        self.assertEqual((viewer.numbers(), got[0]["frame"]["waiting"], got[0]["frame"]["mode"]), ([0], False, "live"))
        self.assertEqual(got[0]["frame"]["header"]["badge"]["text"], "Live")

    def test_a_viewer_says_where_it_is_and_a_server_takes_only_those_it_expects(self):
        records = self.records()
        served, clock = self.serve(sources.Recorded(records), expect="remote")
        served.tick()
        local, nobody = self.viewer(served.port, "local"), self.viewer(served.port)
        self.assertEqual((local.status, nobody.status), (409, 409))
        self.assertEqual(json.loads(local.body), {"expect": "remote", "problem": "this server takes viewers that say they "
                                                                                  "are remote, and this one says local"})
        remote = self.viewer(served.port, "remote", agent="a browser on a second machine")
        remote.read(1, timeout=2)
        status = served.status()
        self.assertEqual((status["attached"], status["declared"], status["refused"], status["expect"]),
                         (1, ["remote"], {"local": 1, "unspecified": 1}, "remote"))
        self.assertEqual(sorted(status["last_refused_ns"]), ["local", "unspecified"])
        self.assertEqual(status["now_ns"], clock())
        record = status["attachments"][0]
        self.assertEqual((record["declared"], record["agent"], record["state"]),
                         ("remote", "a browser on a second machine", "attached"))
        self.assertRegex(record["peer"], r"^127\.0\.0\.1:\d+$")
        # Where the viewer is, is also read back from the kernel: the process at the other end of its connection.
        observed = record["observed"]
        if Path("/proc/net/tcp").is_file():
            self.assertEqual((observed["pid"], observed["kind"], observed["reason"]), (os.getpid(), "process", None))
        else:
            self.assertEqual((observed["pid"], observed["kind"]), (None, "unknown"))
            self.assertTrue(observed["reason"])
        # A value of ?viewer that the page does not know is no claim.
        odd = server.Hub(expect="any")
        self.assertEqual(odd.admit("unspecified"), (True, None))
        nothing = server.Hub(expect="none")
        self.assertEqual(nothing.admit("remote"), (False, "this server takes no viewer"))
        with self.assertRaisesRegex(KpiError, "a server expects viewers that are any, remote, local or none"):
            server.Hub(expect="everyone")

    def test_the_process_at_the_other_end_is_named_by_what_the_kernel_says_of_it(self):
        proc = self.scratch / "proc"
        (proc / "net").mkdir(parents=True)
        table = ("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
                 "   0: 0100007F:D431 0100007F:223D 01 00000000:00000000 00:00000000 00000000  1000        0 4242 1\n"
                 "   1: 0100007F:D432 0100007F:223D 01 00000000:00000000 00:00000000 00000000  1000        0 5151 1\n"
                 "   2: 0100007F:D433 0100007F:223D 01 00000000:00000000 00:00000000 00000000  1000        0 6060 1\n")
        (proc / "net" / "tcp").write_text(table)
        for pid, name, inode in ((77, "firefox", 4242), (78, "bash", 1), (79, "sshd-session", 6060)):
            (proc / str(pid) / "fd").mkdir(parents=True)
            (proc / str(pid) / "comm").write_text(name + "\n")
            os.symlink(f"socket:[{inode}]", proc / str(pid) / "fd" / "9")
        self.assertEqual(server.peer_of("127.0.0.1", 0xD431, proc),
                         {"pid": 77, "name": "firefox", "uid": 1000, "kind": "browser", "reason": None})
        # A socket that no process of this user holds: what a connection forwarded by an SSH daemon looks like.
        forwarded = server.peer_of("127.0.0.1", 0xD432, proc)
        self.assertEqual((forwarded["pid"], forwarded["kind"], forwarded["uid"]), (None, "unreadable", 1000))
        self.assertIn("a connection that an SSH daemon forwards looks like this", forwarded["reason"])
        # Where the session of the SSH daemon can be inspected, it is named.
        self.assertEqual(server.peer_of("127.0.0.1", 0xD433, proc),
                         {"pid": 79, "name": "sshd-session", "uid": 1000, "kind": "forwarded", "reason": None})
        self.assertEqual(server.peer_of("127.0.0.1", 9, proc)["reason"],
                         "the kernel lists no socket for this end of the connection")
        self.assertEqual(server.peer_of("127.0.0.1", 9, self.scratch / "no-proc")["kind"], "unknown")

    def test_the_process_gives_up_the_gpu_takes_its_cpus_and_says_what_it_did(self):
        cpu = sorted(os.sched_getaffinity(0))[-1] if hasattr(os, "sched_getaffinity") else None
        command = [sys.executable, str(ROOT / "scripts/serve_gui.py"), "--fixture", "--operation", "test", "--port", "0"]
        if cpu is not None:
            command += ["--cpus", str(cpu)]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", PATH=""))
        try:
            first = json.loads(process.stdout.readline())
            self.assertEqual((first["event"], first["bind"], first["loopback"], first["evaluator"], first["expect"],
                              first["source"]["mode"]), ("listening", "127.0.0.1", True, False, "any", "fixture"))
            viewer = self.viewer(first["port"], "local")
            viewer.read(8, timeout=10)
            self.assertTrue(viewer.events[-1]["frame"]["final"])
            status = json.loads(get(first["port"], "/status")[2])
        finally:
            process.terminate()
            said, errors = process.communicate(timeout=20)
        self.assertEqual(process.returncode, 0, errors)
        made = status["process"]
        # A device was named in its environment: the process emptied the variable for itself, and maps no CUDA library.
        self.assertEqual((made["cuda_visible_devices"], made["maps_cuda"]), ("", False))
        if cpu is not None:
            self.assertEqual(made["cpus"], [cpu])
        self.assertEqual((status["pid"], status["ended"], status["files_written"]), (first["pid"], True, []))
        events = [json.loads(line) for line in said.splitlines()]
        self.assertEqual([event["event"] for event in events], ["attached", "detached", "ended"])
        self.assertEqual((events[0]["declared"], events[1]["reason"], events[2]["reason"], events[2]["ended"]),
                         ("local", "the stream ended: the viewer holds its last frame", "signal", True))
        self.assertEqual(server.said_of(self.scratch / "none.log", "listening"), [])

    def test_frames_and_the_page_of_one_record_are_written_without_a_server_and_never_over_a_file(self):
        records, path, directory = RECORDED["test"]

        def run(*arguments):
            return subprocess.run([sys.executable, str(ROOT / "scripts/serve_gui.py"), *[str(item) for item in arguments]],
                                  capture_output=True, text=True, timeout=120)

        out = self.scratch / "frames.jsonl"
        done = run("--replay", path, "--frames", "--output", out)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, f"serve_gui: {len(records)} frame(s) in {out}"))
        wanted = [server.encode(item) for item in server.frames_of(records, mode="replay")]
        self.assertEqual(out.read_bytes().splitlines(), wanted)
        printed = run("--replay", path, "--frames")
        self.assertEqual(printed.stdout.encode("ascii").splitlines(), wanted)
        again = run("--replay", path, "--frames", "--output", out)
        self.assertEqual((again.returncode, again.stderr.strip()),
                         (2, f"serve_gui: {out} already exists. Evidence is never overwritten."))
        # The page of one record: the page file with that frame in it, which connects to nothing.
        page = self.scratch / "record-5.html"
        done = run("--replay", path, "--snapshot", 5, "--output", page)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, f"serve_gui: the page of record 5 is {page}"))
        text = (ROOT / "gui/index.html").read_text(encoding="ascii")
        frame = list(server.frames_of(records, mode="replay"))[5]
        self.assertEqual(page.read_text(encoding="ascii"), server.snapshot(text, frame))
        self.assertIn("<script>window.FRAME = {", page.read_text(encoding="ascii"))
        self.assertNotIn(server.FRAME_MARK, page.read_text(encoding="ascii"))
        # A frame is data: a string of it cannot end the script that carries it.
        hostile = copy.deepcopy(frame)
        hostile["run_id"] = "</script><script>alert(1)</script>"
        self.assertNotIn("</script><script>alert", server.snapshot(text, hostile))
        with self.assertRaisesRegex(KpiError, "the page holds no <!--FRAME-->"):
            server.snapshot("<html></html>", frame)
        for arguments, message in (
                (("--replay", path, "--snapshot", 99, "--output", self.scratch / "x.html"),
                 f"the stream holds no record 99: it holds 0 to {len(records) - 1}"),
                (("--replay", path, "--snapshot", 5), "--snapshot names the file of its page with --output"),
                (("--replay", self.scratch / "missing"), "--replay --output FILE, and name that file"),
                (("--replay", path, "--speed", 0), "--speed is a number above zero")):
            done = run(*arguments)
            self.assertEqual(done.returncode, 2, arguments)
            self.assertIn(message, done.stderr)
        # A tool of the page writes nothing into the deployment that it reads.
        where = self.scratch / "deployment"
        shutil.copytree(directory, where)
        shutil.copy(path, where / "kpi.jsonl")
        before = listing(where)
        done = run("--replay", where, "--frames", "--output", where / "frames.jsonl")
        self.assertEqual(done.returncode, 2)
        self.assertIn("a tool of the page writes nothing into a deployment", done.stderr)
        self.assertEqual(listing(where), before)


class ScreenTests(Case):
    def test_the_screens_of_a_stream_are_one_page_per_scenario_the_newest_wrap_and_the_last_record(self):
        records = self.records()
        chosen = screens.choose(records)
        self.assertEqual([item["name"] for item in chosen], ["01-concurrent", "02-dsp_only", "wrap", "ended"])
        by_name = {item["name"]: item for item in chosen}
        judged = {item["visit"]: record["seq"] for record in records for item in record.get("visit_ended") or []}
        # The page of a scenario is the record in which its newest counted visit got its verdict.
        self.assertEqual((by_name["01-concurrent"]["seq"], by_name["02-dsp_only"]["seq"]),
                         (judged["0002/concurrent"], judged["0002/dsp_only"]))
        wraps = [record["seq"] for before, record in zip(records, records[1:]) if record["loop"] > before["loop"]]
        self.assertEqual((by_name["wrap"]["seq"], by_name["ended"]["seq"]), (wraps[-1], records[-1]["seq"]))
        self.assertIn("into loop 2", by_name["wrap"]["why"])
        # A pass has no wrap, and its last record is the table of verdicts.
        self.assertEqual([item["name"] for item in screens.choose(self.records("test"))],
                         ["01-concurrent", "02-dsp_only", "verdicts"])
        self.assertEqual(screens.choose(self.records()[:3]), [])

    def test_a_page_that_is_made_again_has_the_same_bytes_and_a_picture_needs_a_browser(self):
        records, path, directory = RECORDED["continuous"]
        out = self.scratch / "screens"
        index = screens.write_screens(records, out, stream_path=path, mode="replay", browser=double.browser(self.scratch))
        self.assertEqual((index["schema"], index["records"], index["pictures"], index["mode"], index["evaluator"]),
                         ("gui-screens/v1", len(records), 4, "replay", False))
        self.assertEqual(index["stream_sha256"], screens.sha256(path.read_bytes()))
        self.assertEqual(json.loads((out / "screens.json").read_text(encoding="ascii")), index)
        self.assertEqual(sorted(item.name for item in out.iterdir()),
                         sorted(["screens.json"] + [f"{item['name']}.{kind}" for item in index["screens"]
                                                    for kind in ("html", "png")]))
        made = {item["seq"]: item for item in server.frames_of(records, mode="replay")}
        text = (ROOT / "gui/index.html").read_text(encoding="ascii")
        for item in index["screens"]:
            page = (out / item["page"]).read_bytes()
            self.assertEqual(page, server.snapshot(text, made[item["seq"]]).encode("ascii"))
            self.assertEqual((item["page_sha256"], item["frame_sha256"], item["png"], item["png_reason"]),
                             (screens.sha256(page), screens.sha256(server.encode(made[item["seq"]])), f"{item['name']}.png", None))
            self.assertEqual((out / item["png"]).read_bytes(), double.PNG)
        self.assertEqual(screens.problems(index, records, directory=out), [])
        # A stream that was changed afterwards does not give these pages again.
        changed = copy.deepcopy(records)
        changed[0]["axes"]["levels_status"] = "calibrated"
        self.assertEqual(len(screens.problems(index, changed)), len(index["screens"]))
        self.assertIn("made again from the stream, has other bytes", screens.problems(index, changed)[0])
        with self.assertRaisesRegex(KpiError, "already exists. Evidence is never overwritten."):
            screens.write_screens(records, out, stream_path=path, mode="replay", png=False)
        # No browser, or one that draws nothing: the pages are written, and each says why it has no picture.
        none = screens.write_screens(records, self.scratch / "none", mode="replay",
                                     browser=(None, "this host has none"))
        self.assertEqual((none["pictures"], {item["png_reason"] for item in none["screens"]}, none["stream"]),
                         (0, {"this host has none"}, None))
        broken = screens.write_screens(records, self.scratch / "broken", mode="replay",
                                       browser=double.browser(self.scratch / "none", works=False))
        self.assertEqual(broken["pictures"], 0)
        self.assertIn("chromium drew no picture (status 1: this browser draws nothing)", broken["screens"][0]["png_reason"])
        self.assertEqual(sorted(item.suffix for item in (self.scratch / "broken").iterdir()), [".html"] * 4 + [".json"])
        off = screens.write_screens(records, self.scratch / "off", mode="replay", png=False)
        self.assertEqual({item["png_reason"] for item in off["screens"]}, {"no picture was asked for"})
        # Nothing is written into the deployment that is read.
        where = self.scratch / "deployment"
        shutil.copytree(directory, where)
        shutil.copy(path, where / "kpi.jsonl")
        with self.assertRaisesRegex(KpiError, "a tool of the page writes nothing into a deployment"):
            screens.write_screens(records, where / "screens", stream_path=where / "kpi.jsonl", mode="replay", png=False)

    def test_a_browser_is_found_on_the_host_and_draws_without_a_display_and_without_the_gpu(self):
        found = {"firefox": "/usr/bin/firefox", "chromium": "/snap/bin/chromium"}
        self.assertEqual(screens.find_browser({}, found.get), ("/snap/bin/chromium", "chromium"))
        self.assertEqual(screens.find_browser({}, {"firefox": "/usr/bin/firefox"}.get), ("/usr/bin/firefox", "firefox"))
        self.assertEqual(screens.find_browser({"GUI_BROWSER": "firefox"}, found.get), ("/usr/bin/firefox", "firefox"))
        path, reason = screens.find_browser({}, {}.get)
        self.assertEqual(path, None)
        self.assertIn("this host has none of chromium, chromium-browser, google-chrome, google-chrome-stable, firefox",
                      reason)
        self.assertEqual(screens.find_browser({"GUI_BROWSER": "netscape"}, found.get),
                         (None, "GUI_BROWSER names netscape, which is no program of this host"))
        page, picture, profile = self.scratch / "a.html", self.scratch / "a.png", self.scratch / "profile"
        chromium = screens.browser_command("/usr/bin/chromium", "chromium", page, picture, profile)
        for needed in ("--headless=new", "--disable-gpu", f"--user-data-dir={profile}", f"--screenshot={picture}",
                       "--window-size=1920,3000"):
            self.assertIn(needed, chromium)
        self.assertEqual(chromium[-1], page.resolve().as_uri() + "?theme=light")
        firefox = screens.browser_command("/usr/bin/firefox", "firefox", page, picture, profile)
        self.assertEqual(firefox[:6], ["/usr/bin/firefox", "--headless", "--no-remote", "--profile", str(profile),
                                       "--window-size=1920,3000"])
        self.assertEqual(firefox[-3:-1], ["--screenshot", str(picture)])
        seen = {}

        def run(command, **options):
            seen.update(command=command, env=options["env"])
            picture.write_bytes(double.PNG)
            return subprocess.CompletedProcess(command, 0, "", "")

        page.write_text("<html></html>")
        made = screens.render_png(page, picture, ("/usr/bin/chromium", "chromium"), run)
        self.assertEqual(made, {"png": "a.png", "browser": "/usr/bin/chromium", "reason": None})
        self.assertEqual(seen["env"]["CUDA_VISIBLE_DEVICES"], "")
        # The profile of the browser was its own and is gone, and the browser of the user was not touched.
        self.assertEqual(sorted(item.name for item in self.scratch.iterdir()), ["a.html", "a.png"])


class RunnerTests(Case):
    def bench(self, **options):
        """The bench of a deployment as far as its page goes: its settings and the CPUs of its tools."""
        bench = run_demo.Bench(say=lambda line: self.said.append(line), **options)
        bench.page_settings = dict(server.DEFAULT_SETTINGS, port=0)
        bench.launch_config = {"cpus": {"tools": "", "receiver": "5-9,15-19"}}
        self.assertEqual((bench.page_quiet_s, run_demo.PAGE_QUIET_S), (8.0, 8.0))
        bench.page_quiet_s = 0.6
        self.addCleanup(lambda: bench.finish_page(0.1))
        return bench

    def setUp(self):
        super().setUp()
        self.said = []

    def test_the_runner_starts_the_page_server_waits_for_a_viewer_and_records_where_it_was(self):
        records = self.records("test")
        where = self.scratch / "deployment"
        where.mkdir()
        bench = self.bench(page=True, page_viewer="remote", page_wait_s=20.0)
        bench._start_page(where)
        facts = bench.page_facts
        self.assertEqual((facts["server"], facts["viewer"], facts["reads"], facts["process"]["bind"],
                          facts["process"]["loopback"], facts["process"]["env"], facts["process"]["log"]),
                         (True, "remote", "kpi.jsonl", "127.0.0.1", True, {"CUDA_VISIBLE_DEVICES": ""}, "gui.log"))
        port = facts["process"]["port"]
        self.assertEqual((facts["process"]["url"], bench.page_port), (f"http://127.0.0.1:{port}/?viewer=remote", port))
        self.assertRegex(facts["process"]["tunnel"], r"^ssh -N -L %d:127\.0\.0\.1:%d \S+$" % (port, port))
        self.assertIn(f"page: http://127.0.0.1:{port}/?viewer=remote on this host", self.said[0])
        self.assertEqual(facts["process"]["command"][1:5], ["-m", "ocudu_cuda_isac.page", "--live", str(where)])
        self.assertIn("--expect-viewer", facts["process"]["command"])
        tab = double.Tab(port, "remote")
        tab.start()
        self.addCleanup(tab.stop)
        bench._await_viewer()
        self.assertEqual((facts["waited"]["attached"], facts["waited"]["refused"]), (1, {}))
        self.assertTrue(any("1 viewer(s) attached after" in line and "remote from 127.0.0.1:" in line for line in self.said))
        # The deployment runs: the aggregator writes the stream, and the page sends its frames.
        with open(where / "kpi.jsonl", "wb") as stream:
            stream.write(b"".join(json.dumps(record).encode("ascii") + b"\n" for record in records[:-1]))
        deadline = time.monotonic() + 10
        while tab.frames < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        made = bench.page_record()
        self.assertEqual((made["server"], made["attached"], made["viewers"], made["viewer"], made["loopback"],
                          made["expect"], made["files_written"], made["evaluator"]),
                         (True, True, ["remote"], "remote", True, "remote", [], False))
        self.assertEqual(made["files_read"], [str(ROOT / "gui/index.html"), str(where / "kpi.jsonl")])
        self.assertEqual((made["process"]["cuda_visible_devices"], made["process"]["maps_cuda"]), ("", False))
        self.assertEqual((made["attachments"][0]["declared"], made["attachments"][0]["state"]), ("remote", "attached"))
        self.assertEqual(made["said"], "1 page(s) attached to the server of this deployment, from remote")
        # The manifest is written, the aggregator writes its last record, and the runner ends the server behind it.
        with open(where / "kpi.jsonl", "ab") as stream:
            stream.write(json.dumps(records[-1]).encode("ascii") + b"\n")
        ended = bench.finish_page(10.0)
        self.assertEqual((ended["ended_by"], ended["status"], ended["sent_the_last_frame"]), ("the runner", 0, True))
        self.assertIsNone(bench.page_process)
        self.assertIsNone(bench.finish_page())
        deadline = time.monotonic() + 5
        while tab.finals < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(tab.finals, 1)
        # What the server printed is in the log that the runner opened for it, and nowhere else in the deployment.
        self.assertEqual(sorted(path.name for path in where.iterdir()), ["gui.log", "kpi.jsonl"])
        events = [json.loads(line)["event"] for line in (where / "gui.log").read_text().splitlines()]
        self.assertEqual((events[0], events[-1]), ("listening", "ended"))
        self.assertIn("attached", events)

    def test_a_deployment_that_waits_for_a_viewer_deploys_nothing_without_one(self):
        where = self.scratch / "deployment"
        where.mkdir()
        bench = self.bench(page=True, page_viewer="remote", page_wait_s=0.8)
        bench._start_page(where)
        # The preparation of this deployment started an MPS daemon before it waited.
        stopped = []
        bench.mps_state = "started"
        bench.setup = types.SimpleNamespace(mps=types.SimpleNamespace(stop=lambda: (stopped.append("quit"), (True, "ended"))[1]))
        with self.assertRaisesRegex(DeploymentError, "told to wait for a viewer, and after 0.8 s no such page attached: "
                                                     "nothing was deployed"):
            bench._await_viewer()
        # Nothing of it is left: neither the page server nor the daemon.
        self.assertIsNone(bench.page_process)
        self.assertEqual(stopped, ["quit"])
        # A page of another kind that is still open keeps asking, and the deployment does not start beside it.
        other = self.scratch / "other"
        other.mkdir()
        bench = self.bench(page=True, page_viewer="remote", page_wait_s=2.5)
        bench._start_page(other)
        tabs = [double.Tab(bench.page_port, "remote"), double.Tab(bench.page_port, "local")]
        for tab in tabs:
            tab.start()
            self.addCleanup(tab.stop)
        with self.assertRaisesRegex(DeploymentError, "a page of another kind kept asking for the server"):
            bench._await_viewer()
        self.assertGreater(tabs[1].refused, 0)
        self.assertTrue(any("a page of another kind keeps asking for this server: close it" in line for line in self.said))
        # Without a wait a deployment starts whether a page is attached or not.
        third = self.scratch / "third"
        third.mkdir()
        bench = self.bench(page=True)
        bench._start_page(third)
        bench._await_viewer()
        self.assertEqual((bench.page_record()["attached"], bench.page_record()["viewer"]), (False, "none"))

    def test_a_deployment_without_a_page_says_so_in_its_manifest_and_a_page_needs_the_stream(self):
        where = self.scratch / "deployment"
        where.mkdir()
        bench = self.bench(page=False)
        bench._start_page(where)
        bench._await_viewer()
        self.assertEqual(bench.page_record(), {"server": False, "attached": False, "viewers": [], "viewer": "none",
                                               "said": "no page server ran beside this deployment"})
        self.assertEqual((bench.page_facts["server"], bench.page_facts["process"], list(where.iterdir())), (False, None, []))
        # The page is off unless a deployment is told otherwise, and it cannot be on without the stream it reads.
        parser = run_demo.build_parser()
        args = parser.parse_args([])
        self.assertEqual((args.gui, args.gui_port, args.gui_viewer, args.gui_wait, args.gui_evaluator, args.gui_quiet),
                         (None, None, "any", 0.0, None, None))
        profile = json.loads((ROOT / "experiments/demo/profile.json").read_text(encoding="ascii"))
        self.assertFalse(server.settings_of(profile)["start"])
        source = (ROOT / "scripts/run_demo.py").read_text(encoding="ascii")
        self.assertIn('raise DeploymentError("--gui on needs the KPI stream of the deployment', source)
        # A port that another server holds is a deployment that does not start, with the reason.
        taken = self.bench(page=True)
        taken._start_page(where)
        again = self.bench(page=True)
        again.page_settings = dict(server.DEFAULT_SETTINGS, port=taken.page_port)
        other = self.scratch / "other"
        other.mkdir()
        with self.assertRaisesRegex(DeploymentError, "the page server did not start on 127.0.0.1:%d" % taken.page_port):
            again._start_page(other)


class TreeTests(unittest.TestCase):
    PACKAGE = ROOT / "src/ocudu_cuda_isac/page"
    FILES = ("src/ocudu_cuda_isac/page/__init__.py", "src/ocudu_cuda_isac/page/__main__.py",
             "src/ocudu_cuda_isac/page/frame.py", "src/ocudu_cuda_isac/page/screens.py",
             "src/ocudu_cuda_isac/page/server.py", "src/ocudu_cuda_isac/page/source.py", "gui/index.html",
             "scripts/serve_gui.py", "scripts/run_demo.py", "scripts/accept_s4_5.sh", "tests/unit/test_live_gui.py",
             "tests/unit/live_gui_double.py", "tests/unit/test_live_gui_driver.py", "tests/integration/live_gui.py",
             "tests/test_accept_s4_5.py", "configs/integration/live_gui.json", "experiments/demo/profile.json",
             "docs/interfaces/LIVE_GUI.md", "docs/interfaces/KPI.md", "Makefile")

    def test_files_are_ascii_and_do_not_name_the_project(self):
        # The working name lives on line 1 of the top-level README and nowhere else: the page is labeled by what
        # was built, and by the name of the repository.
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for relative in self.FILES:
            data = (ROOT / relative).read_bytes()
            self.assertTrue(data.isascii(), relative)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), relative)
        # The name of the repository is in no file of the page either: the frame takes it from the head of the
        # README, so a repository that is renamed changes that one line.
        head = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[:frames.README_HEAD]
        named = [line.split("**Repository:** `")[1].split("`")[0] for line in head if "**Repository:** `" in line]
        self.assertEqual(len(named), 1)
        self.assertEqual((frames.TITLE, frames.REPOSITORY), ("Receiver-conditioned ISAC on CUDA-OCUDU", named[0]))
        self.assertEqual(frames.waiting("live", "a stream")["header"]["repository"], named[0])
        with tempfile.TemporaryDirectory() as scratch:
            other = Path(scratch) / "some-checkout" / "README.md"
            other.parent.mkdir()
            self.assertEqual(frames.repository(other), "some-checkout")
            other.write_text("# A title\n\n**Index terms:** one. **Repository:** `a-name_1.x`.\n", encoding="utf-8")
            self.assertEqual(frames.repository(other), "a-name_1.x")
        # The gates of the earlier sprints keep their lines: this sprint adds a gate and the targets of the page.
        make = (ROOT / "Makefile").read_text(encoding="ascii")
        for line in ("accept-s4.4:\n\tbash scripts/accept_s4_4.sh $(if $(S43_RUN),--s43-run $(S43_RUN)) "
                     "$(if $(LOOPS),--loops $(LOOPS))\n",
                     "accept-s4.5:\n\tbash scripts/accept_s4_5.sh $(if $(S44_RUN),--s44-run $(S44_RUN)) "
                     "$(if $(LOOPS),--loops $(LOOPS)) \\\n\t    $(if $(PNG),--png $(PNG)) "
                     "$(if $(WAIT),--viewer-wait $(WAIT)) $(if $(VIEWERS),--viewers $(VIEWERS)) \\\n\t    "
                     "$(if $(PORT),--port $(PORT)) $(if $(LOCAL_BROWSER),--local-browser \"$(LOCAL_BROWSER)\")\n",
                     "demo:\n\tisac/bin/python scripts/run_demo.py $(DEMO)\n",
                     "demo-page:\n\tisac/bin/python scripts/run_demo.py --gui on $(DEMO)\n",
                     "gui:\n\tisac/bin/python scripts/serve_gui.py --live $(RUN) $(GUI)\n",
                     "gui-replay:\n\tisac/bin/python scripts/serve_gui.py --replay $(RUN) $(GUI)\n",
                     "gui-fixture:\n\tisac/bin/python scripts/serve_gui.py --fixture $(GUI)\n",
                     "gui-screens:\n\tisac/bin/python scripts/serve_gui.py --replay $(RUN) --screens $(OUT) $(GUI)\n"):
            self.assertIn(line, make)

    def imports(self, path):
        found = []
        for node in ast.walk(ast.parse(path.read_text(encoding="ascii"))):
            if isinstance(node, ast.Import):
                found += [(0, alias.name, None) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                found += [(node.level, node.module or "", alias.name) for alias in node.names]
        return found

    def test_the_package_imports_the_standard_library_the_record_contract_and_the_fixture(self):
        modules = sorted(self.PACKAGE.glob("*.py"))
        self.assertEqual([path.name for path in modules],
                         ["__init__.py", "__main__.py", "frame.py", "screens.py", "server.py", "source.py"])
        names = {path.stem for path in modules}
        allowed = {("telemetry", "kpi"), ("telemetry.kpi", "KpiError"), ("", "replay")}
        for path in modules:
            for level, module, name in self.imports(path):
                if level == 0:
                    self.assertIn(module.split(".")[0], sys.stdlib_module_names, (path.name, module))
                elif level == 1:
                    self.assertIn(module.split(".")[0] or name, names, (path.name, module, name))
                else:
                    # Beyond its own modules the page knows the record of the stream and the fixture of Sprint 0.3:
                    # no reader of a visit, no scorecard, no aggregator and no launcher.
                    self.assertEqual(level, 2, (path.name, module))
                    self.assertIn((module, name), allowed, (path.name, module, name))
            text = path.read_text(encoding="ascii").split('"""', 2)[2]
            for word in ("import torch", "import numpy", "pycuda", "cupy", "sys.path"):
                self.assertNotIn(word, text, (path.name, word))
        # The stream knows nothing of the page: the aggregator is the same process whether a page exists or not.
        for path in sorted((ROOT / "src/ocudu_cuda_isac/telemetry").glob("*.py")):
            body = path.read_text(encoding="ascii").split('"""', 2)[2]
            self.assertNotIn("page", [word for level, module, name in self.imports(path) for word in (module, name)], path.name)
            self.assertNotIn("ocudu_cuda_isac.page", body, path.name)

    def test_the_server_writes_no_file_and_changes_its_process_in_one_place(self):
        writes = (".write_text(", ".write_bytes(", ".unlink(", ".mkdir(", "os.open(", "os.remove(", "shutil.", "os.rename(")
        for name in ("__init__.py", "__main__.py", "frame.py", "server.py", "source.py"):
            text = (self.PACKAGE / name).read_text(encoding="ascii").split('"""', 2)[2]
            for word in writes:
                self.assertNotIn(word, text, (name, word))
            for mode in ('"w"', '"wb"', '"a"', '"ab"', '"x"', '"r+"'):
                self.assertNotIn(f", {mode}", text, (name, mode))
        # One module writes: the tools that make the page of a record. It never overwrites, and the server holds
        # none of it.
        tools = (self.PACKAGE / "screens.py").read_text(encoding="ascii")
        self.assertEqual(tools.count("os.O_WRONLY | os.O_CREAT | os.O_EXCL"), 1)
        self.assertEqual((tools.count("os.open("), tools.count(".write_text("), tools.count(".write_bytes(")), (1, 0, 0))
        self.assertIn("from . import screens", (self.PACKAGE / "server.py").read_text(encoding="ascii").split("def main(")[1])
        # What changes the process is in isolate(), and main() alone calls it.
        changes = re.compile(r"os\.environ\[[^\]]+\]\s*=[^=]|os\.environ\.(?:update|setdefault|pop|clear)\(|"
                             r"os\.(?:putenv|unsetenv|sched_setaffinity|chdir|nice|setpriority)\(")
        for path in sorted(self.PACKAGE.glob("*.py")):
            text = path.read_text(encoding="ascii")
            tree = ast.parse(text)
            inside = sum(len(changes.findall(ast.get_source_segment(text, node))) for node in tree.body
                         if isinstance(node, ast.FunctionDef) and node.name == "isolate")
            self.assertEqual((len(changes.findall(text)), inside), (2, 2) if path.name == "server.py" else (0, 0), path.name)
            callers = [function.name for function in ast.walk(tree) if isinstance(function, ast.FunctionDef)
                       for node in ast.walk(function)
                       if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "isolate"]
            self.assertEqual(callers, ["main"] if path.name == "server.py" else [], path.name)
        source = (self.PACKAGE / "server.py").read_text(encoding="ascii")
        for needed in ('"-m", "ocudu_cuda_isac.page", "--live", str(directory)', '"CUDA_VISIBLE_DEVICES": ""',
                       "start_new_session=True", 'os.environ["CUDA_VISIBLE_DEVICES"] = ""', 'BIND, PORT, DISPLAY_HZ = '
                       '"127.0.0.1", 8765, 10.0'):
            self.assertIn(needed, source)
        self.assertEqual(source.count("subprocess.Popen("), 1)
        # The runner starts the server through the package and records the page in the manifest of the deployment.
        runner = (ROOT / "scripts/run_demo.py").read_text(encoding="ascii")
        for needed in ("page_server.start_beside(", '"page": self.page_record()}', '"page": self.page_facts,',
                       'parser.add_argument("--gui", choices=("on", "off")', "self._start_page(directory)",
                       "self._await_viewer()\n        self._start_feed(directory)"):
            self.assertIn(needed, runner)
        self.assertNotIn("Popen(", runner)

    def test_the_page_is_one_static_file_that_fetches_nothing_and_names_what_this_checkout_holds(self):
        text = (ROOT / "gui/index.html").read_text(encoding="ascii")
        self.assertEqual(sorted(path.name for path in (ROOT / "gui").iterdir()), ["index.html"])
        self.assertEqual(text.count(server.FRAME_MARK), 1)
        # No resource of another host, and none of this one but the events: no link, no image, no font, no script
        # file, no style sheet and no request of its own.
        for word in ("src=", "href=", "@import", "url(", "fetch(", "XMLHttpRequest", "WebSocket", "sendBeacon", "<link",
                     "<img", "<iframe", "<object", "<embed", "<form", "document.write", "innerHTML", "eval(",
                     "localStorage", "document.cookie"):
            self.assertNotIn(word, text, word)
        addresses = set(re.findall(r"https?://[^\s\"'<>]+", text))
        self.assertEqual(addresses, {"http://www.w3.org/2000/svg"})
        self.assertEqual(re.findall(r"new EventSource\(([^)]*)\)", text), ["url"])
        # Its one request names where the viewer is and the event it holds, and nothing else.
        self.assertIn('if (viewer === "remote" || viewer === "local") { query.push("viewer=" + viewer); }\n'
                      '    if (lastId) { query.push("after=" + encodeURIComponent(lastId)); }\n'
                      '    var url = "events" + (query.length ? "?" + query.join("&") : "");', text)
        # The last frame of a stream stays on the screen, and the page follows the next stream at its address.
        self.assertIn("The stream ended: this is its last frame. The page follows the next stream that this address "
                      "serves", text)
        self.assertIn("http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; script-src 'unsafe-inline'; "
                      "style-src 'unsafe-inline'; connect-src 'self'", text)
        self.assertEqual((text.count("<script"), text.count("<style")), (1, 1))
        # Its title is what was built, and every directory it names as the code of a stage exists here.
        self.assertIn(f"<title>{frames.TITLE}</title>", text)
        named = re.findall(r'data-path="([^"]+)"', text)
        self.assertEqual(len(named), 10)
        for relative in named:
            self.assertTrue((ROOT / relative).exists(), relative)
        for relative in ("native/ocudu_adapter/replay", "native/ocudu_adapter/receiver", "native/ocudu_adapter/observer",
                         "native/ocudu_adapter/pacing", "patches/ocudu", "native/obs_ring", "native/sense_core",
                         "src/ocudu_cuda_isac/episodes", "src/ocudu_cuda_isac/sensing", "src/ocudu_cuda_isac/telemetry"):
            self.assertTrue((ROOT / relative).is_dir(), relative)
        # The eight stages of the path, and the five panels of the card: radio, receiver estimate, sensing, system
        # and timeline.
        self.assertEqual(len(re.findall(r"<li(?: class=\"[a-z ]+\")?><b>", text)), 8)
        self.assertEqual(re.findall(r'data-fig="([a-z]+)"', text),
                         ["ingress", "dispatch", "pusch", "tap", "ring", "core", "decision"])
        for panel in ("panel-radio", "panel-estimate", "panel-sensing", "panel-system", "panel-timeline"):
            self.assertIn(f'id="{panel}"', text)
        self.assertEqual(frames.PANELS, ("radio", "estimate", "sensing", "system", "timeline"))
        # It draws a frame and decides nothing about a figure: no word of the record contract is in its script.
        script = text.split("<script>")[1]
        for word in ("age_s", "sensor_boundary", "first_sample_to_decision", "backends", "n/a", "kpi/v1"):
            self.assertNotIn(word, script, word)

    def test_the_settings_of_the_page_are_those_of_the_profile_and_carry_a_status(self):
        profile = json.loads((ROOT / "experiments/demo/profile.json").read_text(encoding="ascii"))
        settings = server.settings_of(profile)
        self.assertEqual(settings, server.DEFAULT_SETTINGS)
        self.assertEqual((settings["status"], settings["start"], settings["bind"], settings["port"],
                          settings["display_hz_max"], settings["timeline_s"], settings["evaluator_overlay"]),
                         ("proposed", False, "127.0.0.1", 8765, 10, 60, False))
        page = profile["kpi_page"]
        self.assertEqual((page["record_schema"], page["aggregation_window_s"], page["impact_arms"]),
                         ("kpi/v1", 0.5, ["page_off", "page_remote", "page_local"]))
        self.assertEqual(kpi.settings_of(profile), kpi.DEFAULT_SETTINGS)
        for change, message in (({"display_hz_max": 20}, "display_hz_max is above zero and at most 10"),
                                ({"display_hz_max": 0}, "display_hz_max is above zero and at most 10"),
                                ({"status": "final"}, 'is "proposed" or "calibrated"'),
                                ({"start": 1}, "kpi_page.server.start is true or false"),
                                ({"port": 70000}, "names the address and the port"),
                                ({"timeline_s": 30}, "the page draws the last 60 s of a stream as gui-frame/v1 objects"),
                                ({"frame_schema": "gui-frame/v2"}, "the page draws the last 60 s")):
            other = copy.deepcopy(profile)
            other["kpi_page"]["server"].update(change)
            with self.assertRaisesRegex(KpiError, message):
                server.settings_of(other)
        other = copy.deepcopy(profile)
        other["kpi_page"]["server"]["extra"] = 1
        with self.assertRaisesRegex(KpiError, "kpi_page.server is a kpi-page/v1 object with exactly: schema, status, start"):
            server.settings_of(other)
        del other["kpi_page"]["server"]
        with self.assertRaisesRegex(KpiError, "the profile names no 'server'"):
            server.settings_of(other)
        self.assertIn("page_attachment_and_viewer_location", profile["must_record"])


if __name__ == "__main__":
    unittest.main()
