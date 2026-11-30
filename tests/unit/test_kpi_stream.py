"""Sprint 4.4 unit gate (selector kpi_stream): python tests/unit/test_kpi_stream.py

The KPI stream of a deployment is derived from its run records. This gate checks the stream on
records that the test writes itself and on a recorded deployment of the bench double of Sprint
4.3, with a known answer for every count, and needs the standard library only:

  * ten radio records with nine CRC passes give a pass count of 9 of 10 and a block error rate
    of 0.1;
  * service times of 100, 200, 300, 400 and 500 us give a nearest-rank median of 300 and a 95th
    percentile of 500 with a sample count of five;
  * a final line that is still being written is not parsed;
  * a producer that stops yields a stale state after the declared timeout and never a repeated
    value;
  * a sampler that is unavailable yields null with a reason and never zero;
  * over a finished bundle the cumulative counts equal the scorecard of Sprint 4.2 exactly, and
    the stream, the scorecard and the second reduction are three counts that share no code;
  * a recorded deployment of two scenarios and three loops, with transitions of 1.5 s where 2 s
    are declared: in the operation continuous no record after the first visit is stale and none
    lacks a radio or a sensing value, across both wraps; the age of a held value never passes
    its bound; the counts since the start equal the sum of the six scorecards, and no visit is
    counted twice. The same recording with one transition of 3 s gives stale at the declared
    bound and one counted fault of the feed;
  * a scenario with the tap off shows the sensing values of the visit before it, marked off
    with its scenario, and adds nothing to a sensing count;
  * before the first visit ends the phase is starting and the radio values are null with that
    reason;
  * in the operation test a recording of two scenarios gives two visits, one record of the
    phase ended with two verdicts and no record after it;
  * a visit that was interrupted is in no count;
  * the two sources of a feed, a directory as it grows and a finished deployment on its
    recorded times, give the same counts, and the aggregator writes into its own file only;
  * the process of the aggregator gives up the GPU and takes its CPUs by itself, and a caller
    that follows a deployment inside its own process keeps its environment and its CPUs. Every
    case of this file ends with that comparison: the cases of the other sprints run after
    these in one process, and what a process is given its children inherit;
  * the check of a visit compares the counts of the stream with its scorecard, name by name;
  * the tree: the files of the sprint are ASCII, the aggregator imports the standard library
    and nothing else of this checkout, and the settings of the feed are those of the profile.
"""

import ast
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import advisor_demo_double as bench_double  # noqa: E402
import kpi_stream_double as double  # noqa: E402
import test_demo_scorecard as scorecard_tests  # noqa: E402
from ocudu_cuda_isac.evaluation import demo  # noqa: E402
from ocudu_cuda_isac.evaluation import deployment as dep  # noqa: E402
from ocudu_cuda_isac.evaluation import recount  # noqa: E402
from ocudu_cuda_isac.sensing import pilot_ls as radio_clock  # noqa: E402
from ocudu_cuda_isac.telemetry import aggregator  # noqa: E402
from ocudu_cuda_isac.telemetry import feed as feeds  # noqa: E402
from ocudu_cuda_isac.telemetry import follow  # noqa: E402
from ocudu_cuda_isac.telemetry import kpi  # noqa: E402
from ocudu_cuda_isac.telemetry import samplers  # noqa: E402
from ocudu_cuda_isac.telemetry import visit as reduction  # noqa: E402
from ocudu_cuda_isac.telemetry.kpi import KpiError  # noqa: E402

Run, BLOCK, THRESHOLD = scorecard_tests.Run, scorecard_tests.BLOCK, scorecard_tests.THRESHOLD
WINDOW = 500_000_000


def process_state():
    """What no case may change of the process that runs it: (environment, CPUs)."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = None
    return dict(os.environ), cpus


class Case(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        # A case leaves its process as it found it. The suite runs the cases of every sprint in one process, these
        # before those of the sensor, and a child inherits what its process holds: an empty CUDA_VISIBLE_DEVICES
        # left behind here starts the sensor of a later case without its GPU.
        found = process_state()
        self.addCleanup(lambda: self.assertEqual(process_state(), found, "the case changed the process that ran it"))

    def recording(self, name="demo", **options):
        """A finished deployment of the double with the live files of its sensors: (directory, manifest)."""
        manifest, _, _ = double.deploy(self.scratch / name, **options)
        double.add_live_files(self.scratch / name)
        return self.scratch / name, manifest

    def replay(self, directory, name="replay.jsonl", **options):
        ended = aggregator.replay_deployment(directory, self.scratch / name, **options)
        return kpi.open_stream(self.scratch / name), ended

    def cards(self, directory):
        return aggregator.scorecards_of(directory)


def held(record, place):
    return dict(kpi.values_of(record))[place]


# ---------------------------------------------------------------- numbers and files
class NumberTests(Case):
    def test_five_service_times_give_a_median_of_300_and_a_95th_percentile_of_500_with_their_count(self):
        made = kpi.summary([100, 200, 300, 400, 500])
        self.assertEqual((made["count"], made["p50"], made["p95"], made["unit"]), (5, 300.0, 500.0, "us"))
        # Five samples do not resolve a 95th percentile: the record says so beside the value.
        self.assertEqual(made["resolved"], {"p50": True, "p95": False, "p99": False})
        self.assertEqual((made["min"], made["max"], made["mean"]), (100.0, 500.0, 300.0))
        # The rank is taken in integers: the vectors of the scorecard give the same values.
        for values in ([3, 1, 2], [7], list(range(1, 1001)), [100, 200, 300, 400, 500]):
            for permille in (500, 950, 990):
                self.assertEqual(kpi.nearest_rank(values, permille), demo.nearest_rank(values, permille))
        self.assertEqual(kpi.summary(range(1, 1001))["p99"], 990.0)
        # A list without a sample has no value: it is undefined, never zero.
        empty = kpi.summary([])
        self.assertEqual((empty["count"], empty["p50"], empty["p99"], empty["mean"], empty["undefined"]),
                         (0, None, None, None, "no sample"))

    def test_a_count_over_its_denominator_is_undefined_without_an_eligible_case(self):
        self.assertEqual(kpi.ratio(9, 10), {"numerator": 9, "denominator": 10, "value": 0.9, "undefined": None})
        self.assertEqual(kpi.ratio(0, 0), {"numerator": 0, "denominator": 0, "value": None, "undefined": "no eligible case"})
        for numerator, denominator in ((2, 1), (-1, 3), (1.0, 2)):
            with self.assertRaisesRegex(KpiError, "is no count over its denominator"):
                kpi.ratio(numerator, denominator)

    def test_a_final_line_that_is_still_being_written_is_not_parsed(self):
        path = self.scratch / "radio.jsonl"
        path.write_bytes(b'{"key": "a"}\n{"key": "b"}\n{"key": "c", "outco')
        tail = kpi.Tail(path)
        self.assertEqual([line["key"] for line in tail.read()], ["a", "b"])
        # Nothing is read twice, and the line is read once it is whole.
        self.assertEqual(tail.read(), [])
        with open(path, "ab") as stream:
            stream.write(b'me": "decoded"}\n{"key": "d"')
        self.assertEqual(tail.read(), [{"key": "c", "outcome": "decoded"}])
        self.assertEqual((tail.read(), tail.lines, tail.unparsed), ([], 3, 0))
        # A file that does not exist yet has no line, and a complete line that is no object is counted and left out.
        self.assertEqual(kpi.Tail(self.scratch / "later.jsonl").read(), [])
        path.write_bytes(b'{"key": "a"}\nnot json\n[1, 2]\n{"key": "b"}\n')
        other = kpi.Tail(path)
        self.assertEqual(([line["key"] for line in other.read()], other.unparsed), (["a", "b"], 2))
        with self.assertRaisesRegex(KpiError, "2 complete line"):
            kpi.lines_of(path)
        # A stream that is still being written is read up to its last whole record.
        directory, _ = self.recording(loops=1)
        stream, _ = self.replay(directory)
        text = (self.scratch / "replay.jsonl").read_text()
        (self.scratch / "cut.jsonl").write_text(text[:len(text) - 40])
        cut = kpi.open_stream(self.scratch / "cut.jsonl")
        self.assertEqual((len(cut.records), cut.problems, cut.ended), (len(stream.records) - 1, [], None))


# ---------------------------------------------------------------- one visit from its raw files
class VisitTests(Case):
    def write(self, run, changes=None, name="visit", truth=True):
        where = self.scratch / name
        where.mkdir()
        return scorecard_tests.RecountTests.write(None, where, run, changes, truth), where

    def reduce(self, request, evaluator=True):
        return reduction.Reducer(evaluator).reduce(request)

    def test_ten_radio_records_with_nine_crc_passes_give_9_of_10_and_a_block_error_rate_of_0_1(self):
        run = Run(realizations=("a", "b"), periods=2, lead=3)
        run.releases, run.records, run.opportunities = run.releases[:10], run.records[:10], run.opportunities[:10]
        # The decoder of one block says that its CRC failed: nothing of it is compared.
        run.records[4].update(outcome="crc_fail", crc_ok=False, payload_match=False, decoded_sha256=None, decoded_file=None)
        run.releases[4]["decodes"][0]["outcome"] = "crc_fail"
        run.checked[run.records[4]["key"]].update(decoded_sha256=None, equal=None)
        # The schedule ends inside the last period of the second realization: it declares no window there.
        (request, card), _ = self.write(run, {("b", 1): {"missing": True}})
        self.assertEqual(len((Path(request["native"]) / "radio/radio.jsonl").read_text().splitlines()), 10)
        made = self.reduce(request)
        radio = made["values"]["radio"]
        backend = radio["backends"]["cuda"]
        self.assertEqual((backend["crc_pass"]["numerator"], backend["crc_pass"]["denominator"], backend["scheduled"]),
                         (9, 10, 10))
        self.assertEqual((backend["block_error_rate"]["numerator"], backend["block_error_rate"]["value"]), (1, 0.1))
        self.assertEqual((backend["payload_match"]["value"], backend["payload_mismatch"], backend["outcomes"]["crc_fail"]),
                         (0.9, 0, 1))
        self.assertEqual((made["counts"]["radio.tb.cuda.crc_pass"], made["counts"]["radio.tb.cuda.scheduled"],
                          made["counts"]["radio.tb.cuda.crc_fail"], made["counts"]["radio.tb.cuda.decoded"]), (9, 10, 1, 9))
        # The service time of every decode is a sample with its count, and the goodput names its time base.
        self.assertEqual((backend["service"]["count"], backend["service"]["p50"], backend["service"]["p99"]),
                         (10, 180.0, 180.0))
        base = radio["time_base"]["seconds"]
        self.assertEqual(backend["goodput"]["correct_bits"], 9 * 8 * len(BLOCK))
        self.assertAlmostEqual(backend["goodput"]["bit_s"], 9 * 8 * len(BLOCK) / base)
        self.assertEqual(radio["time_base"]["name"], "offered_schedule")
        # The cold start is apart: three decodes of a lead-in, none of them a release or a sample.
        self.assertEqual((radio["cold_start"]["apart"], radio["cold_start"]["decodes"],
                          radio["cold_start"]["service_us"]["cuda"]["first"], made["counts"]["radio.lead_in.decodes"],
                          made["counts"]["radio.first_use_in_schedule"]), (True, 3, 1300.0, 3, 0))

    def test_the_stream_the_scorecard_and_the_second_reduction_agree_on_every_integer_count(self):
        run, changes = scorecard_tests.RecountTests.scenario(None)
        (request, card), where = self.write(run, changes)
        made = self.reduce(request)
        second = recount.recount(request)["counts"]
        plain, labeled = made["counts"], made["labeled"]
        self.assertEqual(kpi.counts_problems(card["counts"], plain, labeled), ([], len(card["counts"])))
        self.assertEqual(dict(plain, **labeled), second)
        self.assertEqual(set(plain) & set(labeled), set())
        # One skipped release, one overrun, one late window, one gap, one missing, one in the band: known answers.
        self.assertEqual({name: plain[name] for name in (
            "radio.releases.offered", "radio.releases.skipped", "radio.jobs.within_allowance", "radio.jobs.overrun",
            "radio.tb.cuda.decoded", "radio.tb.cuda.not_dispatched", "observations.o3.dropped", "observations.o3.pending",
            "sensing.cusense_like.windows.eligible", "sensing.cusense_like.windows.timely",
            "sensing.cusense_like.windows.late", "sensing.cusense_like.windows.dropped",
            "sensing.cusense_like.windows.missing", "sensing.cusense_like.windows.in_band")},
            {"radio.releases.offered": 24, "radio.releases.skipped": 1, "radio.jobs.within_allowance": 22,
             "radio.jobs.overrun": 1, "radio.tb.cuda.decoded": 23, "radio.tb.cuda.not_dispatched": 1,
             "observations.o3.dropped": 1, "observations.o3.pending": 1, "sensing.cusense_like.windows.eligible": 8,
             "sensing.cusense_like.windows.timely": 5, "sensing.cusense_like.windows.late": 1,
             "sensing.cusense_like.windows.dropped": 1, "sensing.cusense_like.windows.missing": 1,
             "sensing.cusense_like.windows.in_band": 1})
        self.assertEqual((labeled["sensing.cusense_like.windows.target_present.timely_positive"],
                          labeled["sensing.cusense_like.windows.target_absent.positive"],
                          labeled["sensing.cusense_like.episodes.target_present.timely_positive"]), (2, 1, 1))
        # A name that needs the truth of an entry is kept apart, and every other name is not.
        self.assertTrue(all(kpi.needs_truth(name) for name in labeled))
        self.assertFalse(any(kpi.needs_truth(name) for name in plain))
        self.assertEqual(kpi.split_counts(card["counts"]), (plain, labeled))
        # The values that no count holds are those of the scorecard: latency, its parts and the service time.
        mine, theirs = made["values"]["sensing"]["cusense_like"], card["sensing"]["cusense_like"]
        for name, other in (("first_sample_to_decision", "first_sample_to_decision"), ("acquisition", "acquisition"),
                            ("post_window", "post_window"), ("sensor_boundary", "sensor_boundary")):
            for key in ("p50", "p95", "p99"):
                self.assertAlmostEqual(mine["latency"][name][key], theirs["latency"][other][f"{key}_us"], places=9)
            self.assertEqual(mine["latency"][name]["count"], theirs["latency"][other]["count"])
        self.assertEqual((mine["windows"]["states"], mine["windows"]["in_band"], mine["deadline_us"], mine["clock_map"]),
                         (theirs["windows"]["states"], 1, 5000, "release_is_slot_end"))
        service = made["values"]["radio"]["backends"]["cuda"]["service"]
        self.assertEqual((service["count"], service["p50"]), (theirs["windows"]["eligible"] * 3 - 1,
                                                              card["radio"]["backends"]["cuda"]["service"]["p50_us"]))
        self.assertEqual(made["values"]["radio"]["jobs"]["states"], card["radio"]["jobs"]["states"])
        # The evaluator side: presence by label with its bounds, and the position error with its eligible count.
        judged, sides = made["evaluator"]["cusense_like"], theirs["presence"]
        for scope in ("windows", "episodes"):
            self.assertEqual(judged["presence"][scope]["timely_presence"]["numerator"],
                             sides[scope]["target_present"]["timely_presence"]["numerator"])
            self.assertEqual(judged["presence"][scope]["false_alert"]["numerator"],
                             sides[scope]["target_absent"]["false_alert"]["numerator"])
            bounds = sides[scope]["band"]["target_absent"]["positive"]
            self.assertEqual(judged["presence"][scope]["false_alert_bounds"],
                             {"at_least": bounds["at_least"], "at_most": bounds["at_most"]})
        self.assertEqual(judged["position_error_m"]["eligible"], theirs["position"]["raw"]["eligible"])
        self.assertAlmostEqual(judged["position_error_m"]["mean"], theirs["position"]["raw"]["mean_m"])
        # The last decision of the visit is what a page shows as its presence score.
        self.assertEqual((mine["last"]["present"], mine["last"]["threshold_logit"]), (False, THRESHOLD))

    def test_three_reductions_agree_on_drawn_visits_at_the_edge_of_every_rule(self):
        # Forty visits drawn from one seed. Each puts a job one nanosecond before, on and behind its allowance, a
        # decision one nanosecond before, on and behind its deadline, a logit on and beside the band of the
        # threshold, and skips, CRC failures, gaps and missing windows where the draw says. Whatever side of a
        # rule a value falls on, the scorecard, the second reduction and the stream put it on the same one.
        draw = random.Random(4404)
        on_deadline = 5_000_000 - 1_706_021  # the delay that puts a decision of this run on its deadline
        seen = {"overrun": 0, "late": 0, "in_band": 0, "skipped": 0, "crc_fail": 0, "missing": 0, "dropped": 0,
                "block_late": 0}
        for number in range(40):
            run = Run(realizations=("a", "b"), periods=4, lead=draw.choice((0, 3)))
            for position in draw.sample(range(len(run.releases)), 6):
                line, record = run.releases[position], run.records[position]
                kind = draw.choice(("edge", "block", "skip", "crc"))
                if kind == "edge":
                    line["t_done_ns"] = line["t_release_ns"] + 500_000 + draw.choice((-1, 0, 1))
                elif kind == "block":
                    # The callback of the block lies one nanosecond before, on or behind the limit of its job.
                    line["decodes"][0]["t_callback_ns"] = line["t_release_ns"] + 500_000 + draw.choice((-1, 0, 1))
                    line["t_done_ns"] = line["decodes"][0]["t_callback_ns"] + 6_000
                elif kind == "skip":
                    line.update(outcome="skipped", t_ready_ns=None, t_start_ns=None, t_done_ns=None, fill_us=None)
                    line["decodes"][0].update(outcome="not_dispatched", skip="missed_release", t_start_ns=None,
                                              t_callback_ns=None, service_us=None)
                    record.update(outcome="not_dispatched", crc_ok=False, payload_match=False, decoded_sha256=None,
                                  decoded_file=None, path=None)
                    record["timing"]["service_us"] = None
                    run.checked[record["key"]].update(decoded_sha256=None, equal=None)
                else:
                    record.update(outcome="crc_fail", crc_ok=False, payload_match=False, decoded_sha256=None,
                                  decoded_file=None)
                    line["decodes"][0]["outcome"] = "crc_fail"
                    run.checked[record["key"]].update(decoded_sha256=None, equal=None)
            changes = {}
            for name in ("a", "b"):
                for period in range(4):
                    kind = draw.choice(("plain", "deadline", "band", "gap", "missing", "invalid"))
                    if kind == "deadline":
                        changes[(name, period)] = {"delay_ns": on_deadline + draw.choice((-1, 0, 1))}
                    elif kind == "band":
                        changes[(name, period)] = {"logit": THRESHOLD + draw.choice((-1, 1)) * draw.choice(
                            (0.05, 0.05 - 1e-9, 0.05 + 1e-9, 0.0))}
                    elif kind in ("gap", "invalid"):
                        changes[(name, period)] = {"status": kind}
                    elif kind == "missing":
                        changes[(name, period)] = {"missing": True}
            # A skipped release publishes nothing: a window that needs its record cannot have been scored.
            for name in ("a", "b"):
                for period in range(4):
                    if any(run.release_of(name, 3 * period + k)["outcome"] == "skipped" for k in range(3)):
                        changes[(name, period)] = {"status": "gap"}
            (request, card), _ = self.write(run, changes, name=f"visit-{number}")
            made = self.reduce(request)
            second = recount.recount(request)["counts"]
            self.assertEqual(dict(made["counts"], **made["labeled"]), second, number)
            self.assertEqual(kpi.counts_problems(card["counts"], made["counts"], made["labeled"]),
                             ([], len(card["counts"])), number)
            counts = made["counts"]
            seen["overrun"] += counts["radio.jobs.overrun"]
            seen["late"] += counts["sensing.cusense_like.windows.late"]
            seen["in_band"] += counts["sensing.cusense_like.windows.in_band"]
            seen["skipped"] += counts["radio.releases.skipped"]
            seen["crc_fail"] += counts["radio.tb.cuda.crc_fail"]
            seen["missing"] += counts["sensing.cusense_like.windows.missing"]
            seen["dropped"] += counts["sensing.cusense_like.windows.dropped"]
            seen["block_late"] += counts["radio.tb.cuda.scheduled"] - counts["radio.tb.cuda.not_dispatched"] \
                - counts["radio.tb.cuda.within_allowance"]
        # The draw reached both sides of every rule: none of these counts is zero over the forty visits.
        self.assertTrue(all(seen.values()), seen)

    def test_a_logit_on_the_edge_of_the_band_is_inside_it_in_all_three_reductions(self):
        # A band of 1/16 logit is a binary fraction, so a logit can lie on its edge exactly: -7.5 plus and minus
        # 0.0625. The band includes its edge.
        band = 0.0625
        run = Run(realizations=("a", "b"), periods=4, lead=3)
        changes = {("a", 0): {"logit": THRESHOLD + band}, ("a", 1): {"logit": THRESHOLD - band},
                   ("b", 0): {"logit": THRESHOLD + band + 1e-9}, ("b", 1): {"logit": THRESHOLD - band - 1e-9}}
        (request, _), where = self.write(run, changes)
        request["branches"][0]["band_logit"] = band
        lines = [json.loads(text) for text in (where / "decisions.jsonl").read_text().splitlines()]
        sensing = demo.reduce_sensing("cusense_like", lines, run.declared(), 5_000_000, "release_is_slot_end", 30,
                                      run.radio()["jobs"], run.truth(), band)
        made = self.reduce(request)
        self.assertEqual(made["counts"]["sensing.cusense_like.windows.in_band"], 2)
        self.assertEqual(recount.recount(request)["counts"]["sensing.cusense_like.windows.in_band"], 2)
        self.assertEqual(sum(row["in_band"] for row in sensing["rows"]), 2)
        self.assertEqual((made["values"]["sensing"]["cusense_like"]["windows"]["in_band"],
                          made["values"]["sensing"]["cusense_like"]["band_logit"]), (2, band))

    def test_a_decoded_block_with_other_bytes_is_a_payload_mismatch_whatever_the_receiver_recorded(self):
        run, changes = scorecard_tests.RecountTests.scenario(None)
        (request, card), where = self.write(run, changes)
        (where / "native/radio/0002.cuda.bin").write_bytes(b"\xff" + BLOCK[1:])
        made = self.reduce(request)
        differing, _ = kpi.counts_problems(card["counts"], made["counts"], made["labeled"])
        self.assertEqual(differing, [
            "radio.tb.cuda.bytes_matched: 26774 in the stream against 27991 in the scorecard",
            "radio.tb.cuda.correct_bits: 214192 in the stream against 223928 in the scorecard",
            "radio.tb.cuda.correctness_failures: 1 in the stream against 0 in the scorecard",
            "radio.tb.cuda.decoded: 22 in the stream against 23 in the scorecard",
            "radio.tb.cuda.payload_mismatch: 1 in the stream against 0 in the scorecard",
            "radio.tb.cuda.unique_payloads: 22 in the stream against 23 in the scorecard"])
        self.assertEqual(made["values"]["radio"]["backends"]["cuda"]["payload_mismatch"], 1)

    def test_without_the_evaluator_view_no_truth_is_read_and_no_labeled_count_exists(self):
        run, changes = scorecard_tests.RecountTests.scenario(None)
        (request, card), where = self.write(run, changes)
        (where / "truth.json").unlink()  # a feed without the evaluator view never opens the truth of the entries
        made = self.reduce(request, evaluator=False)
        self.assertEqual((made["labeled"], made["evaluator"]), (None, None))
        self.assertFalse(any(kpi.needs_truth(name) for name in made["counts"]))
        differing, compared = kpi.counts_problems(card["counts"], made["counts"], None)
        self.assertEqual((differing, compared), ([], len(kpi.split_counts(card["counts"])[0])))
        self.assertLess(compared, len(card["counts"]))
        with self.assertRaisesRegex(KpiError, "truth.json"):
            self.reduce(request, evaluator=True)

    def test_a_standalone_replay_counts_its_feed_and_places_a_window_by_its_ready_time(self):
        report = {"schema": "sense-feed/v1", "offered": 6, "admitted": 6, "published": 6, "dropped": 0, "released": 5,
                  "reclaimed": 1, "pending": 0, "pending_at_cutoff": 0, "faults": 0}
        run = Run(realizations=("a",), periods=2)
        where = self.scratch / "ai_only"
        where.mkdir()
        (where / "producer.log").write_text("sense_feed --archive tail-o3\n" + json.dumps(report) + "\n")
        lines = run.decisions(standalone=True, runtime="native")
        (where / "decisions.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        (where / "channel-plan.json").write_text(json.dumps({"opportunities": run.opportunities}))
        (where / "truth.json").write_text(json.dumps(run.truth()))
        request = {"schema": "demo-recount-request/v1", "label": "0000/ai_only", "native": None, "replay_plan": None,
                   "channel_plan": str(where / "channel-plan.json"), "feed_log": str(where / "producer.log"),
                   "truth": str(where / "truth.json"),
                   "branches": [{"branch": "cusense_like", "decisions": str(where / "decisions.jsonl"), "scs_khz": 30,
                                 "period_slots": 10, "slots_in_period": [7, 8, 9], "periods": 1, "hop": 1,
                                 "deadline_us": 5000, "clock_map": "ready_is_last_sample", "band_logit": 0.05}]}
        sensing = demo.reduce_sensing("cusense_like", lines, run.declared(), 5_000_000, "ready_is_last_sample", 30, None,
                                      run.truth(), 0.05)
        account = {"feed": {"eligible": 6, "ended": {"published": 6, "dropped": 0},
                            "after_publication": {"released": 5, "reclaimed": 1, "pending": 0}}}
        card = demo.scorecard([demo.reduce_arm("0000/ai_only", "ai_only", "standalone_replay", scorecard_tests.levels(),
                                               None, account, [sensing], {})])
        made = self.reduce(request)
        self.assertEqual(kpi.counts_problems(card["counts"], made["counts"], made["labeled"]), ([], len(card["counts"])))
        self.assertEqual(dict(made["counts"], **made["labeled"]), recount.recount(request)["counts"])
        self.assertEqual((made["values"]["radio"], sorted(made["values"]["observations"]), made["produces"]),
                         (None, ["feed"], ["feed", "decisions.cusense_like"]))
        self.assertEqual(made["values"]["observations"]["feed"]["after_publication"],
                         {"released": 5, "reclaimed": 1, "pending": 0})
        mine = made["values"]["sensing"]["cusense_like"]["latency"]["first_sample_to_decision"]
        self.assertAlmostEqual(mine["p50"], card["sensing"]["cusense_like"]["latency"]["first_sample_to_decision"]["p50_us"])
        # A sensor that a fault ended left no decision file: every declared window of its branch is missing.
        request["branches"][0]["decisions"] = None
        gone = self.reduce(request)
        self.assertEqual((gone["counts"]["sensing.cusense_like.lines"], gone["counts"]["sensing.cusense_like.windows.missing"],
                          gone["counts"]["sensing.cusense_like.windows.eligible"], gone["produces"]), (0, 2, 2, ["feed"]))
        self.assertIsNone(gone["values"]["sensing"]["cusense_like"]["last"])

    def test_files_that_are_not_those_of_one_visit_are_refused(self):
        run, changes = scorecard_tests.RecountTests.scenario(None)
        (request, _), where = self.write(run, changes)
        for change, message in (
                (lambda r: r.update(schema="request/v0"), "a visit is named by a demo-recount-request/v1 object"),
                (lambda r: r.update(native=str(where / "nowhere")), "nowhere"),
                (lambda r: r["branches"][0].update(clock_map="slot"), "unknown clock map"),
                (lambda r: r["branches"][0].update(scs_khz=45), "no numerology")):
            broken = copy.deepcopy(request)
            change(broken)
            with self.assertRaisesRegex(KpiError, message):
                self.reduce(broken)
        # A decode of the lead-in is no release, and a window has one terminal decision.
        releases = where / "native/pacing/releases.jsonl"
        kept = releases.read_text()
        releases.write_text(kept + (where / "native/pacing/lead_in.jsonl").read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(KpiError, "a decode of the lead-in is none"):
            self.reduce(request)
        releases.write_text(kept + kept.splitlines()[0] + "\n")
        with self.assertRaisesRegex(KpiError, "is released twice"):
            self.reduce(request)
        releases.write_text(kept)
        lines = (where / "decisions.jsonl").read_text().splitlines()
        (where / "decisions.jsonl").write_text("\n".join(lines + [lines[2]]) + "\n")
        with self.assertRaisesRegex(KpiError, "has two terminal decisions"):
            self.reduce(request)

    def test_three_routes_place_a_slot_and_a_sample_alike(self):
        for scs in (15, 30, 60, 120):
            for slot in (0, 1, 2, 3, 7, 8, 9, 17, 39, 40, 20479, 20480, 40961):
                self.assertEqual(reduction.slot_start_tc(scs, slot), recount.slot_begin_tc(scs, slot), (scs, slot))
                self.assertEqual(reduction.slot_start_tc(scs, slot), radio_clock.slot_start_tc(scs, slot), (scs, slot))
        for span in list(range(0, 4000, 7)) + [983040, 837120, 140288, 1966080000 - 1]:
            self.assertEqual(reduction.tc_to_ns(span), demo.tc_ns(span), span)
            self.assertEqual(reduction.tc_to_ns(span), recount.to_ns(span), span)
        self.assertEqual(reduction.opaque_key("rz-a.0000"), radio_clock.opaque_key("rz-a.0000"))
        for clock_map in ("release_is_slot_end", "release_is_slot_start"):
            for at in (scorecard_tests.FIRST_TC, scorecard_tests.LAST_TC, 0, 983040):
                self.assertEqual(reduction.sample_ns(clock_map, 30, 10 ** 10, 9, radio_clock.slot_start_tc(30, 9) + at),
                                 demo.sample_ns(clock_map, 30, 10 ** 10, 9, radio_clock.slot_start_tc(30, 9) + at))


# ---------------------------------------------------------------- the feed of a recorded deployment
class FeedTests(Case):
    GROUPS = ("radio", "sensing.cusense_like")

    def test_continuous_always_shows_measurements_across_both_wraps(self):
        directory, manifest = self.recording()
        self.assertEqual((manifest["loops"]["complete"], manifest["loops"]["wraps"], manifest["visits"]["counted"]),
                         (3, 2, 6))
        # The recording: transitions of 1.5 s, where 2 s are declared.
        self.assertEqual([round(item["ms"]) for item in manifest["transitions"]["list"]], [1500] * 5)
        stream, ended = self.replay(directory)
        self.assertEqual(stream.problems, [])
        records = stream.records
        self.assertEqual({record["source"] for record in records}, {"replay"})
        self.assertEqual({record["operation"] for record in records}, {"continuous"})
        # ---- No record is stale, and none after the first visit lacks a radio or a sensing value.
        self.assertEqual((stream.stale(), {record["state"] for record in records}), ([], {"replay"}))
        first = stream.judged["0000/concurrent"]["seq"]
        self.assertEqual(stream.complete_from(self.GROUPS), first)
        self.assertEqual(stream.incomplete_after(first, self.GROUPS), [])
        wraps = [record["seq"] for before, record in zip(records, records[1:]) if record["loop"] == before["loop"] + 1]
        self.assertEqual(len(wraps), 2)
        for record in records[first:]:
            for place in self.GROUPS:
                value = held(record, place)
                # A held value names its visit and its age, and carries the sample count of its quantiles.
                self.assertTrue(value["visit"] and value["scenario"] and value["age_s"] >= 0, record["seq"])
                self.assertLessEqual(value["age_s"], kpi.DEFAULT_SETTINGS["feed_max_age_s"])
            self.assertGreater(held(record, "radio")["value"]["backends"]["cuda"]["service"]["count"], 0)
            self.assertGreater(held(record, "sensing.cusense_like")["value"]["latency"]["first_sample_to_decision"]["count"], 0)
        # The age of a value grows from tick to tick while it is held, and falls when a newer visit gives it.
        ages = [held(record, "sensing.cusense_like")["age_s"] for record in records[first:]]
        self.assertTrue(any(later > before for before, later in zip(ages, ages[1:])))
        self.assertAlmostEqual(ended["feed"]["largest_transition_s"], double.TRANSITION_S)
        self.assertEqual((ended["feed"]["faults"], ended["feed"]["bounds"]["transition_max_ms"]), (0, 2000.0))
        self.assertLess(ended["feed"]["largest_age_s"], ended["feed"]["bounds"]["feed_max_age_s"])
        self.assertEqual(ended["feed"]["bounds"], {"feed_max_age_s": 180, "transition_max_ms": 2000.0, "visit_max_s": 30.0,
                                                   "stale_timeout_s": 5})
        # ---- The counts: per visit those of its scorecard, and since the start the sum of the six scorecards.
        cards = self.cards(directory)
        self.assertEqual(len(cards), 6)
        entries, problems = aggregator.parity(directory, stream)
        self.assertEqual((problems, [item["equal"] for item in entries]), ([], [True] * 6))
        total, labeled = {}, {}
        for card in cards.values():
            plain, needs = kpi.split_counts(card)
            kpi.add_counts(total, plain)
            kpi.add_counts(labeled, needs)
        self.assertEqual(ended["counts"]["deployment"], dict(sorted(total.items())))
        self.assertEqual(ended["labeled"]["deployment"], dict(sorted(labeled.items())))
        self.assertEqual(total["radio.releases.offered"], 6 * 12)
        # No visit is counted twice: each has one record with its counts and one with its verdict.
        self.assertEqual((sorted(stream.reduced), sorted(stream.judged)), (sorted(cards), sorted(cards)))
        self.assertEqual(sum(len(record.get("reduced") or []) for record in records), 6)
        self.assertEqual(sum(len(record.get("visit_ended") or []) for record in records), 6)
        self.assertEqual(ended["visits"], {"started": 6, "counted": 6, "functions": 6, "fails": 0, "interrupted": 0,
                                           "not_reduced": 0})
        # Per loop: the counts of a loop are the sum of its two visits.
        for loop in range(3):
            wanted = {}
            for name in ("concurrent", "dsp_only"):
                kpi.add_counts(wanted, kpi.split_counts(cards[f"{loop:04d}/{name}"])[0])
            self.assertEqual(ended["counts"]["loops"][str(loop)], dict(sorted(wanted.items())))
            self.assertEqual(stream.judged[f"{loop:04d}/dsp_only"]["loop_counts"], dict(sorted(wanted.items())))
        # The last record is of the phase ended, holds the verdict of every scenario, and nothing follows it.
        self.assertEqual(([record["phase"] for record in records].count("ended"), records[-1]["phase"]), (1, "ended"))
        self.assertEqual([(row["scenario"], row["verdict"], row["visits"]) for row in ended["verdicts"]],
                         [("concurrent", "functions", 3), ("dsp_only", "functions", 3)])
        # The first record names what the stream is of: the list, the bounds and the settings of the feed.
        axes = records[0]["axes"]
        self.assertEqual(([item["name"] for item in axes["scenarios"]], axes["feed"], axes["bounds"]["status"]),
                         (["concurrent", "dsp_only"], kpi.DEFAULT_SETTINGS, "proposed"))
        self.assertTrue(all("axes" not in record for record in records[1:]))

    def test_one_transition_of_3_s_is_stale_at_the_declared_bound_and_one_counted_fault(self):
        directory, manifest = self.recording(delays={(1, "concurrent"): 1.5})
        moved = manifest["transitions"]["list"]
        self.assertEqual([round(item["ms"]) for item in moved], [1500, 3000, 1500, 1500, 1500])
        stream, ended = self.replay(directory)
        stale = stream.stale()
        self.assertTrue(stale)
        self.assertEqual({item["fault"] for record in stale for item in record["stale"]}, {"transition"})
        self.assertEqual((ended["feed"]["faults"], ended["feed"]["by_fault"]["transition"]), (1, 1))
        self.assertAlmostEqual(ended["feed"]["largest_transition_s"], 3.0)
        # The feed is stale from the first tick behind the declared 2 s, and no longer once the schedule started.
        visits = {item["visit"]: item for item in dep.lines_of(directory / dep.VISITS_FILE)}
        ended_at = visits["0000/dsp_only"]["times"]["t_last_ns"]
        began_at = visits["0001/concurrent"]["times"]["t_first_ns"]
        times = [record["t_host_ns"] for record in stale]
        self.assertTrue(all(ended_at + 2_000_000_000 < at < began_at for at in times))
        self.assertLessEqual(times[0] - (ended_at + 2_000_000_000), WINDOW)
        self.assertEqual([record["seq"] for record in stale], list(range(stale[0]["seq"], stale[-1]["seq"] + 1)))
        self.assertIn("no schedule has started", stale[0]["stale"][0]["detail"])
        self.assertIn("2000 ms declared (proposed)", stale[0]["stale"][0]["detail"])
        # A stale record still holds every value, with its visit and its age: it is drawn as held, not as empty.
        self.assertEqual(stream.incomplete_after(stream.complete_from(FeedTests.GROUPS), FeedTests.GROUPS), [])
        # A stale record of a replay is told from one of a live stream by its source.
        self.assertEqual({(record["state"], record["source"]) for record in stale}, {("stale", "replay")})

    def test_a_scenario_with_the_tap_off_shows_the_sensing_values_of_the_visit_before_it_marked_off(self):
        directory, _ = self.recording()
        stream, ended = self.replay(directory)
        shown = [record for record in stream.records
                 if (record["scenario"] or {}).get("name") == "dsp_only" and record["phase"] != "ended"]
        self.assertTrue(shown)
        for record in shown:
            sensing, radio = held(record, "sensing.cusense_like"), held(record, "radio")
            self.assertEqual((sensing["kind"], sensing["scenario"], sensing["visit"]),
                             ("off", "concurrent", f"{record['loop']:04d}/concurrent"), record["seq"])
            self.assertIsNotNone(sensing["value"])
            # The radio is produced by this scenario: its value is held from a visit, and is not marked off.
            self.assertEqual(radio["kind"], "visit")
        # In the scenario that produces the stream the value is of the kind visit.
        self.assertTrue(all(held(record, "sensing.cusense_like")["kind"] == "visit" for record in stream.records
                            if (record["scenario"] or {}).get("name") == "concurrent"))
        # It adds nothing to a sensing count: the counts of its visit name no window.
        for visit in ("0000/dsp_only", "0001/dsp_only", "0002/dsp_only"):
            self.assertFalse([name for name in stream.reduced[visit]["counts"] if name.startswith("sensing.")])
            self.assertIsNone(stream.labeled(visit) or None)
        self.assertEqual(ended["counts"]["deployment"]["sensing.cusense_like.windows.eligible"], 3 * 4)
        # The table of scenarios keeps the headline of the newest visit of each, with its age.
        table = {row["scenario"]: row for row in stream.records[-1]["scenarios"]}
        self.assertEqual((table["dsp_only"]["visits"], table["dsp_only"]["last"]["headline"]["sensing"],
                          table["concurrent"]["last"]["headline"]["sensing"]["cusense_like"]["timely"]), (3, {}, [4, 4]))

    def test_before_the_first_visit_ends_the_phase_is_starting_and_the_radio_values_are_null_with_that_reason(self):
        directory, _ = self.recording(loops=1)
        stream, _ = self.replay(directory)
        first = stream.judged["0000/concurrent"]["seq"]
        self.assertGreater(first, 0)
        for record in stream.records[:first]:
            self.assertEqual(record["phase"], "starting", record["seq"])
            for place in ("radio", "sensing.cusense_like"):
                value = held(record, place)
                self.assertEqual((value["value"], value["reason"], value["visit"], value["age_s"]),
                                 (None, "starting: no visit of this deployment has ended yet", None, None))
            self.assertEqual(record["visits"]["counted"], 0)
        self.assertNotEqual(stream.records[first]["phase"], "starting")
        # Behind it the phase says whether a launch is in flight or the deployment is between two of them.
        self.assertEqual([record["phase"] for record in stream.records[first:]].count("ended"), 1)
        self.assertTrue({"running", "transition"} <= {record["phase"] for record in stream.records})

    def test_the_operation_test_ends_with_one_record_that_holds_two_verdicts_and_nothing_after_it(self):
        directory, manifest = self.recording(operation="test", plan={"dsp_only": "fail:recount"})
        self.assertEqual((manifest["operation"], manifest["exit_status"]), ("test", 1))
        stream, ended = self.replay(directory)
        self.assertEqual(stream.problems, [])
        self.assertEqual(({record["operation"] for record in stream.records}, sorted(stream.judged)),
                         ({"test"}, ["0000/concurrent", "0000/dsp_only"]))
        phases = [record["phase"] for record in stream.records]
        self.assertEqual((phases.count("ended"), phases[-1]), (1, "ended"))
        self.assertEqual(ended["verdicts"], [
            {"scenario": "concurrent", "visits": 1, "functions": 1, "fails": 0, "verdict": "functions", "first_failed": None},
            {"scenario": "dsp_only", "visits": 1, "functions": 0, "fails": 1, "verdict": "fails", "first_failed": "recount"}])
        self.assertEqual((ended["reason"], ended["deployment"]["ended"], ended["deployment"]["exit_status"]),
                         ("manifest", "test", 1))
        # A visit that fails is counted and shown: its counts are in the sum.
        self.assertEqual((ended["visits"]["counted"], ended["visits"]["fails"]), (2, 1))
        # A record behind the one of the phase ended is a problem of a stream.
        text = (self.scratch / "replay.jsonl").read_text().splitlines()
        again = json.loads(text[-2])
        again["seq"] = len(text)
        (self.scratch / "more.jsonl").write_text("\n".join(text + [json.dumps(again)]) + "\n")
        self.assertIn(f"record {len(text)} follows the record of the phase ended: a reader waits for nothing behind it",
                      kpi.open_stream(self.scratch / "more.jsonl").problems)

    def test_a_visit_that_was_interrupted_is_in_no_count(self):
        directory, manifest = self.recording(plan={(1, "dsp_only"): "interrupt"})
        self.assertEqual((manifest["ended"], manifest["visits"]["interrupted"], manifest["visits"]["counted"]),
                         ("interrupt", 1, 3))
        stream, ended = self.replay(directory)
        gone = stream.judged["0001/dsp_only"]
        self.assertEqual((gone["state"], gone["counted"], gone["loop_counts"], gone["deployment_counts"]),
                         ("interrupted", False, None, None))
        self.assertNotIn("0001/dsp_only", stream.reduced)
        self.assertEqual(ended["visits"], {"started": 4, "counted": 3, "functions": 3, "fails": 0, "interrupted": 1,
                                           "not_reduced": 0})
        total = {}
        for visit, card in self.cards(directory).items():
            kpi.add_counts(total, kpi.split_counts(card)[0])
        self.assertEqual((ended["counts"]["deployment"], len(self.cards(directory))), (dict(sorted(total.items())), 3))
        # No value is held from it: the radio shown behind it is that of the visit before.
        self.assertEqual(held(stream.records[-1], "radio")["visit"], "0001/concurrent")
        self.assertEqual(aggregator.parity(directory, stream)[1], [])
        # A value is held from a visit only when its scenario produces the stream. A fault scenario, whose sensor is
        # ended, still names its branch to the reduction, with every window missing: nothing is held from it.
        other = feeds.Feed(follow.open_start(directory), source="replay")
        reducer = reduction.Reducer(True)
        full = reducer.reduce(reduction.request_of(directory / "loops/0000/concurrent/recount.request.json"))
        for at, visit, name, position in ((10, "0000/concurrent", "concurrent", 0), (40, "0000/dsp_only", "dsp_only", 1)):
            other.visit_started(at, visit, 0, position, name)
            other.reduced(at + 10, visit, full)  # the second visit is told a reduction that names a sensing branch
            other.judged(at + 20, visit, "ended", "functions")
        shown = other.tick(100)
        self.assertEqual((shown["radio"]["visit"], shown["sensing"]["cusense_like"]["visit"],
                          shown["sensing"]["cusense_like"]["kind"]), ("0000/dsp_only", "0000/concurrent", "off"))
        # A verdict that is told twice would count a visit twice: the feed refuses it.
        start = follow.open_start(directory)
        made = feeds.Feed(start, source="replay")
        made.visit_started(10, "0000/concurrent", 0, 0, "concurrent")
        made.judged(20, "0000/concurrent", "ended", "functions")
        with self.assertRaisesRegex(KpiError, "got its verdict twice: it would be counted twice"):
            made.judged(30, "0000/concurrent", "ended", "functions")
        with self.assertRaisesRegex(KpiError, "started twice"):
            made.visit_started(40, "0000/concurrent", 0, 0, "concurrent")

    def test_a_producer_that_stops_is_stale_after_the_declared_timeout_and_no_value_is_repeated(self):
        directory, _ = self.recording(loops=1)
        start = follow.open_start(directory)
        lines = double.decision_lines(directory / "loops/0000/concurrent")
        made = feeds.Feed(start, dict(kpi.DEFAULT_SETTINGS, stale_timeout_s=2), "live")
        second = 1_000_000_000
        made.visit_started(0, "0000/concurrent", 0, 0, "concurrent")
        made.schedule_started(second // 2, "0000/concurrent")
        made.decisions(second, "0000/concurrent", lines[:2])
        records = [made.tick(second)]
        # The producer stops here: no file of the deployment changes any more.
        records += [made.tick(second + k * WINDOW) for k in range(1, 80)]
        live = [record["sensing"]["live"]["value"] for record in records]
        # The decisions of the window in which they were published are counted in that window, and in no later one.
        self.assertEqual([found["window"]["decisions"] for found in live[:4]], [2, 0, 0, 0])
        self.assertEqual({found["decisions"] for found in live}, {2})
        # The last decision is shown with its age while it is fresh, and is null with a reason behind the timeout.
        self.assertEqual([round(found["last"]["age_s"], 1) for found in live[:5]], [0.0, 0.5, 1.0, 1.5, 2.0])
        self.assertTrue(all(found["last"] is None and "is not shown as live" in found["last_reason"] for found in live[5:]))
        # The visit in flight has no verdict after the 30 s that the recording declares: the feed is stale from
        # there on, with one counted fault, however long it lasts.
        states = [record["state"] for record in records]
        first = states.index("stale")
        self.assertEqual((set(states[:first]), set(states[first:])), ({"live"}, {"stale"}))
        self.assertEqual(records[first]["t_host_ns"], 30 * second + WINDOW)
        self.assertEqual([item["fault"] for item in records[first]["stale"]], ["visit_duration"])
        self.assertIn("has no verdict 30.5 s after it started, 30 s declared (proposed)", records[first]["stale"][0]["detail"])
        self.assertEqual((records[-1]["feed"]["faults"], records[-1]["feed"]["by_fault"]["visit_duration"]), (1, 1))
        # No radio value was ever written: nothing was measured, and nothing is repeated in its place.
        self.assertTrue(all(record["radio"]["value"] is None and record["radio"]["reason"] for record in records))
        for record in records:
            self.assertEqual(kpi.record_problems(record), [], record["seq"])

    def test_a_held_value_older_than_its_bound_is_stale(self):
        directory, _ = self.recording(loops=1)
        stream, ended = self.replay(directory, "aged.jsonl", settings=dict(kpi.DEFAULT_SETTINGS, feed_max_age_s=2))
        faults = {item["fault"] for record in stream.stale() for item in record["stale"]}
        self.assertEqual(faults, {"feed_age"})
        self.assertGreater(ended["feed"]["by_fault"]["feed_age"], 0)
        first = stream.stale()[0]
        self.assertIn("is held from 0000/concurrent and is", first["stale"][0]["detail"])
        self.assertIn("2 s declared (proposed)", first["stale"][0]["detail"])
        # The subject of the fault is the place of the value in the record.
        self.assertGreater(held(first, first["stale"][0]["subject"])["age_s"], 2)

    def test_a_sampler_that_is_unavailable_is_null_with_a_reason_and_never_zero(self):
        # A host without a driver, without an MPS daemon, without /proc and without a thermal zone.
        bare = samplers.Samplers("5-9,15-19", host=double.Host())
        found = bare.sample(10 ** 9)
        self.assertEqual({name: item["value"] for name, item in found.items() if name != "aggregator"},
                         dict.fromkeys(("gpu", "mps", "cpu", "memory", "thermal")))
        self.assertEqual(found["gpu"]["reason"], "nvidia-smi is not on PATH: no driver reports the GPU of this host")
        self.assertEqual(found["mps"]["reason"], "nvidia-cuda-mps-control is not on PATH: this host has no MPS control "
                                                 "interface")
        self.assertEqual(found["cpu"]["reason"], "/proc/stat cannot be read on this host")
        self.assertEqual(found["thermal"]["reason"], "this host exposes no thermal zone")
        self.assertEqual(found["aggregator"]["value"]["cpu_s"], 0.25)
        # In a record every one of them is a value of the kind live that is null with its reason.
        directory, _ = self.recording(loops=1)
        made = feeds.Feed(follow.open_start(directory))
        record = made.tick(10 ** 9, found)
        for name in ("gpu", "mps", "cpu", "memory", "thermal"):
            self.assertEqual((record["system"][name]["kind"], record["system"][name]["value"],
                              record["system"][name]["reason"]), ("live", None, found[name]["reason"]))
        self.assertEqual((record["state"], kpi.record_problems(record)), ("live", []))
        # A host whose PHY CPUs are not online has no PHY load, and says which CPUs it looked for.
        other = samplers.Samplers("5-9,15-19", host=double.Host(files={"/proc/stat": double.stat(10, 90, cpus=(0, 1))}))
        self.assertEqual(other.cpu(0), {"value": None, "reason": "none of the PHY CPUs 5-9,15-19 is online on this host"})
        # A field that the driver does not report is null and is named, beside the fields it does report.
        host = double.Host(tools=("nvidia-smi", "nvidia-cuda-mps-control"),
                           smi=double.Line([["37, [N/A], [N/A], 12.5, 45"], [], ["41, [N/A], [N/A], 13.0, 46"]]),
                           control={"get_server_list": (0, "900\n"), "get_client_list 900": (0, "4100\n4242\n")},
                           files={"/proc/stat": [double.stat(100, 900), double.stat(130, 970)],
                                  "/proc/meminfo": "MemTotal: 2048 kB\nMemAvailable: 1024 kB\n", "zone0": "45500\n"},
                           zones=("zone0",))
        full = samplers.Samplers("5-6", "/run/mps/pipe", host=host)
        first, second = full.sample(0), full.sample(WINDOW)
        self.assertEqual(first["gpu"]["value"], {"utilization_pct": 37.0, "memory_used_mib": None, "memory_total_mib": None,
                                                 "power_w": 12.5, "temperature_c": 45.0,
                                                 "not_reported": ["memory_used_mib", "memory_total_mib"], "age_s": 0.0,
                                                 "restarts": 0})
        # Between two lines of the driver the last sample is shown with its age, never as a new one.
        self.assertEqual((second["gpu"]["value"]["utilization_pct"], second["gpu"]["value"]["age_s"]), (37.0, 0.5))
        self.assertEqual(first["mps"]["value"], {"servers": [900], "clients": [4100, 4242], "client_count": 2, "age_s": 0.0})
        self.assertEqual(second["mps"]["value"]["age_s"], 0.5)
        self.assertEqual(host.commands[0][2]["CUDA_MPS_PIPE_DIRECTORY"], "/run/mps/pipe")
        # The tools of the driver get the environment of the deployment, as its launcher gives it to them: the empty
        # CUDA_VISIBLE_DEVICES is that of the aggregator alone.
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertNotIn("CUDA_VISIBLE_DEVICES", samplers.Samplers(host=double.Host()).env)
        self.assertEqual(len(host.commands), 2)  # one reading of the client list per period, not one per tick
        self.assertIsNone(first["cpu"]["value"])
        self.assertEqual(first["cpu"]["reason"], "the first reading of /proc/stat gives no interval yet")
        self.assertEqual((second["cpu"]["value"]["load"], second["cpu"]["value"]["online"]), (0.3, 2))
        self.assertEqual((first["memory"]["value"], first["thermal"]["value"]),
                         ({"total_mib": 2.0, "available_mib": 1.0}, {"zones": 1, "max_c": 45.5, "min_c": 45.5}))
        self.assertEqual(host.started[0][:3], ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,"
                                               "power.draw,temperature.gpu", "--format=csv,noheader,nounits"])
        # A daemon that does not answer is no client list of zero clients.
        quiet = samplers.Samplers(host=double.Host(tools=("nvidia-cuda-mps-control",), control={
            "get_server_list": (1, "Cannot find MPS control daemon process\n")}))
        self.assertEqual(quiet.mps(0), {"value": None, "reason": "no MPS control daemon answers (status 1)"})

    def test_a_sampler_that_stopped_makes_the_feed_stale_after_the_declared_timeout(self):
        host = double.Host(tools=("nvidia-smi",), smi=double.Line([["37, 100, 200, 12.5, 45"]], status=1))
        sampled = samplers.Samplers(host=host, gpu_period_s=0.5)
        directory, _ = self.recording(loops=1)
        made = feeds.Feed(follow.open_start(directory), dict(kpi.DEFAULT_SETTINGS, stale_timeout_s=2))
        records = [made.tick(k * WINDOW, {"gpu": sampled.gpu(k * WINDOW)}) for k in range(1, 12)]
        self.assertEqual(records[0]["system"]["gpu"]["value"]["utilization_pct"], 37.0)
        # The driver ended: its figures are null with the reason from the next tick on, never the last ones again.
        self.assertTrue(all(record["system"]["gpu"]["value"] is None for record in records[1:]))
        self.assertIn("nvidia-smi ended with status 1: its last sample is", records[1]["system"]["gpu"]["reason"])
        states = [record["state"] for record in records]
        self.assertEqual(states, ["live"] * 5 + ["stale"] * 6)
        self.assertEqual((records[5]["stale"][0]["fault"], records[5]["stale"][0]["subject"], records[-1]["feed"]["faults"]),
                         ("sampler", "gpu", 1))
        # A tool that ended is started again, a few periods later, and not at every tick.
        self.assertIn("it is started again", records[1]["system"]["gpu"]["reason"])
        self.assertEqual((len(host.started), sampled.gpu_restarts), (3, 2))
        sampled.close()
        self.assertTrue(host.smi.closed)

    def test_a_tool_that_prints_one_line_per_period_is_read_line_by_line_without_waiting(self):
        # The tool prints two lines, leaves the buffering of its output to its runtime and does not end. Through a
        # pipe both lines would wait in a buffer of kilobytes until it does; the reader gives it a terminal.
        code = "import time\nprint(\"37, 100, 200, 12.5, 45\")\nprint(\"41, 100, 200, 13.0, 46\")\ntime.sleep(60)\n"
        line = samplers.Line([sys.executable, "-c", code], dict(os.environ))
        self.addCleanup(line.close)
        found, deadline = [], time.monotonic() + 20
        while len(found) < 2 and time.monotonic() < deadline:
            found += line.lines()
            time.sleep(0.02)
        self.assertEqual((found, line.status()), (["37, 100, 200, 12.5, 45", "41, 100, 200, 13.0, 46"], None))
        self.assertEqual(line.lines(), [])
        line.close()
        self.assertIsNotNone(line.status())
        line.close()  # closing twice is harmless

    def test_a_record_and_a_stream_say_what_is_wrong_with_them(self):
        directory, _ = self.recording(loops=1)
        stream, _ = self.replay(directory)
        record = stream.records[stream.judged["0000/concurrent"]["seq"]]
        self.assertEqual(kpi.record_problems(record), [])
        for change, message in (
                (lambda r: r.update(schema="kpi/v0"), "the record is no kpi/v1 object"),
                (lambda r: r.update(state="fresh"), "state is 'fresh'"),
                (lambda r: r.update(phase="idle"), "phase is 'idle'"),
                (lambda r: r.update(state="stale"), "a record is stale exactly when it lists a fault of the feed"),
                (lambda r: r.update(state="live"), "the state live belongs to a stream that followed its deployment"),
                (lambda r: r["radio"].update(visit=None), "radio is held from a finished visit and names no visit"),
                (lambda r: r["radio"].update(age_s=None), "radio is held from a finished visit and names no visit"),
                (lambda r: r["sensing"]["live"].update(reason=None), "sensing.live is null without a reason"),
                (lambda r: r["system"]["gpu"].update(kind="sampled"), "system.gpu is no value with a kind"),
                (lambda r: r.update(ended={}), "the record of the phase ended, and no other one")):
            broken = copy.deepcopy(record)
            change(broken)
            self.assertIn(message, " ".join(kpi.record_problems(broken)), message)
        # A value that does not exist carries its reason, and a held one its visit: the writer refuses anything else.
        with self.assertRaisesRegex(KpiError, "carries its reason"):
            kpi.value("visit", None)
        with self.assertRaisesRegex(KpiError, "names its visit, its scenario and its age"):
            kpi.value("visit", {"x": 1})
        with self.assertRaisesRegex(KpiError, "one of the kinds live, visit, off"):
            kpi.value("held", {"x": 1})
        self.assertEqual(kpi.value("live", {"x": 1})["kind"], "live")
        # A stream: a gap in its seq, a time that runs backwards and a second deployment are its problems.
        lines = [json.loads(text) for text in (self.scratch / "replay.jsonl").read_text().splitlines()]
        for change, message in (
                (lambda found: found.pop(2), "record 2 carries the seq 3"),
                (lambda found: found[3].update(t_host_ns=found[2]["t_host_ns"] - 1), "record 3 lies before the record ahead"),
                (lambda found: found[4].update(run_id="other"), "record 4 names another deployment"),
                (lambda found: found[stream.reduced["0000/concurrent"]["seq"] - 1].update(
                    reduced=found[stream.reduced["0000/concurrent"]["seq"]]["reduced"]),
                 "the visit 0000/concurrent was reduced twice")):
            broken = copy.deepcopy(lines)
            change(broken)
            path = self.scratch / "broken.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in broken))
            self.assertIn(message, " ".join(kpi.open_stream(path).problems), message)
        with self.assertRaisesRegex(KpiError, "is no file"):
            kpi.open_stream(self.scratch / "none.jsonl")
        # One line for a terminal: where the deployment is and the headline of each panel.
        said = kpi.summary_line(record)
        self.assertIn("radio 12 of 12 decoded, 12 of 12 jobs within 500 us, PUSCH 180.0 / 180.0 us [0000/concurrent,", said)
        self.assertIn("cusense_like 4 timely of 4, 1706.0 us [off, 0000/concurrent,", said)


# ---------------------------------------------------------------- sources and the aggregator
class SourceTests(Case):
    def test_a_directory_that_grows_gives_the_counts_of_its_replay(self):
        directory, _ = self.recording(loops=2)
        stream, _ = self.replay(directory)
        grown = double.Grown(directory, self.scratch / "live")
        clock = double.Clock()
        self.assertIsNone(follow.open_start(grown.directory))
        grown.start()
        start = follow.open_start(grown.directory)
        made = feeds.Feed(start, source="live")
        source = follow.Live(grown.directory, start, reduction.Reducer(True))
        records, seen = [], {}

        def poll(step):
            clock.advance(0.5)
            source.advance(made, clock())
            records.append(made.tick(clock()))
            seen[step] = records[-1]

        poll("start")
        self.assertEqual((records[0]["phase"], records[0]["visit"], records[0]["next"]), ("starting", None, "concurrent"))
        for record in grown.visits:
            for name, action in grown.steps(record):
                action()
                poll((record["visit"], name))
        grown.end()
        poll("end")
        self.assertEqual((records[-1]["phase"], [kpi.record_problems(record) for record in records]),
                         ("ended", [[]] * len(records)))
        # ---- What each file of a visit tells the feed, at the tick at which it was seen.
        first = "0000/concurrent"
        self.assertEqual((seen[(first, "directory")]["visit"], seen[(first, "directory")]["in_flight"]), (first, True))
        # Half a live file: its last line is still being written, and one line less than it holds is read.
        half = seen[(first, "half")]["sensing"]["live"]["value"]
        whole = seen[(first, "whole")]["sensing"]["live"]["value"]
        self.assertEqual((half["decisions"], whole["decisions"], whole["window"]["decisions"]), (1, 4, 3))
        self.assertEqual((whole["last"]["present"], whole["last"]["age_s"], whole["visit"]), (False, 0.0, first))
        self.assertAlmostEqual(whole["boundary"]["p50"], (scorecard_tests.SUBMIT + scorecard_tests.INGEST
                                                         + scorecard_tests.KERNELS + scorecard_tests.ENGINE
                                                         + scorecard_tests.COLLECT) / 1000.0)
        # The record of the launch ends the schedule, the request brings the counts, the verdict counts the visit.
        self.assertNotIn("reduced", seen[(first, "launch")])
        self.assertEqual(seen[(first, "request")]["reduced"][0]["visit"], first)
        self.assertEqual(seen[(first, "request")]["evaluator"]["reduced"][0]["visit"], first)
        self.assertEqual(seen[(first, "request")]["radio"]["value"], None)
        self.assertEqual((seen[(first, "verdict")]["visit_ended"][0]["counted"], seen[(first, "verdict")]["phase"],
                          seen[(first, "verdict")]["radio"]["visit"]), (True, "transition", first))
        self.assertEqual(seen[(first, "verdict")]["visit_ended"][0]["live_decisions"], 4)
        self.assertEqual(seen[("0000/dsp_only", "directory")]["phase"], "running")
        # Behind the verdict no visit is in flight, and the live value says so.
        self.assertEqual(seen[(first, "verdict")]["sensing"]["live"]["reason"], "no visit is in flight")
        # ---- The counts of the live source are those of the replay, visit by visit and since the start.
        live = {item["visit"]: item for record in records for item in record.get("reduced") or []}
        self.assertEqual({visit: item["counts"] for visit, item in live.items()},
                         {visit: item["counts"] for visit, item in stream.reduced.items()})
        self.assertEqual(records[-1]["ended"]["counts"], stream.ended["counts"])
        self.assertEqual(records[-1]["ended"]["verdicts"], stream.ended["verdicts"])
        self.assertEqual((records[-1]["ended"]["feed"]["faults"], {record["state"] for record in records}), (0, {"live"}))
        # A live stream times a transition between the tick at which a launch ended and the tick of the next
        # schedule: three polls of this test.
        self.assertEqual(records[-1]["ended"]["feed"]["largest_transition_s"], 2.0)

    def test_a_request_that_is_still_being_written_is_read_at_a_later_tick_and_a_visit_without_one_is_named(self):
        directory, _ = self.recording(loops=1)
        grown = double.Grown(directory, self.scratch / "live")
        grown.start()
        start = follow.open_start(grown.directory)
        made = feeds.Feed(start, source="live")
        source = follow.Live(grown.directory, start, reduction.Reducer(True))
        record = grown.visits[0]
        steps = dict(grown.steps(record))
        for name in ("directory", "schedule", "launch"):
            steps[name]()
        target = grown.where(record)
        whole = (directory / record["directory"] / "recount.request.json").read_text()
        (target / "recount.request.json").write_text(whole[:len(whole) // 2])
        source.advance(made, 1)
        self.assertNotIn("reduced", made.tick(1))
        (target / "recount.request.json").write_text(whole)
        source.advance(made, 2)
        self.assertEqual(made.tick(2)["reduced"][0]["names"], len(kpi.split_counts(self.cards(directory)[record["visit"]])[0]))
        steps["verdict"]()
        source.advance(made, 3)
        self.assertEqual(made.tick(3)["visit_ended"][0]["reduced"], True)
        # The second visit ends with a verdict and without a request: nothing of it was counted, and it says why.
        record = grown.visits[1]
        steps = dict(grown.steps(record))
        for name in ("directory", "verdict"):
            steps[name]()
        source.advance(made, 4)
        found = made.tick(4)
        self.assertEqual((found["reduced"][0]["counts"], found["reduced"][0]["problem"]), (None, follow.NO_REQUEST))
        self.assertEqual((found["visit_ended"][0]["counted"], found["visit_ended"][0]["reduced"],
                          found["visits"]["not_reduced"]), (True, False, 1))
        self.assertEqual(found["radio"]["visit"], "0000/concurrent")

    def test_the_aggregator_follows_a_deployment_and_writes_into_its_own_file_only(self):
        directory, _ = self.recording(loops=2)
        before = sorted((str(path.relative_to(directory)), path.stat().st_size, path.stat().st_mtime_ns)
                        for path in directory.rglob("*") if path.is_file())
        clock = double.Clock()
        host = double.Host()
        said = []
        ended = aggregator.follow_deployment(directory, clock=clock, sleep=clock.sleep, say=said.append,
                                             samplers=samplers.Samplers(host=host))
        after = sorted((str(path.relative_to(directory)), path.stat().st_size, path.stat().st_mtime_ns)
                       for path in directory.rglob("*") if path.is_file() and path.name != kpi.STREAM_FILE)
        self.assertEqual(before, after)
        stream = kpi.open_stream(directory / kpi.STREAM_FILE)
        self.assertEqual((stream.problems, ended["stream"], ended["records"], len(said)),
                         ([], str(directory / kpi.STREAM_FILE), len(stream.records), len(stream.records)))
        self.assertEqual(aggregator.parity(directory, stream)[1], [])
        self.assertEqual(({record["source"] for record in stream.records}, stream.records[-1]["phase"],
                          ended["reason"], ended["visits"]["counted"]), ({"live"}, "ended", "manifest", 4))
        cost = stream.ended["cost"]
        self.assertEqual((cost["pid"], cost["records"]), (os.getpid(), len(stream.records)))
        # Following is a call of the library here, and the process that followed is the one of this test. The cost
        # reads that process as it is: its variable, its CPUs and its memory map, in which another test of the
        # session may have loaded a library. Nothing of it was changed, which the end of every case compares. An
        # aggregator is a process of its own: the next case starts one and reads its last record.
        self.assertEqual((cost["cuda_visible_devices"], cost["cpus"], cost["maps_cuda"]),
                         (os.environ.get("CUDA_VISIBLE_DEVICES"), process_state()[1], aggregator.maps_cuda()))
        plain = ("7f10a0000000-7f10a0021000 r--p 00000000 fd:01 1052 /usr/lib/x86_64-linux-gnu/libc.so.6\n"
                 "7f10a0400000-7f10a0421000 r-xp 00000000 fd:01 2001 /usr/lib/python3.12/lib-dynload/_json.cpython-312.so\n"
                 "7ffd4a5f1000-7ffd4a612000 rw-p 00000000 00:00 0 [stack]\n")
        self.assertIs(aggregator.maps_cuda(plain), False)
        for library in ("libcudart.so.12", "libcuda.so.1", "libnvidia-ml.so.1", "libnvinfer.so.10"):
            self.assertIs(aggregator.maps_cuda(plain + f"7f10b0000000-7f10b0100000 r-xp 00000000 fd:01 9 /usr/lib/{library}\n"),
                          True, library)
        # The samplers of a host without a GPU are null with their reason in every record, never zero.
        self.assertTrue(all(record["system"]["gpu"]["value"] is None and record["system"]["gpu"]["reason"]
                            for record in stream.records))
        # A stream is never overwritten, and a directory that holds no deployment is refused after its wait.
        with self.assertRaisesRegex(KpiError, "already exists. A stream is never overwritten"):
            aggregator.follow_deployment(directory, clock=clock, sleep=clock.sleep, samplers=samplers.Samplers(host=host))
        (self.scratch / "empty").mkdir()
        with self.assertRaisesRegex(KpiError, "holds no deployment after 3 s"):
            aggregator.follow_deployment(self.scratch / "empty", wait_s=3, clock=clock, sleep=clock.sleep)
        # A feed that is told to end, by a signal or by the end of its runner, ends its stream with its reason.
        grown = double.Grown(directory, self.scratch / "unfinished")
        grown.start()
        dict(grown.steps(grown.visits[0]))["directory"]()
        stopped = aggregator.follow_deployment(grown.directory, clock=clock, sleep=clock.sleep,
                                               samplers=samplers.Samplers(host=host), stopped=lambda: True)
        self.assertEqual((stopped["reason"], stopped["records"], stopped["deployment"], stopped["visits"]["started"],
                          stopped["visits"]["counted"]), ("signal", 1, None, 1, 0))
        self.assertEqual(kpi.open_stream(grown.directory / kpi.STREAM_FILE).problems, [])

    def test_the_process_gives_up_the_gpu_and_takes_its_cpus_by_itself(self):
        directory, _ = self.recording()
        # It is started as by hand on a host with a GPU: the variable names a device. No tool of the driver is on
        # its path, so the case reads the same on every host.
        empty = self.scratch / "no-tools"
        empty.mkdir()
        cpu = process_state()[1][-1]
        out = self.scratch / "followed.jsonl"
        done = subprocess.run([sys.executable, "-m", "ocudu_cuda_isac.telemetry", "--run-dir", str(directory), "--output",
                               str(out), "--cpus", str(cpu), "--parent", str(os.getpid())],
                              capture_output=True, text=True, timeout=300,
                              env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="0", PATH=str(empty)))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"telemetry: \d+ record\(s\) in .*followed\.jsonl; the stream ended by manifest; 6 "
                                      r"visit\(s\) counted, 0 interrupted")
        stream = kpi.open_stream(out)
        cost = stream.ended["cost"]
        self.assertEqual((stream.problems, aggregator.parity(directory, stream)[1]), ([], []))
        self.assertNotEqual(cost["pid"], os.getpid())
        self.assertEqual((cost["cuda_visible_devices"], cost["maps_cuda"], cost["cpus"]), ("", False, [cpu]))
        self.assertTrue(all(record["system"]["gpu"]["value"] is None and record["system"]["gpu"]["reason"]
                            for record in stream.records))

    def test_the_process_replays_and_verifies_a_deployment_without_hardware(self):
        directory, _ = self.recording()
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        before = sorted((str(path.relative_to(directory)), path.stat().st_size, path.stat().st_mtime_ns)
                        for path in directory.rglob("*") if path.is_file())

        def run(*arguments):
            return subprocess.run([sys.executable, "-m", "ocudu_cuda_isac.telemetry", "--run-dir", str(directory),
                                   *arguments], capture_output=True, text=True, timeout=300, env=env)

        out = self.scratch / "out.jsonl"
        done = run("--replay", "--output", str(out))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertRegex(done.stdout, r"telemetry: \d+ record\(s\) in .*out\.jsonl; the stream ended by manifest; 6 "
                                      r"visit\(s\) counted, 0 interrupted; 0 fault\(s\) of the feed")
        # A replay opens the deployment for reading: no file of it was added, removed or written.
        self.assertEqual(before, sorted((str(path.relative_to(directory)), path.stat().st_size, path.stat().st_mtime_ns)
                                        for path in directory.rglob("*") if path.is_file()))
        done = run("--verify", "--stream", str(out))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("Visits: 6 with a scorecard, 6 of them with every count of the scorecard in the stream", done.stdout)
        self.assertIn("the evaluator view on", done.stdout)
        self.assertIn("Feed: 0 fault(s); largest age of a held value", done.stdout)
        self.assertIn("Verdicts: concurrent functions; dsp_only functions", done.stdout)
        self.assertNotIn("Problem:", done.stdout)
        # Without the evaluator view the stream holds no count that needs the truth, and still verifies.
        plain = self.scratch / "plain.jsonl"
        self.assertEqual(run("--replay", "--output", str(plain), "--evaluator", "off").returncode, 0)
        self.assertTrue(all("evaluator" not in record for record in kpi.open_stream(plain).records))
        done = run("--verify", "--stream", str(plain))
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assertIn("the evaluator view off", done.stdout)
        # A scorecard that names another integer than the stream fails the verification, with both values.
        card = directory / "loops/0001/concurrent/scorecard.json"
        kept = card.read_text()
        changed = json.loads(kept)
        changed["counts"]["radio.tb.cuda.decoded"] -= 1
        card.write_text(json.dumps(changed))
        done = run("--verify", "--stream", str(out))
        self.assertEqual(done.returncode, 1)
        self.assertIn("Problem: 0001/concurrent: radio.tb.cuda.decoded: 12 in the stream against 11 in the scorecard",
                      done.stdout)
        self.assertIn("Problem: the counts since the start of the deployment are not the sum of the scorecards", done.stdout)
        card.write_text(kept)
        # What cannot be done is refused with one line, and nothing is overwritten.
        for arguments, message in ((("--replay",), "a replay names the file of its stream with --output"),
                                   (("--replay", "--output", str(out)), "already exists. A stream is never overwritten"),
                                   (("--verify",), "is no file: a deployment writes its stream to kpi.jsonl")):
            done = run(*arguments)
            self.assertEqual(done.returncode, 2, arguments)
            self.assertIn("telemetry: ", done.stderr)
            self.assertIn(message, done.stderr)
        done = run("--read", "--stream", str(out))
        self.assertEqual((done.returncode, len(done.stdout.splitlines())), (0, len(kpi.open_stream(out).records)))
        # A faster cadence gives more records of the same counts.
        fast = self.scratch / "fast.jsonl"
        self.assertEqual(run("--replay", "--output", str(fast), "--cadence-hz", "10").returncode, 0)
        self.assertGreater(len(kpi.open_stream(fast).records), 4 * len(kpi.open_stream(out).records))
        self.assertEqual(kpi.open_stream(fast).ended["counts"], kpi.open_stream(out).ended["counts"])

    def test_a_deployment_without_a_manifest_and_a_pruned_visit_are_replayed_as_what_they_are(self):
        directory, _ = self.recording(loops=2)
        (directory / dep.MANIFEST_FILE).unlink()
        stream, ended = self.replay(directory)
        self.assertEqual((ended["reason"], ended["deployment"], ended["visits"]["counted"], stream.problems),
                         ("no_manifest", None, 4, []))
        # The raw records of one visit were removed by the declared retention: it keeps its scorecard, the stream
        # counts the visit and says why it holds no counts of it.
        where = directory / "loops/0000/dsp_only"
        dep.prune_visit(where, ["decoded_blocks", "record_archives"])
        stream, ended = self.replay(directory, "pruned.jsonl")
        self.assertEqual((ended["visits"]["counted"], ended["visits"]["not_reduced"]), (4, 1))
        self.assertIn("were removed by the declared retention", stream.reduced["0000/dsp_only"]["problem"])
        self.assertIsNone(stream.reduced["0000/dsp_only"]["counts"])
        # It is counted by no replay, and that is no disagreement: its entry says so, and the sum leaves it out.
        entries, problems = aggregator.parity(directory, stream)
        self.assertEqual((problems, [item["visit"] for item in entries if item["pruned"]],
                          [item["equal"] for item in entries]), ([], ["0000/dsp_only"], [True, None, True, True]))
        lines, _ = aggregator.verify(directory, self.scratch / "pruned.jsonl")
        self.assertIn("3 of them with every count of the scorecard in the stream", lines[1])
        self.assertIn("1 visit(s) kept no raw record under the declared retention and are counted by no replay", lines[1])
        # A deployment that was moved keeps its layout: its requests name the files where they were, and a replay
        # finds them under the directory it is given.
        moved = self.scratch / "moved"
        directory.rename(moved)
        stream, ended = self.replay(moved, "moved.jsonl")
        self.assertEqual((ended["visits"]["not_reduced"], aggregator.parity(moved, stream)[1]), (1, []))


# ---------------------------------------------------------------- the check of a visit
class CheckTests(Case):
    def test_the_check_names_a_count_that_differs_with_both_values(self):
        card = {"radio.releases.offered": 12, "radio.tb.cuda.decoded": 12,
                "sensing.cusense_like.windows.eligible": 4, "sensing.cusense_like.windows.target_present.eligible": 2,
                "sensing.cusense_like.position.eligible": 2}
        plain, labeled = kpi.split_counts(card)
        self.assertEqual((sorted(labeled), len(plain)), (["sensing.cusense_like.position.eligible",
                                                          "sensing.cusense_like.windows.target_present.eligible"], 3))
        self.assertEqual(kpi.counts_problems(card, plain, labeled), ([], 5))
        self.assertEqual(kpi.counts_problems(card, plain, None), ([], 3))
        self.assertEqual(kpi.counts_problems(card, dict(plain, **{"radio.tb.cuda.decoded": 11}), labeled),
                         (["radio.tb.cuda.decoded: 11 in the stream against 12 in the scorecard"], 4))
        less = {name: count for name, count in plain.items() if name != "radio.releases.offered"}
        self.assertEqual(kpi.counts_problems(card, less, labeled)[0],
                         ["radio.releases.offered: 12 in the scorecard and not in the stream"])
        self.assertEqual(kpi.counts_problems(card, dict(plain, **{"radio.jobs.extra": 1}), labeled)[0],
                         ["radio.jobs.extra: 1 in the stream and not in the scorecard"])
        self.assertEqual(kpi.counts_problems(card, plain, {})[0], [
            "sensing.cusense_like.position.eligible: 2 in the scorecard and not in the evaluator view",
            "sensing.cusense_like.windows.target_present.eligible: 2 in the scorecard and not in the evaluator view"])
        # A count is an integer: a value that only compares equal is no count.
        self.assertEqual(kpi.counts_problems(card, dict(plain, **{"radio.tb.cuda.decoded": 12.0}), labeled)[0],
                         ["radio.tb.cuda.decoded: 12.0 in the stream against 12 in the scorecard"])
        self.assertEqual(kpi.counts_problems(None, plain)[0], ["the scorecard or the stream holds no counts of the visit"])

    def test_the_runner_compares_the_stream_of_a_visit_with_its_scorecard(self):
        import run_demo
        directory, _ = self.recording(loops=1)
        where = directory / "loops/0000/concurrent"
        card = json.loads((where / "scorecard.json").read_text())
        bench = run_demo.Bench()
        bench.feed_settings = dict(kpi.DEFAULT_SETTINGS, check_timeout_s=1)
        bench.stream_reducer = reduction.Reducer(True)
        ticket = {"visit": "0000/concurrent"}
        # ---- Without an aggregator the counts of the stream are derived in the process of the runner.
        made = bench.kpi_check(ticket, card, where)
        self.assertEqual((made["check"], made["state"]), ("kpi", "passed"))
        self.assertIn(f"the KPI stream holds the {len(card['counts'])} integer counts of the scorecard of this visit and "
                      "agrees on every one, derived in this process from the files of the visit, as a replay derives "
                      "them: the aggregator of this deployment is off", made["detail"])
        self.assertIn("need the truth of the entries and lie in its evaluator view", made["detail"])
        other = copy.deepcopy(card)
        other["counts"]["radio.jobs.within_allowance"] -= 1
        made = bench.kpi_check(ticket, other, where)
        self.assertEqual((made["state"], made["detail"]),
                         ("failed", "radio.jobs.within_allowance: 12 in the stream against 11 in the scorecard"))
        # ---- With an aggregator the record of the visit is read from the stream it writes.
        stream, _ = self.replay(directory, "kpi.jsonl")

        class Alive:
            pid = 4242

            def __init__(self, status=None):
                self.status = status

            def poll(self):
                return self.status

        bench.aggregator, bench.stream_tail = Alive(), kpi.Tail(self.scratch / "kpi.jsonl")
        made = bench.kpi_check(ticket, card, where)
        seq = stream.reduced["0000/concurrent"]["seq"]
        self.assertEqual(made["state"], "passed")
        self.assertIn(f"in record {seq} of kpi.jsonl, written by the aggregator while the deployment runs", made["detail"])
        made = bench.kpi_check({"visit": "0000/dsp_only"}, other, where)
        self.assertEqual(made["state"], "failed")
        self.assertIn("in the scorecard and not in the stream", made["detail"])
        # A visit that the stream does not hold in time, and an aggregator that ended, fail the check by name.
        made = bench.kpi_check({"visit": "0007/concurrent"}, card, where)
        self.assertEqual((made["state"], made["detail"]),
                         ("failed", "kpi.jsonl holds no record of the visit 1 s after its files were named"))
        bench.aggregator = Alive(status=3)
        made = bench.kpi_check({"visit": "0008/concurrent"}, card, where)
        self.assertEqual(made["state"], "failed")
        self.assertIn("the aggregator ended with status 3 before it held the visit: see kpi.log", made["detail"])
        bench.aggregator = None


# ---------------------------------------------------------------- the tree
class TreeTests(unittest.TestCase):
    PACKAGE = ROOT / "src/ocudu_cuda_isac/telemetry"
    FILES = ("src/ocudu_cuda_isac/telemetry/__init__.py", "src/ocudu_cuda_isac/telemetry/__main__.py",
             "src/ocudu_cuda_isac/telemetry/aggregator.py", "src/ocudu_cuda_isac/telemetry/feed.py",
             "src/ocudu_cuda_isac/telemetry/follow.py", "src/ocudu_cuda_isac/telemetry/kpi.py",
             "src/ocudu_cuda_isac/telemetry/samplers.py", "src/ocudu_cuda_isac/telemetry/visit.py",
             "src/ocudu_cuda_isac/evaluation/deployment.py", "scripts/run_demo.py", "scripts/accept_s4_3.sh",
             "scripts/accept_s4_4.sh", "tests/unit/test_kpi_stream.py",
             "tests/unit/kpi_stream_double.py", "tests/unit/test_kpi_stream_driver.py", "tests/integration/kpi_stream.py",
             "tests/integration/advisor_demo.py", "tests/test_accept_s4_4.py", "configs/integration/kpi_stream.json",
             "experiments/demo/profile.json", "docs/interfaces/KPI_STREAM.md", "docs/interfaces/KPI.md", "Makefile")

    def test_files_are_ascii_and_do_not_name_the_project(self):
        # The working name lives on line 1 of the top-level README and nowhere else.
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for relative in self.FILES:
            data = (ROOT / relative).read_bytes()
            self.assertTrue(data.isascii(), relative)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), relative)
        # The gates of the earlier sprints keep their lines: this sprint adds a gate.
        make = (ROOT / "Makefile").read_text(encoding="ascii")
        self.assertIn("accept-s4.3:\n\tbash scripts/accept_s4_3.sh $(if $(S42_RUN),--s42-run $(S42_RUN)) "
                      "$(if $(LOOPS),--loops $(LOOPS))\n", make)
        self.assertIn("accept-s4.4:\n\tbash scripts/accept_s4_4.sh $(if $(S43_RUN),--s43-run $(S43_RUN)) "
                      "$(if $(LOOPS),--loops $(LOOPS))\n", make)

    def imports(self, path):
        found = []
        for node in ast.walk(ast.parse(path.read_text(encoding="ascii"))):
            if isinstance(node, ast.Import):
                found += [(0, alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                found.append((node.level, node.module or ""))
        return found

    def test_the_aggregator_imports_the_standard_library_and_nothing_else_of_this_checkout(self):
        modules = sorted(self.PACKAGE.glob("*.py"))
        self.assertEqual([path.name for path in modules], ["__init__.py", "__main__.py", "aggregator.py", "feed.py",
                                                           "follow.py", "kpi.py", "samplers.py", "visit.py"])
        names = {path.stem for path in modules}
        for path in modules:
            for level, name in self.imports(path):
                if level:
                    # A relative import stays inside the package: no reader, no scorecard and no second reduction.
                    self.assertEqual(level, 1, (path.name, name))
                    self.assertIn(name.split(".")[0] or "kpi", names, (path.name, name))
                else:
                    self.assertIn(name.split(".")[0], sys.stdlib_module_names, (path.name, name))
            text = path.read_text(encoding="ascii")
            for word in ("import torch", "import numpy", "pycuda", "cupy", "evaluation.", "sys.path"):
                self.assertNotIn(word, text.split('"""', 2)[2], (path.name, word))
        # The scorecard and the second reduction import nothing of the stream either: three counts, no shared code.
        for name in ("demo.py", "recount.py", "deployment.py"):
            self.assertNotIn("telemetry", (ROOT / "src/ocudu_cuda_isac/evaluation" / name).read_text(encoding="ascii")
                             .split('"""', 2)[2], name)
        self.assertEqual((reduction.BLOCK_OUTCOMES, reduction.WINDOW_STATES, reduction.JOB_STATES, reduction.RELEASE_OUTCOMES),
                         (demo.OUTCOMES, demo.WINDOW_STATES, demo.JOB_STATES, demo.RELEASE_OUTCOMES))
        self.assertEqual(set(reduction.GIVEN_UP) | {"ok"}, set(recount.TERMINAL))
        self.assertEqual(dict(reduction.GIVEN_UP), demo.GIVEN_UP)
        self.assertEqual((reduction.REQUEST_SCHEMA, reduction.RELEASE_SCHEMA), (recount.REQUEST_SCHEMA, demo.RELEASE_SCHEMA))
        self.assertEqual((follow.START_FILE, follow.VISITS_FILE, follow.MANIFEST_FILE, follow.LOOPS_DIR, follow.REMOVED_FILE,
                          aggregator.SCORECARD_FILE),
                         (dep.START_FILE, dep.VISITS_FILE, dep.MANIFEST_FILE, dep.LOOPS_DIR, dep.REMOVED_FILE, dep.CARD_FILE))
        self.assertEqual(tuple(kpi.BRANCHES), tuple(dep.BRANCHES))
        self.assertTrue(set(kpi.STREAMS) | {"radio"} | {f"decisions.{branch}" for branch in kpi.BRANCHES} == set(dep.STREAMS))

    def test_the_settings_of_the_feed_are_those_of_the_profile_and_carry_a_status(self):
        profile = json.loads((ROOT / "experiments/demo/profile.json").read_text(encoding="ascii"))
        settings = kpi.settings_of(profile)
        self.assertEqual(settings, kpi.DEFAULT_SETTINGS)
        self.assertEqual((settings["status"], settings["cadence_hz"], settings["aggregator"], settings["evaluator_view"]),
                         ("proposed", 2, True, "finished_visits"))
        self.assertEqual((kpi.window_ns(settings), profile["kpi_page"]["aggregation_window_s"]), (WINDOW, 0.5))
        for change, message in (({"cadence_hz": 0}, "cadence_hz is a number from 0.1 to 50"),
                                ({"status": "final"}, 'is "proposed" or "calibrated"'),
                                ({"aggregator": 1}, "aggregator is true or false"),
                                ({"evaluator_view": "always"}, "evaluator_view is one of: finished_visits, off"),
                                ({"feed_max_age_s": True}, "feed_max_age_s is a number")):
            with self.assertRaisesRegex(KpiError, message):
                kpi.check_settings(dict(settings, **change))
        with self.assertRaisesRegex(KpiError, "with exactly: schema, status, aggregator"):
            kpi.check_settings(dict(settings, extra=1))
        other = copy.deepcopy(profile)
        other["kpi_stream"]["cadence_hz"] = 4
        with self.assertRaisesRegex(KpiError, "aggregation_window_s is one period of kpi_stream.cadence_hz"):
            kpi.settings_of(other)
        del other["kpi_stream"]
        with self.assertRaisesRegex(KpiError, "the profile names no 'kpi_stream'"):
            kpi.settings_of(other)
        # The bounds that make a feed stale are those of the deployment and of the feed, each with its status.
        self.assertEqual(sorted(kpi.FAULTS), ["feed_age", "sampler", "transition", "visit_duration"])
        self.assertEqual((profile["deployment"]["status"], profile["deployment"]["transition_max_ms"],
                          profile["deployment"]["visit_max_s"]), ("proposed", 30000, 120))

    def test_the_check_of_the_stream_is_built_and_the_runner_starts_the_aggregator_off_the_gpu(self):
        # Sprint 4.4 built the last check of a verdict: none may be reported as not built any more.
        self.assertEqual((dep.BUILT_LATER, dep.CHECKS[-1]), ({}, "kpi"))
        with self.assertRaisesRegex(dep.DeploymentError, "the check kpi is built: it passes or it fails"):
            dep.check_result("not_built", "kpi", "later")
        runner = (ROOT / "scripts/run_demo.py").read_text(encoding="ascii")
        for needed in ('stream_aggregator.start_beside(directory, cpus["tools"], os.getpid(), log)',
                       'checks["kpi"] = self.kpi_check(ticket, card, where)', 'parser.add_argument("--kpi", choices=("on", "off")',
                       "kpi.counts_problems(card[\"counts\"], plain, labeled)"):
            self.assertIn(needed, runner)
        self.assertNotIn('"not_built", "kpi"', runner)
        # The process gets no GPU and a session of its own, sets the variable for itself as well, and places itself
        # where it is told.
        source = (self.PACKAGE / "aggregator.py").read_text(encoding="ascii")
        for needed in ('"-m", "ocudu_cuda_isac.telemetry", "--run-dir", str(directory)', '"CUDA_VISIBLE_DEVICES": ""',
                       "start_new_session=True", 'os.environ["CUDA_VISIBLE_DEVICES"] = ""', "os.sched_setaffinity(0,",
                       "os.O_EXCL | os.O_APPEND"):
            self.assertIn(needed, source)
        # What changes the process that runs it is in one function of the package, isolate(), and the package calls
        # it once, in main(): a function that a caller may use in its own process changes neither its environment
        # nor its CPUs nor its directory.
        changes = re.compile(r"os\.environ\[[^\]]+\]\s*=[^=]|os\.environ\.(?:update|setdefault|pop|clear)\(|"
                             r"os\.(?:putenv|unsetenv|sched_setaffinity|chdir|nice|setpriority)\(")
        for path in sorted(self.PACKAGE.glob("*.py")):
            text = path.read_text(encoding="ascii")
            tree = ast.parse(text)
            inside = sum(len(changes.findall(ast.get_source_segment(text, node))) for node in tree.body
                         if isinstance(node, ast.FunctionDef) and node.name == "isolate")
            self.assertEqual((len(changes.findall(text)), inside), (2, 2) if path.name == "aggregator.py" else (0, 0),
                             path.name)
            callers = [function.name for function in ast.walk(tree) if isinstance(function, ast.FunctionDef)
                       for node in ast.walk(function)
                       if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) == "isolate"]
            self.assertEqual(callers, ["main"] if path.name == "aggregator.py" else [], path.name)
        # It opens one file for writing: its stream. Every other open of the package reads.
        for path in sorted(self.PACKAGE.glob("*.py")):
            text = path.read_text(encoding="ascii")
            self.assertNotIn(".write_text(", text, path.name)
            self.assertNotIn(".write_bytes(", text, path.name)
            self.assertNotIn(".unlink(", text, path.name)
            self.assertNotIn(".mkdir(", text, path.name)
            for mode in ('"w"', '"wb"', '"a"', '"ab"', '"x"'):
                self.assertNotIn(f", {mode}", text, (path.name, mode))
        self.assertEqual(source.count("os.open("), 1)


if __name__ == "__main__":
    unittest.main()
