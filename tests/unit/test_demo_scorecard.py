"""Sprint 4.2 unit gate (selector demo_scorecard): python tests/unit/test_demo_scorecard.py

The scorecard of the demonstration joins releases, completions, decisions and offline-only truth.
This gate checks the join on records that the test writes itself, with a known answer for every
count, and needs the standard library only:

  * a deadline at its boundary and one nanosecond past it, for a radio job and for a window;
  * five target-present windows with two timely positives, one late positive, one negative and
    one drop: timely presence is 2 of 5. Four target-absent windows with one positive and one
    missing: 1 of 4 false alerts and one missing;
  * a duplicate key and a negative latency fail, wherever they come from;
  * four transport blocks are scheduled and three finish within their budget: 3 of 4, although
    the fourth never finishes;
  * a decode of the lead-in carries the key of the opportunity it repeats: it is counted apart,
    and a join over both files is refused. A cold run is never pooled with a warm one;
  * the clock map: the release of a slot is the end of that slot. Under the map Sprint 4.1 named
    a decision of its accepted run precedes its last contributing sample, which is refused;
  * the parts of a latency add up to it and never hold the PUSCH service time;
  * a CRC pass with other bytes is a correctness failure, whatever the receiver recorded;
  * a count without an eligible case is undefined, never zero;
  * a window in the band of the threshold is counted as published, with the bounds it could take;
  * the second reduction, evaluation/recount.py, shares no code with the scorecard and agrees
    with it on every integer count of a run that this test writes to disk;
  * the tree: the files of the sprint are ASCII, the two reductions import nothing of each
    other, and the configuration of the gate takes its proposals from the profile and from
    Sprint 4.1.
"""

import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.evaluation import demo  # noqa: E402
from ocudu_cuda_isac.evaluation import recount  # noqa: E402
from ocudu_cuda_isac.evaluation.demo import ScorecardError  # noqa: E402
from ocudu_cuda_isac.sensing import pilot_ls as radio_clock  # noqa: E402

SCS = 30
SLOT_NS = 500_000
# The reference symbols of the demonstration grant, 2 and 11, in T_c from the start of their slot: the start
# of the useful part of symbol 2 and the end of the useful part of symbol 11 (30 kHz, kappa 64).
FIRST_TC = 2 * (65536 + 4608) + 1024 + 4608
LAST_TC = 11 * (65536 + 4608) + 1024 + 4608 + 65536
# What the model of this test puts behind the start of the job of the last slot of a window.
READY, PUBLISH, NOTIFY, SUBMIT, INGEST, KERNELS, ENGINE, COLLECT = 150_000, 800, 400, 1_000, 13_000, 6_000, 96_000, 13_000
AFTER_START = READY + PUBLISH + NOTIFY + SUBMIT + INGEST + KERNELS + ENGINE + COLLECT
START_AFTER_RELEASE = 40
# First contributing sample to decision of a window of three slots under release_is_slot_end, in ns: the two
# slots between the first and the last release, the first slot from its first sample on, and the path behind.
REMAINDER_FIRST = demo.tc_ns(983040 - FIRST_TC)
LATENCY = 2 * SLOT_NS + REMAINDER_FIRST + START_AFTER_RELEASE + AFTER_START
THRESHOLD = -7.5
BLOCK = bytes(range(200)) * 6 + b"x" * 17  # 1,217 bytes, as the transport block of the demonstration grant


def levels(status="proposed", clock_map="release_is_slot_end", allowance_us=500, deadline_us=5000, band=0.05):
    return {"schema": demo.LEVELS_SCHEMA, "status": status, "clock_map": clock_map,
            "radio": {"allowance_us": allowance_us},
            "sensing": {"cusense_like": {"deadline_us": deadline_us}, "delay_doppler": {"deadline_us": 50000}},
            "threshold_band": {"logit": band, "rule": "as_published"}}


class Run:
    """A paced run of some realizations, written by the test: uplink slots 7, 8 and 9 of every period of ten slots."""

    def __init__(self, realizations=("a", "b"), periods=2, start_ns=10_000_000_000, allowance_us=500, lead=0,
                 service_us=180.0, backends=("cuda",)):
        self.realizations, self.periods, self.start, self.allowance_us = list(realizations), periods, start_ns, allowance_us
        self.backends = list(backends)
        self.opportunities, offset, before = [], 0, None
        for name in self.realizations:
            for period in range(periods):
                for slot in (7, 8, 9):
                    absolute = 10 * period + slot
                    if before is not None:
                        offset += (absolute - before[1]) * 500 if before[0] == name else 5000
                    before = (name, absolute)
                    index = len([item for item in self.opportunities if item["realization_id"] == f"rz-{name}"])
                    self.opportunities.append({"realization_id": f"rz-{name}", "opportunity_id": f"rz-{name}.{index:04d}",
                                               "sfn": absolute // 20, "slot": absolute % 20, "index": index,
                                               "grant_id": "g", "absolute": absolute, "offset_us": offset})
        self.releases, self.records, self.checked = [], [], {}
        digest = hashlib.sha256(BLOCK).hexdigest()
        for sequence, item in enumerate(self.opportunities):
            release = start_ns + 1000 * item["offset_us"]
            began = release + START_AFTER_RELEASE
            decodes, now = [], began + 12_000
            for backend in self.backends:
                key = f"{item['opportunity_id']}/{backend}"
                called = now + int(round(1000 * service_us))
                decodes.append({"backend": backend, "key": key, "outcome": "decoded", "skip": None, "t_start_ns": now,
                                "t_callback_ns": called, "service_us": service_us})
                self.records.append({
                    "schema": "radio/v1", "key": key, "opportunity_id": item["opportunity_id"], "backend": backend,
                    "opportunity_sequence": sequence, "grant_id": "g", "outcome": "decoded", "crc_ok": True,
                    "payload_match": True, "decoded_sha256": digest, "decoded_file": f"{sequence:04d}.{backend}.bin",
                    "path": {"executed": "resident"}, "retry": 0, "tb": {"id": "g", "bytes": len(BLOCK), "bits": 8 * len(BLOCK)},
                    "timing": {"service_us": service_us, "first_use": lead == 0 and sequence == 0}})
                self.checked[key] = {"original_bytes": len(BLOCK), "original_sha256": digest, "decoded_sha256": digest,
                                     "equal": True}
                now = called
            self.releases.append({
                "schema": "pace-release/v1", "run_id": "unit", "sequence": sequence, "opportunity_id": item["opportunity_id"],
                "sfn": item["sfn"], "slot": item["slot"], "offset_us": item["offset_us"], "outcome": "on_time",
                "overrun": False, "t_release_ns": release, "t_free_ns": release - 400_000, "t_ready_ns": release - 300_000,
                "t_start_ns": began, "t_done_ns": now + 6_000, "fill_us": 76.5, "decodes": decodes})
        self.lead_in = []
        for position in range(lead):
            line = self.releases[position]
            self.lead_in.append({
                "schema": "pace-lead-in/v1", "run_id": "unit", "sequence": position, "opportunity_sequence": position,
                "opportunity_id": line["opportunity_id"], "sfn": line["sfn"], "slot": line["slot"], "grant_id": "g",
                "offset_us": line["offset_us"], "lead_us": 10000, "issued": True, "t_issue_ns": line["t_release_ns"] - 10_000_000,
                "t_ready_ns": line["t_release_ns"] - 10_100_000, "t_start_ns": line["t_release_ns"] - 10_000_000,
                "t_done_ns": line["t_release_ns"] - 9_700_000, "fill_us": 76.5, "released": True,
                "decodes": [{"backend": backend, "key": decode["key"], "outcome": "decoded", "crc_ok": True,
                             "payload_match": True, "t_start_ns": line["t_release_ns"] - 10_000_000,
                             "t_callback_ns": line["t_release_ns"] - 9_800_000,
                             "service_us": 1300.0 if position == 0 else 185.0, "path": {"executed": "resident"}}
                            for backend, decode in zip(self.backends, line["decodes"])]})
        self.pacing = {"schema": "pace-report/v1", "allowance_us": allowance_us, "latest_start_us": 250,
                       "t_start_ns": start_ns, "counts": {}}
        if lead:
            self.pacing["lead_in"] = {"releases": lead, "lead_us": 10000, "before_first_release_us": 3800.0}

    def key(self, name, index):
        return radio_clock.opaque_key(f"rz-{name}.{index:04d}")

    def episode(self, name):
        return radio_clock.opaque_key(f"rz-{name}")

    def release_of(self, name, index):
        return [line for line in self.releases if line["opportunity_id"] == f"rz-{name}.{index:04d}"][0]

    def radio(self, **changes):
        return demo.reduce_radio(self.pacing, changes.get("releases", self.releases), changes.get("records", self.records),
                                 changes.get("checked", self.checked), changes.get("lead_in", self.lead_in))

    def declared(self):
        return demo.declared_windows(self.opportunities, SCS, 10, [7, 8, 9])

    def truth(self, present=("a",)):
        return {self.episode(name): {"label": int(name in present), "pair": f"ep-{name}",
                                     "positions": {self.key(name, index): [1.0 + index, 2.0]
                                                   for index in range(3 * self.periods)}}
                for name in self.realizations}

    def decisions(self, changes=None, runtime="native", standalone=False):
        """The decision lines of a sensor on this run. changes: {(realization, period): {...}} for one window each.

        A window is scored above the threshold for a realization named "a" and below it otherwise,
        unless its change says: logit, delay_ns, status (gap, invalid, stale_skipped), missing,
        position, location (False for a branch without one), kalman (False for a smoothing stage
        without the filter).
        """
        changes, lines = changes or {}, []
        for name in self.realizations:
            for period in range(self.periods):
                change = changes.get((name, period), {})
                if change.get("missing"):
                    continue
                window = {"id": f"1/{self.episode(name)}/{period}", "epoch": 1, "episode": self.episode(name), "period": period}
                last = self.release_of(name, 3 * period + 2)
                began = last["t_release_ns"] if last["t_start_ns"] is None else last["t_start_ns"]
                ready = began + READY if not standalone else 50_000_000_000 + 5_000_000 * len(lines)
                trigger = {"epoch": 1, "sequence": len(lines), "opportunity": self.key(name, 3 * period + 2),
                           "absolute_slot": 10 * period + 9}
                for _ in range(2):
                    lines.append({"schema": "cusense-decision/v1", "status": "insufficient_history", "window": window,
                                  "reason": "the window is filling", "runtime": runtime, "trigger": trigger,
                                  "t_ready_ns": ready, "t_publish_ns": ready + PUBLISH, "t_decision_ns": ready + 2_000,
                                  "marks": None, "deadline": None})
                status = change.get("status", "ok")
                line = {"schema": "cusense-decision/v1", "status": status, "window": window, "runtime": runtime,
                        "reason": None if status == "ok" else f"the window ended as {status}", "trigger": trigger,
                        "t_ready_ns": ready, "t_publish_ns": ready + PUBLISH, "t_window_ns": ready + PUBLISH + NOTIFY,
                        "t_decision_ns": ready + PUBLISH + NOTIFY, "marks": None, "deadline": None, "score": None,
                        "decision": None, "location": None, "smoothed": None, "input": None}
                if status == "ok":
                    logit = change.get("logit", THRESHOLD + (9.0 if name == "a" else -3.0))
                    notify = ready + PUBLISH + NOTIFY
                    marks = {"t_notify_ns": notify, "t_submit_ns": notify + SUBMIT, "t_ingest_ns": notify + SUBMIT + INGEST,
                             "t_kernels_ns": notify + SUBMIT + INGEST + KERNELS,
                             "t_engine_ns": notify + SUBMIT + INGEST + KERNELS + ENGINE}
                    decided = marks["t_engine_ns"] + COLLECT + change.get("delay_ns", 0)
                    place = change.get("position", [1.0 + 3 * period + 2, 5.0])
                    line.update(
                        contributing=[{"sequence": 3 * period + k, "opportunity": self.key(name, 3 * period + k),
                                       "absolute_slot": 10 * period + 7 + k} for k in range(3)],
                        time={"unit": "tc", "tc_per_second": radio_clock.TC_PER_SECOND,
                              "t_first_sample": radio_clock.slot_start_tc(SCS, 10 * period + 7) + FIRST_TC,
                              "t_last_sample": radio_clock.slot_start_tc(SCS, 10 * period + 9) + LAST_TC},
                        score={"logit": logit, "probability": 0.5},
                        decision={"present": logit > THRESHOLD, "threshold_logit": THRESHOLD, "detector": "frozen_threshold"},
                        input={"sha256": hashlib.sha256(f"{name}/{period}".encode()).hexdigest()},
                        t_decision_ns=decided)
                    if runtime == "native":
                        line["marks"] = marks
                    else:
                        # A reference sensor marks its window and its decision, and no stage of a device.
                        line["t_window_ns"] = notify + 600_000
                        line["t_decision_ns"] = notify + 600_000 + 800_000 + change.get("delay_ns", 0)
                    if change.get("location", True):
                        line["location"] = {"cell": [1, 1], "position_m": place, "probability": 0.5}
                        line["smoothed"] = {"position_m": [place[0], place[1] - 1.0],
                                            "kalman_position_m": [place[0], place[1] - 2.0]}
                        if not change.get("kalman", True):
                            del line["smoothed"]["kalman_position_m"]
                lines.append(line)
        return lines

    def sensing(self, changes=None, truth=None, deadline_ns=5_000_000, clock_map="release_is_slot_end", band=0.05,
                runtime="native", decisions=None):
        lines = self.decisions(changes, runtime) if decisions is None else decisions
        return demo.reduce_sensing("cusense_like", lines, self.declared(), deadline_ns, clock_map, SCS,
                                   self.radio()["jobs"], truth, band)

    def rows(self, label="r0", arm="concurrent", changes=None, truth=None, plan=None, identity=None, **options):
        plan = plan or levels(allowance_us=self.allowance_us)
        sensing = []
        if arm in ("concurrent", "concurrent_reference"):
            sensing = [self.sensing(changes, truth, 1000 * plan["sensing"]["cusense_like"]["deadline_us"],
                                    plan["clock_map"], plan["threshold_band"]["logit"], **options)]
        accounts = None
        if arm != "dsp_only":
            count = len(self.releases)
            accounts = {"o3": {"eligible": count, "ended": {"published": count, "dropped": 0},
                               "after_publication": {"released": count, "reclaimed": 0, "pending": 0}}}
        return demo.reduce_arm(label, arm, "live" if sensing else "none", plan, self.radio(), accounts, sensing,
                               identity or {"sharing": "mps", "fault": None})


class NumberTests(unittest.TestCase):
    def test_a_quantile_is_the_nearest_rank_and_carries_its_sample_count(self):
        # The vector of the KPI contract: five service times give a median of 300 and a 95th percentile of 500.
        made = demo.summary([100, 200, 300, 400, 500])
        self.assertEqual((made["count"], made["p50_us"], made["p95_us"], made["mean_us"], made["min_us"], made["max_us"]),
                         (5, 300.0, 500.0, 300.0, 100.0, 500.0))
        # Five samples do not resolve a 95th percentile, and the record says so beside the value.
        self.assertEqual(made["resolved"], {"p50": True, "p95": False, "p99": False, "p999": False})
        self.assertIsNone(made["p999_us"])
        # The vector of the calibration card: a thousand samples of 1 to 1,000 us give a 99th percentile of 990.
        thousand = demo.summary(range(1, 1001))
        self.assertEqual((thousand["p99_us"], thousand["p999_us"], thousand["p50_us"]), (990.0, 999.0, 500.0))
        self.assertEqual(thousand["resolved"], {"p50": True, "p95": True, "p99": True, "p999": True})
        self.assertEqual((demo.nearest_rank([3, 1, 2], 500), demo.nearest_rank([7], 999), demo.nearest_rank([], 500)),
                         (2, 7, None))
        self.assertEqual([demo.resolves(count, 990) for count in (99, 100)], [False, True])

    def test_a_count_without_an_eligible_case_is_undefined_and_never_zero(self):
        empty = demo.summary([])
        self.assertEqual((empty["count"], empty["p50_us"], empty["p99_us"], empty["mean_us"], empty["undefined"]),
                         (0, None, None, None, "no sample"))
        none = demo.ratio(0, 0, "eligible target-absent windows")
        self.assertEqual((none["value"], none["undefined"]), (None, "no eligible case: 0 eligible target-absent windows"))
        some = demo.ratio(2, 5, "eligible target-present windows")
        self.assertEqual((some["value"], some["undefined"], some["numerator"], some["denominator"]), (0.4, None, 2, 5))
        self.assertEqual(demo.ratio(0, 4, "windows")["value"], 0.0)
        for numerator, denominator in ((3, 2), (-1, 2), (1.0, 2), (True, 2)):
            with self.assertRaisesRegex(ScorecardError, "no count over its denominator"):
                demo.ratio(numerator, denominator, "windows")

    def test_service_levels_carry_one_status_a_clock_map_and_a_band(self):
        plan = levels()
        self.assertIs(demo.check_levels(plan), plan)
        self.assertEqual(len(demo.levels_sha256(plan)), 64)
        self.assertNotEqual(demo.levels_sha256(plan), demo.levels_sha256(levels(deadline_us=5001)))
        for change, message in (
                (lambda p: p.update(status="measured"), 'the status of service levels is "proposed" or "calibrated"'),
                (lambda p: p.update(clock_map="slot"), "unknown clock map"),
                (lambda p: p["radio"].update(allowance_us=0), "radio.allowance_us must be an integer of at least 1"),
                (lambda p: p["radio"].update(latest_start_us=1), "radio levels name exactly allowance_us"),
                (lambda p: p["sensing"].update(angle={"deadline_us": 1}), "sensing levels name a deadline"),
                (lambda p: p["sensing"]["cusense_like"].update(deadline_us=1.5), "deadline_us must be an integer"),
                (lambda p: p["threshold_band"].update(logit=-0.1), "threshold_band.logit is a finite number"),
                (lambda p: p["threshold_band"].update(rule="drop"), "threshold_band names its width"),
                (lambda p: p.pop("status"), "service levels are a demo-service-levels/v1 object"),
                (lambda p: p.update(schema="levels/v0"), "service levels are a demo-service-levels/v1 object")):
            broken = copy.deepcopy(plan)
            change(broken)
            with self.assertRaisesRegex(ScorecardError, message):
                demo.check_levels(broken)


class RadioTests(unittest.TestCase):
    def test_a_job_meets_its_release_plus_the_allowance_at_the_boundary_and_misses_it_one_ns_later(self):
        run = Run(realizations=("a",), periods=1)
        first, second = run.releases[0], run.releases[1]
        first["t_done_ns"] = first["t_release_ns"] + 500_000
        second["t_done_ns"] = second["t_release_ns"] + 500_001
        first["decodes"][0]["t_callback_ns"] = first["t_release_ns"] + 500_000
        second["decodes"][0]["t_callback_ns"] = second["t_release_ns"] + 500_001
        made = run.radio()
        self.assertEqual([job["state"] for job in made["jobs"]], ["within_allowance", "overrun", "within_allowance"])
        self.assertEqual([job["t_deadline_ns"] - job["t_release_ns"] for job in made["jobs"]], [500_000] * 3)
        self.assertEqual([block["within_allowance"] for block in made["blocks"]], [True, False, True])
        card = demo.scorecard([demo.reduce_arm("r0", "dsp_only", "none", levels(), made)])
        self.assertEqual((card["radio"]["jobs"]["within_allowance"]["numerator"], card["radio"]["jobs"]["misses"]["numerator"],
                          card["radio"]["jobs"]["offered"]), (2, 1, 3))
        self.assertIn("inclusive", card["radio"]["deadline"])

    def test_three_of_four_blocks_finish_within_budget_although_the_fourth_never_finishes(self):
        run = Run(realizations=("a",), periods=2)
        run.releases, run.records = run.releases[:4], run.records[:4]
        # The fourth job was started and its decoder never called back: no completion, no bytes, a timeout.
        last = run.releases[3]
        last.update(t_done_ns=None)
        last["decodes"][0].update(outcome="timeout", t_callback_ns=None, service_us=None)
        run.records[3].update(outcome="timeout", crc_ok=False, payload_match=False, decoded_sha256=None, decoded_file=None)
        run.records[3]["timing"]["service_us"] = None
        run.checked[run.records[3]["key"]].update(decoded_sha256=None, equal=None)
        card = demo.scorecard([demo.reduce_arm("r0", "dsp_only", "none", levels(), run.radio())])
        jobs, backend = card["radio"]["jobs"], card["radio"]["backends"]["cuda"]
        self.assertEqual((jobs["within_allowance"]["numerator"], jobs["within_allowance"]["denominator"]), (3, 4))
        self.assertEqual(jobs["within_allowance"]["value"], 0.75)
        self.assertEqual(jobs["states"], {"within_allowance": 3, "overrun": 0, "skipped": 0, "unfinished": 1})
        self.assertEqual((backend["within_allowance"]["numerator"], backend["scheduled"], backend["outcomes"]["timeout"],
                          backend["outcomes"]["decoded"]), (3, 4, 1, 3))
        self.assertEqual(backend["block_error_rate"]["numerator"], 1)
        # A skipped release stays in the denominator as well, with a block that was never dispatched.
        skipped = Run(realizations=("a",), periods=2)
        skipped.releases, skipped.records = skipped.releases[:4], skipped.records[:4]
        line = skipped.releases[1]
        line.update(outcome="skipped", t_ready_ns=None, t_start_ns=None, t_done_ns=None, fill_us=None)
        line["decodes"][0].update(outcome="not_dispatched", skip="missed_release", t_start_ns=None, t_callback_ns=None,
                                  service_us=None)
        skipped.records[1].update(outcome="not_dispatched", crc_ok=False, payload_match=False, decoded_sha256=None,
                                  decoded_file=None, path=None)
        skipped.records[1]["timing"]["service_us"] = None
        skipped.checked[skipped.records[1]["key"]].update(decoded_sha256=None, equal=None)
        card = demo.scorecard([demo.reduce_arm("r0", "dsp_only", "none", levels(), skipped.radio())])
        self.assertEqual((card["radio"]["jobs"]["states"]["skipped"], card["radio"]["jobs"]["released"],
                          card["radio"]["jobs"]["within_allowance"]["denominator"],
                          card["radio"]["backends"]["cuda"]["outcomes"]["not_dispatched"],
                          card["radio"]["backends"]["cuda"]["scheduled"]), (1, 3, 4, 1, 4))
        self.assertEqual(card["reconciliation"]["problems"], [])

    def test_a_crc_pass_with_other_bytes_is_a_correctness_failure_whatever_the_receiver_recorded(self):
        run = Run(realizations=("a",), periods=1)
        key = run.records[1]["key"]
        # The receiver calls the block decoded. The evaluator read its bytes and found another block.
        run.checked[key].update(decoded_sha256="0" * 64, equal=False)
        made = run.radio()
        block = made["blocks"][1]
        self.assertEqual((block["outcome"], block["evaluated"], block["crc_ok"], block["payload_match"],
                          block["correctness_failure"], block["consistent"]),
                         ("decoded", "payload_mismatch", True, False, True, False))
        card = demo.scorecard([demo.reduce_arm("r0", "dsp_only", "none", levels(), made)])
        backend = card["radio"]["backends"]["cuda"]
        self.assertEqual((backend["correctness_failures"], backend["inconsistent_records"], backend["outcomes"]["decoded"],
                          backend["outcomes"]["payload_mismatch"], backend["crc_pass"]["numerator"]), (1, 1, 2, 1, 3))
        self.assertEqual((backend["bytes_checked"], backend["bytes_matched"]), (3 * 1217, 2 * 1217))
        self.assertEqual(backend["goodput"]["correct_bits"], 2 * 1217 * 8)
        # The same when the receiver itself recorded the mismatch: one rule, from the CRC flag and the bytes.
        run.records[1].update(outcome="payload_mismatch", payload_match=False)
        block = run.radio()["blocks"][1]
        self.assertEqual((block["evaluated"], block["correctness_failure"], block["consistent"]),
                         ("payload_mismatch", True, True))
        self.assertEqual([demo.classify(*case) for case in (
            ("decoded", True, True), ("decoded", True, False), ("crc_fail", False, False), ("timeout", False, False),
            ("not_dispatched", False, False), ("decoder_error", True, True))],
            ["decoded", "payload_mismatch", "crc_fail", "timeout", "not_dispatched", "decoder_error"])
        # A CRC pass whose bytes the evaluator was not given is refused, and so is a block it never looked at.
        del run.checked[key]
        with self.assertRaisesRegex(ScorecardError, "the evaluator compared no bytes for the decode"):
            run.radio()
        run.checked[key] = {"original_bytes": 1217, "original_sha256": "1" * 64, "decoded_sha256": None, "equal": None}
        with self.assertRaisesRegex(ScorecardError, "passed its CRC, and the evaluator was given no bytes of it"):
            run.radio()
        # Without any comparison the rows say that no byte was checked, and the card repeats it.
        made = Run(realizations=("a",), periods=1).radio(checked=None)
        card = demo.scorecard([demo.reduce_arm("r0", "dsp_only", "none", levels(), made)])
        self.assertEqual((made["payload_checked"], card["radio"]["payload_checked"],
                          card["radio"]["backends"]["cuda"]["bytes_checked"]), (False, False, 0))

    def test_goodput_is_correct_payload_bits_over_the_offered_schedule(self):
        run = Run(realizations=("a",), periods=1)
        card = demo.scorecard([demo.reduce_arm("r0", "dsp_only", "none", levels(), run.radio())])
        radio, backend = card["radio"], card["radio"]["backends"]["cuda"]
        # Three releases 500 us apart and an allowance of 500 us: 1.5 ms of offered schedule.
        self.assertEqual((radio["time_base"]["name"], radio["time_base"]["seconds"]), ("offered_schedule", 0.0015))
        self.assertEqual((backend["goodput"]["offered_bits"], backend["goodput"]["correct_bits"]), (3 * 9736, 3 * 9736))
        self.assertAlmostEqual(backend["goodput"]["goodput_bit_s"], 3 * 9736 / 0.0015)
        self.assertEqual((backend["unique_payloads"], backend["service"]["count"]), (3, 2))
        # Two runs of one schedule: twice the bits over twice the time, and a block counts once per run.
        pooled = demo.scorecard([demo.reduce_arm(label, "dsp_only", "none", levels(), Run(realizations=("a",), periods=1,
                                                                                         lead=1).radio())
                                 for label in ("r0", "r1")])
        self.assertEqual((pooled["radio"]["time_base"]["seconds"], pooled["radio"]["backends"]["cuda"]["unique_payloads"],
                          pooled["runs"], pooled["pooled"]), (0.003, 6, ["r0", "r1"], 2))
        self.assertAlmostEqual(pooled["radio"]["backends"]["cuda"]["goodput"]["goodput_bit_s"], 3 * 9736 / 0.0015)

    def test_a_duplicate_key_fails(self):
        run = Run(realizations=("a",), periods=1)
        with self.assertRaisesRegex(ScorecardError, "duplicate key: the opportunity rz-a.0000 is released twice"):
            run.radio(releases=run.releases + [copy.deepcopy(run.releases[0])])
        with self.assertRaisesRegex(ScorecardError, "duplicate key: the radio record rz-a.0001/cuda is listed twice"):
            run.radio(records=run.records + [copy.deepcopy(run.records[1])])
        twice = copy.deepcopy(run.releases)
        twice[2]["decodes"][0]["key"] = twice[1]["decodes"][0]["key"]
        with self.assertRaisesRegex(ScorecardError, "duplicate key: two releases name the decode rz-a.0001/cuda"):
            run.radio(releases=twice)
        with self.assertRaisesRegex(ScorecardError, "names the decode rz-a.0002/cuda, and no radio record has that key"):
            run.radio(records=run.records[:2])
        with self.assertRaisesRegex(ScorecardError, "the radio record rz-a.0002/cuda is named by no release"):
            run.radio(releases=run.releases[:2])

    def test_a_negative_latency_fails(self):
        for change, message in (
                (lambda line: line.update(t_start_ns=line["t_release_ns"] - 5), "started 5 ns before its release"),
                (lambda line: line.update(t_done_ns=line["t_start_ns"] - 1), "ended 1 ns before it started"),
                (lambda line: line["decodes"][0].update(t_callback_ns=line["decodes"][0]["t_start_ns"] - 1),
                 "called back before it started"),
                (lambda line: line["decodes"][0].update(t_start_ns=line["t_release_ns"] - 7),
                 "started 7 ns before the release of its job")):
            run = Run(realizations=("a",), periods=1)
            change(run.releases[1])
            with self.assertRaisesRegex(ScorecardError, "negative latency: .*" + message):
                run.radio()
        run = Run(realizations=("a",), periods=1)
        run.records[0]["timing"]["service_us"] = -0.5
        with self.assertRaisesRegex(ScorecardError, "negative latency: the decode rz-a.0000/cuda names a service time"):
            run.radio()

    def test_a_decode_of_the_lead_in_is_no_release_and_is_counted_apart(self):
        run = Run(realizations=("a",), periods=2, lead=3)
        # A decode of the lead-in carries the key of the opportunity it repeats.
        self.assertEqual([line["decodes"][0]["key"] for line in run.lead_in],
                         [line["decodes"][0]["key"] for line in run.releases[:3]])
        made = run.radio()
        self.assertEqual((len(made["jobs"]), len(made["blocks"]), len(made["lead_in_decodes"]), made["lead_in"]),
                         (6, 6, 3, {"releases": 3, "lead_us": 10000}))
        card = demo.scorecard([demo.reduce_arm("r0", "dsp_only", "none", levels(), made)])
        counts = card["counts"]
        self.assertEqual((counts["radio.releases.offered"], counts["radio.tb.cuda.scheduled"],
                          counts["radio.lead_in.decodes"], counts["radio.first_use_in_schedule"],
                          counts["radio.tb.cuda.service_samples"]), (6, 6, 3, 0, 6))
        # Joined by key over both files, the first three opportunities would be counted twice: refused.
        with self.assertRaisesRegex(ScorecardError, "line 6 of the releases is no pace-release/v1 line: a decode of the "
                                                    "lead-in is no release, and joined as one it would count its "
                                                    "opportunity twice"):
            run.radio(releases=run.releases + run.lead_in)
        # The same line under the schema of a release is still a second line under one key.
        dressed = [dict(copy.deepcopy(run.releases[position]), sequence=6 + position) for position in range(3)]
        with self.assertRaisesRegex(ScorecardError, "duplicate key: the opportunity rz-a.0000 is released twice. A decode "
                                                    "of the lead-in carries the key of the opportunity it repeats"):
            run.radio(releases=run.releases + dressed)
        # The lines of a lead-in and the report of the run go together, and a lead-in repeats releases of its schedule.
        with self.assertRaisesRegex(ScorecardError, "names a lead-in exactly when the lines of one are given"):
            run.radio(lead_in=[])
        with self.assertRaisesRegex(ScorecardError, "names a lead-in of 3 decodes, and 2 lines were given"):
            run.radio(lead_in=run.lead_in[:2])
        other = copy.deepcopy(run.lead_in)
        other[0]["opportunity_id"] = "rz-z.0000"
        with self.assertRaisesRegex(ScorecardError, "the lead-in repeats rz-z.0000, which the schedule does not offer"):
            run.radio(lead_in=other)
        cold = Run(realizations=("a",), periods=2)
        with self.assertRaisesRegex(ScorecardError, "a run without a lead-in is a cold run"):
            cold.radio(lead_in=run.lead_in)

    def test_the_cold_start_is_a_row_of_its_own(self):
        warm = [demo.reduce_arm(label, "dsp_only", "none", levels(), Run(realizations=("a",), periods=2, lead=3).radio())
                for label in ("r0", "r1")]
        loss = {"run": "s41-spark-ecf8-20261123T140213Z", "skipped_releases_per_run": 2}
        card = demo.scorecard(warm, loss)
        row = card["cold_start"]
        self.assertEqual((row["apart"], row["label"], row["source"], row["runs"], row["decodes"], row["decoded"],
                          row["first_use_in_schedule"], row["in_statistics_of_the_schedule"], row["loss_without_lead_in"]),
                         (True, "warm", "pacing/lead_in.jsonl", 2, 6, 6, 0, 0, loss))
        self.assertEqual([entry["p50_us"] for entry in row["by_decode"]["cuda"]], [1300.0, 185.0, 185.0])
        self.assertEqual((row["first_release"]["cuda"]["p50_us"], row["before_first_release"]["p50_us"]), (180.0, 3800.0))
        # No sample of the schedule is a decode of the lead-in: twelve releases, twelve samples, none of 1.3 ms.
        service = card["radio"]["backends"]["cuda"]["service"]
        self.assertEqual((service["count"], service["max_us"], card["radio"]["backends"]["cuda"]["service_left_out"]["first_use"]),
                         (12, 180.0, 0))
        # A run without a lead-in: the first release is the first use, it is left out of the service statistics,
        # it stays in every count, and the card is labeled cold.
        cold = demo.reduce_arm("c0", "dsp_only", "none", levels(), Run(realizations=("a",), periods=2).radio())
        card = demo.scorecard([cold])
        self.assertEqual((card["cold"], card["cold_start"]["label"], card["cold_start"]["apart"],
                          card["cold_start"]["first_use_in_schedule"], card["cold_start"]["lead_in"]),
                         (True, "cold", False, 1, None))
        self.assertEqual((card["radio"]["backends"]["cuda"]["service"]["count"], card["radio"]["jobs"]["offered"],
                          card["radio"]["backends"]["cuda"]["service_left_out"]["first_use"]), (5, 6, 1))
        # A cold run is never pooled with a warm one.
        with self.assertRaisesRegex(ScorecardError, "a run without a lead-in is a cold run and is never pooled with a "
                                                    "warm one"):
            demo.scorecard(warm + [cold])


class WindowTests(unittest.TestCase):
    def test_the_schedule_and_the_specification_declare_the_windows_before_a_run(self):
        run = Run(realizations=("a", "b"), periods=3)
        declared = run.declared()
        self.assertEqual(len(declared), 6)
        self.assertEqual(declared[0], {"episode": run.episode("a"), "index": 0,
                                       "opportunities": [run.key("a", 0), run.key("a", 1), run.key("a", 2)]})
        self.assertEqual([(item["episode"] == run.episode("b"), item["index"]) for item in declared[3:]],
                         [(True, 0), (True, 1), (True, 2)])
        # A period of which the schedule offers two slots declares no window: nothing can complete it.
        short = [item for item in run.opportunities if item["opportunity_id"] != "rz-a.0004"]
        self.assertEqual([(item["episode"] == run.episode("a"), item["index"]) for item in
                          demo.declared_windows(short, SCS, 10, [7, 8, 9])][:2], [(True, 0), (True, 2)])
        # The delay-Doppler branch: slot 7 of eight periods, the next window eight periods later.
        long = Run(realizations=("a",), periods=17)
        windows = demo.declared_windows(long.opportunities, SCS, 10, [7], periods=8, hop=8)
        self.assertEqual([item["index"] for item in windows], [7, 15])
        self.assertEqual(windows[0]["opportunities"], [long.key("a", 3 * period) for period in range(8)])
        self.assertEqual([item["index"] for item in demo.declared_windows(long.opportunities, SCS, 10, [7], 8, 4)],
                         [7, 11, 15])
        # The absolute slot does not wrap with the frame: period 2 of a realization lies in frame 1.
        self.assertEqual((run.opportunities[6]["sfn"], run.opportunities[6]["slot"]), (1, 7))
        twice = run.opportunities[:1] + [dict(run.opportunities[0])] + run.opportunities[1:]
        with self.assertRaisesRegex(ScorecardError, "is offered slot 7 twice"):
            demo.declared_windows(twice, SCS, 10, [7, 8, 9])
        with self.assertRaisesRegex(ScorecardError, "the slots of a window lie inside its period"):
            demo.declared_windows(run.opportunities, SCS, 10, [7, 10])
        with self.assertRaisesRegex(ScorecardError, "names no realization"):
            demo.declared_windows([{"sfn": 0, "slot": 7}], SCS, 10, [7])

    def test_a_window_meets_its_deadline_at_the_boundary_and_misses_it_one_ns_later(self):
        run = Run(realizations=("a",), periods=2)
        # First contributing sample to decision: the two slots between the first and the last release, the first
        # slot from its first sample on, and the path behind the release of the last one.
        self.assertEqual((REMAINDER_FIRST, LATENCY), (425_781, 1_706_021))
        at = run.sensing(deadline_ns=LATENCY)
        self.assertEqual([(row["state"], row["latency_ns"]) for row in at["rows"]], [("timely", LATENCY)] * 2)
        past = run.sensing(changes={("a", 1): {"delay_ns": 1}}, deadline_ns=LATENCY)
        self.assertEqual([(row["state"], row["latency_ns"] - LATENCY) for row in past["rows"]], [("timely", 0), ("late", 1)])
        short = run.sensing(deadline_ns=LATENCY - 1)
        self.assertEqual([row["state"] for row in short["rows"]], ["late", "late"])
        card = demo.scorecard([run.rows(plan=levels(deadline_us=5000))])
        deadline = card["sensing"]["cusense_like"]["deadline"]
        self.assertEqual((deadline["ns"], deadline["inclusive"], deadline["from"], deadline["status"]),
                         (5_000_000, True, "the first contributing sample of the window", "proposed"))
        # A level that was calibrated says so wherever it is applied, and it is another set of levels.
        calibrated = demo.scorecard([run.rows(plan=levels(status="calibrated"))])
        self.assertEqual((calibrated["sensing"]["cusense_like"]["deadline"]["status"], calibrated["radio"]["allowance_status"],
                          calibrated["sensing"]["cusense_like"]["band"]["status"], card["radio"]["allowance_status"]),
                         ("calibrated", "calibrated", "calibrated", "proposed"))
        self.assertNotEqual(calibrated["levels_sha256"], card["levels_sha256"])

    def test_timely_presence_is_two_of_five_and_false_alerts_one_of_four_with_one_missing(self):
        # Realization a holds a target and b holds none. Five periods of a: two timely positives, one late positive,
        # one negative and one drop. Four periods of b are used: one positive, one missing, two negatives.
        run = Run(realizations=("a", "b"), periods=5)
        truth = run.truth()
        changes = {("a", 2): {"delay_ns": 6_000_000}, ("a", 3): {"logit": THRESHOLD - 1.0}, ("a", 4): {"status": "gap"},
                   ("b", 0): {"logit": THRESHOLD + 2.0}, ("b", 1): {"missing": True}}
        declared = [item for item in run.declared() if not (item["episode"] == run.episode("b") and item["index"] == 4)]
        lines = [line for line in run.decisions(changes)
                 if not (line["window"]["episode"] == run.episode("b") and line["window"]["period"] == 4)]
        sensing = demo.reduce_sensing("cusense_like", lines, declared, 5_000_000, "release_is_slot_end", SCS,
                                      run.radio()["jobs"], truth, 0.05)
        rows = demo.reduce_arm("r0", "concurrent", "live", levels(), run.radio(), None, [sensing], {"sharing": "mps"})
        card = demo.scorecard([rows])
        found = card["sensing"]["cusense_like"]
        present, absent = found["presence"]["windows"]["target_present"], found["presence"]["windows"]["target_absent"]
        self.assertEqual((present["timely_presence"]["numerator"], present["timely_presence"]["denominator"]), (2, 5))
        self.assertEqual(present["timely_presence"]["value"], 0.4)
        self.assertEqual({key: present[key] for key in ("eligible", "timely_positive", "late_positive", "timely_negative",
                                                        "late_negative", "dropped", "invalid", "missing")},
                         {"eligible": 5, "timely_positive": 2, "late_positive": 1, "timely_negative": 1,
                          "late_negative": 0, "dropped": 1, "invalid": 0, "missing": 0})
        self.assertEqual((absent["false_alert"]["numerator"], absent["false_alert"]["denominator"], absent["missing"]),
                         (1, 4, 1))
        self.assertEqual((absent["false_alert"]["value"], absent["positive"], absent["negative"]), (0.25, 1, 2))
        # Among the decisions that were observed it is 1 of 3, and one of four was not observed.
        self.assertEqual((absent["false_alert_among_observed"]["numerator"], absent["false_alert_among_observed"]["denominator"],
                          absent["not_observed"]["numerator"], absent["not_observed"]["denominator"]), (1, 3, 1, 4))
        self.assertEqual(found["windows"]["states"], {"timely": 6, "late": 1, "dropped": 1, "invalid": 0, "missing": 1})
        self.assertEqual((found["windows"]["eligible"], found["windows"]["scored"], found["windows"]["statuses"]),
                         (9, 7, {"gap": 1, "ok": 7}))
        self.assertEqual(card["reconciliation"]["problems"], [])
        # A late positive is no success, and it is a false alert where no target is: an alert that was published.
        late = {("a", 0): {"delay_ns": 9_000_000}, ("b", 0): {"logit": THRESHOLD + 2.0, "delay_ns": 9_000_000}}
        card = demo.scorecard([Run(realizations=("a", "b"), periods=1).rows(changes=late, truth=Run(
            realizations=("a", "b"), periods=1).truth())])
        sides = card["sensing"]["cusense_like"]["presence"]["windows"]
        self.assertEqual((sides["target_present"]["timely_presence"]["numerator"], sides["target_present"]["late_positive"],
                          sides["target_absent"]["false_alert"]["numerator"], sides["target_absent"]["late_positive"]),
                         (0, 1, 1, 1))

    def test_one_window_per_episode_is_selected_before_its_outcome_is_known(self):
        run = Run(realizations=("a", "b"), periods=3)
        # The last window of realization a was dropped: the episode is dropped, although two earlier windows scored.
        card = demo.scorecard([run.rows(changes={("a", 2): {"status": "stale_skipped"}}, truth=run.truth())])
        episodes = card["sensing"]["cusense_like"]["presence"]["episodes"]
        self.assertIn("its last declared window, whatever became of it", episodes["rule"])
        self.assertEqual((episodes["opportunity"], episodes["target_present"]["eligible"], episodes["target_present"]["dropped"],
                          episodes["target_present"]["timely_presence"]["numerator"],
                          episodes["target_absent"]["eligible"], episodes["target_absent"]["timely_negative"]),
                         ("episode", 1, 1, 0, 1, 1))
        windows = card["sensing"]["cusense_like"]["presence"]["windows"]
        self.assertEqual((windows["target_present"]["timely_positive"], windows["target_present"]["eligible"]), (2, 3))

    def test_a_duplicate_key_a_stranger_and_a_decision_without_a_time_fail(self):
        run = Run(realizations=("a",), periods=2)
        lines = run.decisions()
        with self.assertRaisesRegex(ScorecardError, "duplicate key: the window .*/1 has two terminal decisions"):
            run.sensing(decisions=lines + [copy.deepcopy(lines[-1])])
        with self.assertRaisesRegex(ScorecardError, "duplicate key: the window .*/0 is declared twice"):
            demo.reduce_sensing("cusense_like", lines, run.declared() + run.declared()[:1], 5_000_000,
                                "release_is_slot_end", SCS, run.radio()["jobs"])
        with self.assertRaisesRegex(ScorecardError, "has a decision and was not declared: 1 decision"):
            demo.reduce_sensing("cusense_like", lines, run.declared()[:1], 5_000_000, "release_is_slot_end", SCS,
                                run.radio()["jobs"])
        other = copy.deepcopy(lines)
        other[2]["contributing"][0]["opportunity"] = run.key("a", 5)
        with self.assertRaisesRegex(ScorecardError, "was scored from other observations than its declaration names"):
            run.sensing(decisions=other)
        offline = copy.deepcopy(lines)
        offline[2]["t_decision_ns"] = None
        with self.assertRaisesRegex(ScorecardError, "is scored and names no publication time: it is no live decision"):
            run.sensing(decisions=offline)
        unknown = copy.deepcopy(lines)
        unknown[2]["status"] = "abstained"
        with self.assertRaisesRegex(ScorecardError, "unknown status 'abstained'"):
            run.sensing(decisions=unknown)
        with self.assertRaisesRegex(ScorecardError, "belongs to a realization the truth table does not hold"):
            run.sensing(truth={})
        with self.assertRaisesRegex(ScorecardError, "needs the jobs of the receiver"):
            demo.reduce_sensing("cusense_like", lines, run.declared(), 5_000_000, "release_is_slot_end", SCS)
        with self.assertRaisesRegex(ScorecardError, "unknown branch"):
            demo.reduce_sensing("angle", lines, run.declared(), 5_000_000, "release_is_slot_end", SCS, run.radio()["jobs"])
        # A window that was scored although the release of one of its slots was skipped cannot be joined.
        skipped = Run(realizations=("a",), periods=1)
        jobs = skipped.radio()["jobs"]
        jobs[2]["state"] = "skipped"
        with self.assertRaisesRegex(ScorecardError, "is scored and names a release that did not run"):
            demo.reduce_sensing("cusense_like", skipped.decisions(), skipped.declared(), 5_000_000, "release_is_slot_end",
                                SCS, jobs)

    def test_every_declared_window_ends_in_exactly_one_state(self):
        run = Run(realizations=("a", "b"), periods=3)
        changes = {("a", 0): {"status": "gap"}, ("a", 1): {"status": "invalid"}, ("a", 2): {"missing": True},
                   ("b", 0): {"status": "stale"}, ("b", 1): {"status": "stale_skipped"}}
        sensing = run.sensing(changes)
        self.assertEqual([(row["state"], row["status"]) for row in sensing["rows"]],
                         [("dropped", "gap"), ("invalid", "invalid"), ("missing", None), ("dropped", "stale"),
                          ("dropped", "stale_skipped"), ("timely", "ok")])
        # A line that reports a window as filling ends no window, and neither does a refused record.
        self.assertEqual(sensing["lines"], {"lines": 15, "progress": 10, "unkeyed": 0, "stage_budget_late": 0})
        refused = run.decisions(changes) + [{"schema": "cusense-decision/v1", "status": "rejected", "window": None}]
        self.assertEqual(run.sensing(decisions=refused)["lines"]["unkeyed"], 1)
        card = demo.scorecard([run.rows(changes=changes)])
        found = card["sensing"]["cusense_like"]
        self.assertEqual(found["windows"]["states"], {"timely": 1, "late": 0, "dropped": 3, "invalid": 1, "missing": 1})
        self.assertEqual(found["windows"]["timely"]["denominator"], 6)
        # No truth was joined: no window has a label, and no presence count follows.
        self.assertEqual((found["labeled"], found["presence"]["windows"]["unlabeled"],
                          found["presence"]["windows"]["target_present"]["timely_presence"]["value"],
                          found["presence"]["windows"]["target_absent"]["false_alert"]["undefined"]),
                         (False, 6, None, "no eligible case: 0 eligible target-absent windows"))
        # An arm in which the sensor wrote nothing: every window is missing, no latency exists, and the share of
        # false alerts among scored windows is undefined, not zero.
        silent = demo.scorecard([run.rows(truth=run.truth(), decisions=[])])
        found = silent["sensing"]["cusense_like"]
        self.assertEqual((found["windows"]["states"]["missing"], found["windows"]["scored"],
                          found["latency"]["first_sample_to_decision"]["p50_us"],
                          found["latency"]["first_sample_to_decision"]["undefined"],
                          found["presence"]["windows"]["target_present"]["timely_presence"]["value"],
                          found["presence"]["windows"]["target_absent"]["false_alert_among_observed"]["value"],
                          found["presence"]["windows"]["target_absent"]["not_observed"]["numerator"]),
                         (6, 0, None, "no sample", 0.0, None, 3))

    def test_a_window_in_the_band_of_the_threshold_is_counted_as_published_with_its_bounds(self):
        run = Run(realizations=("a", "b"), periods=3)
        # The flip the Spark measured: one target-absent window 2.7e-03 above the threshold in one decode and
        # 9.2e-05 below it in another. Here: one positive and one negative of b inside the band, one of a.
        changes = {("b", 0): {"logit": THRESHOLD + 2.7e-3}, ("b", 1): {"logit": THRESHOLD - 9.2e-5},
                   ("a", 0): {"logit": THRESHOLD + 0.04}, ("a", 1): {"logit": THRESHOLD - 0.04}}
        card = demo.scorecard([run.rows(changes=changes, truth=run.truth())])
        found = card["sensing"]["cusense_like"]
        self.assertEqual((found["band"]["logit"], found["band"]["in_band"]), (0.05, 4))
        self.assertIn("counted by the decision that was published", found["band"]["rule"])
        band = found["presence"]["windows"]["band"]
        self.assertEqual(band["target_absent"], {"positive_in_band": 1, "negative_in_band": 1,
                                                 "positive": {"as_published": 1, "at_least": 0, "at_most": 2}})
        self.assertEqual(band["target_present"], {"timely_positive_in_band": 1, "timely_negative_in_band": 1,
                                                  "timely_positive": {"as_published": 2, "at_least": 1, "at_most": 3}})
        # Without a band no window is in it, and the bounds are the counts.
        wide = demo.scorecard([run.rows(changes=changes, truth=run.truth(), plan=levels(band=0.0))])
        self.assertEqual((wide["sensing"]["cusense_like"]["band"]["in_band"],
                          wide["sensing"]["cusense_like"]["presence"]["windows"]["band"]["target_absent"]["positive"]),
                         (0, {"as_published": 1, "at_least": 1, "at_most": 1}))

    def test_position_error_is_reported_raw_and_smoothed_with_its_eligible_count(self):
        run = Run(realizations=("a", "b"), periods=3)
        # The target of window p is at [1 + 3 p + 2, 2]. The raw estimate lies 3 m beside it, the mean of the
        # maps 2 m and the filter 1 m. The second window has no location, and the third was dropped.
        changes = {("a", 1): {"location": False}, ("a", 2): {"status": "gap"}}
        card = demo.scorecard([run.rows(changes=changes, truth=run.truth())])
        position = card["sensing"]["cusense_like"]["position"]
        self.assertEqual((position["unit"], position["raw"]["eligible"], position["without_a_location"]), ("m", 1, 2))
        self.assertEqual((position["raw"]["mean_m"], position["smoothed"]["mean_m"], position["kalman"]["mean_m"]),
                         (3.0, 2.0, 1.0))
        self.assertEqual((position["raw"]["median_m"], position["raw"]["p90_m"]), (3.0, 3.0))
        # The smoothing stage is optional, and so is the filter behind it: what a decision does not carry is
        # not an error of zero. Its eligible count says how many windows the figure rests on.
        partly = demo.scorecard([run.rows(changes={("a", 1): {"kalman": False}}, truth=run.truth())])
        position = partly["sensing"]["cusense_like"]["position"]
        self.assertEqual((position["raw"]["eligible"], position["smoothed"]["eligible"], position["kalman"]["eligible"]),
                         (3, 3, 2))
        # A target-absent window has a location and no position error, and without a window it is undefined.
        none = demo.scorecard([run.rows(changes={("a", period): {"status": "gap"} for period in range(3)},
                                        truth=run.truth())])
        self.assertEqual((none["sensing"]["cusense_like"]["position"]["raw"]["eligible"],
                          none["sensing"]["cusense_like"]["position"]["raw"]["mean_m"],
                          none["sensing"]["cusense_like"]["position"]["raw"]["undefined"]),
                         (0, None, "no target-present window with a location"))
        incomplete = run.truth()
        del incomplete[run.episode("a")]["positions"][run.key("a", 2)]
        with self.assertRaisesRegex(ScorecardError, "the truth table holds no position"):
            run.rows(truth=incomplete)


class ClockTests(unittest.TestCase):
    def test_a_sample_is_placed_on_the_host_clock_by_the_release_of_its_slot(self):
        slot = radio_clock.slot_start_tc(SCS, 7)
        release = 20_000_000_000
        # The first reference symbol starts 74.219 us into its slot and the last one ends 428.646 us into it.
        self.assertEqual((demo.tc_ns(FIRST_TC), demo.tc_ns(LAST_TC), demo.tc_ns(983040)), (74_219, 428_646, 500_000))
        self.assertEqual(demo.sample_ns("release_is_slot_end", SCS, release, 7, slot + FIRST_TC), release - 425_781)
        self.assertEqual(demo.sample_ns("release_is_slot_end", SCS, release, 7, slot + LAST_TC), release - 71_354)
        self.assertEqual(demo.sample_ns("release_is_slot_start", SCS, release, 7, slot + FIRST_TC), release + 74_219)
        self.assertEqual(demo.sample_ns("release_is_slot_end", SCS, release, 7, slot + 983040), release)
        with self.assertRaisesRegex(ScorecardError, "does not lie in slot 7"):
            demo.sample_ns("release_is_slot_end", SCS, release, 7, slot - 1)
        with self.assertRaisesRegex(ScorecardError, "places no sample by a release"):
            demo.sample_ns("ready_is_last_sample", SCS, release, 7, slot)
        self.assertEqual(set(demo.CLOCK_MAPS), {"release_is_slot_end", "release_is_slot_start", "ready_is_last_sample"})

    def test_the_parts_of_a_latency_add_up_to_it_and_never_hold_the_service_time(self):
        run = Run(realizations=("a",), periods=1)
        row = run.sensing()["rows"][0]
        parts = row["parts_ns"]
        self.assertEqual(list(parts), ["acquisition", "slot_remainder", "receiver", "publication", "ring", "hold",
                                       "ingest", "kernels", "engine", "collect"])
        # Three slots from the first reference symbol of the first to the last one of the third: 1,354.427 us.
        self.assertEqual(parts, {"acquisition": 1_354_427, "slot_remainder": 71_354, "receiver": START_AFTER_RELEASE + READY,
                                 "publication": PUBLISH, "ring": NOTIFY, "hold": SUBMIT, "ingest": INGEST,
                                 "kernels": KERNELS, "engine": ENGINE, "collect": COLLECT})
        self.assertEqual((sum(parts.values()), row["latency_ns"], row["acquisition_ns"] + row["post_window_ns"]),
                         (LATENCY, LATENCY, LATENCY))
        self.assertEqual((row["clock_residual_ns"], row["boundary_ns"]), (0, SUBMIT + INGEST + KERNELS + ENGINE + COLLECT))
        # The interval Sprint 4.1 reported needs no clock map: from the release of the first slot to the decision.
        self.assertEqual((row["release_to_decision_ns"], row["from_last_release_ns"]),
                         (2 * SLOT_NS + START_AFTER_RELEASE + AFTER_START, START_AFTER_RELEASE + AFTER_START))
        self.assertEqual(row["latency_ns"] - row["release_to_decision_ns"], REMAINDER_FIRST)
        # The PUSCH service time of the last slot, 180 us, overlaps those parts: it is no part and is never added.
        card = demo.scorecard([run.rows()])
        latency = card["sensing"]["cusense_like"]["latency"]
        self.assertNotIn("service", latency["parts"])
        self.assertIn("overlaps them and is not one of them", latency["parts_rule"])
        self.assertEqual((latency["first_sample_to_decision"]["p50_us"], latency["acquisition"]["p50_us"],
                          latency["largest_clock_residual_ns"]), (LATENCY / 1000.0, 1354.427, 0))
        self.assertAlmostEqual(sum(found["p50_us"] for found in latency["parts"].values()), LATENCY / 1000.0, places=6)
        # A reference sensor marks no stage of a device: its window and its model are the parts behind the ring.
        reference = run.sensing(runtime="reference")["rows"][0]
        self.assertEqual(list(reference["parts_ns"])[4:], ["front_end", "model"])
        self.assertEqual((sum(reference["parts_ns"].values()), reference["boundary_ns"]), (reference["latency_ns"], None))
        marks, total = demo.partition([("start", 10), ("a", 15), ("b", None), ("c", 40)], "a window", "a map")
        self.assertEqual((marks, total), ({"a": 5, "c": 25}, 30))
        with self.assertRaisesRegex(ScorecardError, "names fewer than two marks"):
            demo.partition([("start", 10), ("a", None)], "a window", "a map")

    def test_a_decision_before_its_last_sample_is_a_negative_latency(self):
        run = Run(realizations=("a",), periods=1)
        lines = run.decisions()
        early = copy.deepcopy(lines)
        early[2]["t_decision_ns"] = early[2]["marks"]["t_engine_ns"] - 1
        with self.assertRaisesRegex(ScorecardError, "negative latency: .* has the mark collect 1 ns before engine"):
            run.sensing(decisions=early)
        before = copy.deepcopy(lines)
        before[2]["t_ready_ns"] = run.release_of("a", 2)["t_release_ns"] - 1
        with self.assertRaisesRegex(ScorecardError, "negative latency: .* has the mark receiver 1 ns before "
                                                    "slot_remainder, under the clock map release_is_slot_end"):
            run.sensing(decisions=before)

    def test_the_map_sprint_4_1_named_puts_a_decision_before_its_last_sample(self):
        # The accepted run s41-spark-ecf8-20261123T222740Z: from the release of the first slot of a window to its
        # decision 1,335.4 us in the median, of which 1,000 us are the span of the three releases.
        run = Run(realizations=("a",), periods=1)
        measured = 1_335_400
        lines = run.decisions({("a", 0): {"delay_ns": measured - (2 * SLOT_NS + START_AFTER_RELEASE + AFTER_START)}})
        row = run.sensing(decisions=lines)["rows"][0]
        self.assertEqual(row["release_to_decision_ns"], measured)
        # The release of a slot is the end of that slot: 1,761.181 us from the first contributing sample, of
        # which 1,354.427 us are the acquisition and 406.754 us follow the last sample.
        self.assertEqual((row["latency_ns"], row["acquisition_ns"], row["post_window_ns"]), (1_761_181, 1_354_427, 406_754))
        # Read as the start of the slot, the last reference symbol of the window would end 428.646 us after the
        # release of the last slot, and the decision was published 335.4 us after it: 93 us before its last sample.
        with self.assertRaisesRegex(ScorecardError, "negative latency: .* under the clock map release_is_slot_start"):
            run.sensing(decisions=lines, clock_map="release_is_slot_start")
        last_sample = run.release_of("a", 2)["t_release_ns"] + demo.tc_ns(LAST_TC)
        self.assertEqual(last_sample - lines[2]["t_decision_ns"], 93_246)
        self.assertIn("not causal for a receiver that decodes a slot at its release",
                      demo.CLOCK_MAPS["release_is_slot_start"])

    def test_a_standalone_replay_is_labeled_and_never_pooled_with_a_live_acquisition(self):
        run = Run(realizations=("a",), periods=2)
        lines = run.decisions(standalone=True)
        sensing = demo.reduce_sensing("cusense_like", lines, run.declared(), 5_000_000, "ready_is_last_sample", SCS,
                                      None, run.truth(), 0.05)
        row = sensing["rows"][0]
        # No receiver: the last record was ready when its slot ended, and that instant stands for the last sample.
        self.assertEqual((row["acquisition_ns"], row["latency_ns"], row["release_to_decision_ns"], row["after_radio_ns"]),
                         (1_354_427, 1_354_427 + AFTER_START - READY, None, None))
        self.assertEqual(list(row["parts_ns"]), ["acquisition", "publication", "ring", "hold", "ingest", "kernels",
                                                 "engine", "collect"])
        account = {"feed": {"eligible": 6, "ended": {"published": 6, "dropped": 0},
                            "after_publication": {"released": 6, "pending": 0}}}
        alone = demo.reduce_arm("r0-ai_only", "ai_only", "standalone_replay", levels(), None, account, [sensing],
                                {"sharing": "mps"})
        card = demo.scorecard([alone])
        self.assertEqual((card["acquisition"], card["radio"], card["cold_start"], card["clock"]["map"],
                          card["sensing"]["cusense_like"]["clock_map"]),
                         ("standalone_replay", None, None, "ready_is_last_sample", "ready_is_last_sample"))
        self.assertEqual((card["counts"]["observations.feed.published"], card["counts"]["sensing.cusense_like.windows.timely"]),
                         (6, 2))
        with self.assertRaisesRegex(ScorecardError, "are not runs of one arm and one acquisition"):
            demo.scorecard([run.rows(truth=run.truth()), alone])
        # A replay that was reduced with the map of a live run, and a live run without a receiver, are refused.
        with self.assertRaisesRegex(ScorecardError, "was not reduced once, with the deadline, the clock map and the band"):
            demo.reduce_arm("x", "ai_only", "standalone_replay", levels(), None, account, [run.sensing()], {})
        with self.assertRaisesRegex(ScorecardError, "is a live acquisition without a receiver"):
            demo.reduce_arm("x", "concurrent", "live", levels(), None, None, [sensing], {})


class ArmTests(unittest.TestCase):
    def test_a_job_is_graded_against_the_allowance_its_run_was_configured_with(self):
        run = Run(realizations=("a",), periods=1, allowance_us=400)
        with self.assertRaisesRegex(ScorecardError, "configured with an allowance of 400 us, and the levels name 500 us"):
            demo.reduce_arm("r0", "dsp_only", "none", levels(), run.radio())
        with self.assertRaisesRegex(ScorecardError, "names the acquisition none and 1 branches"):
            demo.reduce_arm("r0", "dsp_only", "none", levels(), Run(realizations=("a",), periods=1).radio(), None,
                            [Run(realizations=("a",), periods=1).sensing()])
        with self.assertRaisesRegex(ScorecardError, "unknown arm"):
            demo.reduce_arm("r0", "tap_only", "none", levels())
        late = Run(realizations=("a",), periods=1)
        with self.assertRaisesRegex(ScorecardError, "was not reduced once, with the deadline"):
            demo.reduce_arm("r0", "concurrent", "live", levels(), late.radio(), None, [late.sensing(deadline_ns=4_000_000)])
        with self.assertRaisesRegex(ScorecardError, "the account of the stream o3 is incomplete"):
            demo.reduce_arm("r0", "capture_only", "none", levels(), late.radio(), {"o3": {"eligible": 3}})

    def test_runs_are_pooled_only_under_one_schedule_one_lead_in_and_one_set_of_conditions(self):
        def rows(label, **options):
            return Run(realizations=("a",), periods=2, lead=options.pop("lead", 3)).rows(label, **options)

        card = demo.scorecard([rows("r0"), rows("r1"), rows("r2")])
        self.assertEqual((card["pooled"], card["runs"], card["radio"]["jobs"]["offered"],
                          card["sensing"]["cusense_like"]["windows"]["eligible"], card["counts"]["observations.o3.published"]),
                         (3, ["r0", "r1", "r2"], 18, 6, 18))
        for other, message in (
                (rows("r0"), "a run is listed twice"),
                (rows("r1", arm="capture_only"), "are not runs of one arm and one acquisition"),
                (rows("r1", lead=0), "a run without a lead-in is a cold run and is never pooled with a warm one"),
                (rows("r1", lead=2), "nor are two runs of different lead-ins"),
                (rows("r1", plan=levels(deadline_us=4000)), "were not reduced with the same service levels"),
                (rows("r1", identity={"sharing": "time_slicing", "fault": None}), "differ in sharing"),
                (rows("r1", identity={"sharing": "mps", "fault": "consumer_exit"}), "differ in fault"),
                (Run(realizations=("a",), periods=3, lead=3).rows("r1"), "were not offered the same schedule")):
            with self.assertRaisesRegex(ScorecardError, "the runs are not pooled: .*" + message):
                demo.scorecard([rows("r0"), other])
        with self.assertRaisesRegex(ScorecardError, "reduced from at least one run"):
            demo.scorecard([])

    def test_every_declared_opportunity_reconciles_once_and_the_card_names_its_units_and_clocks(self):
        run = Run(realizations=("a", "b"), periods=2, lead=3)
        card = demo.scorecard([run.rows(truth=run.truth())])
        self.assertEqual((card["schema"], card["graded"], card["levels"]["status"], card["clock"]["map"]),
                         ("demo-scorecard-arm/v1", False, "proposed", "release_is_slot_end"))
        self.assertEqual(set(card["units"]), {"marks", "intervals", "radio_time", "position", "goodput", "score"})
        self.assertIn("monotonic clock", card["clock"]["host"])
        self.assertIn("T_c from slot 0", card["clock"]["radio"])
        found = card["reconciliation"]
        self.assertEqual(found["problems"], [])
        names = [item["identity"] for item in found["identities"]]
        for needed in ("offered releases = on time + late + skipped",
                       "offered jobs = within allowance + overrun + skipped + unfinished",
                       "cuda: scheduled transport blocks = offered releases",
                       "cuda: CRC passes = decoded + payload mismatches",
                       "o3: eligible observations = the sum of where they ended",
                       "o3: published observations = released + reclaimed + pending",
                       "cusense_like: eligible windows = timely + late + dropped + invalid + missing",
                       "cusense_like: eligible windows = target-present + target-absent",
                       "cusense_like: eligible target_present windows = the sum of their seven outcomes"):
            self.assertIn(needed, names)
        self.assertTrue(all(item["holds"] for item in found["identities"]))
        # An account that does not add up is named, and the card is still written.
        broken = run.rows(truth=run.truth())
        broken["observations"]["o3"]["ended"]["dropped"] = 1
        self.assertEqual(demo.scorecard([broken])["reconciliation"]["problems"],
                         ["o3: eligible observations = the sum of where they ended"])
        # Every count has one dotted name, and every one of them is an integer.
        counts = card["counts"]
        self.assertTrue(all(type(value) is int for value in counts.values()))
        self.assertEqual((counts["radio.releases.offered"], counts["radio.jobs.within_allowance"],
                          counts["radio.tb.cuda.decoded"], counts["radio.tb.cuda.bytes_checked"],
                          counts["observations.o3.eligible"], counts["sensing.cusense_like.windows.eligible"],
                          counts["sensing.cusense_like.windows.timely"], counts["sensing.cusense_like.lines"],
                          counts["sensing.cusense_like.windows.target_present.timely_positive"],
                          counts["sensing.cusense_like.episodes.target_absent.eligible"],
                          counts["sensing.cusense_like.position.eligible"]),
                         (12, 12, 12, 12 * 1217, 12, 4, 4, 12, 2, 1, 2))
        self.assertEqual(demo.compare_counts(counts, dict(counts)), [])
        other = dict(counts, **{"radio.tb.cuda.decoded": 11})
        del other["radio.releases.offered"]
        self.assertEqual(demo.compare_counts(counts, other, ["radio.releases.offered"]),
                         ["radio.tb.cuda.decoded: 12 against 11", "radio.releases.offered: not reduced by both"])

    def test_the_tap_off_and_the_tap_on_decode_the_same_bytes_under_every_key(self):
        off = Run(realizations=("a",), periods=2).rows("r0-dsp_only", arm="dsp_only")
        on = Run(realizations=("a",), periods=2).rows("r0-capture_only", arm="capture_only")
        found = demo.pair_blocks(off, on)
        self.assertEqual((found["joined"], found["both_decoded"], found["equal_bytes"], found["decoded_in_one"],
                          found["problems"]), (6, 6, 6, 0, []))
        other = copy.deepcopy(on)
        other["radio"]["blocks"][2]["decoded_sha256"] = "f" * 64
        self.assertEqual(demo.pair_blocks(off, other)["problems"], ["rz-a.0002/cuda: the two runs decoded different bytes"])
        offered = copy.deepcopy(on)
        offered["radio"]["blocks"][1]["original_sha256"] = "e" * 64
        self.assertEqual(demo.pair_blocks(off, offered)["problems"], ["rz-a.0001/cuda: the two runs were not offered the "
                                                                      "same block"])
        fewer = copy.deepcopy(on)
        fewer["radio"]["blocks"].pop()
        found = demo.pair_blocks(off, fewer)
        self.assertEqual((found["joined"], found["only_first"], found["problems"]),
                         (5, 1, ["1 block(s) are offered in one run only"]))
        failed = copy.deepcopy(on)
        failed["radio"]["blocks"][0]["evaluated"] = "crc_fail"
        self.assertEqual((demo.pair_blocks(off, failed)["decoded_in_one"], demo.pair_blocks(off, failed)["problems"]), (1, []))


class RecountTests(unittest.TestCase):
    """The second reduction, from files that this test writes in the formats the tools write."""

    def write(self, where, run, changes=None, truth=True):
        native = where / "native"
        for folder in ("pacing", "radio", "ring", "estimate"):
            (native / folder).mkdir(parents=True)
        (native / "native.json").write_text(json.dumps({"pacing": run.pacing}))
        dump = lambda path, lines: path.write_text("".join(json.dumps(line) + "\n" for line in lines))  # noqa: E731
        dump(native / "pacing/releases.jsonl", run.releases)
        if run.lead_in:
            dump(native / "pacing/lead_in.jsonl", run.lead_in)
        dump(native / "radio/radio.jsonl", run.records)
        for record in run.records:
            if record["decoded_file"] is not None:
                (native / "radio" / record["decoded_file"]).write_bytes(BLOCK)
        count = len(run.releases)
        dump(native / "estimate/captures.jsonl", [{"outcome": "published"}] * (count - 1) + [{"outcome": "dropped"}])
        (native / "estimate/ring.json").write_text(json.dumps({"counts": {"released": count - 2, "reclaimed": 0, "pending": 1}}))
        (where / "tb.bin").write_bytes(BLOCK)
        (where / "replay-plan.json").write_text(json.dumps({"grants": [{"grant_id": "g", "tb": {"path": str(where / "tb.bin")}}]}))
        (where / "channel-plan.json").write_text(json.dumps({"opportunities": run.opportunities}))
        lines = run.decisions(changes)
        dump(where / "decisions.jsonl", lines)
        table = run.truth()
        (where / "truth.json").write_text(json.dumps(table))
        request = {"schema": "demo-recount-request/v1", "label": "r0", "native": str(native),
                   "replay_plan": str(where / "replay-plan.json"), "channel_plan": str(where / "channel-plan.json"),
                   "feed_log": None, "truth": str(where / "truth.json") if truth else None,
                   "branches": [{"branch": "cusense_like", "decisions": str(where / "decisions.jsonl"), "scs_khz": SCS,
                                 "period_slots": 10, "slots_in_period": [7, 8, 9], "periods": 1, "hop": 1,
                                 "deadline_us": 5000, "clock_map": "release_is_slot_end", "band_logit": 0.05}]}
        accounts = {"o3": {"eligible": count, "ended": {"published": count - 1, "captured": 0, "dropped": 1, "absent": 0,
                                                        "refused": 0, "failed": 0},
                           "after_publication": {"released": count - 2, "reclaimed": 0, "pending": 1}}}
        sensing = demo.reduce_sensing("cusense_like", lines, run.declared(), 5_000_000, "release_is_slot_end", SCS,
                                      run.radio()["jobs"], table if truth else None, 0.05)
        rows = demo.reduce_arm("r0", "concurrent", "live", levels(), run.radio(), accounts, [sensing], {})
        return request, demo.scorecard([rows])

    def scenario(self):
        run = Run(realizations=("a", "b"), periods=4, lead=3)
        # One skipped release, one overrun, one late window, one gap, one missing, one window in the band.
        line = run.releases[5]
        line.update(outcome="skipped", t_ready_ns=None, t_start_ns=None, t_done_ns=None, fill_us=None)
        line["decodes"][0].update(outcome="not_dispatched", skip="missed_release", t_start_ns=None, t_callback_ns=None,
                                  service_us=None)
        run.records[5].update(outcome="not_dispatched", crc_ok=False, payload_match=False, decoded_sha256=None,
                              decoded_file=None, path=None)
        run.records[5]["timing"]["service_us"] = None
        run.checked[run.records[5]["key"]].update(decoded_sha256=None, equal=None)
        run.releases[7]["t_done_ns"] = run.releases[7]["t_release_ns"] + 500_001
        changes = {("a", 1): {"status": "gap"}, ("a", 2): {"delay_ns": 6_000_000}, ("a", 3): {"logit": THRESHOLD + 0.01},
                   ("b", 0): {"logit": THRESHOLD + 1.0}, ("b", 2): {"missing": True}}
        return run, changes

    def test_the_second_reduction_agrees_with_the_scorecard_on_every_integer_count(self):
        run, changes = self.scenario()
        with tempfile.TemporaryDirectory() as scratch:
            request, card = self.write(Path(scratch), run, changes)
            found = recount.recount(request)
            self.assertEqual((found["schema"], found["label"]), ("demo-recount/v1", "r0"))
            counts = found["counts"]
            self.assertEqual(demo.compare_counts(card["counts"], counts, sorted(set(card["counts"]) | set(counts))), [])
            self.assertEqual(set(card["counts"]), set(counts))
            # The known answers of the scenario, from the second reduction alone.
            self.assertEqual({name: counts[name] for name in (
                "radio.releases.offered", "radio.releases.skipped", "radio.jobs.within_allowance", "radio.jobs.overrun",
                "radio.jobs.skipped", "radio.tb.cuda.decoded", "radio.tb.cuda.not_dispatched", "radio.tb.cuda.bytes_checked",
                "radio.lead_in.decodes", "observations.o3.published", "observations.o3.dropped", "observations.o3.pending",
                "sensing.cusense_like.windows.eligible", "sensing.cusense_like.windows.timely",
                "sensing.cusense_like.windows.late", "sensing.cusense_like.windows.dropped",
                "sensing.cusense_like.windows.missing", "sensing.cusense_like.windows.in_band",
                "sensing.cusense_like.windows.target_present.timely_positive",
                "sensing.cusense_like.windows.target_absent.positive",
                "sensing.cusense_like.episodes.target_present.timely_positive")},
                {"radio.releases.offered": 24, "radio.releases.skipped": 1, "radio.jobs.within_allowance": 22,
                 "radio.jobs.overrun": 1, "radio.jobs.skipped": 1, "radio.tb.cuda.decoded": 23,
                 "radio.tb.cuda.not_dispatched": 1, "radio.tb.cuda.bytes_checked": 23 * 1217, "radio.lead_in.decodes": 3,
                 "observations.o3.published": 23, "observations.o3.dropped": 1, "observations.o3.pending": 1,
                 "sensing.cusense_like.windows.eligible": 8, "sensing.cusense_like.windows.timely": 5,
                 "sensing.cusense_like.windows.late": 1, "sensing.cusense_like.windows.dropped": 1,
                 "sensing.cusense_like.windows.missing": 1, "sensing.cusense_like.windows.in_band": 1,
                 "sensing.cusense_like.windows.target_present.timely_positive": 2,
                 "sensing.cusense_like.windows.target_absent.positive": 1,
                 "sensing.cusense_like.episodes.target_present.timely_positive": 1})
            # It is a command of its own, and an interpreter that knows nothing of this package runs it.
            (Path(scratch) / "request.json").write_text(json.dumps(request))
            done = subprocess.run([sys.executable, "-I", str(ROOT / "src/ocudu_cuda_isac/evaluation/recount.py"),
                                   "--request", str(Path(scratch) / "request.json")], capture_output=True, text=True,
                                  timeout=120)
            self.assertEqual((done.returncode, json.loads(done.stdout)["counts"]), (0, counts), done.stderr)
            # A file that changes after the scorecard was reduced is found by the second reduction: one decoded
            # block with another byte is one correctness failure more, under its name.
            path = Path(scratch) / "native/radio/0002.cuda.bin"
            path.write_bytes(b"\xff" + BLOCK[1:])
            differences = demo.compare_counts(card["counts"], recount.recount(request)["counts"])
            self.assertEqual(differences, [
                "radio.tb.cuda.bytes_matched: 27991 against 26774", "radio.tb.cuda.correct_bits: 223928 against 214192",
                "radio.tb.cuda.correctness_failures: 0 against 1", "radio.tb.cuda.decoded: 23 against 22",
                "radio.tb.cuda.payload_mismatch: 0 against 1", "radio.tb.cuda.unique_payloads: 23 against 22"])
            path.write_bytes(BLOCK)
            # Without a truth file no window has a label, in both reductions.
            request["truth"] = None
            unlabeled = recount.recount(request)["counts"]
            self.assertEqual((unlabeled["sensing.cusense_like.windows.target_present.eligible"],
                              unlabeled["sensing.cusense_like.windows.eligible"],
                              unlabeled["sensing.cusense_like.position.eligible"]), (0, 8, 0))

    def test_the_feed_of_a_standalone_replay_is_counted_with_what_it_reclaimed(self):
        # What sense_feed prints at its end, behind a line of its launcher: 24 offered, one dropped, and of the 23
        # published ones 21 released by the sensor, one reclaimed with the closed epoch and one pending.
        report = {"schema": "sense-feed/v1", "offered": 24, "admitted": 23, "published": 23, "dropped": 1, "released": 21,
                  "reclaimed": 1, "pending": 1, "pending_at_cutoff": 1, "faults": 0}
        with tempfile.TemporaryDirectory() as scratch:
            log = Path(scratch) / "producer.log"
            log.write_text("sense_feed: attached\n" + json.dumps(report) + "\n")
            found = dict(recount.count_feed(log))
            self.assertEqual(found, {"observations.feed.eligible": 24, "observations.feed.published": 23,
                                     "observations.feed.dropped": 1, "observations.feed.released": 21,
                                     "observations.feed.reclaimed": 1, "observations.feed.pending": 1})
            run = Run(realizations=("a",), periods=2)
            sensing = demo.reduce_sensing("cusense_like", run.decisions(standalone=True), run.declared(), 5_000_000,
                                          "ready_is_last_sample", SCS, None, None, 0.05)
            account = {"feed": {"eligible": report["offered"],
                                "ended": {"published": report["published"], "dropped": report["dropped"]},
                                "after_publication": {"released": report["released"], "reclaimed": report["reclaimed"],
                                                      "pending": report["pending_at_cutoff"]}}}
            card = demo.scorecard([demo.reduce_arm("r0-ai_only", "ai_only", "standalone_replay", levels(), None, account,
                                                   [sensing], {})])
            self.assertEqual({name: count for name, count in card["counts"].items() if name.startswith("observations.")},
                             found)
            self.assertEqual((card["observations"]["feed"]["balanced"], card["reconciliation"]["problems"]), (True, []))
            # A report of a tool that names no reclaimed record counts none, and a log without a report is refused.
            del report["reclaimed"]
            log.write_text(json.dumps(report) + "\n")
            self.assertEqual(recount.count_feed(log)["observations.feed.reclaimed"], 0)
            log.write_text("sense_feed: no consumer attached within 30000 ms\n")
            with self.assertRaisesRegex(recount.RecountError, "ends with no report of sense_feed"):
                recount.count_feed(log)

    def test_the_second_reduction_refuses_what_it_cannot_count(self):
        run, changes = self.scenario()
        with tempfile.TemporaryDirectory() as scratch:
            where = Path(scratch)
            request, _ = self.write(where, run, changes)
            for change, message in (
                    (lambda r: r.update(schema="request/v0"), "a request is a demo-recount-request/v1 object"),
                    (lambda r: r.update(native=str(where / "nowhere")), "nowhere"),
                    (lambda r: r["branches"][0].update(clock_map="slot"), "places no sample by a release")):
                broken = copy.deepcopy(request)
                change(broken)
                with self.assertRaisesRegex(recount.RecountError, message):
                    recount.recount(broken)
            lines = [json.loads(text) for text in (where / "decisions.jsonl").read_text().splitlines()]
            (where / "decisions.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines + [lines[2]]))
            with self.assertRaisesRegex(recount.RecountError, "has two terminal decisions"):
                recount.recount(request)
            done = subprocess.run([sys.executable, "-I", str(ROOT / "src/ocudu_cuda_isac/evaluation/recount.py"),
                                   "--request", str(where / "missing.json")], capture_output=True, text=True, timeout=120)
            self.assertEqual(done.returncode, 2)
            self.assertIn("recount:", done.stderr)

    def test_both_reductions_place_a_sample_and_a_slot_alike_by_two_routes(self):
        for scs in (15, 30, 60, 120):
            for slot in (0, 1, 2, 3, 7, 8, 9, 17, 39, 40, 20479, 20480, 40961):
                self.assertEqual(recount.slot_begin_tc(scs, slot), radio_clock.slot_start_tc(scs, slot), (scs, slot))
        for span in list(range(0, 4000, 7)) + [983040, 837120, 140288, 1966080000 - 1]:
            self.assertEqual(recount.to_ns(span), demo.tc_ns(span), span)
        self.assertEqual((recount.key_of("rz-a.0000"), recount.TC_PER_SECOND),
                         (radio_clock.opaque_key("rz-a.0000"), radio_clock.TC_PER_SECOND))
        for clock_map in ("release_is_slot_end", "release_is_slot_start"):
            for at in (FIRST_TC, LAST_TC, 0, 983040):
                self.assertEqual(recount.place(clock_map, SCS, 10 ** 10, 9, radio_clock.slot_start_tc(SCS, 9) + at),
                                 demo.sample_ns(clock_map, SCS, 10 ** 10, 9, radio_clock.slot_start_tc(SCS, 9) + at))


class TreeTests(unittest.TestCase):
    FILES = ("src/ocudu_cuda_isac/evaluation/__init__.py", "src/ocudu_cuda_isac/evaluation/demo.py",
             "src/ocudu_cuda_isac/evaluation/recount.py", "tests/unit/test_demo_scorecard.py",
             "tests/unit/demo_scorecard_double.py", "tests/unit/test_demo_scorecard_driver.py",
             "tests/integration/demo_scorecard.py", "tests/test_accept_s4_2.py", "scripts/accept_s4_2.sh",
             "configs/integration/demo_scorecard.json", "docs/interfaces/DEMO_SCORECARD.md",
             "docs/interfaces/MPS_PACING.md", "Makefile")

    def test_files_are_ascii_and_do_not_name_the_project(self):
        # The working name lives on line 1 of the top-level README and nowhere else.
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for relative in self.FILES:
            data = (ROOT / relative).read_bytes()
            self.assertTrue(data.isascii(), relative)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), relative)
        # The gate of an earlier sprint keeps its bytes: this sprint adds a gate and changes none.
        self.assertIn("accept-s4.2:\n\tbash scripts/accept_s4_2.sh $(if $(S41_RUN),--s41-run $(S41_RUN))\n",
                      (ROOT / "Makefile").read_text(encoding="ascii"))

    def imports(self, path):
        found = []
        for node in ast.walk(ast.parse(path.read_text(encoding="ascii"))):
            if isinstance(node, ast.Import):
                found += [(0, alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                found.append((node.level, node.module or ""))
        return found

    def test_the_two_reductions_share_no_code(self):
        folder = ROOT / "src/ocudu_cuda_isac/evaluation"
        # The second reduction imports the standard library and nothing of this package.
        for level, name in self.imports(folder / "recount.py"):
            self.assertEqual(level, 0, name)
            self.assertIn(name.split(".")[0], sys.stdlib_module_names, name)
        # The scorecard imports the reference of the radio clock, which is standard library only, and nothing else
        # of the package: no reader, no episode module and not the second reduction.
        relative = [(level, name) for level, name in self.imports(folder / "demo.py") if level]
        self.assertEqual(relative, [(2, "sensing")])
        for level, name in self.imports(folder / "demo.py"):
            if not level:
                self.assertIn(name.split(".")[0], sys.stdlib_module_names, name)
        text = (folder / "demo.py").read_text(encoding="ascii")
        self.assertNotIn("recount.", text.split('"""', 2)[2])
        self.assertEqual((demo.QUANTILES, demo.WINDOW_STATES, demo.JOB_STATES),
                         ({"p50": 500, "p95": 950, "p99": 990, "p999": 999},
                          ("timely", "late", "dropped", "invalid", "missing"),
                          ("within_allowance", "overrun", "skipped", "unfinished")))
        self.assertEqual(set(recount.TERMINAL), {demo.SCORED} | set(demo.GIVEN_UP))
        self.assertEqual(recount.BLOCK_OUTCOMES, demo.OUTCOMES)

    def test_the_gate_takes_its_proposals_from_the_profile_and_names_what_it_reads(self):
        config = json.loads((ROOT / "configs/integration/demo_scorecard.json").read_text(encoding="ascii"))
        profile = json.loads((ROOT / "experiments/demo/profile.json").read_text(encoding="ascii"))
        plan = config["service_levels"]
        self.assertIs(demo.check_levels(plan), plan)
        self.assertEqual((config["schema"], config["selector"], plan["status"], plan["clock_map"]),
                         ("integration-config/demo_scorecard/v1", "demo_scorecard", "proposed", "release_is_slot_end"))
        # The deadlines are the starting proposals of the profile, from the first contributing sample, and the
        # allowance is the one the plans of Sprint 4.1 were paced with. Sprint 4.6 replaces all three.
        branches = profile["sensing"]["branches"]
        for branch, name in (("cusense_like", "cusense_like"), ("delay_doppler", "delay_doppler")):
            proposal = branches[name]["deadline_from_first_contributing_sample_ms"]
            self.assertEqual((proposal["status"], 1000 * proposal["value"]), ("proposed", plan["sensing"][branch]["deadline_us"]))
        paced = json.loads((ROOT / "configs/integration/mps_pacing.json").read_text(encoding="ascii"))
        self.assertEqual((plan["radio"]["allowance_us"], paced["pacing"]["status"]), (paced["pacing"]["allowance_us"], "proposed"))
        # The band is the tolerance that Sprint 4.1 declared for two decodes of one grid.
        self.assertEqual(plan["threshold_band"], {"logit": paced["expect"]["logit_tolerance"], "rule": "as_published"})
        self.assertEqual(config["arms"], {"graded": ["dsp_only", "capture_only", "ai_only", "concurrent"],
                                          "faults": ["consumer_exit", "consumer_restart"]})
        driver = (ROOT / "tests/integration/demo_scorecard.py").read_text(encoding="ascii")
        for needed in ("mp.open_output(where / \"native\")", "\"-I\", str(RECOUNT)", "demo.pair_blocks(",
                       "mp.decision_agreement(", "demo.cold_start(", "no held-out entry is read while the levels are "
                       "proposed", "RECORD_FILE = demo.RECORD_FILE"):
            self.assertIn(needed, driver)
        # The driver starts no receiver, no sensor and no launcher: it reads what Sprint 4.1 wrote.
        for refused in ("run_m1", "native_adapter", "native_core", "CUDA_MPS", "Popen"):
            self.assertNotIn(refused, driver)
        self.assertEqual(demo.RECORD_FILE, "demo_scorecard.json")


if __name__ == "__main__":
    unittest.main()
