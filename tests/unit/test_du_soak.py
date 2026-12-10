#!/usr/bin/env python3
"""Unit gate of workshop step I-04 (selector du_soak): the sensor beside the scheduled gNB.

The cases of the card, each where its code is:

  * with two observer credits and no release, three grants: the first two publish, the third drops
    observer work, and all three radio jobs dispatch; a completion of an old epoch never releases
    a slot of the new one; a record of blocks 10 to 41 lands at subcarrier 120 of the frame: these
    are cases of the native unit target, which this gate builds on its own with a C++17 compiler
    and no OCUDU source, no OCUDU build and no CUDA, and runs;
  * a window of which one slot was not captured, or whose slot the scheduler gave to a grant
    outside the set, is ineligible and counted;
  * a decision with the label load_only that reaches a detection count is refused.

Beside them: the observer plan the Python side writes against the fields the native reader
requires, the reconciliation of a launch counted again without the native core, the places where
the receiver's side of Sprint 5.1 hands over, the rules of an arm, and the build lists.

    python tests/unit/test_du_soak.py -v
"""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import du_sensing as ds  # noqa: E402
from ocudu_cuda_isac.episodes.du_sensing import DuSensingError  # noqa: E402
import run_du  # noqa: E402

ADAPTER = ROOT / "native/ocudu_adapter"
DU = ADAPTER / "du"
SOAK = DU / "soak"
POOL_CASES = ("two_credits", "old_epoch", "block_offset", "back_to_back", "reconcile", "no_allocation", "threads",
              "refusals")
RING = {"credits": 8, "attach_ms": 120000, "drain_ms": 5000, "timeout_us": 2000, "expire_slots": 64, "service_us": 5000}
NEW_FILES = ("native/ocudu_adapter/du/soak/CMakeLists.txt", "native/ocudu_adapter/du/soak/obs_pool.h",
             "native/ocudu_adapter/du/soak/obs_pool.cpp", "native/ocudu_adapter/du/soak/observer_plan.h",
             "native/ocudu_adapter/du/soak/ring_handoff.h", "native/ocudu_adapter/du/soak/ring_handoff.cpp",
             "native/ocudu_adapter/du/soak/tests/obs_pool_test.cpp", "native/ocudu_adapter/du/phy_handoff.cpp",
             "native/ocudu_adapter/du/CMakeLists.txt", "src/ocudu_cuda_isac/episodes/du_sensing.py", "scripts/run_du.py",
             "tests/integration/du_soak.py", "configs/integration/du_soak.json", "experiments/infocom_ws/gates/i04.json",
             "tests/unit/test_du_soak.py", "tests/unit/test_du_soak_driver.py", "docs/interfaces/DU_SENSING.md")


# ---------------------------------------------------------------- a launch in records
def grant(sequence, absolute_slot, admission="admitted", reason="", prb_start=10, prb_count=32):
    return {"key": f"du.1.{absolute_slot}.0.4660", "sequence": sequence, "absolute_slot": absolute_slot,
            "sfn": absolute_slot // 20, "slot": absolute_slot % 20, "admission": admission, "reason": reason,
            "bwp": {"start_rb": 0, "size_rb": 51}, "allocation": {"prb_start": prb_start, "prb_count": prb_count},
            "member_id": "wide" if admission == "admitted" else None, "admitted_ordinal": sequence}


def result(line, stage="dispatched", outcome="decoded"):
    took = 250000
    return {"key": line["key"], "sequence": line["sequence"], "outcome": outcome, "reason": "", "stage": stage,
            "completed": stage == "dispatched", "t_deliver_ns": 1000 + 10 * line["sequence"], "t_dispatch_ns": 2000,
            "t_complete_ns": 1000 + 10 * line["sequence"] + took}


def observed(line, ring_sequence, outcome="published", reason="", epoch=1):
    base = 1000000 * (line["sequence"] + 1)
    published = outcome == "published"
    return {"schema": ds.OBSERVATION_SCHEMA, "key": line["key"], "sequence": line["sequence"],
            "absolute_slot": line["absolute_slot"], "member": 0, "outcome": outcome, "reason": reason,
            "credited": outcome != "dropped", "seen": published, "resident": published, "credit": 0, "generation": 0,
            "ordinal": line["sequence"], "open": 1 if outcome != "dropped" else 0, "held": 0,
            "ring_epoch": epoch if published else 0, "ring_sequence": ring_sequence if published else 0, "depth": 0,
            "bytes": 12968 if published else 0, "first_subcarrier": 12 * line["allocation"]["prb_start"],
            "subcarrier_count": 12 * line["allocation"]["prb_count"], "valid": 3072 if published else 0, "holes": 0,
            "polls": 1, "grid_generation": 1, "t_admit_ns": base, "t_tap_ns": base + 100, "t_submit_ns": base + 110,
            "t_resolve_ns": base + 300, "t_complete_ns": base + 301, "t_publish_ns": base + 320, "t_done_ns": base + 321}


def launch_records():
    """Four periods of the window slots 7, 8 and 9, with one slot outside the set and one not captured.

    Period 0 is complete. In period 1 the scheduler gave slot 8 to a grant with UCI. In period 2
    the estimate of slot 9 found no credit. Period 3 is complete. The slot 19 of the first frame
    lies beside the PRACH and is no member, as on the DU.
    """
    grants, radio, lines = [], [], []
    plan = [(7, "admitted", ""), (8, "admitted", ""), (9, "admitted", ""),
            (17, "admitted", ""), (18, "no_stimulus", "uci"), (19, "admitted", ""),
            (27, "admitted", ""), (28, "admitted", ""), (29, "admitted", ""),
            (37, "admitted", ""), (38, "admitted", ""), (39, "admitted", "")]
    sequence = 0
    for slot, admission, reason in plan:
        line = grant(len(grants), slot, admission, reason)
        grants.append(line)
        radio.append(result(line, "dispatched" if admission == "admitted" else "offered",
                            "decoded" if admission == "admitted" else "no_stimulus"))
        if admission == "admitted":
            if slot == 29:
                lines.append(observed(line, 0, "dropped", "no_credit"))
            else:
                lines.append(observed(line, sequence))
                sequence += 1
    published = sum(line["outcome"] == "published" for line in lines)
    report = {"schema": ds.OBSERVER_RUN_SCHEMA, "label": "load_only", "evidence": "timed", "digest": "none", "credits": 8,
              "pool": {"offered": len(lines), "taken": published, "returned": published, "open": 0, "published": published,
                       "dropped": 1, "absent": 0, "refused": 0, "failed": 0, "abandoned": 0, "pending": 0, "probes": 10,
                       "estimates": 12, "unexpected": 2, "after_close": 0, "stale_completions": 0, "late_copies": 0,
                       "epochs": 0, "high_water": 1, "held_high_water": 1},
              "ring": {"admitted": published + 10, "published": published, "dropped": 1, "cancelled": 10, "reclaimed": 0,
                       "released": published, "pending": 0, "faults": 0, "epochs": 1, "window_calls": 0, "wakes": 0,
                       "max_depth": 1}}
    return grants, radio, lines, report


def decision(slot, status="ok", ran=True, present=True):
    base = 5000000 + 1000 * slot
    return {"schema": "cusense-decision/v1", "status": status, "reason": None, "trigger": {"epoch": 1, "sequence": slot, "opportunity": "0000000000000001", "absolute_slot": slot},
            "decision": {"present": present} if ran and status == "ok" else None, "t_publish_ns": base,
            "t_decision_ns": base + 150000 if ran else None,
            "marks": {"t_notify_ns": base + 2000, "t_submit_ns": base + 3000} if ran else None}


class Windows(unittest.TestCase):
    """Which windows of a launch are complete, and why each other one is ineligible."""

    def test_a_window_with_a_slot_that_was_not_captured_or_given_outside_the_set_is_ineligible_and_counted(self):
        grants, radio, lines, _ = launch_records()
        found = ds.windows(grants, radio, lines, 10, [7, 8, 9])
        self.assertEqual((found["windows"], found["complete"]), (4, 2))
        self.assertEqual(found["complete_triggers"], [9, 39])
        self.assertEqual({name: count for name, count in found["ineligible"].items() if count},
                         {"outside_set": 1, "not_captured": 1})
        self.assertEqual(found["outside_reasons"], {"uci": 1})
        self.assertEqual(found["not_captured"], {"dropped (no_credit)": 1})
        self.assertEqual(found["windows"], found["complete"] + sum(found["ineligible"].values()))

    def test_every_other_reason_is_counted_under_its_own_name(self):
        grants, radio, lines, _ = launch_records()
        # The scheduler issued no grant for slot 7 of the last period, and the grant of slot 27 came too late.
        gone = next(index for index, line in enumerate(grants) if line["absolute_slot"] == 37)
        del grants[gone], radio[gone]
        lines[:] = [line for line in lines if line["absolute_slot"] != 37]
        late = next(line for line in grants if line["absolute_slot"] == 27)
        late.update(admission="late", reason="late")
        lines[:] = [line for line in lines if line["absolute_slot"] != 27]
        found = ds.windows(grants, radio, lines, 10, [7, 8, 9])
        self.assertEqual({name: count for name, count in found["ineligible"].items() if count},
                         {"no_grant": 1, "outside_set": 1, "late": 1})
        self.assertEqual(found["complete"], 1)
        # A member that was admitted and never dispatched has no line of the observer.
        grants, radio, lines, _ = launch_records()
        lines[:] = [line for line in lines if line["absolute_slot"] != 8]
        self.assertEqual(ds.windows(grants, radio, lines, 10, [7, 8, 9])["ineligible"]["not_dispatched"], 1)
        # The records of a window lie in one epoch of the ring.
        grants, radio, lines, _ = launch_records()
        next(line for line in lines if line["absolute_slot"] == 9)["ring_epoch"] = 2
        self.assertEqual(ds.windows(grants, radio, lines, 10, [7, 8, 9])["ineligible"]["other_epoch"], 1)

    def test_a_launch_without_an_admitted_member_has_no_window_and_a_window_names_rising_slots(self):
        self.assertEqual(ds.windows([], [], [], 10, [7, 8, 9])["windows"], 0)
        for period, slots in ((10, [9, 8]), (10, [7, 7]), (10, [10]), (0, [0]), (10, [])):
            with self.assertRaises(DuSensingError, msg=(period, slots)):
                ds.windows([], [], [], period, slots)


class LoadOnly(unittest.TestCase):
    """The decisions of the sensor beside the DU are a measured load."""

    def lines(self):
        return [dict(line, label=ds.LABEL_LOAD_ONLY) for line in (decision(9), decision(39, "invalid"),
                                                                  decision(19, "gap", ran=False))]

    def test_a_decision_with_the_label_load_only_that_reaches_a_detection_count_is_refused(self):
        with self.assertRaisesRegex(DuSensingError, "load_only reached a detection count"):
            ds.detection_count(self.lines())
        # The same lines without the label are counted: the refusal is of the label and of nothing else.
        scored = [dict(line, label="episode") for line in self.lines()]
        self.assertEqual(ds.detection_count(scored), 1)
        with self.assertRaises(DuSensingError):
            ds.detection_count(scored + self.lines()[:1])

    def test_the_decisions_of_a_sensor_directory_carry_the_label(self):
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, "decisions.jsonl").write_text("\n".join(json.dumps(decision(slot)) for slot in (9, 39)) + "\n")
            lines = ds.load_decisions(temp)
            self.assertEqual([line["label"] for line in lines], [ds.LABEL_LOAD_ONLY] * 2)
            with self.assertRaises(DuSensingError):
                ds.detection_count(lines)
            with self.assertRaisesRegex(DuSensingError, "cannot read"):
                ds.load_decisions(Path(temp) / "absent")

    def test_one_decision_for_every_complete_window(self):
        found = ds.sensor_account(self.lines(), [9, 39])
        self.assertEqual((found["decisions"], found["windows_decided"], found["undecided"], found["extra"]), (2, 2, 0, 0))
        self.assertEqual(found["statuses"], {"ok": 1, "invalid": 1})
        self.assertEqual(found["label"], ds.LABEL_LOAD_ONLY)
        self.assertEqual(len(found["answers"]), 1)
        # A complete window without a decision, a decision of no complete window, and a window decided twice.
        found = ds.sensor_account(self.lines() + [dict(decision(9), label="load_only"), dict(decision(59), label="load_only")],
                                  [9, 39, 49])
        self.assertEqual((found["undecided"], found["extra"], found["decided_twice"]), (1, 1, [9]))
        self.assertEqual(found["windows_without_a_decision"], [49])
        # An answer without a score is no decision, whatever its status says.
        self.assertFalse(ds.is_decision(decision(9, "invalid", ran=False)))
        self.assertTrue(ds.is_decision(decision(9, "invalid")))

    def test_the_observer_plan_carries_the_label_and_no_other(self):
        plan = ds.observer_plan("run-a", "concurrent", "/tmp/ring/o3.sock", RING)
        self.assertEqual(plan["label"], ds.LABEL_LOAD_ONLY)
        with self.assertRaisesRegex(DuSensingError, "load_only"):
            ds.check_observer_plan(dict(plan, label="scored"))
        reader = (SOAK / "observer_plan.h").read_text()
        self.assertIn('plan.label != LABEL_LOAD_ONLY', reader)
        self.assertIn('LABEL_LOAD_ONLY = "load_only"', reader)


class Frame(unittest.TestCase):
    """Where a record of a partial-band grant lies in the frame of its cell."""

    def test_a_record_of_blocks_10_to_41_lands_at_subcarrier_120_of_the_frame(self):
        found = ds.place(0, 10, 32, 51)
        self.assertEqual((found["first_subcarrier"], found["subcarrier_count"], found["frame_subcarriers"]), (120, 384, 612))
        self.assertAlmostEqual(found["covered"], 32 / 51)
        self.assertEqual(ds.place(0, 26, 16, 51)["first_subcarrier"], 312)   # slot 19, beside the PRACH
        self.assertEqual(ds.place(0, 0, 273, 273)["covered"], 1.0)
        with self.assertRaisesRegex(DuSensingError, "do not lie in a frame"):
            ds.place(0, 30, 32, 51)
        # The native core writes the same place into the header of the record, and its case checks it.
        core = (SOAK / "obs_pool.cpp").read_text()
        self.assertIn("header.first_subcarrier = wanted.start_prb * SUBCARRIERS;", core)
        case = (SOAK / "tests/obs_pool_test.cpp").read_text()
        self.assertIn("header.first_subcarrier == 120 && header.subcarrier_count == 384", case)
        # The profile of the launch declares the allocation of this step.
        profile = json.loads((ROOT / "experiments/splits/gnb_monolithic.json").read_text())
        wide = next(item for item in profile["grant_set"]["allocations"] if item["name"] == "wide")
        self.assertEqual((wide["prb_start"], wide["prb_count"]), (10, 32))


class Reconcile(unittest.TestCase):
    """The observer's lines against its report, the ring and the grants, without the native core."""

    def test_a_launch_reconciles_and_every_broken_count_is_named(self):
        grants, radio, lines, report = launch_records()
        found = ds.reconcile(report, lines, grants, radio)
        self.assertEqual(found["violations"], [])
        self.assertEqual((found["members_dispatched"], found["lines"]), (11, 11))
        self.assertEqual(found["outcomes"]["published"], 10)
        self.assertEqual(found["not_published"], {"dropped (no_credit)": 1})
        self.assertEqual(found["credits"], {"taken": 10, "returned": 10, "open": 0})
        for change, said in (
                (lambda g, r, l, p: p["pool"].update(returned=9, open=1), "are open at shutdown"),
                (lambda g, r, l, p: p["ring"].update(published=9), "the ring published 9 records"),
                (lambda g, r, l, p: p["ring"].update(cancelled=11), "the admission probed 10 times"),
                (lambda g, r, l, p: l.pop(), "have no line of the observer"),
                (lambda g, r, l, p: l.append(dict(l[0], key="du.1.999.0.4660")), "are of no dispatched member"),
                (lambda g, r, l, p: l[0].update(first_subcarrier=0), "lies at subcarrier 0"),
                (lambda g, r, l, p: l[1].update(ring_sequence=5), "in the order of their slots"),
                (lambda g, r, l, p: l[0].update(t_tap_ns=0), "time marks"),
                (lambda g, r, l, p: l[0].update(outcome="pending"), "every line ends in one of"),
                (lambda g, r, l, p: p["pool"].update(pending=1), "have no outcome"),
                (lambda g, r, l, p: p["pool"].update(high_water=3), "high-water mark")):
            grants, radio, lines, report = launch_records()
            change(grants, radio, lines, report)
            violations = ds.reconcile(report, lines, grants, radio)["violations"]
            self.assertTrue(any(said in text for text in violations), (said, violations))

    def test_times_are_distributions_with_their_sample_count(self):
        made = ds.distribution(range(1, 101))
        self.assertEqual((made["samples"], made["median_us"], made["p99_us"], made["longest_us"]), (100, 50.0, 99.0, 100.0))
        self.assertEqual(ds.distribution([])["samples"], 0)
        grants, radio, lines, _ = launch_records()
        self.assertEqual(ds.radio_times(grants, radio)["grid_to_result_members"],
                         {"samples": 11, "median_us": 250.0, "p99_us": 250.0, "longest_us": 250.0, "shortest_us": 250.0})
        times = ds.observer_times(lines)
        self.assertEqual((times["tap"]["samples"], times["tap"]["median_us"], times["publication"]["median_us"]),
                         (10, 0.0, 0.0))
        self.assertEqual(times["tap_to_publication"]["median_us"], 0.2)
        sensed = ds.sensor_times([decision(9), decision(39), decision(19, "gap", ran=False)])
        self.assertEqual((sensed["from_notification"]["samples"], sensed["from_notification"]["median_us"]), (2, 148.0))
        self.assertEqual(sensed["from_publication"]["median_us"], 150.0)


class Plans(unittest.TestCase):
    """The observer plan and the specification of an arm."""

    def test_the_plan_the_python_side_writes_holds_the_fields_the_native_reader_requires(self):
        plan = ds.check_observer_plan(ds.observer_plan("run-a", "capture_only", "/tmp/ring/o3.sock", RING))
        reader = (SOAK / "observer_plan.h").read_text()
        listed = re.search(r'keys\(root, where,\s*\{([^}]*)\}\);', reader)[1]
        self.assertEqual(sorted(re.findall(r'"([a-z_]+)"', listed)), sorted(plan))
        self.assertEqual(sorted(plan), sorted(ds.PLAN_FIELDS))
        self.assertIn(f'OBSERVER_PLAN_SCHEMA = "{plan["schema"]}"', reader)
        self.assertIn(f'OBSERVER_VARIABLE = "{ds.OBSERVER_VARIABLE}"', (SOAK / "ring_handoff.h").read_text())
        self.assertIn(f'SEAM_OBSERVER = "{ds.SEAM_OBSERVER}"', (SOAK / "ring_handoff.h").read_text())
        pool = (SOAK / "obs_pool.h").read_text()
        for name, value in (("OBSERVATION_SCHEMA", ds.OBSERVATION_SCHEMA), ("OBSERVER_RUN_SCHEMA", ds.OBSERVER_RUN_SCHEMA),
                            ("OBSERVER_LINES_FILE", ds.OBSERVER_LINES_FILE),
                            ("OBSERVER_REPORT_FILE", ds.OBSERVER_REPORT_FILE)):
            self.assertRegex(pool, rf'{name}\s*= "{re.escape(value)}"')
        self.assertIn(f"MAX_CREDITS = {ds.MAX_CREDITS};", pool)
        # Every outcome of a line, in both languages.
        for name in ds.OUTCOMES:
            self.assertIn(f'return "{name}";', (SOAK / "obs_pool.cpp").read_text())

    def test_every_rule_of_an_observer_plan_is_refused(self):
        for arm in ("tap_off", "other"):
            with self.assertRaisesRegex(DuSensingError, "has no ring"):
                ds.observer_plan("run-a", arm, "/tmp/o3.sock", RING)
        for change in ({"credits": 6}, {"credits": 1}, {"credits": 128}, {"expire_slots": 0}, {"attach_ms": 0},
                       {"timeout_us": -1}, {"service_us": 1.5}):
            with self.assertRaises(DuSensingError, msg=change):
                ds.observer_plan("run-a", "concurrent", "/tmp/o3.sock", dict(RING, **change))
        with self.assertRaises(DuSensingError):
            ds.observer_plan("run-a", "concurrent", "/tmp/o3.sock", dict(RING, more=1))
        with self.assertRaisesRegex(DuSensingError, "absolute path"):
            ds.observer_plan("run-a", "concurrent", "ring/o3.sock", RING)
        with self.assertRaisesRegex(DuSensingError, "names its run"):
            ds.observer_plan("", "concurrent", "/tmp/o3.sock", RING)
        plan = ds.observer_plan("run-a", "concurrent", "/tmp/o3.sock", RING)
        with self.assertRaisesRegex(DuSensingError, "copy stream producer"):
            ds.check_observer_plan(dict(plan, copy_stream="side"))
        with self.assertRaises(DuSensingError):
            ds.check_observer_plan({key: value for key, value in plan.items() if key != "socket"})

    def test_an_arm_names_its_observer_and_its_consumer_or_neither(self):
        tail = run_du.consumer_spec("obs_tail", ["obs_tail", "--socket", "/tmp/o3.sock"], False)
        sensor = run_du.consumer_spec("sense_host", ["sense_host"], True, "/tmp/ready")
        self.assertEqual(run_du.arm_spec("tap_off", "du_gnb", "gnb.yml", "plan.json")["consumer"], None)
        self.assertEqual(run_du.arm_spec("capture_only", "du_gnb", "gnb.yml", "plan.json", "observer.json", tail)["sharing"],
                         "mps")
        run_du.arm_spec("concurrent", "du_gnb", "gnb.yml", "plan.json", "observer.json", sensor)
        for arguments, said in (
                (("tap_off", "du_gnb", "gnb.yml", "plan.json", "observer.json"), "no observer and no consumer"),
                (("capture_only", "du_gnb", "gnb.yml", "plan.json"), "names its observer plan"),
                (("capture_only", "du_gnb", "gnb.yml", "plan.json", "observer.json", sensor), "is read by obs_tail"),
                (("concurrent", "du_gnb", "gnb.yml", "plan.json", "observer.json", tail), "is read by sense_host"),
                (("concurrent", "du_gnb", "gnb.yml", "plan.json", "observer.json",
                  dict(sensor, ready_file=None)), "when it is warm"),
                (("warm", "du_gnb", "gnb.yml", "plan.json"), "unknown arm")):
            with self.assertRaisesRegex(run_du.LaunchError, said):
                run_du.arm_spec(*arguments)
        with self.assertRaisesRegex(run_du.LaunchError, "sharing is one of"):
            run_du.arm_spec("tap_off", "du_gnb", "gnb.yml", "plan.json", sharing="mig")
        with self.assertRaisesRegex(run_du.LaunchError, "timeouts requires"):
            run_du.arm_spec("tap_off", "du_gnb", "gnb.yml", "plan.json", timeouts={"run_s": 0})
        with self.assertRaisesRegex(run_du.LaunchError, "names the daemon"):
            run_du.launch(run_du.arm_spec("tap_off", "du_gnb", "gnb.yml", "plan.json"), ".")

    def test_the_environment_of_a_process_names_the_plans_of_its_own_arm_alone(self):
        spec = run_du.arm_spec("tap_off", "du_gnb", "gnb.yml", "plan.json", sharing="none")
        base = {"PATH": "/bin", "ISAC_DU_PLAN": "old.json", "ISAC_DU_OBSERVER": "old-observer.json",
                "CUDA_MPS_PIPE_DIRECTORY": "/elsewhere", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "50"}
        made = run_du.environment(base, spec, None, {"ISAC_DU_PLAN": "plan.json"})
        self.assertEqual(made, {"PATH": "/bin", "ISAC_DU_PLAN": "plan.json"})
        log = ("du_gnb: split monolithic, ingress upper_phy_grid at ru_uplink_symbols, plan r, arm a, tap none\n"
               "du_gnb: observer ring /tmp/ring/o3.sock, timed, 8 credits, copy stream producer, label load_only, "
               "consumer attached\n"
               "du_gnb: observer published 2140 of 2150 admitted grants to the ring, 10 without a credit, 0 not released "
               "by the consumer\n")
        said = run_du.observer_said(log)
        self.assertEqual(said["start"], {"socket": "/tmp/ring/o3.sock", "credits": "8", "copy_stream": "producer",
                                         "label": "load_only"})
        self.assertEqual(said["end"], {"published": 2140, "offered": 2150, "dropped": 10, "unreleased": 0})
        self.assertEqual(run_du.observer_said("du_gnb: split monolithic"), {"start": None, "end": None})
        # The two lines are the ones the device side prints.
        handoff = (SOAK / "ring_handoff.cpp").read_text()
        self.assertIn('"du_gnb: observer ring "', handoff)
        self.assertIn('"du_gnb: observer published "', handoff)


class NativeCore(unittest.TestCase):
    """The observer pool, built on its own: C++17, the ring, the capture core and the ledger of the DU, no OCUDU, no CUDA."""

    @classmethod
    def setUpClass(cls):
        cls.missing = [tool for tool in ("cmake", "ctest", "c++") if shutil.which(tool) is None]
        if cls.missing:
            return
        cls.temporary = tempfile.TemporaryDirectory()
        cls.build = Path(cls.temporary.name) / "build"
        cls.log = ""
        for step in (["cmake", "-S", str(SOAK), "-B", str(cls.build)],
                     ["cmake", "--build", str(cls.build), "-j4", "--target", "obs_pool_test"]):
            done = subprocess.run(step, capture_output=True, text=True, check=False)
            cls.log += done.stdout + done.stderr
            if done.returncode != 0:
                cls.missing = None
                break

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "temporary", None):
            cls.temporary.cleanup()

    def setUp(self):
        if self.missing:
            self.skipTest("the observer pool needs " + ", ".join(self.missing))
        if self.missing is None:
            self.fail("the observer pool did not build on its own:\n" + self.log[-3000:])

    def test_the_pool_builds_on_its_own_without_a_warning_and_without_an_upstream_header(self):
        self.assertNotIn("warning:", self.log)
        for name in ("obs_pool.h", "obs_pool.cpp", "tests/obs_pool_test.cpp"):
            self.assertNotRegex((SOAK / name).read_text(), r'#include\s+[<"](ocudu|cuda|nlohmann)', name)

    def test_every_case_of_the_card_passes_in_the_native_unit_target(self):
        done = subprocess.run(["ctest", "--output-on-failure", "-R", "^obs_pool_"], cwd=self.build, capture_output=True,
                              text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr)
        passed = set(re.findall(r"Test +#\d+: (\S+) \.+ +Passed", done.stdout))
        self.assertEqual(passed, {f"obs_pool_{case}" for case in POOL_CASES})
        self.assertIn(f"100% tests passed, 0 tests failed out of {len(POOL_CASES)}", done.stdout)
        said = subprocess.run([str(self.build / "obs_pool_test"), "--list"], capture_output=True, text=True, check=False)
        self.assertEqual(tuple(said.stdout.split()), POOL_CASES)
        # The three cases of the card are among them, each with the sentence of the card above it.
        source = (SOAK / "tests/obs_pool_test.cpp").read_text()
        for sentence in ("With two observer credits and no release, three grants: the first two publish, the third",
                         "A completion of an old epoch never releases a slot of the new one.",
                         "A record of blocks 10 to 41 lands at subcarrier 120 of the frame."):
            self.assertIn(sentence, source)
        self.assertIn("radio.dispatched == 3", source)   # all three radio jobs dispatch


class Tree(unittest.TestCase):
    """What this step adds, and where it meets what was accepted."""

    def test_the_receiver_side_hands_over_in_four_places_and_only_with_the_route(self):
        handoff = (DU / "phy_handoff.cpp").read_text()
        for call in ("prepare_observer(run);", "observe_grants(*run, lines, count, generation);", "observe_result(index);",
                     "finish_observer(*run);"):
            self.assertEqual(handoff.count(call), 1, call)
        # Each call lies inside the part that the build with the route compiles.
        outside = re.sub(r"#ifdef ISAC_O3_ROUTE.*?#(else|endif)", "", handoff, flags=re.S)
        for name in ("prepare_observer(", "observe_grants(", "observe_result(", "finish_observer("):
            self.assertNotIn(name, outside, name)
        # A build without the route refuses an observer plan and starts no DU.
        self.assertIn("std::getenv(OBSERVER_VARIABLE)", outside)
        self.assertIn("the environment names an observer plan, and this executable was built without the route", outside)
        # The upper PHY of the pinned source still takes one connection, and this step adds none.
        for name in ("soak/ring_handoff.cpp", "soak/obs_pool.cpp", "soak/ring_handoff.h"):
            self.assertNotIn("set_rx_results_notifier", (DU / name).read_text(), name)
        # The audited tap of Sprint 5.1 and the ring do not share the one tap of the receiver.
        self.assertIn("if (run.tapped()) {", (SOAK / "ring_handoff.cpp").read_text())

    def test_the_build_lists_run_every_case_and_leave_the_cases_of_sprint_5_1_as_they_are(self):
        soak = (SOAK / "CMakeLists.txt").read_text()
        self.assertEqual(tuple(re.search(r"set\(OBS_POOL_CASES ([^)]*)\)", soak)[1].split()), POOL_CASES)
        for case in POOL_CASES:
            self.assertIn(f'{{"{case}", case_{case}}}', (SOAK / "tests/obs_pool_test.cpp").read_text())
        du = (DU / "CMakeLists.txt").read_text()
        # Inside an adapter build, and not in the build of the directory on its own.
        self.assertIn("if(TARGET estimate_core AND NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)\n"
                      "  add_subdirectory(soak)\nendif()", du)
        route = du[du.index("if(ISAC_O3_ROUTE)"):]
        self.assertIn("target_sources(du_gnb PRIVATE soak/ring_handoff.cpp)", route)
        self.assertIn("target_link_libraries(du_gnb PRIVATE obs_pool)", route)
        self.assertNotIn("ring_handoff.cpp", du[:du.index("if(ISAC_O3_ROUTE)")])
        # No tool of the demonstration links the pool.
        for name in ("observer/CMakeLists.txt", "receiver/CMakeLists.txt", "transport/CMakeLists.txt",
                     "estimate/CMakeLists.txt", "replay/CMakeLists.txt", "fixtures/CMakeLists.txt"):
            self.assertNotIn("obs_pool", (ADAPTER / name).read_text(), name)

    def test_the_timed_path_takes_no_digest_and_the_pool_publishes_in_the_order_of_the_slots(self):
        core = (SOAK / "obs_pool.cpp").read_text()
        self.assertIn("header.digest_kind    = obs::DIGEST_NONE;", core)
        self.assertIn("header.evidence       = obs::EVIDENCE_TIMED;", core)
        self.assertNotIn("sha256", core)
        self.assertIn("while (settled != next_ordinal)", core)

    def test_files_are_ascii_and_do_not_name_the_project(self):
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for relative in NEW_FILES:
            data = (ROOT / relative).read_bytes()
            self.assertTrue(data.isascii(), relative)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), relative)

    def test_the_gate_names_this_step(self):
        gate = json.loads((ROOT / "experiments/infocom_ws/gates/i04.json").read_text())
        self.assertEqual((gate["index"], gate["selector"], gate["tickets"]), ("I-04", "du_soak", ["S5.3"]))
        self.assertEqual(gate["unit"], ["tests/unit/test_du_soak.py", "tests/unit/test_du_soak_driver.py"])
        # The patch adds native files: the gate rebuilds the adapters and the DU, and asks for built and deployed.
        self.assertTrue(gate["built"] and gate["deployed"] and gate["driver"]["holds_host"])
        commands = [" ".join(item["command"]) for item in gate["build"]]
        self.assertEqual([re.sub(r" --run-dir \S+", "", command) for command in commands],
                         ["{python} scripts/native_adapter.py build", "{python} scripts/native_adapter.py build --o3",
                          "{python} scripts/native_du.py build"])
        self.assertEqual(gate["accepts"], "BUILD ACCEPTED")
        self.assertEqual(gate["driver"]["script"], "tests/integration/du_soak.py")


if __name__ == "__main__":
    unittest.main()
