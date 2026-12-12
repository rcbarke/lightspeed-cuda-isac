#!/usr/bin/env python3
"""Unit gate of workshop step I-11 (selector split_profiles): the scheduled gNB of record at both cells.

The cases of the card, each where its code is:

  * a profile of ota_100mhz offered to the grant set of demo_20mhz is refused with both names;
  * a region of the second grant set under which the scheduler would issue no member is refused
    before a launch, by the rule that Sprint 5.1 holds;
  * a sharing entry that does not read back on the sensor's client beside the gNB is a blocked
    cell and not a run;
  * a decision with the label load_only that reaches a detection count is refused.

Beside them: the profile of the second cell against its registered cell and the accepted
profile, the sensor of a cell from the kept job of I-06, the windows of a phase on the ring of
the DU, the overlap on the gNB, real time, the census of the sources from the log format of the
pin, the two records of the step, and the planned cells of F6, F7 and F8 in the draft.

    python tests/unit/test_split_profiles.py -v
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
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import du_grants as dg  # noqa: E402
from ocudu_cuda_isac.episodes import du_sensing as ds  # noqa: E402
from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402
from ocudu_cuda_isac.episodes import split_profiles as sp  # noqa: E402
from ocudu_cuda_isac.episodes.split_profiles import SplitProfilesError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop  # noqa: E402
import run_du  # noqa: E402
import run_sharing  # noqa: E402

ACCEPTED = ROOT / "experiments/splits/gnb_monolithic.json"
SECOND = ROOT / "experiments/splits/gnb_monolithic_100.json"
FIXTURE = ROOT / "tests/unit/memory_paths_output.json"
SHARING = ROOT / "experiments/infocom_ws/sharing/sharing.json"
NEW_FILES = ("experiments/splits/gnb_monolithic_100.json", "experiments/splits/grants/du_base_273prb_4rx.json",
             "src/ocudu_cuda_isac/episodes/split_profiles.py", "tests/integration/split_profiles.py",
             "configs/integration/split_profiles.json", "configs/integration/split_profiles_check.json",
             "configs/integration/du_grants_100.json", "experiments/infocom_ws/gates/i11.json",
             "tests/unit/test_split_profiles.py", "tests/unit/test_split_profiles_driver.py",
             "docs/interfaces/SPLIT_PROFILES.md")
WINDOW = {"period_slots": 10, "slots": [7, 8, 9]}


def load(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def cell_record(name):
    return load(ROOT / "configs" / "cells" / f"{name}.json")


def module(relative, name):
    """A file of the tree, loaded as it is under a name of its own."""
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    return made


# ---------------------------------------------------------------- a launch in records
def grant(sequence, absolute_slot, admission="admitted", reason=""):
    return {"key": f"du.1.{absolute_slot}.0.4660", "sequence": sequence, "absolute_slot": absolute_slot,
            "sfn": absolute_slot // 20, "slot": absolute_slot % 20, "admission": admission, "reason": reason,
            "member_id": "wide" if admission == "admitted" else None, "admitted_ordinal": sequence}


def result(line, resident=True, completed=True, dispatch=None, complete=None):
    base = 1000000 * (line["sequence"] + 1)
    return {"key": line["key"], "sequence": line["sequence"], "outcome": "decoded", "reason": "", "stage": "dispatched",
            "completed": completed, "resident": resident, "t_deliver_ns": base,
            "t_dispatch_ns": base + 100 if dispatch is None else dispatch,
            "t_complete_ns": base + 250000 if complete is None else complete}


def observed(line, outcome="published", epoch=1):
    return {"key": line["key"], "sequence": line["sequence"], "absolute_slot": line["absolute_slot"], "outcome": outcome,
            "reason": "", "ring_epoch": epoch if outcome == "published" else 0}


def launch(slots, outside=(), missing=(), not_captured=()):
    """A launch of the DU in records: a grant in every listed slot, each published unless a list says otherwise."""
    grants, radio, lines = [], [], []
    for sequence, slot in enumerate(slot for slot in slots if slot not in missing):
        line = grant(sequence, slot, "no_stimulus" if slot in outside else "admitted", "prb" if slot in outside else "")
        grants.append(line)
        radio.append(result(line))
        if slot not in outside:
            lines.append(observed(line, "dropped" if slot in not_captured else "published"))
    return grants, radio, lines


class Overlap:
    """The verified output of sense_overlap, as gpu_sharing.OverlapRun holds it, from the kept fixture."""

    def __init__(self, run):
        self.report, self.lines = run["report"], run["lines"]
        self.phase, self.load = self.report["window_phase"], self.report["sensor_load"]
        self.window, self.counts = self.report["window"], self.report["counts"]


# ---------------------------------------------------------------- the profile at its cell
class Profiles(unittest.TestCase):
    """The monolithic profile, stated a second time at ota_100mhz."""

    @classmethod
    def setUpClass(cls):
        cls.accepted, cls.second = dg.load_profile(ACCEPTED), dg.load_profile(SECOND)

    def changed(self, **carrier):
        made = copy.deepcopy(self.second)
        made["carrier"].update(carrier)
        return made

    def test_the_second_profile_states_its_registered_cell_and_keeps_the_accepted_gnb(self):
        facts = sp.check_at_cell(self.second, cell_record("ota_100mhz"), self.accepted)
        self.assertEqual((facts["cell"], facts["grid_size_rb"], facts["bandwidth_mhz"]), ("ota_100mhz", 273, 100))
        self.assertEqual(facts["allocations"], {"inner": [10, 137], "wide": [10, 257]})
        self.assertEqual(facts["uplink_slots"], [7, 8, 9, 17, 18, 19])
        for key in sp.SAME_AS_ACCEPTED:
            self.assertEqual(self.second[key], self.accepted[key], key)
        # What the gNB is told differs in the carrier and in nothing else: the test UE, the acceleration and the log.
        told, was = self.second["configuration"], self.accepted["configuration"]
        self.assertEqual({key: value for key, value in told.items() if key != "cell_cfg"},
                         {key: value for key, value in was.items() if key != "cell_cfg"})
        differing = sorted(key for key in told["cell_cfg"] if told["cell_cfg"][key] != was["cell_cfg"].get(key))
        self.assertEqual(differing, ["channel_bandwidth_MHz", "dl_arfcn"])
        self.assertEqual(sp.check_at_cell(self.accepted, cell_record("demo_20mhz"), self.accepted)["grid_size_rb"], 51)
        # The allocation wide covers the share of the frame that the model of the sensor asks of a window.
        wide = ds.place(0, 10, 248, 273)
        self.assertGreaterEqual(wide["covered"], 0.9)

    def test_a_profile_of_ota_100mhz_offered_to_the_grant_set_of_demo_20mhz_is_refused_with_both_names(self):
        sets = {}
        for profile in (self.accepted, self.second):
            members = dg.expand(profile, load(ROOT / profile["grant_set"]["base_grant"]))
            sets[profile["cell"]] = sp.set_record(profile, members)
            self.assertEqual(sp.check_grant_set(profile, sets[profile["cell"]]), 12)
        with self.assertRaisesRegex(SplitProfilesError, "the profile gnb_monolithic_100 is of the cell ota_100mhz, and it "
                                                        "is offered the grant set of the cell demo_20mhz, generated from "
                                                        "the profile gnb_monolithic"):
            sp.check_grant_set(self.second, sets["demo_20mhz"])
        with self.assertRaisesRegex(SplitProfilesError, "of the cell demo_20mhz, and it is offered the grant set of the "
                                                        "cell ota_100mhz"):
            sp.check_grant_set(self.accepted, sets["ota_100mhz"])
        # The profile itself is refused at the other cell, with both names, and so is the base grant of that cell.
        with self.assertRaisesRegex(SplitProfilesError, "is of the cell ota_100mhz, and it is offered the cell demo_20mhz"):
            sp.check_at_cell(self.second, cell_record("demo_20mhz"), self.accepted)
        with self.assertRaisesRegex(SplitProfilesError, "states grid_size_rb as 51, and the cell ota_100mhz as 273"):
            sp.check_base_grant(self.second, cell_record("ota_100mhz"),
                                load(ROOT / self.accepted["grant_set"]["base_grant"]))
        # A set of the same cell with another member is not the declared set of the profile.
        other = copy.deepcopy(sets["ota_100mhz"])
        other["members"][0]["prb_count"] = 64
        with self.assertRaisesRegex(SplitProfilesError, "is not its declared set"):
            sp.check_grant_set(self.second, other)
        with self.assertRaisesRegex(SplitProfilesError, "names its profile, its cell and its members"):
            sp.check_grant_set(self.second, {"members": []})

    def test_a_region_under_which_the_scheduler_would_issue_no_member_is_refused_before_a_launch(self):
        cell = cell_record("ota_100mhz")
        for limits, said in (({"min_rb_size": 248, "max_rb_size": 248}, "it would issue no grant at all"),
                             ({"min_rb_size": 128, "max_rb_size": 128}, "it would issue no grant at all"),
                             ({"max_rb_size": 200}, "it would issue 200 blocks from block 10")):
            wrong = copy.deepcopy(self.second)
            wrong["configuration"]["cell_cfg"]["pusch"].update(limits)
            with self.assertRaisesRegex(SplitProfilesError, "refused by the rule of Sprint 5.1.*" + said):
                sp.check_at_cell(wrong, cell, self.accepted)
            with self.assertRaisesRegex(dg.DuGrantsError, said):
                dg.arm_configuration(wrong, "wide", "/log")
        # The rule of the reader at the width of the second cell: the regions of the shipped profile are issued whole.
        self.assertEqual(dg.scheduled_blocks({"start_rb": 10, "end_rb": 258}, 273), (10, 248))
        self.assertEqual(dg.scheduled_blocks({"start_rb": 10, "end_rb": 138}, 273), (10, 128))
        self.assertIsNone(dg.scheduled_blocks({"start_rb": 273, "end_rb": 280}, 273))
        text = dg.arm_configuration(self.second, "wide", "/log")
        self.assertIn("    start_rb: 10\n    end_rb: 258\n", text)
        self.assertNotIn("rb_size", text)
        # An allocation behind the end of the carrier is no legal grant, and expand names its member.
        beyond = copy.deepcopy(self.second)
        beyond["grant_set"]["allocations"][1]["prb_count"] = 270
        with self.assertRaises(dg.DuGrantsError):
            dg.expand(beyond, load(ROOT / beyond["grant_set"]["base_grant"]))

    def test_every_rule_of_a_profile_at_its_cell_is_refused(self):
        cell = cell_record("ota_100mhz")
        other_binary = copy.deepcopy(self.second)
        other_binary["binary"]["build"] = "build/ocudu-du-other"
        told = copy.deepcopy(self.second)
        told["configuration"]["cell_cfg"]["channel_bandwidth_MHz"] = 20
        for wrong, said in ((self.changed(bandwidth_mhz=20), "states carrier.bandwidth_mhz as 20, and the cell ota_100mhz "
                                                            "as 100"),
                            (self.changed(uplink_slots=[6, 7, 8, 9, 17, 18, 19]), "states carrier.uplink_slots"),
                            (self.changed(rx_ports=2), "states carrier.rx_ports as 2"),
                            (dict(self.second, timing_label="wall_clock_radio"), "the timing label wall_clock_du_pacing"),
                            (other_binary, "names another binary than the accepted profile gnb_monolithic"),
                            (told, "names channel_bandwidth_MHz as 20, and its carrier asks for 100")):
            with self.assertRaisesRegex(SplitProfilesError, said):
                sp.check_at_cell(wrong, cell, self.accepted)
        with self.assertRaisesRegex(SplitProfilesError, "cell-profile/v1"):
            sp.check_at_cell(self.second, {"cell": "ota_100mhz"}, self.accepted)

    def test_the_declared_set_of_the_second_cell_is_twelve_legal_grants_of_whole_bytes(self):
        base = load(ROOT / self.second["grant_set"]["base_grant"])
        sp.check_base_grant(self.second, cell_record("ota_100mhz"), base)
        members = dg.expand(self.second, base)
        self.assertEqual(len(members), 12)
        self.assertEqual({(member.grant.prb_start, member.grant.prb_count, len(member.grant.tb)) for member in members},
                         {(10, 128, 3072), (10, 248, 5889)})
        self.assertEqual(sorted({member.grant.slot for member in members}), [7, 8, 9, 17, 18, 19])
        for member in members:
            self.assertTrue(dg.mac_takes_nothing(member.grant.tb), member.member_id)
            self.assertEqual(member.grant.grid_subcarriers, 273 * 12)


# ---------------------------------------------------------------- the sensor of a cell
class Sensor(unittest.TestCase):
    """The deployed chain of I-06 at a cell, from the kept job and by the hashes of the protocol draft."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.job = Path(scratch.name) / "i06-matrix-0123456789abcdef"
        self.engines = [{"artifact": "ws-100-cnn-o3-deployed-s1", "cell_profile": "ota_100mhz", "built_in": "I-06",
                         "sha256": "e" * 64, "artifact_sha256": "a" * 64},
                        {"artifact": "ws-20-cnn-o3-deployed-s1", "cell_profile": "demo_20mhz", "built_in": "I-06",
                         "sha256": "f" * 64, "artifact_sha256": "b" * 64}]
        self.write()

    def write(self, engine_sha256="e" * 64, of_artifact="a" * 64, artifact=True):
        where = self.job / "ota_100mhz"
        (where / "export/engine/engine").mkdir(parents=True, exist_ok=True)
        if artifact:
            (where / "fits/deployed/artifact").mkdir(parents=True, exist_ok=True)
        (where / "runtime_parity.json").write_text(json.dumps({
            "artifact": {"sha256": "a" * 64, "directory": "fits/deployed"},
            "engine": {"sha256": "e" * 64, "directory": "export/engine/engine"}}))
        (where / "export/engine/engine/engine.json").write_text(json.dumps({"sha256": engine_sha256,
                                                                           "artifact_sha256": of_artifact}))

    def test_the_sensor_of_a_cell_is_the_engine_and_the_artifact_that_the_draft_names(self):
        made = sp.matrix_sensor(self.job, "ota_100mhz", self.engines)
        self.assertEqual((made["of"], made["artifact_id"], made["engine_sha256"], made["artifact_sha256"]),
                         ("matrix_job", "ws-100-cnn-o3-deployed-s1", "e" * 64, "a" * 64))
        self.assertEqual(made["engine_dir"], self.job / "ota_100mhz/export/engine/engine")
        self.assertEqual(made["artifact_dir"], self.job / "ota_100mhz/fits/deployed/artifact")

    def test_a_job_that_is_not_the_job_of_the_draft_is_refused(self):
        with self.assertRaisesRegex(SplitProfilesError, "cannot read the export record of I-06 at demo_20mhz"):
            sp.matrix_sensor(self.job, "demo_20mhz", self.engines)
        other = [dict(self.engines[0], sha256="9" * 64)] + self.engines[1:]
        with self.assertRaisesRegex(SplitProfilesError, "the protocol draft names 9999999999999999"):
            sp.matrix_sensor(self.job, "ota_100mhz", other)
        with self.assertRaisesRegex(SplitProfilesError, "holds 0 engines of I-06 at the cell ota_100mhz"):
            sp.matrix_sensor(self.job, "ota_100mhz", self.engines[1:])
        self.write(of_artifact="c" * 64)
        with self.assertRaisesRegex(SplitProfilesError, "of the artifact cccccccccccccccc"):
            sp.matrix_sensor(self.job, "ota_100mhz", self.engines)
        self.write()
        (self.job / "ota_100mhz/fits/deployed/artifact").rmdir()
        with self.assertRaisesRegex(SplitProfilesError, "holds no artifact"):
            sp.matrix_sensor(self.job, "ota_100mhz", self.engines)

    def test_the_draft_holds_one_deployed_engine_of_i06_for_each_cell_on_the_spark(self):
        engines = workshop.load_json(ROOT / "experiments/infocom_ws/protocol.json")["engines"]["spark"]
        for cell in ("demo_20mhz", "ota_100mhz"):
            mine = [item for item in engines if item["cell_profile"] == cell and item["built_in"] == sp.MATRIX_INDEX]
            self.assertEqual(len(mine), 1, cell)
            self.assertRegex(mine[0]["sha256"] + mine[0]["artifact_sha256"], r"^[0-9a-f]{128}$")


# ---------------------------------------------------------------- the windows of a phase
class Windows(unittest.TestCase):
    """Which windows are complete on the ring of the DU, in the phase of the demonstration and in an earlier one."""

    def test_in_the_phase_of_the_demonstration_the_census_is_that_of_i04(self):
        slots = [period * 10 + slot for period in range(6) for slot in (7, 8, 9)]
        for changes in ({}, {"outside": (19, 39)}, {"missing": (28,)}, {"not_captured": (47,)},
                        {"outside": (9,), "missing": (17,), "not_captured": (58,)}):
            grants, radio, lines = launch(slots, **changes)
            mine = sp.phase_windows(grants, radio, lines, 10, [7, 8, 9], 2)
            theirs = ds.windows(grants, radio, lines, 10, [7, 8, 9])
            for key in ("windows", "complete", "ineligible", "complete_triggers"):
                self.assertEqual(mine[key], theirs[key], (changes, key))

    def test_a_window_that_ends_at_the_first_slot_of_a_burst_reaches_back_into_the_burst_before(self):
        # The DU at one cell: a frame holds the uplink slots 7, 8, 9, 17, 18 and 19, and slot 19 is given to a grant
        # outside the set, beside the PRACH. A window of the phase third is complete once a frame, in its first burst;
        # a window of the phase first is slots 8, 9 and 17, and the window 18, 19, 7 never is.
        slots = [frame * 20 + slot for frame in range(4) for slot in (7, 8, 9, 17, 18, 19)]
        grants, radio, lines = launch(slots, outside=[frame * 20 + 19 for frame in range(4)])
        third = sp.phase_windows(grants, radio, lines, 10, [7, 8, 9], 2)
        self.assertEqual((third["windows"], third["complete"], third["ineligible"]["outside_set"]), (8, 4, 4))
        self.assertEqual(third["complete_triggers"], [9, 29, 49, 69])
        first = sp.phase_windows(grants, radio, lines, 10, [7, 8, 9], 0)
        self.assertEqual(first["complete_triggers"], [17, 37, 57, 77])
        self.assertEqual((first["windows"], first["complete"], first["ineligible"]["outside_set"]), (7, 4, 3))
        # A window that ends at the second slot of a burst: slots 9, 17 and 18 once a frame, and never 19, 7 and 8.
        second = sp.phase_windows(grants, radio, lines, 10, [7, 8, 9], 1)
        self.assertEqual((second["complete_triggers"], second["ineligible"]["outside_set"]), ([18, 38, 58, 78], 3))
        with self.assertRaisesRegex(SplitProfilesError, "ends at one of the slots 0 to 2"):
            sp.phase_windows(grants, radio, lines, 10, [7, 8, 9], 3)

    def test_the_windows_that_a_sensor_submitted_are_set_beside_the_complete_ones(self):
        runs = load(FIXTURE)["runs"]
        seen = sp.sensor_windows(runs["first"]["lines"], [17, 27, 37])
        self.assertEqual((seen["complete_windows"], seen["submitted"], seen["of_complete"], seen["not_submitted"]),
                         (3, 2, 2, 1))
        self.assertEqual((seen["extra"], seen["twice"]), ([], []))
        self.assertEqual(sp.sensor_windows(runs["third"]["lines"], [9, 19])["extra"], [29])


# ---------------------------------------------------------------- one concurrent launch
class Beside(unittest.TestCase):
    """The concurrent launch of a sharing cell on the gNB, on the output of sense_overlap that step I-05 kept."""

    @classmethod
    def setUpClass(cls):
        cls.runs = load(FIXTURE)["runs"]
        cls.slots = [7, 8, 9, 17, 18, 19, 27, 28, 29]

    def measured(self, name, radio=None, **changes):
        grants, results, lines = launch(self.slots)
        run = Overlap(copy.deepcopy(self.runs[name]))
        for key, value in changes.items():
            setattr(run, key, value)
        setting = {"window_phase": name, "sensor_load": 2}
        return sp.beside(grants, radio or results, lines, run, WINDOW, setting, 0.9)

    def test_a_decision_with_the_label_load_only_that_reaches_a_detection_count_is_refused(self):
        lines = sp.relabel(self.runs["third"]["lines"])
        # The tool calls the first submission of a window in the phase of the demonstration the decision of that
        # window. Beside the gNB no line is one.
        self.assertEqual([line["label_of_the_tool"] for line in lines], ["window", "load_only"] * 3)
        self.assertEqual({line["label"] for line in lines}, {sp.LABEL})
        with self.assertRaisesRegex(SplitProfilesError, "a decision with the label load_only reached a detection count "
                                                        "and is refused"):
            sp.detection_count(lines)
        with self.assertRaisesRegex(SplitProfilesError, "carries the label 'window': every such line is load_only"):
            sp.detection_count(self.runs["third"]["lines"])
        self.assertEqual(sp.detection_count([]), 0)
        # The same lines, as the staged harness takes them, hold three decisions: the label is the difference.
        self.assertEqual(gs.detection_count([line for line in self.runs["third"]["lines"] if line["repeat"] == 0])
                         ["scored"], 3)
        made = self.measured("third")
        self.assertEqual(made["labels"], {"load_only": 6, "of_the_tool": {"window": 3, "load_only": 3},
                                          "refused_by_a_detection_count": True})

    def test_the_windows_of_the_cell_are_those_of_its_phase_and_the_sensor_submitted_each(self):
        third, first = self.measured("third"), self.measured("first")
        self.assertEqual((third["windows"]["complete"], third["sensor_windows"]["of_complete"]), (3, 3))
        self.assertEqual((first["windows"]["complete"], first["sensor_windows"]["of_complete"]), (2, 2))
        # The fixture ran on the host twin, which times nothing: that is the one problem of both launches.
        for made in (third, first):
            self.assertEqual(len(made["problems"]), 1, made["problems"])
            self.assertIn("with the host_reference backend, which times nothing", made["problems"][0])
        other = self.measured("first", phase="second")
        self.assertTrue(any("the sensor ran the phase second" in said for said in other["problems"]))
        fewer = sp.beside(*launch(self.slots, not_captured=(27,)), Overlap(self.runs["first"]), WINDOW,
                          {"window_phase": "first", "sensor_load": 2}, 0.9)
        self.assertTrue(any("none of the complete ones" in said for said in fewer["problems"]), fewer["problems"])

    def test_the_overlap_is_measured_against_the_decodes_of_the_gnb_on_its_accelerated_path(self):
        grants, radio, _ = launch(self.slots)
        marks = self.runs["first"]["lines"][0]["marks"]
        # The decode of slot 18 runs while the first submission of the window 8, 9, 17 is on the device.
        radio[7].update(t_dispatch_ns=marks["t_submit_ns"] + 2000, t_complete_ns=marks["t_submit_ns"] + 12000)
        made = self.measured("first", radio=radio)
        overlap = made["overlap"]
        self.assertEqual((overlap["submissions"], overlap["overlapping"], overlap["decodes"], overlap["decodes_met"]),
                         (4, 1, 9, 1))
        self.assertEqual((overlap["fraction"], overlap["shared_us"]["median_us"], made["contention_cell"]), (0.25, 10.0, True))
        self.assertIn("from the dispatch of the grid of its slot to its result", overlap["rule"])
        # The same decode without the accelerated path, as a PUSCH with UCI is decoded, is no decode on the device.
        radio[7]["resident"] = False
        made = self.measured("first", radio=radio)
        self.assertEqual((made["overlap"]["overlapping"], made["overlap"]["decodes"], made["contention_cell"]), (0, 8, False))
        self.assertEqual(sp.decode_intervals([dict(radio[0], completed=False), dict(radio[1], t_dispatch_ns=0)]), [])


# ---------------------------------------------------------------- a sharing entry beside the gNB
def gnb_inner(arm, sharing="mps", phase="first", load=4):
    """The specification of an arm of the gNB, as the driver hands it to the launcher of I-05."""
    consumer = None
    if arm == "capture_only":
        consumer = run_du.consumer_spec("obs_tail", ["obs_tail", "--socket", "o3.sock"], False)
    elif arm == "concurrent":
        consumer = run_du.consumer_spec("sense_host", ["sense_overlap", "--socket", "o3.sock", "--window-phase", phase,
                                                       "--sensor-load", load], True, "consumer.ready")
    return run_du.arm_spec(arm, "du_gnb", "gnb.yml", "plan.json", None if arm == "tap_off" else "observer.json", consumer,
                           sharing)


def fake_gnb(control, calls):
    """The receiver du_gnb with the order of scripts/run_du.py: the consumer, one reading of the daemon, then the DU."""
    def launch_(inner, directory, daemon, host, base_env):
        calls.append(inner)
        processes, consumer = [], inner["consumer"]
        if consumer is not None:
            processes.append({"role": "consumer", "kind": consumer["kind"], "pid": 4242, "status": 0})
            if consumer["cuda"]:
                control.connect(4242, dict(daemon.env() if daemon is not None else {}, **consumer["env"]))
        if daemon is not None:
            daemon.inventory()
        control.connect(4100, dict(daemon.env() if daemon is not None else {}))
        processes.append({"role": "du", "kind": "du_gnb", "pid": 4100, "status": 0})
        return {"processes": processes, "problems": [], "stopped_by_the_launcher": False,
                "sharing": {"label": inner["sharing"], "verified": True, "reason": None}}

    return {sp.RECEIVER: dict(run_sharing.RECEIVERS[sp.RECEIVER], launch=launch_)}


class Sharing(unittest.TestCase):
    """An entry on the sensor's client beside the gNB is read back, or its cell is blocked."""

    @classmethod
    def setUpClass(cls):
        cls.double = module("tests/unit/test_memory_paths.py", "memory_paths_unit_double")
        cls.record = gs.load_sharing(SHARING)

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def bench(self, **offers):
        control = self.double.Control(**offers)
        daemon = run_sharing.Daemon(control, self.scratch / "pipe", self.scratch / "log", base_env={"PATH": "/usr/bin"})
        return control, daemon, []

    def parameters(self, entry):
        return {key: value for key, value in self.record["entries"][entry].items() if key != "what"}

    def launch(self, control, daemon, calls, entry, arm="concurrent"):
        inner = gnb_inner(arm, run_sharing.OUTSIDE[sp.RECEIVER] if entry == "time_slicing" else "mps")
        spec = run_sharing.arm_spec(sp.RECEIVER, entry, self.parameters(entry), arm,
                                    {"window_phase": "first", "sensor_load": 4} if arm in gs.SENSOR_ARMS else None, inner)
        return run_sharing.launch(spec, self.scratch, daemon, control, {"PATH": "/usr/bin"}, fake_gnb(control, calls))

    def test_an_entry_that_does_not_read_back_beside_the_gnb_is_a_blocked_cell_and_not_a_run(self):
        # A daemon that takes the command and keeps its default: the priority of the sensor does not read back.
        control, daemon, calls = self.bench(sets_priority=False)
        self.assertIsNone(daemon.open_cell("mps_priority", self.parameters("mps_priority")))
        records = [self.launch(control, daemon, calls, "mps_priority", arm) for arm in ds.ARMS]
        self.assertEqual([record["status"] for record in records], ["launched", "launched", "blocked"])
        self.assertEqual((records[2]["launch"], len(calls)), (None, 2))   # the sensor and its gNB were not started
        status, reason = sp.sharing_state(records)
        self.assertEqual(status, "blocked")
        self.assertIn("mps_priority concurrent: blocked: sensor_priority: the control interface was asked", reason)
        self.assertIn("where 1 was to read back", reason)
        # A release that offers the entry runs its three arms, and the sensor alone is given the setting.
        control, daemon, calls = self.bench()
        self.assertIsNone(daemon.open_cell("mps_priority", self.parameters("mps_priority")))
        records = [self.launch(control, daemon, calls, "mps_priority", arm) for arm in ds.ARMS]
        self.assertEqual(sp.sharing_state(records), ("executed", None))
        self.assertEqual(records[2]["sensor_environment"], {gs.PRIORITY_VARIABLE: "1"})
        self.assertEqual(records[2]["receiver_environment"], {})
        self.assertEqual((control.clients[4242]["priority"], control.clients[4100]["priority"]), (1, 0))
        # A launch whose setting was taken back unread is no run of the entry either, and neither is no launch.
        unread = dict(records[2], status="not_read_back", readback={"ok": False, "reason": "the limit read 100"})
        self.assertEqual(sp.sharing_state(records[:2] + [unread]),
                         ("blocked", "mps_priority concurrent: not_read_back: the limit read 100"))
        self.assertEqual(sp.sharing_state([])[0], "blocked")

    def test_every_entry_of_the_record_is_launched_on_the_gnb_through_the_launcher_of_i05(self):
        self.assertIn(sp.RECEIVER, self.record["receivers"])
        for entry in gs.ENTRIES:
            control, daemon, calls = self.bench(lists_clients="pids")
            self.assertIsNone(daemon.open_cell(entry, self.parameters(entry)), entry)
            for arm in ds.ARMS:
                made = self.launch(control, daemon, calls, entry, arm)
                self.assertEqual((made["status"], made["receiver"], made["launcher"]),
                                 ("launched", sp.RECEIVER, "scripts/run_du.py"), (entry, arm))
            # The gNB takes no setting of its own under any entry of the shipped record.
            self.assertEqual(made["receiver_environment"], {}, entry)
        # An arm of the gNB with a sensor names the overlap setting of its cell on the command of that sensor.
        with self.assertRaisesRegex(run_sharing.LaunchError, "--window-phase third --sensor-load 1"):
            run_sharing.arm_spec(sp.RECEIVER, "mps_default", {}, "concurrent", {"window_phase": "third", "sensor_load": 1},
                                 gnb_inner("concurrent"))
        with self.assertRaisesRegex(run_sharing.LaunchError, "only time_slicing starts its processes outside"):
            run_sharing.arm_spec(sp.RECEIVER, "time_slicing", {}, "tap_off", None, gnb_inner("tap_off", "mps"))


# ---------------------------------------------------------------- real time and the census
LOG = """2026-12-13T10:15:00.000100 [GNB     ] [I] Built in Release mode
2026-12-13T10:15:00.100000 [SCHED   ] [D] [     0.0] Slot decisions pci=1 t=12us (1 PDSCH, 0 PUSCHs, 0 PUCCHs, 0 attempted PDCCHs, 0 attempted UCIs):
- SSB: ssbIdx=0 crbs=[126, 146) symb=[2, 6)
- SIB1 PDSCH: rb=[0, 8) symb=[2, 14) tbs=101 mcs=5 rv=0
- DL PDCCH: rnti=0xffff type=si-rnti cs_id=0 ss_id=0 format=1_0 cce=0 al=4 dci: h_id=0
2026-12-13T10:15:00.200000 [SCHED   ] [D] [    10.3] Slot decisions pci=1 t=9us (0 PDSCHs, 0 PUSCHs, 0 PUCCHs, 1 attempted PDCCH, 0 attempted UCIs):
- CSI-RS: type=nzp crbs=[0, 272) row=1 freq=0x1 symb0=4 cdm_type=no_CDM freq_density=three scramb_id=1
- CSI-RS: type=zp crbs=[0, 272) row=1 freq=0x1 symb0=4 cdm_type=no_CDM freq_density=three
- UL PDCCH: rnti=0x1234 type=c-rnti cs_id=1 ss_id=2 format=0_1 cce=0 al=4 dci: h_id=0 ndi=1 rv=0 mcs=10 tpc=1
2026-12-13T10:15:00.300000 [SCHED   ] [D] [    10.7] Slot decisions pci=1 t=9us (0 PDSCHs, 1 PUSCH, 0 PUCCHs, 0 attempted PDCCHs, 0 attempted UCIs):
- UE PUSCH: ue=0 c-rnti=0x1234 h_id=0 rb=[10, 258) symb=[0, 14) tbs=5889 rv=0 nrtx=0 nof_layers=1
2026-12-13T10:15:00.300900 [MAC     ] [W] [    10.7] ul sdu of 12 bytes discarded
2026-12-13T10:15:00.400000 [SCHED   ] [D] [    10.8] Slot decisions pci=1 t=9us (0 PDSCHs, 1 PUSCH, 2 PUCCHs, 0 attempted PDCCHs, 0 attempted UCIs):
- UE PUSCH: ue=0 c-rnti=0x1234 h_id=1 rb=[10, 258) symb=[0, 14) tbs=5889 rv=0 nrtx=0 nof_layers=1
- PUCCH: c-rnti=0x1234 format=1 prb=[0, 1) prb2=272 symb=[0, 14) cs=0 occ=0 uci: harq_bits=0 sr=1
- PUCCH: c-rnti=0x1234 format=0 prb=[0, 1) symb=[0, 2)
- PRACH: pci=1 format=B4 nof_occasions=1 nof_preambles=64
2026-12-13T10:15:00.500000 [SCHED   ] [D] [    11.0] Slot decisions pci=1 t=9us (0 PDSCHs, 0 PUSCHs, 0 PUCCHs, 0 attempted PDCCHs, 0 attempted UCIs):
- SSB: ssbIdx=0 crbs=[126, 146) symb=[2, 6)
- SI-2 PDSCH: rb=[0, 8) symb=[2, 14) tbs=101 mcs=5 rv=0
2026-12-13T10:15:00.600000 [SCHED   ] [D] [    11.6] Slot decisions pci=1 t=9us (0 PDSCHs, 1 PUSCH, 0 PUCCHs, 0 attempted PDCCHs, 0 attempted UCIs):
- UE PUSCH: ue=0 c-rnti=0x1234 h_id=2 rb=[10, 258) symb=[0, 14) tbs=5889 rv=0 nrtx=0 nof_layers=1
- SRS: c-rnti=0x1234 symb=[13, 14) tx-comb=(n2 o=0 cs=0) c_srs=61 f_sh=0 seq_id=1 requests=[ch_mtx=1 pos=0]
2026-12-13T10:15:00.700000 [SCHED   ] [D] [    12.0] Slot decisions pci=1 t=9us (0 PDSCHs, 0 PUSCHs, 0 PUCCHs, 0 attempted PDCCHs, 0 attempted UCIs):
- SSB: ssbIdx=0 crbs=[126, 146) symb=[2, 6)
"""


class Census(unittest.TestCase):
    """What the scheduler of the pin issued, from the slot decisions of its log, beside what is staged."""

    def test_the_occasions_of_each_source_are_counted_from_the_first_to_the_last_pusch_of_a_ue(self):
        counted = sp.census(LOG, 30, 20)
        self.assertEqual((counted["slot_lines"], counted["slot_lines_not_read"], counted["entries"]), (7, 0, 16))
        # From slot 10.7 to slot 11.6: twenty slots, ten milliseconds at 30 kHz.
        self.assertEqual((counted["window"]["of"], counted["span_slots"], counted["seconds"]),
                         ("the first to the last PUSCH of a UE", 20, 0.01))
        found = {source: (item["occasions"], item["by_slot"], item["entries"]) for source, item in
                 counted["sources"].items()}
        self.assertEqual(found["pusch_dmrs"], (3, {"7": 1, "8": 1, "6": 1}, {"UE PUSCH": 3}))
        self.assertEqual(found["pucch_dmrs"], (1, {"8": 1}, {"PUCCH format 1": 1}))
        self.assertEqual(found["pdsch_dmrs"], (1, {"0": 1}, {"SI PDSCH": 1}))
        self.assertEqual(found["srs"], (1, {"6": 1}, {"SRS": 1}))
        self.assertEqual(found["ssb"], (1, {"0": 1}, {"SSB": 1}))
        for source in ("pdcch_dmrs", "csi_rs", "prs"):
            self.assertEqual(found[source][0], 0, source)
        # A PUCCH of format 0 has no DM-RS, and a PRACH occasion is no source of the axis: both are counted apart.
        self.assertEqual(counted["apart"], {"pucch_format_0": 1, "csi_rs_zero_power": 0, "prach": 1, "other": {},
                                            "outside_the_window": 7})
        self.assertEqual(counted["log_slots"], 12 * 20 + 1)

    def test_a_source_without_an_entry_is_not_placed_and_every_row_stands_beside_its_staged_entry(self):
        cell = cell_record("ota_100mhz")
        rows = sp.source_rows(sp.census(LOG, 30, 20), cell)
        self.assertEqual([row["source"] for row in rows], list(sp.SOURCES))
        by_source = {row["source"]: row for row in rows}
        self.assertEqual((by_source["pusch_dmrs"]["state"], by_source["pusch_dmrs"]["occasions_per_second"]), ("placed", 300.0))
        self.assertEqual(by_source["pusch_dmrs"]["staged"], {"slot": 7, "period_slots": 10, "occasions_per_second": 200.0,
                                                             "band": {"start_rb": 0, "blocks": 273}})
        self.assertEqual((by_source["prs"]["state"], by_source["prs"]["occasions_per_second"]), ("not_placed", None))
        self.assertIn("the scheduler of the pin places no PRS", by_source["prs"]["reason"])
        self.assertIn("did not place it under this profile", by_source["csi_rs"]["reason"])
        self.assertEqual(by_source["srs"]["example"][:22], "SRS: c-rnti=0x1234 sym")
        record = {"schema": sp.SOURCES_SCHEMA, "cells": [{"cell": "ota_100mhz", "status": "counted", "rows": rows}]}
        self.assertEqual(sp.check_sources(record, ["ota_100mhz"]), {"placed": 5, "not_placed": 3, "not_counted": 0})
        wrong = copy.deepcopy(record)
        wrong["cells"][0]["rows"][6]["reason"] = None
        with self.assertRaisesRegex(SplitProfilesError, "the source prs at ota_100mhz is placed with its occasions, or "
                                                        "not placed with its reason"):
            sp.check_sources(wrong, ["ota_100mhz"])
        with self.assertRaisesRegex(SplitProfilesError, "was not counted and says no reason"):
            sp.check_sources({"schema": sp.SOURCES_SCHEMA, "cells": [{"cell": "ota_100mhz", "status": "not_counted"}]},
                             ["ota_100mhz"])

    def test_a_log_in_another_form_is_counted_as_not_read_and_never_as_nothing_placed(self):
        other = LOG.replace("[SCHED   ] [D] [    10.7] Slot decisions pci=1 t=9us (",
                            "[SCHED   ] [D] Slot decisions pci=1 t=9us (")
        counted = sp.census(other, 30, 20)
        self.assertEqual((counted["slot_lines"], counted["slot_lines_not_read"]), (6, 1))
        self.assertEqual(counted["sources"]["pusch_dmrs"]["occasions"], 2)
        dropped = sp.census(LOG + "2026-12-13T10:15:01.000000 [SCHED   ] [E] [    12.1] Scheduler result log entry "
                                  "exceeded segment size and was dropped\n", 30, 20)
        self.assertEqual(dropped["entries_dropped_by_the_logger"], 1)
        empty = sp.census("", 30, 20)
        self.assertEqual((empty["slot_lines"], empty["span_slots"], empty["seconds"]), (0, 0, 0.0))
        self.assertTrue(all(row["state"] == "not_placed" for row in sp.source_rows(empty, cell_record("demo_20mhz"))))
        # The frame number wraps at 1024 and the span does not.
        wrap = ("2026-12-13T10:15:00.1 [SCHED   ] [D] [  1023.19] Slot decisions pci=1 t=1us (0 PDSCHs, 0 PUSCHs, 0 PUCCHs"
                "):\n- SSB: ssbIdx=0\n2026-12-13T10:15:00.2 [SCHED   ] [D] [     0.0] Slot decisions pci=1 t=1us (0 PDSCHs, "
                "0 PUSCHs, 0 PUCCHs):\n- SSB: ssbIdx=0\n")
        self.assertEqual(sp.census(wrap, 30, 20)["span_slots"], 2)
        # The profile of the census is the profile of the launch with two options of the log, and nothing else.
        profile = dg.load_profile(SECOND)
        made = sp.census_profile(profile)
        self.assertEqual(made["configuration"]["log"], dict(profile["configuration"]["log"], mac_level="debug",
                                                            broadcast_enabled=True))
        self.assertEqual({key: value for key, value in made.items() if key != "configuration"},
                         {key: value for key, value in profile.items() if key != "configuration"})
        self.assertNotIn("mac_level", profile["configuration"]["log"])
        self.assertIn("  mac_level: \"debug\"\n  broadcast_enabled: true\n", dg.arm_configuration(made, "wide", "/log"))

    def test_real_time_is_two_counts_of_the_account_and_the_log_decides_nothing(self):
        account = {"admissions": {"admitted": 2100, "late": 0}, "outcomes": {"decoded": 1800, "missing": 0}}
        kept = sp.real_time(account, LOG)
        self.assertEqual((kept["late"], kept["missing"], kept["unanswered"], kept["kept"]), (0, 0, 0, True))
        self.assertEqual(kept["log"], {"warnings": 1, "errors": 0, "first": ["MAC W: ul sdu of N bytes discarded"]})
        late = sp.real_time({"admissions": {"late": 3}, "outcomes": {"missing": 1}}, "")
        self.assertEqual((late["late"], late["missing"], late["kept"], late["log"]["warnings"]), (3, 1, False, 0))


# ---------------------------------------------------------------- the grants without a result
ORDER = ["flat", "varying", "noisy", "flat", "crc_failure", "varying", "noisy"]
PIN_LOG = """2026-12-12T04:40:01.000100 [PHY     ] [W] [   105.17] UL HARQ 3: failed to reserve buffer, HARQ already in use
2026-12-12T04:40:01.000200 [PHY     ] [W] [   300.8] Discarded uplink slot. Ignoring processing.
2026-12-12T04:40:01.000300 [SCHED   ] [D] [   105.17] Slot decisions pci=1 t=41us (0 PDSCHs, 1 PUSCHs, 0 PUCCHs)
"""


def answered(count, special=None):
    """count admitted grants of the class order, each ended as its class says but those that special names.

    special maps a sequence to the fields of its radio line. Grant 1 of a launch is three slots
    behind grant 0, at the frames and slots that its absolute slot gives, on HARQ 3.
    """
    grants, radio = [], []
    for sequence in range(count):
        line = dict(grant(sequence, 2100 + 3 * sequence), numerology=1, harq_id=3)
        made = dict(result(line), t_offer_ns=1000000 * (sequence + 1) - 400000,
                    outcome=dg.STIMULI[ORDER[sequence % len(ORDER)]]["expect"])
        made.update((special or {}).get(sequence, {}))
        grants.append(line)
        radio.append(made)
    return grants, radio


NO_RESULT = {"outcome": "missing", "reason": "no_result", "completed": False, "t_complete_ns": 0}


class Events(unittest.TestCase):
    """An admitted grant that did not end as its class says: a fault of a decode, or an event of real time."""

    def test_a_launch_in_which_every_grant_ends_as_its_class_says_has_no_event(self):
        grants, radio = answered(70)
        found = sp.grant_events(grants, radio, ORDER, 8, PIN_LOG)
        self.assertEqual((found["fault_count"], found["unanswered_count"], found["open_tail"], found["admitted"]),
                         (0, 0, 0, 70))
        self.assertEqual(sp.judge_events(found, {"stale_completions": 0}, 0.0), [])

    def test_a_grant_without_a_result_is_an_event_with_what_the_launch_holds_of_it(self):
        # Grant 5 is at the absolute slot 2115, frame 105 slot 15: the pin names frame 105 slot 17, two slots on.
        grants, radio = answered(70, {5: NO_RESULT})
        found = sp.grant_events(grants, radio, ORDER, 8, PIN_LOG)
        self.assertEqual((found["fault_count"], found["unanswered_count"], found["open_tail"]), (0, 1, 0))
        event = found["unanswered"][0]
        self.assertEqual((event["sequence"], event["class"], event["expected"], event["outcome"], event["reason"],
                          event["frame"], event["slot"], event["harq_id"], event["stage"]),
                         (5, "varying", "decoded", "missing", "no_result", 105, 15, 3, "dispatched"))
        self.assertEqual(event["pin_said"], ["[105.17] PHY W: UL HARQ 3: failed to reserve buffer, HARQ already in use"])
        self.assertEqual(event["marks_us"], {"offer_to_grid": 400.0, "grid_to_dispatch": 0.1, "dispatch_to_result": None})
        # The grant before it on its HARQ process had its result 750 us before this grid, and none was in flight.
        self.assertEqual(event["before_on_its_harq"], {"sequence": 4, "outcome": "crc_fail",
                                                       "result_before_this_grid_us": 750.0})
        self.assertEqual(event["decodes_in_flight"], 0)
        said = sp.event_said(event)
        self.assertIn("grant 5 of wide with the class varying at 105.15 on HARQ 3 ended as missing (no_result)", said)
        self.assertIn("the pin logged around its slot: [105.17] PHY W: UL HARQ 3", said)
        # A debug line of the scheduler and a warning of another slot are no lines about it.
        self.assertEqual(len(sp.pin_said(PIN_LOG)), 2)

    def test_a_process_that_was_still_in_use_is_said_as_that(self):
        grants, radio = answered(70, {4: {"t_complete_ns": 6300000}, 5: NO_RESULT})
        event = sp.grant_events(grants, radio, ORDER, 8, "")["unanswered"][0]
        self.assertEqual((event["before_on_its_harq"]["result_before_this_grid_us"], event["decodes_in_flight"]),
                         (-300.0, 1))
        said = sp.event_said(event)
        self.assertIn("its result 300 us AFTER this grid: that process was still in use", said)
        self.assertIn("1 decode(s) in flight when it was handed over", said)
        self.assertTrue(said.endswith("the pin logged no warning and no error around its slot"))

    def test_the_grants_at_the_close_of_a_run_are_open_and_no_event(self):
        grants, radio = answered(70, {66: NO_RESULT, 69: {"outcome": "canceled", "reason": "run_ended",
                                                          "completed": False}})
        found = sp.grant_events(grants, radio, ORDER, 8, "")
        self.assertEqual((found["unanswered_count"], found["open_tail"]), (0, 2))
        # The same two states before the tail are events: the run was not near its close.
        found = sp.grant_events(grants, radio, ORDER, 2, "")
        self.assertEqual((found["unanswered_count"], found["open_tail"]), (1, 1))

    def test_a_decode_that_contradicts_its_class_is_a_fault_under_every_share(self):
        grants, radio = answered(70, {7: {"outcome": "crc_fail"}, 11: {"outcome": "decoded"},
                                      12: {"outcome": "payload_mismatch"}})
        found = sp.grant_events(grants, radio, ORDER, 8, "")
        self.assertEqual((found["fault_count"], found["unanswered_count"]), (3, 0))
        self.assertEqual([(item["sequence"], item["class"], item["outcome"]) for item in found["faults"]],
                         [(7, "flat", "crc_fail"), (11, "crc_failure", "decoded"), (12, "varying", "payload_mismatch")])
        problems = sp.judge_events(found, {}, 0.5)
        self.assertEqual(len(problems), 1)
        self.assertIn("3 admitted grants did not end as their class says, first: grant 7 of wide with the class flat "
                      "ended as crc_fail, a decode that contradicts its class", problems[0])

    def test_a_result_that_the_pin_discarded_is_an_event_and_no_fault(self):
        grants, radio = answered(70, {5: {"outcome": "discarded"}})
        found = sp.grant_events(grants, radio, ORDER, 8, "")
        self.assertEqual((found["fault_count"], found["unanswered_count"], found["unanswered"][0]["outcome"]),
                         (0, 1, "discarded"))

    def test_a_launch_holds_under_the_declared_share_and_not_beyond_it(self):
        self.assertEqual([sp.allowed_unanswered(*item) for item in ((2174, 0.001), (870, 0.001), (2000, 0.001),
                                                                    (2174, 0), (0, 0.001))], [3, 1, 2, 0, 0])
        for share in (-0.1, 1, True, "0.001", None):
            with self.assertRaises(sp.SplitProfilesError):
                sp.allowed_unanswered(100, share)
        grants, radio = answered(2000, {5: NO_RESULT})
        found = sp.grant_events(grants, radio, ORDER, 8, PIN_LOG)
        self.assertEqual(sp.judge_events(found, {"stale_completions": 0, "duplicate_completions": 0}, 0.001), [])
        # Without a share one grant without a result fails the launch, as the accepted check does.
        problems = sp.judge_events(found, {}, 0)
        self.assertEqual(len(problems), 1)
        self.assertIn("1 of 2000 admitted grants did not end as their class says: they are without a result, more than "
                      "the 0 that the declared share 0 allows, first: grant 5 of wide", problems[0])
        # Three in a launch of 2000 are beyond the two that a share of 0.001 allows.
        grants, radio = answered(2000, {5: NO_RESULT, 600: NO_RESULT, 1200: NO_RESULT})
        found = sp.grant_events(grants, radio, ORDER, 8, "")
        self.assertIn("3 of 2000 admitted grants", sp.judge_events(found, {}, 0.001)[0])

    def test_the_counters_of_the_ledger_are_said_with_an_event_and_decide_nothing(self):
        # A stale result is one that came for a grant which was not waiting for it: too early, too late or of
        # another grid. Which it was is read from the kept launch, so the judgment does not rest on it.
        grants, radio = answered(2000, {5: NO_RESULT})
        found = sp.grant_events(grants, radio, ORDER, 8, "")
        for ledger in ({"stale_completions": 1, "duplicate_completions": 0}, {"duplicate_completions": 2}, {}, None):
            self.assertEqual(sp.judge_events(found, ledger, 0.001), [])
        self.assertEqual(sp.ledger_said({"stale_completions": 1, "unknown_completions": 40, "stale_reads": 0}),
                         "the ledger of the DU counted 1 stale completions, 40 unknown completions, no count of duplicate "
                         "completions, 0 stale reads")
        self.assertIn("the ledger of the DU counted 1 stale completions", sp.judge_events(found, {"stale_completions": 1}, 0)[0])

    def test_real_time_counts_the_events_beside_the_two_counts_of_the_account(self):
        account = {"admissions": {"admitted": 2000, "late": 0}, "outcomes": {"decoded": 1700, "missing": 0}}
        grants, radio = answered(2000, {5: {"outcome": "discarded"}})
        kept = sp.real_time(account, PIN_LOG, sp.grant_events(grants, radio, ORDER, 8, PIN_LOG))
        self.assertEqual((kept["late"], kept["missing"], kept["unanswered"], kept["kept"], len(kept["events"])),
                         (0, 0, 1, False, 1))
        self.assertEqual(sp.real_time(account, PIN_LOG, sp.grant_events(*answered(70), ORDER, 8, ""))["kept"], True)


class KeptLaunch(unittest.TestCase):
    """scripts/du_real_time.py reads what a launch kept and launches nothing."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.tool = module("scripts/du_real_time.py", "du_real_time_unit")

    def keep(self, name, special=None, ledger=None, log=PIN_LOG):
        launch = self.scratch / "run" / "split_profiles" / "ota_100mhz" / "sharing" / "mps_default" / name
        grants, radio = answered(700, special)
        (launch / "du").mkdir(parents=True)
        (launch / "du" / "grants.jsonl").write_text("".join(json.dumps(dict(line, schema=dg.GRANT_SCHEMA)) + "\n"
                                                            for line in grants))
        (launch / "du" / "radio.jsonl").write_text("".join(json.dumps(dict(line, schema=dg.RADIO_SCHEMA)) + "\n"
                                                           for line in radio))
        (launch / "du" / "du_run.json").write_text(json.dumps({
            "schema": dg.RUN_SCHEMA, "run_id": name, "ledger": dict({"lines": 700, "admitted": 700, "completions": 699,
                                                                     "stale_completions": 0}, **(ledger or {}))}))
        (launch / "plan.json").write_text(json.dumps({"order": ORDER}))
        if log is not None:
            (launch / "gnb.log").write_text(log)
        return launch

    def run_tool(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = self.tool.main([str(item) for item in argv])
        return status, out.getvalue() + err.getvalue()

    def test_it_prints_the_event_of_a_kept_launch_with_its_neighbours_and_the_log_of_the_pin(self):
        self.keep("third-x1/tap_off")
        self.keep("third-x1/capture_only", {5: NO_RESULT})
        self.keep("first-x4/concurrent", {7: {"outcome": "crc_fail"}}, log=None)
        out = self.scratch / "events.json"
        status, said = self.run_tool(self.scratch / "run", "--json", out, "--context", 1)
        self.assertEqual(status, 0, said)
        self.assertIn("sharing/mps_default/third-x1/capture_only\n  700 admitted grants, 0 with a decode against its "
                      "class, 1 without a result, 0 open at the close", said)
        self.assertIn("  EVENT: grant 5 of wide with the class varying at 105.15 on HARQ 3 ended as missing (no_result) "
                      "at the stage dispatched", said)
        self.assertIn("the pin logged around its slot: [105.17] PHY W: UL HARQ 3: failed to reserve buffer", said)
        self.assertIn("  ledger of the DU: lines 700, admitted 700, delivered None, dispatched None, completions 699, "
                      "stale_completions 0", said)
        # One admitted grant before it and one behind it, and the grant itself marked.
        event = said[said.index("  EVENT: "):]
        marked = [line for line in event.splitlines() if line.startswith("    >") or line.startswith("      grant")]
        self.assertEqual([line.split()[:3] for line in marked[:3]], [["grant", "4", "105.12"], [">", "grant", "5"],
                                                                     ["grant", "6", "105.18"]])
        self.assertIn("no result", marked[1])
        self.assertIn("this launch holds, and its event is recorded with its row", said)
        self.assertIn("  FAULT: grant 7 of wide with the class flat ended as crc_fail", said)
        self.assertIn("THIS LAUNCH DOES NOT HOLD: 1 admitted grants did not end as their class says", said)
        self.assertIn("(this launch kept no gnb.log)", said)
        self.assertIn("du_real_time: 3 launch(es) read, 2100 admitted grants, 1 without a result (4.76e-04 of the admitted "
                      "grants), 1 with a decode against its class, in 2 launch(es)", said)
        kept = json.loads(out.read_text())
        self.assertEqual((kept["schema"], kept["launches_read"], [len(item["unanswered"]) for item in kept["launches"]]),
                         ("du-real-time/v1", 3, [0, 1]))
        # Evidence is never overwritten, and a directory without a launch is said as that.
        self.assertEqual(self.run_tool(self.scratch / "run", "--json", out)[0], 2)
        status, said = self.run_tool(self.scratch / "nothing")
        self.assertEqual(status, 2)
        self.assertIn("no launch of the DU under", said)

    def test_one_launch_directory_is_read_alone_and_its_stale_result_is_printed_with_it(self):
        launch = self.keep("third-x1/capture_only", {5: NO_RESULT}, {"stale_completions": 1})
        status, said = self.run_tool(launch)
        self.assertEqual(status, 0, said)
        self.assertIn("completions 699, stale_completions 1,", said)
        self.assertIn("this launch holds, and its event is recorded with its row", said)
        self.assertIn("du_real_time: 1 launch(es) read", said)
        status, said = self.run_tool(launch, "--share", "0")
        self.assertIn("THIS LAUNCH DOES NOT HOLD: 1 of 700 admitted grants did not end as their class says: they are "
                      "without a result, more than the 0 that the declared share 0 allows", said)


# ---------------------------------------------------------------- the records
class Records(unittest.TestCase):
    def rows(self):
        made = []
        for path, cell in ((ACCEPTED, "demo_20mhz"), (SECOND, "ota_100mhz")):
            profile = dg.load_profile(path)
            facts = sp.check_at_cell(profile, cell_record(cell), dg.load_profile(ACCEPTED))
            made.append(sp.matrix_row(profile, facts, "executed", None, "i11-unit"))
        return made

    def matrix(self, rows):
        return {"schema": sp.MATRIX_SCHEMA, "label": sp.LABEL, "timing_label": sp.TIMING_LABEL, "graded": False,
                "rows": rows}

    def test_the_split_matrix_holds_the_monolithic_row_at_both_cells_executed_or_blocked_with_its_reason(self):
        rows = self.rows()
        cells = ["demo_20mhz", "ota_100mhz"]
        self.assertEqual(sp.check_matrix(self.matrix(rows), cells), {"executed": 2, "blocked": 0})
        self.assertEqual([(row["split"], row["timing_label"], row["label"]) for row in rows],
                         [("monolithic", "wall_clock_du_pacing", "load_only")] * 2)
        blocked = [rows[0], dict(rows[1], status="blocked", reason="12 grants came too late in the run i11-unit")]
        self.assertEqual(sp.check_matrix(self.matrix(blocked), cells), {"executed": 1, "blocked": 1})
        for wrong, said in (([rows[0]], "holds rows at \\['demo_20mhz'\\]"),
                            ([rows[1], rows[0]], "in that order and once each"),
                            ([rows[0], dict(rows[1], status="blocked")], "a blocked row carries what a run showed"),
                            ([rows[0], dict(rows[1], reason="slow")], "and an executed row no reason"),
                            ([rows[0], dict(rows[1], status="planned")], "has the status 'planned'"),
                            ([rows[0], dict(rows[1], label="window")], "and the label load_only"),
                            ([rows[0], dict(rows[1], run=None)], "names no run")):
            with self.assertRaisesRegex(SplitProfilesError, said):
                sp.check_matrix(self.matrix(wrong), cells)
        with self.assertRaisesRegex(SplitProfilesError, "grades nothing"):
            sp.check_matrix(dict(self.matrix(rows), graded=True), cells)
        with self.assertRaisesRegex(SplitProfilesError, "executed, or blocked with what a run showed"):
            sp.matrix_row(dg.load_profile(SECOND), {"allocations": {}}, "blocked", None, "i11-unit")


# ---------------------------------------------------------------- the tree
class Tree(unittest.TestCase):
    def test_the_planned_cells_of_f6_f7_and_f8_on_the_gnb_are_in_the_draft_at_both_cells(self):
        records = workshop.Records(ROOT / "experiments/infocom_ws")
        workshop.check_records(records)
        families = workshop.families_of(records.protocol)
        for name in sp.FAMILIES:
            self.assertIn(sp.INDEX, families[name]["built_in"], name)
            self.assertEqual(families[name]["at"], ["demo_20mhz", "ota_100mhz"], name)
        # The cells of this step are those of its families. A later step may launch the gNB of record in a family
        # of its own, as I-13 does in F11, and this case does not count such a cell (rule 15 of docs/dev/TESTING.md).
        gnb = [cell for cell in records.cells
               if cell["run"]["axes"]["split"] == sp.SPLIT and cell["family"] in sp.FAMILIES]
        self.assertEqual(len(gnb), 14)
        for cell in gnb:
            self.assertIn(cell["family"], sp.FAMILIES, cell["id"])
            self.assertIn(sp.INDEX, cell["built_in"], cell["id"])
            self.assertEqual((cell["set"], cell["group"], cell["labels"]), (None, None, [sp.LABEL]), cell["id"])
            self.assertNotIn("sensor_only", cell["arms"], cell["id"])
            self.assertNotIn("detection", cell["reports"], cell["id"])
        for short, cell in (("20", "demo_20mhz"), ("100", "ota_100mhz")):
            mine = {item["id"]: item for item in gnb if item["cell_profile"] == cell}
            self.assertEqual(sorted(mine), sorted([f"f6-{short}-monolithic", f"f8-{short}-monolithic"]
                                                  + [f"f7-{short}-monolithic-{entry}" for entry in gs.ENTRIES]))
            base = mine[f"f7-{short}-monolithic-mps_default"]
            self.assertIsNone(base["paired_with"])
            for entry in gs.ENTRIES[1:]:
                self.assertEqual(mine[f"f7-{short}-monolithic-{entry}"]["paired_with"], base["id"])
            self.assertEqual(mine[f"f8-{short}-monolithic"]["paired_with"], f"f8-{short}-staged")
            # The cells of a launch on the gNB are the planned cell with its entry and the two factors.
            prefix, contention = f"f7-{short}-monolithic", {"window_phase": "first", "sensor_load": 4}
            cells = gs.cells_of(base, [gs.BASE_ENTRY], [{"window_phase": "third", "sensor_load": 1},
                                                        {"window_phase": "first", "sensor_load": 1}, contention], prefix) \
                + gs.cells_of(base, list(gs.ENTRIES[1:]), [contention], prefix)
            pairs = gs.check_pairs(cells, self.record(), workshop.check_pair)
            self.assertEqual(sorted(key for _, _, key in pairs),
                             ["factor.sensor_load", "factor.window_phase"] + ["gpu_sharing"] * 4)
        # The cell that the driver of I-05 starts from is what it was.
        staged = next(cell for cell in records.cells if cell["id"] == "f7-20-mps_default")
        self.assertEqual((staged["run"]["axes"]["split"], staged["built_in"]), ("staged_harness", ["I-05"]))

    def record(self):
        return gs.load_sharing(SHARING)

    def test_the_accepted_profile_and_its_base_grant_are_not_edited_and_the_second_lies_beside_them(self):
        accepted, second = load(ACCEPTED), load(SECOND)
        self.assertEqual((accepted["cell"], accepted["carrier"]["grid_size_rb"]), ("demo_20mhz", 51))
        self.assertEqual(accepted["grant_set"]["allocations"], [{"name": "inner", "prb_start": 10, "prb_count": 24},
                                                                {"name": "wide", "prb_start": 10, "prb_count": 32}])
        self.assertEqual((second["schema"], second["profile_id"], second["cell"]),
                         (dg.PROFILE_SCHEMA, "gnb_monolithic_100", "ota_100mhz"))
        self.assertEqual(SECOND.parent, ACCEPTED.parent)
        base = load(ROOT / second["grant_set"]["base_grant"])
        first = load(ROOT / accepted["grant_set"]["base_grant"])
        differing = sorted(key for key in base if base[key] != first[key])
        self.assertEqual(differing, ["allocation", "bwp", "carrier", "grant_id", "tb"])

    def test_the_step_adds_no_native_file_and_its_gate_rebuilds_nothing(self):
        gate = load(ROOT / "experiments/infocom_ws/gates/i11.json")
        self.assertEqual((gate["index"], gate["selector"], gate["tickets"]), (sp.INDEX, sp.SELECTOR, ["S5.4"]))
        self.assertEqual((gate["build"], gate["built"], gate["deployed"]), ([], False, False))
        self.assertEqual(gate["unit"][:2], ["tests/unit/test_split_profiles.py", "tests/unit/test_split_profiles_driver.py"])
        self.assertEqual(gate["driver"]["script"], "tests/integration/split_profiles.py")
        self.assertFalse(any(name.startswith("native/") for name in NEW_FILES))
        # Neither launcher and none of the accepted readers names this step: each is called as it is.
        for relative in ("scripts/run_du.py", "scripts/run_m1.py", "src/ocudu_cuda_isac/episodes/du_grants.py",
                         "src/ocudu_cuda_isac/episodes/du_sensing.py", "tests/integration/du_grants.py",
                         "tests/integration/du_soak.py", "tests/integration/memory_paths.py"):
            text = (ROOT / relative).read_text()
            self.assertNotIn("split_profiles", text, relative)
            self.assertNotIn("gnb_monolithic_100", text, relative)

    def test_files_are_ascii_and_do_not_name_the_project(self):
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for relative in NEW_FILES:
            data = (ROOT / relative).read_bytes()
            self.assertTrue(data.isascii(), relative)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), relative)


if __name__ == "__main__":
    unittest.main()
