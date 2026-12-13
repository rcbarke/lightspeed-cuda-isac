#!/usr/bin/env python3
"""Unit gate of implementation index I-03 (Sprint 6.1, selector paired_episodes): the research sets.

The vectors of the card on the six set configurations of the tree, on their budget and on a trace
through a tracer double with a known channel. No simulator and no device: the double stands where
the accepted exporter stands, and the accepted reader of the episode contract opens what it wrote.

    python tests/unit/test_paired_episodes.py -v
"""

import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))
from ocudu_cuda_isac.episodes import cell as cells  # noqa: E402
from ocudu_cuda_isac.episodes import episode as episodes  # noqa: E402
from ocudu_cuda_isac.episodes import research_set as research  # noqa: E402
from ocudu_cuda_isac.episodes import rt_channel  # noqa: E402
from ocudu_cuda_isac.episodes.research_set import ResearchError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

if np is not None:
    import paired_episodes_double as double  # noqa: E402

NEEDS = "the tracer double writes the arrays of an episode with NumPy"
CONFIGS = ROOT / "configs/episodes"
NAMES = tuple(f"ws_{kind}_{tag}" for kind in ("pusch", "srs", "sources") for tag in ("20", "100"))
# One trajectory of each group, at positions of the list whose first episodes meet the three clutter states.
PROBE = ("ws-training-lawnmower-y8", "ws-validation-random-202-slow", "ws-held-out-random-301", "ws-reserve-random-401")
GB = 10 ** 9


def refusal(case, action):
    with case.assertRaises(ResearchError) as caught:
        action()
    return str(caught.exception)


def written(directory, name, record):
    path = Path(directory) / name
    path.write_text(json.dumps(record), encoding="ascii")
    return path


LOADED = {}


class Tree(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not LOADED:
            LOADED["sets"] = {name: research.load_set(CONFIGS / f"{name}.json") for name in NAMES}
            LOADED["budget"] = research.budget(list(LOADED["sets"].values()))
        cls.sets, cls.budget = LOADED["sets"], LOADED["budget"]
        cls.common = json.loads((CONFIGS / "ws_common.json").read_text(encoding="ascii"))
        cls.rows = {row["set_id"]: row for row in cls.budget["sets"]}


class Configurations(Tree):
    def test_six_sets_on_one_list_in_the_room_of_the_demonstration(self):
        self.assertEqual(sorted((item.kind, item.cell) for item in self.sets.values()),
                         sorted((kind, cell) for kind in research.KINDS for cell in cells.CELLS))
        self.assertEqual(len({item.common_sha256 for item in self.sets.values()}), 1)
        demonstration = json.loads((ROOT / research.DEMONSTRATION_SET).read_text(encoding="ascii"))
        self.assertEqual(research.same_room(self.common, demonstration), [])
        moved = copy.deepcopy(self.common)
        moved["endpoints"]["ue_tx_m"][0] += 0.1
        self.assertEqual(research.same_room(moved, demonstration), ["endpoints"])

    def test_what_the_demonstration_set_could_not_show_is_declared(self):
        groups = [item["group"] for item in self.common["trajectories"]]
        self.assertGreater(groups.count("training"), 5)
        self.assertEqual(set(groups), set(ws.GROUPS))
        table = research.conditions(self.common)
        self.assertEqual(len(table), 9)
        self.assertEqual(len({(item["snr_db"], item["clutter"]) for item in table}), 9)
        self.assertEqual(sorted({item["snr_db"] for item in table}), [10.0, 20.0, 30.0])
        empty = [name for name, state in self.common["clutter"].items() if not state["objects"]]
        self.assertEqual(empty, ["c0_empty"])

    def test_a_set_is_traced_on_the_slots_that_the_profile_names(self):
        for name, slots, periods, pattern in (("ws_pusch_100", [7, 8, 9], 8, "DDDDDDSUUU"), ("ws_srs_20", [7], 32, "DDDDDDSUUU"),
                                              ("ws_sources_100", [0, 1, 2, 3, 4, 8], 32, "UUUUUDSUUU")):
            item = self.sets[name]
            self.assertEqual((item.slots, item.periods, item.pattern, item.cell_pattern), (slots, periods, pattern, "DDDDDDSUUU"))
        further = self.sets["ws_sources_20"].slot_sources()
        self.assertEqual({slot: entry["cell_direction"] for slot, entry in further.items()},
                         {"0": "D", "1": "D", "2": "D", "3": "D", "4": "D", "8": "U"})
        self.assertEqual(sorted(name for entry in further.values() for name in entry["sources"]),
                         sorted(research.FURTHER_SOURCES))
        self.assertEqual(self.sets["ws_pusch_20"].base.grant_id, "demo-51prb-4rx")
        self.assertEqual(self.sets["ws_sources_100"].base.grant_id, "ota-273prb-4rx.s08")
        with tempfile.TemporaryDirectory() as temporary:
            (Path(temporary) / "ws_common.json").write_text(json.dumps(self.common), encoding="ascii")
            config = json.loads((CONFIGS / "ws_srs_20.json").read_text(encoding="ascii"))
            config["grant"] = str(CONFIGS / config["grant"])
            other = written(temporary, "slots.json", dict(config, trace={"slots": [8], "periods": 32}))
            self.assertIn("names for its sources, [7], and not on [8]", refusal(self, lambda: research.load_set(other)))
            wide = written(temporary, "grant.json", dict(config, grant=str(ROOT / "configs/grants/ota_273prb_4rx.json")))
            self.assertIn("is refused", refusal(self, lambda: research.load_set(wide)))
            part = written(temporary, "part.json", dict(config, grant=str(ROOT / "configs/grants/two_prb_offset.json")))
            self.assertIn("default grant of the cell demo_20mhz", refusal(self, lambda: research.load_set(part)))
            kind = written(temporary, "kind.json", dict(config, sources=["pusch_dmrs"]))
            self.assertIn("names the sources srs", refusal(self, lambda: research.load_set(kind)))

    def test_the_arrays_cover_the_whole_carrier_whatever_the_slot(self):
        for name, item in self.sets.items():
            schedule = item.schedule("ep-000000000000")
            h_shape, w_shape = episodes.shapes(schedule)
            facts = cells.derived(item.profile)
            self.assertEqual(h_shape[1:], [4, 1, 14, facts["subcarriers"]], name)
            self.assertEqual(len(schedule.opportunities), item.periods * len(item.slots))
            self.assertEqual(self.rows[name]["bytes_per_episode"],
                             len(schedule.opportunities) * facts["episode"]["bytes_per_opportunity"] + 3 * 128)
            self.assertEqual(sorted({opportunity.slot % 10 for opportunity in schedule.opportunities}), item.slots)

    def test_a_trajectory_has_one_group_and_every_group_is_named(self):
        with tempfile.TemporaryDirectory() as temporary:
            twice = copy.deepcopy(self.common)
            twice["trajectories"].append(dict(twice["trajectories"][0], group="held_out"))
            said = refusal(self, lambda: research.load_common(written(temporary, "twice.json", twice)))
            self.assertIn("by the groups training and held_out: a trajectory has one group", said)
            none = copy.deepcopy(self.common)
            none["trajectories"] = [item for item in none["trajectories"] if item["group"] != "reserve"]
            self.assertIn("no trajectory is assigned to the group reserve",
                          refusal(self, lambda: research.load_common(written(temporary, "none.json", none))))
            levels = copy.deepcopy(self.common)
            levels["noise"]["levels_snr_db"] = [10.0, 10.0, 30.0]
            self.assertIn("3 distinct levels", refusal(self, lambda: research.load_common(written(temporary, "n.json", levels))))


class Clutter(Tree):
    def state(self, **changes):
        clutter = copy.deepcopy(self.common["clutter"])
        clutter["c1_cabinet"]["objects"][0].update(changes)
        return clutter

    def check(self, clutter):
        return research.check_clutter(clutter, self.common["scene"], self.common["endpoints"], self.common["area"])

    def test_an_object_stands_in_the_room_outside_the_walk_and_off_the_direct_link(self):
        self.assertEqual(self.check(self.common["clutter"]), "c0_empty")
        self.assertIn("stands in the area in which the target walks",
                      refusal(self, lambda: self.check(self.state(min_m=[2.0, 5.0, 0.02], max_m=[2.5, 6.2, 1.9]))))
        self.assertIn("lies inside the room", refusal(self, lambda: self.check(self.state(max_m=[0.55, 6.2, 3.5]))))
        self.assertIn("blocks the direct link",
                      refusal(self, lambda: self.check(self.state(min_m=[3.8, 0.9, 0.5], max_m=[4.3, 1.3, 2.9]))))
        two = copy.deepcopy(self.common["clutter"])
        two["c1_cabinet"]["objects"] = []
        self.assertIn("exactly one clutter state adds nothing", refusal(self, lambda: self.check(two)))
        del two["c2_cabinet_panel"]
        self.assertIn("exactly 3 states", refusal(self, lambda: self.check(two)))

    def test_a_box_is_closed_and_its_faces_look_outward(self):
        item = {"min_m": [1.0, 2.0, 0.5], "max_m": [1.5, 3.2, 2.0]}
        corners = research.box_corners(item)
        center = [1.25, 2.6, 1.25]
        edges = {}
        for face in research.BOX_FACES:
            a, b, c = (corners[index] for index in face)
            u, v = [q - p for p, q in zip(a, b)], [q - p for p, q in zip(a, c)]
            normal = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            outward = [(p + q + r) / 3 - m for p, q, r, m in zip(a, b, c, center)]
            self.assertGreater(sum(n * o for n, o in zip(normal, outward)), 0, face)
            for first, second in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                edges[(first, second)] = edges.get((first, second), 0) + 1
        self.assertEqual(len(research.BOX_FACES), 12)
        self.assertTrue(all(edges.get((second, first)) == 1 for first, second in edges))

    def test_the_empty_state_is_the_room_of_the_exporter_and_a_state_adds_its_objects_to_it(self):
        scene, original = self.common["scene"], rt_channel.room_files
        with tempfile.TemporaryDirectory() as temporary:
            plain = rt_channel.room_files(Path(temporary) / "plain", scene)
            with research.clutter_room([]):
                self.assertIs(rt_channel.room_files, original)
            objects = self.common["clutter"]["c2_cabinet_panel"]["objects"]
            with research.clutter_room(objects):
                self.assertIsNot(rt_channel.room_files, original)
                made = rt_channel.room_files(Path(temporary) / "made", scene)
            self.assertIs(rt_channel.room_files, original)
            self.assertEqual({name: value for name, value in made.items() if name in plain and name != "scene.xml"},
                             {name: value for name, value in plain.items() if name != "scene.xml"})
            self.assertEqual(sorted(set(made) - set(plain)),
                             ["meshes/clutter-cabinet-east.ply", "meshes/clutter-panel-north.ply"])
            text = (Path(temporary) / "made" / "scene.xml").read_text(encoding="ascii")
            self.assertEqual(text.count('<bsdf type="itu-radio-material" id="mat-clutter-metal">'), 1)
            self.assertEqual(text.count('<ref id="mat-clutter-metal" name="bsdf"/>'), 2)
            self.assertTrue(text.endswith("</scene>\n"))
            mesh = (Path(temporary) / "made" / "meshes" / "clutter-panel-north.ply").read_text(encoding="ascii").split("\n")
            self.assertEqual((mesh[2], mesh[6], len(mesh)), ("element vertex 8", "element face 12", 9 + 8 + 12 + 1))
        item = self.sets["ws_pusch_20"]
        self.assertNotIn("clutter", item.tracer_config("c0_empty")["scene"])
        self.assertEqual(item.tracer_config("c1_cabinet")["scene"]["clutter"]["state"], "c1_cabinet")


class Plans(Tree):
    def test_every_open_group_of_every_set_holds_the_nine_conditions(self):
        for name, item in self.sets.items():
            plans = research.plan(item)
            self.assertEqual(len({entry["episode_id"] for entry in plans}), len(plans))
            for group in ws.OPEN_GROUPS:
                seen = {entry["condition"]["index"] for entry in plans if entry["group"] == group}
                self.assertEqual(seen, set(range(9)), (name, group))
            for entry in plans:
                self.assertEqual(entry["noise"]["snr_db"], entry["condition"]["snr_db"])
            self.assertEqual(len({entry["noise"]["seed"] for entry in plans}), len(plans))

    def test_an_episode_of_one_cell_is_paired_with_the_same_walk_at_the_other(self):
        for kind in research.KINDS:
            narrow, wide = (research.plan(self.sets[f"ws_{kind}_{tag}"]) for tag in ("20", "100"))
            self.assertEqual([(a["pair_key"], a["condition"], a["walk_start_s"], a["motion"]) for a in narrow],
                             [(b["pair_key"], b["condition"], b["walk_start_s"], b["motion"]) for b in wide])
            self.assertFalse({a["episode_id"] for a in narrow} & {b["episode_id"] for b in wide})
        self.assertFalse({a["pair_key"] for a in research.plan(self.sets["ws_pusch_20"])}
                         & {b["pair_key"] for b in research.plan(self.sets["ws_srs_20"])})

    def test_a_probe_keeps_the_conditions_of_the_set_under_a_name_of_its_own(self):
        item = self.sets["ws_srs_100"]
        probe = item.subset(PROBE, 2)
        whole = {(entry["trajectory"], entry["index"]): entry["condition"] for entry in research.plan(item)}
        plans = research.plan(probe)
        self.assertEqual((probe.set_id, probe.probe_of, len(plans)), ("ws_srs_100-probe", "ws_srs_100", 4))
        self.assertEqual([entry["condition"] for entry in plans], [whole[(name, 0)] for name in PROBE])
        self.assertFalse({entry["episode_id"] for entry in plans} & {entry["episode_id"] for entry in research.plan(item)})
        self.assertIn("a trajectory of every group", refusal(self, lambda: item.subset(PROBE[:2], 2)))


class Budget(Tree):
    def test_the_six_sets_fit_the_default_bound_and_no_trajectory_is_cut(self):
        total = self.budget["total"]
        self.assertEqual((total["episodes"], total["opportunities"], total["cut_trajectories"]), (2300, 111808, 0))
        self.assertLessEqual(total["bytes"], research.DEFAULT_BOUND_BYTES)
        self.assertEqual(total["bytes"], sum(row["bytes"] for row in self.budget["sets"]))
        self.assertEqual(self.rows["ws_pusch_100"]["episodes"], {"training": 360, "validation": 144, "held_out": 72, "reserve": 36})
        self.assertEqual(self.rows["ws_pusch_100"]["bytes_per_opportunity"], 4402960)
        for row in self.budget["sets"]:
            self.assertGreaterEqual(row["training_coverage"]["fraction"], row["training_coverage"]["minimum_fraction"])
            self.assertEqual(row["target_present_runs"], row["target_absent_runs"])
            self.assertNotIn("time", row)
        self.assertIsNone(total["hours_one_process"])

    def test_each_chain_states_its_validation_negatives_and_the_target_they_resolve(self):
        by = {(row["set_id"], entry["label"]): entry for row in self.budget["sets"] for entry in row["negatives"]}
        self.assertEqual(by[("ws_pusch_20", "cusense_like")]["eligible_validation_negatives"], 144 * 8)
        self.assertTrue(by[("ws_pusch_100", "delay_doppler")]["operating_point"]["meets"])
        self.assertEqual(by[("ws_srs_100", "delay_doppler")]["eligible_validation_negatives"], 128 * 4)
        self.assertTrue(by[("ws_srs_100", "delay_doppler")]["operating_point"]["meets"])
        released = by[("ws_srs_100", "aerial_isac_sdk")]
        self.assertEqual((released["unit"], released["eligible_validation_negatives"]), ("episode", 128))
        self.assertAlmostEqual(released["operating_point"]["resolved_target"], 5 / 128)
        further = by[("ws_sources_20", "delay_doppler")]
        self.assertEqual((further["per"], further["eligible_validation_negatives"]), ("source", 36 * 4))
        self.assertEqual(len(self.budget["operating_point"]["below_target"]), 4)
        self.assertEqual(self.budget["operating_point"]["needed"], 500)

    def test_a_measured_time_changes_the_estimate_and_not_the_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            timed = research.budget(list(self.sets.values()), timing={name: 0.2 for name in NAMES}, data_root=temporary)
        self.assertEqual(timed["plan_sha256"], self.budget["plan_sha256"])
        self.assertAlmostEqual(timed["total"]["hours_one_process"], 111808 * 0.2 / 3600)
        self.assertIn("measured by the probe", timed["sets"][0]["time"]["basis"])
        self.assertIn("fits_free_disk", timed["host"])
        declared = research.budget(list(self.sets.values()), declared_seconds={"demo_20mhz": 0.25, "ota_100mhz": 0.4})
        self.assertIn("not measured", declared["sets"][0]["time"]["basis"])
        self.assertEqual(declared["plan_sha256"], self.budget["plan_sha256"])
        changed = copy.copy(self.sets["ws_srs_20"])
        changed.config = dict(changed.config, min_training_coverage=0.05)
        changed.config_sha256 = research.sha256_of(changed.config)
        other = research.budget([changed if item.set_id == "ws_srs_20" else item for item in self.sets.values()])
        self.assertNotEqual(other["plan_sha256"], self.budget["plan_sha256"])

    def test_a_budget_over_its_bound_is_cut_by_trajectories_at_the_wide_cell_first(self):
        cut = research.budget(list(self.sets.values()), bound_bytes=250 * GB)
        self.assertLessEqual(cut["total"]["bytes"], 250 * GB)
        self.assertGreater(cut["total"]["cut_trajectories"], 0)
        owner = {item["id"]: item["group"] for item in self.common["trajectories"]}
        for row in cut["sets"]:
            if row["cell"] == "demo_20mhz":
                self.assertEqual(row["excluded_trajectories"], [], "the wide cell is cut first")
            self.assertTrue(all(owner[name] != "reserve" for name in row["excluded_trajectories"]))
            self.assertTrue(all(row["trajectories"][group] for group in ws.GROUPS))
            self.assertEqual(row["episodes"]["reserve"], self.rows[row["set_id"]]["episodes"]["reserve"])
            self.assertEqual(row["pairs"], row["episodes_total"])
        self.assertTrue(cut["sets"][-1]["excluded_trajectories"], "the largest set of the wide cell gives first")
        self.assertNotEqual(cut["plan_sha256"], self.budget["plan_sha256"])
        self.assertIn("do not fit", refusal(self, lambda: research.budget(list(self.sets.values()), bound_bytes=40 * GB)))

    def test_the_trace_starts_with_the_recorded_approval_of_this_budget_only(self):
        approval = research.approve(self.budget, "A Reviewer", "reviewed")
        self.assertEqual(approval["plan_sha256"], self.budget["plan_sha256"])
        self.assertIs(research.check_approval(approval, self.budget), approval)
        self.assertEqual(research.excluded_of(approval, "ws_pusch_20"), ())
        cut = research.budget(list(self.sets.values()), bound_bytes=250 * GB)
        said = refusal(self, lambda: research.check_approval(approval, cut))
        self.assertIn("A changed budget is reviewed and approved again", said)
        edited = copy.deepcopy(self.budget)
        edited["sets"][0]["episodes"]["training"] = 1
        self.assertIn("edited after it was written", refusal(self, lambda: research.approve(edited, "A Reviewer")))
        over = copy.deepcopy(self.budget)
        over["total"]["within_bytes"] = False
        self.assertIn("over its bound is not approved", refusal(self, lambda: research.approve(over, "A Reviewer")))
        self.assertIn("names who approved", refusal(self, lambda: research.approve(self.budget, " ")))
        self.assertIn("is no research-set-approval/v1 record", refusal(self, lambda: research.check_approval({}, self.budget)))


@unittest.skipIf(np is None, NEEDS)
class Trace(Tree):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.out = Path(cls.temporary.name)
        cls.probe = cls.sets["ws_pusch_20"].subset(PROBE, 1)
        cls.manifest = research.trace_set(cls.probe, cls.out / "set", "double", tracer_factory=double.factory())
        cls.further = cls.sets["ws_sources_20"].subset(PROBE, 1)
        cls.further_manifest = research.trace_set(cls.further, cls.out / "further", "double",
                                                  tracer_factory=double.factory())
        cls.protocol = ws.load_json(ROOT / "experiments/infocom_ws" / ws.PROTOCOL_FILE)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_a_traced_set_holds_matched_pairs_that_the_accepted_reader_opens(self):
        manifest, facts = research.verify_set(self.out / "set")
        self.assertEqual(manifest["counts"]["by_group"], {group: 1 for group in ws.GROUPS})
        self.assertEqual((facts["episodes"], facts["files"]), (4, 16))
        self.assertEqual(manifest["counts"]["bytes"], 4 * research.episode_bytes(self.probe, self.probe.schedule("x")))
        self.assertFalse((self.out / ("set" + research.PARTIAL)).exists())
        for row in manifest["episodes"]:
            entry = episodes.open_episode(self.out / "set" / row["directory"])
            labels = entry.manifest["labels"]
            self.assertEqual((labels["group"], labels["condition"], labels["pair_key"], labels["probe_of"]),
                             (row["group"], row["condition"], row["pair_key"], "ws_pusch_20"))
            self.assertEqual(entry.manifest["noise"]["snr_db"], row["condition"]["snr_db"])
            self.assertEqual([case["w"] for case in entry.manifest["cases"]], ["w.npy", "w.npy"])
            self.assertEqual(entry.manifest["schedule"]["tdd"], {"pattern": "DDDDDDSUUU", "ul_slots": [7, 8, 9]})
            self.assertNotEqual(row["files"]["a_h.npy"]["sha256"], row["files"]["b_h.npy"]["sha256"])

    def test_the_known_channel_of_the_double_is_what_the_files_hold(self):
        row = self.manifest["episodes"][0]
        entry = episodes.open_episode(self.out / "set" / row["directory"])
        # 250 kHz is no whole number of subcarriers of 30 kHz, so the vector of the card is taken at 25 steps, 750 kHz.
        first, later = entry.echo(0, 0, 2, 100), entry.echo(0, 0, 2, 125)
        turned = np.angle(later * np.conj(first))
        self.assertAlmostEqual(turned, math.remainder(-2 * math.pi * 750e3 * double.TAU_ECHO, 2 * math.pi), places=3)
        interval = entry.time_s(1, 2) - entry.time_s(0, 2)
        advanced = np.angle(entry.echo(1, 0, 2, 100) * np.conj(entry.echo(0, 0, 2, 100)))
        self.assertAlmostEqual(advanced, math.remainder(2 * math.pi * double.DOPPLER * interval, 2 * math.pi), places=3)
        self.assertAlmostEqual(abs(first), double.ECHO, places=6)

    def test_a_clutter_state_changes_both_members_of_a_pair_alike(self):
        amplitudes = {}
        for row in self.manifest["episodes"]:
            entry = episodes.open_episode(self.out / "set" / row["directory"])
            amplitudes.setdefault(row["condition"]["clutter"], set()).add(round(abs(entry.h("a", 0, 0, 0, 0)), 9))
            self.assertAlmostEqual(abs(entry.echo(0, 1, 5, 7)), double.ECHO, places=6)
        self.assertEqual(sorted(amplitudes), sorted(self.common["clutter"]))
        self.assertEqual(len({next(iter(value)) for value in amplitudes.values()}), 3)
        built = [tracer for tracer in double.DoubleTracer.built if tracer.research_set is self.probe]
        self.assertEqual([tracer.state for tracer in built], list(self.common["clutter"]))
        self.assertTrue(all(tracer.closed for tracer in built))

    def test_a_set_of_the_further_sources_is_traced_on_their_slots_and_says_so(self):
        row = self.further_manifest["episodes"][0]
        entry = episodes.open_episode(self.out / "further" / row["directory"])
        self.assertEqual([opportunity.slot for opportunity in entry.schedule.opportunities], [0, 1, 2, 3, 4, 8])
        self.assertEqual(entry.manifest["schedule"]["tdd"], {"pattern": "UUUUUDSUUU", "ul_slots": [0, 1, 2, 3, 4, 8]})
        trace = entry.manifest["labels"]["trace"]
        self.assertEqual((trace["cell_pattern"], trace["slots"]["0"]), ("DDDDDDSUUU", {"sources": ["ssb"], "cell_direction": "D"}))
        self.assertEqual(entry.h_shape, [6, 4, 1, 14, 612])
        self.assertEqual(self.further_manifest["trace_schedule"]["base_grant"], "demo-51prb-4rx.s08")

    def test_a_trace_that_was_cut_short_continues_and_a_set_is_never_overwritten(self):
        target = self.out / "again"
        with self.assertRaises(KeyboardInterrupt):
            research.trace_set(self.probe, target, "double", tracer_factory=double.factory(stop_after=2))
        partial = target.with_name("again" + research.PARTIAL)
        self.assertFalse(target.exists())
        self.assertEqual(len(list((partial / "episodes").glob("ep-*/manifest.json"))), 2)
        self.assertFalse((partial / "trace.lock").exists())
        (partial / "episodes" / "tmpleftover").mkdir()
        manifest = research.trace_set(self.probe, target, "double", tracer_factory=double.factory())
        self.assertEqual((manifest["trace"]["episodes_traced"], manifest["trace"]["episodes_kept_from_an_earlier_start"]),
                         (2, 2))
        self.assertFalse(partial.exists())
        self.assertEqual(sorted(path.name for path in (target / "episodes").iterdir()),
                         sorted(row["episode_id"] for row in manifest["episodes"]))
        self.assertEqual([row["files"] for row in manifest["episodes"]], [row["files"] for row in self.manifest["episodes"]])
        self.assertIn("never overwritten",
                      refusal(self, lambda: research.trace_set(self.probe, target, "double", tracer_factory=double.factory())))

    def test_one_trace_of_a_set_at_a_time(self):
        target = self.out / "held"
        partial = target.with_name("held" + research.PARTIAL)
        (partial / "episodes").mkdir(parents=True)
        (partial / "trace.lock").write_text(f"{os.getpid()} this-host\n", encoding="ascii")
        said = refusal(self, lambda: research.trace_set(self.probe, target, "double", tracer_factory=double.factory()))
        self.assertIn(f"another trace of this set runs on this host, process {os.getpid()}", said)
        (partial / "trace.lock").write_text("not-a-process\n", encoding="ascii")
        research.trace_set(self.probe, target, "double", tracer_factory=double.factory())
        self.assertTrue((target / "manifest.json").is_file())

    def test_a_changed_byte_a_moved_episode_and_a_changed_assignment_are_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "set"
            shutil.copytree(self.out / "set", copied)
            row = self.manifest["episodes"][1]
            target = copied / row["directory"] / "b_h.npy"
            data = bytearray(target.read_bytes())
            data[4096] ^= 1
            target.write_bytes(bytes(data))
            said = refusal(self, lambda: research.verify_set(copied))
            self.assertIn(f"b_h.npy of episode {row['episode_id']} differs from the size or hash", said)
            data[4096] ^= 1
            target.write_bytes(bytes(data))
            research.verify_set(copied)
            manifest = json.loads((copied / "manifest.json").read_text(encoding="ascii"))
            moved = copy.deepcopy(manifest)
            moved["episodes"][0]["group"] = "validation"
            (copied / "manifest.json").write_text(json.dumps(moved), encoding="ascii")
            self.assertIn("is not in the group of its trajectory", refusal(self, lambda: research.load_manifest(copied)))
            regrouped = copy.deepcopy(manifest)
            regrouped["common"]["trajectories"][0]["group"] = "validation"
            (copied / "manifest.json").write_text(json.dumps(regrouped), encoding="ascii")
            self.assertIn("not a partition", refusal(self, lambda: research.load_manifest(copied)))
            turned = copy.deepcopy(manifest)
            turned["episodes"].reverse()
            (copied / "manifest.json").write_text(json.dumps(turned), encoding="ascii")
            self.assertEqual(research.load_manifest(copied)["counts"], manifest["counts"])

    def test_a_reader_opens_held_out_under_the_frozen_protocol_only_and_reserve_never(self):
        manifest = self.manifest
        self.assertEqual(len(research.rows_of(manifest, "training", self.protocol)), 1)
        self.assertEqual(len(research.rows_of(manifest, "validation", self.protocol)), 1)
        # The vectors of a draft are held on the draft of the record, which the freeze of I-15 seals in the tree.
        draft = ws.draft_of(self.protocol)
        self.assertIn("read only under the frozen protocol", refusal(self, lambda: research.rows_of(manifest, "held_out",
                                                                                                    draft)))
        self.assertIn("read by no run of protocol version 1", refusal(self, lambda: research.rows_of(manifest, "reserve",
                                                                                                     draft)))
        sealed = copy.deepcopy(draft)
        sealed["status"] = "frozen"
        sealed["seal"] = {"sha256": ws.protocol_sha256(sealed)}
        self.assertIn("names the frozen protocol by its hash", refusal(self, lambda: research.rows_of(manifest, "held_out",
                                                                                                      sealed)))
        self.assertEqual(len(research.rows_of(manifest, "held_out", sealed, sealed["seal"]["sha256"])), 1)
        self.assertIn("read by no run of protocol version 1",
                      refusal(self, lambda: research.rows_of(manifest, "reserve", sealed, sealed["seal"]["sha256"])))

    def test_the_index_and_the_parameter_table_state_what_was_traced(self):
        found = {}
        for name in ("set", "further"):
            manifest, facts = research.verify_set(self.out / name)
            found[manifest["set_id"]] = (self.out / name, manifest, facts)
        index = research.episode_index(found)
        self.assertEqual(index["total"], {"sets": 2, "episodes": 8, "opportunities": 4 * 3 + 4 * 6,
                                          "bytes": sum(item[1]["counts"]["bytes"] for item in found.values())})
        listed = index["sets"]["ws_pusch_20-probe"]
        self.assertEqual(listed["axes"]["h"], ["opportunity", "rx_port", "tx_port", "symbol", "subcarrier"])
        self.assertEqual(listed["sha256"], research.file_sha256(self.out / "set" / "manifest.json"))
        record = research.parameters(list(self.sets.values()))
        names = [row[0] for row in record["rows"]]
        for wanted in ("Scene", "Materials (ITU-R P.2040)", "Receiver (gNB)", "Target", "Solver", "Trajectories",
                       "Clutter states", "Noise", "Set ws_sources_100"):
            self.assertIn(wanted, names)
        table = research.parameters_markdown(record)
        self.assertEqual(len(table.strip().split("\n")), 2 + len(record["rows"]))
        self.assertTrue(table.isascii())


if __name__ == "__main__":
    unittest.main()
