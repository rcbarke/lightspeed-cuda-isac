#!/usr/bin/env python3
"""Unit gate of implementation index I-14 for the replay under allocation patterns: python tests/unit/test_allocation_patterns.py -v

An allocation pattern becomes grants, store entries and the plans of a replay
(ocudu_cuda_isac.episodes.allocation), and the records of that replay become histories and
samples (ocudu_cuda_isac.episodes.context_matrix). The grant is the real one of the cell
demo_20mhz, 51 blocks and four receive ports, and the entries are a small episode set that the
double of Sprint 3.4 writes with its analytic model. The fixture adapter and the receiver are
the stand-ins of tests/unit/causal_encoders_double.py: the adapter is a function, and a record
is written for every granted opportunity of a plan.

Values that can be worked out by hand: the region inner is 288 subcarriers from subcarrier 120
with 144 pilots on a DM-RS symbol; its transport block is 4,608 bits; a pattern that leaves out
the second slot of a burst grants four of the six opportunities of a two-period entry; and a
record that lies one block too far is found and named.

NumPy is needed.
"""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if np is not None:
    from ocudu_cuda_isac.episodes import allocation  # noqa: E402
    from ocudu_cuda_isac.episodes import context_matrix as evaluator  # noqa: E402
    from ocudu_cuda_isac.episodes import episode_set as sets  # noqa: E402
    from ocudu_cuda_isac.episodes import grant as grants  # noqa: E402
    from ocudu_cuda_isac.episodes import presence_head  # noqa: E402
    from ocudu_cuda_isac.episodes.allocation import AllocationError  # noqa: E402
    from ocudu_cuda_isac.episodes.context_matrix import ContextMatrixError  # noqa: E402
    from ocudu_cuda_isac.evaluation import context_matrix as cm  # noqa: E402
    from ocudu_cuda_isac.sensing import causal  # noqa: E402
    import causal_encoders_double as double  # noqa: E402
    import presence_head_double as set_double  # noqa: E402

NEEDS = "the replay under allocation patterns is NumPy and PyTorch"
CELL = "demo_20mhz"
STUDY = ROOT / "experiments/infocom_ws/allocation/context.json"
DRAFT = {"protocol": "W", "version": 1, "status": "draft"}
RINGS = {name: {"stream": name, "window_records": 3, "burst_records": 3, "slots": 8, "wait": "wait",
                "attach_timeout_ms": 30000, "drain_ms": 5000} for name in ("o2", "o3")}
ESTIMATE = {"copy_stream": "producer", "landing": "slot", "timeout_us": 2000}


def study_of():
    return json.loads(STUDY.read_text(encoding="ascii"))


@unittest.skipIf(np is None, NEEDS)
class GrantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = study_of()
        cls.base = double.base_grant()
        cls.ranges = cls.study["ranges"][CELL]

    def test_the_grant_of_the_region_inner_is_288_subcarriers_from_120_with_144_pilots_per_symbol(self):
        inner = allocation.range_grant(self.base, "inner", self.ranges["inner"])
        symbols = len(inner.dmrs["symbols"])
        self.assertEqual((inner.grant_id, inner.prb_start, inner.prb_count), ("demo-51prb-4rx.inner", 10, 24))
        self.assertEqual((inner.subcarrier_start, inner.subcarrier_count), (120, 288))
        self.assertEqual((len(inner.pilot_index) // symbols, len(self.base.pilot_index) // symbols), (144, 306))
        self.assertEqual({k for _, k in inner.pilot_index}, set(range(120, 408, 2)))
        facts = allocation.grant_facts(inner, "inner", inner.slot)
        self.assertEqual({key: facts[key] for key in ("first_block", "blocks", "first_subcarrier", "subcarriers",
                                                      "pilots_per_dmrs_symbol")}, cm.placement(self.ranges["inner"]))
        # The range full is the grant of the entries itself: no other record is made for it.
        self.assertIs(allocation.range_grant(self.base, "full", self.ranges["full"]), self.base)

    def test_each_range_carries_a_transport_block_of_its_own_size_generated_from_its_name(self):
        sizes = {name: allocation.range_grant(self.base, name, item).tbs_bits for name, item in self.ranges.items()}
        self.assertEqual(sizes, {"full": 9736, "inner": 4608, "low": 4736, "high": 4992, "narrow": 2280})
        inner = allocation.range_grant(self.base, "inner", self.ranges["inner"])
        self.assertEqual(inner.tb, grants.generated_block("demo-51prb-4rx.inner", 576))
        self.assertEqual(inner.tb, allocation.range_grant(self.base, "inner", self.ranges["inner"]).tb)
        # Everything but the allocation, the identifier and the block is the grant of the entries.
        mine, theirs = inner.record(), self.base.record()
        for record in (mine, theirs):
            for key in ("grant_id", "allocation", "tb"):
                record.pop(key)
        self.assertEqual(mine, theirs)
        wide = allocation.range_grant(grants.load(ROOT / "configs/grants/ota_273prb_4rx.json"), "inner",
                                      self.study["ranges"]["ota_100mhz"]["inner"])
        self.assertEqual((wide.subcarrier_start, wide.subcarrier_count, wide.tbs_bits, wide.derived()["codeblocks"]),
                         (120, 1536, 24576, 3))

    def test_the_grant_of_a_range_in_every_slot_of_the_frame_is_the_grant_of_a_slot_as_sprint_2_2_forms_it(self):
        slots = [7, 8, 9, 17, 18, 19]
        made = allocation.slot_grants(self.base, self.ranges, slots)
        self.assertEqual(len(made), 30)
        self.assertEqual(made[("inner", 7)].grant_id, "demo-51prb-4rx.inner")
        self.assertEqual(made[("inner", 18)].grant_id, "demo-51prb-4rx.inner.s18")
        self.assertEqual(made[("full", 9)].grant_id, "demo-51prb-4rx.s09")
        self.assertEqual({grant.tb for (name, _), grant in made.items() if name == "narrow"}, {made[("narrow", 7)].tb})
        self.assertEqual((made[("low", 17)].slot, made[("low", 17)].subcarrier_count), (17, 300))
        # The pilots of a slot depend on the slot: two slots of one range differ in them and share their data elements.
        first, other = made[("inner", 7)], made[("inner", 8)]
        self.assertEqual(first.data_index, other.data_index)
        self.assertNotEqual(first.pilot_reference, other.pilot_reference)

    def test_a_range_that_is_not_the_allocation_of_the_entries_or_leaves_the_carrier_is_refused(self):
        with self.assertRaises(AllocationError) as caught:
            allocation.range_grant(self.base, "full", {"first_block": 0, "blocks": 50})
        self.assertIn("the grant of the entries holds 0 to 50", str(caught.exception))
        with self.assertRaises(AllocationError) as caught:
            allocation.range_grant(self.base, "inner", {"first_block": 40, "blocks": 24})
        self.assertIn("the range inner gives no legal grant", str(caught.exception))
        with self.assertRaises(AllocationError):
            allocation.slot_grants(self.base, {"inner": self.ranges["inner"]}, [25])
        with self.assertRaises(AllocationError):
            allocation.range_grant(self.base.record(), "inner", self.ranges["inner"])


@unittest.skipIf(np is None, NEEDS)
class ReplayTests(unittest.TestCase):
    """The stores of every range, and the plans and the records of a small set under the patterns of the study."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.study = study_of()
        cls.patterns = cm.patterns_of(cls.study)
        cls.ranges = cls.study["ranges"][CELL]
        config = set_double.set_config(cls.root / "set.json", double.BASE_GRANT,
                                       set_double.trajectories(2, 1, 1, periods=2))
        set_double.analytic_set(config, cls.root / "set")
        cls.set = sets.open_set(cls.root / "set")
        cls.table = presence_head.split_table(cls.set)
        entry = cls.set.episodes("training")[0]
        cls.base, cls.schedule = entry.schedule.base, entry.schedule
        cls.slots = sorted({item.slot for item in entry.schedule.opportunities})
        cls.calls = []

        def adapter(grant, request, native):
            cls.calls.append(grant.grant_id)
            return double.adapter(grant, request, native)
        cls.adapter = staticmethod(adapter)
        cls.stores = allocation.realize_stores(cls.base, cls.ranges, cls.slots, cls.root / "grants", adapter)
        cls.held = allocation.grants_record(CELL, cls.base, cls.ranges, cls.slots, cls.stores)
        cls.placed = allocation.by_place(cls.held)
        cls.bindings = {grant_id: double.store_of(grant, cls.root / "stores" / grant_id / "store")
                        for grant_id, grant in entry.schedule.grants.items()}
        cls.spec = double.small_spec(subcarriers=612, rx=4)
        cls.symbols = tuple(cls.base.dmrs["symbols"])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def entries(self, group):
        return [row for row in self.table["episodes"] if row["group"] == group]

    def plan(self, name, pattern, group="training"):
        return allocation.write_plans(f"unit-{name}", [row["directory"] for row in self.entries(group)],
                                      self.patterns[pattern], CELL, self.placed, self.root / "plans" / name, RINGS, ESTIMATE,
                                      bindings=self.bindings)

    def records(self, channel, fault=None, seed=3):
        generator = np.random.Generator(np.random.PCG64(seed))
        return double.records_of_channel(generator, channel, self.held, 4, self.symbols, fault)

    def test_every_range_but_full_has_a_store_in_every_slot_with_the_grid_of_the_adapter(self):
        self.assertEqual(self.slots, [7, 8, 9, 17, 18, 19])
        self.assertEqual(len(self.stores), 24)
        self.assertEqual(sorted(self.placed), sorted((name, slot) for name in ("inner", "low", "high", "narrow")
                                                     for slot in self.slots))
        self.assertEqual(sorted(self.calls), sorted(self.stores))
        for grant_id, facts in self.stores.items():
            store = grants.open_store(facts["store"])
            self.assertEqual((store.grant.grant_id, store.manifest["files"]["x.npy"]["sha256"]), (grant_id, facts["x_sha256"]))
            place = cm.placement(self.ranges[facts["range"]])
            self.assertEqual((facts["first_subcarrier"], facts["subcarriers"], facts["pilots_per_dmrs_symbol"]),
                             (place["first_subcarrier"], place["subcarriers"], place["pilots_per_dmrs_symbol"]))
            self.assertTrue((Path(facts["store"]).parent / "request" / "grant.json").is_file())
        self.assertEqual((self.held["schema"], self.held["base_grant"], len(self.held["set_grants"])),
                         ("allocation-grants/v1", "demo-51prb-4rx", 6))
        self.assertEqual(self.held["ranges"]["inner"], {"first_block": 10, "blocks": 24, "first_subcarrier": 120,
                                                        "subcarriers": 288, "pilots_per_dmrs_symbol": 144})
        # A store that is whole is opened and not made again.
        before = len(self.calls)
        again = allocation.realize_stores(self.base, self.ranges, self.slots, self.root / "grants", self.adapter)
        self.assertEqual((again, len(self.calls)), (self.stores, before))

    def test_a_grid_that_is_not_the_grant_is_no_store(self):
        def wrong(grant, request, native):
            values, provenance, facts = double.adapter(grant, request, native)
            symbol, k = grant.pilot_index[0]
            values[symbol * grant.grid_subcarriers + k] = 0j
            return values, provenance, facts

        with self.assertRaises(AllocationError) as caught:
            allocation.realize_stores(self.base, {"narrow": self.ranges["narrow"]}, [7], self.root / "wrong", wrong)
        said = str(caught.exception)
        self.assertIn("the grant demo-51prb-4rx.narrow has no usable store entry", said)
        self.assertIn("differs from the grant's resource elements", said)
        self.assertFalse((self.root / "wrong" / "demo-51prb-4rx.narrow" / "store").exists())
        # What the failed attempt left is set aside by the next one, which succeeds.
        made = allocation.realize_stores(self.base, {"narrow": self.ranges["narrow"]}, [7], self.root / "wrong",
                                         double.adapter)
        self.assertEqual(list(made), ["demo-51prb-4rx.narrow"])
        self.assertTrue((self.root / "wrong" / "demo-51prb-4rx.narrow" / "request.interrupted-1").is_dir())

    def test_the_plan_of_a_pattern_gives_every_granted_opportunity_the_grant_of_its_range_in_its_slot(self):
        channel, plan = self.plan("full-inner", "full_inner")
        self.assertEqual(len(channel["opportunities"]), 2 * 2 * 6)
        first = [item["grant_id"] for item in channel["opportunities"][:6]]
        self.assertEqual(first, ["demo-51prb-4rx", "demo-51prb-4rx.inner.s08", "demo-51prb-4rx.s09",
                                 "demo-51prb-4rx.inner.s17", "demo-51prb-4rx.s18", "demo-51prb-4rx.inner.s19"])
        self.assertEqual(len(channel["grants"]), 6)
        for name in (allocation.CHANNEL_PLAN, allocation.REPLAY_PLAN, allocation.PLAN):
            self.assertTrue((self.root / "plans" / "full-inner" / name).is_file(), name)
        replay = json.loads((self.root / "plans" / "full-inner" / allocation.REPLAY_PLAN).read_text())
        self.assertEqual((replay["payload"]["rule"], replay["payload"]["blocks"]), ("fixed", 2))   # the block of each range
        self.assertEqual(sorted(item["grant_id"] for item in replay["grants"]),
                         sorted(item["grant_id"] for item in channel["grants"]))
        self.assertEqual(plan["estimate"]["stage"], "O3")
        # Every opportunity lies in the slot that its grant was built for: the DM-RS depends on the slot index.
        slot_of = {item["grant_id"]: item["slot"] for item in channel["grants"]}
        self.assertTrue(all(slot_of[item["grant_id"]] == item["slot"] for item in channel["opportunities"]))
        # A plan is never overwritten.
        with self.assertRaises(AllocationError) as caught:
            self.plan("full-inner", "full_inner")
        self.assertIn("A plan is never overwritten", str(caught.exception))

    def test_an_opportunity_without_a_grant_is_not_in_the_plan(self):
        channel, _ = self.plan("skip", "full_skip2")
        self.assertEqual(len(channel["opportunities"]), 2 * 2 * 4)
        self.assertEqual({item["index"] % 3 for item in channel["opportunities"]}, {0, 2})
        self.assertEqual({item["slot"] for item in channel["opportunities"]}, {7, 9, 17, 19})
        self.assertEqual(len(channel["grants"]), 4)
        replay = json.loads((self.root / "plans" / "skip" / allocation.REPLAY_PLAN).read_text())
        self.assertEqual(replay["payload"]["blocks"], 1)
        # An entry of two periods holds the first six opportunities of the pattern, and a draw the first six draws.
        self.assertEqual(allocation.given(self.patterns["full_skip2"], 6), ["full", None, "full"] * 2)
        whole = [item["range"] for item in self.patterns["random"]["opportunities"]]
        self.assertEqual(allocation.given(self.patterns["random"], 6), whole[:6])
        self.assertEqual(allocation.given(self.patterns["random"], 24), whole)
        with self.assertRaises(AllocationError) as caught:
            allocation.given(self.patterns["full"], 7)
        self.assertIn("holds no whole number of bursts", str(caught.exception))

    def test_a_range_without_a_store_and_a_store_with_another_grid_are_refused(self):
        entries = [row["directory"] for row in self.entries("training")]
        lacking = {key: value for key, value in self.placed.items() if key != ("inner", 17)}
        with self.assertRaises(AllocationError) as caught:
            allocation.pattern_plan("unit", entries, self.patterns["full_inner"], CELL, lacking, self.bindings)
        self.assertIn("holds no grant of the range inner in slot 17", str(caught.exception))
        other = dict(self.placed)
        other[("inner", 8)] = dict(other[("inner", 8)], x_sha256="0" * 64)
        with self.assertRaises(AllocationError) as caught:
            allocation.pattern_plan("unit", entries, self.patterns["full_inner"], CELL, other, self.bindings)
        self.assertIn("differs from the hashes that the grants record binds", str(caught.exception))
        with self.assertRaises(AllocationError) as caught:
            allocation.pattern_plan("unit", entries, self.patterns["full"], CELL, self.placed, {})
        self.assertIn("the entries cannot be replayed", str(caught.exception))

    def test_every_record_of_a_replay_lies_at_the_offset_of_its_block_range(self):
        channel, _ = self.plan("placement", "full_inner")
        records = self.records(channel)
        facts, problems = allocation.placement_problems(records, channel, self.patterns["full_inner"], CELL)
        self.assertEqual((problems, facts["records"], facts["granted"], facts["at_offset"]), ([], 24, 24, 24))
        self.assertEqual(facts["by_range"], {"full": 12, "inner": 12})
        inner = [record for record in records if record.header["subcarrier_count"] == 288]
        self.assertEqual({record.header["first_subcarrier"] for record in inner}, {120})
        self.assertEqual(len(inner), 12)
        # A record one block too far, a granted opportunity without a record and a record of no opportunity are named.
        facts, problems = allocation.placement_problems(self.records(channel, "misplaced"), channel,
                                                        self.patterns["full_inner"], CELL)
        self.assertEqual((len(problems), facts["at_offset"]), (1, 23))
        self.assertIn("of the range inner lies at subcarrier 132 with 288 subcarriers, and its range holds 288 from "
                      "subcarrier 120", problems[0])
        _, problems = allocation.placement_problems(self.records(channel, "missing"), channel,
                                                    self.patterns["full_inner"], CELL)
        self.assertEqual(problems, ["1 granted opportunities have no record"])
        _, problems = allocation.placement_problems(self.records(channel, "foreign"), channel,
                                                    self.patterns["full_inner"], CELL)
        self.assertIn("names an opportunity that the pattern does not grant", problems[0])

    def test_the_records_of_a_capture_become_the_histories_and_the_samples_of_its_pattern(self):
        channel, _ = self.plan("capture", "full_skip2")
        archive = SimpleNamespace(records=self.records(channel))
        part = evaluator.capture_histories(channel, archive, self.spec, self.table, "training",
                                           self.patterns["full_skip2"], CELL, self.root / "parts" / "skip", DRAFT)
        self.assertEqual((part["schema"], part["pattern"], part["records"]), ("context-capture/v1", "full_skip2", 16))
        self.assertEqual((part["histories"], part["eligible"]), (8, 8))          # two pairs, two members, two periods
        self.assertEqual(part["by_records"], {"1": 0, "2": 8, "3": 0})
        self.assertEqual((part["accepted"], part["gaps_ms"]), ({"ok": 0, "gap": 8, "invalid": 0}, [1.0]))
        self.assertEqual((part["target_present"], part["target_absent"], part["placement"]["faults"]), (4, 4, 0))
        samples = causal.read_samples(self.root / "parts" / "skip" / evaluator.SAMPLES_FILE)
        self.assertEqual([row["pattern"] for row in samples.rows], ["full_skip2"] * 8)
        self.assertEqual(sorted({row["period"] for row in samples.rows}), [0, 1])
        self.assertEqual({row["held_out"] for row in samples.rows}, {False})
        self.assertEqual(sorted(part["windows"]), sorted(row["window"] for row in samples.rows))
        known = presence_head.by_key(self.table)
        for row in samples.rows:
            self.assertEqual((row["label"], row["pair"]), (known[row["episode"]]["label"], known[row["episode"]]["pair"]))
        self.assertEqual(len(evaluator.expected_windows(self.table, "training", self.patterns["full_skip2"])), 8)
        # The samples of a capture are never overwritten, and a capture of another split is refused.
        with self.assertRaises(ContextMatrixError) as caught:
            evaluator.capture_histories(channel, archive, self.spec, self.table, "training", self.patterns["full_skip2"],
                                        CELL, self.root / "parts" / "skip", DRAFT)
        self.assertIn("never overwritten", str(caught.exception))
        with self.assertRaises(ContextMatrixError) as caught:
            evaluator.capture_histories(channel, archive, self.spec, self.table, "validation",
                                        self.patterns["full_skip2"], CELL, self.root / "parts" / "other", DRAFT)
        self.assertIn("belongs to the training split, and this capture was read as validation", str(caught.exception))

    def test_a_held_out_pattern_is_replayed_on_a_fixture_alone_and_refused_for_an_entry_of_a_set(self):
        channel, _ = self.plan("held", "low_high", group="held_out")
        self.assertEqual([item["grant_id"] for item in channel["opportunities"][:3]],
                         ["demo-51prb-4rx.low", "demo-51prb-4rx.high.s08", "demo-51prb-4rx.low.s09"])
        archive = SimpleNamespace(records=self.records(channel))
        # As the samples of a training or a validation entry it is refused before a record is read, with its name.
        for group in ("training", "validation"):
            with self.assertRaises(ContextMatrixError) as caught:
                evaluator.capture_histories(channel, archive, self.spec, self.table, group, self.patterns["low_high"],
                                            CELL, self.root / "parts" / f"held-{group}", DRAFT)
            self.assertIn(f"the pattern low_high is held out: no training and no validation entry holds it, and a {group} "
                          "entry was named under it", str(caught.exception))
            self.assertFalse((self.root / "parts" / f"held-{group}").exists())
        # On a fixture the replay is shown to function, and no sample is written.
        part = evaluator.function_check(channel, archive, self.spec, self.patterns["low_high"], CELL)
        self.assertEqual((part["schema"], part["held_out"], part["records"]), ("context-function/v1", True, 12))
        self.assertEqual((part["histories"], part["eligible"], part["by_records"]), (4, 4, {"1": 0, "2": 0, "3": 4}))
        self.assertEqual((part["placement"]["at_offset"], part["placement"]["faults"]), (12, 0))
        # Two halves in turn fill the frame of a window between them, so the window stream of Sprint 3.5 would answer
        # it: on an average of records of which no two share every subcarrier. Twelve blocks never fill it.
        self.assertEqual(part["accepted"], {"ok": 4, "gap": 0, "invalid": 0})
        narrow, _ = self.plan("held-narrow", "narrow", group="held_out")
        part = evaluator.function_check(narrow, SimpleNamespace(records=self.records(narrow)), self.spec,
                                        self.patterns["narrow"], CELL)
        self.assertEqual((part["accepted"], part["placement"]["by_range"]), ({"ok": 0, "gap": 0, "invalid": 4},
                                                                             {"narrow": 12}))


if __name__ == "__main__":
    unittest.main()
