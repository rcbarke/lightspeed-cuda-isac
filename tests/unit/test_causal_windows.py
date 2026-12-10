#!/usr/bin/env python3
"""Unit gate of implementation index I-03 (Sprint 6.4, selector causal_windows): split, windows, features and join.

The vectors of the card on records that the cases build themselves. No set is traced and no file
of the host is read: a manifest here is the part of a research-episode-set/v1 manifest that
src/ocudu_cuda_isac/sensing/windows.py reads.

    python tests/unit/test_causal_windows.py -v
"""

import copy
import hashlib
from pathlib import Path
import random
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.sensing import windows  # noqa: E402
from ocudu_cuda_isac.sensing.windows import WindowError  # noqa: E402

NEEDS = "a scaler, the features and the O0 reference are NumPy on the CPU"
GROUPS = ("training", "validation", "held_out", "reserve")
PERIOD_TC = 5 * windows.TC_PER_SECOND // 1000
SLOT_TC = PERIOD_TC // 10


def refusal(case, action):
    with case.assertRaises(WindowError) as caught:
        action()
    return str(caught.exception)


def manifest(set_id="ws_demo", slots=None, periods=1, stride=1, sessions=6):
    """Six short sessions: three of training and one of each other group, each a matched pair."""
    slots = slots or {"7": ["pusch_dmrs"], "8": ["pusch_dmrs"], "9": ["pusch_dmrs"]}
    owners = ["training", "training", "training", "validation", "held_out", "reserve"][:sessions]
    rows = []
    for number, group in enumerate(owners):
        rows.append({"episode_id": f"ep-{number:02d}", "pair_key": f"pk-{number:02d}", "trajectory": f"walk-{number}",
                     "group": group, "index": 0, "condition": {"clutter": "c0_empty", "snr_db": 30.0, "index": 2},
                     "directory": f"episodes/ep-{number:02d}", "manifest_sha256": f"{number:064x}",
                     "realizations": {"a": f"rz-a{number}", "b": f"rz-b{number}"}, "opportunities": 0})
    return {"set_id": set_id, "cell": "demo_20mhz", "kind": "pusch", "assignment_sha256": "f" * 64,
            "excluded_trajectories": [], "episodes": rows,
            "config": {"windows": {"periods": periods, "stride_periods": stride}},
            "trace_schedule": {"cell_pattern": "DDDDDDSUUU",
                               "slots": {slot: {"sources": names, "cell_direction": "U"} for slot, names in slots.items()}}}


def opportunities(slots, periods):
    listed = []
    for period in range(periods):
        for slot in slots:
            absolute = 10 * period + slot
            listed.append({"index": len(listed), "period": period, "sfn": absolute // 20, "slot": absolute % 20,
                           "absolute_slot": absolute, "slot_start_tc": absolute * SLOT_TC, "grant_id": f"g.s{absolute % 20:02d}"})
    return listed


class Split(unittest.TestCase):
    def test_the_groups_and_the_truth_stage_are_those_of_the_protocol(self):
        # The sensing package imports no evaluator module, so windows.py writes these names out.
        self.assertEqual((windows.GROUPS, windows.OPEN_GROUPS, windows.TRUTH_STAGE),
                         (ws.GROUPS, ws.OPEN_GROUPS, ws.TRUTH_STAGE))
        self.assertEqual(windows.GROUPS, GROUPS)
        self.assertIn(windows.FIT_GROUP, windows.OPEN_GROUPS)
        self.assertIn(windows.TRUTH_STAGE, windows.STAGES)

    def test_a_trajectory_of_two_groups_and_a_pair_in_two_groups_are_refused(self):
        rows = windows.member_rows(manifest())
        self.assertEqual(len(rows), 12)
        owner = windows.check_rows(rows)
        self.assertEqual(sorted(set(owner.values())), sorted(GROUPS))
        twice = rows + [dict(rows[0], set="other", group="held_out")]
        self.assertIn("walk-0 is named by the groups training and held_out", refusal(self, lambda: windows.check_rows(twice)))
        torn = copy.deepcopy(rows)
        torn[1].update(group="validation", trajectory="walk-9")
        self.assertIn("the members of the pair ep-00 of the set ws_demo lie in the groups training and validation",
                      refusal(self, lambda: windows.check_rows(torn)))
        self.assertIn("is no group of a set", refusal(self, lambda: windows.check_rows([dict(rows[0], group="test")])))

    def test_a_training_entry_that_names_a_held_out_trajectory_is_refused(self):
        splits = windows.split([manifest()])
        entry = {"episode": "ep-00", "trajectory": "walk-0", "group": "training"}
        self.assertEqual(windows.check_fit([entry], splits), 1)
        said = refusal(self, lambda: windows.check_fit([dict(entry, trajectory="walk-4")], splits))
        self.assertIn("names the trajectory walk-4 of the group held_out as a training entry", said)
        self.assertIn("fitted on the training group alone",
                      refusal(self, lambda: windows.check_fit([dict(entry, trajectory="walk-3", group="validation")], splits)))
        fit = windows.fit_manifest([manifest()], splits)
        self.assertEqual(fit["sets"]["ws_demo"]["background"]["count"], 3)
        self.assertEqual(fit["sets"]["ws_demo"]["scaler"]["count"], 6)
        self.assertEqual(fit["splits_sha256"], splits["sha256"])

    def test_shuffling_a_manifest_keeps_the_membership_and_the_hashes(self):
        first, second = manifest("ws_a"), manifest("ws_b")
        record = windows.split([first, second])
        self.assertEqual(record["trajectories"]["training"], ["walk-0", "walk-1", "walk-2"])
        self.assertEqual(record["sets"]["ws_a"]["groups"]["reserve"], {"trajectories": ["walk-5"], "episodes": ["ep-05"],
                                                                      "pairs": 1, "members": 2})
        generator = random.Random(7)
        for _ in range(5):
            turned = [copy.deepcopy(second), copy.deepcopy(first)]
            for item in turned:
                generator.shuffle(item["episodes"])
            self.assertEqual(windows.split(turned), record)
        moved = copy.deepcopy(first)
        moved["episodes"][3]["group"] = "training"
        self.assertNotEqual(windows.split([moved])["sha256"], windows.split([first])["sha256"])
        other = dict(copy.deepcopy(second), assignment_sha256="0" * 64)
        self.assertIn("their assignment hashes differ", refusal(self, lambda: windows.split([first, other])))

    @unittest.skipIf(np is None, NEEDS)
    def test_a_scaler_is_fitted_on_training_samples_and_on_their_valid_values(self):
        samples = [{"group": "training", "values": [1.0, 3.0 + 4.0j], "valid": [True, True]},
                   {"group": "training", "values": [3.0, 99.0], "valid": [True, False]}]
        scaler = windows.fit_scaler(samples)
        self.assertEqual(scaler["mean"].tolist(), [2.0, 5.0])
        self.assertEqual(scaler["scale"].tolist(), [1.0, 1.0])
        said = refusal(self, lambda: windows.fit_scaler(samples + [dict(samples[0], group="validation")]))
        self.assertIn("a sample of the group validation is declared as a fit input", said)


class Windows(unittest.TestCase):
    def cut(self, record, periods, available=None, groups=("training", "validation")):
        slots = sorted(int(slot) for slot in record["trace_schedule"]["slots"])
        rows = [row for row in record["episodes"] if row["group"] in groups]
        return windows.cut(record, rows, lambda row: opportunities(slots, periods), available)

    def test_a_window_is_the_uplink_slots_of_one_period_of_one_member_of_one_episode(self):
        made, account = self.cut(manifest(), 8)
        self.assertEqual((len(made), account), (4 * 2 * 8, {"complete": 64, "incomplete": 0, "periods_outside_a_window": 0}))
        first = made[0]
        self.assertEqual((first["opportunities"], first["slots"], first["source"]), ([0, 1, 2], [7, 8, 9], "pusch_dmrs"))
        self.assertEqual(first["last_slot_start_tc"] - first["first_slot_start_tc"], 2 * SLOT_TC)
        self.assertEqual({item["group"] for item in made}, {"training", "validation"})
        self.assertEqual(len({item["window"] for item in made}), len(made))
        self.assertEqual(windows.negatives(made), {("ws_demo", "pusch_dmrs"): 8})
        self.assertEqual(sum(item["target_present"] for item in made), 32)
        for item in made:
            self.assertEqual(item["realization"], f"rz-{item['case']}{item['episode'][-1]}")

    def test_a_window_of_which_one_slot_did_not_arrive_is_not_in_the_index(self):
        record = manifest()
        whole = {(row["episode_id"], index) for row in record["episodes"] for index in range(24)}
        made, account = self.cut(record, 8, whole - {("ep-03", 4)})
        self.assertEqual((account["complete"], account["incomplete"]), (62, 2))
        self.assertEqual(windows.negatives(made), {("ws_demo", "pusch_dmrs"): 7})
        self.assertFalse(any(item["episode"] == "ep-03" and item["first_period"] == 1 for item in made))

    def test_a_stream_of_one_occasion_per_period_is_cut_into_windows_of_several_periods(self):
        record = manifest("ws_srs", {"7": ["srs"]}, periods=8, stride=8)
        made, account = self.cut(record, 32)
        self.assertEqual((len(made), account["periods_outside_a_window"]), (4 * 2 * 4, 0))
        self.assertEqual(made[1]["opportunities"], list(range(8, 16)))
        self.assertEqual(made[0]["last_slot_start_tc"] - made[0]["first_slot_start_tc"], 7 * PERIOD_TC)
        short, account = self.cut(record, 20)
        self.assertEqual((len(short), account["periods_outside_a_window"]), (4 * 2 * 2, 4 * 4 * 2))
        sliding, _ = self.cut(manifest("ws_srs", {"7": ["srs"]}, periods=8, stride=4), 32)
        self.assertEqual(len(sliding), 4 * 2 * 7)

    def test_every_further_source_is_a_stream_of_its_own_slot(self):
        slots = {"0": ["ssb"], "1": ["pdcch_dmrs"], "2": ["pdsch_dmrs"], "3": ["csi_rs"], "4": ["prs"], "8": ["pucch_dmrs"]}
        record = manifest("ws_sources", slots, periods=8, stride=8)
        self.assertEqual(windows.streams_of(record)["prs"], [4])
        made, _ = self.cut(record, 32)
        self.assertEqual(len(made), 4 * 2 * 6 * 4)
        self.assertEqual(windows.negatives(made), {("ws_sources", name[0]): 4 for name in slots.values()})
        ssb = [item for item in made if item["source"] == "ssb" and item["episode"] == "ep-00" and item["case"] == "a"]
        self.assertEqual(ssb[0]["opportunities"], [6 * period for period in range(8)])
        self.assertEqual(set(ssb[0]["slots"]), {0, 10})

    def test_the_index_does_not_depend_on_the_order_of_the_manifest(self):
        record = manifest()
        made, _ = self.cut(record, 8)
        lines = windows.index_lines(made)
        turned = copy.deepcopy(record)
        random.Random(3).shuffle(turned["episodes"])
        again, _ = self.cut(turned, 8)
        self.assertEqual(hashlib.sha256(windows.index_lines(again)).hexdigest(), hashlib.sha256(lines).hexdigest())
        self.assertEqual(len(lines.split(b"\n")) - 1, len(made))
        self.assertTrue(lines.isascii())


@unittest.skipIf(np is None, NEEDS)
class Features(unittest.TestCase):
    SUPPORT = [(2, 0), (2, 2), (11, 0), (11, 2)]

    def stream(self):
        return [{"time_tc": index * PERIOD_TC, "values": {element: complex(index + 1, column)
                                                          for column, element in enumerate(self.SUPPORT)}}
                for index in range(6)]

    def test_a_future_value_and_a_truth_field_leave_the_bytes_of_the_current_features(self):
        stream = self.stream()
        made = windows.features(stream, 3, 3, self.SUPPORT)
        later = copy.deepcopy(stream)
        later[4]["values"][(2, 0)] = 99j
        later[5] = None
        self.assertEqual(windows.features(later, 3, 3, self.SUPPORT)["bytes"], made["bytes"])
        labelled = copy.deepcopy(stream)
        for item in labelled:
            item.update(truth={"position_m": [1.0, 2.0, 0.9]}, target_present=True, crc_of_the_next_slot=False)
        self.assertEqual(windows.features(labelled, 3, 3, self.SUPPORT)["bytes"], made["bytes"])
        earlier = copy.deepcopy(stream)
        earlier[2]["values"][(2, 0)] = 99j
        self.assertNotEqual(windows.features(earlier, 3, 3, self.SUPPORT)["bytes"], made["bytes"])
        self.assertEqual(made["values"][:, 0].tolist(), [2 + 0j, 3 + 0j, 4 + 0j])
        self.assertEqual(made["age_s"].tolist(), [np.float32(0.01), np.float32(0.005), 0.0])

    def test_a_missing_pilot_has_a_false_bit_and_a_physical_zero_a_true_one(self):
        stream = self.stream()
        del stream[3]["values"][(2, 2)]
        stream[3]["values"][(11, 0)] = 0j
        made = windows.features(stream, 3, 1, self.SUPPORT)
        self.assertEqual(made["valid"].tolist(), [[1, 0, 1, 1]])
        self.assertEqual(made["values"][0, 1], 0j)
        self.assertEqual(made["values"][0, 2], 0j)
        stream[2] = None
        gap = windows.features(stream, 3, 3, self.SUPPORT)
        self.assertEqual((gap["present"].tolist(), gap["valid"][1].tolist()), ([1, 0, 1], [0, 0, 0, 0]))
        start = windows.features(self.stream(), 0, 3, self.SUPPORT)
        self.assertEqual((start["present"].tolist(), start["valid"].sum()), ([0, 0, 1], 4))

    def test_a_request_that_cannot_be_causal_is_refused(self):
        stream = self.stream()
        self.assertIn("names an observation of the stream", refusal(self, lambda: windows.features(stream, 6, 3, self.SUPPORT)))
        self.assertIn("lists every element once", refusal(self, lambda: windows.features(stream, 3, 3, self.SUPPORT * 2)))
        stream[2]["time_tc"] = 10 * PERIOD_TC
        self.assertIn("not in time order", refusal(self, lambda: windows.features(stream, 3, 3, self.SUPPORT)))
        stream[3] = None
        self.assertIn("did not arrive", refusal(self, lambda: windows.features(stream, 3, 3, self.SUPPORT)))


class Join(unittest.TestCase):
    KEYS = [("ep-00", "g.s07", 7 * SLOT_TC), ("ep-00", "g.s08", 8 * SLOT_TC), ("ep-00", "g.s09", 9 * SLOT_TC)]
    COMB = [[symbol, subcarrier] for symbol in (2, 11) for subcarrier in range(0, 12, 2)]

    def rows(self, keys=None, support=None, **more):
        return [dict({"episode": key[0], "grant": key[1], "time_tc": key[2], "support": support or self.COMB}, **more)
                for key in (keys or self.KEYS)]

    def test_three_rows_of_which_two_are_paired_report_two_of_three(self):
        result = windows.join({"o2_pilot_ls": self.rows(), "o3_executed": self.rows(self.KEYS[:2])}, self.KEYS, runtime=True)
        self.assertEqual((result["joined"], result["of"]), (2, 3))
        self.assertEqual(result["coverage"]["o3_executed"], {"present": 2, "of": 3, "fraction": 2 / 3})
        self.assertEqual(result["coverage"]["o2_pilot_ls"]["present"], 3)
        self.assertEqual(result["exclusions"], [{"episode": "ep-00", "grant": "g.s09", "time_tc": 9 * SLOT_TC,
                                                 "stage": "o3_executed",
                                                 "reason": "the stage produced no row for this opportunity"}])

    def test_the_stages_are_joined_on_the_pilot_support_they_share(self):
        every = [[symbol, subcarrier] for symbol in (2, 11) for subcarrier in range(12)]
        result = windows.join({"o0_reference": self.rows(), "o1_grid": self.rows(support=every),
                               "o2_pilot_ls": self.rows(), "o3_executed": self.rows(support=every)}, self.KEYS)
        row = result["rows"][0]
        self.assertEqual((result["joined"], row["support_elements"], row["support"]), (3, 12, sorted(self.COMB)))
        self.assertEqual(row["dropped_elements"], {"o0_reference": 0, "o1_grid": 12, "o2_pilot_ls": 0, "o3_executed": 12})
        self.assertEqual(row["stages"], ["o0_reference", "o1_grid", "o2_pilot_ls", "o3_executed"])

    def test_what_cannot_be_one_opportunity_is_refused(self):
        stages = {"o2_pilot_ls": self.rows() + self.rows(self.KEYS[:1])}
        self.assertIn("two rows of o2_pilot_ls name the opportunity", refusal(self, lambda: windows.join(stages, self.KEYS)))
        other = {"o2_pilot_ls": self.rows([("ep-01", "g.s07", 7 * SLOT_TC)])}
        self.assertIn("which the set does not hold", refusal(self, lambda: windows.join(other, self.KEYS)))
        self.assertIn("is no stage", refusal(self, lambda: windows.join({"o4": []}, self.KEYS)))
        self.assertIn("a runtime join does not",
                      refusal(self, lambda: windows.join({"o0_reference": self.rows()}, self.KEYS, runtime=True)))
        mixed = {"o2_pilot_ls": self.rows(inputs={"h": "a" * 64, "w": "b" * 64}),
                 "o3_executed": self.rows(inputs={"h": "a" * 64, "w": "c" * 64})}
        self.assertIn("produced from different H, X or W", refusal(self, lambda: windows.join(mixed, self.KEYS)))
        self.assertIn("lists every opportunity once", refusal(self, lambda: windows.join({}, self.KEYS * 2)))

    def test_the_coverage_table_has_one_denominator_for_every_stage(self):
        table = windows.coverage(range(48), {"o0_reference": 48})
        self.assertEqual(sorted(table), sorted(windows.STAGES))
        self.assertEqual(table["o0_reference"], {"present": 48, "of": 48, "fraction": 1.0})
        self.assertEqual(table["o3_executed"], {"present": 0, "of": 48, "fraction": 0.0})
        self.assertNotIn("o0_reference", windows.RUNTIME_STAGES)

    @unittest.skipIf(np is None, NEEDS)
    def test_o0_is_the_stored_channel_on_the_pilot_elements(self):
        generator = np.random.default_rng(5)
        stored = (generator.standard_normal((2, 4, 1, 14, 24)) + 1j * generator.standard_normal((2, 4, 1, 14, 24))).astype("<c8")
        pilots = [(2, 0), (2, 2), (11, 22)]
        with tempfile.TemporaryDirectory() as temporary:
            np.save(Path(temporary) / "a_h.npy", stored)
            values = windows.o0_reference(temporary, "a", 1, pilots)
        self.assertEqual(values.shape, (4, 3))
        self.assertEqual(values[3, 2], stored[1, 3, 0, 11, 22])
        self.assertEqual(values[0, 0], stored[1, 0, 0, 2, 0])


if __name__ == "__main__":
    unittest.main()
