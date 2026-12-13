#!/usr/bin/env python3
"""Unit gate of implementation index I-14 (selector causal_encoders): python tests/unit/test_causal_encoders.py -v

The conditioning input, the history stream, the frames, the entry gru and its training tool are
checked on values whose answer can be worked out by hand, as the card of the step lists them:

  * a record of blocks 10 to 33 at the cell demo_20mhz lies at subcarrier 120 of its frame with
    288 subcarriers, and the rest of the frame is not valid;
  * a window whose second slot was not granted holds two records 1 ms apart, where a whole burst
    holds three at 0.5 ms, and the last record of a burst lies 4 ms before the first of the next;
  * the CRC of the last slot of a window is refused as an input, and that of the slot before it
    is accepted where its mark lies before the last record;
  * under the entry none the output of a model does not change by one bit when the mask, a time
    stamp or the state of a record changes, and under mask_time_state it does;
  * the value of an element that is not valid has no influence on either arm;
  * a record of the future and a field of the truth leave the output of a window unchanged;
  * a history after a reset equals that of a new stream;
  * a small fit on the CPU moves its weights and repeats with its seed.

NumPy and PyTorch are needed, and the ONNX packages for the case of the exported graph.
"""

import ast
import contextlib
import inspect
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if np is not None:
    from ocudu_cuda_isac.sensing import causal, conditioning, cusense, obs  # noqa: E402
    from ocudu_cuda_isac.sensing.causal import CausalError  # noqa: E402
    from ocudu_cuda_isac.sensing.conditioning import ConditioningError  # noqa: E402
    from ocudu_cuda_isac.sensing.models import cusense_cnn, gru  # noqa: E402
    from ocudu_cuda_isac.sensing.models.cusense_cnn import ModelError  # noqa: E402
    import causal_encoders_double as double  # noqa: E402
    import train_context  # noqa: E402

NEEDS = "the causal encoder is NumPy and PyTorch"
KEY = 0x0123456789ABCDEF
SENTINEL = 6.0e4  # a large value that FP16 holds


def generator_of(seed=3):
    return np.random.Generator(np.random.PCG64(seed))


def burst(generator, slots=(7, 8, 9), period=0, first=0, positions=48, present=False, sequence=1, episode=KEY, **options):
    """The records of the granted slots of one period, on some subcarriers of a 48-subcarrier frame."""
    return [double.o3_record(double.channel(generator, present, 2, first, positions), 10 * period + slot,
                             sequence + index, first_subcarrier=first, episode=episode, **options)
            for index, slot in enumerate(slots)]


def tensors_of(history):
    return {name: np.asarray(getattr(history, name)) for name, _ in causal.TENSORS}


@unittest.skipIf(np is None, NEEDS)
class ConditioningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = double.small_spec()

    def test_the_input_is_registered_once_with_the_fields_it_reads_and_those_it_does_not(self):
        names = conditioning.context_names(self.spec)
        self.assertEqual(names, ["mask.fill", "mask.first", "mask.width", "time.has_previous", "time.gap", "time.age",
                                 "state.slot[7]", "state.slot[8]", "state.slot[9]", "state.half_frame", "state.has_host"])
        self.assertEqual(conditioning.context_width(self.spec), 11)
        record = conditioning.definition(self.spec)
        self.assertEqual((record["schema"], record["entries"], record["parts"]),
                         ("conditioning-input/v1", ["none", "mask_time_state"], ["mask", "time", "state"]))
        # Every field that is read is a field of an observation record: none is added to it.
        header = {name for name, _, _ in obs.FIELDS} | set(obs.STAGED_HOST_FIELDS)
        for group in ("allocation", "time", "radio"):
            self.assertLessEqual(set(conditioning.FIELDS[group]), header, group)
        self.assertEqual(set(conditioning.FIELDS), {"allocation", "validity", "time", "radio", "host"})
        self.assertIn("a duration of the host", " ".join(record["not_read"]))
        self.assertIn("the join keys", " ".join(record["not_read"]))
        self.assertEqual(conditioning.definition_sha256(self.spec), conditioning.definition_sha256(json.loads(
            json.dumps(self.spec))))
        self.assertNotEqual(conditioning.definition_sha256(self.spec),
                            conditioning.definition_sha256(double.small_spec(subcarriers=96)))

    def test_a_value_is_admitted_by_its_time_mark_and_not_by_its_name(self):
        records = burst(generator_of())
        ready = [record.header["t_ready_ns"] for record in records]
        decode_ns = 300_000  # the decode of a slot ends this long after its estimate was ready
        # The CRC of the last slot exists only after the last record of the window: it is no input.
        with self.assertRaises(ConditioningError) as caught:
            conditioning.admit("the CRC of the last slot of the window", ready[2] + decode_ns, ready[2])
        said = str(caught.exception)
        self.assertIn("the CRC of the last slot of the window is no input of this decision", said)
        self.assertIn("300000 ns after the last record of the window was ready", said)
        self.assertIn("admitted by its time mark and not by its name", said)
        # The CRC of the slot before it had been completed by then: it is one.
        self.assertTrue(conditioning.admit("the CRC of the slot before", ready[1] + decode_ns, ready[2]))
        self.assertTrue(conditioning.admitted(ready[2], ready[2]))
        # The same name with a later mark is refused, and a value without a mark is refused.
        with self.assertRaises(ConditioningError):
            conditioning.admit("the CRC of the slot before", ready[2] + 1, ready[2])
        with self.assertRaises(ConditioningError) as caught:
            conditioning.admit("a value of the scheduler", None, ready[2])
        self.assertIn("it carries no time mark", str(caught.exception))
        # A record that was ready after the last record of its window cannot be formed into its input.
        late = burst(generator_of(), slots=(7, 8))
        late[0].header["t_ready_ns"] = late[1].header["t_ready_ns"] + 5
        with self.assertRaises(ConditioningError) as caught:
            conditioning.form(late, self.spec)
        self.assertIn("is no input of this decision", str(caught.exception))

    def test_the_mask_of_a_partial_allocation_lies_at_its_offset(self):
        record = burst(generator_of(), slots=(7,), first=12, positions=24)[0]
        mask, scalars = conditioning.sampling_mask(record, self.spec)
        self.assertEqual(mask.tolist(), [0.0] * 12 + [1.0] * 24 + [0.0] * 12)
        self.assertEqual(scalars, [0.5, 0.25, 0.5])
        # A validity bit that the receiver cleared is a position that was not sampled on that element.
        valid = np.ones((2, 24, 2), dtype=bool)
        valid[0, 3, :] = False
        holed = double.o3_record(double.channel(generator_of(), False, 2, 12, 24), 7, 1, first_subcarrier=12, valid=valid,
                                 episode=KEY)
        mask, scalars = conditioning.sampling_mask(holed, self.spec)
        self.assertEqual((float(mask[15]), float(mask[16])), (0.5, 1.0))
        self.assertAlmostEqual(scalars[0], (2 * 24 * 2 - 2) / (2 * 48 * 2))

    def test_the_time_of_a_record_is_its_gap_and_its_age_in_periods(self):
        skipped = burst(generator_of(), slots=(7, 9))
        whole = burst(generator_of())
        self.assertEqual(conditioning.gap_ms(skipped[1], skipped[0]), 1.0)
        self.assertEqual([conditioning.gap_ms(whole[index], whole[index - 1]) for index in (1, 2)], [0.5, 0.5])
        following = burst(generator_of(), period=1, sequence=10)
        self.assertEqual(conditioning.gap_ms(following[0], whole[2]), 4.0)
        _, context = conditioning.form(skipped, self.spec)
        names = conditioning.context_names(self.spec)
        column = {name: context[:, index].tolist() for index, name in enumerate(names)}
        self.assertEqual(column["time.has_previous"], [0.0, 1.0])
        np.testing.assert_allclose(column["time.gap"], [0.0, 0.2], atol=1e-7)   # 1 ms of a period of 5 ms
        np.testing.assert_allclose(column["time.age"], [0.2, 0.0], atol=1e-7)   # the window ends with slot 9
        # The first record of a later window reads the gap to the last record before it: 4 ms of 5.
        _, context = conditioning.form(following, self.spec, previous_first_sample=whole[2].header["t_first_sample"])
        np.testing.assert_allclose(context[:, names.index("time.gap")], [0.8, 0.1, 0.1], atol=1e-7)
        with self.assertRaises(ConditioningError):
            conditioning.form(whole, self.spec, previous_first_sample=whole[2].header["t_first_sample"])

    def test_the_state_of_a_record_is_its_slot_in_the_period_and_what_its_host_block_names(self):
        names = conditioning.context_names(self.spec)
        first, second = burst(generator_of(), slots=(8,)), burst(generator_of(), slots=(8,), period=1)
        bare = burst(generator_of(), slots=(8,), host=False)
        states = [conditioning.state_of(found[0], self.spec) for found in (first, second, bare)]
        offset = names.index("state.slot[7]")
        self.assertEqual(states[0], [0.0, 1.0, 0.0, 0.0, 1.0])   # slot 8, the first half of the frame, a host block
        self.assertEqual(states[1], [0.0, 1.0, 0.0, 1.0, 1.0])   # slot 18 of the frame: its second half
        self.assertEqual(states[2], [0.0, 1.0, 0.0, 0.0, 0.0])   # no host block: nothing is known of the frame
        self.assertEqual(names[offset:], ["state.slot[7]", "state.slot[8]", "state.slot[9]", "state.half_frame",
                                          "state.has_host"])

    def test_the_join_keys_the_sequence_and_the_host_times_are_no_input(self):
        plain = burst(generator_of())
        other = burst(generator_of())
        for index, record in enumerate(other):
            record.header.update(opportunity=77 + index, grant=99, sequence=500 + index, cell=3, ue=7,
                                 t_ready_ns=10 * record.header["t_ready_ns"], t_publish_ns=1)
            block = dict(zip(obs.STAGED_HOST_FIELDS, obs.STAGED_HOST.unpack(record.host)))
            block.update(opportunity_sequence=901, grid_index=902, grid_generation=903, t_read_ns=904)
            record.host = obs.STAGED_HOST.pack(*(block[name] for name in obs.STAGED_HOST_FIELDS))
        for mine, theirs in zip(conditioning.form(plain, self.spec), conditioning.form(other, self.spec)):
            self.assertEqual(mine.tobytes(), theirs.tobytes())

    def test_under_the_entry_none_every_tensor_of_the_input_is_zero(self):
        mask, context = conditioning.form(burst(generator_of()), self.spec)
        self.assertTrue(mask.any() and context.any())
        quiet = conditioning.apply("none", mask, context)
        self.assertFalse(quiet[0].any() or quiet[1].any())
        told = conditioning.apply("mask_time_state", mask, context)
        self.assertEqual((told[0].tobytes(), told[1].tobytes()), (mask.tobytes(), context.tobytes()))
        with self.assertRaises(ConditioningError) as caught:
            conditioning.apply("mask", mask, context)
        self.assertIn("'mask' is no entry of the axis conditioning", str(caught.exception))


@unittest.skipIf(np is None, NEEDS)
class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = double.small_spec()

    def test_blocks_10_to_33_at_demo_20mhz_lie_at_subcarrier_120_and_the_rest_of_the_frame_is_invalid(self):
        spec = double.small_spec(subcarriers=612)
        values = double.channel(generator_of(), True, 2, 120, 288)
        record = double.o3_record(values, 7, 1, first_subcarrier=120, episode=KEY)
        self.assertEqual((record.header["first_subcarrier"], record.header["subcarrier_count"]), (120, 288))
        self.assertEqual(record.header["subcarrier_count"] // 2, 144)   # the pilots of a DM-RS symbol, where full holds 306
        histories, stream = causal.run_records([record], spec)
        self.assertEqual(len(histories), 1)
        history = histories[0]
        self.assertEqual(history.values.shape, (3, 2, 612, 2))
        self.assertTrue(history.valid[0, :, 120:408, :].all())
        self.assertFalse(history.valid[0, :, :120, :].any() or history.valid[0, :, 408:, :].any())
        self.assertFalse(history.values[0, :, :120, :].any() or history.values[0, :, 408:, :].any())
        np.testing.assert_array_equal(history.values[0, :, 120:408, :], np.asarray(cusense.planes(record, spec)[0],
                                                                                 dtype=np.complex64))
        self.assertEqual(history.line["contributing"][0]["first_position"], 120)
        self.assertEqual(history.line["contributing"][0]["positions"], 288)
        self.assertEqual(history.mask[0].tolist(), [0.0] * 120 + [1.0] * 288 + [0.0] * 204)
        # The places behind the one record of this window are empty, and the window stream of S3.5 answers a gap.
        self.assertEqual(history.present.tolist(), [1.0, 0.0, 0.0])
        self.assertFalse(history.valid[1:].any() or history.mask[1:].any() or history.context[1:].any())
        self.assertEqual((history.line["records"], history.line["accepted"]), (1, "gap"))
        self.assertEqual(stream.counts["histories"], 1)

    def test_a_window_whose_second_slot_was_not_granted_holds_two_records_one_millisecond_apart(self):
        generator = generator_of()
        records = burst(generator, slots=(7, 9)) + burst(generator, period=1, sequence=10)
        histories, stream = causal.run_records(records, self.spec)
        self.assertEqual([history.line["records"] for history in histories], [2, 3])
        self.assertEqual(histories[0].line["gaps_ms"], [1.0])
        self.assertEqual(histories[1].line["gaps_ms"], [0.5, 0.5])
        self.assertEqual(conditioning.gap_ms(records[2], records[1]), 4.0)
        self.assertEqual([history.line["slots"] for history in histories], [[7, 9], [7, 8, 9]])
        self.assertEqual([history.line["accepted"] for history in histories], ["gap", "ok"])
        self.assertEqual(histories[0].present.tolist(), [1.0, 1.0, 0.0])
        # A slot without a grant has no record: the history holds what arrived, in the order of the ring.
        self.assertEqual([item["absolute_slot"] for item in histories[0].line["contributing"]], [7, 9])
        self.assertEqual((stream.counts["records"], stream.counts["gap"], stream.counts["ok"]), (5, 1, 1))
        # The accepted window stream of Sprint 3.5 on the same records: a gap, then a complete window.
        lines, _ = cusense.run_records(records, self.spec)
        self.assertEqual([line["status"] for line in lines if line["status"] in ("gap", "ok")], ["gap", "ok"])

    def test_a_window_closes_with_its_last_slot_or_with_the_first_record_behind_it(self):
        generator = generator_of()
        stream = causal.HistoryStream(self.spec)
        first = burst(generator, slots=(7, 8))
        self.assertEqual([len(stream.push(record)) for record in first], [0, 0])
        later = burst(generator, period=1, sequence=10)
        closed = stream.push(later[0])            # the window whose last slot never came is closed by a later record
        self.assertEqual([history.line["slots"] for history in closed], [[7, 8]])
        self.assertEqual([len(stream.push(record)) for record in later[1:]], [0, 1])
        self.assertEqual(stream.flush(), [])
        # A record outside the slots of the window is passed over, and a record of another stage is counted and left.
        other = burst(generator, slots=(4,), period=2, sequence=20)[0]
        stream.push(other)
        self.assertEqual(stream.counts["passed"], 1)
        wrong = burst(generator, slots=(7,), period=3, sequence=30)[0]
        wrong.header["stage"] = 2
        self.assertEqual(stream.push(wrong), [])
        self.assertEqual((stream.counts["rejected"], stream.rejected[0]["sequence"]), (1, 30))

    def test_a_history_after_a_reset_equals_that_of_a_new_stream(self):
        generator = generator_of()
        before = burst(generator, slots=(7, 8, 9)) + burst(generator, slots=(7, 9), period=1, sequence=4)
        after = burst(generator_of(9), slots=(8, 9), episode=KEY + 1, sequence=50) \
            + burst(generator_of(10), period=1, episode=KEY + 1, sequence=60)
        together, stream = causal.run_records(before + after, self.spec)
        alone, _ = causal.run_records(after, self.spec)
        self.assertEqual(stream.counts["resets"], 1)
        self.assertEqual(len(together), 4)
        for mine, fresh in zip(together[2:], alone):
            self.assertEqual(mine.line, fresh.line)
            for name, held in tensors_of(mine).items():
                self.assertEqual(held.tobytes(), tensors_of(fresh)[name].tobytes(), name)
        # The first record of the new episode reads no gap to the episode before it.
        names = conditioning.context_names(self.spec)
        self.assertEqual(float(together[2].context[0, names.index("time.has_previous")]), 0.0)
        # A time that went back starts a history again as well.
        again, stream = causal.run_records(before[:3] + before[:3], self.spec)
        self.assertEqual((len(again), stream.counts["resets"]), (2, 1))
        self.assertEqual(again[0].values.tobytes(), again[1].values.tobytes())

    def test_a_record_of_the_future_leaves_a_closed_history_unchanged(self):
        generator = generator_of()
        now = burst(generator, slots=(7, 9))
        quiet = burst(generator_of(21), period=1, sequence=10)
        loud = burst(generator_of(22), period=1, sequence=10, present=True)
        loud[0].header["first_subcarrier"] = 0
        first = [causal.run_records(now + future, self.spec)[0][0] for future in ([], quiet, loud)]
        for other in first[1:]:
            self.assertEqual(other.line, first[0].line)
            for name, held in tensors_of(other).items():
                self.assertEqual(held.tobytes(), tensors_of(first[0])[name].tobytes(), name)

    def test_records_of_two_arrays_in_one_window_give_no_history(self):
        generator = generator_of()
        records = burst(generator)
        swapped = double.o3_record(double.channel(generator, False, 2, 0, 48), 8, 2, episode=KEY, antenna_map=[4, 5])
        histories, stream = causal.run_records([records[0], swapped, records[2]], self.spec)
        self.assertEqual((histories, stream.counts["mixed"], stream.counts["histories"]), ([], 1, 0))


@unittest.skipIf(np is None, NEEDS)
class FrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = double.small_spec()
        generator = generator_of(5)
        cls.history = causal.run_records(burst(generator, slots=(7, 9), first=12, positions=24, present=True), cls.spec)[0][0]
        count = generator.integers(0, 4, (2, 48, 2)).astype("<u4")
        cls.template = {"values": (generator.standard_normal((2, 48, 2)) + 1j * generator.standard_normal((2, 48, 2))
                                   ).astype("<c8"), "count": count}
        cls.normalizer = {"mean": 0.2, "scale": 0.1, "epsilon": causal.EPSILON}

    def test_a_frame_is_the_accepted_front_end_on_one_record_bit_for_bit(self):
        frames = causal.frames_of(self.history.values[None], self.history.valid[None], self.template, self.normalizer)
        self.assertEqual((frames.shape, frames.dtype), ((1, 3, 2, 48), np.float32))
        for place in range(3):
            d, taking = cusense.background_subtract(self.history.values[place].astype(np.complex128),
                                                    self.history.valid[place].astype("u1"), self.template["values"],
                                                    self.template["count"])
            wanted = cusense.zscore(d, taking, 0.2, 0.1, causal.EPSILON)
            self.assertEqual(frames[0, place].tobytes(), wanted.tobytes(), place)
        # A place without a record and a position outside the allocation are zero.
        self.assertFalse(frames[0, 2].any() or frames[0, :, :, :12].any() or frames[0, :, :, 36:].any())

    def test_the_template_is_the_coherent_mean_of_the_target_absent_training_records(self):
        rows, tensors = double.sample_set(generator_of(8), "training", "full_skip2", 3, self.spec)
        template = causal.fit_template([(rows, tensors)])
        absent = [index for index, row in enumerate(rows) if row["label"] == 0]
        values = tensors["values"][absent].reshape(-1, 2, 48, 2).astype(np.complex128)
        valid = tensors["valid"][absent].reshape(-1, 2, 48, 2).astype(bool)
        mean, count = cusense.coherent_mean(values, valid)
        np.testing.assert_allclose(template["values"], mean.astype("<c8"), rtol=1e-6, atol=1e-7)
        self.assertEqual(template["count"].tolist(), count.tolist())
        self.assertEqual(int(template["count"].max()), 2 * len(absent))   # two records in each window of this pattern
        self.assertEqual(template["fitted_on"]["windows"], len(absent))
        normalizer = causal.fit_normalizer([(rows, tensors)], template)
        d, taking = causal.differences_of(tensors["values"], tensors["valid"], template)
        self.assertAlmostEqual(normalizer["mean"], float(d[taking].mean()), places=9)
        self.assertAlmostEqual(normalizer["scale"], float(d[taking].std()), places=9)
        # A validation row and a held-out row are no input of either.
        other = [dict(row, split="validation") for row in rows]
        for action in (lambda: causal.fit_template([(other, tensors)]),
                       lambda: causal.fit_normalizer([(other, tensors)], template)):
            with self.assertRaises(CausalError) as caught:
                action()
            self.assertIn("reads the training split and no other sample", str(caught.exception))


@unittest.skipIf(np is None, NEEDS)
class ModelTests(unittest.TestCase):
    """Two frozen arms of a small encoder, fitted once on small sample sets, and what changes their output."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.spec = double.small_spec()
        cls.paths = double.small_sets(cls.root / "samples", cls.spec)
        cls.freeze, cls.models = {}, {}
        for entry in conditioning.ENTRIES:
            cls.freeze[entry] = train_context.train(cls.paths["training"], cls.paths["validation"], cls.spec,
                                                    double.small_settings(entry), cls.root / entry)
            cls.models[entry] = causal.Model(cls.root / entry / "artifact")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def scores(self, records):
        history = causal.run_records(records, self.spec)[0][0]
        return {entry: model.score_history(history)["logit"] for entry, model in self.models.items()}, history

    def assert_only_the_told_arm_moves(self, plain, changed, frames_equal=True):
        mine, first = self.scores(plain)
        theirs, second = self.scores(changed)
        if frames_equal:
            model = self.models["none"]
            self.assertEqual(model.prepare(first.values, first.valid).tobytes(),
                             model.prepare(second.values, second.valid).tobytes())
        self.assertEqual(mine["none"], theirs["none"])                      # bit for bit
        self.assertNotEqual(mine["mask_time_state"], theirs["mask_time_state"])

    def test_under_none_a_changed_mask_changes_nothing_and_under_mask_time_state_it_does(self):
        # One element of the frame holds the value zero. The receiver marks it valid in one record and not in the
        # other: the frame is the same, since a zero is no sample of the front end, and the mask is not.
        values = double.channel(generator_of(31), True, 2, 0, 48)
        values[:, 20:28, :] = 0.0
        cleared = np.ones(values.shape, dtype=bool)
        cleared[:, 20:28, :] = False
        marked = [double.o3_record(values, 7, 1, episode=KEY)]
        unmarked = [double.o3_record(values, 7, 1, valid=cleared, episode=KEY)]
        self.assert_only_the_told_arm_moves(marked, unmarked)

    def test_under_none_a_changed_time_stamp_changes_nothing_and_under_mask_time_state_it_does(self):
        values = [double.channel(generator_of(32 + index), True, 2, 0, 48) for index in range(2)]
        near = [double.o3_record(values[index], slot, 1 + index, episode=KEY) for index, slot in enumerate((7, 8))]
        apart = [double.o3_record(values[index], slot, 1 + index, episode=KEY) for index, slot in enumerate((7, 9))]
        self.assertEqual((conditioning.gap_ms(near[1], near[0]), conditioning.gap_ms(apart[1], apart[0])), (0.5, 1.0))
        self.assert_only_the_told_arm_moves(near, apart)

    def test_under_none_a_changed_state_field_changes_nothing_and_under_mask_time_state_it_does(self):
        values = double.channel(generator_of(34), False, 2, 0, 48)
        with_host = [double.o3_record(values, 8, 1, episode=KEY)]
        without = [double.o3_record(values, 8, 1, episode=KEY, host=False)]
        self.assert_only_the_told_arm_moves(with_host, without)
        # The half of the frame that the host block names is a state field as well.
        later = [double.o3_record(values, 18, 1, episode=KEY)]
        self.assert_only_the_told_arm_moves(with_host, later)

    def test_the_value_of_an_element_that_is_not_valid_has_no_influence_on_either_arm(self):
        values = double.channel(generator_of(35), True, 2, 0, 48)
        valid = np.ones(values.shape, dtype=bool)
        valid[0, 5:9, :] = False
        valid[1, 40, 1] = False
        loud = values.copy()
        loud[~valid] = SENTINEL * (1 + 1j)
        quiet = values.copy()
        quiet[~valid] = 0.0
        mine, first = self.scores([double.o3_record(loud, 7, 1, valid=valid, episode=KEY)])
        theirs, second = self.scores([double.o3_record(quiet, 7, 1, valid=valid, episode=KEY)])
        self.assertEqual(mine, theirs)                                      # both arms, bit for bit
        for name, held in tensors_of(first).items():
            self.assertEqual(held.tobytes(), tensors_of(second)[name].tobytes(), name)
        self.assertFalse(first.values[0][~valid].any())

    def test_a_record_of_the_future_and_a_field_of_the_truth_leave_the_output_unchanged(self):
        now = burst(generator_of(36), slots=(7, 8), present=True)
        mine, _ = self.scores(now)
        future = burst(generator_of(37), period=1, sequence=10, present=True)
        theirs, _ = self.scores(now + future)
        self.assertEqual(mine, theirs)
        # A model is handed the tensors of a history: no row, no label and no position is an argument of its score.
        arguments = list(inspect.signature(causal.Model.score).parameters)
        self.assertEqual(arguments, ["self", "values", "valid", "mask", "context", "present"])
        rows = causal.read_samples(self.paths["validation"][0]).rows
        self.assertTrue({"label", "scene", "pair"} <= set(rows[0]))
        self.assertFalse({"label", "scene", "pair", "truth", "position_m"} & {name for name, _ in causal.TENSORS})

    def test_a_model_holds_no_state_between_two_histories(self):
        first = causal.run_records(burst(generator_of(38), present=True), self.spec)[0][0]
        second = causal.run_records(burst(generator_of(39), slots=(7, 9)), self.spec)[0][0]
        for entry, model in self.models.items():
            alone = causal.Model(self.root / entry / "artifact").score_history(second)["logit"]
            before = model.score_history(first)["logit"]
            self.assertEqual(model.score_history(second)["logit"], alone)
            self.assertEqual(model.score_history(first)["logit"], before)
        # A place without a record is not read: what lies there cannot move the score.
        noisy = {name: held.copy() for name, held in tensors_of(second).items()}
        noisy["values"][2], noisy["valid"][2] = 3.0 + 4.0j, True
        noisy["mask"][2], noisy["context"][2] = 1.0, 5.0
        for model in self.models.values():
            self.assertEqual(model.score(noisy["values"], noisy["valid"], noisy["mask"], noisy["context"],
                                         noisy["present"])["logit"], model.score_history(second)["logit"])

    def test_a_history_of_another_shape_and_an_artifact_that_was_altered_are_refused(self):
        other = causal.run_records(burst(generator_of(40)), double.small_spec(subcarriers=96))[0][0]
        with self.assertRaises(CausalError) as caught:
            self.models["none"].score_history(other)
        self.assertIn("the model was fitted on [3, 2, 48, 2]", str(caught.exception))
        copy = self.root / "altered"
        shutil.copytree(self.root / "none" / "artifact", copy)
        data = bytearray((copy / causal.WEIGHTS_FILE).read_bytes())
        data[10] ^= 1
        (copy / causal.WEIGHTS_FILE).write_bytes(bytes(data))
        with self.assertRaises(CausalError) as caught:
            causal.open_artifact(copy)
        self.assertIn("the checkpoint was altered", str(caught.exception))
        manifest = json.loads((self.root / "none" / "artifact" / causal.MODEL_FILE).read_text())
        manifest["conditioning"]["entry"] = "mask_time_state"
        with self.assertRaises(CausalError) as caught:
            causal.check_manifest(manifest)
        self.assertIn("the artifact was altered after it was frozen", str(caught.exception))
        with self.assertRaises(CausalError):
            causal.open_artifact(self.root / "none" / "artifact", sha256="0" * 64)

    def test_the_freeze_names_its_arm_its_patterns_its_threshold_and_its_manifests(self):
        for entry, freeze in self.freeze.items():
            self.assertEqual((freeze["schema"], freeze["entry"], freeze["conditioning"]), ("context-freeze/v1", "gru", entry))
            self.assertEqual(freeze["patterns"]["training"], ["full", "full_skip2", "inner"])
            artifact = causal.open_artifact(self.root / entry / "artifact", freeze["artifact"]["sha256"])
            self.assertEqual((artifact.entry, artifact.manifest["fitted_under"]),
                             (entry, {"patterns": ["full", "full_skip2", "inner"], "held_out": False}))
            self.assertEqual(sorted(path.name for path in (self.root / entry / "artifact").iterdir()),
                             sorted(causal.ARTIFACT_FILES))
            threshold = freeze["threshold"]
            negatives = sum(row["label"] == 0 for path in self.paths["validation"] for row in causal.read_samples(path).rows)
            self.assertEqual((threshold["negatives"], threshold["allowed"]), (negatives, math.floor(0.05 * negatives)))
            self.assertLessEqual(threshold["exceeding"], threshold["allowed"])
            self.assertEqual(freeze["reload"]["largest_logit_difference"], 0.0)
            self.assertLess(freeze["fit"]["final_loss"], freeze["fit"]["initial_loss"])
            self.assertAlmostEqual(freeze["fit"]["initial_loss"], math.log(2.0), places=5)
            # What each part of the run took, and the rate of a step where the loop was steady, for a cost.
            self.assertEqual(sorted(name for name in freeze["phases"] if name != "grows_with"),
                             ["fit", "frames", "read", "reload", "score"])
            steady = freeze["fit"]["steady"]
            # 8 pairs, two members, two periods and three patterns are 96 histories: 6 steps of 16, for 6 epochs.
            self.assertEqual((steady["epochs"], steady["steps_per_epoch"], freeze["fit"]["steps"]), (3, 6, 36))
            self.assertGreater(steady["seconds_per_step"], 0)
            self.assertIn("none: this script read the sample sets", freeze["test_access"])
        # Both arms were fitted on the same samples, with one window and one registered conditioning input.
        first, second = (self.freeze[entry] for entry in conditioning.ENTRIES)
        for role in ("training", "validation"):
            self.assertEqual([first["manifests"][role][name] for name in ("samples_sha256", "windows")],
                             [second["manifests"][role][name] for name in ("samples_sha256", "windows")])
        self.assertEqual(first["artifact"]["conditioning_sha256"], second["artifact"]["conditioning_sha256"])
        self.assertEqual(first["artifact"]["template_sha256"], second["artifact"]["template_sha256"])
        self.assertNotEqual(first["artifact"]["weights_sha256"], second["artifact"]["weights_sha256"])

    def test_the_training_tool_refuses_a_held_out_pattern_with_its_name_and_a_split_that_leaks(self):
        rows, tensors = double.sample_set(generator_of(41), "training", "narrow", 4, self.spec, first_key=7000,
                                          held_out=True)
        causal.write_samples(self.root / "held" / "narrow.jsonl", [(rows, tensors)])
        with self.assertRaises(CausalError) as caught:
            train_context.train(self.paths["training"] + [self.root / "held" / "narrow.jsonl"], self.paths["validation"],
                                self.spec, double.small_settings("none"), self.root / "refused")
        said = str(caught.exception)
        self.assertIn("was formed under the pattern narrow, which is held out", said)
        self.assertIn("among the training samples", said)
        self.assertFalse((self.root / "refused").exists())
        # A validation set among the training sets, an existing output and another window are refused as well.
        with self.assertRaises(CausalError) as caught:
            train_context.train(self.paths["training"] + self.paths["validation"][:1], self.paths["validation"][1:],
                                self.spec, double.small_settings("none"), self.root / "refused")
        self.assertIn("of the validation split is among the training samples", str(caught.exception))
        with self.assertRaises(CausalError) as caught:
            train_context.train(self.paths["training"], self.paths["validation"], self.spec, double.small_settings("none"),
                                self.root / "none")
        self.assertIn("A training run is never overwritten", str(caught.exception))
        with self.assertRaises(CausalError) as caught:
            train_context.train(self.paths["training"], self.paths["validation"], double.small_spec(subcarriers=96),
                                double.small_settings("none"), self.root / "refused")
        self.assertIn("were computed with the specification", str(caught.exception))
        # The tool itself ends with status 2 and one line.
        (self.root / "spec.json").write_text(json.dumps(self.spec), encoding="ascii")
        (self.root / "settings.json").write_text(json.dumps(double.small_settings("none")), encoding="ascii")
        errors = io.StringIO()
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(errors):
            train_context.main(["--training", str(self.root / "held" / "narrow.jsonl"), "--validation",
                                str(self.paths["validation"][0]), "--spec", str(self.root / "spec.json"), "--config",
                                str(self.root / "settings.json"), "--output-dir", str(self.root / "refused")])
        self.assertEqual((caught.exception.code, errors.getvalue().count("\n")), (2, 1))
        self.assertIn("train_context: the history narrow/", errors.getvalue())
        self.assertFalse((self.root / "refused").exists())


@unittest.skipIf(np is None, NEEDS)
class EncoderTests(unittest.TestCase):
    def test_the_entry_has_one_head_and_an_untrained_model_answers_with_the_logit_zero(self):
        config = gru.declared_config(2, 3, 11)
        self.assertEqual((config["entry"], config["heads"]), ("gru", ["presence"]))
        self.assertEqual({key: config[key] for key in gru.SETTINGS}, gru.DECLARED)
        torch.manual_seed(1)
        net = gru.CausalGRU(config).eval()
        batch = (torch.randn(4, 3, 2, 48), torch.rand(4, 3, 48), torch.randn(4, 3, 11), torch.ones(4, 3))
        with torch.no_grad():
            logits = net(*batch)
        self.assertEqual(logits.tolist(), [0.0] * 4)
        self.assertAlmostEqual(float(gru.presence_loss(logits, torch.tensor([0, 1, 0, 1]))), math.log(2.0), places=6)
        self.assertEqual(gru.LOSSES["presence"]["entry"], "bce_logit")
        for change, words in (({"heads": ["presence", "position"]}, "the head presence alone"),
                              ({"entry": "transformer"}, "unknown model entry"), ({"stem_kernel": 6}, "must be odd"),
                              ({"block_channels": [8, 8]}, "the three plain blocks"), ({"dropout": 1.0}, "a rate from 0")):
            with self.assertRaises(ModelError) as caught:
                gru.check_config(dict(config, **change))
            self.assertIn(words, str(caught.exception))
        with self.assertRaises(ModelError) as caught:
            net(batch[0][:, :2], *batch[1:])
        self.assertIn("frames [batch, 3, 2, positions]", str(caught.exception))
        # The model uses no batched product with broadcast operands.
        source = Path(gru.__file__).read_text(encoding="ascii")
        for word in ("torch.matmul", "torch.bmm", "torch.einsum", " @ "):
            self.assertNotIn(word, source.split('"""', 2)[2])

    def test_the_modules_of_the_step_read_their_libraries_in_the_functions_that_use_them(self):
        # Every module of the sensing package outside the reference chains imports on a host without NumPy and on
        # one without PyTorch: the rule of tests/unit/test_core_imports.py, a frozen module, which the hosted checks
        # run on such hosts and tests/unit/test_template_control.py holds on every host. Here it is read in the
        # source of the three modules of this step: no library and no reference chain at the top of a file.
        late = ("numpy", "torch", "onnx", "onnxruntime", "features", "presence", "cusense", "cusense_cnn", "export",
                "runtime")
        for module in (causal, conditioning, gru):
            tree = ast.parse(Path(module.__file__).read_text(encoding="ascii"))
            found = []
            for node in tree.body:
                if isinstance(node, ast.Import):
                    found += [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    found += (node.module or "").split(".") + [alias.name for alias in node.names]
                elif isinstance(node, ast.ClassDef):
                    # A class that is written at the top of a file is made when the file is read.
                    self.assertEqual([ast.unparse(base) for base in node.bases if "nn." in ast.unparse(base)], [],
                                     f"{module.__name__}.{node.name}")
            self.assertEqual(sorted(set(found) & set(late)), [], module.__name__)
        # What is written out in place of an import is what the front end holds.
        self.assertEqual((causal.MODEL_FILE, causal.TEMPLATE_FILE, causal.TEMPLATE_COUNT_FILE, causal.WEIGHTS_FILE),
                         (cusense.MODEL_FILE, cusense.TEMPLATE_FILE, cusense.TEMPLATE_COUNT_FILE, cusense.WEIGHTS_FILE))
        self.assertEqual(causal.ARTIFACT_FILES, cusense.ARTIFACT_FILES)
        self.assertEqual((causal.EPSILON, causal.OPTIMIZER_SETTINGS), (cusense.EPSILON, cusense.OPTIMIZER_SETTINGS))
        # The class of the network is made when a model is first built, and it is one class behind it.
        config = gru.declared_config(2, 3, 11)
        first, second = gru.CausalGRU(config), gru.CausalGRU(config)
        self.assertIs(type(first), type(second))
        self.assertEqual(type(first).__name__, "CausalGRU")
        self.assertIsInstance(first, torch.nn.Module)
        # The weight file is that of the reference entry: its functions, called and not copied.
        self.assertEqual(gru.pack(first), cusense_cnn.pack(first))
        self.assertEqual([name for name, _ in gru.tensors_of(first)], [name for name, _ in cusense_cnn.tensors_of(first)])
        self.assertEqual(gru.parameters_of(first), cusense_cnn.parameters_of(first))

    def test_a_small_fit_on_the_cpu_moves_its_weights_and_repeats_with_its_seed(self):
        spec = double.small_spec()
        rows, tensors = double.sample_set(generator_of(51), "training", "full", 6, spec)
        template = causal.fit_template([(rows, tensors)])
        normalizer = causal.fit_normalizer([(rows, tensors)], template)
        frames = causal.frames_of_set(tensors, template, normalizer)
        settings = double.small_settings("mask_time_state", seed=9, epochs=3)
        packed = []
        for _ in range(2):
            net, history = causal.fit_model(rows, frames, tensors["mask"], tensors["context"],
                                            tensors["present"].astype(np.float32), settings)
            packed.append(gru.pack(net)[0])
            self.assertEqual((history["epochs"], history["device"]), (3, "cpu"))
            self.assertAlmostEqual(history["initial_loss"], math.log(2.0), places=5)
            self.assertLess(history["final_loss"], history["initial_loss"])
        self.assertEqual(packed[0], packed[1])                              # the same seed, the same weights
        torch.manual_seed(settings["seed"])
        initial = gru.pack(gru.CausalGRU(causal.model_config(settings, 2, 3, 11)))[0]
        self.assertEqual(len(initial), len(packed[0]))
        self.assertNotEqual(initial, packed[0])                             # the fit moved them
        other = causal.fit_model(rows, frames, tensors["mask"], tensors["context"], tensors["present"].astype(np.float32),
                                 dict(settings, seed=10))[0]
        self.assertNotEqual(gru.pack(other)[0], packed[0])
        # A validation row is no input of the fit, and a fit needs both classes.
        with self.assertRaises(CausalError) as caught:
            causal.fit_model([dict(row, split="validation") for row in rows], frames, tensors["mask"], tensors["context"],
                             tensors["present"].astype(np.float32), settings)
        self.assertIn("reads the training split and no other sample", str(caught.exception))
        with self.assertRaises(CausalError) as caught:
            causal.fit_model(rows, frames, tensors["mask"], tensors["context"], tensors["present"].astype(np.float32),
                             dict(settings, min_per_class=1000))
        self.assertIn("the fit needs 1000 of each", str(caught.exception))

    def test_the_exported_graph_computes_what_the_model_computes(self):
        import onnx

        config = gru.declared_config(2, 3, 11, dict(gru.DECLARED, stem_channels=8, block_channels=[8, 8, 8],
                                                    frame_features=8, hidden=8))
        torch.manual_seed(4)
        net = gru.CausalGRU(config)
        torch.nn.init.normal_(net.presence.weight, std=0.5)
        batch = (torch.randn(6, 3, 2, 48), torch.rand(6, 3, 48), torch.randn(6, 3, 11),
                 torch.tensor([[1, 1, 1]] * 2 + [[1, 1, 0]] * 2 + [[1, 0, 0]] * 2, dtype=torch.float32))
        net.train()
        for _ in range(3):   # move the statistics of the batch normalization away from their start
            net(*batch)
        net.eval()
        data, layout = gru.pack(net)
        graph = gru.onnx_model(config, data, layout, 48)
        self.assertEqual([item.name for item in graph.graph.input], ["frames", "mask", "context", "present"])
        self.assertEqual([item.name for item in graph.graph.output], ["presence_logit"])
        self.assertLessEqual({node.op_type for node in graph.graph.node},
                             {"Unsqueeze", "Concat", "Reshape", "Conv", "BatchNormalization", "Relu", "MaxPool",
                              "GlobalAveragePool", "Flatten", "Gemm", "Split", "Sigmoid", "Tanh", "Add", "Sub", "Mul",
                              "Greater", "Cast"})
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "model.onnx"
            onnx.save(graph, str(path))
            with torch.no_grad():
                wanted = net(*batch).tolist()
            for index, value in enumerate(wanted):
                found = gru.run_onnx(path, *(tensor[index:index + 1].numpy() for tensor in batch))
                self.assertAlmostEqual(found, value, places=5)
        with self.assertRaises(ModelError) as caught:
            gru.onnx_model(dict(config, hidden=16), data, layout, 48)
        self.assertIn("the weights are not those of the configuration", str(caught.exception))


@unittest.skipIf(np is None, NEEDS)
class SampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = double.small_spec()
        cls.training = double.sample_set(generator_of(61), "training", "full", 3, cls.spec)
        cls.validation = double.sample_set(generator_of(62), "validation", "inner", 3, cls.spec, first_key=500)

    def test_a_sample_set_is_written_whole_read_with_its_hashes_and_never_overwritten(self):
        rows, tensors = self.training
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "set" / "full.jsonl"
            half = len(rows) // 2
            first = (rows[:half], {name: held[:half] for name, held in tensors.items()})
            second = ([dict(row) for row in rows[half:]], {name: held[half:] for name, held in tensors.items()})
            causal.write_samples(path, [first, second])            # two parts, numbered through
            self.assertEqual(sorted(item.name for item in path.parent.iterdir()),
                             ["full.context.f4", "full.jsonl", "full.mask.f4", "full.present.u1", "full.valid.u1",
                              "full.values.c64"])
            held = causal.read_samples(path)
            self.assertEqual([row["index"] for row in held.rows], list(range(len(rows))))
            self.assertEqual((held.shape, held.width), ([3, 2, 48, 2], 11))
            for name, _ in causal.TENSORS:
                self.assertEqual(np.asarray(held.tensors[name]).tobytes(), np.asarray(tensors[name]).tobytes(), name)
            self.assertEqual(set(held.files), {item.name for item in causal.sample_files(path)})
            with self.assertRaises(CausalError) as caught:
                causal.write_samples(path, [first])
            self.assertIn("A sample set is never overwritten", str(caught.exception))
            # One changed byte of a tensor is found by the hash of its row.
            file = path.with_suffix(".values.c64")
            data = bytearray(file.read_bytes())
            data[len(data) // 2] ^= 1
            file.write_bytes(bytes(data))
            with self.assertRaises(CausalError) as caught:
                causal.read_samples(path)
            self.assertIn("do not have the hash its row names", str(caught.exception))
        with tempfile.TemporaryDirectory() as scratch:
            wrong = [dict(rows[0], sha256="0" * 64)] + rows[1:]
            with self.assertRaises(CausalError):
                causal.write_samples(Path(scratch) / "wrong.jsonl", [(wrong, tensors)])
            self.assertEqual(list(Path(scratch).iterdir()), [])

    def test_a_split_is_made_before_its_histories_and_holds_no_held_out_pattern(self):
        training, validation = self.training[0], self.validation[0]
        facts = causal.check_split(training, validation)
        self.assertEqual((facts["shape"], facts["context"], facts["patterns"]),
                         ([3, 2, 48, 2], 11, {"training": ["full"], "validation": ["inner"]}))

        def refused(first, second):
            with self.assertRaises(CausalError) as caught:
                causal.check_split(first, second)
            return str(caught.exception)

        held = [dict(training[0], pattern="low_high", held_out=True)] + training[1:]
        said = refused(held, validation)
        self.assertIn("was formed under the pattern low_high, which is held out", said)
        self.assertIn("no training and no validation entry holds a held-out pattern", said)
        self.assertIn("pattern random", refused(training, [dict(validation[0], pattern="random", held_out=True)]
                                                + validation[1:]))
        self.assertIn("of the validation split is among the training samples",
                      refused(training + validation[:1], validation[1:]))
        self.assertIn("a held-out sample is read after the freeze and never before",
                      refused(training + [dict(validation[0], split="held_out")], validation[1:]))
        self.assertIn("the scene training-scene-0 is in the training and in the validation split",
                      refused(training, [dict(row, scene="training-scene-0") for row in validation]))
        self.assertIn("the matched pair", refused(training, [dict(row, pair=training[0]["pair"]) for row in validation]))
        self.assertIn("were not computed with one specification",
                      refused(training, [dict(row, spec_sha256="1" * 64) for row in validation]))
        self.assertIn("a training and a validation sample", refused(training, []))


if __name__ == "__main__":
    unittest.main()
