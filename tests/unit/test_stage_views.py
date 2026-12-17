#!/usr/bin/env python3
"""Unit tests of the four receiver stages on one pilot support (implementation index I-06, selector domain_matrix).

ocudu_cuda_isac.episodes.stage_views forms the grid at ingress and its least squares for whole
arrays. Each of its two kernels is held here against the scalar reference that an accepted sprint
fixed, value by value and bit for bit: the channel application of Sprint 2.3
(ocudu_cuda_isac.episodes.grid_apply.apply and stored) and the pilot least squares of Sprint 3.1
(ocudu_cuda_isac.sensing.pilot_ls.ls). The control of the step follows from the two: on the pilot
support the least squares of the grid at ingress is the record of the observer.

    python tests/unit/test_stage_views.py -v
"""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import numpy as np
except ImportError:  # the gate of the step runs where NumPy is
    np = None

if np is not None:
    from ocudu_cuda_isac.episodes import grid_apply  # noqa: E402
    from ocudu_cuda_isac.episodes import stage_views as views  # noqa: E402
    from ocudu_cuda_isac.episodes.stage_views import StageViewError  # noqa: E402
    from ocudu_cuda_isac.sensing import obs  # noqa: E402
    from ocudu_cuda_isac.sensing import pilot_ls as o2_reference  # noqa: E402
    try:  # the stand-in of the receiver replay fits and scores with PyTorch; the kernels need NumPy alone
        import torch  # noqa: F401
    except ImportError:
        double = front = None
    else:
        import domain_matrix_double as double  # noqa: E402
        front = double.front
else:
    double = front = None

NEEDS = "the stages are formed with NumPy"
NEEDS_DOUBLE = "the stand-in of the receiver replay needs NumPy and PyTorch"


def bits(values):
    return np.ascontiguousarray(values, dtype="<c8").view("<u4")


def random_complex(generator, shape, scale=1.0):
    return (scale * (generator.standard_normal(shape) + 1j * generator.standard_normal(shape))).astype("<c8")


@unittest.skipIf(np is None, NEEDS)
class ArithmeticTests(unittest.TestCase):
    def setUp(self):
        self.generator = np.random.Generator(np.random.PCG64(20261210))

    def test_the_grid_is_that_of_the_channel_application_bit_for_bit(self):
        rx, symbols, subcarriers = 2, 3, 16
        for gain in (1.0, 0.37, 1234.5):
            x = random_complex(self.generator, (symbols, subcarriers))
            h = random_complex(self.generator, (rx, symbols, subcarriers), 0.01)
            w = random_complex(self.generator, (rx, symbols, subcarriers), 0.001)
            wanted = grid_apply.stored(grid_apply.apply((rx, 1, symbols, subcarriers), [complex(v) for v in x.ravel()],
                                                        [complex(v) for v in h.ravel()], [complex(v) for v in w.ravel()],
                                                        gain))
            found = views.grid_values(h, x[None], w, gain)
            self.assertTrue(np.array_equal(bits(found), bits(np.array(wanted, dtype="<c8").reshape(found.shape))))

    def test_bf16_rounds_to_the_nearest_even_of_sixteen_bits(self):
        values = np.concatenate([self.generator.standard_normal(4096).astype("<f4") * 10.0 ** self.generator.integers(-6, 6, 4096),
                                 np.array([0.0, -0.0, 1.0, 1.00390625, 1.01171875, 3.4e38], dtype="<f4")]).astype("<f4")
        found = views.bf16(values)
        wanted = [grid_apply.stored([complex(float(value), 0.0)])[0].real for value in values]
        self.assertTrue(np.array_equal(found.view("<u4"), np.array(wanted, dtype="<f4").view("<u4")))
        self.assertTrue((found.view("<u4") & 0xFFFF == 0).all())

    def test_the_least_squares_is_that_of_the_observer_bit_for_bit(self):
        received = random_complex(self.generator, (2, 2, 24), 3.0)
        reference = random_complex(self.generator, (2, 24))
        found, valid = views.least_squares(received, reference[None])
        for index in np.ndindex(received.shape):
            value, ok = o2_reference.ls(complex(received[index]), complex(reference[index[1:]]))
            self.assertTrue(ok and valid[index])
            self.assertEqual(bits(np.array([value])).tolist(), bits(np.array([found[index]])).tolist())

    def test_an_estimate_that_is_not_finite_is_zero_and_not_valid(self):
        received = np.array([[1e38 + 1e38j, 1 + 1j]], dtype="<c8")
        reference = np.array([[1e-10 + 0j, 1 + 0j]], dtype="<c8")
        found, valid = views.least_squares(received, reference)
        self.assertEqual(valid.tolist(), [[False, True]])
        self.assertEqual(complex(found[0, 0]), 0j)
        self.assertEqual(o2_reference.ls(complex(received[0, 0]), complex(reference[0, 0]))[1], False)
        with self.assertRaisesRegex(StageViewError, "zero reference power"):
            views.least_squares(received, np.zeros((1, 2), dtype="<c8"))

    def test_a_gain_that_is_no_positive_number_is_refused(self):
        one = np.ones((1, 1, 1), dtype="<c8")
        for gain in (0, -1.0, float("nan"), "1"):
            with self.assertRaises(StageViewError):
                views.grid_values(one, one, one, gain)
            with self.assertRaises(StageViewError):
                views.scaled_channel(one, gain)


@unittest.skipIf(double is None, NEEDS_DOUBLE)
class StageTests(unittest.TestCase):
    """One opportunity of the unit grant of the double: the four stages from H, X and W and from two records."""

    @classmethod
    def setUpClass(cls):
        generator = np.random.Generator(np.random.PCG64(5))
        shape = (double.RX, double.GRID_SYMBOLS, double.SUBCARRIERS)
        cls.x = np.exp(0.5j * np.pi * generator.integers(0, 4, shape[1:])).astype("<c8")
        cls.h, cls.w = random_complex(generator, shape, 0.7), random_complex(generator, shape, 0.01)
        cls.lattice = views.Lattice(double.Source([cls.x[symbol, subcarrier] for symbol in front.SYMBOLS
                                                   for subcarrier in double.PILOTS]))
        cls.values, cls.valid = double.reference_estimate(cls.h, cls.x, cls.w)
        cls.o2 = front.o2_record(cls.values.transpose(0, 2, 1), 7, 0, opportunity=41)
        cls.held = np.repeat(cls.values.transpose(0, 2, 1), 2, axis=1)
        cls.o3 = front.o3_record(cls.held, 7, 0, opportunity=41)

    def test_o1_equals_o2_on_the_pilot_support(self):
        found, valid = views.o1_view(self.lattice, self.h, self.x, self.w, double.GAIN)
        record, bits_of_record = views.o2_view(self.o2)
        self.assertTrue(valid.all() and bits_of_record.all())
        self.assertTrue(np.array_equal(bits(found), bits(record)))
        compared = views.compare(found, valid, record, bits_of_record, {"absolute": 0.0, "relative": 0.0})
        self.assertEqual((compared["bit_identical"], compared["beyond_tolerance"], compared["validity_differs"]),
                         (found.size, 0, 0))
        self.assertTrue(views.within(views.merge_comparisons([compared, compared])))

    def test_a_grid_formed_with_another_noise_is_not_within_the_tolerance(self):
        found, valid = views.o1_view(self.lattice, self.h, self.x, 2 * self.w, double.GAIN)
        compared = views.compare(found, valid, *views.o2_view(self.o2), {"absolute": 1e-9, "relative": 4e-6})
        self.assertGreater(compared["beyond_tolerance"], 0)
        self.assertFalse(views.within(compared))

    def test_o0_is_the_channel_as_it_enters_the_grid(self):
        found, valid = views.o0_view(self.lattice, self.h, double.GAIN)
        wanted = (double.GAIN * self.h.astype(np.complex128))[:, list(front.SYMBOLS)][:, :, double.PILOTS]
        self.assertTrue(valid.all())
        self.assertLess(float(np.abs(found - wanted).max()), 1e-6)
        self.assertEqual(found.shape, tuple(self.o2.shape))

    def test_o3_is_the_estimate_at_the_pilot_subcarriers_widened_once(self):
        found, valid = views.o3_view(self.o3, self.o2)
        wanted = self.values.real.astype("<f2").astype("<f4") + 1j * self.values.imag.astype("<f2").astype("<f4")
        self.assertTrue(valid.all())
        self.assertTrue(np.array_equal(bits(found), bits(wanted.astype("<c8"))))
        swapped = front.o3_record(self.held[::-1], 7, 0, opportunity=41, antenna_map=[1, 0])
        again, _ = views.o3_view(swapped, self.o2)
        self.assertTrue(np.array_equal(bits(again), bits(found)))

    def test_records_of_two_opportunities_or_two_layouts_are_refused(self):
        with self.assertRaisesRegex(StageViewError, "not of one opportunity"):
            views.o3_view(front.o3_record(self.held, 7, 0, opportunity=42), self.o2)
        # A record that is neither the estimate of the receiver nor an estimate on the pilot support is refused
        # by its layout. A record in the layout of the observer is the second of the two since I-10, and has the
        # case below.
        layout = {name: number for number, name in obs.LAYOUTS.items()}["ocudu_o1_cbf16"]
        other = obs.Record(dict(self.o3.header, layout=layout), self.o3.host, self.o3.mask, self.o3.payload)
        with self.assertRaisesRegex(StageViewError, "ocudu_o3_fp16"):
            views.o3_view(other, self.o2)
        with self.assertRaisesRegex(StageViewError, "layout of the observer"):
            views.o2_view(self.o3)
        narrow = front.o3_record(self.held[:, :24], 7, 0, opportunity=41)
        with self.assertRaisesRegex(StageViewError, "outside the allocation"):
            views.o3_view(narrow, self.o2)

    def test_a_view_keeps_the_header_of_its_opportunity_and_names_its_steps(self):
        values, valid = views.o0_view(self.lattice, self.h, double.GAIN)
        valid = valid.copy()
        valid[0, 0, 0] = False
        view = views.view_record(self.o2, values, valid, views.STEPS["o0_reference"])
        for name in ("episode", "opportunity", "absolute_slot", "stage", "layout", "antenna_map", "t_first_sample"):
            self.assertEqual(view.header[name], self.o2.header[name])
        self.assertEqual((view.header["producer_steps"], view.header["valid"]), (0, values.size - 1))
        self.assertEqual(views.step_names(views.steps_of(self.o2)), [obs.STEPS[1]])
        again, bits_of_view = views.o2_view(view)
        self.assertFalse(bits_of_view[0, 0, 0])
        self.assertEqual(complex(again[0, 0, 0]), 0j)
        self.assertEqual(self.o2.header["producer_steps"], 1)
        with self.assertRaisesRegex(StageViewError, "does not fit"):
            views.view_record(self.o2, values[:1], valid[:1], 0)

    def test_an_estimate_on_the_pilot_support_is_read_as_the_record_of_its_opportunity(self):
        # The import of a second receiver (I-10) writes its filtered estimate in the layout of the observer, on the
        # pilots of its O2 record. Such a record is read as a view of that opportunity and is not refused by its
        # layout: the planes in the order of the O2 record, and the refusals of an estimate of the receiver.
        held = self.values.transpose(0, 2, 1)
        found, valid = views.o3_view(self.o2, self.o2)
        wanted, known = views.o2_view(self.o2)
        self.assertTrue(np.array_equal(bits(found), bits(wanted)))
        self.assertTrue(np.array_equal(valid, known) and valid.all())
        swapped = front.o2_record(held[::-1], 7, 0, opportunity=41, antenna_map=[1, 0])
        again, _ = views.o3_view(swapped, self.o2)
        self.assertTrue(np.array_equal(bits(again), bits(found)))
        with self.assertRaisesRegex(StageViewError, "not of one opportunity"):
            views.o3_view(front.o2_record(held, 7, 0, opportunity=42), self.o2)
        with self.assertRaisesRegex(StageViewError, "does not lie on the pilots"):
            views.o3_view(front.o2_record(held[:, :-1], 7, 0, opportunity=41), self.o2)
        with self.assertRaisesRegex(StageViewError, "not taken on one array"):
            views.o3_view(front.o2_record(held, 7, 0, opportunity=41, antenna_map=[2, 3]), self.o2)

    def test_a_hole_of_the_rectangle_is_invalid_in_every_stage(self):
        source = double.Source([self.x[symbol, subcarrier] for symbol in front.SYMBOLS for subcarrier in double.PILOTS])
        source.cells[1][3] = None
        lattice = views.Lattice(source)
        for values, valid in (views.o1_view(lattice, self.h, self.x, self.w, double.GAIN),
                              views.o0_view(lattice, self.h, double.GAIN)):
            self.assertFalse(valid[:, 1, 3].any())
            self.assertEqual(int(valid.sum()), valid.size - double.RX)
            self.assertTrue((values[:, 1, 3] == 0).all())


if __name__ == "__main__":
    unittest.main()
