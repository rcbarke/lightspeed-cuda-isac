#!/usr/bin/env python3
"""Unit cases of the reading of the Framework's channel filters (a follow-up of workshop step I-10).

scripts/framework_filter_reading.py writes the arithmetic of free_energy_filter and of
weighted_threshold_filter of the pinned Aerial Framework again in NumPy and applies it to the
least squares of a synthetic channel. These cases hold what the tool is for: its configurations
are those that the study hands the receiver, a filter that keeps every delay returns the least
squares, and on the synthetic channel the filtered estimate lies under the least squares at low
SNR and above it at 30 dB, by about what the run of I-10 recorded there. Nothing here is a
measurement of the Framework.

    python tests/unit/test_framework_filter_reading.py -v
"""

import ast
from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the tool is NumPy where it is imported, and its filters and its channel are formed with it"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

# The hosted workflow runs the twin suite on two interpreters without NumPy, where this module loads, the
# cases that import the tool skip and the case that reads its text runs.
if np is not None:
    import framework_filter_reading as reading  # noqa: E402


class Reading(unittest.TestCase):
    @unittest.skipIf(np is None, NEEDS)
    def test_the_configurations_are_those_that_the_study_hands_the_receiver(self):
        tree = ast.parse((ROOT / "adapters/aerial_framework/tap.py").read_text())
        configs = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                       and getattr(node.targets[0], "id", None) == "FILTER_CONFIGS")
        for name, config in reading.FILTER_CONFIGS.items():
            self.assertEqual(config, configs[name], name)
        self.assertEqual((reading.PILOTS, reading.SPACING_HZ), (273 * 6, 60e3))

    @unittest.skipIf(np is None, NEEDS)
    def test_a_filter_that_keeps_every_delay_returns_the_least_squares(self):
        generator = np.random.default_rng(3)
        estimate = reading.channel(4, generator) + 0.1 * generator.standard_normal((4, reading.PILOTS))
        kept, cutoff = reading.free_energy_filter(estimate, 2048, 0.0, 2048, 2048, 50.0)
        self.assertEqual(list(cutoff), [2048] * 4)
        self.assertLess(reading.error_db(kept, estimate), -200)
        whole = reading.weighted_threshold_filter(estimate, 2048, 50.0, 0.0, -1e9)
        self.assertLess(reading.error_db(whole, estimate), -200)
        back = reading.delay_compensate(reading.delay_compensate(estimate, 50.0), 50.0, forward=False)
        self.assertLess(reading.error_db(back, estimate), -200)

    @unittest.skipIf(np is None, NEEDS)
    def test_the_filters_lie_under_the_least_squares_at_low_snr_and_above_it_at_30_db(self):
        rows = {row["snr_db"]: row for row in reading.reading([10.0, 20.0, 30.0])}
        for level, row in rows.items():
            # A pilot of the grant carries twice the power of a data element.
            self.assertAlmostEqual(row["least_squares_db"], -(level + 3.0), delta=0.2)
        gain = {level: (row["free_energy_filter_db"] - row["least_squares_db"],
                        row["weighted_threshold_filter_db"] - row["least_squares_db"]) for level, row in rows.items()}
        self.assertLess(max(gain[10.0]), -8.0)
        self.assertLess(max(gain[20.0]), -3.0)
        # What the run of I-10 recorded at 30 dB: 1.5 dB above the least squares and 3.8 dB above, on the pair.
        self.assertTrue(0.5 < gain[30.0][0] < 3.5, gain[30.0])
        self.assertTrue(2.5 < gain[30.0][1] < 5.5, gain[30.0])
        self.assertGreater(gain[30.0][1], gain[30.0][0])
        # The cutoff of the free energy rises with the SNR and the error under it does not fall with the noise.
        self.assertLess(rows[10.0]["free_energy_cutoff_median"], rows[30.0]["free_energy_cutoff_median"])
        self.assertGreater(rows[30.0]["free_energy_filter_db"], -34.0)

    def test_the_tool_says_that_it_is_a_reading_and_names_the_run_that_measures(self):
        text = (ROOT / "scripts/framework_filter_reading.py").read_text()
        self.assertTrue(text.isascii())
        self.assertIn("What it says is a reading and no measurement.", text)
        self.assertIn("python scripts/framework_replay.py research --capture", text)
        self.assertNotIn("import jax", text)


if __name__ == "__main__":
    unittest.main()
