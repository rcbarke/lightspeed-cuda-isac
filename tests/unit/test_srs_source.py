#!/usr/bin/env python3
"""Implementation index I-07 unit gate, the source module (selector channel_sources):
python tests/unit/test_srs_source.py -v

The unit vectors of the card that need no array and no host: the sounding band of the default
entry at both cells, its sequence, its cadence, the least squares on a flat channel, and what is
accepted as an entry and refused as the input of the baseline. Standard library only.
"""

import cmath
import copy
import math
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.episodes import cell as cells  # noqa: E402
from ocudu_cuda_isac.sensing import sources  # noqa: E402
from ocudu_cuda_isac.sensing.sources import srs  # noqa: E402

CELLS = {name: cells.load(name) for name in cells.CELLS}


def entry_of(cell):
    return copy.deepcopy(CELLS[cell]["sources"]["srs"])


def facts_of(cell):
    profile, entry = CELLS[cell], CELLS[cell]["sources"]["srs"]
    return srs.facts(entry["configuration"], profile["carrier"]["scs_khz"], profile["carrier"]["carrier_hz"],
                     entry["period_slots"])


def refusal(case, action):
    with case.assertRaises(srs.SourceError) as caught:
        action()
    return str(caught.exception)


class BandTests(unittest.TestCase):
    def test_at_demo_20mhz_the_sounding_band_is_48_of_the_51_blocks(self):
        found = facts_of("demo_20mhz")
        self.assertEqual((found["sounding_blocks"], CELLS["demo_20mhz"]["carrier"]["grid_size_rb"]), (48, 51))
        self.assertEqual((found["pilots"], found["zadoff_chu_length"]), (288, 283))
        self.assertAlmostEqual(found["occupied_hz"], 17.28e6)
        self.assertEqual(round(found["delay_bin_ns"], 1), 57.9)

    def test_at_ota_100mhz_it_is_272_of_the_273_blocks(self):
        found = facts_of("ota_100mhz")
        self.assertEqual((found["sounding_blocks"], CELLS["ota_100mhz"]["carrier"]["grid_size_rb"]), (272, 273))
        self.assertEqual((found["pilots"], found["zadoff_chu_length"]), (1632, 1627))
        self.assertAlmostEqual(found["occupied_hz"], 97.92e6)
        self.assertEqual(round(found["delay_bin_ns"], 1), 10.2)

    def test_the_unambiguous_delay_is_16_67_us_at_both(self):
        for cell in CELLS:
            self.assertEqual(round(facts_of(cell)["unambiguous_delay_us"], 2), 16.67)

    def test_one_occasion_per_period_of_5_ms_is_200_per_second_and_8_57_m_s_either_way(self):
        for cell in CELLS:
            found = facts_of(cell)
            self.assertAlmostEqual(found["occasion_period_s"], 5e-3)
            self.assertAlmostEqual(found["occasions_per_second"], 200.0)
            self.assertEqual(round(found["unambiguous_path_rate_m_s"], 2), 8.57)

    def test_an_interval_of_32_occasions_spans_160_ms_with_a_doppler_bin_of_6_25_hz(self):
        found = srs.interval(32, 5e-3)
        self.assertAlmostEqual(found["span_s"], 0.160)
        self.assertAlmostEqual(found["doppler_bin_hz"], 6.25)
        self.assertAlmostEqual(srs.interval(8, 5e-3)["span_s"], 0.040)

    def test_a_path_that_shortens_by_1_m_s_has_a_doppler_of_plus_11_67_hz(self):
        self.assertEqual(round(srs.doppler_hz(-1.0, 3.5e9), 2), 11.67)
        self.assertLess(srs.doppler_hz(1.0, 3.5e9), 0)

    def test_the_first_column_of_the_table_is_the_one_that_the_cell_profiles_hold(self):
        self.assertEqual(tuple(row[0] for row in srs.BANDWIDTH[0]), cells.SRS_BLOCKS)
        self.assertEqual([len(column) for column in srs.BANDWIDTH], [64, 64, 64, 64])
        self.assertEqual((srs.BANDWIDTH[1][61], srs.BANDWIDTH[3][36]), ((136, 2), (12, 2)))


class SequenceTests(unittest.TestCase):
    def test_what_the_pin_derives_of_the_default_entry(self):
        for cell, length, zc in (("demo_20mhz", 288, 283), ("ota_100mhz", 1632, 1627)):
            self.assertEqual(srs.information(entry_of(cell)["configuration"]), {
                "sequence_length": length, "sequence_group": 1, "sequence_number": 0, "n_cs": 0, "n_cs_max": 8,
                "mapping_initial_subcarrier": 0, "comb_size": 2, "sounding_blocks": length // 6,
                "zadoff_chu_length": zc})

    def test_the_root_follows_the_single_precision_arithmetic_of_the_generator(self):
        self.assertEqual((srs.zadoff_chu_root(1, 0, 283), srs.zadoff_chu_root(1, 0, 1627)), (18, 105))
        self.assertEqual(srs.zadoff_chu_root(0, 0, 283), 9)
        self.assertEqual(srs.zadoff_chu_root(0, 1, 283), 10)

    def test_the_sequence_has_unit_magnitude_and_is_the_cyclic_extension_of_a_zadoff_chu_sequence(self):
        values = srs.sequence(1, 0, 0, 8, 288)
        self.assertEqual(len(values), 288)
        self.assertLess(max(abs(abs(value) - 1.0) for value in values), 1e-12)
        self.assertLess(max(abs(values[n + 283] - values[n]) for n in range(5)), 1e-9)
        self.assertEqual(values[0], 1 + 0j)
        # A Zadoff-Chu sequence of prime length is orthogonal to its own cyclic shifts.
        for lag in (1, 7, 141):
            total = sum(values[n] * values[(n + lag) % 283].conjugate() for n in range(283))
            self.assertLess(abs(total), 1e-8)

    def test_a_cyclic_shift_is_a_phase_that_grows_along_the_comb(self):
        plain, shifted = srs.sequence(1, 0, 0, 8, 288), srs.sequence(1, 0, 2, 8, 288)
        for n in (0, 1, 5, 287):
            self.assertLess(abs(shifted[n] - plain[n] * cmath.exp(2j * math.pi * 2 * n / 8)), 1e-9)

    def test_four_ports_share_the_comb_by_their_cyclic_shifts(self):
        made = dict(entry_of("demo_20mhz")["configuration"], nof_antenna_ports=4, cyclic_shift=4)
        self.assertEqual([srs.information(made, port)["n_cs"] for port in range(4)], [4, 6, 0, 2])
        self.assertEqual([srs.information(made, port)["mapping_initial_subcarrier"] for port in range(4)], [0, 1, 0, 1])

    def test_least_squares_on_a_flat_channel_recovers_it(self):
        channel = 0.3 - 0.4j
        for cell in CELLS:
            info = srs.information(entry_of(cell)["configuration"])
            reference = srs.sequence(1, 0, 0, 8, info["sequence_length"])
            estimates = [(channel * x) * x.conjugate() / abs(x) ** 2 for x in reference]
            self.assertLess(max(abs(value - channel) for value in estimates), 1e-12)


class RecordTests(unittest.TestCase):
    def test_the_mask_is_that_of_the_cell_profile_element_for_element(self):
        for cell, profile in CELLS.items():
            entry = profile["sources"]["srs"]
            elements = srs.mask(entry["configuration"])
            self.assertEqual([tuple(item) for item in elements], cells.source_elements(entry))
            self.assertEqual(srs.mask_sha256(elements), cells.mask_sha256(entry))

    def test_the_source_is_registered_beside_the_source_of_the_demonstration(self):
        # The registry is one per process. A run of the whole suite has loaded the module of a later step before
        # this case runs, and that module registers sources of its own beside these two. Both are held as
        # registered here, and the next case holds the two names and no other in an interpreter of its own.
        self.assertLessEqual({"pusch_dmrs", "srs"}, set(sources.names()))
        profile = CELLS["demo_20mhz"]
        record = sources.resolve("srs")({"scs_khz": 30, "sfn": 0, "slot": 7, "grid_size_rb": 51,
                                         "configuration": profile["sources"]["srs"]["configuration"]})
        self.assertEqual((record["schema"], record["source"], record["channel"], record["link_direction"]),
                         ("sensing-source/v1", "srs", "SRS", "uplink"))
        self.assertEqual((record["ports"], record["processor"]), ([0], {"name": "srs_estimator", "backend": None}))
        self.assertEqual((record["slot"]["symbols"], len(record["mask"]["index"]), record["mask"]["index"][0],
                          record["mask"]["index"][-1]), ([13], 288, [13, 0], [13, 574]))
        self.assertEqual((record["reference"]["amplitude"], record["reference"]["values"][0][0]), (1.0, [1.0, 0.0]))
        self.assertEqual(record["grid"], {"coordinates": "carrier", "symbols": 14, "subcarriers": 612})
        self.assertEqual(sources.validate(record), record)

    def test_the_registry_of_the_demonstration_is_not_edited_and_registers_one_source(self):
        said = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                               "from ocudu_cuda_isac.sensing import sources; print(sources.names()); "
                               "from ocudu_cuda_isac.sensing.sources import srs; import importlib; importlib.reload(srs); "
                               "print(sources.names())", str(ROOT / "src")], capture_output=True, text=True, check=False)
        self.assertEqual(said.stdout.split("\n")[:2], ["['pusch_dmrs']", "['pusch_dmrs', 'srs']"], said.stderr)

    def test_a_record_with_a_pilot_of_zero_power_is_refused(self):
        profile = CELLS["demo_20mhz"]
        record = srs.build({"scs_khz": 30, "sfn": 0, "slot": 7, "grid_size_rb": 51,
                            "configuration": profile["sources"]["srs"]["configuration"]})
        record["reference"]["values"][0][5] = [0.0, 0.0]
        self.assertIn("zero reference power", refusal(self, lambda: sources.validate(record)))

    def test_a_comb_that_leaves_the_grid_and_a_second_port_build_no_record(self):
        made = entry_of("ota_100mhz")["configuration"]
        common = {"scs_khz": 30, "sfn": 0, "slot": 7}
        self.assertIn("leaves the carrier grid", refusal(self, lambda: srs.build(
            dict(common, grid_size_rb=270, configuration=made))))
        self.assertIn("one transmit port", refusal(self, lambda: srs.build(
            dict(common, grid_size_rb=273, configuration=dict(made, nof_antenna_ports=2)))))
        self.assertIn("requires exactly", refusal(self, lambda: srs.build(dict(common, grid_size_rb=273))))


class EntryTests(unittest.TestCase):
    def grid(self, cell):
        return CELLS[cell]["carrier"]["grid_size_rb"], len(CELLS[cell]["tdd"]["pattern"])

    def test_the_default_entry_is_an_entry_and_the_input_of_the_baseline(self):
        for cell in CELLS:
            entry = entry_of(cell)
            found = srs.check_entry(entry, *self.grid(cell))
            self.assertEqual((found["occasions_per_period"], found["hops"], found["baseline_refusal"]), (1, [], None))
            self.assertIs(srs.baseline_input(entry), entry)

    def test_a_configuration_with_hopping_is_accepted_as_an_entry_and_refused_as_the_input_of_the_baseline(self):
        entry = entry_of("ota_100mhz")
        entry["configuration"].update(bandwidth_index=1, freq_hopping=0)
        found = srs.check_entry(entry, *self.grid("ota_100mhz"))
        self.assertEqual(found["hops"], ["frequency hopping (b_hop below B_SRS)"])
        self.assertIn("B_SRS is 1", refusal(self, lambda: srs.baseline_input(entry)))
        # The estimator of the pin asserts that the band does not hop: the entry builds no record.
        with self.assertRaises(srs.NotExecuted):
            srs.information(entry["configuration"])
        hopping = entry_of("demo_20mhz")
        hopping["configuration"]["hopping"] = "group_hopping"
        self.assertEqual(srs.check_entry(hopping, *self.grid("demo_20mhz"))["hops"], ["group hopping"])
        self.assertIn("group_hopping hopping of its sequence", refusal(self, lambda: srs.baseline_input(hopping)))

    def test_a_second_occasion_in_a_period_is_accepted_and_refused(self):
        entry = entry_of("demo_20mhz")
        entry["segments"] = [dict(entry["segments"][0], symbols=[12])] + entry["segments"]
        self.assertEqual(srs.check_entry(entry, *self.grid("demo_20mhz"))["occasions_per_period"], 2)
        self.assertIn("another number of occasions in a TDD period than one",
                      refusal(self, lambda: srs.baseline_input(entry)))

    def test_a_band_that_does_not_start_at_the_first_block_is_accepted_and_refused(self):
        for cell in CELLS:
            entry = entry_of(cell)
            entry["configuration"]["freq_shift"] = 1
            entry["band"]["start_rb"] = 1
            entry["segments"][0]["first_subcarrier"] = 12
            self.assertEqual(srs.check_entry(entry, *self.grid(cell))["hops"], [])
            self.assertEqual(srs.information(entry["configuration"])["mapping_initial_subcarrier"], 12)
            self.assertIn("does not start at the first block", refusal(self, lambda: srs.baseline_input(entry)))

    def test_the_refusals_are_those_of_the_cell_profile_module(self):
        for cell in CELLS:
            entry = entry_of(cell)
            variants = [entry]
            for change in ({"bandwidth_index": 1, "freq_hopping": 1}, {"hopping": "sequence_hopping"}, {"nof_symbols": 2,
                           "start_symbol": 12}, {"freq_shift": 1}, {"freq_position": 4}):
                other = entry_of(cell)
                other["configuration"].update(change)
                variants.append(other)
            for variant in variants:
                self.assertEqual(srs.baseline_refusal(variant), cells.srs_baseline_refusal(variant))

    def test_what_the_tables_do_not_hold_is_no_entry(self):
        grid = self.grid("demo_20mhz")
        for change, said in (({"comb_size": 3}, "comb"), ({"cyclic_shift": 8}, "cyclic shift"),
                             ({"configuration_index": 64}, "C_SRS"), ({"hopping": "both"}, "hopping")):
            entry = entry_of("demo_20mhz")
            entry["configuration"].update(change)
            self.assertIn(said, refusal(self, lambda: srs.check_entry(entry, *grid)))
        wide = entry_of("demo_20mhz")
        wide["configuration"]["freq_shift"] = 4
        wide["band"]["start_rb"] = 4
        self.assertIn("48 of 48 blocks from block 4", refusal(self, lambda: srs.check_entry(wide, *grid)))


if __name__ == "__main__":
    unittest.main()
