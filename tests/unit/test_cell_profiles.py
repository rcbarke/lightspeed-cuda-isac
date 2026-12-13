#!/usr/bin/env python3
"""Unit gate of implementation index I-02 (Sprint 6.14, selector cell_profiles): the cell as a registered axis.

The vectors of the card, each checked against the record cell-profile/v1 of the tree and against
src/ocudu_cuda_isac/episodes/cell.py. Standard library only: no device, no build and no simulator.

    python tests/unit/test_cell_profiles.py -v
"""

import contextlib
import copy
import io
import json
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.episodes import cell  # noqa: E402
from ocudu_cuda_isac.episodes import grant as grants  # noqa: E402
from ocudu_cuda_isac.episodes.cell import CellError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

DEMO, OTA = "demo_20mhz", "ota_100mhz"
GRANTS = {OTA: ("configs/grants/ota_273prb_4rx.json", "configs/grants/table2_273prb_1rx.json",
                "configs/grants/two_prb_offset_273.json"),
          DEMO: ("configs/grants/demo_51prb_4rx.json", "configs/grants/table2_51prb_1rx.json",
                 "configs/grants/two_prb_offset.json")}
PIN_SRS_TABLE = ROOT / "ext/ocudu-deepsig-cuda-inline/lib/ran/srs/srs_bandwidth_configuration.cpp"


def refusal(case, action):
    with case.assertRaises(CellError) as caught:
        action()
    return str(caught.exception)


def record(path):
    return json.loads((ROOT / path).read_text(encoding="ascii"))


class Profiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = cell.registry(ROOT)
        cls.derived = {name: cell.derived(profile) for name, profile in cls.profiles.items()}

    def changed(self, name=OTA):
        return copy.deepcopy(self.profiles[name])


class CardNumbers(Profiles):
    def test_ota_100mhz_has_3276_subcarriers_on_98_28_mhz_and_a_delay_bin_of_10_2_ns_against_54_5(self):
        ota, demo = self.derived[OTA], self.derived[DEMO]
        self.assertEqual((ota["blocks"], ota["subcarriers"], ota["occupied_hz"]), (273, 3276, 98_280_000))
        self.assertEqual((demo["blocks"], demo["subcarriers"], demo["occupied_hz"]), (51, 612, 18_360_000))
        self.assertEqual((round(ota["delay_bin_ns"], 1), round(demo["delay_bin_ns"], 1)), (10.2, 54.5))
        self.assertEqual((ota["fft_size"], ota["sample_rate_hz"]), (4096, 122_880_000))
        self.assertEqual((demo["fft_size"], demo["sample_rate_hz"]), (1024, 30_720_000))
        self.assertEqual((ota["slot_us"], ota["tdd_period_ms"], ota["uplink_slots_per_period"]), (500.0, 5.0, 3))

    def test_the_comb_holds_1638_pilots_and_the_unambiguous_delay_is_16_67_us_in_both_cells(self):
        self.assertEqual(self.derived[OTA]["pilots_per_dmrs_symbol"], 1638)
        self.assertEqual(self.derived[DEMO]["pilots_per_dmrs_symbol"], 306)
        for name in cell.CELLS:
            self.assertEqual(round(self.derived[name]["unambiguous_delay_us"], 2), 16.67)
            self.assertEqual(self.derived[name]["dmrs_symbols"], 2)

    def test_the_estimate_is_26208_values_and_104832_bytes_and_the_stored_grid_733824_bytes(self):
        ota, demo = self.derived[OTA], self.derived[DEMO]
        self.assertEqual(ota["o3"], {"shape": [2, 273, 4, 12], "values": 26_208, "bytes_fp16": 104_832,
                                     "bytes_complex64": 209_664})
        self.assertEqual(ota["grid"], {"shape": [4, 14, 3276], "values": 183_456, "bytes_stored": 733_824,
                                       "bytes_complex64": 1_467_648})
        self.assertEqual(ota["o2"], {"shape": [4, 2, 1638], "values": 13_104, "bytes": 104_832})
        self.assertEqual((demo["o3"]["values"], demo["o3"]["bytes_fp16"], demo["o2"]["bytes"]), (4896, 19_584, 19_584))

    def test_a_window_of_three_slots_holds_78624_estimates_against_14688_in_the_demonstration(self):
        self.assertEqual(self.derived[OTA]["window"], {"slots": 3, "estimates": 78_624})
        self.assertEqual(self.derived[DEMO]["window"], {"slots": 3, "estimates": 14_688})

    def test_an_opportunity_of_a_stored_pair_is_about_5_4_times_that_of_the_demonstration(self):
        ota, demo = self.derived[OTA]["episode"], self.derived[DEMO]["episode"]
        self.assertEqual((ota["bytes_per_opportunity"], demo["bytes_per_opportunity"]), (4_402_944, 822_528))
        self.assertEqual(round(ota["bytes_per_opportunity"] / demo["bytes_per_opportunity"], 2), 5.35)

    def test_the_two_cells_differ_in_bandwidth_and_in_nothing_else(self):
        differs = cell.one_factor(self.profiles[DEMO], self.profiles[OTA])
        self.assertEqual(differs, ["carrier.channel_bandwidth_mhz", "carrier.fft_size", "carrier.grid_size_rb"])
        for name in cell.CELLS:
            profile = self.profiles[name]
            self.assertEqual(profile["tdd"], {"pattern": "DDDDDDSUUU", "ul_slots": [7, 8, 9]})
            self.assertEqual(profile["antennas"], {"rx_ports": 4, "rx_spacing_wavelengths": 0.5, "tx_ports": 1,
                                                   "layers": 1})
            self.assertEqual((profile["pusch"]["mcs"], profile["pusch"]["dmrs"]["symbols"],
                              profile["pusch"]["dmrs"]["config_type"]), ({"table": "qam64", "index": 10}, [2, 11], 1))
        self.assertEqual((self.profiles[DEMO]["status"], self.profiles[OTA]["status"]),
                         ("frozen_demonstration", "study"))


class Refusals(Profiles):
    def test_an_artifact_of_demo_20mhz_offered_to_a_plan_of_ota_100mhz_is_refused_with_both_names(self):
        for step, count in ((1, 612), (2, 306)):
            artifact = {"schema": "cusense-artifact/v1", "input": {"spec": {"support": {
                "first_subcarrier": 0, "subcarrier_step": step, "subcarriers": count, "dmrs_symbols": 2, "rx": 4}}}}
            self.assertEqual(cell.require(DEMO, artifact, "the artifact", self.profiles), DEMO)
            said = refusal(self, lambda: cell.require(OTA, artifact, "the artifact cusense-o3", self.profiles))
            self.assertIn("the artifact cusense-o3 was made for the cell demo_20mhz and is offered to the cell "
                          "ota_100mhz", said)
        wide = {"support": {"subcarrier_step": 2, "subcarriers": 1638}}
        self.assertEqual(cell.of_record(wide, self.profiles), OTA)
        self.assertIn("ota_100mhz", refusal(self, lambda: cell.require(DEMO, wide, "the engine", self.profiles)))

    def test_a_profile_whose_block_count_does_not_fit_its_fft_size_is_refused(self):
        small = self.changed()
        small["carrier"]["fft_size"] = 2048
        self.assertIn("273 blocks are 3276 subcarriers and do not fit an FFT of 2048 points: the profile needs 4096",
                      refusal(self, lambda: cell.check_profile(small)))
        loose = self.changed(DEMO)
        loose["carrier"]["fft_size"] = 4096   # it holds the grid, and it is not the size of this cell
        self.assertIn("the profile needs 1024 points", refusal(self, lambda: cell.check_profile(loose)))
        over = self.changed(DEMO)
        over["carrier"]["grid_size_rb"] = 106
        self.assertIn("do not fit an FFT of 1024 points", refusal(self, lambda: cell.check_profile(over)))
        narrow = self.changed()
        narrow["carrier"]["channel_bandwidth_mhz"] = 80
        self.assertIn("occupy more than the channel of 80 MHz", refusal(self, lambda: cell.check_profile(narrow)))

    def test_a_grant_record_names_its_cell_by_its_carrier_and_is_refused_on_another(self):
        for name, other in ((OTA, DEMO), (DEMO, OTA)):
            for path in GRANTS[name]:
                grant = record(path)
                self.assertEqual(cell.of_grant(grant, self.profiles), name, path)
                said = refusal(self, lambda: cell.require(other, grant, f"the grant record {grant['grant_id']}",
                                                          self.profiles))
                self.assertIn(f"was made for the cell {name} and is offered to the cell {other}", said)
        stray = record(GRANTS[OTA][0])
        stray["carrier"]["grid_size_rb"] = 106
        self.assertIn("is no registered cell", refusal(self, lambda: cell.of_grant(stray, self.profiles)))

    def test_the_base_grant_of_each_cell_is_the_pusch_layout_of_its_profile(self):
        for name in cell.CELLS:
            found, departs = cell.default_grant(self.profiles[name], record(GRANTS[name][0]))
            self.assertEqual((found, departs), (name, []))
            self.assertEqual(cell.default_grant(self.profiles[name], record(GRANTS[name][1]))[1],
                             ["mcs", "rx_ports", "n_cell_id"])
            self.assertEqual(cell.default_grant(self.profiles[name], record(GRANTS[name][2]))[1],
                             ["band", "rx_ports", "n_cell_id"])
        with self.assertRaises(CellError):
            cell.default_grant(self.profiles[DEMO], record(GRANTS[OTA][0]))

    def test_an_episode_set_a_plan_and_an_engine_name_their_cell_and_a_record_without_one_is_refused(self):
        for name, other, path in ((OTA, DEMO, "configs/episodes/smoke_set_100.json"),
                                  (DEMO, OTA, "configs/episodes/smoke_set.json"),
                                  (OTA, DEMO, "configs/episodes/reference_pair_100.json"),
                                  (DEMO, OTA, "configs/episodes/demo_set.json")):
            made = record(path)
            made["grant"] = record(str(Path(path).parent / made["grant"]))   # as a stored set carries it
            self.assertEqual(cell.of_record(made, self.profiles), name, path)
            self.assertIn(f"made for the cell {name}", refusal(self, lambda: cell.require(other, made, "the set",
                                                                                         self.profiles)))
        self.assertEqual(cell.require(OTA, {"schema": "sense-plan/v1", "cell": OTA}, "the plan", self.profiles), OTA)
        self.assertEqual(cell.of_record({"cell_profile": DEMO}, self.profiles), DEMO)
        self.assertIn("the plan was made for the cell demo_20mhz and is offered to the cell ota_100mhz",
                      refusal(self, lambda: cell.require(OTA, {"cell": DEMO}, "the plan", self.profiles)))
        self.assertIn("names no cell", refusal(self, lambda: cell.require(OTA, {"schema": "x"}, "the record",
                                                                          self.profiles)))
        self.assertIn("is no registered cell", refusal(self, lambda: cell.of_record({"cell": "lab_40mhz"},
                                                                                   self.profiles)))
        self.assertIn("spans the grid of no registered cell",
                      refusal(self, lambda: cell.of_support({"subcarrier_step": 1, "subcarriers": 1272}, self.profiles)))
        self.assertIn("spans the grid of no registered cell",
                      refusal(self, lambda: cell.of_support({"subcarrier_step": 1, "subcarriers": 612, "rx": 2},
                                                            self.profiles)))

    def test_every_rule_of_a_profile_is_refused(self):
        def broken(change, name=OTA):
            profile = self.changed(name)
            change(profile)
            return refusal(self, lambda: cell.check_profile(profile))

        self.assertIn("unsupported cell profile schema", broken(lambda p: p.update(schema="cell-profile/v2")))
        self.assertIn("is no entry of the axis cell", broken(lambda p: p.update(cell="lab_40mhz")))
        self.assertIn("status is", broken(lambda p: p.update(status="frozen")))
        self.assertIn("requires exactly", broken(lambda p: p.pop("tdd")))
        self.assertIn("repeats in a frame", broken(lambda p: p["tdd"].update(pattern="DDSUU" + "U")))
        self.assertIn("lists every uplink slot", broken(lambda p: p["tdd"].update(ul_slots=[7, 8])))
        self.assertIn("one transmit port with one uplink layer", broken(lambda p: p["antennas"].update(layers=2)))
        self.assertIn("configuration type 1", broken(lambda p: p["pusch"]["dmrs"].update(config_type=2)))
        self.assertIn("once each, in order", broken(lambda p: p["pusch"]["dmrs"].update(symbols=[11, 2])))
        self.assertIn("the default entry of every source", broken(lambda p: p["sources"].pop("prs")))
        self.assertIn("the DM-RS of the PUSCH layout of the profile",
                      broken(lambda p: p["pusch"]["dmrs"].update(symbols=[2, 7, 11])))
        self.assertIn("cannot read the profile", refusal(self, lambda: cell.load(OTA, ROOT / "docs")))
        self.assertIn("is no entry of the axis cell", refusal(self, lambda: cell.load("lab_40mhz")))


class Sources(Profiles):
    def facts(self, name, source):
        return self.derived[name]["sources"][source]

    def test_each_profile_holds_the_default_entry_of_every_source_on_a_legal_slot(self):
        self.assertEqual(set(cell.SOURCES), set(ws.AXES["source"]))
        self.assertEqual(tuple(ws.AXES["cell"]), cell.CELLS)
        for name in cell.CELLS:
            sources = self.profiles[name]["sources"]
            self.assertEqual(set(sources), set(cell.SOURCES))
            slots = {source: sources[source]["slot"] for source in cell.SOURCES}
            self.assertEqual(slots, {"pusch_dmrs": 7, "pucch_dmrs": 8, "pdsch_dmrs": 2, "pdcch_dmrs": 1, "srs": 7,
                                     "csi_rs": 3, "prs": 4, "ssb": 0})
            for source in cell.SOURCES:
                entry = sources[source]
                self.assertEqual(entry["period_slots"], 10, source)   # one occasion per TDD period of 5 ms
                self.assertEqual(self.facts(name, source)["occasions_per_second"], 200.0)
                self.assertEqual(entry["observed_at"], "gnb" if source in cell.UPLINK else "ue")
                self.assertTrue(entry["configuration"] and entry["processor"], source)
                self.assertRegex(self.facts(name, source)["mask_sha256"], r"^[0-9a-f]{64}$")

    def test_the_default_srs_entry_has_the_numbers_of_the_card_of_sprint_6_9(self):
        demo, ota = cell.srs_facts(self.profiles[DEMO]), cell.srs_facts(self.profiles[OTA])
        self.assertEqual((demo["c_srs"], demo["sounding_blocks"], demo["pilots"], demo["zadoff_chu_length"]),
                         (12, 48, 288, 283))
        self.assertEqual((ota["c_srs"], ota["sounding_blocks"], ota["pilots"], ota["zadoff_chu_length"]),
                         (61, 272, 1632, 1627))
        self.assertEqual((demo["occupied_hz"], round(demo["delay_bin_ns"], 1)), (17_280_000, 57.9))
        self.assertEqual((ota["occupied_hz"], round(ota["delay_bin_ns"], 1)), (97_920_000, 10.2))
        for facts in (demo, ota):
            self.assertEqual(round(facts["unambiguous_delay_us"], 2), 16.67)
            self.assertEqual(facts["occasions_per_second"], 200.0)
            self.assertEqual(round(facts["unambiguous_path_rate_m_s"], 2), 8.57)   # at 3.5 GHz, either way
            self.assertIsNone(facts["baseline_refusal"])
        made = self.profiles[OTA]["sources"]["srs"]["configuration"]
        self.assertEqual((made["nof_antenna_ports"], made["nof_symbols"], made["comb_size"], made["bandwidth_index"],
                          made["freq_hopping"], made["hopping"], made["periodicity"]),
                         (1, 1, 2, 0, 0, "neither", {"slots": 10, "offset": 7}))
        # 32 occasions span 160 ms with a Doppler bin of 6.25 Hz, and 1 m/s of shortening is +11.67 Hz.
        self.assertEqual(32 / ota["occasions_per_second"], 0.16)
        self.assertEqual(ota["occasions_per_second"] / 32, 6.25)
        self.assertEqual(round(self.profiles[OTA]["carrier"]["carrier_hz"] / cell.SPEED_OF_LIGHT_M_S, 2), 11.67)

    def test_an_srs_entry_that_departs_is_accepted_as_an_entry_and_refused_as_the_input_of_the_baseline(self):
        hop = self.changed()
        hop["sources"]["srs"]["configuration"]["bandwidth_index"] = 1
        cell.check_profile(hop)
        self.assertIn("B_SRS is 1", cell.srs_baseline_refusal(hop["sources"]["srs"]))
        twice = self.changed()
        twice["sources"]["srs"]["segments"][0]["symbols"] = [12, 13]
        twice["sources"]["srs"]["configuration"]["bandwidth_index"] = 1   # an entry beside the default
        cell.check_profile(twice)
        self.assertIsNotNone(cell.srs_baseline_refusal(twice["sources"]["srs"]))
        moved = self.changed()
        moved["sources"]["srs"]["configuration"]["freq_shift"] = 1
        self.assertIn("does not start at the first block", cell.srs_baseline_refusal(moved["sources"]["srs"]))
        wrong = self.changed()
        wrong["sources"]["srs"]["configuration"]["configuration_index"] = 12
        self.assertIn("C_SRS 12 sounds 48 blocks", refusal(self, lambda: cell.check_profile(wrong)))

    def test_the_table_of_the_sounding_band_is_that_of_the_pin(self):
        self.assertEqual((len(cell.SRS_BLOCKS), cell.srs_blocks(12), cell.srs_blocks(61), cell.srs_blocks(0),
                          cell.srs_blocks(63)), (64, 48, 272, 4, 272))
        self.assertEqual(list(cell.SRS_BLOCKS), sorted(cell.SRS_BLOCKS))
        self.assertTrue(all(blocks % 4 == 0 for blocks in cell.SRS_BLOCKS))
        if PIN_SRS_TABLE.is_file():   # the pinned source, where this checkout holds it
            text = PIN_SRS_TABLE.read_text(encoding="utf-8")
            first = text[text.index("table0"):text.index("table1", text.index("table0") + 6)]
            self.assertEqual(tuple(int(blocks) for blocks, _ in re.findall(r"\{(\d+),\s*(\d+)\}", first)),
                             cell.SRS_BLOCKS)

    def test_pdcch_pucch_and_pdsch_occupy_the_subcarriers_the_card_names(self):
        for name in cell.CELLS:
            sources = self.profiles[name]["sources"]
            pdcch = cell.source_elements(sources["pdcch_dmrs"])
            self.assertEqual(sorted({subcarrier % 12 for _, subcarrier in pdcch}), [1, 5, 9])
            self.assertEqual((len(pdcch), sorted({symbol for symbol, _ in pdcch})), (144, [0, 1]))
            pucch = cell.source_elements(sources["pucch_dmrs"])
            self.assertEqual(sorted({subcarrier % 12 for _, subcarrier in pucch}), [1, 4, 7, 10])
            self.assertEqual(sources["pucch_dmrs"]["configuration"]["format"], 2)   # format 0 carries no DM-RS
            self.assertEqual(cell.source_elements(sources["pdsch_dmrs"]), cell.source_elements(sources["pusch_dmrs"]))
            # A source of one block spans 360 kHz, 2.78 us. A CORESET of 24 blocks spans 8.64 MHz, 115.7 ns.
            self.assertEqual((self.facts(name, "pucch_dmrs")["occupied_hz"],
                              round(self.facts(name, "pucch_dmrs")["delay_bin_ns"] / 1e3, 2)), (360_000, 2.78))
            self.assertEqual((self.facts(name, "pdcch_dmrs")["occupied_hz"],
                              round(self.facts(name, "pdcch_dmrs")["delay_bin_ns"], 1)), (8_640_000, 115.7))
        self.assertEqual(self.facts(OTA, "pdsch_dmrs")["occupied_hz"], 98_280_000)

    def test_the_ssb_spans_20_blocks_at_both_cells_and_the_bandwidth_of_the_cell_is_no_factor_of_it(self):
        for name, first_block in ((DEMO, 15), (OTA, 126)):
            entry, facts = self.profiles[name]["sources"]["ssb"], self.facts(name, "ssb")
            self.assertEqual(entry["band"], {"start_rb": first_block, "blocks": 20})
            self.assertEqual((facts["occupied_hz"], round(facts["delay_bin_ns"], 1), facts["pilots_per_occasion"]),
                             (7_200_000, 138.9, 127 + 127 + 144))
            start = 12 * first_block
            by_signal = {}
            for segment in entry["segments"]:
                by_signal.setdefault(segment["signal"], []).extend(cell.segment_elements(segment))
            self.assertEqual(sorted(by_signal), ["dmrs_pbch", "pss", "sss"])
            self.assertEqual(by_signal["pss"], [(2, start + 56 + index) for index in range(127)])
            self.assertEqual(by_signal["sss"], [(4, start + 56 + index) for index in range(127)])
            # The DM-RS of the PBCH: every fourth subcarrier from v = PCI mod 4 = 1, 60 + 24 + 60.
            dmrs = sorted(by_signal["dmrs_pbch"])
            self.assertEqual([sum(symbol == wanted for symbol, _ in dmrs) for wanted in (3, 4, 5)], [60, 24, 60])
            self.assertEqual({(subcarrier - start) % 4 for _, subcarrier in dmrs}, {1})
            self.assertEqual(entry["configuration"]["offset_to_pointA"], 2 * first_block)

    def test_csi_rs_and_prs_lie_on_the_widest_band_in_multiples_of_four_blocks(self):
        for name, blocks in ((DEMO, 48), (OTA, 272)):
            sources = self.profiles[name]["sources"]
            self.assertEqual((sources["csi_rs"]["band"]["blocks"], sources["prs"]["band"]["blocks"]), (blocks, blocks))
            csi = cell.source_elements(sources["csi_rs"])
            self.assertEqual((len(csi), sorted({subcarrier % 12 for _, subcarrier in csi})), (3 * blocks, [0, 4, 8]))
            prs = cell.source_elements(sources["prs"])
            self.assertEqual(len(prs), 12 * blocks)   # comb 2 over two symbols, offsets 0 and 1
            self.assertEqual({(symbol, subcarrier % 2) for symbol, subcarrier in prs}, {(2, 0), (3, 1)})
            self.assertEqual(sources["prs"]["configuration"]["freq_alloc"], [0, blocks])
            self.assertEqual(sources["csi_rs"]["configuration"]["nof_rb"], blocks)

    def test_two_sources_that_claim_one_element_and_a_pilot_named_twice_are_refused(self):
        clash = self.changed()
        clash["sources"]["csi_rs"]["slot"] = clash["sources"]["prs"]["slot"]
        clash["sources"]["csi_rs"]["segments"][0]["symbols"] = [2]
        said = refusal(self, lambda: cell.check_profile(clash))
        self.assertIn("claim one element: slot 4, symbol 2, subcarrier 0", said)
        self.assertTrue("csi_rs" in said and "prs" in said)
        twice = self.changed()
        twice["sources"]["ssb"]["segments"].append(dict(twice["sources"]["ssb"]["segments"][0]))
        self.assertIn("duplicate pilot", refusal(self, lambda: cell.check_profile(twice)))
        outside = self.changed()
        outside["sources"]["pdcch_dmrs"]["segments"][0]["count"] = 73
        self.assertIn("leaves its band", refusal(self, lambda: cell.check_profile(outside)))
        beyond = self.changed(DEMO)
        beyond["sources"]["csi_rs"]["band"]["blocks"] = 52
        self.assertIn("leaves the grid of 51 blocks", refusal(self, lambda: cell.check_profile(beyond)))
        downlink = self.changed()
        downlink["sources"]["pucch_dmrs"]["slot"] = 2
        self.assertIn("lies in slot 2, which is D", refusal(self, lambda: cell.check_profile(downlink)))
        uplink = self.changed()
        uplink["sources"]["ssb"]["slot"] = 9
        self.assertIn("which is U", refusal(self, lambda: cell.check_profile(uplink)))
        empty = self.changed()
        empty["sources"]["prs"]["segments"] = []
        self.assertIn("nonempty list of segments", refusal(self, lambda: cell.check_profile(empty)))


class Tree(Profiles):
    def test_the_profiles_of_the_tree_are_ascii_records_beside_the_frozen_ones(self):
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        files = [cell.path_of(key, ROOT) for key in cell.CELLS] + [ROOT / path for path in GRANTS[OTA]] \
            + [ROOT / "configs/episodes/reference_pair_100.json", ROOT / "configs/episodes/smoke_set_100.json",
               ROOT / "src/ocudu_cuda_isac/episodes/cell.py", Path(__file__)]
        for path in files:
            data = path.read_bytes()
            self.assertTrue(data.isascii(), path.name)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower().encode("ascii"), data.lower(), path.name)
        # The records that define the demonstration cell have the bytes of its baseline.
        frozen = json.loads((ROOT / "experiments/demo/baseline.json").read_text(encoding="utf-8"))["frozen"]
        for path in ("configs/grants/demo_51prb_4rx.json", "configs/episodes/demo_set.json",
                     "configs/grants/table2_51prb_1rx.json", "configs/grants/two_prb_offset.json"):
            self.assertEqual(cell.file_sha256(ROOT / path), frozen[path], path)

    def test_the_draft_of_protocol_w_holds_the_hash_of_both_profiles(self):
        protocol = json.loads((ROOT / "experiments/infocom_ws/protocol.json").read_text(encoding="ascii"))
        for name in cell.CELLS:
            slot = protocol["cell_profiles"][name]
            self.assertEqual((slot["record"], slot["built_in"]), (cell.SCHEMA, "I-02"))
            self.assertEqual(slot["sha256"], cell.file_sha256(cell.path_of(name, ROOT)), name)
        made = ws.check_protocol(protocol, ROOT / "experiments/infocom_ws")
        self.assertIn(made["status"], ("draft", "frozen"))   # the freeze of I-15 keeps both hashes
        self.assertEqual(made["cell_profiles"], 2)

    def test_the_grants_of_the_new_cell_carry_the_blocks_the_card_states(self):
        base = grants.load(ROOT / GRANTS[OTA][0])
        self.assertEqual((base.grant_id, base.grid_subcarriers, base.prb_count, len(base.pilot_index), base.tbs_bits,
                          len(base.tb), base.mcs_index, base.rx_ports, base.dmrs["symbols"]),
                         ("ota-273prb-4rx", 3276, 273, 2 * 1638, 52_224, 6528, 10, [0, 1, 2, 3], [2, 11]))
        self.assertEqual([base.subcarrier_offset_hz(0), base.subcarrier_offset_hz(3275)], [-49_140_000, 49_110_000])
        row = grants.load(ROOT / GRANTS[OTA][1])
        self.assertEqual((row.tbs_bits, round(row.tbs_bits / 1000, 1), row.derived()["codeblocks"],
                          row.derived()["modulation"]), (295_176, 295.2, 36, "256QAM"))   # the row of Table II
        offset, frozen = grants.load(ROOT / GRANTS[OTA][2]), grants.load(ROOT / GRANTS[DEMO][2])
        self.assertEqual((offset.tb, offset.crb_start, offset.pilot_index, offset.pilot_reference),
                         (frozen.tb, frozen.crb_start, frozen.pilot_index, frozen.pilot_reference))
        self.assertEqual((offset.grid_subcarriers, frozen.grid_subcarriers), (3276, 612))
        for path in GRANTS[OTA]:   # a slot grant and a payload grant are named by a suffix behind a dot
            self.assertNotIn(".", grants.load(ROOT / path).grant_id)

    def test_the_module_is_of_the_standard_library_and_its_command_says_what_it_checked(self):
        source = (ROOT / "src/ocudu_cuda_isac/episodes/cell.py").read_text(encoding="ascii")
        imported = set(re.findall(r"^(?:import|from) ([a-z_\.]+)", source, re.MULTILINE))
        self.assertEqual(imported, {"argparse", "hashlib", "json", "math", "pathlib", "sys"})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cell.main(["check"]), 0)
        self.assertIn("ota_100mhz: 273 blocks, 3276 subcarriers, 98.28 MHz, FFT 4096, 8 sources", out.getvalue())
        self.assertIn("the two cells differ in: carrier.channel_bandwidth_mhz, carrier.fft_size, carrier.grid_size_rb",
                      out.getvalue())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cell.main(["show", OTA]), 0)
        shown = json.loads(out.getvalue())
        self.assertEqual((shown["cell"], shown["sha256"], shown["srs"]["pilots"]),
                         (OTA, cell.profile_sha256(self.profiles[OTA]), 1632))


if __name__ == "__main__":
    unittest.main()
