#!/usr/bin/env python3
"""Implementation index I-09 unit gate (selector channel_sources, the six further sources):
python tests/unit/test_further_sources.py -v

The unit vectors of the card of the step, and the code between a research set and a row:

  * the masks of the card: PDCCH DM-RS on subcarriers 1, 5 and 9 of every block of its REGs,
    PUCCH format 2 on 1, 4, 7 and 10, format 1 on all twelve on alternate symbols from the
    first, PDSCH type 1 on the comb of PUSCH, and format 0 refused;
  * the figures of the card: one block spans 360 kHz and 2.78 us, a CORESET of 24 blocks 8.64 MHz
    and 115.7 ns, the SSB 20 blocks and 7.2 MHz with 138.9 ns at both cells, and the PDSCH DM-RS
    of ota_100mhz 98.28 MHz;
  * the mask of every source in the source module is the mask of the cell profile, element for
    element, and a fixture whose mask or whose values differ is refused before a replay;
  * the values of the second implementation, by the digests that were held against the
    generators of the pinned source on its host path before the step was delivered;
  * least squares on a known flat channel recovers it for every source; a reference of zero
    power and two sources that claim one element of a slot are refused;
  * the job behind the double of the tool, on small sets of the tracer double: every source at
    both cells, a blocked source with its reason, a resumed job, and the rows under their
    checkers with the seeded faults refused.

No simulator, no OCUDU build and no GPU.
"""

import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

try:
    import numpy as np
    import torch  # noqa: F401 - the trainer that Sprint 3.4 accepted fits the head of the chain with it
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the plan and the job of the step form the windows of the chain, with NumPy and the trainer of Sprint 3.4"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.episodes import cell as cells  # noqa: E402
from ocudu_cuda_isac.evaluation import further_sources as fs  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.sensing import sources  # noqa: E402
from ocudu_cuda_isac.sensing.sources import further  # noqa: E402
import further_stage as tool  # noqa: E402

if np is not None:
    from ocudu_cuda_isac.episodes import further_sources as evaluator  # noqa: E402
    from ocudu_cuda_isac.episodes import stage_views as views  # noqa: E402
    import further_sources_double as double  # noqa: E402

STUDY = ROOT / "experiments/infocom_ws/sources/further.json"
# The first sixteen digits of the SHA-256 of the stored values of one occasion, as complex64 in the order of the
# mask, for the default entry of each source in the first slot of a frame that holds it and ten slots later. Each
# was held against the grid that source_fixture wrote with the generator of the pinned source, value for value.
HELD = {
    "demo_20mhz": {"ssb": ("bf10bd3a78204790", "bf10bd3a78204790"), "pdsch_dmrs": ("8b4215020f35f3e3", "fdaf6dedf81f3ed8"),
                   "pdcch_dmrs": ("242a2214751a36b7", "7daf93ee41b479aa"), "pucch_dmrs": ("f71fc5bd4a82a8a3", "b434cba161952950"),
                   "csi_rs": ("0f4b3e99caa49369", "e6328a8bd95ebd40"), "prs": ("09d1169b93d2f2fa", "78787e1fc841efa9")},
    "ota_100mhz": {"ssb": ("bf10bd3a78204790", "bf10bd3a78204790"), "pdsch_dmrs": ("c7b4945037fafa4b", "f418eb4d90ec9fe5"),
                   "pdcch_dmrs": ("242a2214751a36b7", "7daf93ee41b479aa"), "pucch_dmrs": ("f71fc5bd4a82a8a3", "b434cba161952950"),
                   "csi_rs": ("ce5436f477478c8a", "fbbc3cd84f439760"), "prs": ("423d5b317669d25a", "a9091229d9d3ac7f")},
}


def refusal(case, action, kinds=(ValueError,)):
    with case.assertRaises(kinds) as caught:
        action()
    return str(caught.exception)


def digest_of(found):
    """The digest of the stored values of an occasion. A negative zero is the zero that it equals."""
    data = b"".join(struct.pack("<ff", further.stored(value).real + 0.0, further.stored(value).imag + 0.0)
                    for _, _, value in found)
    return hashlib.sha256(data).hexdigest()[:16]


class SourceModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = {name: cells.load(name) for name in cells.CELLS}

    def entry(self, cell, source):
        return self.profiles[cell]["sources"][source], self.profiles[cell]["carrier"]["grid_size_rb"]

    def test_the_six_sources_are_registered_beside_the_source_of_the_demonstration_in_the_order_of_the_card(self):
        self.assertEqual(further.NAMES, ("ssb", "pdsch_dmrs", "pdcch_dmrs", "pucch_dmrs", "csi_rs", "prs"))
        self.assertLessEqual(set(further.NAMES) | {"pusch_dmrs"}, set(sources.names()))
        entry, grid = self.entry("demo_20mhz", "csi_rs")
        record = sources.resolve("csi_rs")({"scs_khz": 30, "sfn": 0, "slot": entry["slot"], "grid_size_rb": grid,
                                           "configuration": entry["configuration"]})
        self.assertEqual((record["source"], record["link_direction"], len(record["mask"]["index"])), ("csi_rs", "downlink", 144))
        self.assertEqual(record["processor"], {"name": "nzp_csi_rs_generator", "backend": None})

    def test_the_masks_of_the_card(self):
        for cell in cells.CELLS:
            entry, grid = self.entry(cell, "pdcch_dmrs")
            found = further.mask("pdcch_dmrs", entry["configuration"], grid)
            self.assertEqual(sorted({subcarrier % 12 for _, subcarrier in found}), [1, 5, 9])
            self.assertEqual(len(found), 2 * 24 * 3)
            entry, grid = self.entry(cell, "pucch_dmrs")
            found = further.mask("pucch_dmrs", entry["configuration"], grid)
            self.assertEqual([subcarrier for symbol, subcarrier in found if symbol == 12], [1, 4, 7, 10])
            first = dict(entry["configuration"], format=1, start_symbol_index=0, nof_symbols=14)
            found = further.pucch_mask(first, grid)
            self.assertEqual(sorted({symbol for symbol, _ in found}), [0, 2, 4, 6, 8, 10, 12])
            self.assertEqual(sorted(subcarrier for symbol, subcarrier in found if symbol == 0), list(range(12)))
            self.assertIn("PUCCH format 0 carries no DM-RS: it is refused as a pilot source",
                          refusal(self, lambda: further.pucch_mask(dict(entry["configuration"], format=0), grid)))
            pdsch, pusch = (cells.source_elements(self.profiles[cell]["sources"][name]) for name in ("pdsch_dmrs", "pusch_dmrs"))
            self.assertEqual(pdsch, pusch)

    def test_the_figures_of_the_card(self):
        def facts(cell, source):
            entry, grid = self.entry(cell, source)
            carrier = self.profiles[cell]["carrier"]
            return further.facts(further.mask(source, entry["configuration"], grid), entry["band"]["blocks"],
                                 carrier["scs_khz"], carrier["carrier_hz"], entry["period_slots"])

        one = facts("demo_20mhz", "pucch_dmrs")
        self.assertEqual((one["blocks"], one["occupied_hz"], round(one["delay_bin_ns"] / 1e3, 2)), (1, 360e3, 2.78))
        coreset = facts("ota_100mhz", "pdcch_dmrs")
        self.assertEqual((coreset["blocks"], coreset["occupied_hz"], round(coreset["delay_bin_ns"], 1)), (24, 8.64e6, 115.7))
        for cell in cells.CELLS:  # the bandwidth of the cell is no factor of the row of the SSB
            block = facts(cell, "ssb")
            self.assertEqual((block["blocks"], block["occupied_hz"], round(block["delay_bin_ns"], 1)), (20, 7.2e6, 138.9))
        wide = facts("ota_100mhz", "pdsch_dmrs")
        self.assertEqual((wide["blocks"], wide["occupied_hz"]), (273, 98.28e6))
        self.assertEqual(wide["occupied_hz"], 12 * 273 * 30e3)
        self.assertEqual((one["occasions_per_second"], round(one["unambiguous_path_rate_m_s"], 2)), (200.0, 8.57))

    def test_the_mask_of_every_source_is_that_of_the_cell_profile_element_for_element(self):
        for cell in cells.CELLS:
            for source in further.NAMES:
                entry, grid = self.entry(cell, source)
                found = further.mask(source, entry["configuration"], grid)
                self.assertEqual([tuple(item) for item in found], cells.source_elements(entry), (cell, source))
                self.assertEqual(further.mask_sha256(found), cells.mask_sha256(entry))

    def test_the_values_are_those_that_were_held_against_the_generators_of_the_pin(self):
        for cell in cells.CELLS:
            for source in further.NAMES:
                entry, grid = self.entry(cell, source)
                found = tuple(digest_of(further.occasion(source, entry["configuration"], slot, grid))
                              for slot in (entry["slot"], entry["slot"] + 10))
                self.assertEqual(found, HELD[cell][source], (cell, source))
                # Five of the six read the number of the slot. Their mask does not.
                self.assertEqual(found[0] != found[1], further.slot_dependent(source), source)

    def test_the_arithmetic_of_the_pin(self):
        self.assertEqual(further.gold(1, 8), [0, 0, 0, 0, 0, 0, 1, 0])
        self.assertEqual(further.pss(1)[:8], [1, 1, 1, -1, -1, 1, 1, -1])
        self.assertEqual(further.sss(0, 1)[:8], [-1, 1, -1, 1, 1, -1, 1, -1])
        self.assertEqual(further.stored(complex(further.part_amplitude(), -further.part_amplitude())),
                         complex(0.70703125, -0.70703125))
        # The DM-RS of PDSCH at the amplitude of two CDM groups without data is stored as one.
        self.assertEqual(further.bf16(further.part_amplitude(1.4125375446227544)), 1.0)
        self.assertEqual(len(further.gold(12345, 100, 7)), 100)
        self.assertEqual(further.gold(12345, 100, 7), further.gold(12345, 107)[7:])

    def test_refusals_of_an_entry(self):
        entry, grid = self.entry("demo_20mhz", "pdsch_dmrs")
        zero = dict(entry["configuration"], amplitude=0.0)
        self.assertIn("zero reference power", refusal(self, lambda: further.occasion("pdsch_dmrs", zero, 2, grid)))
        self.assertIn("claim one element: slot 3, symbol 4, subcarrier 0",
                      refusal(self, lambda: further.claims({"csi_rs": (3, [(4, 0), (4, 4)]), "prs": (3, [(4, 0)])})))
        self.assertEqual(further.claims({"csi_rs": (3, [(4, 0)]), "prs": (4, [(4, 0)])}), 2)
        self.assertIn("unknown further source", refusal(self, lambda: further.occasion("srs", {}, 0, grid)))
        self.assertIn("requires exactly", refusal(self, lambda: further.occasion("prs", {"comb_size": 2}, 0, grid)))
        wide = dict(entry["configuration"], rb_mask=[0, grid + 1])
        self.assertIn("inside the grid", refusal(self, lambda: further.occasion("pdsch_dmrs", wide, 2, grid)))
        pucch, _ = self.entry("demo_20mhz", "pucch_dmrs")
        first = dict(pucch["configuration"], format=1, start_symbol_index=0, nof_symbols=14)
        said = refusal(self, lambda: further.occasion("pucch_dmrs", first, 8, grid))
        self.assertIn("accepted as an entry, with its mask, and is not staged", said)
        prs, _ = self.entry("demo_20mhz", "prs")
        self.assertIn("the slot of a frame must be an integer from 0 to 19",
                      refusal(self, lambda: further.occasion("prs", prs["configuration"], 20, grid)))

    @unittest.skipIf(np is None, NEEDS)
    def test_least_squares_on_a_known_flat_channel_recovers_it_for_every_source(self):
        gain = np.complex64(0.5 - 0.25j)
        for cell in cells.CELLS:
            for source in further.NAMES:
                entry, grid = self.entry(cell, source)
                found = further.occasion(source, entry["configuration"], entry["slot"], grid)
                x = np.array([further.stored(value) for _, _, value in found]).astype("<c8")
                h = np.full((1, x.size), gain, dtype="<c8")
                stored = views.grid_values(h, x[None, :], np.zeros(h.shape, dtype="<c8"), 1.0)
                squares, valid = views.least_squares(stored, x[None, :])
                self.assertTrue(valid.all())
                # The rounding of the stored grid, complex bf16, and nothing else.
                self.assertLess(float(np.max(np.abs(squares - h) / abs(gain))), 0.004, (cell, source))


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = json.loads(STUDY.read_text(encoding="ascii"))
        cls.profiles = {name: cells.load(name) for name in cells.CELLS}

    def changed(self, **fields):
        made = copy.deepcopy(self.study)
        for key, value in fields.items():
            if isinstance(value, dict) and isinstance(made.get(key), dict):
                made[key].update(value)
            else:
                made[key] = value
        return made

    def test_the_study_of_the_tree_is_declared_for_six_sources_at_both_cells(self):
        study = fs.check_study(copy.deepcopy(self.study))
        self.assertEqual(study["sources"], list(further.NAMES))
        self.assertEqual(list(study["cells"]), ["demo_20mhz", "ota_100mhz"])
        self.assertEqual((study["window"]["occasions"], study["targets"]["common"]), (8, {"alerts": 5, "of": 144}))
        self.assertEqual((study["floor"]["value"], study["floor"]["of"]), (0.75, "pusch_dmrs"))
        self.assertTrue(STUDY.read_bytes().isascii())

    def test_a_study_that_departs_from_the_card_is_refused(self):
        order = list(reversed(self.study["sources"]))
        self.assertIn("in the order of the card", refusal(self, lambda: fs.check_study(self.changed(sources=order))))
        one = {"demo_20mhz": self.study["cells"]["demo_20mhz"]}
        self.assertIn("names both cells", refusal(self, lambda: fs.check_study(dict(self.study, cells=one))))
        self.assertIn("with the window mean removed",
                      refusal(self, lambda: fs.check_study(self.changed(chain={"static": "none"}))))
        self.assertIn("declares the quantization",
                      refusal(self, lambda: fs.check_study(self.changed(replay={"quantization": "none"}))))
        self.assertIn("the floor of rule 14",
                      refusal(self, lambda: fs.check_study(self.changed(floor={"of": "srs"}))))
        self.assertIn("requires exactly", refusal(self, lambda: fs.check_study(self.changed(latency={}))))

    def test_a_downlink_source_is_observed_through_one_plane_and_the_uplink_source_on_every_port(self):
        for cell, profile in self.profiles.items():
            for source in further.NAMES:
                planes = fs.planes_of(profile, source, self.study)
                self.assertEqual(planes, [0, 1, 2, 3] if source == "pucch_dmrs" else [0], (cell, source))
        far = self.changed(replay={"downlink_plane": 7})
        self.assertIn("is no element of the array", refusal(self, lambda: fs.planes_of(self.profiles["demo_20mhz"], "ssb", far)))

    def test_the_chain_reads_one_regular_comb_of_each_source(self):
        wanted = {"ssb": ("dmrs_pbch", [3, 5], 4, 60, 120, 398), "pdsch_dmrs": ("dmrs", [2, 11], 2, 306, 612, 612),
                  "pdcch_dmrs": ("dmrs", [0, 1], 4, 72, 144, 144), "pucch_dmrs": ("dmrs", [12, 13], 3, 4, 8, 8),
                  "csi_rs": ("nzp_csi_rs", [4], 4, 144, 144, 144), "prs": ("prs", [2], 2, 288, 288, 576)}
        for source, expected in wanted.items():
            view = fs.view_of(self.profiles["demo_20mhz"], source, self.study)
            self.assertEqual((view["signal"], view["symbols"], view["step"], view["count"], view["elements"], view["of"]),
                             expected, source)
        # The DM-RS of the PBCH spans the 240 subcarriers of the block at both cells.
        for profile in self.profiles.values():
            self.assertEqual(round(fs.view_of(profile, "ssb", self.study)["delay_bin_ns"], 1), 138.9)

    @unittest.skipIf(np is None, NEEDS)
    def test_the_plan_resolves_without_a_set_and_names_the_order_of_the_card(self):
        plan, _, _ = tool.resolve()
        self.assertEqual((plan["index"], plan["mode"], plan["sources"]), ("I-09", "job", list(further.NAMES)))
        self.assertEqual(plan["sha256"], fs.sha256_of({key: value for key, value in plan.items() if key != "sha256"}))
        lines = []
        tool.describe(plan, tool.default_job(plan), say=lines.append)
        self.assertIn("order: ssb, pdsch_dmrs, pdcch_dmrs, pucch_dmrs, csi_rs, prs, each at demo_20mhz and then at "
                      "ota_100mhz", "\n".join(lines))
        probe, _, _ = tool.resolve(probe=True)
        self.assertEqual(tool.binding_of(probe), tool.binding_of(plan))
        self.assertNotEqual(probe["sha256"], plan["sha256"])

    def test_the_planned_cells_of_the_draft_name_the_six_sources_at_both_cells(self):
        records = ws.Records(ROOT / "experiments/infocom_ws")
        ws.check_records(records)
        mine = fs.planned_cells(records.cells)
        self.assertEqual(set(mine), {fs.row_id(cell, source) for cell in fs.CELL_SHORT for source in fs.SOURCES})
        for cell in mine.values():
            downlink = cell["run"]["axes"]["source"] != "pucch_dmrs"
            self.assertEqual(fs.DOWNLINK_LABEL in cell.get("labels", []), downlink, cell["id"])
            self.assertEqual(cell["paired_with"], f"f3-{fs.CELL_SHORT[cell['cell_profile']]}-pusch_dmrs")
            self.assertEqual(cell["reports"], ["detection"])  # a source reports accuracy alone (rule 7)


@unittest.skipIf(np is None, NEEDS)
class JobTests(unittest.TestCase):
    """The quick job behind the double of the tool, on small sets of the tracer double, once for the class."""

    @classmethod
    def setUpClass(cls):
        cls.temp = Path(tempfile.mkdtemp(prefix="i09-unit-"))
        cls.addClassCleanup(shutil.rmtree, cls.temp, ignore_errors=True)
        cls.data = double.shared_sets()
        cls.path, cls.study = double.study_of(cls.temp, data=cls.data)
        cls.saved = (tool.launch, tool.find_tool)
        tool.launch, tool.find_tool = double.launch, double.find_tool
        cls.addClassCleanup(lambda: setattr(tool, "launch", cls.saved[0]) or setattr(tool, "find_tool", cls.saved[1]))
        cls.plan, cls.study, cls.protocol = tool.resolve(cls.path, probe=True)
        cls.job = cls.temp / "job"
        cls.lines = []
        cls.status = tool.run(cls.plan, cls.study, cls.protocol, cls.job, host_held=True, say=cls.lines.append)
        cls.matrix = json.loads((cls.job / tool.MATRIX_FILE).read_text(encoding="ascii"))
        cls.chains = json.loads((cls.job / tool.CHAINS_FILE).read_text(encoding="ascii"))

    def row(self, source, cell="demo_20mhz"):
        return copy.deepcopy(next(row for row in self.matrix["rows"] if (row["source"], row["cell"]) == (source, cell)))

    def chain(self, source, cell="demo_20mhz", oracle=False):
        return copy.deepcopy(next(row for row in self.chains["rows"] if row["id"] == fs.row_id(cell, source, oracle)))

    def test_the_job_stages_every_source_at_both_cells_in_the_order_of_the_card(self):
        self.assertEqual(self.status, 0, "\n".join(self.lines))
        self.assertTrue(tool.complete(self.plan, self.job))
        self.assertEqual([(row["source"], row["cell"]) for row in self.matrix["rows"]],
                         [(source, cell) for source in fs.SOURCES for cell in fs.CELL_SHORT])
        self.assertEqual({row["state"] for row in self.matrix["rows"]}, {"staged"})
        fs.check_matrix(self.matrix)
        fs.check_chains(self.chains)
        # Each source at the first cell and then at the second, before the next source is begun.
        finished = [line.split(": ")[1] for line in self.lines if line.startswith("further_stage: ") and " row: finished" in line]
        self.assertEqual(finished[:4], ["demo_20mhz ssb row", "ota_100mhz ssb row", "demo_20mhz pdsch_dmrs row",
                                        "ota_100mhz pdsch_dmrs row"])
        self.assertEqual(finished[-1], "ota_100mhz prs row")
        # One launch of the tool for each source at each cell, and no other process.
        mine = [words for words in double.LAUNCHED if str(self.job) in " ".join(words)]
        self.assertEqual(len(mine), 12)

    def test_a_row_states_what_the_card_asks_and_carries_no_detection(self):
        row = self.row("ssb", "ota_100mhz")
        self.assertEqual(len(set(row["mask"]["agree"].values())), 1)
        self.assertEqual((row["band"]["blocks"], row["band"]["occupied_hz"], round(row["resolution"]["delay_bin_ns"], 1)),
                         (20, 7.2e6, 138.9))
        self.assertEqual((row["link_direction"], row["observed_at"], row["labels"], row["processor"]["planes"]),
                         ("downlink", "ue", [fs.DOWNLINK_LABEL], [0]))
        self.assertEqual((row["cadence"]["occasions_per_second"], row["cadence"]["window"]["occasions"]), (200.0, 8))
        self.assertFalse(row["evidence"]["o3_executed"]["yields"])
        self.assertEqual(row["controls"]["values_against_the_source_module"]["values_that_differ"], 0)
        self.assertLess(row["controls"]["flat_channel"]["largest_relative_error"], 0.004)
        for group in ws.OPEN_GROUPS:
            self.assertEqual(row["eligible"]["occasions"][group]["replayed"], row["eligible"]["occasions"][group]["of"])
        self.assertIsNone(fs.whole(row))
        pucch = self.row("pucch_dmrs")
        self.assertEqual((pucch["link_direction"], pucch["labels"], pucch["processor"]["planes"]), ("uplink", [], [0, 1, 2, 3]))
        self.assertTrue(pucch["processor"]["proof"]["passed"])
        self.assertIn("carries a latency or a detection", refusal(self, lambda: fs.check_row(dict(row, detection={}))))
        self.assertIn("carries a latency or a detection", refusal(self, lambda: fs.check_row(dict(row, latency={}))))

    def test_seeded_faults_of_a_row_are_refused(self):
        row = self.row("csi_rs")
        other = dict(row["mask"], agree=dict(row["mask"]["agree"], pin="0" * 64))
        self.assertIn("is one digest of three", refusal(self, lambda: fs.check_row(dict(row, mask=other))))
        self.assertIn(f"carries the label {fs.DOWNLINK_LABEL}", refusal(self, lambda: fs.check_row(dict(row, labels=[]))))
        executed = dict(row["evidence"], o3_executed={"yields": True})
        self.assertIn("no executed estimate", refusal(self, lambda: fs.check_row(dict(row, evidence=executed))))
        unproven = dict(self.row("pucch_dmrs"))
        unproven["processor"] = dict(unproven["processor"], proof=None)
        self.assertIn("proven by the receiver of the pin", refusal(self, lambda: fs.check_row(unproven)))
        short = dict(self.matrix, rows=[item for item in self.matrix["rows"] if item["source"] != "prs"])
        self.assertIn("one row for each of the six sources at each cell", refusal(self, lambda: fs.check_matrix(short)))
        held = copy.deepcopy(row)
        held["eligible"]["occasions"]["held_out"] = {"replayed": 1, "of": 1}
        self.assertIn("training and validation entries only (rule 1)", refusal(self, lambda: fs.check_row(held)))

    def test_the_row_of_the_chain_states_its_window_its_two_targets_and_its_floor(self):
        row, oracle = self.chain("pdcch_dmrs"), self.chain("pdcch_dmrs", oracle=True)
        self.assertEqual((row["stage"], row["group"], row["cells"]), ("o2_pilot_ls", "validation", ["f3-20-pdcch_dmrs"]))
        self.assertEqual(row["window"]["occasions"], 8)
        self.assertAlmostEqual(row["window"]["acquisition_ms"], 35.07, places=1)
        self.assertEqual(set(row["by_condition"]), {"all", "snr_db", "clutter"})
        self.assertEqual(row["operating_point"]["common"]["alerts"], 5)
        self.assertEqual(row["floor"]["of"], "pusch_dmrs")
        self.assertEqual(row["under_floor"], not row["floor"]["holds"])
        # The oracle finds moving power where the target moves, and none where the room is static.
        self.assertEqual((oracle["stage"], oracle["operating_point"]), ("o0_reference", None))
        found = oracle["detection"]
        self.assertEqual((found["target_present"]["detected"], found["target_absent"]["alerts"]),
                         (found["target_present"]["of"], 0))
        self.assertIn("held_out is read under the frozen protocol alone",
                      refusal(self, lambda: fs.check_chain_row(dict(row, group="held_out"))))
        self.assertIn("does not state the acquisition time", refusal(self, lambda: fs.check_chain_row(dict(row, window={}))))
        self.assertIn("reported as that and is no blocked row",
                      refusal(self, lambda: fs.check_chain_row(dict(row, under_floor=not row["under_floor"]))))
        loud = copy.deepcopy(row)
        loud["detection"]["target_absent"].update(alerts=row["operating_point"]["allowed"] + 1,
                                                  quiet=row["detection"]["target_absent"]["eligible"]
                                                  - row["operating_point"]["allowed"] - 1)
        self.assertIn("where its operating point allows", refusal(self, lambda: fs.check_chain_row(loud)))

    def test_a_fixture_that_differs_is_refused_before_anything_is_replayed(self):
        profile = cells.load("demo_20mhz")
        target = self.temp / "bind"
        for seeded, words in (("value", "values differ"), ("hash", "does not have the hash"), ("mask", "differs from the mask"),
                              ("proof", "did not prove the reference of pucch_dmrs")):
            shutil.rmtree(target, ignore_errors=True)
            source = "pucch_dmrs" if seeded == "proof" else "prs"
            shutil.copytree(self.job / "demo_20mhz" / "fixture" / source, target)
            (target / "source.json").unlink()
            report = json.loads((target / evaluator.NATIVE_REPORT).read_text(encoding="ascii"))
            item = report["sources"][0]["occasions"][0]
            if seeded in ("value", "hash"):
                data = bytearray((target / item["x"]["file"]).read_bytes())
                place = next(index for index in range(0, len(data), 8) if any(data[index:index + 8]))
                data[place + 3] ^= 0x80
                (target / item["x"]["file"]).write_bytes(bytes(data))
                if seeded == "value":
                    item["x"]["sha256"] = hashlib.sha256(bytes(data)).hexdigest()
            elif seeded == "mask":
                item["mask"]["sha256"] = "0" * 64
            else:
                item["unity"]["passed"] = False
            (target / evaluator.NATIVE_REPORT).write_text(json.dumps(report), encoding="ascii")
            said = refusal(self, lambda source=source: evaluator.bind_fixture(target, profile, source))
            self.assertIn(words, said, seeded)

    def test_a_part_is_read_by_its_hashes_and_formed_again_bit_for_bit(self):
        cell, source = "ota_100mhz", "pdsch_dmrs"
        profile = cells.load(cell)
        found = json.loads((self.job / cell / tool.FIXTURE_FILE).read_text(encoding="ascii"))["sources"][source]["fixture"]
        reference = evaluator.Reference(found, profile)
        rows = json.loads((self.job / cell / tool.ENTRIES_FILE).read_text(encoding="ascii"))["entries"]
        where = self.job / cell / source / "replay" / "validation-000"
        part = evaluator.Part(where)
        counted = evaluator.control(part, {row["episode_id"]: row for row in rows}, reference, [0])
        self.assertEqual((counted["occasions"], counted["o1"]["differ"], counted["o2"]["differ"]), (part.count, 0, 0))
        self.assertEqual(part.shape, (part.count, 1, 3276))
        # Another plane of the stored channel is another observation: the control counts it.
        other = evaluator.control(part, {row["episode_id"]: row for row in rows}, reference, [1])
        self.assertGreater(other["o1"]["differ"], 0)
        part.close()
        target = self.temp / "part"
        shutil.copytree(where, target)
        data = bytearray((target / evaluator.O2_FILE).read_bytes())
        data[len(data) // 2] ^= 1
        (target / evaluator.O2_FILE).write_bytes(bytes(data))
        self.assertIn("differs from the size or the hash", refusal(self, lambda: evaluator.Part(target)))

    def test_a_job_that_is_done_runs_nothing_again_and_a_changed_study_runs_elsewhere(self):
        before = len(double.LAUNCHED)
        lines = []
        self.assertEqual(tool.run(self.plan, self.study, self.protocol, self.job, host_held=True, say=lines.append), 0)
        self.assertEqual(len(double.LAUNCHED), before)
        self.assertTrue(all("done" in line for line in lines), lines[:3])
        other, study, protocol = tool.resolve(self.path, probe=False)
        self.assertIn("a changed study runs in a directory of its own",
                      refusal(self, lambda: tool.run(other, study, protocol, self.job, host_held=True,
                                                     cost=tool.cost_of(self.plan, self.job, other, protocol, study),
                                                     say=lambda *_: None), (tool.JobError,)))

    def test_the_job_starts_with_the_cost_of_this_tree_and_asks_who_approved_one_above_the_bound(self):
        whole, study, protocol = tool.resolve(self.path, probe=False)
        fresh = self.temp / "fresh"
        self.assertIn("the job starts with the cost", refusal(
            self, lambda: tool.run(whole, study, protocol, fresh, host_held=True, say=lambda *_: None), (tool.JobError,)))
        cost = tool.cost_of(self.plan, self.job, whole, protocol, study)
        self.assertEqual((cost["schema"], cost["job"]["binding_sha256"]), (tool.COST_SCHEMA, tool.binding_of(whole)))
        self.assertGreater(cost["hours"], 0)
        self.assertFalse(cost["needs_approval"])
        self.assertIn("write the cost of this tree first",
                      refusal(self, lambda: tool.check_cost(whole, dict(cost, job={"binding_sha256": "0" * 64})),
                              (tool.JobError,)))
        dear = dict(cost, hours=2.0)
        self.assertIn("start the job with --approved-by NAME",
                      refusal(self, lambda: tool.check_start(whole, study, dear, say=lambda *_: None), (tool.JobError,)))
        self.assertEqual(tool.check_start(whole, study, dear, "Ryan Barker", say=lambda *_: None), "Ryan Barker")
        self.assertFalse(fresh.exists())

    def test_a_source_that_the_pin_or_its_proof_cannot_supply_is_a_blocked_row_with_the_reason_of_the_run(self):
        job = self.temp / "blocked"
        double.REFUSE["prs"] = "the validator of the pin refuses it: seeded"
        double.FAIL_PROOF[0] = True
        double.WRONG.add("csi_rs")
        try:
            lines = []
            status = tool.run(self.plan, self.study, self.protocol, job, host_held=True, only_cells=["demo_20mhz"],
                              say=lines.append)
        finally:
            double.REFUSE.clear()
            double.WRONG.clear()
            double.FAIL_PROOF[0] = False
        self.assertEqual(status, 1)  # one cell of two: the records of the step are not written
        rows = {source: json.loads((job / "demo_20mhz" / source / "row.json").read_text(encoding="ascii"))
                for source in fs.SOURCES}
        states = {source: found["source_row"]["state"] for source, found in rows.items()}
        self.assertEqual(states, {"ssb": "staged", "pdsch_dmrs": "staged", "pdcch_dmrs": "staged", "pucch_dmrs": "blocked",
                                  "csi_rs": "blocked", "prs": "blocked"})
        self.assertIn("the generator of the pin did not supply it", rows["prs"]["source_row"]["reason"])
        self.assertIn("seeded", rows["prs"]["source_row"]["reason"])
        self.assertIn("did not prove the reference", rows["pucch_dmrs"]["source_row"]["reason"])
        self.assertIn("values differ", rows["csi_rs"]["source_row"]["reason"])
        for source in ("prs", "pucch_dmrs", "csi_rs"):
            self.assertEqual([row["state"] for row in rows[source]["chain_rows"]], ["blocked", "blocked"])
            self.assertFalse((job / "demo_20mhz" / source / "replay").exists())  # nothing of it was replayed
        self.assertIn("the source is blocked", fs.whole(rows["prs"]["source_row"]))


class FamilyTests(unittest.TestCase):
    def test_the_table_lays_the_entries_side_by_side_and_names_what_was_not_read(self):
        tally = {"target_present": {"of": 144, "eligible": 144, "skipped": 0, "detected": 140, "missed": 4},
                 "target_absent": {"of": 144, "eligible": 144, "skipped": 0, "alerts": 5, "quiet": 139}}
        srs = {"set": "ws_srs_20", "operating_point": {"common": {"alerts": 5, "of": 144, "allowed": 17, "detection": tally}},
               "acquisition": {"occasions": 8, "window_ms": 35.03}, "made_of": {"area_under_curve": 0.96}}
        scored = {"target_present": {"of": 144, "scored": 144, "detected": 144, "missed": 0, "missing": 0},
                  "target_absent": {"of": 144, "scored": 144, "alerts": 5, "quiet": 139, "missing": 0},
                  "area_under_curve": 1.0}
        pusch = {"set": "ws_pusch_20", "operating_point": {"common": {"alerts": 5, "of": 144, "allowed": 5}},
                 "acquisition": {"periods": 8, "window_ms": 36.35},
                 "seeds": [{"common": {"detection": scored}, "detection": scored}]}
        entries = {"srs": fs.kept_entry("srs", srs, "I-08"), "pusch_dmrs": fs.kept_entry("pusch_dmrs", pusch, "I-06.5")}
        self.assertEqual(entries["srs"]["at_the_common_target"],
                         {"detected": 140, "target_present": 144, "alerts": 5, "target_absent": 144, "allowed": 17})
        self.assertEqual((entries["pusch_dmrs"]["at_the_common_target"]["detected"], entries["pusch_dmrs"]["window"]),
                         (144, {"occasions": 8, "acquisition_ms": 36.35}))
        self.assertIn("does not hold its decisions at the common target",
                      refusal(self, lambda: fs.kept_entry("srs", {"operating_point": {}}, "I-08")))
        self.assertIn("holds no entry ssb", refusal(self, lambda: fs.family_table("demo_20mhz", entries,
                                                                                   {"alerts": 5, "of": 144}, {})))
        table = fs.family_table("demo_20mhz", entries, {"alerts": 5, "of": 144},
                                {source: "not staged in this case" for source in fs.SOURCES})
        self.assertEqual([entry["source"] for entry in table["entries"]], list(fs.ENTRIES))
        self.assertEqual([entry["state"] for entry in table["entries"]], ["decided", "decided"] + ["not_read"] * 6)
        self.assertIn("pairs nothing, ranks nothing", table["rule"])


if __name__ == "__main__":
    unittest.main()
