#!/usr/bin/env python3
"""Implementation index I-08.5 unit gate, the unit vectors in isac-sdk (selector srs_sdk_baseline):
python tests/unit/test_srs_sweep_sdk.py -v

What the card of the half step asks to be resolved at the pin and on a first run, before its
study is declared (rule 28 of the testing page), with the pinned SDK itself, on fixtures and
with no GPU. This module runs in isac and launches one process of the environment isac-sdk,
baselines/aerial_isac_sdk/sweep_vectors.py, which never imports this project. For each cell it
writes a trace of three members on the clock of the trace of I-08, a member of 32 records and
then 160 ms without one, and runs `aerial-isac detect-measured` at 4, 8, 16 and 32 records as
the job of the half step runs it.

  at 16 records the SDK forms the two windows of a member one after the other, none across two
  members, and a window whose records are not on one grid of times is skipped and is no miss
  at 4 and at 8 records its command refuses its shipped configuration, with the message and the
  two numbers that were read in its source: the entry is a blocked cell, by a run
  the CFAR window that its results document states at 16 and at 32 records is the one that the
  checker forms from the configuration that the SDK prints
  the corrections that its results document names are those that the study of the tree declares
  an observation of the mover lies at the place that the checker forms from the channel, within
  the resolution that the SDK states, at 16 and at 32 records
  what the double of the unit gate writes in the place of the SDK, its configuration, its
  refusal, its corrections and its resolution, is what the SDK itself wrote

The environment is made by make baseline-env. Where it is absent the module is skipped and says
so: on the host that accepts the step a unit module skips nothing, so the environment is made
before make check-i08.
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_sweep as sw  # noqa: E402
import run_srs_baseline as tool  # noqa: E402

STUDY = json.loads((ROOT / "experiments/infocom_ws/baseline/sweep.json").read_text(encoding="ascii"))
PARENT = json.loads((ROOT / STUDY["job_of"]["study"]).read_text(encoding="ascii"))
PYTHON = ROOT / PARENT["sdk"]["environment"] / "bin" / "python"
ADAPTER = ROOT / PARENT["sdk"]["adapter"]
INTERVALS = [entry["occasions"] for entry in STUDY["entries"]]
MOVER = {"static_ns": 40.0, "mover_ns": 80.0, "mover_hz": 25.0, "mover_amplitude": 0.3, "noise": 0.01, "pfa": "1e-6",
         "late_from": 8}
LABELS = (1, 1, 0)


@unittest.skipIf(np is None, "the vectors of the SDK are prepared with NumPy")
@unittest.skipUnless(PYTHON.is_file(), f"the environment {PARENT['sdk']['environment']} is not made on this host: "
                                       "make baseline-env")
class SweepVectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ocudu_cuda_isac.episodes import cell as cells
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator

        cls.temporary = tempfile.TemporaryDirectory()
        work = Path(cls.temporary.name)
        cls.resources = {name: evaluator.resource_of(cells.load(name)) for name in sb.CELL_SHORT}
        cls.period_ns = evaluator.occasion_period_ns(cls.resources["ota_100mhz"])
        cls.occasions = PARENT["interval"]["occasions"]
        cls.member_ns = (1 + PARENT["trace"]["gap_intervals"]) * cls.occasions * cls.period_ns
        sdk = tool.Sdk(PARENT)
        request = {"sdk_root": str(sdk.export), "detection_file": PARENT["sdk"]["detection_file"],
                   "resources": list(cls.resources.values()),
                   "members": dict(MOVER, occasions=cls.occasions, occasion_period_ns=cls.period_ns,
                                   member_period_ns=cls.member_ns, first_ns=PARENT["trace"]["first_ns"],
                                   intervals=INTERVALS)}
        (work / "request.json").write_text(json.dumps(request), encoding="ascii")
        (work / "work").mkdir()
        command = [str(PYTHON), "-I", str(ADAPTER / "sweep_vectors.py"), "--request", str(work / "request.json"),
                   "--work", str(work / "work"), "--output", str(work / "vectors.json")]
        done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=3600, env=tool.sdk_env(),
                              cwd=work)
        cls.said = done.stdout[-2000:] + done.stderr[-4000:]
        cls.status = done.returncode
        cls.made = json.loads((work / "vectors.json").read_text(encoding="ascii")) if cls.status == 0 else None

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.assertEqual(self.status, 0, self.said)
        self.cells = {item["cell"]: item for item in self.made["members"]}

    def region(self, name):
        resource = self.resources[name]
        return sb.search_region(resource["srs"]["pilots"], resource["srs"]["comb_size"], resource["carrier"]["scs_hz"],
                                PARENT["search_region"]["delay_bound_ns"], self.period_ns * 1e-9)

    def decisions(self, name, count):
        item = self.cells[name]
        run = item["runs"][str(count)]
        self.assertEqual(run["status"], 0, run["said"])
        members = [dict(member, label=label) for member, label in zip(item["members"], LABELS)]
        toa = {member: [0.0] * self.occasions for member in range(len(members))}
        return sw.import_windows(run["results"], members, self.occasions, count, self.region(name),
                                 self.resources[name]["carrier"]["carrier_hz"], toa), run["results"]

    def test_the_vectors_ran_in_isac_sdk_and_never_imported_this_project(self):
        self.assertFalse(self.made["software"]["imports_this_project"])
        self.assertEqual(self.made["software"]["sdk"], "1.1.0")
        self.assertEqual(set(self.cells), set(sb.CELL_SHORT))
        self.assertEqual(INTERVALS, [4, 8, 16, 32])

    def test_at_16_records_the_sdk_forms_the_windows_of_a_member_and_none_across_two(self):
        for name in sb.CELL_SHORT:
            decisions, results = self.decisions(name, 16)
            link = results["links"][0]
            self.assertEqual(link["source"]["n_slots"], 16)
            # The member whose records come late from its ninth on holds no uniform first window, and a second one.
            self.assertEqual(sorted(snapshot["records"] for snapshot in link["snapshots"]),
                             [[0, 16], [16, 32], [48, 64], [64, 80], [80, 96]])
            self.assertEqual([(item["member"], item["window"], item["first_occasion"]) for item in decisions],
                             [(0, 0, 0), (0, 1, 16), (1, 0, 0), (1, 1, 16), (2, 0, 0), (2, 1, 16)])
            self.assertEqual([item["eligible"] for item in decisions], [True, True, False, True, True, True])
            self.assertIn("no uniformly sampled interval", decisions[2]["reason"])
            counted = sw.counts_of(decisions)["target_present"]
            self.assertEqual((counted["of"], counted["eligible"], counted["skipped"], counted["missed"]), (4, 3, 1, 0))
            self.assertIn("1 snapshots skipped", self.cells[name]["runs"]["16"]["said"])

    def test_at_32_records_the_sdk_decides_once_on_each_member_as_the_job_of_i08_ran_it(self):
        decisions, results = self.decisions("ota_100mhz", 32)
        self.assertEqual(sorted(snapshot["records"] for snapshot in results["links"][0]["snapshots"]),
                         [[0, 32], [64, 96]])
        self.assertEqual([item["eligible"] for item in decisions], [True, False, True])
        self.assertTrue(decisions[0]["alert"])

    def test_at_4_and_at_8_records_the_command_of_the_sdk_refuses_its_shipped_configuration(self):
        import srs_sweep_double as double

        for name in sb.CELL_SHORT:
            item = self.cells[name]
            for count, wanted in ((4, (8, 17)), (8, (16, 19))):
                run = item["runs"][str(count)]
                self.assertNotEqual(run["status"], 0, (name, count))
                self.assertIsNone(run["results"])
                found = sw.parse_refusal(run["last_line"])
                self.assertIsNotNone(found, run["last_line"])
                self.assertEqual((found["axis"], found["length"], found["needs"]), (0,) + wanted)
                read = sw.doppler_window(item["configuration"], count, self.period_ns * 1e-9,
                                         self.resources[name]["carrier"]["carrier_hz"])
                self.assertEqual((read["accepted"], read["doppler_fft"], read["needs"]), (False,) + wanted)
                # The double of the unit gate answers with this line, word for word (rule 10 of the testing page).
                self.assertEqual(run["last_line"], double.REFUSAL.format(length=wanted[0], needs=wanted[1]))

    def test_the_cfar_window_that_the_sdk_states_is_the_one_read_at_the_pin(self):
        for name in sb.CELL_SHORT:
            item = self.cells[name]
            for count, wanted in ((16, (32, 6, 6, 1, 25)), (32, (64, 6, 12, 2, 37))):
                read = sw.doppler_window(item["configuration"], count, self.period_ns * 1e-9,
                                         self.resources[name]["carrier"]["carrier_hz"])
                self.assertEqual((read["doppler_fft"], read["guard_cells"], read["training_cells"],
                                  read["grouping_cells"], read["needs"], read["accepted"]), wanted + (True,))
                stated = item["runs"][str(count)]["results"]["links"][0]["detector_cells"]
                self.assertEqual((stated["guard_cells"][0], stated["training_cells"][0], stated["grouping_cells"][0]),
                                 wanted[1:4])
                axes = item["runs"][str(count)]["results"]["links"][0]["axes"]
                self.assertAlmostEqual(axes["velocity_bin_spacing"], read["bin_mps"], places=9)
                self.assertAlmostEqual(axes["velocity_oversampling"], read["oversampling"], places=9)

    def test_the_corrections_that_a_results_document_names_are_those_that_the_study_declares(self):
        import srs_sweep_double as double

        for name in sb.CELL_SHORT:
            for count in (16, 32):
                results = self.cells[name]["runs"][str(count)]["results"]
                found = sw.corrections_of(results)
                self.assertEqual(found, STUDY["corrections"])
                self.assertEqual(sw.check_corrections(found, STUDY["corrections"], name), found)
                self.assertEqual(results["links"][0]["source"]["corrections"], double.CORRECTIONS)

    def test_an_observation_of_the_mover_lies_at_the_place_of_the_target_within_the_stated_resolution(self):
        from ocudu_cuda_isac.episodes import srs_sweep as reader

        for name in sb.CELL_SHORT:
            resource, region = self.resources[name], self.region(name)
            tones = resource["srs"]["comb_size"] * resource["carrier"]["scs_hz"] * np.arange(resource["srs"]["pilots"])
            for count in (16, 32):
                decisions, results = self.decisions(name, count)
                resolution = sw.resolution_of(results, resource["carrier"]["carrier_hz"])
                times = self.period_ns * 1e-9 * np.arange(count)
                channel = np.exp(-2j * np.pi * tones[None, None, :] * MOVER["static_ns"] * 1e-9) * np.ones((count, 1, 1)) \
                    + MOVER["mover_amplitude"] * np.exp(-2j * np.pi * tones[None, None, :] * MOVER["mover_ns"] * 1e-9) \
                    * np.exp(2j * np.pi * MOVER["mover_hz"] * times[:, None, None])
                place = reader.place_of(channel, region, region["delay_resolution_ns"], self.period_ns * 1e-9,
                                        STUDY["place"]["oversampling"], STUDY["place"]["floor_db"])
                self.assertLessEqual(abs(place["delay_ns"] - MOVER["mover_ns"]), region["delay_resolution_ns"])
                self.assertLessEqual(abs(place["doppler_hz"] - MOVER["mover_hz"]), sw.doppler_cell_hz(count, 0.005))
                first = decisions[0]
                self.assertTrue(first["eligible"] and first["alert"], (name, count, first))
                found = sw.at_target(first["inside_observations"], place, resolution, region)
                self.assertTrue(found["at_target"], (name, count, found, resolution))
                self.assertLessEqual(abs(found["off_delay_ns"]), resolution["delay_ns"])
                self.assertLessEqual(abs(found["off_doppler_hz"]), resolution["doppler_hz"])
                self.assertGreater(found["nearest"]["doppler_hz"], 0.0)

    def test_the_double_of_the_unit_gate_writes_what_the_sdk_itself_wrote(self):
        import srs_sweep_double as double

        for name in sb.CELL_SHORT:
            item = self.cells[name]
            self.assertEqual(item["configuration_status"], 0)
            for block in ("preprocessing", "cfar", "plot", "neural_mti"):
                self.assertEqual(item["configuration"][block], double.CONFIGURATION[block], (name, block))
            for count, rate in ((16, 2.11990391288726), (32, 1.0257455215517857)):
                link = item["runs"][str(count)]["results"]["links"][0]
                self.assertAlmostEqual(link["velocity_resolution_mps"], rate, places=9)
                self.assertEqual(link["range_resolution_m"] > 10.0, name == "demo_20mhz")
                self.assertEqual(sorted(link["snapshots"][0]),
                                 ["detector_info", "los_range_m", "n_ports", "observations", "records", "time", "time_s"])
        self.assertAlmostEqual(self.cells["demo_20mhz"]["runs"]["16"]["results"]["links"][0]["range_resolution_m"],
                               28.32209931075302, places=6)
        self.assertAlmostEqual(self.cells["ota_100mhz"]["runs"]["16"]["results"]["links"][0]["range_resolution_m"],
                               4.983653617229259, places=6)


class AdapterFileTests(unittest.TestCase):
    """What holds of the new file of the adapter without the environment."""

    def test_the_vectors_of_the_half_step_import_the_sdk_and_numpy_and_never_this_project(self):
        text = (ADAPTER / "sweep_vectors.py").read_text(encoding="ascii")
        imported = [line.split()[1].split(".")[0] for line in text.splitlines()
                    if line.lstrip().startswith(("import ", "from ")) and not line.lstrip().startswith("from __future__")]
        self.assertNotIn("ocudu_cuda_isac", imported)
        self.assertLessEqual(set(imported), {"argparse", "importlib", "json", "pathlib", "sys", "numpy", "aerial_isac",
                                             "to_trace", "vectors"})

    def test_the_accepted_files_of_the_adapter_are_not_edited_by_the_half_step(self):
        # to_trace.py wrote the traces that the job of I-08 kept, and that job records its hash.
        text = (ADAPTER / "sweep_vectors.py").read_text(encoding="ascii")
        self.assertIn("import to_trace", text)
        self.assertIn("import vectors", text)
        self.assertNotIn("def write(", text)


if __name__ == "__main__":
    unittest.main()
