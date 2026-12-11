#!/usr/bin/env python3
"""Implementation index I-08 unit gate, the unit vectors in isac-sdk (selector srs_sdk_baseline):
python tests/unit/test_srs_baseline_sdk.py -v

The unit vectors of the card that need the pinned SDK itself, on fixtures, with no GPU. This
module runs in isac and launches one process of the environment isac-sdk,
baselines/aerial_isac_sdk/vectors.py, which never imports this project. The two exchange
files: a request with the SRS resource of each cell as the cell profiles declare it and the
sequences to compare, and what the vectors wrote.

  the sequence of OCUDU's generator equals the one that the SDK builds, pilot for pilot within
  1e-6, at both cells: against the source module of this project, which the fixture of I-07
  holds within 5.7e-7 and 6.8e-7 of the generator of the pin, and against that fixture itself
  where the kept job of I-07 is on this host
  a trace written from a known channel returns it within the rounding of half precision
  the SDK's own closed-form source gives an observation at the set range and velocity within
  the resolution cell that the SDK reports
  a trace of members on the clock of the job: one decision for each member, an interval on a
  broken grid of times skipped and mapped as ineligible, the observation of a mover placed at
  its path time and its Doppler by the two changes of unit of the checker, with and without a
  time of arrival for the SDK to remove, and the command of the SDK's walkthrough refused in
  the SDK's own words
  an export with one changed byte, and a resource on other subcarriers, refused by the adapter

The environment is made by make baseline-env. Where it is absent the module is skipped and says
so: on the host that accepts the step a unit module skips nothing, so the environment is made
before make check-i08.
"""

import json
import os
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
from ocudu_cuda_isac.evaluation import srs_baseline as sb  # noqa: E402
import run_srs_baseline as tool  # noqa: E402

STUDY = json.loads((ROOT / "experiments/infocom_ws/baseline/baseline.json").read_text(encoding="ascii"))
PYTHON = ROOT / STUDY["sdk"]["environment"] / "bin" / "python"
ADAPTER = ROOT / STUDY["sdk"]["adapter"]
MOVER = {"static_ns": 40.0, "mover_ns": 80.0, "mover_hz": 25.0, "mover_amplitude": 0.3, "noise": 0.01, "pfa": "1e-6"}
CLOSED = {"slots": 128, "range_m": 30.0, "velocity_mps": 1.0, "slot_rate_hz": 200.0, "carrier_hz": 3.5e9, "scs_hz": 30000.0}


@unittest.skipIf(np is None, "the vectors of the SDK are prepared with NumPy")
@unittest.skipUnless(PYTHON.is_file(), f"the environment {STUDY['sdk']['environment']} is not made on this host: "
                                       "make baseline-env")
class SdkVectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ocudu_cuda_isac.episodes import cell as cells
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator
        from ocudu_cuda_isac.sensing.sources import srs

        cls.temporary = tempfile.TemporaryDirectory()
        work = Path(cls.temporary.name)
        cls.resources = {name: evaluator.resource_of(cells.load(name)) for name in sb.CELL_SHORT}
        sdk = tool.Sdk(STUDY)
        sequences = []
        kept = ROOT / "results" / "runs" / f"i07-sources-{STUDY['job_of']['plan_sha256_16']}"
        for name, resource in cls.resources.items():
            info = srs.information(cells.load(name)["sources"][srs.NAME]["configuration"])
            values = np.array(srs.sequence(info["sequence_group"], info["sequence_number"], info["n_cs"], info["n_cs_max"],
                                           info["sequence_length"]), dtype="<c16")
            path = work / f"sequence-{name}.c128"
            path.write_bytes(values.tobytes())
            sequences.append({"resource": resource, "file": str(path), "dtype": "<c16",
                              "against": "the source module of this project"})
            fixture = kept / name / "fixture" / "sequence.c64"
            if fixture.is_file():
                sequences.append({"resource": resource, "file": str(fixture), "dtype": "<c8",
                                  "against": "the generator of the pinned OCUDU, the fixture of I-07"})
        cls.period_ns = evaluator.occasion_period_ns(cls.resources["ota_100mhz"])
        cls.occasions = STUDY["interval"]["occasions"]
        cls.member_ns = (1 + STUDY["trace"]["gap_intervals"]) * cls.occasions * cls.period_ns
        request = {"sdk_root": str(sdk.export), "detection_file": STUDY["sdk"]["detection_file"],
                   "resources": list(cls.resources.values()), "sequences": sequences, "closed_form": CLOSED,
                   "members": dict(MOVER, resource=cls.resources["ota_100mhz"], occasions=cls.occasions,
                                   occasion_period_ns=cls.period_ns, member_period_ns=cls.member_ns,
                                   first_ns=STUDY["trace"]["first_ns"], as_shipped=STUDY["arms"]["as_shipped"]["flags"])}
        (work / "request.json").write_text(json.dumps(request), encoding="ascii")
        command = [str(PYTHON), "-I", str(ADAPTER / "vectors.py"), "--request", str(work / "request.json"), "--work",
                   str(work / "work"), "--output", str(work / "vectors.json")]
        (work / "work").mkdir()
        done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=3600, env=tool.sdk_env(),
                              cwd=work)
        cls.said = done.stdout[-2000:] + done.stderr[-4000:]
        cls.status = done.returncode
        cls.made = json.loads((work / "vectors.json").read_text(encoding="ascii")) if cls.status == 0 else None
        cls.sequences = sequences

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.assertEqual(self.status, 0, self.said)

    def test_the_vectors_ran_in_isac_sdk_and_never_imported_this_project(self):
        software = self.made["software"]
        self.assertFalse(software["imports_this_project"])
        self.assertEqual(software["sdk"], "1.1.0")
        self.assertNotIn(str(ROOT / "isac") + os.sep, software["module"])

    def test_the_sequence_of_the_sdk_equals_the_sequence_of_ocudu_pilot_for_pilot_at_both_cells(self):
        found = self.made["sequence"]
        self.assertEqual(len(found), len(self.sequences))
        self.assertEqual({item["cell"] for item in found}, set(sb.CELL_SHORT))
        for item in found:
            self.assertEqual(item["pilots"], item["pilots_of_the_file"], item)
            self.assertEqual(item["pilots"], self.resources[item["cell"]]["srs"]["pilots"])
            self.assertLessEqual(item["largest_difference"], 1e-6, item)

    def test_a_trace_written_from_a_known_channel_returns_it_within_the_rounding_of_half_precision(self):
        found = {item["cell"]: item for item in self.made["round_trip"]}
        self.assertEqual(set(found), set(sb.CELL_SHORT))
        for item in found.values():
            self.assertLessEqual(item["largest_magnitude"], 1.0)
            self.assertLessEqual(item["largest_error"], sb.HALF_PRECISION, item)
            self.assertGreater(item["largest_error"], 0.0)
            self.assertLessEqual(item["report"]["largest_error_over_the_rounding_of_half_precision"], 1.0)
            # One record holds one SRS symbol of four antennas on the 3,276 subcarriers of the format, in half precision.
            self.assertLess(abs(item["bytes_per_record"] - 4 * 3276 * 4), 512)

    def test_the_closed_form_source_of_the_sdk_gives_an_observation_at_the_set_range_and_velocity(self):
        found = self.made["closed_form"]
        self.assertTrue(found["ran"], found)
        self.assertEqual(found["schema"], sb.SDK_RESULTS_SCHEMA)
        nearest = found["nearest"]
        self.assertIsNotNone(nearest)
        self.assertLessEqual(abs(nearest["range_m"] - CLOSED["range_m"]), found["range_resolution_m"], found)
        self.assertLessEqual(abs(nearest["velocity_mps"] - CLOSED["velocity_mps"]), found["velocity_resolution_mps"], found)

    def decisions(self, run):
        resource = self.resources["ota_100mhz"]
        region = sb.search_region(resource["srs"]["pilots"], resource["srs"]["comb_size"], resource["carrier"]["scs_hz"],
                                  STUDY["search_region"]["delay_bound_ns"], self.period_ns * 1e-9)
        members = [dict(item, label=label) for item, label in zip(run["members"], (1, 1, 0))]
        toa = {member: [run["toa_ns"]] * self.occasions for member in range(3)}
        link = run["results"]["links"][0]
        return sb.import_results(run["results"], members, self.occasions, region, resource["carrier"]["carrier_hz"], toa), \
            link, region

    def test_the_sdk_decides_once_on_each_member_and_a_skipped_interval_is_ineligible_and_no_miss(self):
        run = self.made["members"]["runs"]["toa_zero"]
        self.assertEqual(run["status"], 0, run["last_line"])
        decisions, link, _ = self.decisions(run)
        self.assertEqual([item["eligible"] for item in decisions], [True, False, True])
        self.assertEqual(sorted(snapshot["records"] for snapshot in link["snapshots"]),
                         [[0, self.occasions], [2 * self.occasions, 3 * self.occasions]])
        self.assertIn("no uniformly sampled interval", decisions[1]["reason"])
        counted = sb.counts_of(decisions)
        self.assertEqual((counted["target_present"]["of"], counted["target_present"]["skipped"],
                          counted["target_present"]["missed"]), (2, 1, 0))
        self.assertEqual(counted["target_present"]["detected"], 1)
        self.assertEqual(link["source"]["n_slots"], self.occasions)

    def test_an_observation_of_the_sdk_lies_at_the_path_time_and_the_doppler_of_the_mover(self):
        wavelength = sb.SPEED_OF_LIGHT_M_S / self.resources["ota_100mhz"]["carrier"]["carrier_hz"]
        for name in ("toa_zero", "toa_static"):
            run = self.made["members"]["runs"][name]
            self.assertEqual(run["status"], 0, run["last_line"])
            decisions, link, region = self.decisions(run)
            first = decisions[0]
            self.assertTrue(first["alert"], (name, first))
            strongest = first["strongest"]
            cell_ns = sb.path_time_ns(link["range_resolution_m"])
            cell_hz = link["velocity_resolution_mps"] / wavelength
            self.assertLessEqual(abs(strongest["path_time_ns"] - MOVER["mover_ns"]), cell_ns, (name, strongest))
            self.assertLessEqual(abs(strongest["doppler_hz"] - MOVER["mover_hz"]), cell_hz, (name, strongest))
            self.assertGreater(strongest["doppler_hz"], 0.0)
            # The direct path, which the SDK finds itself, lies at the path time of the static return.
            self.assertLessEqual(abs(first["direct_path_ns"] - MOVER["static_ns"]), cell_ns, (name, first))
            self.assertAlmostEqual(first["timing_reference_ns"], run["toa_ns"], places=3)
        removed = self.made["members"]["runs"]["toa_static"]["results"]["links"][0]["snapshots"][0]["los_range_m"]
        self.assertLess(abs(sb.path_time_ns(removed)), sb.path_time_ns(link["range_resolution_m"]))

    def test_the_command_of_the_walkthrough_of_the_sdk_finds_no_interval_in_a_member(self):
        shipped = self.made["members"]["runs"]["toa_zero"]["as_shipped"]
        self.assertNotEqual(shipped["status"], 0)
        self.assertFalse(shipped["wrote_results"])
        # Three members hold fewer records than one interval of the walkthrough; a longer trace is refused for its gaps.
        self.assertTrue("fewer than a CPI's 128" in shipped["last_line"]
                        or "no uniformly sampled CPI of 128 slots" in shipped["last_line"], shipped["last_line"])

    def test_the_adapter_refuses_a_changed_byte_and_a_resource_on_other_subcarriers(self):
        refused = self.made["refusals"]
        self.assertIn("does not have the size or the hash that the export binds", refused["changed_byte"])
        self.assertIn("the export declares", refused["other_subcarriers"])
        self.assertIn("from subcarrier 12", refused["other_subcarriers"])


class AdapterFileTests(unittest.TestCase):
    """What holds of the adapter without the environment: the two exchange files, and no sensing in the adapter."""

    def test_the_adapter_imports_the_sdk_and_numpy_and_never_this_project(self):
        for name in ("to_trace.py", "vectors.py"):
            text = (ADAPTER / name).read_text(encoding="ascii")
            imported = [line.split()[1].split(".")[0] for line in text.splitlines()
                        if line.lstrip().startswith(("import ", "from ")) and not line.lstrip().startswith("from __future__")]
            self.assertNotIn("ocudu_cuda_isac", imported, name)
            self.assertLessEqual(set(imported), {"argparse", "hashlib", "importlib", "json", "pathlib", "platform",
                                                 "subprocess", "sys", "numpy", "aerial_isac", "to_trace"}, name)

    def test_the_adapter_calls_the_writer_and_the_reader_of_the_sdk_and_no_detection(self):
        text = (ADAPTER / "to_trace.py").read_text(encoding="ascii")
        for name in ("e3_trace.TraceWriter", "e3_trace.pack_srs_iq", "e3_trace.UeMap", "e3_trace.SrsTrace", "build_srs_sequence"):
            self.assertIn(name, text)
        for name in ("detect", "cfar", "fft", "measured_cpi"):
            self.assertNotIn(name, text.lower().replace("detect-measured", "").replace("the detection reads", ""), name)


if __name__ == "__main__":
    unittest.main()
