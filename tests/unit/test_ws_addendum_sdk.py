#!/usr/bin/env python3
"""Implementation index I-20 unit gate, the probe of the map in isac-sdk (selector study_metrics):
python tests/unit/test_ws_addendum_sdk.py -v

The probe of the step, baselines/aerial_isac_sdk/map_probe.py, on a fixture, with the pinned
SDK itself and no GPU. This module runs in isac and launches one process of the environment
isac-sdk, which never imports this project. The two exchange files: a request with the SRS
resource of the cell of the addendum as its profile declares it and the cadence of the study,
and what the vector wrote.

The fixture is a trace of three members by the writer of I-19: a mover at a path length of
30 m, as a walker of the room lies, a mover at 65 m, and a member with no mover. The probe runs
the measured application of the pin on it with a stand-in network of the SDK's own class and
without a network, and the SDK's own command runs beside each.

  an observer changes no decision: the probe and the command of the SDK decide alike on every
  interval of every member, with the stage and without it
  with the stage on, the detector of the pin does not wrap over the range edges of the cropped
  map and evaluates a band of path lengths that holds the mover at 65 m and not the one at 30 m:
  the first is reported, the second is not, and its strongest cell is one that the detector
  leaves unevaluated
  without the stage every cell is evaluated and both movers are reported
  the statistic of the search region, which asks for no detector, separates a member with a
  mover from the member without one, before the network and behind it
  the rules of the step give each interval one reading, and the reading of the mover at 30 m is
  that of a cell outside the evaluated band

The network is a stand-in with the weights of its initialization: it is trained on nothing and
is a row of nothing. What the released checkpoint leaves of a walker of the room is what the
probe states on the Spark, on the validation traces of I-19, before the freeze.

The environment is made by make baseline-env. Where it is absent the module is skipped and says
so: on the host that accepts the step a unit module skips nothing.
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
from ocudu_cuda_isac.evaluation import addendum as ad  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
import run_srs_baseline as baseline_tool  # noqa: E402

STUDY = json.loads((ROOT / "experiments/infocom_ws/addendum/suppressor/suppressor.json").read_text(encoding="ascii"))
PYTHON = ROOT / STUDY["sdk"]["environment"] / "bin" / "python"
ADAPTER = ROOT / STUDY["sdk"]["adapter"]
NEAR, FAR = 30.0, 65.0
MOVERS = [{"direct_path_m": 12.0, "target_path_m": NEAR, "target_rate_mps": -2.0, "target_amplitude": 0.2},
          {"direct_path_m": 12.0, "target_path_m": FAR, "target_rate_mps": -2.0, "target_amplitude": 0.2},
          {"direct_path_m": 12.0, "target_path_m": 45.0, "target_rate_mps": 3.0, "target_amplitude": 0.0}]
NOISE, PFA, INTERVALS = 0.3, "1e-6", 3
REGION = {"path_m": [0.0, 80.0], "range_rate_mps": 6.0}


@unittest.skipIf(np is None, "the vector of the probe is prepared with NumPy")
@unittest.skipUnless(PYTHON.is_file(), f"the environment {STUDY['sdk']['environment']} is not made on this host: "
                                       "make baseline-env")
class ProbeVectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ocudu_cuda_isac.episodes import cell as cells
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator

        cls.temporary = tempfile.TemporaryDirectory()
        work = Path(cls.temporary.name)
        resource = evaluator.resource_of(cells.load(STUDY["cell"]["name"]))
        period_ns = evaluator.occasion_period_ns(resource)
        cadence = sp.cadence_of(STUDY, 1e9 / period_ns)
        sdk = baseline_tool.Sdk(STUDY)
        links = {"resource": resource, "occasion_period_ns": period_ns, "interval_occasions": cadence["interval_occasions"],
                 "step_occasions": cadence["step_occasions"],
                 "member_period_ns": sp.member_period_ns(STUDY, cadence["occasions"], period_ns), "noise": NOISE, "pfa": PFA,
                 "ue": {"imsi_base": STUDY["trace"]["imsi_base"], "rnti_base": STUDY["trace"]["rnti_base"]},
                 "intervals": INTERVALS, "movers": MOVERS}
        request = {"sdk_root": str(sdk.export), "detection_file": STUDY["sdk"]["detection_file"], "region": REGION,
                   "links": links}
        (work / "request.json").write_text(json.dumps(request), encoding="ascii")
        command = [str(PYTHON), "-I", str(ADAPTER / "map_probe.py"), "--request", str(work / "request.json"), "--vector",
                   str(work / "work"), "--output", str(work / "vector.json")]
        done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=3600,
                              env=baseline_tool.sdk_env(), cwd=work)
        cls.said = done.stdout[-2000:] + done.stderr[-4000:]
        cls.status = done.returncode
        cls.made = json.loads((work / "vector.json").read_text(encoding="ascii")) if cls.status == 0 else None
        cls.cadence = {"decided_intervals": list(range(INTERVALS)), "intervals": INTERVALS}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.assertEqual(self.status, 0, self.said)

    def notes(self, arm, member):
        imsi = self.made["links"][member]["imsi"]
        return [note for note in self.made["runs"][arm]["probe"]["intervals"] if note["imsi"] == imsi]

    def test_the_probe_ran_in_isac_sdk_and_never_imported_this_project(self):
        software = self.made["software"]
        self.assertFalse(software["imports_this_project"])
        self.assertIn("aerial_isac", software["module"])
        self.assertEqual(len(self.made["links"]), len(MOVERS))
        for arm in ("stand_in", "svd"):
            probe = self.made["runs"][arm]["probe"]
            self.assertEqual((probe["status"], probe["observer_faults"], probe["links"]), (0, [], len(MOVERS)))
            self.assertEqual(len(probe["intervals"]), len(MOVERS) * INTERVALS)
            self.assertIn("the pool of processes of the measured application", probe["replaced"])
            self.assertEqual(probe["stage_named_by_the_results"], arm == "stand_in")

    def test_an_observer_changes_no_decision_of_the_application(self):
        for arm in ("stand_in", "svd"):
            run = self.made["runs"][arm]
            self.assertEqual(run["command_status"], 0, run["command_last_line"])
            self.assertEqual([item["same"] for item in run["same_as_the_command"]], [True] * len(MOVERS), arm)
            self.assertEqual({item["intervals"] for item in run["same_as_the_command"]}, {INTERVALS})

    def test_with_the_stage_the_detector_of_the_pin_evaluates_a_band_of_path_lengths(self):
        detector = self.notes("stand_in", 0)[0]["detector"]
        self.assertEqual(detector["wrap"], [True, False])
        low, high = detector["evaluated_path_m"]
        self.assertTrue(NEAR < low < FAR < high, (low, high))
        self.assertLess(detector["evaluated_cells_share"], 0.25)
        self.assertEqual(detector["map"][1], detector["evaluated_range_bins"][1] + 1 + detector["evaluated_range_bins"][0])
        self.assertGreater(detector["map_path_m"][1], high)
        # The margin is the guard and the training window of the range axis, in bins, on either side.
        margin = detector["guard_bins"][1] + detector["training_bins"][1]
        self.assertEqual(detector["evaluated_range_bins"][0], margin)

    def test_a_mover_inside_the_band_is_reported_and_one_at_the_path_of_a_room_is_not(self):
        for note in self.notes("stand_in", 0):
            self.assertEqual(note["observations"], {"whole_map": 0, "in_window": 0})
            cell = note["detector"]["strongest_cell"]
            self.assertFalse(cell["evaluated"])
            self.assertLess(abs(cell["path_m"] - NEAR), 6.0)
            self.assertGreater(cell["over_median_db"], 20.0)
            self.assertEqual(ad.probe_reading(note, 1.0), "outside_the_evaluated_band")
        far = self.notes("stand_in", 1)
        self.assertTrue(all(note["observations"]["whole_map"] > 0 for note in far), [note["observations"] for note in far])
        self.assertTrue(all(ad.probe_reading(note, 1.0) == "above_the_threshold" for note in far))
        self.assertTrue(all(note["observations"]["whole_map"] == 0 for note in self.notes("stand_in", 2)))

    def test_without_the_stage_every_cell_is_evaluated_and_both_movers_are_reported(self):
        for member in (0, 1):
            for note in self.notes("svd", member):
                self.assertEqual(note["stage"], "off")
                self.assertEqual(note["detector"]["evaluated_cells_share"], 1.0)
                self.assertGreater(note["observations"]["whole_map"], 0)
                self.assertTrue(note["detector"]["strongest_cell"]["evaluated"])
        self.assertTrue(all(note["observations"]["whole_map"] == 0 for note in self.notes("svd", 2)))

    def test_the_statistic_of_the_region_separates_a_mover_from_none_before_and_behind_the_network(self):
        with_mover = [note["region"] for member in (0, 1) for note in self.notes("stand_in", member)]
        without = [note["region"] for note in self.notes("stand_in", 2)]
        for key in ("before_peak_over_floor_db", "after_peak_over_floor_db"):
            found = ad.probe_separation([item[key] for item in with_mover], [item[key] for item in without])
            self.assertEqual(found["area_under_curve"], 1.0, key)
            self.assertGreater(found["median_present"] - found["median_absent"], 15.0)
        # The stand-in network leaves the mover at the path of a room where it was: it is not what removes it.
        for note in self.notes("stand_in", 0):
            self.assertGreater(note["strongest_cell"]["attenuation_db"], -3.0)

    def test_the_rules_of_the_step_give_every_interval_one_reading(self):
        members = [{"imsi": link["imsi"], "episode_id": f"member-{index}", "case": "b" if index < 2 else "a",
                    "label": int(index < 2)} for index, link in enumerate(self.made["links"])]
        made = ad.probe_run(self.made["runs"]["stand_in"]["probe"]["intervals"], members, self.cadence, 1.0)
        self.assertEqual(made["intervals"], len(MOVERS) * INTERVALS)
        self.assertEqual(sum(made["readings"].values()), made["intervals"])
        self.assertEqual(made["readings"]["above_the_threshold"], INTERVALS)
        self.assertGreaterEqual(made["readings"]["outside_the_evaluated_band"], INTERVALS)
        self.assertEqual(made["readings"]["no_numbers"] + made["readings"]["blank"], 0)
        self.assertTrue(made["detector"]["same_in_every_interval"])
        self.assertEqual(made["skipped_by_the_application"], 0)


if __name__ == "__main__":
    unittest.main()
