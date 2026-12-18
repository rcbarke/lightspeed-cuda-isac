"""The two controls of the learned suppressor, in the environment of the SDK (implementation index I-21).

    python -m unittest tests.unit.test_ws_controls_sdk

One vector, on the CPU: a trace of three members from the closed form of the pin, a mover inside
the band that the detector of the pin evaluates with the stage on, a mover at the path of a
room, and no mover. It is read by baselines/aerial_isac_sdk/suppressor_controls.py with a
stand-in network of the SDK's own class and without the stage. The network is a stand-in at the
weights of its initialization: the cases hold what the control does, and say nothing of the
released checkpoint, which the step reads on the Spark.

What they hold: the control of a mover reads as the rule of the step reads it; the matched
detector evaluates every cell of the cropped map, its noise estimate is the cell average of its
declared window formed again by hand, and it sees the mover at the path of a room that the
shipped detector cannot flag.

The module is skipped where the environment isac-sdk is not made on this host.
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
from ocudu_cuda_isac.evaluation import controls as ct  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
import run_srs_baseline as baseline_tool  # noqa: E402

SUPPRESSOR = json.loads((ROOT / "experiments/infocom_ws/addendum/suppressor/suppressor.json").read_text(encoding="ascii"))
STUDY = json.loads((ROOT / ct.STUDY_FILE).read_text(encoding="ascii"))
PYTHON = ROOT / SUPPRESSOR["sdk"]["environment"] / "bin" / "python"
ADAPTER = ROOT / SUPPRESSOR["sdk"]["adapter"]
INTERVALS = 3


@unittest.skipIf(np is None, "the vector of the controls is prepared with NumPy")
@unittest.skipUnless(PYTHON.is_file(), f"the environment {SUPPRESSOR['sdk']['environment']} is not made on this host: "
                                       "make baseline-env")
class ControlVectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ocudu_cuda_isac.episodes import cell as cells
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator

        cls.temporary = tempfile.TemporaryDirectory()
        work = Path(cls.temporary.name)
        resource = evaluator.resource_of(cells.load(SUPPRESSOR["cell"]["name"]))
        period_ns = evaluator.occasion_period_ns(resource)
        cadence = sp.cadence_of(SUPPRESSOR, 1e9 / period_ns)
        sdk = baseline_tool.Sdk(SUPPRESSOR)
        cls.cadence = {"decided_intervals": list(range(INTERVALS)), "intervals": INTERVALS}
        request = ct.mover_request(STUDY, SUPPRESSOR, resource, period_ns, dict(cadence, intervals=INTERVALS),
                                   str(sdk.export), None, "cpu", stand_in=True, pfa="1e-6")
        cls.request = request
        (work / "request.json").write_text(json.dumps(request), encoding="ascii")
        command = [str(PYTHON), "-I", str(ADAPTER / "suppressor_controls.py"), "--request", str(work / "request.json"),
                   "--mover", str(work / "work"), "--output", str(work / "mover.json")]
        done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=3600,
                              env=baseline_tool.sdk_env(), cwd=work)
        cls.said = done.stdout[-2000:] + done.stderr[-4000:]
        cls.status = done.returncode
        cls.made = json.loads((work / "mover.json").read_text(encoding="ascii")) if (work / "mover.json").is_file() else None

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.assertEqual(self.status, 0, self.said)

    def notes(self, arm, member):
        imsi = self.made["links"][member]["imsi"]
        return [note for note in self.made["runs"][arm]["intervals"] if note["imsi"] == imsi]

    def test_the_control_ran_in_isac_sdk_under_the_observers_of_the_probe_and_never_imported_this_project(self):
        self.assertFalse(self.made["software"]["imports_this_project"])
        self.assertEqual(len(self.made["links"]), len(STUDY["mover"]["members"]))
        for arm in ct.ARMS:
            run = self.made["runs"][arm]
            self.assertEqual((run["status"], run["observer_faults"], run["links"]), (0, [], 3), arm)
            self.assertEqual(len(run["intervals"]), 3 * INTERVALS)
            self.assertEqual(run["stage_named_by_the_results"], arm == ct.ARMS[0])
            self.assertIn("the pool of processes of the measured application", run["replaced"])

    def test_the_rule_of_the_step_reads_the_control_of_a_mover_as_holding_on_the_stand_in(self):
        found = ct.mover_reading(self.made, self.cadence, STUDY)
        self.assertEqual(found["verdict"], "holds", found["differs"])
        inside, outside, empty = (found["members"][name] for name in ("inside_the_band", "outside_the_band", "no_mover"))
        self.assertEqual(inside[ct.ARMS[0]]["reported"], INTERVALS)
        self.assertEqual(inside[ct.ARMS[0]]["readings"], {"above_the_threshold": INTERVALS})
        self.assertEqual(outside[ct.ARMS[0]]["reported"], 0)
        self.assertEqual(outside[ct.ARMS[0]]["readings"], {"outside_the_evaluated_band": INTERVALS})
        self.assertEqual((inside[ct.ARMS[1]]["reported"], outside[ct.ARMS[1]]["reported"]), (INTERVALS, INTERVALS))
        self.assertEqual((empty[ct.ARMS[0]]["reported"], empty[ct.ARMS[1]]["reported"]), (0, 0))
        low, high = found["evaluated_path_m"]
        # The mover inside the band stays inside it over the whole trace, and the other one outside it.
        self.assertTrue(all(low < value < high for value in found["members"]["inside_the_band"]["path_m"]), found)
        self.assertTrue(all(value < low for value in found["members"]["outside_the_band"]["path_m"]), found)

    def test_the_matched_detector_evaluates_every_cell_and_its_estimate_is_the_average_of_its_declared_window(self):
        for member in range(3):
            for note in self.notes(ct.ARMS[0], member):
                window = note["matched"]["window"]
                self.assertEqual(window["evaluated_cells_share"], 1.0)
                self.assertEqual((window["guard_bins"][1], window["training_bins"][1], window["wrap"]), (0, 0, [True, False]))
                self.assertEqual(window["training_cells"], 2 * window["training_bins"][0])
                self.assertEqual(window["method"], "ca")
                for name in ct.REGIONS:
                    entry = note["matched"]["regions"][name]
                    self.assertEqual(entry["before_evaluated"], entry["cells"], name)
                    self.assertEqual(entry["behind_evaluated"], entry["cells"], name)
                whole = note["matched"]["regions"]["whole"]
                self.assertLess(whole["before_by_hand_relative"], 1e-9)
                self.assertLess(whole["behind_by_hand_relative"], 1e-9)
        # Without the stage there are not two maps, and nothing is matched.
        self.assertTrue(all("matched" not in note for note in self.notes(ct.ARMS[1], 0)))

    def test_the_matched_detector_sees_the_mover_at_the_path_of_a_room_that_the_shipped_one_cannot_flag(self):
        near = [note for note in self.notes(ct.ARMS[0], 1)]
        empty = [note for note in self.notes(ct.ARMS[0], 2)]
        for name in ct.REGIONS:
            for key in ("before_db", "behind_db"):
                with_mover = [note["matched"]["regions"][name][key] for note in near]
                without = [note["matched"]["regions"][name][key] for note in empty]
                self.assertGreater(min(with_mover) - max(without), 6.0, (name, key, with_mover, without))
        for note in near:
            cell = note["matched"]["regions"]["whole"]["behind_cell"]
            self.assertLess(cell["path_m"], note["detector"]["evaluated_path_m"][0])
            self.assertEqual(note["observations"]["whole_map"], 0)

    def test_the_lines_of_the_matched_control_are_formed_from_the_notes_of_a_run(self):
        members = [{"imsi": link["imsi"], "episode_id": f"member-{index}", "case": "b" if index < 2 else "a",
                    "label": int(index < 2)} for index, link in enumerate(self.made["links"])]
        lines = ct.score_lines(self.made["runs"][ct.ARMS[0]]["intervals"], members, self.cadence, "as_estimated")
        self.assertEqual(len(lines), 3 * INTERVALS)
        self.assertEqual({line["label"] for line in lines}, {0, 1})
        for line in lines:
            self.assertEqual(sorted(line["scores"]), sorted(ct.REGIONS))
            self.assertEqual(line["evaluated_share"], 1.0)
        threshold = ct.threshold_of([line["scores"]["whole"]["behind"] for line in lines if not line["label"]], 0, 1)
        found = ct.counts_at(lines, "whole", "behind", threshold["threshold"])
        self.assertEqual((found["detected"], found["target_present"], found["alerts"]), (2 * INTERVALS, 2 * INTERVALS, 0))


if __name__ == "__main__":
    unittest.main()
