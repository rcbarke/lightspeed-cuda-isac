#!/usr/bin/env python3
"""Implementation index I-19 unit gate, the unit vectors in isac-sdk (selector srs_suppressor):
python tests/unit/test_srs_suppressor_sdk.py -v

The unit vectors of the card that need the pinned SDK itself, on fixtures, with no GPU. This
module runs in isac and launches one process of the environment isac-sdk,
baselines/aerial_isac_sdk/suppressor_vectors.py, which never imports this project. The two
exchange files: a request with the SRS resource of the cell of the addendum as its profile
declares it and the cadence of the study, and what the vectors wrote.

  the observations of a member in a trace of two members are those of the member in a trace of
  its own, without the network and with one, and the checker of the step maps the results of
  the trace of two to one decision for each interval of each member
  a member of the occasions of an entry holds ten intervals at the cadence of the study, as the
  SDK's own command forms them, and the last two are the decided ones
  a trace under as_estimated holds the estimates bit for bit, the same seed gives the same
  trace under rx_drift and another seed another, and its comb is what impair_csi of the pin
  returns for the occasions of an interval
  two members on one link, an entry of fewer occasions than its intervals need, impairments
  that are not those of the file of the pin and a trace under rx_drift without a seed are
  refused by the adapter

The network of the first vector is a stand-in of the SDK's own class with the weights of its
initialization: it is trained on nothing and is a row of nothing. The released weights are no
file of a commit, and the preflight of the step reads them on the host.

The environment is made by make baseline-env. Where it is absent the module is skipped and says
so: on the host that accepts the step a unit module skips nothing, so the environment is made
before make check-i19, as it was for I-08.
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
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
import run_srs_baseline as baseline_tool  # noqa: E402

STUDY = json.loads((ROOT / "experiments/infocom_ws/addendum/suppressor/suppressor.json").read_text(encoding="ascii"))
PYTHON = ROOT / STUDY["sdk"]["environment"] / "bin" / "python"
ADAPTER = ROOT / STUDY["sdk"]["adapter"]
MOVERS = [{"direct_path_m": 12.0, "target_path_m": 30.0, "target_rate_mps": -2.0, "target_amplitude": 0.2},
          {"direct_path_m": 12.0, "target_path_m": 45.0, "target_rate_mps": 3.0, "target_amplitude": 0.2}]
NOISE, PFA, INTERVALS = 0.01, "1e-6", 3


@unittest.skipIf(np is None, "the vectors of the SDK are prepared with NumPy")
@unittest.skipUnless(PYTHON.is_file(), f"the environment {STUDY['sdk']['environment']} is not made on this host: "
                                       "make baseline-env")
class SdkVectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ocudu_cuda_isac.episodes import cell as cells
        from ocudu_cuda_isac.episodes import srs_baseline as evaluator

        cls.temporary = tempfile.TemporaryDirectory()
        work = Path(cls.temporary.name)
        profile = cells.load(STUDY["cell"]["name"])
        cls.resource = evaluator.resource_of(profile)
        cls.period_ns = evaluator.occasion_period_ns(cls.resource)
        cls.rate = 1e9 / cls.period_ns
        cls.cadence = sp.cadence_of(STUDY, cls.rate)
        cls.region = sp.search_region(cls.resource["srs"]["pilots"], cls.resource["srs"]["comb_size"],
                                      cls.resource["carrier"]["scs_hz"], STUDY, cls.period_ns * 1e-9)
        sdk = baseline_tool.Sdk(STUDY)
        common = {"resource": cls.resource, "occasion_period_ns": cls.period_ns,
                  "interval_occasions": cls.cadence["interval_occasions"], "step_occasions": cls.cadence["step_occasions"],
                  "member_period_ns": sp.member_period_ns(STUDY, cls.cadence["occasions"], cls.period_ns), "noise": NOISE,
                  "pfa": PFA,
                  "ue": {"imsi_base": STUDY["trace"]["imsi_base"], "rnti_base": STUDY["trace"]["rnti_base"]}}
        request = {"sdk_root": str(sdk.export), "detection_file": STUDY["sdk"]["detection_file"],
                   "simulation_file": STUDY["release"]["simulation_file"],
                   "links": dict(common, intervals=INTERVALS, movers=MOVERS),
                   "cadence": dict(common, occasions=cls.cadence["occasions"], intervals=cls.cadence["intervals"],
                                   mover=MOVERS[0]),
                   "conditions": dict(common, intervals=INTERVALS, mover=MOVERS[0], seed=STUDY["impairments"]["seed"],
                                      intervals_of_the_study=cls.cadence["intervals"])}
        (work / "request.json").write_text(json.dumps(request), encoding="ascii")
        (work / "work").mkdir()
        command = [str(PYTHON), "-I", str(ADAPTER / "suppressor_vectors.py"), "--request", str(work / "request.json"),
                   "--work", str(work / "work"), "--output", str(work / "vectors.json")]
        done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=3600,
                              env=baseline_tool.sdk_env(), cwd=work)
        cls.said = done.stdout[-2000:] + done.stderr[-4000:]
        cls.status = done.returncode
        cls.made = json.loads((work / "vectors.json").read_text(encoding="ascii")) if cls.status == 0 else None

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.assertEqual(self.status, 0, self.said)

    def test_the_vectors_ran_in_isac_sdk_and_never_imported_this_project(self):
        software = self.made["software"]
        self.assertFalse(software["imports_this_project"])
        self.assertIn("aerial_isac", software["module"])
        self.assertEqual(software["members_trace_sha256"],
                         baseline_tool.digest(ADAPTER / "members_trace.py"))

    def test_the_observations_of_a_member_in_a_trace_of_two_are_those_of_the_member_in_a_trace_of_its_own(self):
        links = self.made["links"]
        self.assertTrue(links["trace"]["one_member_per_link"])
        self.assertEqual(len({link["imsi"] for link in links["links"]}), len(MOVERS))
        self.assertEqual(sp.check(lambda: sp.check_links(links["links"])), None)
        for arm in ("svd", "stand_in"):
            self.assertEqual(links["runs"][arm]["status"], 0, links["runs"][arm]["last_line"])
            for item in links["same"][arm]:
                self.assertTrue(item["same"], (arm, item))
                self.assertEqual(item["intervals"], INTERVALS)
        # The stage of the pin ran in the arm with the network, and the results document names it.
        self.assertTrue(sp.stage_ran(links["runs"]["stand_in"]["results"]))
        self.assertFalse(sp.stage_ran(links["runs"]["svd"]["results"]))

    def test_the_checker_maps_the_results_of_two_links_to_one_decision_for_each_interval_of_each_member(self):
        links = self.made["links"]
        cadence = sp.cadence_of(STUDY, self.rate, links["occasions"])
        decisions = sp.import_results(links["runs"]["svd"]["results"], links["members"], cadence, self.region,
                                      self.resource["carrier"]["carrier_hz"])
        self.assertEqual(len(decisions), len(MOVERS) * INTERVALS)
        self.assertEqual([item["predecessors"] for item in decisions], [0, 1, 2] * len(MOVERS))
        self.assertEqual([item["decided"] for item in decisions], [False, True, True] * len(MOVERS))
        self.assertTrue(all(item["eligible"] for item in decisions))
        # The mover of the first member lies inside the search region: its path time, and its Doppler by the sign
        # of the checker. A path that shortens at 2 m/s is a Doppler of +24.2 Hz at this carrier.
        first = [item for item in decisions if item["member"] == 0 and item["decided"]]
        for item in first:
            self.assertTrue(item["alert"], item)
            self.assertAlmostEqual(item["strongest"]["doppler_hz"], sp.sb.doppler_hz(-2.0, 3_624_990_000), delta=4.0)
            self.assertAlmostEqual(item["strongest"]["path_time_ns"], sp.sb.path_time_ns(30.0), delta=10.3)
        counts = sp.counts_of(decisions)
        self.assertEqual(counts["target_present"]["of"], len(MOVERS) * cadence["decided"])
        self.assertEqual(sorted(sp.history_of(decisions)), ["0"])
        # A results document in which two members share a link is refused.
        shared = [dict(item, imsi=links["members"][0]["imsi"]) for item in links["members"]]
        self.assertIn("share a link", sp.check(lambda: sp.import_results(
            links["runs"]["svd"]["results"], shared, cadence, self.region, 3_624_990_000.0)))

    def test_an_entry_of_the_set_holds_ten_intervals_at_the_cadence_and_the_last_two_are_decided(self):
        cadence = self.made["cadence"]
        self.assertEqual(cadence["status"], 0, cadence["last_line"])
        self.assertEqual((cadence["occasions"], cadence["cadence"]["intervals_per_member"]), (490, 10))
        self.assertEqual(cadence["records"], [[50 * number, 50 * number + 40] for number in range(10)])
        self.assertEqual(self.cadence["decided_intervals"], [8, 9])
        members = [{"member": 0, "imsi": cadence["links"][0]["imsi"], "episode_id": "fixture-0", "case": "b", "label": 1}]
        decisions = sp.import_results(cadence["results"], members, self.cadence, self.region, 3_624_990_000.0)
        decided = [item for item in decisions if item["decided"]]
        self.assertEqual([(item["interval"], item["predecessors"]) for item in decided], [(8, 8), (9, 9)])
        self.assertEqual(sp.counts_of(decisions)["target_present"]["of"], 2)
        self.assertEqual(sorted(sp.history_of(decisions), key=int), [str(number) for number in range(8)])

    def test_a_trace_under_as_estimated_holds_the_estimates_and_one_under_rx_drift_the_impairments_of_the_pin(self):
        found = self.made["conditions"]
        self.assertTrue(found["as_estimated_is_to_trace_bit_for_bit"])
        self.assertEqual(found["records_compared"], found["occasions"])
        self.assertTrue(found["rx_drift_differs_from_as_estimated"])
        self.assertTrue(found["same_seed_same_trace"])
        self.assertTrue(found["other_seed_other_trace"])
        self.assertTrue(found["first_interval_is_impair_csi_of_the_pin"])
        self.assertTrue(found["occasions_between_intervals_as_estimated"])
        self.assertEqual(found["occasions_between_intervals"], list(range(40, 50)))
        drift = found["impairments"]
        self.assertEqual((drift["function"], drift["seed"]), (sp.IMPAIR_FUNCTION, STUDY["impairments"]["seed"]))
        self.assertEqual({key: float(value) for key, value in drift["values"].items()},
                         {key: float(value) for key, value in STUDY["impairments"]["expected"].items()})
        self.assertEqual(drift["occasions_impaired"], INTERVALS * 40)

    def test_the_adapter_refuses_what_the_card_names(self):
        found = self.made["refusals"]
        self.assertIn("two members share a link", found["shared_link"])
        self.assertIn("need 490 occasions, and a member of this export holds 90", found["short_entry"])
        self.assertIn("those of the file of the pin and no others", found["other_values"])
        self.assertIn("impairments.seed", found["no_seed"])
        self.assertIn("under which condition", found["no_condition"])


if __name__ == "__main__":
    unittest.main()
