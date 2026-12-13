#!/usr/bin/env python3
"""Implementation index I-07 unit gate (selector channel_sources): python tests/unit/test_channel_sources.py -v

Four parts. The study part needs the standard library: the declared study and every rule that
refuses one, the plan of the job and what binds a cost. The job part runs the three stages of
scripts/source_stage.py at both cells on small SRS sets of the tracer double of I-03, behind a
double of the native tool, and reads what they left: the fixture, the runs, the offline control,
the evidence, the row and the matrix, with the faults of a host seeded one by one. The evaluator
part states the arithmetic of the executed evidence on known vectors. The native part builds
native/ocudu_adapter/srs on its own, with a C++17 compiler and CMake and no OCUDU source or
build, and runs its CTest cases. No simulator, no OCUDU build and no GPU.
"""

import copy
import json
import math
from pathlib import Path
import shutil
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
from ocudu_cuda_isac.evaluation import channel_sources as cs  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.sensing.sources import srs  # noqa: E402
import source_stage as tool  # noqa: E402

if np is not None:
    from ocudu_cuda_isac.episodes import cell as cells  # noqa: E402
    from ocudu_cuda_isac.episodes import channel_sources as evaluator  # noqa: E402
    import channel_sources_double as double  # noqa: E402

SRS_DIR = ROOT / "native/ocudu_adapter/srs"
CASES = ("default_entries", "table", "mask", "ports", "refusals", "least_squares", "unity", "denormalized", "summary")
STUDY = ROOT / "experiments/infocom_ws/sources/sources.json"


def study_of():
    return json.loads(STUDY.read_text(encoding="ascii"))


def refusal(case, action, kind=cs.SourceMatrixError):
    with case.assertRaises(kind) as caught:
        action()
    return str(caught.exception)


class StudyTests(unittest.TestCase):
    def test_the_study_of_the_tree_is_declared_for_both_cells_on_their_srs_sets(self):
        study = cs.check_study(study_of())
        self.assertEqual({cell: chosen["set"] for cell, chosen in study["cells"].items()},
                         {"demo_20mhz": "ws_srs_20", "ota_100mhz": "ws_srs_100"})
        self.assertEqual((study["replay"]["backends"], study["replay"]["executing_backend"]), (["cuda", "host"], "cuda"))
        self.assertEqual((study["window"]["occasions"], study["interval"]["occasions"]), (8, 32))
        # The control build of the adapter: the source needs the pinned receiver and not its patch.
        self.assertEqual(study["replay"]["adapter_build"], "build/ocudu-adapter")
        self.assertGreaterEqual(len(study["readings"]), 10)
        self.assertIn("rule 17", study["note"])

    def test_a_study_that_the_step_cannot_run_is_refused_with_its_reason(self):
        def changed(change):
            study = study_of()
            change(study)
            return refusal(self, lambda: cs.check_study(study))

        self.assertIn("both cells", changed(lambda s: s["cells"].pop("demo_20mhz")))
        self.assertIn("backends", changed(lambda s: s["replay"].update(backends=["cuda", "fpga"])))
        self.assertIn("backends", changed(lambda s: s["replay"].update(executing_backend="host", backends=["cuda"])))
        self.assertIn("two sizes", changed(lambda s: s["probe"].update(entries_per_run=[4, 4])))
        self.assertIn("one run of each size", changed(lambda s: s["probe"]["entries"].update(training=5)))
        self.assertIn("name of its own", changed(lambda s: s["entries"][0].update(name="default")))
        self.assertIn("tolerance", changed(lambda s: s["tolerance"].update(wideband=2)))
        self.assertIn("no declared", changed(lambda s: s.update(status="proposed")))

    def test_the_plan_names_what_the_card_asks_of_a_row_before_anything_is_launched(self):
        plan, study, protocol = tool.resolve()
        self.assertEqual((plan["mode"], plan["source"], plan["take"], plan["entries_per_run"]), ("job", "srs", None, 24))
        self.assertIn(protocol["status"], ("draft", "frozen"))   # the job of the step ran under the draft
        narrow, wide = plan["cells"]["demo_20mhz"], plan["cells"]["ota_100mhz"]
        self.assertEqual((narrow["band"]["sounding_blocks"], narrow["band"]["pilots_per_occasion"]), (48, 288))
        self.assertEqual((wide["band"]["sounding_blocks"], wide["band"]["pilots_per_occasion"]), (272, 1632))
        self.assertEqual(wide["cadence"]["window"]["acquisition_ms"], 35.0)
        self.assertEqual(wide["cadence"]["interval"]["acquisition_ms"], 155.0)
        # What a stage exports of an occasion, from the configuration: the grid as stored and the comb.
        self.assertEqual((narrow["evidence"]["o1_grid"]["bytes_per_occasion_stored"],
                          narrow["evidence"]["o2_pilot_ls"]["bytes_per_occasion"]), (4 * 612 * 4, 4 * 288 * 8))
        self.assertEqual((wide["evidence"]["o1_grid"]["shape"], wide["evidence"]["o2_pilot_ls"]["shape"]),
                         ([4, 1, 3276], [4, 1, 1632]))
        executed = wide["evidence"]["o3_executed"]
        self.assertEqual((executed["kind"], executed["per_subcarrier"], executed["values"]), ("wideband", False, 4))
        self.assertFalse(wide["evidence"]["decode"]["yields"])
        self.assertEqual(tool.default_job(plan).name, f"i07-sources-{plan['sha256'][:16]}")

    def test_a_quick_job_is_another_plan_of_the_same_study_and_a_cost_binds_the_study(self):
        plan, _, _ = tool.resolve()
        probe, _, _ = tool.resolve(probe=True)
        self.assertNotEqual(plan["sha256"], probe["sha256"])
        self.assertEqual((probe["mode"], probe["take"], probe["entries_per_run"]),
                         ("probe", {"training": 6, "validation": 6}, [2, 4]))
        self.assertEqual(tool.binding_of(plan), tool.binding_of(probe))
        with tempfile.TemporaryDirectory() as temp:
            study = study_of()
            study["replay"]["entries_per_run"] = 12
            path = Path(temp) / "sources.json"
            path.write_text(json.dumps(study), encoding="ascii")
            other, _, _ = tool.resolve(path)
        self.assertNotEqual(tool.binding_of(other), tool.binding_of(plan))

    def test_the_entries_beside_the_default_are_accepted_and_each_refusal_carries_its_reason(self):
        plan, study, _ = tool.resolve()
        for cell, item in plan["cells"].items():
            by_name = {entry["name"]: entry for entry in item["entries"]}
            self.assertEqual(sorted(by_name), ["frequency_hopping", "group_hopping", "offset_band", "two_occasions"])
            self.assertTrue(all(entry["accepted"] and not entry["baseline_input"] and not entry["replayed"]
                                for entry in by_name.values()))
            self.assertEqual((by_name["offset_band"]["executed_by_the_pin"], by_name["offset_band"]["first_subcarrier"]),
                             (True, 12))
            self.assertIn("first block", by_name["offset_band"]["baseline_refusal"])
            self.assertEqual(by_name["two_occasions"]["occasions_per_period"], 2)
            self.assertFalse(by_name["group_hopping"]["executed_by_the_pin"])
            self.assertIn("asserts", by_name["frequency_hopping"]["not_executed_because"])
            self.assertIn("B_SRS is 1", by_name["frequency_hopping"]["baseline_refusal"])

    def test_an_entry_that_the_tables_do_not_hold_is_refused_as_an_entry(self):
        from ocudu_cuda_isac.episodes import cell as profiles
        profile = profiles.load("demo_20mhz")
        declared = [{"name": "comb_three", "changes": {"configuration": {"comb_size": 3}}, "why": "no comb of TS 38.211"}]
        self.assertIn("comb_three is refused as an entry",
                      refusal(self, lambda: cs.registered(profile["sources"]["srs"], 51, 10, declared)))

    def test_a_line_through_runs_of_two_sizes_separates_the_start_of_a_run_from_its_occasions(self):
        start, rate, how = tool.line_fit([(64, 1.0 + 64 * 0.01), (128, 1.0 + 128 * 0.01), (64, 1.0 + 64 * 0.01)])
        self.assertAlmostEqual(start, 1.0)
        self.assertAlmostEqual(rate, 0.01)
        self.assertIn("2 sizes", how)
        start, rate, how = tool.line_fit([(64, 2.0), (64, 2.0)])
        self.assertEqual((start, rate), (0.0, 2.0 / 64))
        self.assertTrue(how.startswith("proportional_upper"))


@unittest.skipIf(np is None, "the evaluator needs NumPy")
class EvaluatorTests(unittest.TestCase):
    def test_the_wideband_coefficient_is_the_mean_of_the_comb_after_its_time_alignment(self):
        profile = cells.load("ota_100mhz")
        info = srs.information(profile["sources"]["srs"]["configuration"])
        delay, scs_hz = 100e-9, 30e3
        gains = np.array([0.5, 0.25j, -0.125, 0.25 - 0.25j])
        comb = info["mapping_initial_subcarrier"] + info["comb_size"] * np.arange(info["sequence_length"])
        squares = gains[:, None] * np.exp(-2j * np.pi * comb * scs_hz * delay)[None, :]
        found = {"time_alignment_s": delay}
        self.assertLess(np.max(np.abs(evaluator.wideband(squares, found, info, scs_hz) - gains)), 1e-12)
        # Without the time alignment the mean over a band of 98 MHz loses the path.
        self.assertLess(np.max(np.abs(evaluator.wideband(squares, {"time_alignment_s": 0.0}, info, scs_hz))), 0.05)

    def test_the_noise_deviation_is_given_back_by_the_rsrp_and_the_noise_variance(self):
        found = {"coefficients": [[10.0, 0.0]] * 4, "rsrp_db": 10 * math.log10(0.25), "noise_variance": 0.0025}
        self.assertAlmostEqual(evaluator.noise_deviation(found), 0.05)
        # Without noise the pin caps the ratio at 40 dB: one hundredth of the root of the summed power.
        self.assertAlmostEqual(evaluator.noise_deviation(dict(found, noise_variance=0.0)), 0.01)

    def test_an_estimate_that_the_estimator_did_not_produce_is_named(self):
        good = {"produced": True, "coefficients": [[1.0, 0.0]] * 4, "epre_db": 0.0, "rsrp_db": 0.0, "noise_variance": 0.1,
                "time_alignment_s": 0.0, "resolution_s": 1e-8, "min_s": -1e-6, "max_s": 1e-6}
        self.assertIsNone(evaluator.check_estimate(good, 4))
        self.assertIn("dropped", evaluator.check_estimate({"produced": False}, 4))
        self.assertIn("each of the 4 receive ports", evaluator.check_estimate(dict(good, coefficients=[[1.0, 0.0]] * 3), 4))
        self.assertIn("not a finite number", evaluator.check_estimate(dict(good, rsrp_db=None), 4))
        self.assertIn("no resolution", evaluator.check_estimate(dict(good, resolution_s=0.0), 4))
        self.assertIn("fields", evaluator.check_estimate({key: good[key] for key in good if key != "max_s"}, 4))

    def test_the_tolerances_between_the_backends_are_those_of_the_pin_and_no_others(self):
        self.assertEqual(evaluator.PIN_TOLERANCES, {"coefficients_relative": 0.06, "epre_db": 0.02, "rsrp_db": 0.02,
                                                    "noise_variance_relative": 0.15, "time_alignment_s": 5e-9})


@unittest.skipIf(np is None, "the job needs NumPy")
class JobTests(unittest.TestCase):
    """The three stages of the job at both cells, on the sets of the tracer double and the double of the tool."""

    @classmethod
    def setUpClass(cls):
        cls.sets = double.shared_sets()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.saved = (tool.launch, tool.find_tool)
        tool.launch, tool.find_tool = double.launch, double.find_tool
        cls.path, _ = double.study_of(cls.root, data=cls.sets)
        cls.plan, cls.study, cls.protocol = tool.resolve(cls.path)
        cls.probe_plan, _, _ = tool.resolve(cls.path, probe=True)
        cls.probe = cls.root / "probe"
        cls.lines = []
        cls.probe_status = tool.run(cls.probe_plan, cls.study, cls.protocol, cls.probe, say=cls.lines.append)
        cls.cost = tool.cost_of(cls.probe_plan, cls.probe, cls.plan, cls.protocol, cls.study)
        cls.job = cls.root / "job"
        cls.status = tool.run(cls.plan, cls.study, cls.protocol, cls.job, cost=cls.cost, say=cls.lines.append)
        cls.matrix = tool.read_json(cls.job / tool.MATRIX_FILE)
        cls.rows = {row["cell"]: row for row in cls.matrix["rows"]}

    @classmethod
    def tearDownClass(cls):
        tool.launch, tool.find_tool = cls.saved
        double.DROP.clear()
        double.FLIP.clear()
        cls.temporary.cleanup()

    def record(self, cell, stage):
        return tool.read_json(self.job / cell / tool.RECORDS[stage])

    def test_both_jobs_end_with_a_record_of_every_stage_and_the_matrix(self):
        self.assertEqual((self.probe_status, self.status), (0, 0))
        self.assertTrue(tool.complete(self.plan, self.job))
        self.assertEqual(cs.check_matrix(self.matrix)["job"], {"plan_sha256": self.plan["sha256"], "mode": "job"})
        self.assertEqual(sorted(self.rows), ["demo_20mhz", "ota_100mhz"])
        for row in self.rows.values():
            self.assertIsNone(cs.whole(row))
            self.assertEqual(row["label"], cs.LABEL)

    def test_the_fixture_binds_the_grid_of_an_occasion_and_agrees_with_two_other_masks(self):
        for cell, pilots in (("demo_20mhz", 288), ("ota_100mhz", 1632)):
            fixture = self.record(cell, "fixture")["fixture"]
            profile = cells.load(cell)
            self.assertEqual((fixture["mask"]["elements"], fixture["information"]["sequence_length"]), (pilots, pilots))
            self.assertEqual(fixture["mask"]["sha256"], cells.mask_sha256(profile["sources"]["srs"]))
            self.assertLessEqual(fixture["sequence"]["largest_difference_to_the_source_module"], 1e-6)
            self.assertEqual(sorted(fixture["unity"]), ["cuda", "host"])
            x = np.load(fixture["x"]["path"])
            self.assertEqual(x.shape, (1, 14, 12 * profile["carrier"]["grid_size_rb"]))
            self.assertEqual((np.count_nonzero(x), np.count_nonzero(x[0, 13, ::2])), (pilots, pilots))
            index = np.load(fixture["active"]["path"])
            self.assertEqual((index.shape, index[0].tolist(), index[-1].tolist()), ((pilots, 2), [13, 0], [13, 2 * pilots - 2]))
            agree = self.rows[cell]["mask"]["agree"]
            self.assertEqual(len(set(agree.values())), 1)

    def test_the_occasion_is_the_one_grant_of_a_channel_plan_and_a_run_holds_one_gain(self):
        directory = self.job / "ota_100mhz" / "replay"
        gains = set()
        for part in sorted(directory.iterdir()):
            channel = tool.read_json(part / evaluator.CHANNEL_PLAN)
            self.assertEqual([grant["grant_id"] for grant in channel["grants"]], ["srs-ota_100mhz-default"])
            self.assertEqual(channel["carrier"], {"rx_ports": 4, "tx_ports": 1, "symbols": 14, "subcarriers": 3276})
            self.assertEqual({(item["slot"] % 10, item["grant_id"]) for item in channel["opportunities"]},
                             {(7, "srs-ota_100mhz-default")})
            self.assertEqual(len({source["entry"]["grid_gain"] for source in channel["sources"]}), 1)
            gains.add(channel["gain"]["value"])
            plan = tool.read_json(part / evaluator.STAGE_PLAN)
            self.assertEqual(sorted(plan), ["backends", "carrier", "channel", "configuration", "run_id", "rx_ports",
                                            "schema", "source", "tolerance"])
            self.assertEqual((plan["schema"], plan["backends"], plan["rx_ports"]),
                             ("srs-stage-plan/v1", ["cuda", "host"], [0, 1, 2, 3]))
        self.assertGreater(len(gains), 1)

    def test_two_gains_in_one_run_are_refused_and_runs_take_their_sizes_in_turn(self):
        rows, _ = evaluator.table_of(self.sets / "data" / "ws_srs_20", self.protocol)
        fixture = self.record("demo_20mhz", "fixture")["fixture"]
        mixed = sorted(rows, key=lambda row: row["grid_gain"])
        self.assertNotEqual(mixed[0]["grid_gain"], mixed[-1]["grid_gain"])
        with self.assertRaises(evaluator.SourceStageError) as caught:
            evaluator.channel_plan("two-gains", [mixed[0], mixed[-1]], cells.load("demo_20mhz"), fixture)
        self.assertIn("two gains in one run", str(caught.exception))
        same = [dict(row, grid_gain=1.0) for row in rows if row["group"] == "training"] * 3
        self.assertEqual([len(chunk) for chunk in evaluator.chunks(same, "training", [1, 2])], [1, 2, 1, 2, 1, 2])
        self.assertEqual([len(chunk) for chunk in evaluator.chunks(same, "training", 4)], [4, 4, 1])
        for chunk in evaluator.chunks(rows, "training", 8):
            self.assertEqual(len({row["grid_gain"] for row in chunk}), 1)

    def test_a_set_is_read_through_its_open_groups_and_a_changed_entry_is_refused(self):
        rows, manifest = evaluator.table_of(self.sets / "data" / "ws_srs_20", self.protocol)
        self.assertEqual({row["group"] for row in rows}, set(ws.OPEN_GROUPS))
        self.assertEqual(len(rows), manifest["counts"]["by_group"]["training"] + manifest["counts"]["by_group"]["validation"])
        taken, _ = evaluator.table_of(self.sets / "data" / "ws_srs_20", self.protocol, {"training": 1, "validation": 2})
        self.assertEqual([row["group"] for row in taken], ["training", "validation", "validation"])
        copied = self.root / "changed-set"
        shutil.copytree(self.sets / "data" / "ws_srs_20", copied)
        entry = copied / rows[0]["directory"].split("/ws_srs_20/")[1] / "manifest.json"
        entry.write_text(entry.read_text(encoding="ascii").replace('"schema"', '"schema" '), encoding="ascii")
        with self.assertRaises(evaluator.SourceStageError) as caught:
            evaluator.table_of(copied, self.protocol)
        self.assertIn("differs from the set manifest", str(caught.exception))

    def test_every_occasion_of_both_open_groups_is_replayed_on_both_backends(self):
        for cell in self.rows:
            replay, row = self.record(cell, "replay"), self.rows[cell]
            self.assertEqual(replay["entries"], {"training": 3, "validation": 3})
            self.assertEqual(replay["occasions"], {group: {"of": 96, "replayed": 96} for group in ws.OPEN_GROUPS})
            self.assertEqual(replay["not_replayed"], [])
            processor = row["processor"]
            self.assertEqual((processor["name"], processor["backend"], processor["acceleration_mode"]),
                             ("srs_estimator", "cuda", "enabled"))
            self.assertEqual((processor["estimated"], processor["dropped"], processor["occasions"]), (192, 0, 192))
            self.assertEqual(processor["beside"], {"host": {"estimated": 192, "dropped": 0}})
            self.assertEqual(sum(part["occasions"] for part in replay["parts"]), 192)
            self.assertTrue(all(part["reference_difference"] <= 1e-6 and part["x_differs"] == 0 for part in replay["parts"]))

    def test_o1_and_o2_are_formed_again_offline_bit_for_bit_on_every_occasion(self):
        for cell, subcarriers, pilots in (("demo_20mhz", 612, 288), ("ota_100mhz", 3276, 1632)):
            control = self.rows[cell]["controls"]
            self.assertEqual(control["occasions"], 192)
            self.assertEqual(control["o1_offline"], {"elements": 192 * 4 * subcarriers, "differ": 0,
                                                     "occasions_that_differ": 0})
            self.assertEqual(control["o2_offline"], {"elements": 192 * 4 * pilots, "differ": 0, "occasions_that_differ": 0,
                                                     "valid": 192 * 4 * pilots, "validity_differs": 0})

    def test_the_archives_hold_the_grid_of_the_srs_symbol_and_its_least_squares(self):
        directory = sorted((self.job / "demo_20mhz" / "replay").iterdir())[0]
        part = evaluator.Part(directory)
        fixture = self.record("demo_20mhz", "fixture")["fixture"]
        self.assertEqual((part.o1_shape[1:], part.o2_shape[1:]), ((4, 1, 612), (4, 1, 288)))
        self.assertEqual(part.o1.shape[0], part.count)
        # The odd subcarriers of the SRS symbol carry no reference: they hold the noise of the set alone.
        reference = tool.reference_of(fixture)
        even, odd = np.asarray(part.o1[0, 0, 0, 0::2]), np.asarray(part.o1[0, 0, 0, 1::2])
        self.assertGreater(float(np.mean(np.abs(even[:288]) ** 2)), 2 * float(np.mean(np.abs(odd) ** 2)))
        again = even[:288].astype(np.complex128) * np.conj(reference.astype(np.complex128))
        self.assertLess(float(np.max(np.abs(again - np.asarray(part.o2[0, 0, 0])))), 1e-5)
        self.assertEqual(len(part.lines), part.count)
        self.assertEqual(sorted(part.lines[0]["estimates"]), ["cuda", "host"])
        part.close()

    def test_a_run_with_a_changed_byte_or_another_plan_is_refused(self):
        directory = sorted((self.job / "demo_20mhz" / "replay").iterdir())[0]
        copied = self.root / "changed-run"
        shutil.copytree(directory, copied)
        archive = copied / "out" / evaluator.O1_FILE
        data = bytearray(archive.read_bytes())
        data[100] ^= 1
        archive.write_bytes(bytes(data))
        with self.assertRaises(evaluator.SourceStageError) as caught:
            evaluator.Part(copied)
        self.assertIn("differs from the size or the hash", str(caught.exception))
        archive.write_bytes(bytes(data[:-8]))
        with self.assertRaises(evaluator.SourceStageError):
            evaluator.Part(copied, verify=False)
        other = self.root / "other-plan"
        shutil.copytree(directory, other)
        plan = tool.read_json(other / evaluator.STAGE_PLAN)
        plan["backends"] = ["host"]
        (other / evaluator.STAGE_PLAN).write_text(json.dumps(plan), encoding="ascii")
        with self.assertRaises(evaluator.SourceStageError) as caught:
            evaluator.Part(other)
        self.assertIn("other plans", str(caught.exception))

    def test_the_wideband_coefficients_are_the_mean_of_the_least_squares_on_the_comb(self):
        for cell in self.rows:
            executed = self.rows[cell]["controls"]["executed"]
            for backend in ("cuda", "host"):
                found = executed["backends"][backend]
                self.assertEqual((found["occasions"], found["produced"], found["problems"]), (192, 192, []))
                self.assertEqual((found["wideband"]["compared"], found["wideband"]["beyond_tolerance"]), (192, 0))
            between = executed["between_backends"]
            self.assertEqual((between["first"], between["second"], between["occasions"]), ("cuda", "host", 192))
            self.assertIn("no expectation", between["note"])

    def test_the_least_squares_lies_under_the_stored_channel_by_the_noise_of_its_level(self):
        for cell in self.rows:
            fidelity = self.rows[cell]["controls"]["o2_against_the_stored_channel"]
            self.assertEqual(sum(value["occasions"] for value in fidelity.values()), 192)
            for level, value in fidelity.items():
                self.assertLess(abs(value["error_db"] + float(level)), 2.5)

    def test_the_eligible_counts_state_the_target_that_their_negatives_resolve(self):
        for cell in self.rows:
            row = self.rows[cell]
            window, interval = row["eligible"]["units"]["window"], row["eligible"]["units"]["interval"]
            # 3 validation entries of 16 occasions: two windows of eight and one interval of sixteen each.
            self.assertEqual(window["by_group"]["validation"], {"complete": 12, "incomplete": 0, "target_absent": 6,
                                                                "target_present": 6})
            self.assertEqual((window["validation_negatives"], interval["validation_negatives"]), (6, 3))
            self.assertEqual(window["operating_point"], ws.operating_point(6))
            self.assertAlmostEqual(window["operating_point"]["resolved_target"], 5 / 6)
            self.assertIsNone(interval["operating_point"]["resolved_target"])
            self.assertIn("resolve no target", cs.finest_target(row, "interval"))
        # The counts of the approved budget of I-03, by the same rule: 512 windows and 128 intervals.
        made = cs.eligible_of({}, {"training": {}, "validation": {"target_absent": 512}},
                              {"training": {}, "validation": {"target_absent": 128}})
        self.assertTrue(made["units"]["window"]["operating_point"]["meets"])
        self.assertAlmostEqual(made["units"]["interval"]["operating_point"]["resolved_target"], 5 / 128)

    def test_a_row_names_its_backend_its_three_masks_and_no_latency(self):
        row = self.rows["ota_100mhz"]

        def seeded(change):
            changed = copy.deepcopy(row)
            change(changed)
            return refusal(self, lambda: cs.check_row(changed))

        self.assertIn("one digest of three", seeded(lambda r: r["mask"]["agree"].update(cell_profile="0" * 64)))
        self.assertIn("executing backend", seeded(lambda r: r["processor"].update(backend=None)))
        self.assertIn("executing backend", seeded(lambda r: r["processor"].update(acceleration_mode="auto")))
        self.assertIn("do not add up", seeded(lambda r: r["processor"].update(dropped=1)))
        self.assertIn("no estimate per subcarrier", seeded(lambda r: r["evidence"]["o3_executed"].update(per_subcarrier=True)))
        self.assertIn("rule 1", seeded(lambda r: r["eligible"]["occasions"].update(held_out={"replayed": 1, "of": 1})))
        self.assertIn("rule 2", seeded(lambda r: r["eligible"]["units"]["window"]["operating_point"].update(meets=True)))
        self.assertIn("accuracy only", seeded(lambda r: r.update(latency={"p50_us": 100.0})))
        self.assertIn("carries its reason", seeded(lambda r: r["entries"][0].update(baseline_refusal=None)))
        twice = copy.deepcopy(self.matrix)
        twice["rows"].append(copy.deepcopy(row))
        self.assertIn("two rows", refusal(self, lambda: cs.check_matrix(twice)))

    def test_a_finished_job_launches_nothing_and_another_plan_runs_in_a_directory_of_its_own(self):
        before = len(double.LAUNCHED)
        self.assertEqual(tool.run(self.plan, self.study, self.protocol, self.job, say=lambda text: None), 0)
        self.assertEqual(len([words for words in double.LAUNCHED[before:] if Path(words[0]).name == "srs_stage"]), 0)
        with self.assertRaises(tool.JobError) as caught:
            tool.run(self.probe_plan, self.study, self.protocol, self.job, say=lambda text: None)
        self.assertIn("a changed study runs in a directory of its own", str(caught.exception))

    def test_the_job_starts_with_the_cost_of_the_quick_check_and_above_the_bound_with_an_approval(self):
        with self.assertRaises(tool.JobError) as caught:
            tool.run(self.plan, self.study, self.protocol, self.root / "no-cost", say=lambda text: None)
        self.assertIn("run --cost FILE", str(caught.exception))
        self.assertFalse((self.root / "no-cost").exists())
        cost = self.cost
        self.assertEqual((cost["schema"], cost["job"]["binding_sha256"]), (tool.COST_SCHEMA, tool.binding_of(self.plan)))
        self.assertFalse(cost["needs_approval"])
        for item in cost["cells"].values():
            self.assertEqual((item["entries"], item["occasions"]), (6, 192))
            self.assertIn("2 sizes", item["measured"]["fit"])
        other = dict(cost, job=dict(cost["job"], binding_sha256="0" * 64))
        with self.assertRaises(tool.JobError) as caught:
            tool.check_start(self.plan, other, say=lambda text: None)
        self.assertIn("write the cost of this tree first", str(caught.exception))
        dear = dict(cost, hours=2.0)
        with self.assertRaises(tool.JobError) as caught:
            tool.check_start(self.plan, dear, root=self.root, say=lambda text: None)
        self.assertIn("approve --cost FILE --by NAME", str(caught.exception))
        approval = tool.approval_of(self.plan, dear, "A Reviewer")
        (self.root / tool.APPROVAL).parent.mkdir(parents=True, exist_ok=True)
        (self.root / tool.APPROVAL).write_text(json.dumps(approval), encoding="ascii")
        self.assertEqual(tool.check_start(self.plan, dear, root=self.root, say=lambda text: None)["approved_by"], "A Reviewer")
        with self.assertRaises(tool.JobError):
            tool.approval_of(self.plan, dear, "")

    def test_an_interrupted_run_is_set_aside_and_only_that_run_is_replayed_again(self):
        job = self.root / "resumed"
        shutil.copytree(self.job, job)
        cell = job / "demo_20mhz"
        parts = sorted((cell / "replay").iterdir())
        (cell / tool.RECORDS["replay"]).unlink()
        (cell / tool.RECORDS["row"]).unlink()
        (job / tool.MATRIX_FILE).unlink()
        (parts[1] / "part.json").unlink()
        before = len(double.LAUNCHED)
        self.assertEqual(tool.run(self.plan, self.study, self.protocol, job, cost=self.cost, say=lambda text: None), 0)
        launched = [words for words in double.LAUNCHED[before:] if Path(words[0]).name == "srs_stage"]
        self.assertEqual(len(launched), 1)
        self.assertTrue((parts[1].parent / (parts[1].name + ".interrupted-1")).is_dir())
        self.assertEqual(tool.read_json(cell / tool.RECORDS["row"])["eligible"], self.rows["demo_20mhz"]["eligible"])

    def test_an_estimate_that_the_device_dropped_is_counted_and_the_row_is_not_whole(self):
        double.DROP["cuda"] = {3}
        try:
            job = self.root / "dropped"
            status = tool.run(self.plan, self.study, self.protocol, job, cost=self.cost, say=lambda text: None)
        finally:
            double.DROP.clear()
        self.assertEqual(status, 0)
        row = tool.read_json(job / "demo_20mhz" / tool.RECORDS["row"])
        replay = tool.read_json(job / "demo_20mhz" / tool.RECORDS["replay"])
        runs = len(replay["parts"])
        self.assertEqual((row["processor"]["dropped"], row["processor"]["estimated"]), (runs, 192 - runs))
        self.assertEqual(row["processor"]["beside"]["host"], {"estimated": 192, "dropped": 0})
        # The dropped occasion takes its pair with it: neither member counts as replayed, and its window is incomplete.
        self.assertEqual(sum(found["replayed"] for found in row["eligible"]["occasions"].values()), 192 - 2 * runs)
        self.assertEqual(len(replay["not_replayed"]), runs)
        self.assertIn("dropped", cs.whole(row) + " dropped")
        self.assertIsNotNone(cs.whole(row))
        incomplete = sum(found["incomplete"] for found in row["eligible"]["units"]["window"]["by_group"].values())
        self.assertEqual(incomplete, 2 * runs)
        self.assertIn("dropped it", replay["evidence"]["backends"]["cuda"]["problems"][0])

    def more_launches(self, job, launcher, said=None):
        """The job at one cell as a unit of the campaign runs it: with three launches of a part, on a launcher."""
        saved = (tool.launch, tool.LAUNCHES, tool.host_snapshot)
        tool.launch, tool.LAUNCHES, tool.host_snapshot = launcher, 3, lambda: {"utc": "the double"}
        try:
            return tool.run(self.plan, self.study, self.protocol, job, cost=self.cost, only_cells=["demo_20mhz"],
                            say=(said if said is not None else []).append)
        finally:
            tool.launch, tool.LAUNCHES, tool.host_snapshot = saved

    def test_with_more_launches_a_launch_without_an_estimate_of_the_device_is_set_aside_and_made_again(self):
        # The first rehearsal of the Spark kept two such launches of srs-100 as parts of a unit that was executed.
        job, said, before = self.root / "again", [], len(double.LAUNCHED)
        self.more_launches(job, double.device_down(1), said)
        cell = job / "demo_20mhz"
        replay, row = tool.read_json(cell / tool.RECORDS["replay"]), tool.read_json(cell / tool.RECORDS["row"])
        launched = [words for words in double.LAUNCHED[before:] if "--plan" in words]
        self.assertEqual(len(launched), len(replay["parts"]) + 1)
        self.assertEqual({part["tool_status"] for part in replay["parts"]}, {0})
        self.assertEqual((replay["backends"]["cuda"]["dropped"], replay["not_replayed"]), (0, []))
        self.assertIsNone(cs.whole(row))
        part = tool.read_json(cell / "replay" / "validation-000" / "part.json")
        self.assertEqual(part["launches"], {"allowed": 3, "made": 2, "set_aside": [
            {"directory": "launches/validation-000.launch-1",
             "backends": {"cuda": {"estimated": 0, "dropped": 32}, "host": {"estimated": 32, "dropped": 0}}}]})
        self.assertEqual(tool.read_json(cell / "replay" / "validation-001" / "part.json")["launches"],
                         {"allowed": 3, "made": 1, "set_aside": []})
        self.assertEqual([(item["part"], item["directory"]) for item in replay["launches"]["set_aside"]],
                         [("validation-000", "launches/validation-000.launch-1")])
        # What the launch left is kept, with a snapshot of the host, and lies where no record of the unit is read.
        kept = cell / "launches" / "validation-000.launch-1"
        self.assertTrue((kept / "tool.log").is_file() and (kept / "out" / evaluator.NATIVE_REPORT).is_file())
        self.assertEqual(tool.read_json(kept / "host.json"), {"utc": "the double"})
        self.assertFalse((kept / "part.json").exists())
        self.assertEqual(sorted(path.name for path in (cell / "replay").iterdir()),
                         sorted(part["name"] for part in replay["parts"]))
        self.assertTrue(any("launch 1 of at most 3 ended with cuda 0 estimated and 32 dropped" in text for text in said))

    def test_a_device_that_estimates_in_no_launch_of_a_part_stops_the_stage_and_nothing_of_the_part_is_recorded(self):
        job = self.root / "down"
        with self.assertRaises(tool.JobError) as caught:
            self.more_launches(job, double.device_down(3))
        self.assertIn("the backend cuda estimated no occasion in the last of 3 launches", str(caught.exception))
        self.assertIn("an error of the device and no outcome of an estimate", str(caught.exception))
        cell = job / "demo_20mhz"
        self.assertFalse((cell / "replay" / "validation-000").exists())
        self.assertFalse((cell / tool.RECORDS["replay"]).exists())
        self.assertEqual(sorted(path.name for path in (cell / "launches").iterdir()),
                         [f"validation-000.launch-{number}" for number in (1, 2, 3)])
        # The next start, on a device that estimates, replays that part and the one behind it, and none before it.
        before = len(double.LAUNCHED)
        self.more_launches(job, double.launch)
        self.assertEqual(len([words for words in double.LAUNCHED[before:] if "--plan" in words]), 2)
        part = tool.read_json(cell / "replay" / "validation-000" / "part.json")
        self.assertEqual((part["tool_status"], part["launches"]["made"], len(part["launches"]["set_aside"])), (0, 1, 3))
        self.assertIsNone(cs.whole(tool.read_json(cell / tool.RECORDS["row"])))

    def test_with_more_launches_a_part_that_an_earlier_start_kept_with_a_dropped_estimate_is_replayed_again(self):
        # The job of I-07 keeps such a part as an outcome that its row states: one launch, as it was accepted.
        job = self.root / "kept"
        saved = tool.launch
        tool.launch = double.device_down(1)
        try:
            tool.run(self.plan, self.study, self.protocol, job, cost=self.cost, only_cells=["demo_20mhz"],
                     say=lambda text: None)
        finally:
            tool.launch = saved
        cell = job / "demo_20mhz"
        first = tool.read_json(cell / "replay" / "validation-000" / "part.json")
        self.assertEqual((first["tool_status"], first["backends"]["cuda"]["estimated"], "launches" in first), (1, 0, False))
        self.assertFalse((cell / "launches").exists())
        # A unit of the campaign that is started again on that directory, behind the record of the stage being set aside.
        for name in ("replay", "row"):
            (cell / tool.RECORDS[name]).rename(cell / (tool.RECORDS[name] + ".replaced-1"))
        said, before = [], len(double.LAUNCHED)
        self.more_launches(job, double.launch, said)
        self.assertEqual(len([words for words in double.LAUNCHED[before:] if "--plan" in words]), 1)
        replay = tool.read_json(cell / tool.RECORDS["replay"])
        self.assertEqual(({part["tool_status"] for part in replay["parts"]}, replay["backends"]["cuda"]["dropped"]), ({0}, 0))
        self.assertEqual(tool.read_json(cell / "launches" / "validation-000.launch-1" / "part.json"), first)
        self.assertTrue(any("the launch that an earlier start kept, cuda 0 estimated and 32 dropped" in text
                            for text in said))

    def test_one_changed_bit_of_a_stored_grid_is_counted_by_the_offline_control(self):
        double.FLIP.add(5)
        try:
            job = self.root / "flipped"
            tool.run(self.plan, self.study, self.protocol, job, cost=self.cost, only_cells=["demo_20mhz"],
                     say=lambda text: None)
        finally:
            double.FLIP.clear()
        replay = tool.read_json(job / "demo_20mhz" / tool.RECORDS["replay"])
        runs = len(replay["parts"])
        self.assertEqual((replay["control"]["o1"]["differ"], replay["control"]["o1"]["occasions_that_differ"]), (runs, runs))
        # The changed element lies on the comb: the least squares of the archive is no longer that of its grid.
        self.assertEqual(replay["control"]["o2"]["differ"], runs)
        self.assertFalse((job / tool.MATRIX_FILE).exists())

    def test_the_tool_is_run_without_a_variable_that_changes_which_path_executes(self):
        import os
        os.environ["OCUDU_SRS_ACCELERATION_FORCE"] = "1"
        try:
            self.assertNotIn("OCUDU_SRS_ACCELERATION_FORCE", tool.tool_env())
        finally:
            del os.environ["OCUDU_SRS_ACCELERATION_FORCE"]
        fixture = [words for words in double.LAUNCHED if "--fixture" in words][0]
        self.assertIn("--cuda", fixture)

    def test_a_line_of_a_tool_is_made_printable_before_it_is_a_line_of_a_record(self):
        self.assertEqual(tool.printable("a\x00b\nc\td"), "a b c d")
        self.assertLessEqual(len(tool.printable("x" * 1000)), 300)


class NativeTests(unittest.TestCase):
    """The host-free core of native/ocudu_adapter/srs, built on its own, and what the build lists say of the tool."""

    @classmethod
    def setUpClass(cls):
        cls.missing = [name for name in ("cmake", "ctest") if not shutil.which(name)]
        cls.temporary = tempfile.TemporaryDirectory()
        cls.build = Path(cls.temporary.name) / "build"
        cls.log = ""
        if not cls.missing:
            for command in (["cmake", "-S", str(SRS_DIR), "-B", str(cls.build)], ["cmake", "--build", str(cls.build)]):
                done = subprocess.run(command, capture_output=True, text=True, check=False)
                cls.log += done.stdout + done.stderr
                if done.returncode != 0:
                    cls.missing = ["a build of the core that succeeds"]
                    break

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_the_core_builds_without_a_warning_and_its_cases_pass(self):
        if self.missing:
            self.skipTest("the native core needs " + ", ".join(self.missing) + "\n" + self.log[-2000:])
        self.assertNotIn("warning:", self.log)
        done = subprocess.run(["ctest", "--output-on-failure"], cwd=self.build, capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn(f"100% tests passed, 0 tests failed out of {len(CASES)}", done.stdout)

    def test_the_build_list_names_the_cases_and_compiles_the_least_squares_without_contraction(self):
        cmake = (SRS_DIR / "CMakeLists.txt").read_text(encoding="ascii")
        import re
        self.assertEqual(tuple(re.search(r"set\(SRS_CORE_CASES ([^)]*)\)", cmake)[1].split()), CASES)
        self.assertRegex(cmake, r"target_compile_options\(srs_core PRIVATE\s+-O2 -ffp-contract=off")
        self.assertNotIn("target_compile_options(srs_stage", cmake)
        self.assertIn("target_link_libraries(srs_stage PRIVATE srs_core replay_core ocudu_pin_fixture)", cmake)
        self.assertIn("add_test(NAME srs_stage_host_unity COMMAND srs_stage --self-test)", cmake)
        adapter = (ROOT / "native/ocudu_adapter/CMakeLists.txt").read_text(encoding="ascii")
        self.assertEqual(adapter.count("add_subdirectory(srs)"), 1)

    def test_the_tool_reads_the_backend_from_the_factory_and_no_private_header_of_the_pin(self):
        source = (SRS_DIR / "srs_stage.cpp").read_text(encoding="ascii")
        self.assertNotIn("srs_estimator_cuda_impl", source)
        self.assertNotIn('#include "lib/', source)
        self.assertNotIn("cuda_runtime", source)
        for needed in ("create_srs_estimator_generic_factory", "is_srs_estimator_acceleration_available",
                       "create_low_papr_sequence_generator_sw_factory", "get_srs_information", "OCUDU_SRS_ACCELERATION",
                       '"enabled"', '"disabled"', "replay.fill(", "least_squares("):
            self.assertIn(needed, source)
        core = (SRS_DIR / "srs_core.h").read_text(encoding="ascii") + (SRS_DIR / "srs_core.cpp").read_text(encoding="ascii")
        self.assertNotIn("ocudu/", core)

    def test_the_core_holds_the_table_of_the_source_module(self):
        import re
        text = (SRS_DIR / "srs_core.cpp").read_text(encoding="ascii")
        body = text[text.index("const row TABLE[4][64]"):text.index("bool is_prime")]
        pairs = [(int(a), int(b)) for a, b in re.findall(r"\{(\d+), (\d+)\}", body)]
        self.assertEqual(pairs, [pair for column in srs.BANDWIDTH for pair in column])


if __name__ == "__main__":
    unittest.main()
