#!/usr/bin/env python3
"""Unit gate of the driver of implementation index I-02 (selector cell_profiles).

No stage is rehearsed on doubles here: the driver has a mode --plan, and this module runs it. What
is checked beside it is what the driver writes and reads on its own: the configuration it writes
for each accepted driver, against the loader of that driver; the command of each stage; the
grade of the Table II row on a transcript; and what it reads out of radio records and of a grade.

    python tests/unit/test_cell_profiles_driver.py -v
"""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import cell  # noqa: E402
from ocudu_cuda_isac.sensing import native_estimate as estimate  # noqa: E402
import estimate_study  # noqa: E402
import verify_pusch_log  # noqa: E402

DRIVER = ROOT / "tests/integration/cell_profiles.py"
CONFIG = ROOT / "configs/integration/cell_profiles.json"
GATE = ROOT / "experiments/infocom_ws/gates/i02.json"
TRANSCRIPT = ROOT / "tests/audit/transcripts/paper.log"
GRID_GAIN = 2942.424262171567   # of the pair as a development host traced it: a run records its own


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load_script("cell_profiles_driver", DRIVER)


def row_transcript(cpu=(990.0, 1010.0, 1030.0), gpu=(240.0, 250.0, 260.0), speedup="4.04", cpu_pass=200):
    """The transcript of the accepted Table II row, as the pinned test prints it at 273 blocks."""
    text = TRANSCRIPT.read_text(encoding="utf-8")
    for old, new in (
            ("Config: 51 PRB,", "Config: 273 PRB,"),
            ("TBS: 54296 bits (6787 bytes), Base Graph: BG1, Codeblocks: 7, Modulation: 256QAM",
             "TBS: 295176 bits (36897 bytes), Base Graph: BG1, Codeblocks: 36, Modulation: 256QAM"),
            ("CPU total:          293.0    304.0    315.0", "CPU total:      %8.1f %8.1f %8.1f" % cpu),
            ("GPU total:          256.0    264.9    274.0", "GPU total:      %8.1f %8.1f %8.1f" % gpu),
            ("Speedup:                  1.15x", f"Speedup:                  {speedup}x"),
            ("CPU: 200/200 pass (0.0% BLER)", f"CPU: {cpu_pass}/200 pass (0.0% BLER)")):
        if old not in text:
            raise AssertionError(f"the transcript of the accepted row holds no line {old!r}")
        text = text.replace(old, new)
    return text


class Setup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = driver.load_config(CONFIG)
        cls.facts = driver.resolve(cls.config)

    def stage(self, name, measured=None):
        return driver.stage_config(name, self.config, self.facts, {"grid_gain": GRID_GAIN} if measured is None
                                   else measured)


class Configuration(Setup):
    def test_the_configuration_names_both_cells_three_grants_and_the_six_accepted_drivers(self):
        config = self.config
        self.assertEqual((config["cell"], config["beside"]), ("ota_100mhz", "demo_20mhz"))
        self.assertEqual([item["role"] for item in config["grants"]], ["base", "table2", "offset"])
        self.assertEqual(list(config["stages"]), [name for name, _, _ in driver.STAGES])
        for name, stage in config["stages"].items():
            self.assertEqual((stage["driver"], stage["base"]),
                             (f"tests/integration/{name}.py", f"configs/integration/{name}.json"))
        self.assertEqual([case for _, case, _ in driver.STAGES],
                         ["realize", "trace", "decode", "decode", "parity", "parity"])
        self.assertEqual(set(driver.THROUGH) | {"profiles", "grants", "refusals", "builds", "storage", "record"},
                         set(driver.CASES))
        self.assertTrue(CONFIG.read_bytes().isascii() and DRIVER.read_bytes().isascii())

    def test_a_configuration_that_cannot_close_the_step_is_refused(self):
        def refused(change):
            config = json.loads(CONFIG.read_text(encoding="ascii"))
            change(config)
            with tempfile.TemporaryDirectory() as scratch:
                path = Path(scratch) / "config.json"
                path.write_text(json.dumps(config), encoding="ascii")
                with self.assertRaises(driver.DriverError) as caught:
                    driver.load_config(path)
            return str(caught.exception)

        self.assertIn("is no integration-config/cell_profiles/v1", refused(lambda c: c.update(index="I-03")))
        self.assertIn("two entries of the axis cell", refused(lambda c: c.update(beside="ota_100mhz")))
        self.assertIn("in that order", refused(lambda c: c["grants"].reverse()))
        self.assertIn("is not in this tree", refused(lambda c: c["grants"][0].update(path="configs/grants/none.json")))
        self.assertIn("names the accepted drivers", refused(lambda c: c["stages"].pop("pilot_ls")))
        self.assertIn("tolerance declares", refused(lambda c: c["tolerance"].pop("noisy")))
        self.assertIn("study says", refused(lambda c: c.update(study={})))
        self.assertIn("table2 requires", refused(lambda c: c["table2"].pop("paper")))
        self.assertIn("blocks lists", refused(lambda c: c.update(blocks=[])))
        self.assertIn("which this tree does not hold", refused(lambda c: c.update(baseline="experiments/none.json")))

    def test_the_numbers_of_the_card_follow_from_both_profiles(self):
        for name in cell.CELLS:
            found, problems = driver.number_problems(self.facts["derived"][name],
                                                     cell.srs_facts(self.facts["profiles"][name]),
                                                     self.config["expect"][name])
            self.assertEqual(problems, [], name)
            self.assertEqual(set(found), set(self.config["expect"][name]))
        wrong = dict(self.config["expect"]["ota_100mhz"], estimate_bytes_fp16=157_248)   # three DM-RS symbols
        problems = driver.number_problems(self.facts["derived"]["ota_100mhz"],
                                          cell.srs_facts(self.facts["profiles"]["ota_100mhz"]), wrong)[1]
        self.assertEqual(problems, ["estimate_bytes_fp16 is 104832, the card states 157248"])

    def test_the_base_grant_is_the_layout_of_the_profile_and_both_episode_configurations_trace_it(self):
        base = self.facts["grants"]["base"]
        self.assertEqual((base["cell"], base["departs"], base["grant"].grant_id), ("ota_100mhz", [], "ota-273prb-4rx"))
        self.assertEqual(self.facts["order"], ["ota-273prb-4rx", "table2-273prb-1rx", "two-prb-offset-273"])
        self.assertEqual((len(self.facts["pair"]["schedule"].opportunities), len(self.facts["pair"]["schedule"].grants)),
                         (24, 6))
        changed = copy.deepcopy(self.config)
        changed["grants"][0], changed["grants"][1] = dict(changed["grants"][1], role="base"), \
            dict(changed["grants"][0], role="table2")
        with self.assertRaisesRegex(driver.DriverError, "departs from the PUSCH layout of the profile ota_100mhz in: "
                                                        "mcs, rx_ports, n_cell_id"):
            driver.resolve(changed)
        # The expectations of the fixture are those of the grant records.
        for role in driver.ROLES:
            item = self.facts["grants"][role]
            derived = item["grant"].derived()
            self.assertEqual((item["expect"]["tbs_bits"], item["expect"]["tb_sha256"]),
                             (derived["tbs_bits"], derived["tb_sha256"]))
            pilot = item["expect"]["pilot"]
            self.assertEqual((pilot["symbol"], pilot["subcarrier"]), item["grant"].pilot_index[pilot["index"]])
            self.assertAlmostEqual(complex(*pilot["reference"]), item["grant"].pilot_reference[0][pilot["index"]], 12)
            for symbol in item["expect"]["data"]:
                self.assertEqual((symbol["symbol"], symbol["subcarrier"]), item["grant"].data_index[symbol["index"]])


class StageConfigurations(Setup):
    def test_each_stage_configuration_is_accepted_by_the_loader_of_its_driver(self):
        with tempfile.TemporaryDirectory() as scratch:
            for name, _, _ in driver.STAGES:
                path = Path(scratch) / f"{name}.json"
                driver.write_json(path, self.stage(name))
                accepted = load_script(f"{name}_accepted_driver", ROOT / self.config["stages"][name]["driver"])
                loaded = accepted.load_config(path)   # raises ConfigError where a field is missing or unknown
                self.assertEqual(loaded["selector"], name)
                self.assertTrue(path.read_bytes().isascii(), name)

    def test_the_fixture_and_the_trace_are_configured_on_the_grants_and_episodes_of_the_cell(self):
        fixture = self.stage("grant_fixture")
        self.assertEqual([case["grant"] for case in fixture["cases"]],
                         ["configs/grants/two_prb_offset_273.json", "configs/grants/ota_273prb_4rx.json",
                          "configs/grants/table2_273prb_1rx.json"])
        self.assertEqual([case.get("pinned_dmrs_reference") for case in fixture["cases"]],
                         ["differs", None, "identical"])
        accepted = json.loads((ROOT / "configs/integration/grant_fixture.json").read_text(encoding="ascii"))
        self.assertEqual(fixture["tolerance"], accepted["tolerance"])
        # The offset grant has the transport block and the allocation of the frozen one, so the same symbols.
        frozen = next(case for case in accepted["cases"] if case["grant"].endswith("two_prb_offset.json"))
        self.assertEqual(fixture["cases"][0]["expect"], frozen["expect"])
        trace = self.stage("episode_pair")
        self.assertEqual(trace["pair"]["config"], "configs/episodes/reference_pair_100.json")
        self.assertEqual(trace["set"]["config"], "configs/episodes/smoke_set_100.json")
        expect = trace["pair"]["expect"]
        self.assertEqual((expect["opportunities"], expect["grants"], expect["span_mhz"],
                          expect["occupied_bandwidth_mhz"]), (24, 6, [-49.14, 49.11], 98.28))
        # The numerology and the geometry are those of the demonstration, so its timing and its power ratio stand.
        demo = json.loads((ROOT / "configs/integration/episode_pair.json").read_text(encoding="ascii"))
        for key in ("dmrs_spacing_us", "next_slot_gap_us", "scattered_to_direct_db"):
            self.assertEqual(expect[key], demo["pair"]["expect"][key])
        self.assertEqual(sorted(expect["rehearsal_sha256"]), ["a_h.npy", "b_h.npy", "w.npy"])
        self.assertNotIn("base_x_sha256", expect)

    def test_the_decode_stages_expect_the_gain_that_the_trace_of_the_run_stored(self):
        for name in ("grid_apply", "replay_pusch"):
            with self.assertRaisesRegex(driver.DriverError, "needs the grid gain of the stored pair"):
                driver.stage_config(name, self.config, self.facts, {})
            made = self.stage(name, {"grid_gain": 1234.5})
            self.assertEqual(made["pair"]["expect"]["grid_gain"], 1234.5)
            self.assertEqual((made["pair"]["entry"], made["pair"]["grant_stores"]),
                             ("episode_pair/reference_pair/store", ["episode_pair/grant_fixture"]))
        applied = self.stage("grid_apply")
        self.assertEqual(applied["allocation"], {"changed_grant": "two-prb-offset-273"})
        self.assertAlmostEqual(applied["pair"]["expect"]["g_sigma"], 0.0316228, 7)
        decoded = self.stage("replay_pusch")
        self.assertEqual(decoded["unity"]["grants"], ["table2-273prb-1rx", "two-prb-offset-273"])
        # The driver of Sprint 2.4 holds one LDPC iteration count for every unity decode of the host path, the
        # one its loopbacks recorded at the demonstration cell. On the Spark the loopback of the Table II grant
        # at 273 blocks recorded 2.0 (run i02-check-spark-ecf8-20261210T001833Z): that grant is left out.
        counts = {"ota-273prb-4rx": 1.0, "table2-273prb-1rx": 2.0, "two-prb-offset-273": 1.0}
        made = self.stage("replay_pusch", {"grid_gain": GRID_GAIN, "loopback": counts})
        self.assertEqual(made["unity"]["grants"], ["two-prb-offset-273"])
        self.assertEqual(made["unity"]["expect"]["ldpc_iterations"], 1.0)   # the accepted value is not moved
        self.assertEqual(sorted(made["unity"]["expect"]["bytes"]), sorted(counts))
        shipped = [self.facts["grants"][role]["grant"] for role in ("table2", "offset")]
        self.assertEqual(driver.unity_grants(1.0, shipped, counts), (["two-prb-offset-273"], {"table2-273prb-1rx": 2.0}))
        self.assertEqual(driver.unity_grants(1.0, shipped, dict(counts, **{"table2-273prb-1rx": 1.0}))[1], {})
        # A loopback that recorded no count is no evidence for the accepted value.
        self.assertEqual(driver.unity_grants(1.0, shipped, {})[0], [])
        with tempfile.TemporaryDirectory() as scratch:
            place = Path(scratch) / "table2-273prb-1rx" / "native"
            place.mkdir(parents=True)
            driver.write_json(place / "native.json", {"loopback": {"ldpc_iterations_mean": 2.0, "tb_crc_ok": True}})
            self.assertEqual(driver.loopbacks(Path(scratch), ["table2-273prb-1rx", "ota-273prb-4rx"]),
                             {"table2-273prb-1rx": 2.0, "ota-273prb-4rx": None})
        self.assertEqual(decoded["unity"]["expect"]["bytes"],
                         {"ota-273prb-4rx": 6528, "table2-273prb-1rx": 36_897, "two-prb-offset-273": 48})
        self.assertEqual((decoded["pair"]["expect"]["tb_bytes"], decoded["backends"]), (6528, ["cpu", "cuda"]))
        demo = json.loads((ROOT / "configs/integration/replay_pusch.json").read_text(encoding="ascii"))
        self.assertEqual(decoded["receiver"], demo["receiver"])
        # The noise floor of the pinned estimator sets the SINR of a unity channel, not the bandwidth.
        self.assertEqual(decoded["unity"]["expect"]["sinr_db"], demo["unity"]["expect"]["sinr_db"])

    def test_the_parity_stages_expect_the_shapes_and_the_bytes_of_the_profile(self):
        tapped = self.stage("pilot_ls")
        self.assertEqual(tapped["unity"]["expect"]["shape"],
                         {"ota-273prb-4rx": [4, 2, 1638], "table2-273prb-1rx": [1, 2, 1638],
                          "two-prb-offset-273": [1, 2, 12]})
        self.assertEqual(tapped["unity"]["expect"]["first_subcarrier"],
                         {"ota-273prb-4rx": 0, "table2-273prb-1rx": 0, "two-prb-offset-273": 180})
        self.assertEqual(tapped["pair"]["expect"], {"opportunities": 48, "shape": [4, 2, 1638], "payload_bytes": 104_832})
        exported = self.stage("native_estimate")
        expect = exported["expect"]
        self.assertEqual(expect["shape"], {"ota-273prb-4rx": [2, 273, 4, 12], "table2-273prb-1rx": [2, 273, 1, 12],
                                           "two-prb-offset-273": [2, 2, 1, 12]})
        self.assertEqual((expect["payload_bytes"], expect["pair_opportunities"]), (104_832, 48))
        self.assertEqual(estimate.elements(expect["shape"]["ota-273prb-4rx"]) * estimate.ELEMENT_BYTES, 104_832)
        self.assertEqual(expect["element"], {"grant": "ota-273prb-4rx", "index": [1, 3, 2, 5], "position": 13_277,
                                             "subcarrier": 41})
        self.assertEqual(expect["o3_unity"], estimate.half(expect["o2_unity"]))
        self.assertEqual(exported["tolerance"], self.config["tolerance"])
        self.assertEqual(exported["study"], self.config["study"])

    def test_every_stage_reads_the_stage_before_it_from_one_directory(self):
        stages = Path("/run/cell_profiles/stages")
        words = {name: driver.stage_command(name, self.config, stages, stages / f"{name}.json")
                 for name, _, _ in driver.STAGES}
        for name, command in words.items():
            self.assertEqual(command[1:6], [str(ROOT / f"tests/integration/{name}.py"), "--config",
                                            str(stages / f"{name}.json"), "--output-dir", str(stages / name)])
        store = str(stages / "grant_fixture")
        self.assertEqual(words["episode_pair"][6:8], ["--grant-store", store])
        self.assertEqual(words["grid_apply"][6:10], ["--s22-run", str(stages), "--grant-store", store])
        self.assertEqual(words["replay_pusch"][6:12], ["--s22-run", str(stages), "--s23-run", str(stages),
                                                       "--grant-store", store])
        self.assertEqual(words["pilot_ls"][6:8], ["--s24-run", str(stages)])
        self.assertEqual(words["native_estimate"][6:8], ["--s31-run", str(stages)])
        self.assertIn(str(ROOT / "build/ocudu-adapter-o3"), words["native_estimate"])
        for name, command in words.items():   # every option is one that the accepted driver takes
            source = (ROOT / f"tests/integration/{name}.py").read_text(encoding="utf-8")
            for word in command:
                if word.startswith("--"):
                    self.assertIn(f'"{word}"', source, f"{name} {word}")
        # A stage that reads a ring is run through the launcher where a record of the cell is larger than the
        # 32,768 bytes that the consumer holds by default.
        largest, given = driver.ring_record_bytes(self.facts["derived"]["ota_100mhz"])
        self.assertEqual((largest, given), (256 + 40 + 3276 + 104_832, 131_072))
        self.assertEqual(driver.ring_record_bytes(self.facts["derived"]["demo_20mhz"]), (256 + 40 + 612 + 19_584, 32_768))
        wide = driver.stage_command("native_estimate", self.config, stages, stages / "native_estimate.json", given)
        self.assertEqual(wide[1:6], [str(ROOT / "tests/integration/cell_stage.py"), "--driver",
                                     str(ROOT / "tests/integration/native_estimate.py"), "--record-bytes", "131072"])
        self.assertEqual(wide[6:], ["--"] + words["native_estimate"][2:])
        self.assertEqual(driver.stage_command("native_estimate", self.config, stages, stages / "native_estimate.json",
                                              32_768), words["native_estimate"])
        self.assertEqual(driver.stage_command("pilot_ls", self.config, stages, stages / "pilot_ls.json", given),
                         words["pilot_ls"])
        tail = (ROOT / "native/obs_ring/tools/obs_tail.cpp").read_text(encoding="utf-8")
        self.assertIn("record_bytes = 32768", tail)
        self.assertIn('arg == "--record-bytes"', tail)
        self.assertIn("Name it with --record-bytes", tail)
        self.assertIn("static_assert(sizeof(staged_host) == 40",
                      (ROOT / "native/ocudu_adapter/transport/obs_publisher.h").read_text(encoding="utf-8"))
        self.assertNotIn("record-bytes", (ROOT / "tests/integration/snapshot_ring.py").read_text(encoding="utf-8"))

    def test_the_launcher_gives_a_native_consumer_its_record_size_and_leaves_the_driver_as_it_is(self):
        launcher = load_script("cell_stage_launcher", ROOT / "tests/integration/cell_stage.py")
        accepted = launcher.load_driver(ROOT / "tests/integration/native_estimate.py")
        before = accepted.consumer_command
        self.assertIs(launcher.widen(accepted, 131_072), before)
        tools = {"obs_tail": Path("/build/obs_tail")}
        native = {"reader": "native", "wait": "spin", "stream": "o3", "archive": Path("/run/consumer-o3")}
        made = accepted.consumer_command(tools, native, "/run/o3.sock", None)
        self.assertEqual(made, before(tools, native, "/run/o3.sock", None) + ["--record-bytes", "131072"])
        self.assertEqual(made[0], "/build/obs_tail")
        python = dict(native, reader="reference")
        self.assertEqual(accepted.consumer_command(tools, python, "/run/o3.sock", None),
                         before(tools, python, "/run/o3.sock", None))
        self.assertEqual(Path(accepted.__file__), ROOT / "tests/integration/native_estimate.py")
        for wrong in (1024, "131072"):
            with self.assertRaisesRegex(launcher.StageError, "from the default of the consumer"):
                launcher.widen(accepted, wrong)
        with self.assertRaisesRegex(launcher.StageError, "starts no consumer of a ring"):
            launcher.widen(launcher.load_driver(ROOT / "tests/integration/grant_fixture.py"), 131_072)
        with self.assertRaisesRegex(launcher.StageError, "is not a file"):
            launcher.load_driver(ROOT / "tests/integration/none.py")
        said = subprocess.run([sys.executable, str(ROOT / "tests/integration/cell_stage.py"), "--driver",
                               str(ROOT / "tests/integration/native_estimate.py"), "--record-bytes", "131072", "--",
                               "--help"], capture_output=True, text=True, check=False, timeout=120)
        self.assertEqual(said.returncode, 0, said.stderr)
        self.assertIn("--s31-run", said.stdout)   # the arguments behind -- reach the driver's own parser
        self.assertTrue((ROOT / "tests/integration/cell_stage.py").read_bytes().isascii())


class TableRow(Setup):
    def test_the_row_is_the_paper_profile_of_sprint_1_2_at_273_blocks(self):
        table = self.config["table2"]
        profile = driver.table_profile(table)
        accepted = verify_pusch_log.PROFILES["paper"]
        self.assertEqual(profile["config"], accepted["config"].replace("51 PRB", "273 PRB"))
        self.assertEqual(profile["iterations"], accepted["iterations"])
        command = driver.table_command(table, "/build/test", "5-9,15-19", "GPU-1")
        runner = (ROOT / "scripts/native_ocudu.py").read_text(encoding="utf-8")
        for word in command:   # the options of the accepted runner, with another block count
            if word.startswith("--") and word != "--kill-after=10s":
                self.assertIn(f'"{word}"', runner, word)
        self.assertEqual(command[command.index("--prb") + 1], "273")
        self.assertEqual(command[2:6], ["10m", "taskset", "-c", "5-9,15-19"])
        self.assertIn("CUDA_VISIBLE_DEVICES=GPU-1", command)
        paper = table["paper"]
        row = self.facts["grants"]["table2"]["grant"]
        self.assertEqual((round(row.tbs_bits / 1000, 1), paper["cpu_mean_us"], paper["gpu_mean_us"], paper["speedup"]),
                         (paper["tbs_kbit"], 980.3, 245.2, 4.0))

    def test_a_transcript_of_the_row_is_graded_by_the_gates_of_sprint_1_2_and_set_beside_the_paper(self):
        table = self.config["table2"]
        before = dict(verify_pusch_log.PROFILES)
        failed, lines, record = driver.grade_table(row_transcript(), table)
        self.assertEqual(verify_pusch_log.PROFILES, before)   # the verifier is as it was
        self.assertFalse(failed, lines)
        self.assertEqual(sorted(record["gates"]), ["cpu_decodes", "cuda_work", "decoded_bytes", "gpu_decodes",
                                                   "native_verdict", "service_times", "workload"])
        self.assertTrue(all(record["gates"].values()))
        self.assertEqual(record["workload"]["tbs_bits"], 295_176)
        made = driver.table_comparison(record, table, 295_176)
        self.assertEqual((made["graded"], made["cpu_mean_us"], made["gpu_mean_us"], made["reported_speedup"],
                          made["gpu_faster_on_this_run"]), (False, 1010.0, 250.0, 4.04, True))
        self.assertAlmostEqual(made["cpu_mean_delta_percent"], 100 * (1010.0 / 980.3 - 1))
        self.assertAlmostEqual(made["gpu_mean_delta_percent"], 100 * (250.0 / 245.2 - 1))
        # The row of the demonstration cell is no row of this cell, and a failed decode closes nothing.
        failed, lines, record = driver.grade_table(TRANSCRIPT.read_text(encoding="utf-8"), table)
        self.assertTrue(failed and not record["gates"]["workload"])
        failed, lines, record = driver.grade_table(row_transcript(cpu_pass=199), table)
        self.assertTrue(failed and not record["gates"]["cpu_decodes"])
        self.assertTrue(any(line.startswith("FAIL  I-02 table2 CPU decodes") for line in lines), lines)
        with self.assertRaisesRegex(driver.DriverError, "warmup"):
            driver.grade_table(row_transcript(), dict(table, warmup=3))


class Readers(unittest.TestCase):
    def records(self):
        def one(backend, executed, service, first=False, blocks=273, rx=4, outcome="decoded", fallback=None):
            return {"backend": backend, "outcome": outcome, "opportunity_id": "fx-unity-slot-grants.0000",
                    "path": {"executed": executed, "fallback": fallback},
                    "timing": {"service_us": service, "first_use": first},
                    "allocation": {"prb_count": blocks, "rx_ports": list(range(rx))}}
        return [one("cpu", "host", 5000.0, first=True), one("cpu", "host", 3000.0), one("cpu", "host", 3200.0),
                one("cuda", "resident", 900.0, first=True), one("cuda", "resident", 400.0),
                one("cuda", "resident", 420.0), one("cuda", "resident", 380.0),
                one("cuda", "host", 3100.0, rx=1, fallback="one receive port has no resident path"),
                one("cpu", "host", 100.0, blocks=2, rx=1), one("cuda", "resident", None, outcome="timeout")]

    def test_the_executed_paths_and_the_service_time_of_the_cell_are_read_from_radio_records(self):
        records = self.records()
        paths, reasons = driver.paths_of(records)
        self.assertEqual(paths, {"cpu": {"host": 4}, "cuda": {"resident": 5, "host": 1}})
        self.assertEqual(reasons, ["one receive port has no resident path"])
        self.assertEqual(driver.text_paths(paths), "cpu: 4 on the host path; cuda: 1 on the host path, 5 on the "
                                                   "resident path")
        times = driver.service_times(records, 273, 4)   # the first decode of a run and other grants are left out
        self.assertEqual((times["cpu"]["count"], times["cpu"]["mean"], times["cpu"]["max"]), (2, 3100.0, 3200.0))
        self.assertEqual((times["cuda"]["count"], times["cuda"]["p50"], times["cuda"]["max"]), (3, 400.0, 420.0))
        self.assertEqual(driver.service_times(records, 51, 4), {})
        with tempfile.TemporaryDirectory() as scratch:
            run = Path(scratch) / "unity" / "run" / "native" / "radio"
            run.mkdir(parents=True)
            (run / "radio.jsonl").write_text("\n".join(json.dumps(record) for record in records) + "\n")
            self.assertEqual(driver.radio_records(Path(scratch)), records)
            self.assertEqual(driver.radio_records(Path(scratch) / "none"), [])
            # The runs that must decode are those the manifest of Sprint 2.4 lists, but for its case bad-input,
            # whose CRC failures are what it must show.
            bad = Path(scratch) / "bad_input" / "noise_only" / "run" / "native" / "radio"
            bad.mkdir(parents=True)
            (bad / "radio.jsonl").write_text(json.dumps(dict(records[1], outcome="crc_fail")) + "\n")
            driver.write_json(Path(scratch) / "manifest.json", {"runs": [
                {"name": "unity/slot-grants", "directory": "unity/run", "status": 0},
                {"name": "bad-input/noise_only", "directory": "bad_input/noise_only/run", "status": 0}]})
            runs = driver.decode_runs(Path(scratch))
            self.assertEqual([(name, len(found)) for name, found in runs], [("unity/slot-grants", len(records))])
            self.assertEqual(len(driver.radio_records(Path(scratch))), len(records) + 1)

    def test_a_stage_closes_only_on_a_grade_that_passed_every_case_with_its_hardware_gate_closed(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            self.assertIn("no readable grade", driver.stage_grade(directory)["problem"])
            grade = {"judgment": "pass", "cases": 8, "cases_passed": 8, "checks": 40, "checks_failed": 0,
                     "hardware_gate": "closed", "reason": "every check of every case passed",
                     "results": [{"case": "unity", "check": "native run", "passed": True, "detail": "ok"}]}
            for change, wanted in (({}, True), ({"hardware_gate": "open"}, False), ({"judgment": "rehearsal"}, False),
                                   ({"cases_passed": 7}, False), ({"checks_failed": 1}, False),
                                   ({"hardware_gate": None}, True), ({"cases": 0, "cases_passed": 0}, False)):
                driver.write_json(directory / "grade.json", dict(grade, **change))
                self.assertEqual(driver.stage_grade(directory)["passed"], wanted, change)
            grade["results"].append({"case": "backends", "check": "executed path", "passed": False,
                                     "detail": "24 decodes did not execute the requested path"})
            driver.write_json(directory / "grade.json", dict(grade, judgment="fail", checks_failed=1))
            made = driver.stage_grade(directory)
            self.assertEqual(made["failed"], ["backends executed path: 24 decodes did not execute the requested path"])
            self.assertFalse(made["passed"])


class Plan(Setup):
    def test_the_plan_resolves_every_input_by_its_hash_and_launches_nothing(self):
        before = sorted(str(path) for path in (ROOT / "configs").rglob("*"))
        made = subprocess.run([sys.executable, str(DRIVER), "--config", str(CONFIG), "--plan"], capture_output=True,
                              text=True, check=False, cwd=ROOT, timeout=300)
        self.assertEqual(made.returncode, 0, made.stdout + made.stderr)
        lines = made.stdout.splitlines()
        self.assertTrue(all(line.startswith(("PLAN  ", "cell_profiles: ")) for line in lines), made.stdout)
        self.assertEqual(sum(line.startswith("PLAN  profile ") for line in lines), 2)
        self.assertEqual(sum(line.startswith("PLAN  grant ") for line in lines), 3)
        self.assertEqual(sum(line.startswith("PLAN  stage ") for line in lines), len(driver.STAGES))
        for name, files in self.facts["files"].items():
            self.assertTrue(any(files["sha256"] in line and name in line for line in lines), name)
        self.assertIn("nothing was launched or written", lines[-1])
        self.assertEqual(before, sorted(str(path) for path in (ROOT / "configs").rglob("*")))
        refused = subprocess.run([sys.executable, str(DRIVER), "--config", str(CONFIG)], capture_output=True, text=True,
                                 check=False, cwd=ROOT, timeout=300)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("name a new directory with --output-dir, or ask for --plan", refused.stderr)
        again = subprocess.run([sys.executable, str(DRIVER), "--config", str(CONFIG), "--output-dir", str(ROOT / "docs")],
                               capture_output=True, text=True, check=False, cwd=ROOT, timeout=300)
        self.assertEqual(again.returncode, 2)
        self.assertIn("already exists. Evidence is never overwritten.", again.stderr)

    def test_the_gate_file_of_i02_names_files_of_this_tree_and_holds_the_host(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["schema"], gate["index"], gate["selector"], gate["tickets"], gate["accepts"]),
                         ("ws-gate/v1", "I-02", "cell_profiles", ["S6.14"], "BUILD ACCEPTED"))
        self.assertEqual(gate["unit"], ["tests/unit/test_cell_profiles.py", "tests/unit/test_cell_profiles_driver.py"])
        for path in gate["unit"] + [gate["driver"]["script"], gate["driver"]["config"]]:
            self.assertTrue((ROOT / path).is_file(), path)
        # The stages launch on the GPU, so the gate takes the host. The patch adds no native file, builds nothing
        # and changes no shared tool: the guard neither checks the builds nor deploys.
        self.assertEqual((gate["driver"]["holds_host"], gate["build"], gate["built"], gate["deployed"],
                          gate["documents"]), (True, [], False, False, True))
        said = subprocess.run(["make", "-n", "-C", str(ROOT), "accept-i02", "check-i02"], capture_output=True,
                              text=True, check=False, timeout=60)
        self.assertEqual(said.returncode, 0, said.stderr)
        self.assertIn("bash scripts/ws_gate.sh --step i02", said.stdout)
        self.assertIn("bash scripts/ws_gate.sh --step i02 --check", said.stdout)
        suites = json.loads((ROOT / "tests/suites.json").read_text(encoding="ascii"))["demonstration"]
        for path in gate["unit"]:   # the modules of this step are of the twin suite
            self.assertNotIn(path, suites)


class Tolerances(Setup):
    def test_the_tolerances_of_the_cell_are_those_the_study_at_273_blocks_supports(self):
        tolerance, study = self.config["tolerance"], self.config["study"]
        self.assertEqual((study["blocks"], study["tool"]), (273, "python scripts/estimate_study.py --blocks 273 --seeds 12"))
        found = study["found"]
        fraction = tolerance["noisy"]["smoothing_fraction"]
        self.assertEqual((tolerance["noisy"], tolerance["varying"]), (tolerance["varying"], tolerance["noisy"]))
        # Every in-place order that the study modelled lies inside the declared bound, with a margin.
        self.assertLess(found["max_nmse_over_declared_bound"], 0.5)
        self.assertLess(found["max_fraction_of_smoothing_effect"], fraction)
        self.assertLess(found["max_nmse_where_the_floor_decides"], tolerance["noisy"]["nmse"])
        self.assertLess(fraction, 1.0)
        self.assertLessEqual(found["no_fused_multiply_add_max_fp16_ulps"], tolerance["race_free_ulps"])
        self.assertEqual((found["flat_max_fp16_ulps"], tolerance["flat"]["abs_ulps"]), (0.0, 1.0))
        # An estimate that was never smoothed is far outside the bound: the bound still tells the two apart.
        self.assertGreater(found["min_unsmoothed_nmse_at_30_db"], 10 * found["max_nmse_at_30_db"])
        accepted = json.loads((ROOT / "configs/integration/native_estimate.json").read_text(encoding="ascii"))
        self.assertEqual(tolerance, accepted["tolerance"])

    def test_the_study_runs_at_the_block_count_of_the_cell(self):
        made = estimate_study.study(273, 1, paths=(2, 6), spreads_ns=(50, 800), noise_db=(None, 30))
        self.assertEqual((made["schema"], made["blocks"], made["cases"], made["orders_per_case"]),
                         ("estimate-study/v1", 273, 8, 6))
        found = made["found"]
        self.assertLess(found["max_nmse_over_declared_bound"], 1.0)
        self.assertLessEqual(found["no_fused_multiply_add_max_fp16_ulps"], 1.0)
        self.assertEqual((found["flat_max_fp16_ulps"], found["flat_value"]), (0.0, estimate.half(estimate_study.UNITY)))
        self.assertGreater(found["min_unsmoothed_nmse_at_30_db"], found["max_nmse_at_30_db"])
        row, _ = estimate_study.channel(273, 3, 100, None, 0)
        self.assertEqual(len(row), 6 * 273)
        self.assertEqual(row, estimate_study.channel(273, 3, 100, None, 0)[0])   # a channel is its seed


if __name__ == "__main__":
    unittest.main()
