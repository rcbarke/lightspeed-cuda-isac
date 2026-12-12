"""Unit cases of the timed runner on both workloads (tests/integration/framework_timed.py) and of the engine of
a grant in the layout of the module of the pin (adapters/aerial_framework/tap.py).

Nothing is launched: the container of the Framework, its engines and the runner are stood in for by what
they leave behind, written as the runner writes it. What a stand-in cannot show is said by the driver's own
run on the host: that the lowered engine returns the declared layout, and that the C++ pipeline decodes it.

The index arithmetic of the derate matcher of cuPHY is written again here from its source at the revision
that the pin builds, aerial-cuda-accelerated-ran 25.3.0: cuPHY/src/cuphy/cuphy.h, QAM_STRIDE 8, and
cuPHY/src/cuphy/rate_matching/rate_matching.cu, compute_llr_index for one layer. ASCII only.
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the soft bits of a grant and their padding to the layout of the module are formed with NumPy"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters" / "aerial_framework"))

from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli  # noqa: E402
from ocudu_cuda_isac.evaluation import framework_pusch as records  # noqa: E402
import tap  # noqa: E402

CONFIG = ROOT / "configs/integration/framework_timed.json"
PIN = ROOT / "ext/aerial-framework"
QAM_STRIDE = 8    # cuPHY/src/cuphy/cuphy.h at 25.3.0
LAYOUT = {"data_symbols": 13, "layers": 1, "qam_bits": 8, "source": tap.MODULE_HEADER,
          "constants": {"OFDM_SYMBOLS_NORMAL_CYCLIC_PREFIX": 14, "MAX_DMRS_OFDM_SYMBOLS": 1, "MAX_UL_LAYERS": 1,
                        "MAX_QAM_BITS": 8}}
SLOTS = [7, 8, 9, 17, 18, 19]


def load_driver():
    spec = importlib.util.spec_from_file_location("framework_timed_unit", ROOT / "tests/integration/framework_timed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load_driver()


def kernel_reads(buffer, qm, elements):
    """The soft bits that the derate matcher of cuPHY reads of a buffer, in its order, for one layer.

    rate_matching.cu: llr_idx = adjustedCodeBlockQAMStartIndex + k + j * QAM_STRIDE, with
    adjustedCodeBlockQAMStartIndex = (codeBlockQAMStartIndex / Qm) * QAM_STRIDE, j the resource
    element in the code block and k the bit in its symbol. Over a transport block that is the
    element e and the bit k at e * QAM_STRIDE + k.
    """
    flat = buffer.reshape(-1)
    return [flat[element * QAM_STRIDE + bit] for element in range(elements) for bit in range(qm)]


class ModuleLayout(unittest.TestCase):
    """The engine of a grant returns what the module of the pin declares, and the kernel reads the soft bits of
    the receiver out of it."""

    @unittest.skipIf(np is None, NEEDS)
    def test_the_soft_bits_of_the_grant_of_the_study_are_read_by_the_kernel_where_the_receiver_put_them(self):
        symbols, subcarriers, qm = 12, 3276, 4    # the grant of the study: 2 DM-RS symbols, 16QAM, 273 blocks
        llr = np.arange(1, symbols * subcarriers * qm + 1, dtype=np.float32).reshape(symbols, subcarriers, 1, qm)
        padded = np.pad(llr, tap.module_padding(llr.shape, LAYOUT))
        self.assertEqual(padded.shape, (13, 3276, 1, 8))
        elements = symbols * subcarriers    # the rate matching length of the grant, 157,248 bits, over Qm
        read = kernel_reads(padded, qm, elements)
        self.assertEqual(read, list(llr.reshape(-1)))
        # What the first run on the Spark handed the kernel: the shape of the grant, read at a stride of 8.
        compact = np.zeros(13 * subcarriers * 8, dtype=np.float32)
        compact[:llr.size] = llr.reshape(-1)
        self.assertNotEqual(kernel_reads(compact, qm, elements)[:16], list(llr.reshape(-1))[:16])
        # Out of the layout the soft bits of the grant are those of the receiver, and nothing added is other than zero.
        kept, added = tap.module_soft_bits(padded, (symbols, subcarriers, 1, qm))
        self.assertTrue(np.array_equal(kept, llr))
        self.assertEqual(added, 0)
        padded[12, 5, 0, 7] = 1.0
        self.assertEqual(tap.module_soft_bits(padded, (symbols, subcarriers, 1, qm))[1], 1)

    def test_the_vector_of_the_pin_already_has_the_declared_layout_and_a_grant_beyond_it_is_refused(self):
        self.assertEqual(tap.module_padding((13, 3276, 1, 8), LAYOUT), ((0, 0), (0, 0), (0, 0), (0, 0)))
        self.assertEqual(tap.module_padding((12, 3276, 1, 4), LAYOUT), ((0, 1), (0, 0), (0, 0), (0, 4)))
        for shape in ((14, 3276, 1, 4), (12, 3276, 2, 4), (12, 3276, 1, 10)):
            with self.assertRaises(tap.TapError):
                tap.module_padding(shape, LAYOUT)

    def test_the_layout_is_read_from_the_header_of_the_tree_and_a_missing_constant_is_refused_by_name(self):
        with tempfile.TemporaryDirectory() as work:
            header = Path(work) / tap.MODULE_HEADER
            header.parent.mkdir(parents=True)
            header.write_text("inline constexpr std::uint32_t OFDM_SYMBOLS_NORMAL_CYCLIC_PREFIX =\n        14; //!< symbols\n"
                              "inline constexpr std::uint32_t MAX_DMRS_OFDM_SYMBOLS = 2;\n"
                              "inline constexpr std::uint32_t MAX_UL_LAYERS = 1;\n"
                              "inline constexpr std::uint32_t MAX_QAM_BITS = 8; //!< bits\n")
            found = tap.module_layout(work)
            self.assertEqual((found["data_symbols"], found["layers"], found["qam_bits"]), (12, 1, 8))
            header.write_text("inline constexpr std::uint32_t MAX_QAM_BITS = 8;\n")
            with self.assertRaisesRegex(tap.TapError, "OFDM_SYMBOLS_NORMAL_CYCLIC_PREFIX"):
                tap.module_layout(work)
            with self.assertRaisesRegex(tap.TapError, "not readable"):
                tap.module_layout(Path(work) / "absent")

    def test_the_header_of_the_pin_declares_what_the_study_record_mirrors(self):
        if not (PIN / tap.MODULE_HEADER).is_file():
            self.skipTest("the checkout of the pinned Aerial Framework holds no source on this host")
        found = tap.module_layout(PIN)
        self.assertEqual({key: found[key] for key in ("data_symbols", "qam_bits")},
                         {key: stimuli.RUNTIME_SOFT_BITS[key] for key in ("data_symbols", "qam_bits")})

    def test_an_engine_whose_tensor_of_soft_bits_is_not_the_declared_one_is_not_handed_to_the_pipeline(self):
        good = [{"name": "arg0", "mode": "input", "shape": [4, 14, 3276, 2], "dtype": "half"},
                {"name": "result0", "mode": "output", "shape": [1], "dtype": "float"},
                {"name": "result1", "mode": "output", "shape": [1], "dtype": "float"},
                {"name": "result2", "mode": "output", "shape": [13, 3276, 1, 8], "dtype": "half"}]
        self.assertIsNone(tap.module_refusal(good, 273, LAYOUT))
        compact = [dict(item) for item in good]
        compact[3]["shape"] = [12, 3276, 1, 4]
        self.assertIn("[12, 3276, 1, 4] half, and the module of the pin declares its soft bits as [13, 3276, 1, 8]",
                      tap.module_refusal(compact, 273, LAYOUT))
        renamed = [dict(item) for item in good]
        renamed[1]["name"], renamed[3]["name"] = "result2", "result0"
        self.assertIn("the output result2 of the engine is [1] float", tap.module_refusal(renamed, 273, LAYOUT))
        self.assertIn("holds no output result2", tap.module_refusal(good[:3], 273, LAYOUT))


def engine(kind="module", slot=7, proof=True, added=0, returned=(13, 3276, 1, 8)):
    made = {"schema": records.ENGINE_SCHEMA, "name": f"{kind}-free_energy_filter-s{slot:02d}-l5", "kind": kind,
            "slot": slot, "builder_level": 5, "channel_filter": "free_energy_filter", "files": {"engine.bin": "ab" * 32},
            "gpu": {"name": "NVIDIA GB10"}, "directory": f"engines/ota_100mhz/{kind}-s{slot:02d}",
            "tensorrt_engine": "tensorrt_cluster_engine_data.trtengine"}
    if kind == "module":
        made["soft_bit_layout"] = {
            "declared": {"data_symbols": 13, "layers": 1, "qam_bits": 8}, "constants": LAYOUT["constants"],
            "source": tap.MODULE_HEADER, "of_grant": {"data_symbols": 12, "subcarriers": 3276, "layers": 1, "qam_bits": 4},
            "returned": list(returned), "values_added_that_are_not_zero": added,
            "reference_decode": {"payload_equal": proof, "crc_ok": proof}}
        made["bindings"] = [{"name": "result2", "shape": list(returned)}]
    return made


def row(workload="grant", engines=None):
    return {"workload": workload, "mode": "stream", "labels": ["tv_direct", "call_timed"],
            "fronthaul": {"layout": "tv_direct"}, "engines": engines or [engine()]}


class TimedRowOfAGrant(unittest.TestCase):
    def test_a_module_engine_with_its_proof_stands_in_a_row_of_the_grant_and_in_no_row_of_the_vector(self):
        self.assertIsNone(records.timed_row_refusal(row()))
        self.assertIsNone(records.timed_row_refusal(row(engines=[engine("receiver")])))
        self.assertIn("pusch_inner_rx, unchanged", records.timed_row_refusal(row("vector")))
        self.assertIn("pusch_inner_rx, unchanged", records.timed_row_refusal(row(engines=[engine("tap")])))

    def test_a_module_engine_without_its_proof_is_refused(self):
        self.assertIn("did not decode", records.timed_row_refusal(row(engines=[engine(proof=False)])))
        self.assertIn("is not zero", records.timed_row_refusal(row(engines=[engine(added=3)])))
        self.assertIn("[12, 3276, 1, 4]", records.timed_row_refusal(row(engines=[engine(returned=(12, 3276, 1, 4))])))
        bare = engine()
        del bare["soft_bit_layout"]
        self.assertIn("names the layout", records.timed_row_refusal(row(engines=[bare])))


class Tool:
    """What the timed case takes of scripts/framework_replay.py, with the runner stood in for by its files."""

    class JobError(RuntimeError):
        pass

    def __init__(self, scratch, fail=(), late=None, pin_tests=0):
        self.scratch, self.fail, self.late, self.pin_tests = scratch, set(fail), late or {}, pin_tests
        self.lowered, self.launched = [], []

    def own_tests(self, plan, timed, say, untimed):
        return {"pusch_tests": {"status": self.pin_tests, "log": "own.log", "states": "ctest ran pusch_tests Passed"}}

    def lower_vector(self, plan, log):
        return "lowered"

    def replay_tool(self, plan, command, arguments, log, timeout, mounts):
        words = [str(word) for word in arguments]
        self.lowered.append((command, words[words.index("--kind") + 1], int(words[words.index("--slot") + 1]),
                             "--tree" in words))

    def engines_of(self, plan, cell):
        if cell == "vector":
            return [dict(engine("receiver", 0), name="receiver-free_energy_filter-tvnr_7204_cuphymax-l5")]
        return [engine("module", slot) for command, kind, slot, _ in self.lowered]

    def timed(self, plan, workload, mode, schedule, output, log, engine=None, grant=None, extra=()):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        label = output.name
        self.launched.append((label, workload, mode, len(schedule), sorted({item["slot"] for item in schedule})))
        if label in self.fail and self.fail_how == "status":
            return 1, "ws_pusch_runner: the stream did not synchronize after a call"
        failed = label in self.fail
        lines = []
        for item in schedule:
            lateness = self.late.get((label, item["index"]), 40)
            start = 1000000 + item["release_ns"] + lateness
            lines.append({"schema": records.CALL_SCHEMA, "index": item["index"], "slot": item["slot"], "grid": item["grid"],
                          "t_release_ns": 1000000 + item["release_ns"], "t_start_ns": start,
                          "t_complete_ns": start + 300000 + 1000 * item["index"], "lateness_ns": lateness,
                          "service_ns": 300000 + 1000 * item["index"], "crc_ok": not failed, "sample": not failed})
        (output / "calls.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        (output / "timed.json").write_text(json.dumps({
            "schema": "framework-timed/v1", "workload": workload, "mode": mode, "calls": len(lines),
            "crc_failed": len(lines) if failed else 0, "late": len(lines), "first_payload_equal": not failed,
            "last_payload_equal": not failed}))
        return 0, "ws_pusch_runner: done"

    fail_how = "crc"

    @staticmethod
    def read_json(path):
        return json.loads(Path(path).read_text())

    @staticmethod
    def write_json(path, value):
        Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

    @staticmethod
    def shown(path):
        return str(path)

    @staticmethod
    def printable(text, limit=600):
        return str(text)[:limit]


class Grader:
    def __init__(self):
        self.results, self.notes = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": str(detail)})
        return bool(passed)

    def note(self, case, detail):
        self.notes.append(str(detail))

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"]]


class TimedCase(unittest.TestCase):
    """The timed case from its first check to its record, with the container stood in for."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.study = json.loads((ROOT / "experiments/infocom_ws/framework/framework.json").read_text())
        config = driver.load_config(CONFIG)
        driver.SETTINGS.clear()
        driver.SETTINGS.update(late_ns=config["late_ns"], grant=config["grant"])

    def drive(self, tool, blocks=("ab" * 32,) * 6, built=True):
        out = self.scratch / f"run-{len(list(self.scratch.iterdir()))}" / "framework_pusch"
        (out / "logs").mkdir(parents=True)
        grants = {f"g{slot}": {"tb_sha256": block, "tb_file": f"source/g{slot}/tb.bin", "record_sha256": "cd" * 32,
                               "receiver": {"runtime": {"tb_size_bits": 52224, "mod_order": 4},
                                            "inner": {"n_prb": 273}}} for slot, block in zip(SLOTS, blocks)}
        record = {"stimulus_id": "unity-floor-ota-100mhz", "sha256": "ef" * 32, "grants": grants,
                  "opportunities": [{"slot": slot, "grant_id": f"g{slot}", "file": f"grids/{slot}.bin"} for slot in SLOTS]}
        part = {"status": 0 if built else 1, "last": "ninja: build stopped", "log": "build.log"}
        setup = {"study": self.study, "plan": {"engines": self.scratch / "engines", "study": self.study}, "out": out,
                 "unity_dir": self.scratch / "unity", "build": {"parts": {"build-timed": {"status": 0}, "build-runner": part}}}
        grader, base = Grader(), types.SimpleNamespace(tool=tool)
        with mock.patch.object(stimuli, "open_stimulus", lambda path: types.SimpleNamespace(record=record)), \
                mock.patch.object(stimuli, "runtime_open", lambda receiver: ["12 of 4 against 13 of 8"]):
            passed = driver.make_run_timed(base)(setup, grader)
        record_file = out / driver.RECORD_FILE
        return passed, grader, setup["timed"], json.loads(record_file.read_text()) if record_file.is_file() else None, out

    def test_both_workloads_decode_and_every_row_reads_lateness_against_the_declared_threshold(self):
        tool = Tool(self.scratch, late={("vector-graph", 0): 249000, ("vector-graph", 1): 42000})
        passed, grader, made, record, out = self.drive(tool)
        self.assertTrue(passed, [item for item in grader.results if not item["passed"]])
        self.assertEqual([item["check"] for item in grader.results],
                         ["tests of the pin", "vector stream", "vector graph", "grant slot 7", "grant stream", "grant graph"])
        # One engine of the kind module is lowered and proven on its slot index before the other five are lowered.
        self.assertEqual(tool.lowered, [("lower", "module", slot, True) for slot in SLOTS])
        self.assertEqual([item[0] for item in tool.launched],
                         ["vector-stream", "vector-graph", "grant-proof-s07", "grant-stream", "grant-graph"])
        self.assertEqual(tool.launched[2][3:], (20, [7]))
        self.assertEqual(tool.launched[3][3:], (20, SLOTS))
        # The four files of the workload grant: one engine and one grid for each slot index, in their order.
        engines = (out / "timed" / "grant-stream" / "engines.txt").read_text().split()
        self.assertEqual(engines[0::2], [str(slot) for slot in SLOTS])
        self.assertTrue(all(path.endswith("tensorrt_cluster_engine_data.trtengine") for path in engines[1::2]))
        grids = (out / "timed" / "grant-stream" / "grids.txt").read_text().split()
        self.assertEqual((grids[0::2], grids[1].endswith("grids/7.bin"), grids[-1].endswith("grids/19.bin")),
                         ([str(index) for index in range(6)], True, True))
        schedule = (out / "timed" / "grant-stream" / "schedule.txt").read_text().splitlines() \
            if (out / "timed" / "grant-stream" / "schedule.txt").is_file() else None
        self.assertIsNone(schedule)    # the schedule is written by the tool of the host, which is stood in for
        self.assertIn("n_prb 273\n", (out / "timed" / "grant-stream" / "parameters.txt").read_text())
        # The rows: two of each workload, each a timed row with its engines, read against 10 us.
        self.assertEqual([(item["workload"], item["mode"], len(item["engines"])) for item in record["rows"]],
                         [("vector", "stream", 1), ("vector", "graph", 1), ("grant", "stream", 6), ("grant", "graph", 6)])
        self.assertTrue(all(records.timed_row_refusal(item) is None for item in record["rows"]))
        calls = {f"{item['workload']}-{item['mode']}": item["calls"] for item in record["rows"]}
        self.assertEqual((calls["vector-stream"]["late"], calls["vector-stream"]["late_beyond_threshold"],
                          calls["vector-graph"]["late_beyond_threshold"], calls["vector-graph"]["first_late_call"],
                          calls["vector-graph"]["late_threshold_ns"]), (20, 0, 2, 0, 10000))
        said = {item["check"]: item["detail"] for item in grader.results}
        self.assertIn("0 of 20 calls started more than 10 us behind their release, the largest lateness 40 ns (20 "
                      "started after their release by any time, the count of the runner)", said["vector stream"])
        self.assertIn("2 of 20 calls started more than 10 us behind their release, the largest lateness 249000 ns, the "
                      "first of them the call 0", said["vector graph"])
        self.assertIn("workload (b) in the mode stream, 1 run(s), on the slot indices [7, 8, 9, 17, 18, 19], one "
                      "pipeline object for each with the engine of its slot", said["grant stream"])
        self.assertIn("0 with a failed CRC; the payload of the first and of the last call equal the bytes of the "
                      "transport block of the grant", said["grant stream"])
        self.assertEqual((record["schema"], record["late_threshold_ns"], record["grant"]["passed"],
                          record["grant"]["one_transport_block"], record["grant"]["proof"]["decoded"]),
                         (driver.RECORD_SCHEMA, 10000, True, True, True))
        self.assertTrue(any("the engine returns [13, 3276, 1, 8], the 13 of 8 that ran/runtime/common/ran_common.hpp of "
                            "the pin declares" in note for note in grader.notes))

    def test_a_grant_that_does_not_decode_on_its_first_slot_index_fails_and_lowers_no_other_engine(self):
        tool = Tool(self.scratch, fail={"grant-proof-s07"})
        passed, grader, made, record, out = self.drive(tool)
        self.assertFalse(passed)
        self.assertEqual([(item["check"], item["passed"]) for item in grader.results][-1], ("grant slot 7", False))
        self.assertIn("20 with a failed CRC; the payload of the first and of the last call DIFFER from the bytes of the "
                      "transport block of the grant", grader.results[-1]["detail"])
        self.assertIn("The engines of the other slot indices are not lowered", grader.results[-1]["detail"])
        self.assertEqual(len(tool.lowered), 1)
        self.assertEqual((record["grant"]["passed"], record["grant"]["proof"]["decoded"], len(record["rows"])),
                         (False, False, 2))
        # A runner that ends with a status is said with its last line.
        tool = Tool(self.scratch, fail={"grant-graph"})
        tool.fail_how = "status"
        passed, grader, made, record, out = self.drive(tool)
        self.assertFalse(passed)
        self.assertEqual([(item["check"], item["passed"]) for item in grader.results][-2:],
                         [("grant stream", True), ("grant graph", False)])
        self.assertIn("the stream did not synchronize", grader.results[-1]["detail"])

    def test_slot_indices_with_their_own_transport_blocks_are_runs_of_their_own(self):
        tool = Tool(self.scratch)
        passed, grader, made, record, out = self.drive(tool, blocks=tuple(f"{index:02x}" * 32 for index in range(6)))
        self.assertTrue(passed, [item for item in grader.results if not item["passed"]])
        self.assertEqual(len([item for item in tool.launched if item[1] == "grant"]), 1 + 12)
        self.assertEqual([item["slots"] for item in record["rows"] if item["workload"] == "grant"][:6], [[slot] for slot in SLOTS])
        self.assertFalse(record["grant"]["one_transport_block"])
        self.assertIn("6 run(s), one for each slot index", grader.results[-1]["detail"])

    def test_a_host_without_the_runner_and_a_pin_whose_tests_fail_stop_the_case_before_a_launch(self):
        tool = Tool(self.scratch)
        passed, grader, made, record, out = self.drive(tool, built=False)
        self.assertEqual((passed, grader.results[0]["check"], tool.launched), (False, "runner", []))
        self.assertIn("make framework-env", grader.results[0]["detail"])
        tool = Tool(self.scratch, pin_tests=8)
        passed, grader, made, record, out = self.drive(tool)
        self.assertEqual((passed, grader.results[0]["check"], tool.launched), (False, "tests of the pin", []))


class Configuration(unittest.TestCase):
    def test_the_configuration_names_the_accepted_driver_its_mode_and_the_declared_threshold(self):
        config = driver.load_config(CONFIG)
        self.assertEqual((config["accepted_driver"], config["late_ns"], config["grant"]),
                         ("tests/integration/framework_pusch.py", 10000,
                          {"kind": "module", "modes": ["stream", "graph"], "proof_mode": "stream"}))
        base = driver.load_accepted()
        accepted = base.load_config(ROOT / config["accepted_config"])
        self.assertEqual((accepted["mode"], accepted["timed"]), ("timed", True))
        for change in ({"late_ns": -1}, {"late_ns": 1.5}, {"grant": {"kind": "tap", "modes": ["stream"], "proof_mode": "stream"}},
                       {"grant": {"kind": "module", "modes": [], "proof_mode": "stream"}}, {"accepted_driver": "x.py"},
                       {"extra": 1}):
            with tempfile.TemporaryDirectory() as work:
                path = Path(work) / "config.json"
                path.write_text(json.dumps(dict(config, **change)))
                with self.assertRaises(driver.ConfigError):
                    driver.load_config(path)

    def test_the_accepted_driver_is_loaded_as_it_is_and_only_its_timed_case_is_replaced(self):
        base = driver.load_accepted()
        before = {name: getattr(base, name) for name in ("run_environment", "run_unity", "main", "Grader", "load_config")}
        accepted = base.run_timed
        base.run_timed = driver.make_run_timed(base)
        self.assertIsNot(base.run_timed, accepted)
        self.assertTrue(all(getattr(base, name) is value for name, value in before.items()))
        text = (ROOT / "tests/integration/framework_timed.py").read_text()
        self.assertTrue(text.isascii())
        self.assertIn("make framework-timed", (ROOT / "Makefile").read_text())
        self.assertIn("tests/integration/framework_timed.py --config configs/integration/framework_timed.json",
                      (ROOT / "Makefile").read_text())

    def test_the_plan_resolves_and_launches_nothing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                status = driver.main(["--config", str(CONFIG), "--plan"])
            except SystemExit as error:
                status = error.code
        self.assertEqual(status, 0, out.getvalue())
        self.assertIn("workload (b) with engines of the kind module in the modes stream, graph, and a call late beyond "
                      "10000 ns", out.getvalue())


if __name__ == "__main__":
    unittest.main()
