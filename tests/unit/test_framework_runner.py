#!/usr/bin/env python3
"""Implementation index I-10 unit gate, the timed runner (selector framework_pusch):
python tests/unit/test_framework_runner.py -v

The paced loop of the runner is host-free C++, in adapters/aerial_framework/runner/ws_schedule.hpp, and
its vectors are compiled and run here with the compiler of the host, with every warning an error:

  * a schedule of 20 releases gives 20 lines in the order of release;
  * a call that starts after its release is recorded with its lateness and never dropped;
  * a call whose CRC fails is counted and excluded from the samples;
  * a grant that a constant of the runtime does not hold, two layers or five antennas, is refused before a
    launch with the constant and both values.

The rules of a timed row are those of ocudu_cuda_isac.evaluation.framework_pusch, held here on records:
an engine without a builder level or below level 5, the label timing_valid, and a fronthaul layout other
than tv_direct are each refused, and the lines of a run reduce to counts with their denominators.

No GPU, no container and nothing of the Framework: the runner itself is built in the copy of the pinned tree.
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli  # noqa: E402
from ocudu_cuda_isac.evaluation import framework_pusch as records  # noqa: E402

RUNNER = ROOT / "adapters/aerial_framework/runner"
HASH = "ab" * 32


def engine(level=5, kind="receiver", channel_filter="free_energy_filter"):
    made = {"schema": records.ENGINE_SCHEMA, "name": "engine", "files": {"engine.bin": HASH}, "gpu": {"name": "a GPU"},
            "kind": kind, "channel_filter": channel_filter}
    if level is not None:
        made["builder_level"] = level
    return made


def row(**changes):
    made = {"workload": "vector", "mode": "stream", "labels": ["tv_direct", "call_timed"],
            "fronthaul": {"layout": "tv_direct"}, "engines": [engine()]}
    made.update(changes)
    return made


def call(index, start=0, crc=True):
    release = 1000 * index
    return {"schema": records.CALL_SCHEMA, "index": index, "slot": 7, "grid": 0, "t_release_ns": release,
            "t_start_ns": release + start, "t_complete_ns": release + start + 400, "lateness_ns": start,
            "service_ns": 400, "crc_ok": crc, "sample": crc}


class PacedLoop(unittest.TestCase):
    def test_vectors_of_the_paced_loop(self):
        compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        self.assertIsNotNone(compiler, "the unit gate of the step compiles the host-free vectors of the runner")
        with tempfile.TemporaryDirectory() as work:
            binary = Path(work) / "ws_schedule_test"
            built = subprocess.run([compiler, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                                    "-I", str(RUNNER), str(RUNNER / "ws_schedule_test.cpp"), "-o", str(binary)],
                                   capture_output=True, text=True, check=False, timeout=600)
            self.assertEqual(built.returncode, 0, built.stderr[-3000:])
            ran = subprocess.run([str(binary)], capture_output=True, text=True, check=False, timeout=120)
        self.assertEqual(ran.returncode, 0, ran.stdout[-3000:] + ran.stderr[-3000:])
        lines = [line for line in ran.stdout.splitlines() if line.startswith("ok")]
        self.assertEqual(len(lines), 12, ran.stdout)
        for words in ("20 releases", "late", "CRC", "two layers", "five antennas"):
            self.assertTrue(any(words in line for line in lines), f"no vector names {words}: {ran.stdout}")

    def test_sources_of_the_runner_are_ascii(self):
        for path in sorted(RUNNER.iterdir()):
            path.read_text(encoding="ascii")


class TimedRows(unittest.TestCase):
    def test_a_timed_row_is_accepted(self):
        self.assertIsNone(records.timed_row_refusal(row()))

    def test_an_engine_without_a_builder_level_is_refused(self):
        self.assertIn("names none", records.timed_row_refusal(row(engines=[engine(level=None)])))

    def test_an_engine_below_level_five_is_refused(self):
        refusal = records.timed_row_refusal(row(engines=[engine(level=0)]))
        self.assertIn("builder level 0", refusal)
        self.assertIn("level 5", refusal)

    def test_the_tap_is_no_timed_engine(self):
        self.assertIn("pusch_inner_rx", records.timed_row_refusal(row(engines=[engine(kind="tap")])))

    def test_timing_valid_is_refused(self):
        refusal = records.timed_row_refusal(row(labels=["tv_direct", "call_timed", "timing_valid"]))
        self.assertIn("timing_valid", refusal)

    def test_another_fronthaul_layout_is_refused(self):
        refusal = records.timed_row_refusal(row(fronthaul={"layout": "ru_emulator"}))
        self.assertIn("tv_direct", refusal)
        self.assertIn("ru_emulator", refusal)

    def test_a_row_without_call_timed_is_refused(self):
        self.assertIn("call_timed", records.timed_row_refusal(row(labels=["tv_direct"])))


class Calls(unittest.TestCase):
    def write(self, lines):
        work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, work)
        path = Path(work) / "calls.jsonl"
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="ascii")
        return path

    def test_twenty_releases_give_twenty_calls_in_order(self):
        found = records.read_calls(self.write([call(index) for index in range(20)]), 20)
        self.assertEqual((found["calls"], found["samples"], found["crc_failed"], found["late"]), (20, 20, 0, 0))

    def test_a_late_call_is_a_sample_with_its_lateness(self):
        found = records.read_calls(self.write([call(0), call(1, start=700), call(2)]), 3)
        self.assertEqual((found["calls"], found["samples"], found["late"], found["largest_lateness_ns"]), (3, 3, 1, 700))

    def test_a_call_is_late_beyond_a_declared_threshold_and_a_start_behind_a_wake_is_not(self):
        # The run of the timed runner on the Spark: every call starts 21 to 61 ns behind its release, which is the
        # wake of a thread that waited, and the count of the runner calls all twenty late.
        waited = [call(index, start=21 + 2 * index) for index in range(20)]
        runner = records.read_calls(self.write(waited), 20)
        self.assertEqual((runner["late"], runner["largest_lateness_ns"]), (20, 59))
        self.assertNotIn("late_beyond_threshold", runner)    # without a threshold: the reduction that I-10 accepted
        found = records.read_calls(self.write(waited), 20, late_ns=1000)
        self.assertEqual((found["late"], found["late_threshold_ns"], found["late_beyond_threshold"],
                          found["first_late_call"]), (20, 1000, 0, None))
        self.assertEqual(found["lateness_ns"], {"p50": 39, "p99": 57, "max": 59})
        self.assertEqual({key: found[key] for key in runner}, runner)
        # A call that was held back by the call before it, by 17.9 us, is late under the same threshold.
        held = waited[:7] + [call(7, start=17900)] + waited[8:]
        found = records.read_calls(self.write(held), 20, late_ns=1000)
        self.assertEqual((found["late"], found["late_beyond_threshold"], found["first_late_call"], found["samples"]),
                         (20, 1, 7, 20))
        self.assertEqual(records.read_calls(self.write(held), 20, late_ns=0)["late_beyond_threshold"], 20)
        for wrong in (-1, 1.5, "1000", True):
            with self.assertRaises(records.FrameworkRecordError):
                records.read_calls(self.write(waited), 20, late_ns=wrong)

    def test_a_failed_crc_is_counted_and_excluded(self):
        found = records.read_calls(self.write([call(0), call(1, crc=False), call(2)]), 3)
        self.assertEqual((found["calls"], found["samples"], found["crc_failed"]), (3, 2, 1))

    def test_a_dropped_call_is_refused(self):
        with self.assertRaises(records.FrameworkRecordError):
            records.read_calls(self.write([call(0), call(2)]), 3)
        with self.assertRaises(records.FrameworkRecordError):
            records.read_calls(self.write([call(0), call(1)]), 3)

    def test_the_offered_schedule_follows_the_uplink_slots(self):
        offered = records.offered([7, 8, 9, 17, 18, 19], 20, 500000, 20)
        self.assertEqual(len(offered), 20)
        self.assertEqual([item["slot"] for item in offered[:7]], [7, 8, 9, 17, 18, 19, 7])
        self.assertEqual(offered[6]["release_ns"], 13500000)
        for slots in ([7, 8, 27], [9, 8], []):
            with self.assertRaises(records.FrameworkRecordError):
                records.offered(slots, 20, 500000, 4)
        self.assertEqual([item["release_ns"] for item in offered[:4]], [3500000, 4000000, 4500000, 8500000])
        text = records.schedule_text(offered).splitlines()
        self.assertEqual(text[0], records.SCHEDULE_SCHEMA)
        self.assertEqual(text[1], "0 3500000 7 0")
        self.assertEqual(len(text), 21)


class RuntimeConstants(unittest.TestCase):
    PARAMETERS = {"inner": {"n_prb": 273, "n_ue": 1, "qam_bits": 4},
                  "runtime": {"num_layers": 1, "rx_ports": 4, "dmrs_symbols": 2, "data_symbols": 12}}

    def changed(self, **runtime):
        return {"inner": dict(self.PARAMETERS["inner"]), "runtime": dict(self.PARAMETERS["runtime"], **runtime)}

    def test_the_grant_of_the_study_is_held(self):
        self.assertEqual(stimuli.runtime_refusals(self.PARAMETERS), [])

    def test_two_layers_are_refused_with_the_constant_and_both_values(self):
        found = stimuli.runtime_refusals(self.changed(num_layers=2))
        self.assertEqual(found, ["MAX_UL_LAYERS of the pinned runtime is 1, and the grant has 2 layers"])

    def test_five_antennas_are_refused_with_the_constant_and_both_values(self):
        found = stimuli.runtime_refusals(self.changed(rx_ports=5))
        self.assertEqual(found, ["MAX_ANTENNAS of the pinned runtime is 4, and the grant has 5 rx ports"])

    def test_what_the_runtime_declares_otherwise_is_stated_and_not_refused(self):
        found = stimuli.runtime_open(self.PARAMETERS)
        self.assertEqual(len(found), 2)
        self.assertIn("13 data symbols", found[0])
        self.assertIn("MAX_QAM_BITS", found[1])


if __name__ == "__main__":
    unittest.main()
