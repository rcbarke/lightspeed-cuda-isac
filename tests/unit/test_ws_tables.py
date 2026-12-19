"""Unit gate of the tables of the accepted environment (implementation index I-01): python tests/unit/test_ws_tables.py

scripts/ws_tables.py reads six tables from the runs of record of the demonstration. Here it
reads stand-ins of those runs, written into a scratch directory in the shape that the writers
of the accepted gates give their records, with figures chosen so that every cell of a table has
a known answer:

  * every table is made, and every number of it names its run, its file, the SHA-256 of that
    file and its place in it;
  * a run that is absent, that did not end ACCEPTED or that holds a FAIL line blocks the tables
    that read it, with the reason, and a newer run of the same sprint is never read in its place;
  * a record that lacks a field blocks its table with the file and the field, and the other
    tables are still made;
  * the time of a window by owner is reduced by summarize_demo_results.py from decision lines
    and release lines whose moments are set here: the median of the visit medians and the
    largest 99th percentile, over the visits of graded loops only;
  * the command writes tables.json and tables.md into a new directory, refuses one that exists,
    writes nothing with --plan, and ends with status 1 where a table is blocked.

Standard library only: no run of record, no NumPy and no GPU.
"""

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import ws_tables  # noqa: E402

CONFIG = ROOT / ws_tables.DEFAULT_CONFIG
NAMES = ["dsp_only", "capture_only", "ai_only", "concurrent", "reference_runtime", "time_slicing", "consumer_exit",
         "consumer_restart"]
CHECKS = ("launch", "streams", "reconciled", "recount", "kpi")
# The moments of one window after the release of its first slot, in ns: three uplink slots of 500 us.
SLOT_NS = 500_000
STEPS_NS = {"decode_start": 10_000, "service": 200_000, "ready": 1_000, "publish": 4_000, "notify": 500, "submit": 5_000,
            "ingest": 20_000, "kernels": 6_000, "engine": 100_000, "decision": 15_000}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value, indent=1), encoding="ascii")
    return path


def lines(path, values):
    return write(path, "".join(json.dumps(value) + "\n" for value in values))


def statistics(mean, most, count=47):
    return {"count": count, "mean": mean, "p50": mean, "p99": most, "p999": most, "max": most}


def boundary(middle, tail, most, count):
    return {"count": count, "mean_us": middle, "p50_us": middle, "p90_us": tail, "p99_us": tail, "min_us": 1.0,
            "max_us": most}


class Runs:
    """Stand-ins of the six runs of record, as the gates of their sprints leave them."""

    def __init__(self, root):
        self.root = Path(root)
        self.config = json.loads(CONFIG.read_text(encoding="ascii"))
        self.names = {key: entry["run"] for key, entry in self.config["runs"].items()}
        for key, entry in self.config["runs"].items():
            self.summary(key, entry["ticket"])
        self.table_ii()
        self.sensing_runtime()
        self.tap_and_ring()
        self.references()
        self.passes()
        self.loops()

    def run(self, key):
        return self.root / self.names[key]

    def summary(self, key, ticket, verdict="ACCEPTED on this DGX Spark.", more=""):
        number = ticket.lstrip("S")
        write(self.run(key) / "summary.txt", f"Sprint {number} acceptance on a host, 2026-11-20T14:41:54Z\n"
              f"PASS  S{number} a gate line\n{more}Sprint {number}: {verdict}\n")

    def table_ii(self):
        write(self.run("s12") / "paper/table-ii.json", {
            "schema": "isac-pusch-grade/v1", "profile": "paper",
            "workload": {"config": "Config: 51 PRB", "tbs_bits": 54296, "measured": 200, "warmup": 5},
            "decodes": {"cpu_crc_pass": 200, "gpu_crc_pass": 200, "resident_gpu_timing": 200, "crc_disagreements": 0,
                        "cpu_gpu_byte_mismatches": 0},
            "service_time_us": {"cpu": {"min": 123.0, "mean": 397.2, "max": 997.0},
                                "gpu": {"min": 213.0, "mean": 239.6, "max": 327.0}},
            "reported_speedup": 1.66, "gpu_stages_us": {"LDPC decode": {"min": 100.0, "mean": 120.5, "max": 150.0}},
            "ldpc_iterations": {"cpu": 2.0, "gpu": 2.0},
            "reference": {"comparison": "Table II, 20 MHz 1L", "revision": "a revision", "cpu_mean_us": 334.0,
                          "gpu_mean_us": 183.9, "speedup": 1.82},
            "local_settings": "30 dB SINR",
            "performance": {"graded": False, "cpu_mean_delta_percent": 100 * (397.2 / 334.0 - 1),
                            "gpu_mean_delta_percent": 100 * (239.6 / 183.9 - 1)}})

    def sensing_runtime(self):
        native = {"runtime": "native", "device": "cuda:0", "engine": "tensorrt",
                  "cusense_boundary": boundary(130.0, 183.4, 267.0, 800), "end_to_end": boundary(1485.5, 1540.0, 1600.0, 800),
                  "stages": {name: boundary(value, value, value, 800) for name, value in
                             (("collect", 13.2), ("ingest", 13.3), ("kernels", 6.0), ("engine", 96.3))}}
        reference = {"runtime": "reference", "device": "cuda:0", "engine": "torch",
                     "cusense_boundary": boundary(624.0, 1118.0, 1300.0, 798)}
        write(self.run("s36") / "sense_core/runtime_latency.json", {
            "schema": "sense-runtime-latency/v1", "graded": False, "native": native, "reference": reference,
            "comparison": {"cusense_boundary": {"p50_us": {"native": 130.0, "reference": 624.0, "reference_over_native": 4.8},
                                                "p99_us": {"native": 183.4, "reference": 1118.0,
                                                           "reference_over_native": 6.1}}}})
        write(self.run("s36") / "sense_core/runtime_parity.json", {
            "totals": {"windows": 160, "decisions_agree": 160, "flips": [], "largest_logit_difference": 3.81e-06}})

    def tap_and_ring(self):
        write(self.run("s32") / "snapshot_ring/comparison.json", {
            "audit": {"parts_us": {"grid_digest_us": statistics(1360.5, 1400.0), "payload_digest_us": statistics(97.5, 99.0),
                                   "estimate_us": statistics(9.8, 12.0)}},
            "timed": {"tap_us": {"service_us": statistics(11.0, 18.7), "estimate_us": statistics(10.5, 17.5),
                                 "publish_us": statistics(0.6, 1.2)},
                      "account": {"published": 48, "dropped": 0}, "hash_in_window": {"digests": 0, "updates": 0, "bytes": 0},
                      "consumer_delay_us": dict(statistics(0.4, 0.8), p50=0.4)},
            "wait": {"consumer_delay_us": dict(statistics(8.2, 119.4), p50=8.2)}})
        write(self.run("s32") / "snapshot_ring/grade.json", {"results": [
            {"case": "timed", "check": "no checksum", "passed": True, "detail": "0 digests"},
            {"case": "timed", "check": "no system call", "passed": True, "detail": "0 system calls over 48 publications"},
            {"case": "wait", "check": "no system call", "passed": True, "detail": "0 system calls"}]})

    def references(self):
        published = {"source": "a paper, section 6.2", "live_inference_us": {"value": 241},
                     "position_error_cm": {"mean": 73.3}}
        write(self.run("s35") / "cusense_frontend/cusense_reference.json", {
            "schema": "cusense-reference/v1", "graded": False, "published": published,
            "measured": {"position_error": {"kalman": {"mean_cm": 233.0}}},
            "differences": ["a simulated scene against an over-the-air room", "20 MHz against 100 MHz",
                            "a GB10 against a GH200"]})
        write(self.run("s36") / "sense_core/cusense_reference.json", {
            "schema": "cusense-reference/v1", "graded": False, "published": published,
            "measured": {"latency": {"native": {"cusense_boundary": boundary(130.0, 183.4, 267.0, 800)}}},
            "differences": ["51 resource blocks against 273", "a sensor in a process of its own against a dApp"]})

    def visit(self, name, loop=0, graded=False, built=CHECKS, **more):
        counts = {} if name == "ai_only" else {"radio.releases.released": 960, "radio.tb.cuda.decoded": 960}
        made = {"state": "ended", "scenario": name, "visit": f"{loop:04d}/{name}", "loop": loop,
                "directory": f"loops/{loop:04d}/{name}", "graded_loop": graded, "warmup": loop == 0 and graded is None,
                "verdict": "functions", "first_failed": None,
                "checks": [{"check": check, "state": "passed" if check in built else "not_built"} for check in CHECKS],
                "facts": {"sharing": "time_slicing" if name == "time_slicing" else "mps", "verified": name != "time_slicing",
                          "processes": {"producer": {"kind": "sense_feed" if name == "ai_only" else "pilot_ls"},
                                        "sensor": {"kind": "sense_host"}}},
                "counts": counts}
        made.update(more)
        return made

    def passes(self):
        profile = json.loads((ROOT / "experiments/demo/profile.json").read_text(encoding="ascii"))
        write(self.run("s43") / "advisor_demo/test/deployment.json", {"operation": "test", "scenarios": profile["scenarios"]})
        # The accepted pass of Sprint 4.3 reported the check kpi as not built. Sprint 4.4 built it.
        lines(self.run("s43") / "advisor_demo/test/visits.jsonl", [self.visit(name, built=CHECKS[:4]) for name in NAMES])
        lines(self.run("s44") / "kpi_stream/test/visits.jsonl", [self.visit(name) for name in NAMES])

    def window(self, tool, visit_dir, key, service_ns, base_ns):
        """The release lines and the decision line of one window whose every step is set: returns (releases, line)."""
        identifiers = [f"{key}-slot{slot}" for slot in (7, 8, 9)]
        releases = [{"sequence": place, "opportunity_id": identifier, "outcome": "decoded",
                     "t_release_ns": base_ns + place * SLOT_NS, "t_start_ns": base_ns + place * SLOT_NS + 2_000,
                     "t_done_ns": base_ns + place * SLOT_NS + 250_000, "fill_us": 5.0,
                     "decodes": [{"t_start_ns": base_ns + place * SLOT_NS + STEPS_NS["decode_start"],
                                  "t_callback_ns": base_ns + place * SLOT_NS + STEPS_NS["decode_start"] + service_ns,
                                  "service_us": service_ns / 1000.0}]}
                    for place, identifier in enumerate(identifiers)]
        callback = releases[-1]["decodes"][0]["t_callback_ns"]
        ready = callback + STEPS_NS["ready"]
        publish = ready + STEPS_NS["publish"]
        notify = publish + STEPS_NS["notify"]
        submit = notify + STEPS_NS["submit"]
        ingest = submit + STEPS_NS["ingest"]
        kernels = ingest + STEPS_NS["kernels"]
        engine = kernels + STEPS_NS["engine"]
        # 6,144 Tc are 3,125 ns: the first sample lies 400 us before the end of its slot and the last one 100 us.
        line = {"status": "ok", "line": 0, "window": {"episode": key, "period": 0}, "runtime": "native",
                "contributing": [{"opportunity": tool.opaque_key(identifier), "absolute_slot": slot}
                                 for identifier, slot in zip(identifiers, (7, 8, 9))],
                "time": {"t_first_sample": tool.slot_start_tc(30, 8) - 6144 * 128,
                         "t_last_sample": tool.slot_start_tc(30, 10) - 6144 * 32},
                "t_ready_ns": ready, "t_publish_ns": publish, "t_decision_ns": engine + STEPS_NS["decision"],
                "marks": {"t_notify_ns": notify, "t_submit_ns": submit, "t_ingest_ns": ingest, "t_kernels_ns": kernels,
                          "t_engine_ns": engine}, "decision": {"present": True}}
        return releases, line

    def loops(self):
        tool, _ = ws_tables.load_owner_tool(ROOT)
        deployment = self.run("s44") / "kpi_stream/continuous"
        visits = []
        # A warm-up loop, which is in no count, and two graded loops: 200 us and 220 us of PUSCH service.
        for loop, graded, service_ns in ((0, False, 900_000), (1, True, 200_000), (2, True, 220_000)):
            for name in ("dsp_only", "concurrent"):
                visits.append(self.visit(name, loop, graded))
            visit_dir = deployment / f"loops/{loop:04d}/concurrent"
            released, decided = [], []
            for place in range(2):
                releases, line = self.window(tool, visit_dir, f"e{loop}w{place}", service_ns, 10_000_000 * (place + 1))
                released += releases
                decided.append(line)
            lines(visit_dir / "native/pacing/releases.jsonl", released)
            decisions = lines(visit_dir / "sensor/decisions.jsonl", decided)
            # The second graded visit names its decision lines where the deployment lay when it ran.
            named = str(decisions) if loop != 2 else f"/another/place/loops/{loop:04d}/concurrent/sensor/decisions.jsonl"
            write(visit_dir / "recount.request.json", {"branches": [
                {"branch": "cusense_like", "clock_map": "release_is_slot_end", "scs_khz": 30, "deadline_us": 5000,
                 "decisions": named},
                {"branch": "delay_doppler", "clock_map": "release_is_slot_end", "scs_khz": 30, "decisions": None}]})
        lines(deployment / "visits.jsonl", visits)


def by_id(record):
    return {table["id"]: table for table in record["tables"]}


def numbers(table):
    return {number["name"]: number for number in table["numbers"]}


class TableTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.runs = Runs(Path(scratch.name) / "runs")
        self.scratch = Path(scratch.name)

    def build(self):
        return ws_tables.build(ws_tables.load_config(CONFIG), self.runs.root, ROOT)

    def test_every_table_is_made_and_every_number_names_its_run_and_the_hash_of_its_file(self):
        record = self.build()
        self.assertEqual([(table["id"], table["status"], table["reason"]) for table in record["tables"]],
                         [(name, "made", None) for name in ("table_ii", "scenarios", "window_by_owner", "sensing_runtime",
                                                            "tap_and_ring", "cusense_differences")])
        counts = ws.check_tables(record)
        self.assertEqual((counts["made"], counts["blocked"]), (6, 0))
        self.assertEqual((record["label"], record["graded"]), ("accepted demonstration, build acceptance", False))
        tables = by_id(record)
        # Sprint 1.2: the row of the paper beside the row of this host.
        table, found = tables["table_ii"], numbers(tables["table_ii"])
        self.assertEqual(table["rows"], [["CPU", "397.2", "123.0", "997.0", "334.0", "+18.9", "200 of 200", "2.00"],
                                         ["GPU", "239.6", "213.0", "327.0", "183.9", "+30.3", "200 of 200", "2.00"]])
        self.assertIn("Speedup 1.66x here against 1.82x in the paper", table["notes"][0])
        gpu = found["gpu_mean_us"]
        path = self.runs.run("s12") / "paper/table-ii.json"
        self.assertEqual((gpu["value"], gpu["unit"], gpu["run"], gpu["file"], gpu["pointer"]),
                         (239.6, "us", self.runs.names["s12"], "paper/table-ii.json", "/service_time_us/gpu/mean"))
        self.assertEqual(gpu["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        # Sprint 3.6: 130 us against 624 us for one window, the sensor alone.
        table, found = tables["sensing_runtime"], numbers(tables["sensing_runtime"])
        self.assertEqual(table["rows"], [["native", "cuda:0", "tensorrt", "800", "130.0", "183.4", "267.0"],
                                         ["reference", "cuda:0", "torch", "798", "624.0", "1,118.0", "1,300.0"]])
        self.assertEqual((found["reference_over_native_p50"]["value"], found["parity.decisions_agree"]["value"],
                          found["parity.flips"]["value"]), (4.8, 160, 0))
        self.assertIn("160 of 160 decisions agree, 0 flip(s), the largest logit difference 3.81e-06", table["notes"][1])
        # Sprint 3.2: the tap takes 11.0 us in the mean, and the producer makes no system call.
        table, found = tables["tap_and_ring"], numbers(tables["tap_and_ring"])
        self.assertEqual(table["rows"][0][1:], ["47", "11.0", "18.7"])
        self.assertEqual(table["rows"][2][1:], ["47", "0.6", "1.2"])
        self.assertEqual((found["no_system_call_check_passed"]["value"], found["publications"]["value"]), (True, 48))
        self.assertEqual(found["no_system_call_check_passed"]["file"], "snapshot_ring/grade.json")
        self.assertIn("the check of the gate passed over 48 publications", table["notes"][0])
        # Sprints 3.5 and 3.6: each difference with its contract and its run.
        table, found = tables["cusense_differences"], numbers(tables["cusense_differences"])
        self.assertEqual(len(table["rows"]), 5)
        self.assertEqual(table["rows"][0], ["S3.5", "a simulated scene against an over-the-air room",
                                            "docs/interfaces/CUSENSE_FRONTEND.md", self.runs.names["s35"]])
        self.assertEqual(table["rows"][4][2:], ["docs/interfaces/SENSE_CORE.md", self.runs.names["s36"]])
        self.assertEqual((found["published_live_inference_us"]["value"], found["native_boundary_p50_us"]["value"],
                          found["s35.differences"]["value"], found["s36.difference.02"]["note"]),
                         (241, 130.0, 3, "docs/interfaces/SENSE_CORE.md"))

    def test_the_eight_scenarios_say_what_each_launches_and_whether_it_functions(self):
        table = by_id(self.build())["scenarios"]
        found = numbers(table)
        self.assertEqual([row[0] for row in table["rows"]], NAMES)
        row = dict(zip(table["columns"], table["rows"][3]))
        self.assertEqual(row, {
            "Scenario": "concurrent", "Role": "graded", "Launches": "producer: pilot_ls, sensor: sense_host",
            "GPU sharing": "mps_default; label mps, verified yes", "cuSense-like branch": "native on o3_executed",
            "Delay-Doppler branch": "reference on o2_pilot_ls", "Fault": "none",
            "Streams": "radio, o2, o3, decisions.cusense_like, decisions.delay_doppler",
            "Blocks decoded of released": "960 of 960", "Pass of S4.3": "functions, 4 of 4 checks (kpi not built then)",
            "Pass of S4.4": "functions, 5 of 5 checks"})
        self.assertEqual(dict(zip(table["columns"], table["rows"][2]))["Blocks decoded of released"], "no receiver")
        self.assertEqual(dict(zip(table["columns"], table["rows"][5]))["GPU sharing"],
                         "time_slicing; label time_slicing, verified no")
        self.assertEqual([found[name]["value"] for name in ("scenarios", "functioning_s43", "functioning_s44",
                                                            "released_blocks", "decoded_blocks")], [8, 8, 8, 6720, 6720])
        self.assertEqual((found["concurrent.checks_built_s43"]["value"], found["concurrent.checks_built_s44"]["value"]),
                         (4, 5))
        self.assertEqual(found["functioning_s44"]["run"], self.runs.names["s44"])
        # A scenario that fails in a pass is counted as such, and a pass that visited one twice is no pass.
        path = self.runs.run("s44") / "kpi_stream/test/visits.jsonl"
        visits = [self.runs.visit(name) for name in NAMES]
        visits[1].update(verdict="fails", first_failed="streams")
        lines(path, visits)
        table = by_id(self.build())["scenarios"]
        self.assertEqual(numbers(table)["functioning_s44"]["value"], 7)
        self.assertIn("7 of 8 in that of Sprint 4.4", table["notes"][0])
        lines(path, visits + [self.runs.visit("dsp_only")])
        self.assertIn("holds two visits of dsp_only", by_id(self.build())["scenarios"]["reason"])

    def test_the_time_of_a_window_by_owner_is_the_median_of_the_graded_visits(self):
        table = by_id(self.build())["window_by_owner"]
        found = {name: number["value"] for name, number in numbers(table).items()}
        # Every step is set in the fixture. The two graded visits differ in the PUSCH service: 200 and 220 us.
        wanted = {"air.first_to_last_sample.p50_us": 1300.0, "air.last_sample_to_release.p50_us": 100.0,
                  "ran.release_to_decode_start.p50_us": 10.0, "ran.pusch_service.p50_us": 200.0,
                  "ran.pusch_service.p99_us": 220.0, "transport.callback_to_ready.p50_us": 1.0,
                  "transport.ready_to_publish.p50_us": 4.0, "transport.publish_to_notify.p50_us": 0.5,
                  "transport.notify_to_submit.p50_us": 5.0, "isac.submit_to_ingest.p50_us": 20.0,
                  "isac.ingest_to_kernels.p50_us": 6.0, "isac.kernels_to_engine.p50_us": 100.0,
                  "isac.engine_to_decision.p50_us": 15.0, "ran.p50_us": 210.0, "transport.p50_us": 10.5, "isac.p50_us": 141.0,
                  "air.p50_us": 1400.0, "last_sample_to_decision.p50_us": 461.5, "first_sample_to_decision.p50_us": 1761.5,
                  "first_sample_to_decision.p99_us": 1781.5, "first_sample_to_decision.max_us": 1781.5,
                  "windows": 4, "late_windows": 0, "visits": 2,
                  "share_of_latency.air": 79.5, "share_of_latency.ran": 11.9, "share_of_latency.transport": 0.6,
                  "share_of_latency.isac": 8.0, "share_after_last_sample.ran": 45.5, "share_after_last_sample.isac": 30.6}
        for name, value in wanted.items():
            self.assertEqual(found[name], value, name)
        self.assertEqual(table["rows"][3], ["RAN", "PUSCH service: the CUDA PUSCH processor, start of the decode to its "
                                            "callback", "200.0", "220.0"])
        self.assertIn("4 windows in 2 visits of the graded loops, 0 late", table["notes"][0])
        # A number names the raw files it was reduced from by one hash: the list of visits and three files per visit.
        number = table["numbers"][0]
        self.assertIn("7 raw files of 2 visits, hashed together", number["file"])
        self.assertRegex(number["sha256"], "^[0-9a-f]{64}$")
        before = number["sha256"]
        path = self.runs.run("s44") / "kpi_stream/continuous/loops/0001/concurrent/native/pacing/releases.jsonl"
        path.write_text(path.read_text() + "\n")
        self.assertNotEqual(by_id(self.build())["window_by_owner"]["numbers"][0]["sha256"], before)
        # Without a visit of a graded loop, or without the decision lines of one, the table is blocked.
        (self.runs.run("s44") / "kpi_stream/continuous/loops/0002/concurrent/sensor/decisions.jsonl").unlink()
        self.assertIn("has no time by owner for the branch cusense_like", by_id(self.build())["window_by_owner"]["reason"])
        lines(self.runs.run("s44") / "kpi_stream/continuous/visits.jsonl", [self.runs.visit("concurrent", 0, False)])
        self.assertIn("holds no ended visit of concurrent in a graded loop", by_id(self.build())["window_by_owner"]["reason"])

    def test_a_run_that_is_absent_or_not_accepted_blocks_its_tables_and_no_other_run_is_read(self):
        ticket = self.runs.config["runs"]["s36"]["ticket"]
        self.runs.summary("s36", ticket, "NOT ACCEPTED on this host")
        tables = by_id(self.build())
        self.assertEqual([name for name, table in tables.items() if table["status"] == "blocked"],
                         ["sensing_runtime", "cusense_differences"])
        self.assertIn(f"the summary of {self.runs.names['s36']} holds no line 'Sprint 3.6: ACCEPTED'",
                      tables["sensing_runtime"]["reason"])
        self.assertEqual((tables["sensing_runtime"]["numbers"], tables["sensing_runtime"]["rows"]), ([], []))
        self.assertEqual(ws.check_tables({"schema": ws.TABLES_SCHEMA, "label": ws.TABLE_LABEL, "graded": False,
                                          "tables": list(tables.values())})["blocked"], 2)
        self.runs.summary("s36", ticket, more="FAIL  S3.6 a gate line\n")
        self.assertIn("holds 1 FAIL line(s)", by_id(self.build())["sensing_runtime"]["reason"])
        # A newer accepted run of the same sprint lies beside it: it is not read in its place.
        self.runs.summary("s36", ticket)
        run = self.runs.run("s36")
        newer = run.with_name(run.name[:-16] + "20270101T000000Z")
        run.rename(newer)
        tables = by_id(self.build())
        self.assertEqual(tables["sensing_runtime"]["reason"], f"the run {self.runs.names['s36']} is not on this host")
        self.assertEqual(tables["table_ii"]["status"], "made")

    def test_a_record_without_a_field_blocks_its_table_with_the_file_and_the_field(self):
        path = self.runs.run("s12") / "paper/table-ii.json"
        record = json.loads(path.read_text())
        del record["service_time_us"]["gpu"]["mean"]
        write(path, record)
        tables = by_id(self.build())
        self.assertEqual(tables["table_ii"]["reason"],
                         f"{self.runs.names['s12']}/paper/table-ii.json holds no service_time_us/gpu/mean; it holds the keys "
                         "max, min at /service_time_us/gpu")
        self.assertEqual([table["status"] for table in tables.values()].count("made"), 5)
        # A timing that its record grades, a file that is gone and one that is no JSON are each named.
        record["service_time_us"]["gpu"]["mean"] = 239.6
        record["performance"] = None
        write(path, record)
        self.assertIn("holds no performance/graded", by_id(self.build())["table_ii"]["reason"])
        path.write_text("{")
        self.assertIn("paper/table-ii.json cannot be read", by_id(self.build())["table_ii"]["reason"])
        path.unlink()
        self.assertIn("paper/table-ii.json is not on this host", by_id(self.build())["table_ii"]["reason"])
        grade = self.runs.run("s32") / "snapshot_ring/grade.json"
        write(grade, {"results": []})
        self.assertIn("holds 0 checks 'no system call' of the case timed", by_id(self.build())["tap_and_ring"]["reason"])

    def test_the_command_writes_a_new_directory_plans_without_writing_and_fails_on_a_blocked_table(self):
        out = self.scratch / "out"
        with contextlib.redirect_stdout(io.StringIO()) as said:
            status = ws_tables.main(["--runs", str(self.runs.root), "--output-dir", str(out)])
        self.assertEqual(status, 0, said.getvalue())
        self.assertIn("6 of 6 tables made", said.getvalue())
        record = json.loads((out / "tables.json").read_text(encoding="ascii"))
        self.assertEqual(ws.check_tables(record)["made"], 6)
        self.assertEqual(record["config_sha256"], hashlib.sha256(CONFIG.read_bytes()).hexdigest())
        page = (out / "tables.md").read_bytes()
        self.assertTrue(page.isascii())
        text = page.decode("ascii")
        self.assertIn("Label: **accepted demonstration, build acceptance**. They validate the environment and grade nothing",
                      text)
        self.assertIn("| GPU | 239.6 | 213.0 | 327.0 | 183.9 | +30.3 | 200 of 200 | 2.00 |", text)
        self.assertIn(f"- `{self.runs.names['s12']}`, `paper/table-ii.json`, SHA-256 `", text)
        with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as stop:
            ws_tables.main(["--runs", str(self.runs.root), "--output-dir", str(out)])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("Evidence is never overwritten", errors.getvalue())
        before = sorted(path.name for path in self.scratch.iterdir())
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(ws_tables.main(["--runs", str(self.runs.root), "--plan"]), 0)
        self.assertEqual(sorted(path.name for path in self.scratch.iterdir()), before)
        self.assertIn(f"PLAN  table_ii: {self.runs.names['s12']}/summary.txt: ACCEPTED", said.getvalue())
        self.assertRegex(said.getvalue(), f"PLAN  table_ii: {self.runs.names['s12']}/paper/table-ii.json: [0-9a-f]{{64}}")
        (self.runs.run("s32") / "snapshot_ring/comparison.json").unlink()
        with contextlib.redirect_stdout(io.StringIO()) as said:
            status = ws_tables.main(["--runs", str(self.runs.root), "--output-dir", str(self.scratch / "second")])
        self.assertEqual(status, 1)
        self.assertIn("FAIL  table tap_and_ring: blocked:", said.getvalue())
        self.assertIn("5 of 6 tables made", said.getvalue())

    def test_a_configuration_names_the_six_tables_and_the_run_of_record_of_each(self):
        config = ws_tables.load_config(CONFIG)
        self.assertEqual(sorted(config["runs"]), ["s12", "s32", "s35", "s36", "s43", "s44"])
        self.assertEqual({spec["id"]: spec["ticket"] for spec in config["tables"]},
                         {"table_ii": "S1.2", "scenarios": "S4.3", "window_by_owner": "S4.4", "sensing_runtime": "S3.6",
                          "tap_and_ring": "S3.2", "cusense_differences": "S3.5"})
        # The runs of record are those that the documents of the accepted sprints name. Since 2026-12-19 the
        # record of the accepted sprints is a page under docs/ and no part of the top-level README, so the
        # documents are read as the reader of all results reads them: the README and the pages one directory
        # below docs/ (named_in_documents of summarizers/summarize_all_results.py).
        documents = "".join(path.read_text(encoding="utf-8")
                            for path in [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*/*.md")))
        for entry in config["runs"].values():
            self.assertIn(entry["run"], documents)
        for change in ({"tables": config["tables"][:5]}, {"label": "graded"}, {"runs": {"s12": {"run": "x"}}}):
            path = write(self.scratch / "config.json", dict(copy.deepcopy(config), **change))
            with self.assertRaises(ws_tables.TableError):
                ws_tables.load_config(path)


if __name__ == "__main__":
    unittest.main()
