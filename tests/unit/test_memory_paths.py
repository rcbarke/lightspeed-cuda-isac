#!/usr/bin/env python3
"""Unit gate of workshop step I-05 (selector memory_paths): the sharing controls with forced overlap.

The cases of the card, each where its code is:

  * with decodes from 0 to 180 us and from 500 to 680 us, a submission from 150 to 290 us overlaps
    the first by 30 us, and one from 200 to 340 us overlaps none; four submissions of which one
    overlaps give 0.25;
  * a comparison in which two factors changed is refused;
  * an entry whose setting does not read back is a blocked cell and not a run.

Beside them: the two overlap factors in the native unit target, which this gate builds on its own
with a C++17 compiler and no CUDA, no TensorRT and no library of the sensing core, and runs; the
reader on the output of sense_overlap, copied from the tool; what each entry asks of the MPS
control interface and in which order, on a double of that interface; the rules of a launch; and
the build lists.

The double of the control interface answers as the documentation of MPS says it does: the
partition table is the one of its section on static SM partitioning, and the two defaults are the
answers that the accepted run of Sprint 4.1 recorded. What the daemon of a host answers is found by
the quick check on that host.

    python tests/unit/test_memory_paths.py -v
"""

import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402
from ocudu_cuda_isac.episodes.gpu_sharing import SharingError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop  # noqa: E402
from ocudu_cuda_isac.evaluation.workshop import WorkshopError  # noqa: E402
import run_m1  # noqa: E402
import run_sharing  # noqa: E402

CORE = ROOT / "native/sense_core"
OVERLAP = CORE / "overlap"
SHARING = ROOT / "experiments/infocom_ws/sharing/sharing.json"
FIXTURE = ROOT / "tests/unit/memory_paths_output.json"
CORE_CASES = ("phase_slots", "phase_times", "one_per_window", "load_repeats", "labels", "backlog", "stale", "bounded",
              "refusals")
NEW_FILES = ("native/sense_core/overlap/CMakeLists.txt", "native/sense_core/overlap/overlap_core.h",
             "native/sense_core/overlap/overlap_core.cpp", "native/sense_core/overlap/sense_overlap.cpp",
             "native/sense_core/overlap/tests/overlap_core_test.cpp", "native/sense_core/CMakeLists.txt",
             "native/sense_core/README.md", "src/ocudu_cuda_isac/episodes/gpu_sharing.py", "scripts/run_sharing.py",
             "tests/integration/memory_paths.py", "configs/integration/memory_paths.json",
             "configs/integration/memory_paths_check.json", "experiments/infocom_ws/sharing/sharing.json",
             "experiments/infocom_ws/sharing/README.md", "experiments/infocom_ws/gates/i05.json",
             "tests/unit/test_memory_paths.py", "tests/unit/test_memory_paths_driver.py",
             "tests/unit/memory_paths_output.json", "docs/interfaces/GPU_SHARING.md")
UUID = "GPU-74d43ed3-cdf7-e667-3644-bf5b4f46ed65"
US = 1000


def us(*pairs):
    return [(begin * US, end * US) for begin, end in pairs]


# ---------------------------------------------------------------- the overlap, measured
class Overlap(unittest.TestCase):
    """The fraction of submissions whose interval on the device intersects a decode interval."""

    DECODES = us((0, 180), (500, 680))

    def test_a_submission_from_150_to_290_us_overlaps_the_first_decode_by_30_us(self):
        made = gs.measure_overlap(self.DECODES, us((150, 290)))
        self.assertEqual((made["submissions"], made["overlapping"], made["fraction"]), (1, 1, 1.0))
        self.assertEqual((made["shared_us"]["samples"], made["shared_us"]["median_us"]), (1, 30.0))
        self.assertEqual((made["decodes"], made["decodes_met"]), (2, 1))
        self.assertEqual(gs.overlap_ns((150 * US, 290 * US), (0, 180 * US)), 30 * US)
        self.assertTrue(made["contention_cell"])

    def test_a_submission_from_200_to_340_us_overlaps_none(self):
        made = gs.measure_overlap(self.DECODES, us((200, 340)))
        self.assertEqual((made["overlapping"], made["fraction"], made["decodes_met"]), (0, 0.0, 0))
        self.assertEqual(made["shared_us"]["samples"], 0)
        # A cell is called a contention cell only where its overlap is not zero.
        self.assertFalse(made["contention_cell"])

    def test_four_submissions_of_which_one_overlaps_give_a_quarter(self):
        made = gs.measure_overlap(self.DECODES, us((150, 290), (200, 340), (300, 400), (700, 800)))
        self.assertEqual((made["submissions"], made["overlapping"], made["fraction"]), (4, 1, 0.25))

    def test_what_only_touches_does_not_overlap_and_the_order_of_the_marks_does_not_matter(self):
        # A submission that starts when a decode ends, and one that ends when the next one starts.
        made = gs.measure_overlap(self.DECODES, us((180, 300), (400, 500)))
        self.assertEqual(made["overlapping"], 0)
        # One submission across both decodes is one overlapping submission, and it met two decodes.
        made = gs.measure_overlap(list(reversed(self.DECODES)), us((700, 800), (170, 510)))
        self.assertEqual((made["overlapping"], made["decodes_met"], made["fraction"]), (1, 2, 0.5))
        self.assertEqual(made["shared_us"]["median_us"], 20.0)   # 10 us of the first and 10 us of the second
        # Nothing to measure is no fraction, and an interval that runs backward is refused.
        self.assertIsNone(gs.measure_overlap(self.DECODES, [])["fraction"])
        with self.assertRaisesRegex(SharingError, "ends before it begins"):
            gs.measure_overlap(self.DECODES, us((300, 200)))

    def test_a_distribution_carries_its_sample_count(self):
        made = gs.distribution(range(1, 1001))
        self.assertEqual((made["samples"], made["median_us"], made["p99_us"], made["longest_us"]), (1000, 500.0, 990.0, 1000.0))
        self.assertEqual(gs.distribution([]), {"samples": 0, "median_us": None, "p99_us": None, "mean_us": None,
                                               "shortest_us": None, "longest_us": None})


# ---------------------------------------------------------------- the record, the cells and their pairs
def base_cell():
    cells = workshop.load_cells(ROOT / "experiments/infocom_ws/cells.jsonl")
    return next(cell for cell in cells if cell["id"] == "f7-20-mps_default")


def setting(phase, load):
    return {"window_phase": phase, "sensor_load": load}


class Pairs(unittest.TestCase):
    """A comparison changes one of gpu_sharing, window_phase and sensor_load."""

    @classmethod
    def setUpClass(cls):
        cls.record = gs.load_sharing(SHARING)
        cls.base = base_cell()

    def cell(self, entry, phase, load):
        return gs.cell_of(self.base, entry, setting(phase, load), "f7-20")

    def test_a_comparison_in_which_two_factors_changed_is_refused(self):
        first = self.cell("mps_default", "third", 1)
        for other, keys in ((self.cell("mps_default", "first", 4), "factor.sensor_load and factor.window_phase"),
                            (self.cell("mps_priority", "first", 1), "factor.window_phase and gpu_sharing"),
                            (self.cell("time_slicing", "third", 8), "factor.sensor_load and gpu_sharing")):
            with self.assertRaisesRegex(WorkshopError, f"differ in {keys}: a comparison changes one axis"):
                workshop.check_pair(first, other, list(gs.VARY))
        # One key each.
        self.assertEqual(workshop.check_pair(first, self.cell("mps_default", "first", 1), list(gs.VARY)),
                         "factor.window_phase")
        self.assertEqual(workshop.check_pair(first, self.cell("mps_default", "third", 4), list(gs.VARY)),
                         "factor.sensor_load")
        self.assertEqual(workshop.check_pair(first, self.cell("mps_static_sm", "third", 1), list(gs.VARY)), "gpu_sharing")
        with self.assertRaisesRegex(WorkshopError, "differ in no key"):
            workshop.check_pair(first, self.cell("mps_default", "third", 1), list(gs.VARY))

    def test_the_family_of_the_protocol_varies_these_three_keys(self):
        protocol = workshop.load_json(ROOT / "experiments/infocom_ws/protocol.json")
        family = workshop.families_of(protocol)[gs.FAMILY]
        self.assertEqual(sorted(family["vary"]), sorted(gs.VARY))
        self.assertEqual(self.base["run"]["axes"]["gpu_sharing"], gs.BASE_ENTRY)
        # The five entries are entries of the registered axis, and the arms those of the planned cell.
        self.assertLessEqual(set(gs.ENTRIES), set(workshop.AXES["gpu_sharing"]))
        self.assertEqual(tuple(self.base["arms"]), gs.ARMS)

    def test_every_cell_is_compared_with_the_cell_that_differs_in_one_key(self):
        settings = [setting("third", 1), setting("first", 1), setting("third", 4), setting("first", 4)]
        cells = gs.cells_of(self.base, ["mps_default"], settings, "f7-20") \
            + gs.cells_of(self.base, ["mps_thread_pct"], [settings[0], settings[3]], "f7-20")
        pairs = gs.check_pairs(cells, self.record, workshop.check_pair)
        self.assertEqual(pairs, [
            ("f7-20-mps_default-first-x1", "f7-20-mps_default-third-x1", "factor.window_phase"),
            ("f7-20-mps_default-third-x4", "f7-20-mps_default-third-x1", "factor.sensor_load"),
            ("f7-20-mps_default-first-x4", "f7-20-mps_default-first-x1", "factor.sensor_load"),
            ("f7-20-mps_thread_pct-third-x1", "f7-20-mps_default-third-x1", "gpu_sharing"),
            ("f7-20-mps_thread_pct-first-x4", "f7-20-mps_default-first-x4", "gpu_sharing")])
        self.assertIsNone(gs.partner_of(cells[0], cells, self.record))
        # A cell without the cell it is compared with is refused before anything is launched.
        with self.assertRaisesRegex(SharingError, "no cell of mps_default with the window phase second and the load 2"):
            gs.check_pairs(cells + gs.cells_of(self.base, ["time_slicing"], [setting("second", 2)], "f7-20"), self.record,
                           workshop.check_pair)
        with self.assertRaisesRegex(SharingError, "name the same entry and the same overlap setting"):
            gs.cells_of(self.base, ["mps_default"], [settings[0], settings[0]], "f7-20")

    def test_the_shipped_record_holds_five_entries_and_two_factors(self):
        record = self.record
        self.assertEqual(tuple(record["entries"]), ("mps_default", "mps_priority", "mps_thread_pct", "mps_static_sm",
                                                    "time_slicing"))
        self.assertEqual(record["factors"], {"window_phase": ["third", "first", "second"], "sensor_load": [1, 2, 4, 8]})
        self.assertEqual(record["base"], {"gpu_sharing": "mps_default", "window_phase": "third", "sensor_load": 1})
        self.assertEqual(len(gs.settings_of(record)), 12)
        self.assertEqual(record["receivers"], list(run_sharing.RECEIVERS))
        self.assertEqual((gs.base_phase(3), gs.setting_name(setting("first", 4))), ("third", "first-x4"))

    def test_every_rule_of_the_record_is_refused(self):
        def changed(**parts):
            record = copy.deepcopy(self.record)
            for key, value in parts.items():
                record[key] = value
            return record

        entries = self.record["entries"]
        for record, said in (
                (changed(schema="ws-sharing/v2"), "is a ws-sharing/v1 object"),
                (changed(index="I-06"), "of I-05 and of the family F7"),
                (changed(entries={key: entries[key] for key in reversed(list(entries))}), "the five entries in their order"),
                (changed(entries=dict(entries, mps_priority={"sensor_priority": 0, "receiver_priority": 0})),
                 "priority 1, below normal"),
                (changed(entries=dict(entries, mps_thread_pct={"sensor_percent": 100, "receiver_percent": 100})),
                 "1 to 99 percent"),
                (changed(entries=dict(entries, mps_thread_pct={"sensor_percent": 50, "receiver_percent": 50})),
                 "leaves the receiver at 100"),
                (changed(entries=dict(entries, mps_static_sm={"sensor_share_percent": 50, "receiver": "half"})),
                 "one of unpartitioned, complement"),
                (changed(entries=dict(entries, time_slicing={"sensor_percent": 50})), "names exactly no setting"),
                (changed(factors={"window_phase": ["first", "third"], "sensor_load": [1, 2]}), "lists third first"),
                (changed(factors={"window_phase": ["third", "fourth"], "sensor_load": [1]}), "lists third first"),
                (changed(factors={"window_phase": ["third"], "sensor_load": [2, 4]}), "rising counts from 1"),
                (changed(factors={"window_phase": ["third"], "sensor_load": [1, 128]}), "rising counts from 1"),
                (changed(base={"gpu_sharing": "mps_priority", "window_phase": "third", "sensor_load": 1}),
                 "the base of every pair is mps_default"),
                (changed(arms=["tap_off"]), "arms is tap_off, capture_only, sensor_only, concurrent")):
            with self.assertRaisesRegex(SharingError, said):
                gs.check_sharing(record)
        for wrong, said in (({"window_phase": "fourth", "sensor_load": 1}, "ends at one of the first 3 slots of a burst"),
                            ({"window_phase": "first", "sensor_load": 0}, "no count of submissions"),
                            ({"window_phase": "first"}, "names exactly window_phase and sensor_load")):
            with self.assertRaisesRegex(SharingError, said):
                gs.check_setting(wrong)


# What nvidia-cuda-mps-control of the driver 580.178.04 printed on the Spark when it was started with -d -S, as far as
# the record of the run kept it (i05-spark-ecf8-20261210T194045Z, sharing_matrix.json, the step static_start): it
# ended with the status 0, started no daemon, and its answer holds a NUL byte and its usage text over several lines.
NO_STATIC_ANSWER = ("Unrecognized option \x00\nCUDA MPS Control for Linux/Unix/QNX.\nCopyright (C) 2003 - 2025 NVIDIA "
                    "Corporation.\n\n  This program allows multiple CUDA processes to share a single GPU context. For "
                    "information on how to use the CUDA MPS, see the nvidia-cuda-mps-control manual page.\n\n"
                    "nvidia-cuda-mps-control [op")


# ---------------------------------------------------------------- a double of the MPS control interface
class Control:
    """The MPS control interface and the device query, as the launcher's host object reaches them.

    It keeps what the documentation of MPS says a daemon keeps: a default active thread percentage
    and a default client priority, servers with a percentage of their own, a client that keeps the
    limit and the priority it was created with, and, with static partitioning, a table of
    partitions with their clients. Its switches take a command away, as a release without it would.
    """

    def __init__(self, static=True, priorities=True, sets_priority=True, lists_clients="pids", system_daemon=False,
                 chunks=10, raises_server=True):
        # lists_clients: what the column of clients holds for a partition in use. The documentation shows
        # the column with a dash alone: "pids", "count", or "dash" for a table that never lists a client.
        self.offers = {"static": static, "priorities": priorities, "sets_priority": sets_priority,
                       "lists_clients": lists_clients, "raises_server": raises_server}
        self.system_daemon, self.chunks = system_daemon, chunks
        self.alive = self.static = False
        self.percent, self.priority = 100.0, 0
        self.servers, self.clients, self.partitions = {}, {}, {}
        self.asked, self.clock = [], 0

    # ---- what a launcher's host object is asked
    def now_ns(self):
        self.clock += 1000000
        return self.clock

    def sleep(self, seconds):
        self.clock += int(seconds * 1e9)

    def run(self, command, text="", env=None, timeout=30):
        words = [str(word) for word in command]
        if words[0] == "nvidia-smi":
            return 0, f"0, {UUID}, NVIDIA GB10\n" if "--query-gpu=index,uuid,name" in words else ""
        mine = "CUDA_MPS_PIPE_DIRECTORY" in (env or {})
        if words[1:] and words[1] == "-d":
            if "-S" in words and self.offers["static"] == "status":
                return 1, ""    # a control that ends with a status and says nothing
            if "-S" in words and not self.offers["static"]:
                return 0, NO_STATIC_ANSWER    # the release of the Spark: no daemon, and the status zero
            self.alive, self.static = True, "-S" in words
            return 0, ""
        asked = text.strip()
        self.asked.append(asked if mine else "system: " + asked)
        if not mine:
            return (0, "") if self.system_daemon else (1, "Cannot find MPS control daemon process")
        if not self.alive:
            return 1, "Cannot find MPS control daemon process"
        return 0, self.answer(asked.split())

    def answer(self, words):
        name, rest = words[0], words[1:]
        if name == "quit":
            self.alive = self.static = False
            self.percent, self.priority, self.servers, self.clients, self.partitions = 100.0, 0, {}, {}, {}
            return ""
        if name == "get_default_active_thread_percentage":
            return f"{self.percent:.1f}"
        if name == "set_default_active_thread_percentage":
            self.percent = float(rest[0])
            return ""
        if name == "get_active_thread_percentage":
            return f"{self.servers[int(rest[0])]:.1f}"
        if name == "set_active_thread_percentage":
            if float(rest[1]) <= self.servers[int(rest[0])] or self.offers["raises_server"]:
                self.servers[int(rest[0])] = float(rest[1])
            return ""
        if name == "get_default_client_priority":
            return str(self.priority) if self.offers["priorities"] else "Unrecognized command: get_default_client_priority"
        if name == "set_default_client_priority":
            if self.offers["priorities"] and self.offers["sets_priority"]:
                self.priority = int(rest[0])
            return ""
        if name == "get_server_list":
            return "".join(f"{pid}\n" for pid in self.servers)
        if name == "get_client_list":
            return "".join(f"{pid}\n" for pid, client in self.clients.items() if client["server"] == int(rest[0]))
        if not self.static:
            return f"Unrecognized command: {name}"
        if name == "sm_partition" and rest[0] == "add":
            identity = f"Dx{len(self.partitions) + 4}AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
            self.partitions[identity] = int(rest[2])
            return f"{UUID}/{identity}"
        if name == "sm_partition" and rest[0] == "rm":
            self.partitions.pop(rest[2], None)
            return ""
        if name == "lspart":
            used = sum(self.partitions.values())
            lines = ["GPU           Partition                             free    used    free  used  clients",
                     "                                                    chunk   chunk    SM    SM",
                     f"GPU-74d43ed3      -                                 {self.chunks - used}       {used}        "
                     f"{8 * (self.chunks - used)}    {8 * used}   -"]
            for identity, count in self.partitions.items():
                pids = [str(pid) for pid, client in self.clients.items() if client.get("partition") == identity]
                listed = "-" if not pids or self.offers["lists_clients"] == "dash" else \
                    ",".join(pids) if self.offers["lists_clients"] == "pids" else str(len(pids))
                lines.append(f"GPU-74d43ed3  {identity}  -       {count}        -     {8 * count}   {listed}")
            return "\n".join(lines)
        return f"Unrecognized command: {name}"

    # ---- what a launcher does with its processes
    def connect(self, pid, env):
        """A process creates its CUDA context: it is a client of the one server, with what the daemon gives it then."""
        if not self.alive or "CUDA_MPS_PIPE_DIRECTORY" not in env:
            self.clients[pid] = {"server": None, "sliced": True}
            return
        if not self.servers:
            self.servers[900] = self.percent
        limit = min(self.servers[900], float(env.get(gs.PERCENT_VARIABLE, 100)))
        priority = max(self.priority, int(env.get(gs.PRIORITY_VARIABLE, 0)))
        self.clients[pid] = {"server": 900, "percent": limit, "priority": priority, "sliced": False,
                             "partition": env.get(gs.PARTITION_VARIABLE, "/").partition("/")[2] or None}


def staged_inner(arm, sharing="mps", phase="first", load=4, sensor_env=None, producer_env=None):
    """The specification of an arm of the staged harness, as the driver hands it to the launcher."""
    def tail(role):
        return run_m1.process_spec(role, "obs_tail", ["obs_tail", "--socket", role], False, "3")

    sensor = run_m1.process_spec("sensor", "sense_host", ["sense_overlap", "--socket", "o3", "--window-phase", phase,
                                                          "--sensor-load", load], True, "4", sensor_env, "sensor.ready")
    receiver = run_m1.process_spec("producer", "pilot_ls", ["pilot_ls", "--plan", "plan.json"], True, "5-9", producer_env)
    feed = run_m1.process_spec("producer", "sense_feed", ["sense_feed", "--socket", "o3"], False, "0")
    made = {"tap_off": ("dsp_only", receiver, []), "capture_only": ("capture_only", receiver, [tail("o3"), tail("o2")]),
            "sensor_only": ("ai_only", feed, [sensor]), "concurrent": ("concurrent", receiver, [sensor, tail("o2")])}[arm]
    return run_m1.arm_spec(made[0], f"unit-{arm}", made[1], made[2], sharing)


def fake_receiver(control, calls):
    """A receiver whose launcher keeps the order of both launchers: the consumers, one reading, then the receiver."""
    def launch(inner, directory, daemon, host, base_env):
        calls.append(inner)
        pids, env = {}, lambda item: dict(daemon.env() if inner["sharing"] == "mps" else {}, **item["env"])
        for number, item in enumerate(inner["consumers"]):
            if item["cuda"]:
                pids[item["role"]] = 4242 + number
                control.connect(pids[item["role"]], env(item))
        if daemon is not None:
            daemon.inventory()
        if inner["producer"]["cuda"]:
            pids["producer"] = 4100
            control.connect(4100, env(inner["producer"]))
        return {"processes": [{"role": role, "kind": "sense_host" if role == "sensor" else "pilot_ls", "pid": pid,
                               "status": 0} for role, pid in pids.items()],
                "problems": [], "sharing": {"label": inner["sharing"], "verified": True}}

    return {"staged_harness": dict(run_sharing.RECEIVERS["staged_harness"], launch=launch)}


class Readback(unittest.TestCase):
    """An entry is set on the sensor's client, read back from the control interface, and blocked where it is not."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)
        self.record = gs.load_sharing(SHARING)

    def bench(self, **offers):
        control = Control(**offers)
        daemon = run_sharing.Daemon(control, self.scratch / "pipe", self.scratch / "log", base_env={"PATH": "/usr/bin"})
        return control, daemon, []

    def parameters(self, entry, **changes):
        return dict({key: value for key, value in self.record["entries"][entry].items() if key != "what"}, **changes)

    def launch(self, control, daemon, calls, entry, arm="concurrent", parameters=None):
        inner = staged_inner(arm, "time_slicing" if entry == "time_slicing" else "mps")
        spec = run_sharing.arm_spec("staged_harness", entry, parameters or self.parameters(entry), arm,
                                    {"window_phase": "first", "sensor_load": 4} if arm in gs.SENSOR_ARMS else None, inner)
        return run_sharing.launch(spec, self.scratch, daemon, control, {"PATH": "/usr/bin"}, fake_receiver(control, calls))

    def test_an_entry_whose_setting_does_not_read_back_is_a_blocked_cell_and_not_a_run(self):
        # A daemon that takes the command and keeps its default: the priority that was set does not read back.
        control, daemon, calls = self.bench(sets_priority=False)
        self.assertIsNone(daemon.open_cell("mps_priority", self.parameters("mps_priority")))
        made = self.launch(control, daemon, calls, "mps_priority")
        self.assertEqual((made["status"], made["launch"], calls), ("blocked", None, []))
        self.assertFalse(made["readback"]["ok"])
        self.assertIn("sensor_priority: the control interface was asked 'get_default_client_priority' and answered '0'",
                      made["readback"]["reason"])
        self.assertIn("where 1 was to read back", made["readback"]["reason"])
        self.assertEqual(control.clients, {})   # no process was started, and no default stands in for the entry
        # A release without client priorities is blocked when its cell is opened, with what it answered.
        control, daemon, calls = self.bench(priorities=False)
        refusal = daemon.open_cell("mps_priority", self.parameters("mps_priority"))
        self.assertIn("default_priority", refusal)
        self.assertIn("Unrecognized command: get_default_client_priority", refusal)
        # The same release runs mps_default: nothing of a priority is expected there.
        self.assertIsNone(daemon.open_cell("mps_default", {}))
        self.assertEqual(self.launch(control, daemon, calls, "mps_default")["status"], "launched")
        self.assertEqual(gs.blocked("mps_priority", refusal)["status"], "blocked")

    def test_mps_default_sets_nothing_and_reads_the_defaults(self):
        control, daemon, calls = self.bench()
        self.assertIsNone(daemon.open_cell("mps_default", {}))
        made = self.launch(control, daemon, calls, "mps_default")
        self.assertEqual((made["status"], made["readback"]), ("launched", {"ok": True, "reason": None}))
        self.assertEqual((made["sensor_environment"], made["receiver_environment"]), ({}, {}))
        self.assertFalse([word for word in control.asked if word.startswith(("set_", "sm_partition"))])
        self.assertEqual(control.clients[4242]["percent"], 100.0)
        self.assertEqual((control.clients[4242]["priority"], control.clients[4100]["priority"]), (0, 0))
        read = {item["step"]: item["value"] for item in made["daemon"]["cell_steps"]}
        self.assertEqual(read, {"default_percent": 100.0, "default_priority": 0})

    def test_mps_priority_is_set_for_the_sensor_and_taken_back_before_the_receiver(self):
        control, daemon, calls = self.bench()
        self.assertIsNone(daemon.open_cell("mps_priority", self.parameters("mps_priority")))
        made = self.launch(control, daemon, calls, "mps_priority")
        self.assertEqual(made["status"], "launched")
        # The sensor's client is below normal and the receiver normal.
        self.assertEqual((control.clients[4242]["priority"], control.clients[4100]["priority"]), (1, 0))
        self.assertEqual(made["sensor_environment"], {gs.PRIORITY_VARIABLE: "1"})
        self.assertNotIn(gs.PRIORITY_VARIABLE, calls[0]["producer"]["env"])
        self.assertEqual([item["step"] for item in made["daemon"]["steps"]],
                         ["sensor_priority_set", "sensor_priority", "receiver_priority_set", "receiver_priority"])
        self.assertEqual([item["value"] for item in made["daemon"]["steps"] if item["kind"] == "read"], [1, 0])
        self.assertEqual(control.priority, 0)
        # An arm without a sensor sets nothing, and reads that nothing is left of the arm before it.
        made = self.launch(control, daemon, calls, "mps_priority", "tap_off")
        self.assertEqual((made["status"], made["sensor_environment"]), ("launched", {}))
        self.assertFalse([item for item in made["daemon"]["steps"] if item["kind"] == "set"])

    def test_mps_thread_pct_limits_the_sensor_and_leaves_the_receiver_at_100(self):
        control, daemon, calls = self.bench()
        self.assertIsNone(daemon.open_cell("mps_thread_pct", self.parameters("mps_thread_pct")))
        made = self.launch(control, daemon, calls, "mps_thread_pct")
        self.assertEqual(made["status"], "launched", made["readback"])
        self.assertEqual((control.clients[4242]["percent"], control.clients[4100]["percent"]), (50.0, 100.0))
        self.assertEqual(made["sensor_environment"], {gs.PERCENT_VARIABLE: "50"})
        steps = [(item["step"], item["value"]) for item in made["daemon"]["steps"] if item["kind"] == "read"]
        self.assertEqual(steps, [("sensor_percent_default", 50.0), ("server_of_the_sensor", 1), ("percent_at_sensor", 50.0),
                                 ("receiver_percent", 100.0), ("receiver_percent_default", 100.0)])
        self.assertEqual((control.percent, control.servers), (100.0, {900: 100.0}))
        # The next launch of the cell finds the server of the first: it is limited for the sensor and raised again.
        made = self.launch(control, daemon, calls, "mps_thread_pct", "sensor_only")
        self.assertEqual(made["status"], "launched", made["readback"])
        self.assertEqual([item["step"] for item in made["daemon"]["steps"]][:2],
                         ["sensor_percent_server_set", "sensor_percent_server"])
        self.assertEqual((control.percent, control.servers), (100.0, {900: 100.0}))
        # A daemon that does not raise a server again would limit the receiver as well: no run of the entry.
        control, daemon, calls = self.bench(raises_server=False)
        daemon.open_cell("mps_thread_pct", self.parameters("mps_thread_pct"))
        made = self.launch(control, daemon, calls, "mps_thread_pct")
        self.assertEqual(made["status"], "not_read_back")
        self.assertIn("receiver_percent: the control interface was asked 'get_active_thread_percentage 900' and answered "
                      "'50.0'", made["readback"]["reason"])

    def test_mps_static_sm_gives_the_sensor_a_partition_that_the_table_lists_it_in(self):
        control, daemon, calls = self.bench()
        self.assertIsNone(daemon.open_cell("mps_static_sm", self.parameters("mps_static_sm")))
        self.assertTrue(control.static)
        partition = daemon.partitions["sensor"]
        self.assertEqual((partition["chunks"], partition["of"], partition["multiprocessors"]), (5, 10, 40))
        self.assertTrue(partition["id"].startswith(UUID + "/Dx4"))
        made = self.launch(control, daemon, calls, "mps_static_sm")
        self.assertEqual(made["status"], "launched", made["readback"])
        self.assertEqual(made["sensor_environment"], {gs.PARTITION_VARIABLE: partition["id"]})
        self.assertEqual(made["receiver_environment"], {})
        self.assertEqual((control.clients[4242]["partition"], control.clients[4100]["partition"]),
                         (partition["id"].partition("/")[2], None))
        steps = {item["step"]: item for item in made["daemon"]["steps"]}
        self.assertTrue(steps["sensor_in_its_partition"]["ok"])
        self.assertEqual((steps["sensor_named_in_its_partition"]["value"], steps["sensor_named_in_its_partition"]["text"]),
                         (True, "4242"))
        # The documentation does not say what the column of clients prints. A table that counts the clients of
        # a partition shows it in use as well: the sensor is the one CUDA process when the table is read.
        control, daemon, calls = self.bench(lists_clients="count")
        daemon.open_cell("mps_static_sm", self.parameters("mps_static_sm"))
        made = self.launch(control, daemon, calls, "mps_static_sm")
        self.assertEqual(made["status"], "launched", made["readback"])
        steps = {item["step"]: item for item in made["daemon"]["steps"]}
        self.assertEqual((steps["sensor_in_its_partition"]["value"], steps["sensor_named_in_its_partition"]["value"],
                          steps["sensor_named_in_its_partition"]["text"]), (True, False, "1"))
        # A table whose partition is not in use while the sensor runs is no read back.
        control, daemon, calls = self.bench(lists_clients="dash")
        daemon.open_cell("mps_static_sm", self.parameters("mps_static_sm"))
        made = self.launch(control, daemon, calls, "mps_static_sm")
        self.assertEqual(made["status"], "not_read_back")
        self.assertIn("sensor_in_its_partition", made["readback"]["reason"])
        # With the receiver complement it is given the chunks that the sensor's partition leaves.
        control, daemon, calls = self.bench()
        self.assertIsNone(daemon.open_cell("mps_static_sm", self.parameters("mps_static_sm", receiver="complement")))
        made = self.launch(control, daemon, calls, "mps_static_sm", parameters=self.parameters("mps_static_sm",
                                                                                               receiver="complement"))
        self.assertEqual(made["status"], "launched", made["readback"])
        self.assertEqual(daemon.partitions["receiver"]["chunks"], 5)
        self.assertEqual(made["receiver_environment"], {gs.PARTITION_VARIABLE: daemon.partitions["receiver"]["id"]})
        self.assertEqual(calls[0]["producer"]["env"], made["receiver_environment"])

    def test_a_release_without_static_partitioning_is_a_blocked_cell_with_what_it_answered(self):
        control, daemon, _ = self.bench(static=False)
        refusal = daemon.open_cell("mps_static_sm", self.parameters("mps_static_sm"))
        self.assertTrue(refusal.startswith("nvidia-cuda-mps-control -d -S ended with status 0 and started no daemon that "
                                           "answers within 10 s. It printed: Unrecognized option \\x00 | CUDA MPS Control "
                                           "for Linux/Unix/QNX. | Copyright (C) 2003 - 2025 NVIDIA Corporation. | This "
                                           "program allows multiple CUDA processes to share a single GPU context."), refusal)
        # The answer held a NUL byte and line breaks. The reason is one line of printable ASCII: it goes into a line
        # of a grade, which a gate reads with grep, and into a line of a summary.
        self.assertTrue(refusal.isascii() and refusal.isprintable(), refusal)
        self.assertFalse(control.alive)
        step = daemon.cell_steps[-1]
        self.assertEqual((step["step"], step["value"], step["expect"], step["ok"]), ("static_start", False, True, False))
        self.assertTrue(step["text"].isascii() and step["text"].isprintable())
        self.assertEqual(json.loads(json.dumps(gs.blocked("mps_static_sm", refusal)))["reason"], refusal)
        # A control that ends with a status is blocked with that status.
        control, daemon, _ = self.bench(static="status")
        self.assertEqual(daemon.open_cell("mps_static_sm", self.parameters("mps_static_sm")),
                         "nvidia-cuda-mps-control -d -S ended with status 1: ")
        control, daemon, _ = self.bench(static=False)
        daemon.open_cell("mps_static_sm", self.parameters("mps_static_sm"))
        # The sweep goes on: the next cell starts its own daemon.
        self.assertIsNone(daemon.open_cell("mps_default", {}))
        self.assertTrue(control.alive and not control.static)

    def test_time_slicing_starts_both_processes_outside_every_daemon(self):
        control, daemon, calls = self.bench()
        daemon.open_cell("mps_default", {})
        self.assertIsNone(daemon.open_cell("time_slicing", {}))
        self.assertFalse(control.alive)
        made = self.launch(control, daemon, calls, "time_slicing")
        self.assertEqual(made["status"], "launched", made["readback"])
        self.assertTrue(control.clients[4242]["sliced"] and control.clients[4100]["sliced"])
        self.assertEqual([item["step"] for item in made["daemon"]["cell_steps"]], ["daemon_stopped", "system_daemon"])
        # A daemon at the default location would take both processes as its clients: no arm would be time sliced.
        control, daemon, calls = self.bench(system_daemon=True)
        refusal = daemon.open_cell("time_slicing", {})
        self.assertIn("system_daemon", refusal)

    def test_every_cell_starts_from_its_own_state_and_the_default_state_is_read_back_after_the_sweep(self):
        control, daemon, calls = self.bench()
        daemon.open_cell("mps_thread_pct", self.parameters("mps_thread_pct"))
        self.launch(control, daemon, calls, "mps_thread_pct")
        self.assertEqual(control.servers, {900: 100.0})
        daemon.open_cell("mps_static_sm", self.parameters("mps_static_sm"))
        self.assertEqual((control.servers, control.static, len(control.partitions)), ({}, True, 1))
        # A launch under an entry that the daemon was not opened for is refused.
        with self.assertRaisesRegex(run_sharing.LaunchError, "open the cell first"):
            self.launch(control, daemon, calls, "mps_default")
        made = daemon.restore_default()
        self.assertTrue(made["ok"], made)
        self.assertEqual((control.alive, control.static, control.partitions, control.percent, control.priority),
                         (True, False, {}, 100.0, 0))
        self.assertEqual({item["step"]: item["value"] for item in made["steps"]},
                         {"default_percent": 100.0, "default_priority": 0, "no_client": 0})

    def test_a_launch_that_ends_before_the_receiver_takes_back_what_it_set(self):
        control, daemon, _ = self.bench()
        daemon.open_cell("mps_priority", self.parameters("mps_priority"))

        def never_ready(inner, directory, given, host, base_env):
            return {"processes": [{"role": "sensor", "kind": "sense_host", "pid": 4242, "status": None}],
                    "problems": ["the sensor process did not become ready"], "sharing": {"label": None}}

        spec = run_sharing.arm_spec("staged_harness", "mps_priority", self.parameters("mps_priority"), "concurrent",
                                    {"window_phase": "first", "sensor_load": 4}, staged_inner("concurrent"))
        made = run_sharing.launch(spec, self.scratch, daemon, control, {},
                                  {"staged_harness": dict(run_sharing.RECEIVERS["staged_harness"], launch=never_ready)})
        self.assertEqual(made["status"], "not_read_back")
        self.assertIn("before_the_receiver", made["readback"]["reason"])
        self.assertEqual(control.priority, 0)

    def test_what_the_control_interface_prints_is_read_strictly(self):
        self.assertEqual((gs.parse_percentage("100.0\n"), gs.parse_percentage("50"), gs.parse_percentage("0.0")),
                         (100.0, 50.0, None))
        self.assertIsNone(gs.parse_percentage("Unrecognized command: get_active_thread_percentage"))
        self.assertEqual((gs.parse_priority("0\n"), gs.parse_priority("1"), gs.parse_priority("2")), (0, 1, None))
        self.assertIsNone(gs.parse_priority("Cannot find MPS control daemon process"))
        self.assertEqual(gs.parse_partition(f"{UUID}/Dx4AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n"),
                         f"{UUID}/Dx4AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")
        self.assertIsNone(gs.parse_partition("Unrecognized command: sm_partition"))
        # The table of the documentation of MPS: one device of ten chunks with one partition of seven.
        table = gs.parse_lspart(
            "GPU           Partition                             free    used    free  used  clients\n"
            "                                                    chunk   chunk    SM    SM\n"
            "GPU-74d43ed3      -                                 3       7        24    56   -\n"
            "GPU-74d43ed3  Dx4AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA  -       7        -     56   -\n")
        self.assertEqual(table["devices"], [{"gpu": "GPU-74d43ed3", "free_chunks": 3, "used_chunks": 7, "free_sm": 24,
                                             "used_sm": 56, "clients": [], "clients_printed": "-", "in_use": False}])
        self.assertEqual((table["partitions"][0]["partition"], table["partitions"][0]["used_chunks"],
                          table["partitions"][0]["free_chunks"]), ("Dx4AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", 7, None))
        # That table shows the column of clients with a dash alone. Whatever else a release prints there is kept as
        # it is printed, and shows the partition in use: process identifiers, or a count that is not zero.
        row = "GPU-74d43ed3  Dx4AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA  -       7        -     56   "
        for printed, clients, in_use in (("4242, 4243", [4242, 4243], True), ("1", [1], True), ("yes", [], True),
                                         ("0", [0], False), ("-", [], False)):
            found = gs.parse_lspart(row + printed + "\n")["partitions"][0]
            self.assertEqual((found["clients_printed"], found["clients"], found["in_use"]), (printed, clients, in_use))
        self.assertIsNone(gs.parse_lspart("Unrecognized command: lspart"))
        # What is kept of an answer is one line of printable ASCII, and a value is parsed from the answer as it came.
        self.assertEqual(gs.printable("100.0\n"), "100.0")
        self.assertTrue(gs.printable(NO_STATIC_ANSWER).startswith("Unrecognized option \\x00 | CUDA MPS Control for "
                                                                 "Linux/Unix/QNX. | Copyright (C) 2003 - 2025 NVIDIA"))
        self.assertEqual(gs.printable("a\tb  c\r\nd \x1b[0m e\u00e9"), "a b c | d \\x1b[0m e\\xe9")
        made = gs.step("default_percent", "get_default_active_thread_percentage", 0, " 100.0\n", 100.0, 100.0)
        self.assertEqual((made["text"], made["ok"]), ("100.0", True))
        made = gs.step("static_start", "nvidia-cuda-mps-control -d -S", 0, NO_STATIC_ANSWER, False, True)
        self.assertTrue(made["text"].isascii() and made["text"].isprintable() and "\n" not in made["text"])
        self.assertIn("answered 'Unrecognized option \\\\x00 | CUDA MPS Control", gs.verdict([made])[1])
        self.assertEqual((gs.chunks_for(10, 50), gs.chunks_for(10, 1), gs.chunks_for(2, 99), gs.chunks_for(15, 50)),
                         (5, 1, 1, 8))
        with self.assertRaisesRegex(SharingError, "cannot be divided between two clients"):
            gs.chunks_for(1, 50)


# ---------------------------------------------------------------- the rules of a launch
class Launch(unittest.TestCase):
    """What a sharing-arm/v1 specification must hold before anything is asked or started."""

    def spec(self, entry="mps_default", arm="concurrent", inner=None, setting_=None, receiver="staged_harness",
             parameters=None):
        parameters = {} if parameters is None else parameters
        wanted = arm in gs.SENSOR_ARMS
        return {"schema": gs.ARM_SCHEMA, "receiver": receiver, "entry": entry, "parameters": parameters, "arm": arm,
                "setting": setting_ if setting_ is not None else ({"window_phase": "first", "sensor_load": 4} if wanted
                                                                  else None),
                "launch": inner or staged_inner(arm, "time_slicing" if entry == "time_slicing" else "mps")}

    def test_a_receiver_is_taken_by_name(self):
        self.assertEqual(tuple(run_sharing.RECEIVERS), gs.RECEIVERS)
        self.assertEqual(run_sharing.RECEIVERS["staged_harness"]["launcher"], "scripts/run_m1.py")
        self.assertEqual(run_sharing.RECEIVERS["du_gnb"]["launcher"], "scripts/run_du.py")
        for arm in gs.ARMS:
            run_sharing.check_spec(self.spec(arm=arm))
        with self.assertRaisesRegex(run_sharing.LaunchError, "a receiver is taken by name, staged_harness or du_gnb"):
            run_sharing.check_spec(self.spec(receiver="aerial_framework"))
        # Neither launcher was edited for this: each is called as it is, with the daemon of the cell.
        text = (ROOT / "scripts/run_sharing.py").read_text()
        self.assertIn("run_m1.launch(inner, directory, host, daemon if inner[\"sharing\"] == \"mps\" else None, base_env)",
                      text)
        self.assertIn("run_du.launch(inner, directory, mps=daemon if inner[\"sharing\"] == \"mps\" else None, host=host, "
                      "base_env=base_env)", text)

    def test_every_rule_of_a_launch_is_refused(self):
        concurrent = staged_inner("concurrent")
        for spec, said in (
                (self.spec(arm="warmup", inner=concurrent), "unknown arm"),
                (self.spec(entry="mps_mem_limit"), "unknown entry"),
                (self.spec(entry="mps_thread_pct", parameters={"sensor_percent": 50}), "names exactly sensor_percent"),
                (self.spec(arm="tap_off", inner=concurrent), "runs no sensor and names no overlap setting"),
                (self.spec(arm="concurrent", inner=staged_inner("capture_only")), "runs one sensor under an overlap"),
                (self.spec(arm="tap_off", setting_={"window_phase": "first", "sensor_load": 4}), "runs no sensor"),
                (self.spec(setting_={"window_phase": "second", "sensor_load": 4}), "--window-phase second --sensor-load 4"),
                (self.spec(setting_={"window_phase": "first", "sensor_load": 8}), "names no setting that its process was"),
                (self.spec(inner=staged_inner("concurrent", sensor_env={gs.PRIORITY_VARIABLE: "1"})),
                 "names CUDA_MPS_CLIENT_PRIORITY itself"),
                (self.spec(inner=staged_inner("concurrent", producer_env={gs.PARTITION_VARIABLE: "x/y"})),
                 "names CUDA_MPS_SM_PARTITION itself"),
                (self.spec(entry="time_slicing", inner=concurrent), "only time_slicing starts its processes outside"),
                (self.spec(inner=staged_inner("concurrent", "time_slicing")), "only time_slicing starts its processes")):
            with self.assertRaisesRegex(run_sharing.LaunchError, said):
                run_sharing.check_spec(spec)
        # The launcher of Sprint 4.1 already refuses a contention control on the receiver.
        with self.assertRaisesRegex(run_m1.LaunchError, "no arm reconfigures the receiver for the sensor"):
            staged_inner("concurrent", producer_env={gs.PRIORITY_VARIABLE: "1"})

    def test_the_gnb_of_record_is_launched_through_the_same_launcher(self):
        import run_du
        consumer = run_du.consumer_spec("sense_host", ["sense_overlap", "--window-phase", "third", "--sensor-load", 1], True,
                                        "consumer.ready")
        inner = run_du.arm_spec("concurrent", "du_gnb", "gnb.yml", "plan.json", "observer.json", consumer)
        spec = self.spec(inner=inner, receiver="du_gnb", setting_={"window_phase": "third", "sensor_load": 1})
        run_sharing.check_spec(spec)
        producer, sensors = run_sharing.RECEIVERS["du_gnb"]["processes"](inner)
        self.assertEqual((producer, len(sensors)), (None, 1))
        outside = run_du.arm_spec("concurrent", "du_gnb", "gnb.yml", "plan.json", "observer.json", consumer, "none")
        run_sharing.check_spec(self.spec(entry="time_slicing", inner=outside, receiver="du_gnb",
                                         setting_={"window_phase": "third", "sensor_load": 1}))
        # run_du.py takes its daemon once the consumer is ready and before the DU starts, as run_m1.py does.
        text = (ROOT / "scripts/run_du.py").read_text()
        self.assertLess(text.index("record[\"consumer_ready_s\"]"), text.index("base = mps.inventory()"))
        self.assertLess(text.index("base = mps.inventory()"), text.index("gnb = spawn(\"du\""))
        text = (ROOT / "scripts/run_m1.py").read_text()
        self.assertLess(text.index("for item in spec[\"consumers\"]:"), text.index("found = inventory()"))
        self.assertLess(text.index("found = inventory()"), text.index("producer, produced = start(spec[\"producer\"])"))


# ---------------------------------------------------------------- the output of sense_overlap
class Reader(unittest.TestCase):
    """submissions.jsonl and overlap.json, as the tool wrote them on the host twin."""

    @classmethod
    def setUpClass(cls):
        cls.runs = json.loads(FIXTURE.read_text())["runs"]

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def write(self, name, lines=None, report=None):
        where = self.scratch / f"{name}-{len(list(self.scratch.iterdir()))}"
        where.mkdir()
        run = self.runs[name]
        (where / gs.REPORT_FILE).write_text(json.dumps(report or run["report"]))
        (where / gs.SUBMISSIONS_FILE).write_text("".join(json.dumps(line) + "\n" for line in (lines or run["lines"])))
        return where

    def test_the_output_of_the_tool_verifies_and_names_both_slots_of_a_record(self):
        third, first = gs.open_overlap(self.write("third")), gs.open_overlap(self.write("first"))
        self.assertEqual((third.phase, third.load, len(third.lines), third.counts["windows"]), ("third", 2, 6, 3))
        self.assertEqual((first.phase, first.load, len(first.lines), first.counts["windows"]), ("first", 2, 4, 2))
        # In the phase of the demonstration the plan is shown every record under its own slot.
        self.assertEqual([(part["absolute_slot"], part["shown_slot"]) for part in third.lines[0]["contributing"]],
                         [(7, 7), (8, 8), (9, 9)])
        # A window that ends at the first slot of a burst: slots 8 and 9 and slot 7 of the next period, shown as one period.
        self.assertEqual([(part["absolute_slot"], part["shown_slot"]) for part in first.lines[0]["contributing"]],
                         [(8, 17), (9, 18), (17, 19)])
        self.assertEqual(first.counts["gap"], 1)   # the first record of an episode closes a window that holds no other
        self.assertEqual((gs.expected_windows(1, 3, 3, 2), gs.expected_windows(1, 3, 3, 0)), (3, 2))
        self.assertEqual([line["repeat"] for line in third.first()], [0, 0, 0])
        # The second submission of a window scores the bytes of the first.
        for one, two in zip(third.lines[0::2], third.lines[1::2]):
            self.assertEqual((one["window"], one["logit"]), (two["window"], two["logit"]))
            self.assertGreaterEqual(two["marks"]["t_submit_ns"], one["marks"]["t_decision_ns"])

    def test_a_line_with_the_label_load_only_that_reaches_a_detection_count_is_refused(self):
        third, first = gs.open_overlap(self.write("third")), gs.open_overlap(self.write("first"))
        self.assertEqual([line["label"] for line in third.lines], ["window", "load_only"] * 3)
        self.assertEqual({line["label"] for line in first.lines}, {"load_only"})
        with self.assertRaisesRegex(SharingError, "3 of 6 lines carry the label load_only"):
            gs.detection_count(third.lines)
        with self.assertRaisesRegex(SharingError, "is no input of a detection count"):
            gs.detection_count(first.first())
        made = gs.detection_count(third.first())
        self.assertEqual((made["scored"], made["present"] + made["absent"], made["not_scored"]), (3, 3, 0))

    def test_times_are_distributions_with_their_sample_count(self):
        third = gs.open_overlap(self.write("third"))
        times = gs.sensor_times(third.lines)
        self.assertEqual({name: made["samples"] for name, made in times.items()},
                         {"cusense_boundary": 3, "submission": 6, "on_device": 6, "window_busy": 3})
        # Under a load a window keeps the sensor for longer than its decision takes.
        self.assertGreater(times["window_busy"]["median_us"], times["cusense_boundary"]["median_us"])
        intervals = gs.submission_intervals(third.lines)
        self.assertEqual(len(intervals), 6)
        self.assertTrue(all(end > begin for begin, end in intervals))
        # The submissions of one sensor never overlap each other.
        self.assertEqual(gs.measure_overlap(intervals[0::2], intervals[1::2])["overlapping"], 0)

    def test_what_is_not_the_output_of_a_run_is_refused_with_what_it_holds(self):
        run = self.runs["third"]

        def lines(change):
            made = copy.deepcopy(run["lines"])
            change(made)
            return made

        def drop(made):
            del made[1]
            for number, line in enumerate(made):
                line["line"] = number

        for change, said in (
                (lambda made: made[1].update(label="window"), "carries the label window"),
                (lambda made: made[0].update(label="load_only"), "carries the label load_only"),
                (drop, "5 lines for 6 submissions"),
                (lambda made: made[3].update(repeat=0, label="window"), "the submissions of a window follow each other"),
                (lambda made: made[2]["contributing"][2].update(absolute_slot=27), "are no window that ends at the third"),
                (lambda made: made[2]["contributing"][0].update(shown_slot=18), "not the slots [7, 8, 9] of one period"),
                (lambda made: made[4]["marks"].update(t_engine_ns=0), "do not rise from the notification"),
                (lambda made: made[4].update(logit=None), "has the status ok and the logit None"),
                (lambda made: made[5].update(window_phase="first"), "is not a line of this run")):
            with self.assertRaisesRegex(SharingError, re.escape(said)):
                gs.open_overlap(self.write("third", lines(change)))
        with self.assertRaisesRegex(SharingError, "is no sense-overlap-report/v1 report of sense_overlap"):
            gs.open_overlap(self.write("third", report=dict(run["report"], schema="cusense-report/v1")))
        with self.assertRaisesRegex(SharingError, "holds no report of sense_overlap"):
            gs.open_overlap(self.scratch / "absent")
        # A line of another tool is named by the keys it holds.
        where = self.write("third")
        (where / gs.SUBMISSIONS_FILE).write_text(json.dumps({"schema": "cusense-decision/v1", "status": "ok"}) + "\n")
        with self.assertRaisesRegex(SharingError, "line 1 is no sense-overlap-submission/v1 line: it holds the keys schema"):
            gs.open_overlap(where)


# ---------------------------------------------------------------- the native core
class NativeCore(unittest.TestCase):
    """The two overlap factors, built on their own: C++17 and the headers of the core, no library of it and no CUDA."""

    @classmethod
    def setUpClass(cls):
        cls.missing = [tool for tool in ("cmake", "ctest", "c++") if shutil.which(tool) is None]
        if cls.missing:
            return
        cls.temporary = tempfile.TemporaryDirectory()
        cls.build = Path(cls.temporary.name) / "build"
        cls.log = ""
        for step in (["cmake", "-S", str(OVERLAP), "-B", str(cls.build)],
                     ["cmake", "--build", str(cls.build), "-j4", "--target", "overlap_core_test"]):
            done = subprocess.run(step, capture_output=True, text=True, check=False)
            cls.log += done.stdout + done.stderr
            if done.returncode != 0:
                cls.missing = None
                break

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "temporary", None):
            cls.temporary.cleanup()

    def setUp(self):
        if self.missing:
            self.skipTest("the overlap core needs " + ", ".join(self.missing))
        if self.missing is None:
            self.fail("the overlap core did not build on its own:\n" + self.log[-3000:])

    def test_the_core_builds_on_its_own_without_a_warning_and_links_nothing_of_the_sensing_core(self):
        self.assertNotIn("warning:", self.log)
        for name in ("overlap_core.h", "overlap_core.cpp", "tests/overlap_core_test.cpp"):
            self.assertNotRegex((OVERLAP / name).read_text(), r'#include\s+[<"](ocudu|cuda|Nv|torch|obs/ring)', name)
        # The sensor process is built only inside a build of the core: the directory alone holds no plan.
        self.assertFalse((self.build / "sense_overlap").exists())
        self.assertNotIn("sense_overlap.cpp", self.log)

    def test_every_case_of_the_two_factors_passes_in_the_native_unit_target(self):
        done = subprocess.run(["ctest", "--output-on-failure", "-R", "^overlap_core_"], cwd=self.build, capture_output=True,
                              text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr)
        passed = set(re.findall(r"Test +#\d+: (\S+) \.+ +Passed", done.stdout))
        self.assertEqual(passed, {f"overlap_core_{case}" for case in CORE_CASES})
        self.assertIn(f"100% tests passed, 0 tests failed out of {len(CORE_CASES)}", done.stdout)
        source = (OVERLAP / "tests/overlap_core_test.cpp").read_text()
        # The two factors of the card, each with the sentence that states it above its case.
        for sentence in ("A window of three consecutive uplink slots that ends at the first or the second slot of a",
                         "A load of four submits the plan four times per window, one submission behind the other, on",
                         "Only the first submission of a window in the phase of the demonstration is the decision of"):
            self.assertIn(sentence, source)
        # The double of the plan refuses a record whose sample times are not those of its slot, by the core's own rule.
        self.assertIn("sense::symbol_time_tc(MU, header.absolute_slot, DMRS[0])", source)
        self.assertIn("CHECK(first.plan.refused == 0 && first.plan.gaps == 1);", source)
        self.assertIn("CHECK(after == before);", source)   # nothing is allocated while records arrive


# ---------------------------------------------------------------- the tree
class Tree(unittest.TestCase):
    """What this step adds, and where it meets what was accepted."""

    def test_the_core_grew_by_a_directory_and_no_file_of_it_changed(self):
        baseline = json.loads((ROOT / "experiments/demo/baseline.json").read_text())["native"]
        wired = ("native/sense_core/CMakeLists.txt", "native/sense_core/README.md")
        for path, sha256 in baseline["files"].items():
            if path.startswith("native/sense_core/") and path not in wired:
                self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), sha256, path)
        # The build list and the README gained lines and lost none: every line of the baseline is there, in its order.
        for path in wired:
            lines = [hashlib.sha256(line.encode()).hexdigest()[:16] for line in (ROOT / path).read_text().split("\n")]
            position = 0
            for wanted in baseline["wirable"][path]:
                self.assertIn(wanted, lines[position:], f"{path} lost a line of the baseline")
                position = lines.index(wanted, position) + 1
        build = (CORE / "CMakeLists.txt").read_text()
        self.assertEqual(build.count("add_subdirectory(overlap)"), 1)
        self.assertTrue(build.rstrip().endswith("add_subdirectory(overlap)"))
        # sense_host is built from the files it was built from, and nothing of the demonstration links the directory.
        self.assertIn("add_executable(sense_host host/sense_host.cpp host/sensor_loop.cpp)", build)
        self.assertNotIn("overlap_core", build)
        self.assertNotIn("sense_overlap", build)

    def test_the_build_list_of_the_directory_runs_every_case_and_builds_the_sensor_inside_the_core_alone(self):
        text = (OVERLAP / "CMakeLists.txt").read_text()
        self.assertEqual(tuple(re.search(r"set\(OVERLAP_CORE_CASES ([^)]*)\)", text)[1].split()), CORE_CASES)
        for case in CORE_CASES:
            self.assertIn(f'{{"{case}", case_{case}}}', (OVERLAP / "tests/overlap_core_test.cpp").read_text())
        inside = text[text.index("if(TARGET sense_core)"):]
        self.assertIn("add_executable(sense_overlap sense_overlap.cpp)", inside)
        self.assertIn("target_link_libraries(sense_overlap PRIVATE overlap_core sense_core obs_ring)", inside)
        self.assertIn('RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"', inside)   # beside sense_host, where the driver looks
        self.assertIn("target_compile_definitions(sense_overlap PRIVATE SENSE_OVERLAP_CUDA)", inside)
        # On its own the directory builds the host-free core and its cases, and no process of the study.
        self.assertEqual(text.count("add_executable(sense_overlap "), 1)
        self.assertNotIn("add_executable(sense_overlap ", text[:text.index("if(TARGET sense_core)")])

    def test_the_sensor_of_the_study_changes_no_record_and_writes_no_decision_of_a_cusense_sensor(self):
        core, host = (OVERLAP / "overlap_core.cpp").read_text(), (OVERLAP / "sense_overlap.cpp").read_text()
        # The plan is shown a copy of the header: the record of the carrier is read and never written.
        self.assertIn("obs::record_header  header  = sense::read_header(view.record);", core)
        self.assertIn("offered.record = &place.header;", core)
        self.assertNotRegex(core, r"const_cast|memcpy\([^,]*view\.record")
        # A record whose sample times are not those of its own slot is left for the plan to refuse.
        self.assertIn("return false; // not the times of its own slot: the plan refuses the record as it is", core)
        # The carrier keeps the records of a window until its last submission has completed.
        self.assertLess(core.index("keep(decision, repeat);"), core.index("release(source);\n  return SENSE_OK;\n}\n\n"
                                                                          "sense_status sensor::run"))
        for name in ("decisions.jsonl", "cusense.json", "windows.jsonl"):
            self.assertNotIn(f'"/{name}"', host, name)
        self.assertIn('output_dir + "/submissions.jsonl"', host)
        self.assertIn('output_dir + "/overlap.json"', host)
        # The plan is created with the options that sense_host gives a timed run, and the window is that of the artifact.
        self.assertIn("sense_plan_create(artifact_dir.c_str(), &options, &plan)", host)
        self.assertIn('spec.object_at("window").array_at("slots_in_period")', host)
        self.assertIn("cudaDeviceGetAttribute(&found, cudaDevAttrMultiProcessorCount, ordinal)", host)
        # The labels and the schema are the ones the reader holds.
        header = (OVERLAP / "overlap_core.h").read_text()
        for name in (gs.SUBMISSION_SCHEMA, f'"{gs.LABEL_WINDOW}"', f'"{gs.LABEL_LOAD_ONLY}"'):
            self.assertIn(name, header)
        self.assertIn(f'"{gs.REPORT_SCHEMA}"', host)
        self.assertEqual(re.search(r"PHASES\[MAX_SLOTS\] = \{([^}]*)\}", core)[1].replace('"', "").split(", "),
                         list(gs.PHASES))
        self.assertIn(f"MAX_LOAD  = {gs.MAX_LOAD};", header)

    def test_files_are_ascii_and_do_not_name_the_project(self):
        name = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for relative in NEW_FILES:
            data = (ROOT / relative).read_bytes()
            self.assertTrue(data.isascii(), relative)
            if name and name.lower() != "ocudu-cuda-isac":
                self.assertNotIn(name.lower(), data.decode("ascii").lower(), relative)

    def test_no_shared_tool_of_the_demonstration_was_edited_for_the_step(self):
        baseline = json.loads((ROOT / "experiments/demo/baseline.json").read_text())
        for path in ("scripts/run_m1.py", "scripts/native_core.py", "src/ocudu_cuda_isac/episodes/mps_pacing.py",
                     "src/ocudu_cuda_isac/sensing/cusense.py"):
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), baseline["shared"][path], path)
        for path in ("configs/integration/mps_pacing.json", "experiments/demo/profile.json"):
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), baseline["frozen"][path], path)

    def test_the_gate_names_this_step(self):
        gate = json.loads((ROOT / "experiments/infocom_ws/gates/i05.json").read_text())
        self.assertEqual((gate["index"], gate["selector"], gate["tickets"]), ("I-05", "memory_paths", ["S5.5"]))
        # The two modules of the step, and those of the lean gate and of the suite list, which the acceptance of this
        # step changed: the gate no longer runs the demonstration suite unless it is asked to, and one test is deferred.
        self.assertEqual(gate["unit"], ["tests/unit/test_memory_paths.py", "tests/unit/test_memory_paths_driver.py",
                                        "tests/test_ws_gate.py", "tests/test_suites.py"])
        # The patch adds files to the sensing core: the gate rebuilds the core, and asks for built and deployed.
        self.assertTrue(gate["built"] and gate["deployed"] and gate["driver"]["holds_host"])
        commands = [re.sub(r" --run-dir \S+", "", " ".join(item["command"])) for item in gate["build"]]
        self.assertEqual(commands, ["{python} scripts/native_core.py build"])
        self.assertEqual(gate["accepts"], "BUILD ACCEPTED")
        self.assertEqual((gate["driver"]["script"], gate["driver"]["config"], gate["driver"]["check_config"]),
                         ("tests/integration/memory_paths.py", "configs/integration/memory_paths.json",
                          "configs/integration/memory_paths_check.json"))


if __name__ == "__main__":
    unittest.main()
