"""The sharing controls with forced overlap: registry, reader and reduction (workshop step I-05, selector memory_paths).

Workshop step I-05 is the pass of Sprint 5.5 that the workshop paper needs: the sharing controls
on the sensor's client, and the two factors that force a sensor to overlap a receiver on one
device. No memory path and no in-process cell. The native side is native/sense_core/overlap/: the
host-free core overlap_core and the sensor process sense_overlap. The launcher is
scripts/run_sharing.py. This module is what the Python side holds of it, on the standard library
alone:

  the record ws-sharing/v1 of experiments/infocom_ws/sharing/: the five entries of the axis
  gpu_sharing with the setting each puts on the sensor's client, and the two overlap factors;
  the cells of a launch and their pairs: a comparison changes one of gpu_sharing, window_phase and
  sensor_load, and the pair checker of protocol W refuses another;
  what each entry asks of the MPS control interface and what must read back: an entry whose
  setting does not read back is a blocked cell with that reason, and never a run under a silent
  default;
  the output of sense_overlap, submissions.jsonl and overlap.json, verified, with the rule of its
  labels: a line with the label load_only is refused by every detection count;
  the overlap, measured and not assumed: the fraction of submissions whose interval on the device
  intersects a decode interval, from the marks that both processes write on one monotonic clock.

Five entries. mps_default changes nothing. mps_priority puts the sensor's client below normal.
mps_thread_pct limits the active threads of the sensor's client. mps_static_sm gives the sensor a
static partition of the multiprocessors. time_slicing starts both processes outside the daemon.
Each is set on the sensor's client and never on the receiver.

Two factors, each varied alone. window_phase names the slot of a burst at which a window of
consecutive uplink slots ends: the last one in the demonstration, an earlier one so that the
submission of a window is followed by the decode of the next slot. sensor_load is how often the
plan is submitted per window. A cell is called a contention cell only where its measured overlap
is not zero.
"""

import json
import math
from pathlib import Path
import re

SHARING_SCHEMA = "ws-sharing/v1"
ARM_SCHEMA = "sharing-arm/v1"
LAUNCH_SCHEMA = "sharing-launch/v1"
MATRIX_SCHEMA = "sharing-matrix/v1"
SUBMISSION_SCHEMA = "sense-overlap-submission/v1"
REPORT_SCHEMA = "sense-overlap-report/v1"
SUBMISSIONS_FILE, REPORT_FILE = "submissions.jsonl", "overlap.json"
MATRIX_FILE = "sharing_matrix.json"
INDEX, FAMILY, SELECTOR, TOOL = "I-05", "F7", "memory_paths", "sense_overlap"
ENTRIES = ("mps_default", "mps_priority", "mps_thread_pct", "mps_static_sm", "time_slicing")
BASE_ENTRY = "mps_default"
FACTORS = ("window_phase", "sensor_load")
# The slot of a burst at which a window ends, as overlap_core.h names it.
PHASES = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
SENSOR_LOADS = (1, 2, 4, 8)
BASE_LOAD = 1
MAX_LOAD = 64
# The arms of a cell, as the cell list of protocol W names them, and the arm of Sprint 4.1 that runs each
# on the staged harness.
ARMS = ("tap_off", "capture_only", "sensor_only", "concurrent")
STAGED_ARMS = {"tap_off": "dsp_only", "capture_only": "capture_only", "sensor_only": "ai_only", "concurrent": "concurrent"}
SENSOR_ARMS = ("sensor_only", "concurrent")
RECEIVERS = ("staged_harness", "du_gnb")
LABEL_WINDOW, LABEL_LOAD_ONLY = "window", "load_only"
# The keys that a pair of the family may differ in, as the family F7 of protocol W lists them.
VARY = ("gpu_sharing", "factor.window_phase", "factor.sensor_load")
# The state of the MPS control daemon that the cells of an entry start from.
DAEMON_MODES = {"mps_default": "default", "mps_priority": "default", "mps_thread_pct": "default",
                "mps_static_sm": "static", "time_slicing": "stopped"}
PRIORITY_VARIABLE = "CUDA_MPS_CLIENT_PRIORITY"
PERCENT_VARIABLE = "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
PARTITION_VARIABLE = "CUDA_MPS_SM_PARTITION"
# What a client of an MPS server can be given through its environment. No receiver names one.
CLIENT_VARIABLES = (PRIORITY_VARIABLE, PERCENT_VARIABLE, PARTITION_VARIABLE)
ENTRY_FIELDS = {"mps_default": (), "mps_priority": ("sensor_priority", "receiver_priority"),
                "mps_thread_pct": ("sensor_percent", "receiver_percent"),
                "mps_static_sm": ("sensor_share_percent", "receiver"), "time_slicing": ()}
STATIC_RECEIVERS = ("unpartitioned", "complement")
SHARING_FIELDS = ("schema", "index", "family", "tickets", "decided", "receivers", "base", "entries", "factors", "arms",
                  "label_rule", "blocked_rule", "note")
STATUSES = ("ok", "invalid", "stale")
MARKS = ("t_ready_ns", "t_publish_ns", "t_notify_ns", "t_submit_ns", "t_ingest_ns", "t_kernels_ns", "t_engine_ns",
         "t_decision_ns")
UUID = re.compile(r"GPU-[0-9a-fA-F-]+")


class SharingError(ValueError):
    """A record of the sharing controls is refused, or an output does not verify. The message says why."""


# ---------------------------------------------------------------- the record of the entries and the factors
def base_phase(window_slots):
    """The phase of the demonstration: a window ends with the last slot of its burst."""
    if type(window_slots) is not int or not 1 <= window_slots <= len(PHASES):
        raise SharingError(f"a window holds 1 to {len(PHASES)} slots, not {window_slots!r}")
    return PHASES[window_slots - 1]


def check_setting(setting, window_slots=3):
    """One overlap setting: the slot of a burst at which a window ends, and the submissions per window."""
    if not isinstance(setting, dict) or set(setting) != set(FACTORS):
        raise SharingError("an overlap setting names exactly " + " and ".join(FACTORS))
    phase, load = setting["window_phase"], setting["sensor_load"]
    if phase not in PHASES[:window_slots]:
        raise SharingError(f"window_phase {phase!r} is none of " + ", ".join(PHASES[:window_slots])
                           + f": a window of {window_slots} slots ends at one of the first {window_slots} slots of a burst")
    if type(load) is not int or not 1 <= load <= MAX_LOAD:
        raise SharingError(f"sensor_load {load!r} is no count of submissions per window from 1 to {MAX_LOAD}")
    return setting


def setting_name(setting):
    return f"{setting['window_phase']}-x{setting['sensor_load']}"


def check_entry(name, parameters):
    """The setting that one entry puts on the sensor's client."""
    if name not in ENTRIES:
        raise SharingError(f"unknown entry {name!r} of gpu_sharing: " + ", ".join(ENTRIES))
    if not isinstance(parameters, dict) or set(parameters) - {"what"} != set(ENTRY_FIELDS[name]):
        raise SharingError(f"the entry {name} names exactly " + (", ".join(ENTRY_FIELDS[name]) or "no setting")
                           + ", and may say what it is")
    if name == "mps_priority":
        sensor, receiver = parameters["sensor_priority"], parameters["receiver_priority"]
        if sensor != 1 or receiver != 0 or type(sensor) is not int or type(receiver) is not int:
            raise SharingError("mps_priority puts the sensor's client at the priority 1, below normal, and leaves the "
                               "receiver at 0, normal: the two values an MPS server takes")
    elif name == "mps_thread_pct":
        sensor, receiver = parameters["sensor_percent"], parameters["receiver_percent"]
        if type(sensor) is not int or not 1 <= sensor <= 99 or receiver != 100 or type(receiver) is not int:
            raise SharingError("mps_thread_pct limits the sensor's client to 1 to 99 percent of the active threads and "
                               "leaves the receiver at 100")
    elif name == "mps_static_sm":
        share = parameters["sensor_share_percent"]
        if type(share) is not int or not 1 <= share <= 99 or parameters["receiver"] not in STATIC_RECEIVERS:
            raise SharingError("mps_static_sm gives the sensor a partition of 1 to 99 percent of the chunks, and its "
                               "receiver is one of " + ", ".join(STATIC_RECEIVERS))
    return parameters


def check_sharing(record, window_slots=3):
    """The record ws-sharing/v1. Raises SharingError with the rule that it breaks."""
    if not isinstance(record, dict) or set(record) != set(SHARING_FIELDS) or record["schema"] != SHARING_SCHEMA:
        raise SharingError(f"the sharing record is a {SHARING_SCHEMA} object with exactly " + ", ".join(SHARING_FIELDS))
    if record["index"] != INDEX or record["family"] != FAMILY:
        raise SharingError(f"the sharing record is of {INDEX} and of the family {FAMILY}")
    entries = record["entries"]
    if not isinstance(entries, dict) or tuple(entries) != ENTRIES:
        raise SharingError("entries names the five entries in their order: " + ", ".join(ENTRIES))
    for name, parameters in entries.items():
        check_entry(name, parameters)
    if record["receivers"] != list(RECEIVERS) or record["arms"] != list(ARMS):
        raise SharingError("receivers is " + ", ".join(RECEIVERS) + " and arms is " + ", ".join(ARMS))
    factors = record["factors"]
    if not isinstance(factors, dict) or set(factors) != set(FACTORS):
        raise SharingError("factors names exactly " + " and ".join(FACTORS))
    phases, loads = factors["window_phase"], factors["sensor_load"]
    wanted = base_phase(window_slots)
    if not isinstance(phases, list) or len(set(phases)) != len(phases) or not phases or phases[0] != wanted \
            or any(phase not in PHASES[:window_slots] for phase in phases):
        raise SharingError(f"window_phase lists {wanted} first, the phase of the demonstration, and then other slots "
                           f"of a burst of {window_slots}, each once")
    if not isinstance(loads, list) or loads != sorted(set(loads)) or not loads or loads[0] != BASE_LOAD \
            or any(type(load) is not int or load > MAX_LOAD for load in loads):
        raise SharingError(f"sensor_load lists rising counts from {BASE_LOAD} to at most {MAX_LOAD}")
    base = record["base"]
    if base != {"gpu_sharing": BASE_ENTRY, "window_phase": wanted, "sensor_load": BASE_LOAD}:
        raise SharingError(f"the base of every pair is {BASE_ENTRY} with the window of the demonstration, {wanted}, "
                           f"and one submission per window")
    return record


def load_sharing(path, window_slots=3):
    try:
        record = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise SharingError(f"cannot read the sharing record {path}: {error}") from None
    return check_sharing(record, window_slots)


def settings_of(record, window_slots=3):
    """Every overlap setting of a record: the phases by the loads."""
    return [check_setting({"window_phase": phase, "sensor_load": load}, window_slots)
            for phase in record["factors"]["window_phase"] for load in record["factors"]["sensor_load"]]


# ---------------------------------------------------------------- cells and pairs
def cell_of(base_cell, entry, setting, prefix):
    """One cell: the planned cell of the family at mps_default, with its entry and the two factors."""
    axes = dict(base_cell["run"]["axes"], gpu_sharing=entry)
    return {"id": f"{prefix}-{entry}-{setting_name(setting)}", "family": FAMILY,
            "run": {"schema": base_cell["run"]["schema"], "axes": axes},
            "factors": {"window_phase": setting["window_phase"], "sensor_load": setting["sensor_load"]}}


def cells_of(base_cell, entries, settings, prefix):
    made = [cell_of(base_cell, entry, setting, prefix) for entry in entries for setting in settings]
    if len({cell["id"] for cell in made}) != len(made):
        raise SharingError("two cells of a launch name the same entry and the same overlap setting")
    return made


def partner_of(cell, cells, record):
    """The cell that a cell is compared with, or None for the base of every pair.

    A cell of another entry than mps_default is compared with mps_default under its own overlap
    setting. A cell of mps_default is compared with the cell that differs in one factor: in its
    load where its load is not one, and otherwise in its phase.
    """
    base = record["base"]
    entry, phase, load = cell["run"]["axes"]["gpu_sharing"], cell["factors"]["window_phase"], cell["factors"]["sensor_load"]
    if entry != base["gpu_sharing"]:
        wanted = (base["gpu_sharing"], phase, load)
    elif load != base["sensor_load"]:
        wanted = (entry, phase, base["sensor_load"])
    elif phase != base["window_phase"]:
        wanted = (entry, base["window_phase"], load)
    else:
        return None
    for other in cells:
        if (other["run"]["axes"]["gpu_sharing"], other["factors"]["window_phase"], other["factors"]["sensor_load"]) == wanted:
            return other
    raise SharingError(f"the cell {cell['id']} has no cell to be compared with: the launch holds no cell of "
                       f"{wanted[0]} with the window phase {wanted[1]} and the load {wanted[2]}")


def check_pairs(cells, record, checker):
    """Every pair of a launch through the pair checker of protocol W. Returns [(cell, other, the one key)].

    checker is workshop.check_pair: it refuses a pair that differs in no key, in two, or in a key
    that the family does not vary.
    """
    pairs = []
    for cell in cells:
        other = partner_of(cell, cells, record)
        if other is not None:
            pairs.append((cell["id"], other["id"], checker(cell, other, list(VARY))))
    return pairs


# ---------------------------------------------------------------- what an entry asks of the MPS control interface
def parse_percentage(text):
    """The active thread percentage that the control interface printed, or None."""
    words = str(text).split()
    try:
        value = float(words[0]) if len(words) == 1 else None
    except ValueError:
        return None
    return value if value is not None and 0.0 < value <= 100.0 else None


def parse_priority(text):
    """The client priority that the control interface printed, or None."""
    words = str(text).split()
    return int(words[0]) if len(words) == 1 and words[0] in ("0", "1") else None


def parse_partition(text):
    """The partition that sm_partition add printed, as a client names it: <GPU UUID>/<partition>. Or None."""
    for word in str(text).split():
        device, slash, name = word.partition("/")
        if slash and UUID.fullmatch(device) and re.fullmatch(r"[A-Za-z0-9_+=-]{4,}", name):
            return word
    return None


def parse_lspart(text):
    """The table that lspart printed: the devices with their free and used chunks, and the partitions.

    A row is GPU, partition, free chunks, used chunks, free SMs, used SMs and the clients, and a
    cell without a value is a dash. The documentation of MPS shows the column of clients with a
    dash alone, so it is kept as it was printed: in_use says that it holds something else than a
    dash or a zero, and clients the numbers in it, which are process identifiers or a count.
    Returns {"devices": [...], "partitions": [...]}, or None where the text holds no row of a
    device.
    """
    def count(word):
        return int(word) if word.isdigit() else None

    devices, partitions = [], []
    for line in str(text).splitlines():
        words = line.split()
        if len(words) < 6 or not UUID.fullmatch(words[0]):
            continue
        printed = " ".join(words[6:])
        clients = [int(word) for word in re.findall(r"\d+", printed)]
        row = {"gpu": words[0], "free_chunks": count(words[2]), "used_chunks": count(words[3]),
               "free_sm": count(words[4]), "used_sm": count(words[5]), "clients": clients, "clients_printed": printed,
               "in_use": printed not in ("", "-", "0")}
        if words[1] == "-":
            devices.append(row)
        else:
            partitions.append(dict(row, partition=words[1]))
    return {"devices": devices, "partitions": partitions} if devices or partitions else None


def chunks_for(total_chunks, share_percent):
    """The chunks of a partition of a share of a device: at least one, and at least one left to the others."""
    if type(total_chunks) is not int or total_chunks < 2:
        raise SharingError(f"a device of {total_chunks!r} chunks cannot be divided between two clients")
    return min(total_chunks - 1, max(1, round(total_chunks * share_percent / 100.0)))


def printable(text):
    """What a tool printed, as one line of printable ASCII.

    The answer of a tool goes into a reason, and a reason into one line of a grade and of a
    summary. nvidia-cuda-mps-control answers an option it does not know with a NUL byte and its
    usage text over several lines (the gate of I-05, 2026-12-10): written as it came, that made
    the grade a binary file to grep, and none of its lines reached the summary. A run of white
    space is one space, a line break is " | ", and a character that is no printable ASCII is
    written as its escape, so that what was printed can still be read.
    """
    lines = [" ".join(line.split()) for line in str(text).splitlines()]
    joined = " | ".join(line for line in lines if line)
    return "".join(char if " " <= char <= "~" else "\\x%02x" % ord(char) if ord(char) < 256 else "\\u%04x" % ord(char)
                   for char in joined)


def step(name, command, status, text, value=None, expect=None, kind="read"):
    """One exchange with the control interface, as a record keeps it. A read with an expectation is ok or not."""
    made = {"step": name, "kind": kind, "command": command, "status": status, "text": printable(text)[:600],
            "value": value, "expect": expect, "ok": None}
    if kind == "read" and expect is not None:
        made["ok"] = status == 0 and value == expect
    return made


def verdict(steps):
    """Whether everything that was asked read back: (True, None), or (False, the first read that did not).

    A cell whose setting does not read back is a blocked cell, and its reason is this text.
    """
    for item in steps:
        if item["ok"] is False:
            return False, (f"{item['step']}: the control interface was asked {item['command']!r} and answered "
                           f"{item['text'][:200]!r} with status {item['status']}, where {item['expect']!r} was to read back")
    return True, None


def sensor_environment(entry, parameters, partition=None):
    """What the sensor's client gains in its environment under an entry. The receiver gains nothing of it."""
    if entry == "mps_priority":
        return {PRIORITY_VARIABLE: str(parameters["sensor_priority"])}
    if entry == "mps_thread_pct":
        return {PERCENT_VARIABLE: str(parameters["sensor_percent"])}
    if entry == "mps_static_sm":
        if not partition:
            raise SharingError("mps_static_sm names the partition of the sensor: none was created")
        return {PARTITION_VARIABLE: partition}
    return {}


def blocked(entry, reason, steps=()):
    """A cell that the installed release or the device does not offer: it is no run."""
    return {"entry": entry, "status": "blocked", "reason": reason, "steps": list(steps)}


# ---------------------------------------------------------------- the overlap, measured
def overlap_ns(first, second):
    """For how long two intervals on one clock intersect. Intervals that only touch do not."""
    return max(0, min(first[1], second[1]) - max(first[0], second[0]))


def measure_overlap(decodes, submissions):
    """The measured overlap of the submissions of a sensor with the decodes of a receiver.

    decodes and submissions are lists of (start, end) in nanoseconds on one monotonic clock: a
    decode from its start to its callback, a submission from its submission to the completion of
    its engine. Returns the fraction of submissions whose interval intersects a decode interval,
    with its counts, how long each overlapping submission shared the device, and how many decodes
    were met. A cell is a contention cell only where the fraction is not zero.
    """
    radio = sorted((int(begin), int(end)) for begin, end in decodes)
    sensor = sorted((int(begin), int(end)) for begin, end in submissions)
    if any(end < begin for begin, end in radio + sensor):
        raise SharingError("an interval ends before it begins: the marks of a launch are on one monotonic clock")
    shared, met, position = [], set(), 0
    for begin, end in sensor:
        while position < len(radio) and radio[position][1] <= begin:
            position += 1
        index, total = position, 0
        while index < len(radio) and radio[index][0] < end:
            common = overlap_ns((begin, end), radio[index])
            if common > 0:
                total += common
                met.add(index)
            index += 1
        if total > 0:
            shared.append(total / 1000.0)
    count = len(sensor)
    return {"submissions": count, "overlapping": len(shared), "fraction": len(shared) / count if count else None,
            "decodes": len(radio), "decodes_met": len(met), "shared_us": distribution(shared),
            "contention_cell": bool(shared),
            "rule": "a submission overlaps where its interval on the device, from its submission to the completion of its "
                    "engine, intersects the interval of a decode, from its start to its callback, on the host's "
                    "monotonic clock"}


def nearest_rank(values, share):
    ordered = sorted(values)
    return ordered[max(1, math.ceil(share * len(ordered))) - 1] if ordered else None


def distribution(values_us):
    """A list of durations in microseconds as its sample count, its median, its tails and its extremes."""
    values = [float(value) for value in values_us]
    made = {"samples": len(values), "median_us": None, "p99_us": None, "mean_us": None, "shortest_us": None,
            "longest_us": None}
    if values:
        made.update(median_us=round(nearest_rank(values, 0.5), 3), p99_us=round(nearest_rank(values, 0.99), 3),
                    mean_us=round(sum(values) / len(values), 3), shortest_us=round(min(values), 3),
                    longest_us=round(max(values), 3))
    return made


# ---------------------------------------------------------------- the output of sense_overlap
def _read_lines(path, schema):
    try:
        text = Path(path).read_text(encoding="ascii")
    except (OSError, ValueError) as error:
        raise SharingError(f"cannot read {path}: {error}") from None
    lines = []
    for number, row in enumerate(text.splitlines(), 1):
        try:
            line = json.loads(row)
        except ValueError as error:
            raise SharingError(f"{Path(path).name} line {number} is no JSON object: {error}") from None
        if not isinstance(line, dict) or line.get("schema") != schema:
            holds = "the keys " + ", ".join(sorted(line)[:8]) if isinstance(line, dict) else "no object"
            raise SharingError(f"{Path(path).name} line {number} is no {schema} line: it holds {holds}")
        lines.append(line)
    return lines


class OverlapRun:
    """The verified output of one run of sense_overlap: its report and one line per submission of the plan."""

    def __init__(self, directory):
        self.directory = Path(directory)
        try:
            self.report = json.loads((self.directory / REPORT_FILE).read_text(encoding="ascii"))
        except (OSError, ValueError) as error:
            raise SharingError(f"{self.directory} holds no report of {TOOL}: {error}") from None
        if not isinstance(self.report, dict) or self.report.get("schema") != REPORT_SCHEMA or self.report.get("tool") != TOOL:
            raise SharingError(f"{REPORT_FILE} is no {REPORT_SCHEMA} report of {TOOL}: it names the schema "
                               f"{self.report.get('schema') if isinstance(self.report, dict) else None!r}")
        self.lines = _read_lines(self.directory / SUBMISSIONS_FILE, SUBMISSION_SCHEMA)
        self.phase, self.load = self.report["window_phase"], self.report["sensor_load"]
        self.window, self.counts = self.report["window"], self.report["counts"]
        problems = self.violations()
        if problems:
            raise SharingError(f"the output of {TOOL} in {self.directory.name} does not verify, {len(problems)} "
                               f"violation(s), first: {problems[0]}")

    def violations(self):
        """Why the lines are not the lines of their report, as a list of texts. An empty list: they are."""
        found, window, counts = [], self.window, self.counts
        slots, period, need = window["slots"], window["period_slots"], len(window["slots"])
        moved = window["shift_uplink_slots"] != 0
        if PHASES[window["ends_at"]] != self.phase or window["shift_uplink_slots"] != need - 1 - window["ends_at"]:
            found.append(f"the report names the phase {self.phase} and a window that ends at slot {window['ends_at']} of "
                         f"a burst with a shift of {window['shift_uplink_slots']}")
        if not (len(self.lines) == counts["lines"] == counts["submissions"] == self.report["files"][SUBMISSIONS_FILE]):
            found.append(f"{len(self.lines)} lines for {counts['submissions']} submissions and {counts['lines']} lines of "
                         "the report")
        if counts["submissions"] != counts["windows"] + counts["repeats"]:
            found.append(f"{counts['submissions']} submissions are not {counts['windows']} windows and "
                         f"{counts['repeats']} repeats")
        if counts["windows"] * self.load != counts["submissions"] + counts["repeats_cut"]:
            found.append(f"{counts['windows']} windows under a load of {self.load} are not {counts['submissions']} "
                         f"submissions and {counts['repeats_cut']} that were cut")
        last, before = None, None
        for number, line in enumerate(self.lines):
            where = f"line {number}"
            try:
                marks, parts = line["marks"], line["contributing"]
                if line["line"] != number or line["window_phase"] != self.phase or line["of"] != self.load \
                        or line["status"] not in STATUSES or set(marks) != set(MARKS):
                    found.append(f"{where} is not a line of this run: line {line['line']}, phase {line['window_phase']}, "
                                 f"load {line['of']}, status {line['status']}")
                    continue
                decides = not moved and line["repeat"] == 0
                if line["label"] != (LABEL_WINDOW if decides else LABEL_LOAD_ONLY):
                    found.append(f"{where} carries the label {line['label']}: only the first submission of a window in "
                                 "the phase of the demonstration is the decision of that window")
                expected = (0, 0) if last is None else (last[0], last[1] + 1) if line["window"] == last[0] else \
                    (last[0] + 1, 0)
                if (line["window"], line["repeat"]) != expected or line["repeat"] >= self.load:
                    found.append(f"{where} is submission {line['repeat']} of window {line['window']}, behind "
                                 f"{last}: the submissions of a window follow each other from 0")
                last = (line["window"], line["repeat"])
                if len(parts) != need:
                    found.append(f"{where} names {len(parts)} records, and a window holds {need}")
                    continue
                true_slots = [part["absolute_slot"] for part in parts]
                shown_slots = [part["shown_slot"] for part in parts]
                if [slot % period for slot in shown_slots] != slots or len({slot // period for slot in shown_slots}) != 1:
                    found.append(f"{where}: the plan was shown the slots {shown_slots}, which are not the slots {slots} "
                                 "of one period")
                if true_slots[-1] % period != slots[window["ends_at"]] or (not moved and true_slots != shown_slots) \
                        or any(slot % period not in slots for slot in true_slots) \
                        or any(b <= a for a, b in zip(true_slots, true_slots[1:])):
                    found.append(f"{where}: the records lie in the slots {true_slots}, which are no window that ends at "
                                 f"the {self.phase} slot of a burst")
                if line["status"] != "stale" and not (marks["t_submit_ns"] <= marks["t_engine_ns"] <= marks["t_decision_ns"]
                                                      and marks["t_notify_ns"] <= marks["t_submit_ns"]):
                    found.append(f"{where}: its marks do not rise from the notification to the decision")
                if before is not None and marks["t_submit_ns"] < before:
                    found.append(f"{where} was submitted before the decision of the line before it")
                before = marks["t_decision_ns"]
                if (line["status"] == "ok") != (line["logit"] is not None):
                    found.append(f"{where} has the status {line['status']} and the logit {line['logit']!r}")
            except (KeyError, TypeError, IndexError) as error:
                found.append(f"{where} lacks {error!r}: it holds the keys " + ", ".join(sorted(line)))
        windows = len({line["window"] for line in self.lines if isinstance(line.get("window"), int)})
        if windows != counts["windows"]:
            found.append(f"the lines hold {windows} windows and the report {counts['windows']}")
        return found

    def first(self):
        """The first submission of every window: the one the cuSense boundary is read from."""
        return [line for line in self.lines if line["repeat"] == 0]


def open_overlap(directory):
    return OverlapRun(directory)


def detection_count(lines):
    """Present and absent decisions of the lines of a sensor. A line with the label load_only is refused.

    A line of sense_overlap is the decision of a window only where its window is the one of the
    demonstration and it is the first submission of it. Every other line states what the sensor
    costs and nothing about detection.
    """
    wrong = [line for line in lines if line.get("label") != LABEL_WINDOW]
    if wrong:
        raise SharingError(f"{len(wrong)} of {len(lines)} lines carry the label {wrong[0].get('label')}: such a line "
                           "is no input of a detection count")
    scored = [line for line in lines if line["status"] == "ok"]
    present = sum(bool(line["present"]) for line in scored)
    return {"scored": len(scored), "present": present, "absent": len(scored) - present,
            "not_scored": len(lines) - len(scored)}


def submission_intervals(lines):
    """The interval of every submission on the device: from its submission to the completion of its engine."""
    return [(line["marks"]["t_submit_ns"], line["marks"]["t_engine_ns"]) for line in lines if line["status"] != "stale"]


def sensor_times(lines):
    """The times of a sensor under an overlap setting, as distributions and never as a grade.

    cusense_boundary is the time from the notification of the last record of a window to the
    decision of its first submission: the latency of the sensor, under whatever load follows.
    submission is the time of every submission, from its submission to its decision. window_busy
    is the time from the notification to the decision of the last submission of the window: for
    how long the sensor works on a window under its load.
    """
    ran = [line for line in lines if line["status"] != "stale"]
    first = [line for line in ran if line["repeat"] == 0]
    last = {}
    for line in ran:
        last[line["window"]] = line
    notified = {line["window"]: line["marks"]["t_notify_ns"] for line in first}
    return {"cusense_boundary": distribution((line["marks"]["t_decision_ns"] - line["marks"]["t_notify_ns"]) / 1000.0
                                             for line in first),
            "submission": distribution((line["marks"]["t_decision_ns"] - line["marks"]["t_submit_ns"]) / 1000.0
                                       for line in ran),
            "on_device": distribution((line["marks"]["t_engine_ns"] - line["marks"]["t_submit_ns"]) / 1000.0
                                      for line in ran),
            "window_busy": distribution((line["marks"]["t_decision_ns"] - notified[window]) / 1000.0
                                        for window, line in last.items() if window in notified)}


def expected_windows(episodes, periods, window_slots, ends_at):
    """How many complete windows a sensor finds in episodes of whole bursts.

    In the phase of the demonstration every period is a window. In an earlier phase the first
    record of an episode closes a window that holds no other record, and the last records of an
    episode fill a window that never ends: one window less per episode.
    """
    return episodes * (periods if ends_at == window_slots - 1 else max(0, periods - 1))
