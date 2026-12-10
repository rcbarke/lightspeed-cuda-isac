#!/usr/bin/env python3
"""Workshop step I-05 integration driver (selector memory_paths): the sharing controls with forced overlap.

A pass of Sprint 5.5: the sharing controls on the sensor's client and the two factors that force
a sensor to overlap a receiver. No memory path and no in-process cell. The receiver is the staged
harness of Sprint 4.1, pilot_ls on its paced plan, and the sensor is sense_overlap, the sensor
host of the study, with the artifact and the engine of the demonstration. The launcher is
scripts/run_sharing.py, which drives the arms of scripts/run_m1.py under one entry of gpu_sharing.
The accepted driver of Sprint 4.1 is loaded as it is and not edited: its cases check the builds
and the runs of record and write the plans of one offered schedule.

  build         the adapter and the sensing core verify against their receipts, the core holds the
                files of this step, and sense_overlap names the sources of that core
  control       the accepted Sprint 3.6 run with its engine, the Sprint 3.5 run with its artifact,
                and the validation entries that every arm replays: the accepted driver's case
  cells         the sharing record, the cells of this launch and their pairs: each pair differs
                in one of gpu_sharing, window_phase and sensor_load
  schedule      one replay plan and one offered schedule for every arm: the accepted driver's case
  <entry>       one case per entry of gpu_sharing. Every cell of it starts from its own state of
                the MPS daemon and runs its own arms on the one schedule: a warm-up that is no
                sample, tap_off, capture_only, sensor_only and concurrent, with the setting read
                back in each. An entry that does not read back is a blocked cell with its reason,
                and nothing runs under it
  parity        sense_overlap with the window of the demonstration and one submission per window
                gives the logit of sense_host on the same records
  restore       the default state of the daemon, read back after the sweep
  record        sharing_matrix.json: for each cell the setting read back, the measured overlap,
                the PUSCH service time and the sensor's latency with their sample counts, the
                decodes against the arm with the tap off, and the blocked cells

    python tests/integration/memory_paths.py --config configs/integration/memory_paths.json --plan
    python tests/integration/memory_paths.py --config configs/integration/memory_paths.json \\
        --output-dir results/runs/i05-spark-001/memory_paths

--plan resolves the configuration, the sharing record, the cells with their pairs and the inputs
by hash, says which builds and runs of record this host holds, and launches nothing. This is a
build acceptance: every time is recorded as its distribution and none is graded. A cell is called
a contention cell only where its measured overlap is not zero.
"""

import argparse
import contextlib
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shlex
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402
from ocudu_cuda_isac.episodes.gpu_sharing import SharingError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop  # noqa: E402
from ocudu_cuda_isac.evaluation.workshop import WorkshopError  # noqa: E402
import native_adapter  # noqa: E402
import native_core  # noqa: E402
import run_m1  # noqa: E402
import run_sharing  # noqa: E402

INDEX, SELECTOR = gs.INDEX, gs.SELECTOR
CONFIG_SCHEMA = "integration-config/memory_paths/v1"
GRADE_SCHEMA = "integration-grade/memory_paths/v1"
CONFIG_FIELDS = ("schema", "selector", "index", "receiver", "cell", "sharing", "base_cell", "pacing_driver",
                 "pacing_config", "pacing_overrides", "s36_run", "launch", "warmup", "record_bytes", "expect")
OVERRIDES = ("episodes", "repetitions", "warmup", "sensor", "time_slicing_control", "timeouts")
FIXED_CASES = ("build", "control", "cells", "schedule")
CLOSING_CASES = ("parity", "restore", "record")
STUDY_FILES = ("overlap/CMakeLists.txt", "overlap/overlap_core.h", "overlap/overlap_core.cpp", "overlap/sense_overlap.cpp",
               "overlap/tests/overlap_core_test.cpp")
ACCEPTED_NAMES = ("load_config", "Setup", "Arm", "build_spec", "execute", "run_build", "run_control", "run_schedule")
CELLS_FILE, PROTOCOL_FILE = "experiments/infocom_ws/cells.jsonl", "experiments/infocom_ws/protocol.json"


class ConfigError(ValueError):
    """The configuration or the run setup is unusable. Nothing was graded."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")


def git_commit():
    return run_m1.Host().run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], timeout=30)[1].strip() or None


class Grade:
    """Collects the checks of the run and prints each as it is made.

    The summary of a gate holds 80 lines, and this run has a line for every cell. The checks of a
    case that an accepted driver runs are therefore kept one by one in the grade and said in one
    line: accepted() folds them. A check that fails is never folded: its line is printed whole.
    """

    def __init__(self):
        self.results, self.lines, self.notes = [], [], []
        self._folded = None

    def _line(self, kind, said):
        """One line of the grade: its kind, two spaces, and what is said, as one line of printable ASCII.

        Whatever a tool printed into a reason, the line stays one line of text: the gate reads this
        file with grep, and a NUL byte in one line took every line of the grade of I-05 out of its
        summary (2026-12-10).
        """
        text = f"{kind}  {gs.printable(said)}"
        self.lines.append(text)
        print(text, flush=True)

    def check(self, case, name, passed, detail):
        detail = gs.printable(detail)
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        if passed and self._folded is not None:
            self._folded.append(name)
            return True
        self._line("PASS" if passed else "FAIL", f"{INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, text):
        if self._folded is not None:
            self.notes.append({"case": case, "note": gs.printable(text)})
            return
        self._line("NOTE", f"{INDEX} {case} {text}")

    @contextlib.contextmanager
    def accepted(self, case, what):
        """The checks of one case of an accepted driver: each in the grade with its detail, one line for those that passed."""
        self._folded, before = [], len(self.results)
        try:
            yield
        finally:
            names, self._folded = self._folded, None
            total = len(self.results) - before
            if names:
                self._line("PASS", f"{INDEX} {case} accepted case: {len(names)} of {total} checks of {what} passed, "
                                   f"{', '.join(names)}: each is in grade.json with its detail, and its notes beside them")


def load_driver(path):
    """The accepted driver of Sprint 4.1, loaded as it is: its cases prepare the controls and the one schedule."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"the accepted driver {path} is not a file")
    spec = importlib.util.spec_from_file_location("mps_pacing_accepted_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ACCEPTED_NAMES:
        if not callable(getattr(module, name, None)):
            raise ConfigError(f"the accepted driver {path.name} has no {name}: this step runs its cases as they are")
    return module


def load_config(path):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the configuration: {error}") from None
    if not isinstance(config, dict) or set(config) != set(CONFIG_FIELDS) or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX:
        raise ConfigError(f"the configuration must be a {CONFIG_SCHEMA} object of {INDEX} for the selector {SELECTOR}")
    if config["receiver"] != "staged_harness":
        raise ConfigError("this step launches the receiver staged_harness: the gNB of record, du_gnb, is launched by "
                          "I-11 through the same launcher")
    launch = config["launch"]
    if not isinstance(launch, dict) or tuple(launch) != gs.ENTRIES:
        raise ConfigError("launch names the five entries of gpu_sharing in their order, each with its overlap settings: "
                          + ", ".join(gs.ENTRIES))
    for entry, settings in launch.items():
        if not isinstance(settings, list) or not settings or any(not isinstance(item, list) or len(item) != 2
                                                                 for item in settings) \
                or len({tuple(item) for item in settings}) != len(settings):
            raise ConfigError(f"launch.{entry} lists its overlap settings as pairs of a window phase and a load, each once")
    overrides = config["pacing_overrides"]
    if not isinstance(overrides, dict) or set(overrides) - set(OVERRIDES):
        raise ConfigError("pacing_overrides changes only " + ", ".join(OVERRIDES) + " of the accepted configuration: the "
                          "pacing, the rings, the estimate and the CPU sets are those of Sprint 4.1")
    if type(config["warmup"]) is not int or config["warmup"] < 0 or type(config["record_bytes"]) is not int \
            or config["record_bytes"] < 32768:
        raise ConfigError("warmup is a count of launches that are no sample, and record_bytes is from 32768")
    expect = config["expect"]
    if not isinstance(expect, dict) or set(expect) != {"min_window_share", "parity_logit_tolerance"} \
            or not 0 < expect["min_window_share"] <= 1 or not 0 <= expect["parity_logit_tolerance"] <= 1e-3:
        raise ConfigError("expect requires exactly min_window_share, a share up to 1, and parity_logit_tolerance, at "
                          "most 1e-3")
    return config


def merged(accepted, overrides):
    """The accepted configuration with what this step changes of it. A nested object is changed key by key."""
    made = copy.deepcopy(accepted)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(made.get(key), dict):
            made[key] = dict(made[key], **value)
        else:
            made[key] = value
    return made


def setting_of(item):
    return {"window_phase": item[0], "sensor_load": item[1]}


def resolve(config, directory=None):
    """The inputs of a run that need no build: the accepted driver and its configuration, the record, the cells, the pairs."""
    driver = load_driver(ROOT / config["pacing_driver"])
    try:
        accepted_config = json.loads((ROOT / config["pacing_config"]).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read the accepted configuration {config['pacing_config']}: {error}") from None
    pacing = merged(accepted_config, config["pacing_overrides"])
    # The configuration of the accepted driver is checked by that driver, from a file of this run.
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(directory or scratch) / "pacing-config.json"
        write_json(path, pacing)
        try:
            pacing = driver.load_config(path)
        except driver.ConfigError as error:
            raise ConfigError(f"the accepted driver refuses the configuration of this step: {error}") from None
    profile_path = ROOT / "configs" / "cells" / f"{config['cell']}.json"
    try:
        profile = json.loads(profile_path.read_text(encoding="ascii"))
        slots = profile["tdd"]["ul_slots"]
    except (OSError, ValueError, KeyError) as error:
        raise ConfigError(f"the cell {config['cell']} is not registered: {error}") from None
    try:
        record = gs.load_sharing(ROOT / config["sharing"], len(slots))
        launch = {entry: [gs.check_setting(setting_of(item), len(slots)) for item in settings]
                  for entry, settings in config["launch"].items()}
        offered = gs.settings_of(record, len(slots))
        for entry, settings in launch.items():
            for setting in settings:
                if setting not in offered:
                    raise ConfigError(f"launch.{entry} names the overlap setting {gs.setting_name(setting)}, and the "
                                      f"record {config['sharing']} holds the window phases "
                                      f"{record['factors']['window_phase']} and the loads {record['factors']['sensor_load']}")
        cells = workshop.load_cells(ROOT / CELLS_FILE)
        protocol = workshop.load_json(ROOT / PROTOCOL_FILE)
        base = next((cell for cell in cells if cell["id"] == config["base_cell"]), None)
        if base is None or base["family"] != gs.FAMILY or base["cell_profile"] != config["cell"] \
                or base["run"]["axes"]["gpu_sharing"] != gs.BASE_ENTRY or base["run"]["axes"]["split"] != config["receiver"]:
            raise ConfigError(f"base_cell names the planned cell of the family {gs.FAMILY} at {config['cell']} with the "
                              f"entry {gs.BASE_ENTRY} on the {config['receiver']}: {config['base_cell']} is not it")
        family = workshop.families_of(protocol)[gs.FAMILY]
        if sorted(family["vary"]) != sorted(gs.VARY):
            raise ConfigError(f"the family {gs.FAMILY} of the protocol varies {family['vary']}, and this step "
                              f"{list(gs.VARY)}")
        prefix = config["base_cell"].rsplit("-" + gs.BASE_ENTRY, 1)[0]
        made = [cell for entry, settings in launch.items() for cell in gs.cells_of(base, [entry], settings, prefix)]
        if launch[gs.BASE_ENTRY][0] != {key: record["base"][key] for key in gs.FACTORS}:
            raise ConfigError(f"the first overlap setting of {gs.BASE_ENTRY} is the base of every pair: the window phase "
                              f"{record['base']['window_phase']} with one submission per window")
        pairs = gs.check_pairs(made, record, workshop.check_pair)
    except (SharingError, WorkshopError) as error:
        raise ConfigError(str(error)) from None
    return {"driver": driver, "pacing": pacing, "record": record, "launch": launch, "cells": made, "pairs": pairs,
            "base": base, "profile": profile, "profile_path": profile_path, "window_slots": slots}


def newest_accepted(pattern, sprint):
    """The newest run directory under results/runs with a verdict of a sprint on this DGX Spark, or None."""
    found = None
    for candidate in sorted((ROOT / "results" / "runs").glob(pattern)):
        try:
            text = (candidate / "summary.txt").read_text(errors="replace")
        except OSError:
            continue
        if f"Sprint {sprint}: ACCEPTED on this DGX Spark" in text and "\nFAIL  " not in "\n" + text:
            found = candidate
    return found


def s36_run_of(config):
    run = Path(config["s36_run"]) if config["s36_run"] else newest_accepted("s36-*", "3.6")
    if run is None or not Path(run).is_dir():
        raise ConfigError("this host holds no accepted Sprint 3.6 run under results/runs (s36-*), and the configuration "
                          "names none: the sensor has no engine")
    return Path(run).resolve()


def launches_of(found, config):
    """How many launches a run makes: per cell the warm-up and its four arms, and sense_host once on kept records."""
    per_entry = {entry: (config["warmup"] + len(gs.ARMS)) * len(settings) for entry, settings in found["launch"].items()}
    return per_entry, sum(per_entry.values()) + 1


def build_state(name, action):
    """For --plan: what this host holds of one build or run of record, in one line. Nothing is built."""
    try:
        return f"  {name}: {action()}"
    except Exception as error:  # every reader has its own error type: whatever one raises is the state
        return f"  {name}: not on this host ({type(error).__name__}: {str(error)[:160]})"


def study_host(core):
    """sense_overlap of a build of the sensing core: beside sense_host, and of the sources of that core."""
    path = Path(core["build_dir"]) / gs.TOOL
    if not path.is_file():
        raise ConfigError(f"the build {core['build_dir']} holds no {gs.TOOL}. Rebuild the core: make core-build")
    host = run_m1.Host()
    status, text = host.run([path, "--build"], timeout=60)
    try:
        named = json.loads(text).get("sources_sha256") if status == 0 else None
    except ValueError:
        named = None
    if named != core["sources_sha256"]:
        raise ConfigError(f"{gs.TOOL} names the sources {str(named)[:16]}, and the receipt of its build "
                          f"{core['sources_sha256'][:16]}. Rebuild the core: make core-build")
    status, text = host.run([path, "--study"], timeout=60)
    try:
        said = json.loads(text) if status == 0 else {}
    except ValueError:
        said = {}
    if said.get("schema") != gs.SUBMISSION_SCHEMA or said.get("report") != gs.REPORT_SCHEMA:
        raise ConfigError(f"{gs.TOOL} --study names other records than this driver reads: {text.strip()[:200]}")
    return path, said


def plan(config, args):
    found = resolve(config)
    record, pacing = found["record"], found["pacing"]
    per_entry, launches = launches_of(found, config)
    print(f"{SELECTOR}: {INDEX} on the receiver {config['receiver']} at the cell {config['cell']}: "
          f"{len(found['cells'])} cells of {len(found['launch'])} entries, {len(found['pairs'])} pairs, {launches} launches")
    for name in (args.config, ROOT / config["sharing"], ROOT / config["pacing_driver"], ROOT / config["pacing_config"],
                 found["profile_path"], ROOT / CELLS_FILE, ROOT / PROTOCOL_FILE, ROOT / "scripts" / "run_sharing.py",
                 ROOT / "scripts" / "run_m1.py", ROOT / "src" / "ocudu_cuda_isac" / "episodes" / "gpu_sharing.py"):
        path = Path(name)
        shown = path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path
        print(f"  {shown}: {digest(path)[:16]}")
    print(f"  schedule: {pacing['episodes']['pairs']} {pacing['episodes']['group']} pairs, one offered schedule, the "
          f"pacing of Sprint 4.1 ({pacing['pacing']['status']}), a window of the slots {found['window_slots']}")
    for entry, settings in found["launch"].items():
        parameters = {key: value for key, value in record["entries"][entry].items() if key != "what"}
        print(f"  entry {entry}: daemon {gs.DAEMON_MODES[entry]}, " + (json.dumps(parameters, sort_keys=True)
                                                                     if parameters else "nothing is set")
              + f"; {per_entry[entry]} launches; overlap settings " + ", ".join(gs.setting_name(item) for item in settings))
    for cell, other, key in found["pairs"]:
        print(f"  pair {cell} against {other}: {key}")
    print(f"  registry: entries {', '.join(gs.ENTRIES)}; factors {', '.join(gs.FACTORS)}; arms {', '.join(gs.ARMS)}; "
          f"receivers {', '.join(run_sharing.RECEIVERS)}; labels {gs.LABEL_WINDOW}, {gs.LABEL_LOAD_ONLY}")
    states = [
        build_state("O3 adapter", lambda: "verified, pilot_ls " + native_adapter.verified_receipt(
            ROOT / pacing["adapter_build"])["executables"]["pilot_ls"]["sha256"][:12]),
        build_state("sensing core", lambda: (lambda core: f"verified, sources {core['sources_sha256'][:16]}, sense_host "
                                             f"{core['executables']['sense_host']['sha256'][:12]}, {gs.TOOL} "
                                             f"{digest(study_host(core)[0])[:12]}")(
                                                 native_core.verified_receipt(ROOT / pacing["core_build"]))),
        build_state("sensor", lambda: f"the engine of {s36_run_of(config).name}")]
    for line in states:
        print(line)
    absent = sum("not on this host" in line for line in states)
    print(f"{SELECTOR}: the plan resolves; {absent} of {len(states)} builds and runs of record are not on this host; "
          "nothing was launched or written")
    return 0


# ---------------------------------------------------------------- one launch
def brief(made):
    """One distribution in a few characters: its median, its 99th percentile and its largest value, with its count."""
    if not made["samples"]:
        return "none n 0"

    def us(value):
        return f"{value:.0f}" if value >= 100 else f"{value:.1f}"
    return f"{us(made['median_us'])}/{us(made['p99_us'])}/{us(made['longest_us'])} n {made['samples']}"


def cell_said(row):
    """One executed cell in one line of the grade: what is graded of it, then what is recorded and not graded.

    A summary of a gate keeps 600 characters of a line. The whole of a cell is in sharing_matrix.json.
    """
    beside, alone = row["sensor"]["beside_receiver"], row["sensor"]["alone"]
    counts, overlap, radio = beside["counts"], row["overlap"], row["radio"]
    text = (f"beside the receiver {counts['windows']} of {row['sensor']['windows_expected']} windows in "
            f"{counts['submissions']} submissions, {counts['repeats_cut']} cut, {counts['gap']} gaps, "
            f"{counts['stale_skipped']} overtaken, {row['sensor']['ring'].get('dropped')} ring drops; labels: "
            f"{counts['label_window']} {gs.LABEL_WINDOW}, {counts['label_load_only']} {gs.LABEL_LOAD_ONLY}. Overlap, "
            f"measured: {overlap['overlapping']} of {overlap['submissions']} submissions meet a decode "
            f"({overlap['fraction']:.3f}), {overlap['decodes_met']} of {overlap['decodes']} decodes met")
    text += (f", shared {brief(overlap['shared_us'])}: a contention cell" if overlap["contention_cell"]
             else ": no contention cell, it compares nothing about contention")
    return text + (". Recorded, not graded, us median/p99/max: sensor latency "
                   f"{brief(beside['times']['cusense_boundary'])} beside, {brief(alone['times']['cusense_boundary'])} "
                   f"alone; one submission {brief(beside['times']['on_device'])}; PUSCH service "
                   f"{brief(radio['concurrent']['service'])} beside, {brief(radio['tap_off']['service'])} tap off")


def replace_option(command, name, value):
    """A command line with one option set: its value replaced where it is named, appended where it is not."""
    words = [str(word) for word in command]
    if name in words[:-1]:
        words[words.index(name) + 1] = str(value)
        return words
    return words + [name, str(value)]


class Launch:
    """One launch of one arm of a cell: its specification, its record, and what its processes wrote, verified."""

    def __init__(self, entry, arm, setting, label, directory, place=None):
        self.entry, self.arm, self.setting, self.label, self.directory = entry, arm, setting, label, directory
        self.place = place or directory.name    # where the launch lies under the arms of the run
        self.record = self.output = self.sensor = None
        self.archives, self.problems = {}, []

    def ok(self):
        return not self.problems and self.record is not None and self.record["status"] == "launched"

    def said(self):
        return "; ".join(self.problems[:2]) or "clean"

    def inner(self):
        return (self.record or {}).get("launch") or {}


def launch_arm(setup, state, item, feed_archive=None):
    """Launch one arm under its entry and verify what it wrote. Whatever does not verify is a problem of the launch."""
    driver, config, where = state["driver"], state["config"], item.directory
    record, entry = state["record"], item.entry
    parameters = {key: value for key, value in record["entries"][entry].items() if key != "what"}
    where.mkdir(parents=True)
    study = copy.copy(setup)
    study.tools = dict(setup.tools, sense_host=state["study_host"])
    arm = driver.Arm(gs.STAGED_ARMS[item.arm], item.label, where,
                     sharing="time_slicing" if entry == "time_slicing" else "mps")
    try:
        inner = driver.build_spec(study, arm, feed_archive)
        for process in [inner["producer"]] + inner["consumers"]:
            if process["kind"] == "obs_tail":
                process["command"] = replace_option(process["command"], "--record-bytes", config["record_bytes"])
            elif process["kind"] == "sense_host":
                # The sensor of the study: the command of sense_host, with the overlap setting of the cell
                # and room for every submission of every window.
                room = (setup.windows + 64) * item.setting["sensor_load"] + 1024
                words = replace_option(process["command"], "--lines", room)
                process["command"] = words + ["--window-phase", item.setting["window_phase"], "--sensor-load",
                                              str(item.setting["sensor_load"])]
            if "--output-dir" in process["command"] and process is not inner["producer"]:
                Path(process["command"][process["command"].index("--output-dir") + 1]).mkdir(parents=True)
        if item.arm != "sensor_only":
            (where / "native").mkdir()
        spec = run_sharing.arm_spec(config["receiver"], entry, parameters, item.arm,
                                    item.setting if item.arm in gs.SENSOR_ARMS else None, inner)
        write_json(where / "spec.json", spec)
        item.record = run_sharing.launch(spec, where, state["daemon"], setup.host)
        write_json(where / "launch.json", item.record)
    except (run_sharing.LaunchError, run_m1.LaunchError, SharingError, driver.MpsPacingError, OSError) as error:
        item.problems.append(f"the arm was not launched: {error}")
        return item
    if item.record["status"] != "launched":
        return item    # blocked before a process existed, or not read back: the case of the entry says which
    inner_record = item.record["launch"]
    statuses = {process["role"]: process["status"] for process in inner_record["processes"]}
    item.problems += inner_record["problems"]
    for role, status in statuses.items():
        if status != 0:
            item.problems.append(f"the {role} process ended with status {status} ({item.place}/{role}.log)")
    try:
        mp = driver.mp
        if item.arm != "sensor_only" and statuses.get("producer") == 0:
            item.output = mp.open_output(where / "native")
            item.problems += mp.offered_matches(item.output, setup.plans["dsp" if item.arm == "tap_off" else "tap"]["plan"])
        for process in inner_record["processes"]:
            if process["status"] != 0:
                continue
            if process["kind"] == "obs_tail":
                item.archives[process["role"]] = state["readers"]["obs"].open_archive(where / ("tail-" + process["role"]))
            elif process["kind"] == "sense_host":
                item.sensor = gs.open_overlap(where / "sensor")
    except Exception as error:  # every reader has its own error type: whatever one raises is a problem of the launch
        item.problems.append(f"an output does not verify: {type(error).__name__}: {error}")
    return item


def log_tail(item, lines=3):
    """The last lines of the logs of the processes of a launch that did not end with the status zero."""
    found = []
    for process in item.inner().get("processes", []):
        if process["status"] == 0:
            continue
        try:
            text = (item.directory / process["log"]).read_text(errors="replace")
        except OSError:
            continue
        kept = [line.strip()[:260] for line in text.splitlines() if line.strip()][-lines:]
        found += [f"{item.place}/{process['log']}: {line}" for line in kept]
    return found


def receiver_without_partition(mode, parameters, item):
    """Why an entry with a static daemon is no run on this host, read from its first launch. None where it is one.

    An entry is set on the sensor's client and never on the receiver, so the receiver of
    mps_static_sm names no partition. The documentation of MPS does not say whether a client
    without a partition runs beside a daemon with static partitioning, and nothing is assumed
    here: the first launch of a cell, which has no sensor, shows it. Where that launch did not
    run clean, the installed release does not offer the entry as it is stated, and its cells are
    blocked with what the launch said and what its process printed.
    """
    if mode != "static" or parameters.get("receiver") != "unpartitioned" or item.record is None \
            or item.record["status"] != "launched" or item.ok():
        return None
    return ("the receiver names no partition, because an entry is set on the sensor's client and never on the receiver, "
            f"and beside the daemon with static partitioning the first launch of the cell did not run clean: {item.said()}"
            + "".join(f" | {line}" for line in log_tail(item, 2)))


def decode_intervals(output):
    """The interval of every decode on the device: from its start to its callback, on the host's monotonic clock."""
    return [(decode["t_start_ns"], decode["t_callback_ns"]) for line in output.releases for decode in line["decodes"]
            if decode["backend"] == "cuda" and decode["t_callback_ns"] is not None]


def radio_row(driver, item):
    """The radio side of one launch: what was offered, released and decoded, and the service time as a distribution."""
    mp, output = driver.mp, item.output
    summary, counts = mp.radio_summary(output), output.pacing["counts"]
    # The opportunities whose grid was released and decoded: an opportunity is named alike by every plan of a run.
    decoded = sorted(line["opportunity_id"] for line in output.ran()
                     if any(decode["backend"] == "cuda" and decode["outcome"] == "decoded" for decode in line["decodes"]))
    return {"offered": len(output.releases), "released": counts["on_time"] + counts["late"], "skipped": counts["skipped"],
            "late": counts["late"], "overruns": counts["overruns"], "decoded": summary["decoded"],
            "resident": summary["resident"], "anomalies": len(output.report["anomalies"]),
            "service": gs.distribution(mp.service_times(output)), "decoded_opportunities": len(decoded),
            "decoded_opportunities_sha256": hashlib.sha256("\n".join(decoded).encode("ascii")).hexdigest(),
            "directory": item.directory.name}


def readback_said(record):
    """What a launch read back from the control interface, in one phrase."""
    steps = [item for item in record["daemon"]["cell_steps"] + record["daemon"]["steps"] if item["expect"] is not None]
    said = []
    for item in steps:
        phrase = f"{item['step']} {item['value']!r}"
        if phrase not in said:
            said.append(phrase)
    return "; ".join(said) or "nothing was set and nothing is expected"


# ---------------------------------------------------------------- one entry
def run_entry(grader, setup, state, entry, rows):
    """The cells of one entry. Every cell starts from its own state of the daemon and runs its own four arms.

    Appends one row per cell to rows. The first cell of an entry that is blocked blocks the cells
    behind it with its reason: what a release does not offer, it does not offer a second time.
    """
    config, record, daemon, driver = state["config"], state["record"], state["daemon"], state["driver"]
    settings = state["launch"][entry]
    parameters = {key: value for key, value in record["entries"][entry].items() if key != "what"}
    cells = {gs.setting_name(setting): next(cell for cell in state["cells"]
                                            if cell["run"]["axes"]["gpu_sharing"] == entry
                                            and cell["factors"] == setting) for setting in settings}
    partners = {cell: (other, key) for cell, other, key in state["pairs"]}
    base = entry == gs.BASE_ENTRY
    wanted = "time_slicing" if entry == "time_slicing" else "mps"
    root = setup.out / "arms"
    slots = len(state["window_slots"])
    episodes = 2 * len(setup.rows)

    def block(reason, behind, launches=()):
        """Record the cells of behind as blocked, in one line of the grade."""
        for setting in behind:
            cell = cells[gs.setting_name(setting)]
            rows.append({"id": cell["id"], "entry": entry, "window_phase": setting["window_phase"],
                         "sensor_load": setting["sensor_load"], "status": "blocked", "reason": reason,
                         "paired_with": partners.get(cell["id"], (None, None))[0],
                         "varies": partners.get(cell["id"], (None, None))[1],
                         "daemon": {"mode": gs.DAEMON_MODES[entry], "cell_steps": list(daemon.cell_steps)},
                         "launches": [item.place for item in launches]})
        grader.check(entry, "blocked", not base,
                     f"BLOCKED CELL: {', '.join(cells[gs.setting_name(setting)]['id'] for setting in behind)}: the "
                     f"entry {entry} is no run on this host and no default stands in its place"
                     + (": the base of every pair cannot be blocked" if base else "") + f". Reason: {str(reason)[:360]}")

    ran, failed = [], []    # the cells whose launches all ran, and those of which one did not
    for position, setting in enumerate(settings):
        name = gs.setting_name(setting)
        cell, where = cells[name], root / entry / name
        refusal = daemon.open_cell(entry, parameters)
        state["daemon_states"][cell["id"]] = {"mode": daemon.mode, "cell_steps": list(daemon.cell_steps),
                                              "partitions": dict(daemon.partitions), "refusal": refusal}
        if refusal is not None:
            block(refusal, settings[position:])
            break
        made = []

        def run(arm, label, feed=None, made=made, setting=setting, name=name, where=where):
            item = launch_arm(setup, state, Launch(entry, arm, setting if arm in gs.SENSOR_ARMS else None,
                                                   f"{entry}-{name}-{label}", where / label, f"{entry}/{name}/{label}"), feed)
            made.append(item)
            return item

        # ---- The arms of the cell, on the one schedule. The first launch of a cell has no sensor, and it shows
        # whether the receiver runs beside the daemon of the entry. A warm-up launch is no sample and is graded
        # by no check.
        first = run("tap_off", "warmup-0" if config["warmup"] else "tap_off")
        refusal = receiver_without_partition(daemon.mode, parameters, first)
        if refusal is not None:
            block(refusal, settings[position:], [first])
            break
        for number in range(1, config["warmup"]):
            run("tap_off", f"warmup-{number}")
        if config["warmup"]:
            made.clear()
        off = run("tap_off", "tap_off") if config["warmup"] else first
        capture = run("capture_only", "capture_only")
        alone = None
        if capture.ok() and "o3" in capture.archives:
            alone = run("sensor_only", "sensor_only", capture.directory / "tail-o3")
        beside = run("concurrent", "concurrent")

        # ---- A setting that did not read back makes a blocked cell, and none of its launches a run.
        unread = [item for item in made if item.record is not None and item.record["status"] != "launched"]
        if unread:
            block(f"{unread[0].place}: {unread[0].record['readback']['reason']}", settings[position:], made)
            break
        bad = [item for item in made if not item.ok()]
        if bad or alone is None:
            failed.append((name, bad[0] if bad else None, len(bad), len(made)))
            continue
        radio = {item.arm: radio_row(driver, item) for item in made if item.output is not None}
        for arm, item in (("tap_off", off), ("capture_only", capture), ("concurrent", beside)):
            radio[arm]["directory"] = item.place
        ran.append({"name": name, "made": list(made), "radio": radio, "beside": beside})

        # ---- The sensor under the overlap setting of the cell, alone and beside the receiver, and the overlap.
        ends_at = gs.PHASES.index(setting["window_phase"])
        expected = setup.windows if ends_at == slots - 1 else setup.windows - episodes
        problems, times = [], {}
        for role, item in (("alone", alone), ("beside the receiver", beside)):
            run_ = item.sensor
            counts, runtime = run_.counts, run_.report["runtime"]
            if (run_.phase, run_.load) != (setting["window_phase"], setting["sensor_load"]):
                problems.append(f"{role}: the sensor ran the phase {run_.phase} with the load {run_.load}")
            if not (runtime["timing_valid"] and runtime["engine_backend"] == "tensorrt"):
                problems.append(f"{role}: the sensor ran on {runtime['device']} with the {runtime['engine_backend']} "
                                "backend, which times nothing")
            if counts["windows"] < config["expect"]["min_window_share"] * expected:
                problems.append(f"{role}: {counts['windows']} of {expected} windows were submitted")
            if run_.report["plan_counts"]["device_calls_in_an_open_window"] != 0:
                problems.append(f"{role}: the plan made a device call while a window was open")
            times[role] = gs.sensor_times(run_.lines)
        overlap = gs.measure_overlap(decode_intervals(beside.output), gs.submission_intervals(beside.sensor.lines))
        counts = beside.sensor.counts
        account = driver.mp.arrivals(beside.output)["o3"] or {}
        try:
            gs.detection_count(beside.sensor.lines)
            refused = False
        except SharingError:
            refused = True
        if refused != (counts["label_load_only"] > 0):
            problems.append("a detection count took a line with the label load_only" if not refused else
                            "a detection count refused lines that all carry the label window")
        if not (overlap["submissions"] and overlap["decodes"]):
            problems.append(f"{overlap['submissions']} submissions and {overlap['decodes']} decodes carry their marks: "
                            "there is no overlap to measure")
        other, key = partners.get(cell["id"], (None, None))
        client = beside.sensor.report["client"]
        row = {
            "id": cell["id"], "entry": entry, "window_phase": setting["window_phase"], "sensor_load": setting["sensor_load"],
            "status": "executed", "reason": None, "paired_with": other, "varies": key,
            "setting_read_back": {"ok": beside.record["readback"]["ok"], "daemon_mode": beside.record["daemon"]["mode"],
                                  "steps": beside.record["daemon"]["cell_steps"] + beside.record["daemon"]["steps"],
                                  "partitions": beside.record["daemon"]["partitions"],
                                  "sensor_environment": beside.record["sensor_environment"],
                                  "receiver_environment": beside.record["receiver_environment"]},
            "sensor_client": {"pid": client["pid"], "multiprocessors": client["multiprocessors"],
                              "multiprocessors_reason": client["multiprocessors_reason"],
                              "environment": client["environment"]},
            "sharing_label": wanted, "overlap": overlap, "contention_cell": overlap["contention_cell"],
            "radio": radio,
            "decodes_against_tap_off": {"tap_off": f"{radio['tap_off']['decoded']} of {radio['tap_off']['released']}",
                                        "concurrent": f"{radio['concurrent']['decoded']} of "
                                                      f"{radio['concurrent']['released']}",
                                        "true_crc_and_bytes": radio["concurrent"]["decoded"] == radio["concurrent"]["released"],
                                        "same_opportunities": radio["concurrent"]["decoded_opportunities_sha256"]
                                        == radio["tap_off"]["decoded_opportunities_sha256"]},
            "sensor": {"beside_receiver": {"counts": counts, "times": times["beside the receiver"]},
                       "alone": {"counts": alone.sensor.counts, "times": times["alone"]},
                       "ring": account, "windows_expected": expected},
            "launches": {"tap_off": off.place, "capture_only": capture.place, "sensor_only": alone.place,
                         "concurrent": beside.place}}
        rows.append(row)
        ran[-1]["row"], ran[-1]["problems"] = row, problems
        if base and position == 0:
            # sense_host on the records that this cell kept: the control of the sensor of the study.
            state["base_launches"] = {"capture": capture, "alone": alone}
            run_reference(grader, setup, state, capture, root / entry / name)

    # ---- The lines of the entry: its setting, its arms, and one line per cell.
    launches = [item for cell in ran for item in cell["made"]]
    if ran:
        labels = [(item, item.inner()["sharing"]) for item in launches]
        unproven = [(item, label) for item, label in labels
                    if not (label["label"] == wanted and (wanted == "time_slicing" or label["verified"]))]
        client = ran[0]["beside"].sensor.report["client"]
        named = {key: value for key, value in client["environment"].items()
                 if key in gs.CLIENT_VARIABLES and value is not None}
        grader.check(entry, "setting", not unproven,
                     f"each of {len(ran)} cell(s) from its own state of the daemon, {gs.DAEMON_MODES[entry]}; in each of "
                     f"{len(launches)} launches all that was set read back from the MPS control interface before the "
                     f"sensor and before the receiver started: {readback_said(ran[0]['beside'].record)[:220]}; sensor "
                     f"environment {json.dumps(named, sort_keys=True)[:130]}, {client['multiprocessors']} multiprocessors "
                     f"seen; label {wanted} in every launch"
                     + (", one client-list reading naming every CUDA process of its arm" if wanted == "mps" else
                        ", its processes started outside the daemon, which did not answer") if not unproven else
                     f"{len(unproven)} of {len(launches)} launches do not carry the label {wanted}, first "
                     f"{unproven[0][0].place}: " + str(unproven[0][1]["reason"])[:300])
    if ran or failed:
        radio = [row for cell in ran for row in cell["radio"].values()]
        whole = all(row["decoded"] == row["released"] and row["released"] + row["skipped"] == row["offered"]
                    and row["resident"] == row["decoded"] and not row["anomalies"] for row in radio)
        same = {row["decoded_opportunities_sha256"] for row in radio if row["skipped"] == 0}
        if failed:
            name, item, count, of = failed[0]
            said = (f"{len(failed)} cell(s) hold a launch that did not run clean, first {name}: "
                    + (f"{count} of {of} launches, first {item.place}: {item.said()}" if item is not None else
                       "the capture-only arm kept no records of the O3 ring, so no sensor ran alone"))
        else:
            said = (f"{len(launches)} launches in {len(ran)} cell(s) by scripts/run_sharing.py through scripts/run_m1.py "
                    f"ended with status 0 and every output verifies: per cell tap_off, capture_only, sensor_only and "
                    f"concurrent. {sum(row['decoded'] for row in radio)} of {sum(row['released'] for row in radio)} "
                    f"released grids of the {len(radio)} arms with a receiver gave the bytes of their transport block "
                    f"with a true CRC on the resident CUDA path; "
                    + ("the arms that skipped no release decoded the same opportunities with the tap off and on"
                       if len(same) == 1 else "every arm skipped a release, so no two are compared by their opportunities"
                       if not same else f"the arms that skipped no release decoded {len(same)} different sets of "
                                        "opportunities")
                    + f"; {sum(row['skipped'] for row in radio)} of {sum(row['offered'] for row in radio)} offered "
                      "releases were skipped and stay in their denominator")
        grader.check(entry, "arms", not failed and whole and len(same) <= 1, said)
        for line in log_tail(failed[0][1]) if failed and failed[0][1] is not None else ():
            grader.note(entry, line)
    for cell in ran:
        grader.check(entry, f"cell {cell['name']}", not cell["problems"],
                     cell_said(cell["row"]) if not cell["problems"] else "; ".join(cell["problems"])[:520])


def run_reference(grader, setup, state, capture, arms):
    """sense_host on the records that the capture-only arm of mps_default kept: the control of the study's sensor."""
    driver = state["driver"]
    item = driver.Arm("ai_only", "reference-sense_host", arms / "reference-sense_host")
    reference = copy.copy(setup)
    reference.mps = state["daemon"]
    state["reference"] = driver.execute(reference, item, capture.directory / "tail-o3", **state["readers"])
    state["reference_place"] = str(item.directory.relative_to(setup.out / "arms"))
    if not item.ok():
        grader.note(gs.BASE_ENTRY, f"sense_host did not run clean on the kept records: {item.said()[:300]}")


def run_parity(grader, state, config):
    """The study's sensor against sense_host on the same records, with the window and the load of the demonstration."""
    name, reference, mine = "parity", state.get("reference"), (state.get("base_launches") or {}).get("alone")
    if reference is None or not reference.ok() or reference.sensor is None or mine is None or mine.sensor is None:
        grader.check(name, "runs", False, "sense_host or the sensor of the study left no verified output on the kept "
                                          "records of the capture-only arm of mps_default")
        return None
    theirs = {(line["window"]["episode"], line["trigger"]["opportunity"]): line for line in reference.sensor.scored}
    ours = {(line["episode"], line["contributing"][-1]["opportunity"]): line for line in mine.sensor.lines
            if line["status"] == "ok" and line["label"] == gs.LABEL_WINDOW}
    common = sorted(set(theirs) & set(ours))
    apart = [abs(theirs[key]["score"]["logit"] - ours[key]["logit"]) for key in common]
    flips = sum(bool(theirs[key]["decision"]["present"]) != bool(ours[key]["present"]) for key in common)
    bound, share = config["expect"]["parity_logit_tolerance"], config["expect"]["min_window_share"]
    # Each sensor is fed on its own, at the pace of the slots. A window that one of them did not score is
    # counted and is no difference of a score: the share of the windows that both scored is held, as for a cell.
    whole = bool(common) and len(common) >= share * max(len(theirs), len(ours)) and max(apart) <= bound and flips == 0
    grader.check(name, "same score", whole,
                 f"{len(common)} windows were scored by both sensors from the same buffered records, of {len(theirs)} by "
                 f"sense_host and {len(ours)} by {gs.TOOL} with the window of the demonstration and one submission per "
                 f"window, each fed by sense_feed at the pace of their slots: their logits are "
                 f"{max(apart, default=0.0):.1e} apart at most, {bound:.0e} allowed, and {len(common) - flips} decide "
                 f"alike. The plan, its units and its engine are those of sense_host"
                 if common else f"the two sensors share no window: sense_host scored {len(theirs)} and {gs.TOOL} {len(ours)}")
    return {"windows": len(common), "sense_host": len(theirs), gs.TOOL: len(ours),
            "largest_logit_difference": max(apart, default=None), "tolerance": bound, "flips": flips,
            "sense_host_run": state.get("reference_place"), f"{gs.TOOL}_run": mine.place}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="new directory for the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan(config, args)
    except (ConfigError, SharingError, WorkshopError, OSError) as error:
        parser.exit(2, f"{SELECTOR}: {error}\n")
    if args.output_dir is None:
        parser.exit(2, f"{SELECTOR}: name a new directory with --output-dir, or ask for --plan\n")
    if args.output_dir.exists():
        parser.exit(2, f"{SELECTOR}: {args.output_dir} already exists. Evidence is never overwritten.\n")
    try:
        from ocudu_cuda_isac.episodes import presence_head as split
        from ocudu_cuda_isac.sensing import cusense, obs, presence
    except ImportError as error:
        parser.exit(2, f"{SELECTOR}: the gate needs NumPy and PyTorch in this interpreter: {error}\n")
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = args.output_dir.resolve()
    try:
        found = resolve(config)
        pacing = found["pacing"]
        adapter = native_adapter.verified_receipt(ROOT / pacing["adapter_build"])
        core = native_core.verified_receipt(ROOT / pacing["core_build"])
        s36_run = s36_run_of(config)
        if core["device"] != "cuda":
            raise ConfigError("the build of the core is for the host twin. Build the device: make core-build")
    except (ConfigError, native_adapter.AdapterError, native_core.CoreError) as error:
        parser.exit(2, f"{SELECTOR}: {error}\n")
    out.mkdir(parents=True)
    run_id = out.parent.name
    driver = found["driver"]
    write_json(out / "pacing-config.json", pacing)
    write_json(out / "adapter-receipt.json", adapter)
    write_json(out / native_core.RECEIPT, core)
    # The driver and its readers stay off the CPUs of the receiver.
    tools_cpus = [cpu for cpu in run_m1.parse_cpus(pacing["cpus"]["tools"]) if cpu in os.sched_getaffinity(0)]
    if tools_cpus:
        os.sched_setaffinity(0, tools_cpus)
    # The accepted driver names a run by the directory it writes its plans into.
    harness = out / run_id
    harness.mkdir()
    setup = driver.Setup(pacing, harness, adapter, core, False)
    daemon = run_sharing.Daemon(setup.host, ROOT / pacing["mps"]["pipe_dir"], ROOT / pacing["mps"]["log_dir"])
    state = dict(found, config=config, daemon=daemon, readers={"cusense": cusense, "obs": obs, "presence": presence},
                 daemon_states={}, study_host=None)
    cases = FIXED_CASES + tuple(found["launch"]) + CLOSING_CASES
    grader, rows, measured = Grade(), [], {}

    def guarded(case, action, default=None):
        before = len(grader.results)
        try:
            return action()
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
            return default
        finally:
            if len(grader.results) == before:
                grader.check(case, "driver", False, "the case produced no check")

    def passed(case):
        return any(item["case"] == case for item in grader.results) \
            and all(item["passed"] for item in grader.results if item["case"] == case)

    def run_build():
        with grader.accepted("build", "the build case of Sprint 4.1"):
            made = driver.run_build(setup, grader)
        path, said = study_host(core)
        state["study_host"] = path
        bound = [name for name in STUDY_FILES if name in core["sources"]]
        grader.check("build", "study sensor", len(bound) == len(STUDY_FILES) and said.get("reads_the_device") is True,
                     f"the receipt of the core binds the {len(bound)} files of native/sense_core/overlap, its "
                     f"{core['tests']['ran']} unit cases ran with those of the overlap core among them, and {gs.TOOL} "
                     f"{digest(path)[:12]} lies beside sense_host, names the sources {core['sources_sha256'][:16]} of "
                     f"that build, writes {said.get('schema')} lines and asks the CUDA runtime what its own context sees")
        return dict(made, study_host={"path": str(path), "sha256": digest(path), "said": said})

    def run_cells():
        record, per_entry = found["record"], launches_of(found, config)
        grader.check("cells", "pairs", len(found["pairs"]) == len(found["cells"]) - 1,
                     f"{config['sharing']} {digest(ROOT / config['sharing'])[:16]} holds the five entries of gpu_sharing "
                     f"with the setting each puts on the sensor's client, and the factors window_phase "
                     f"{record['factors']['window_phase']} and sensor_load {record['factors']['sensor_load']}; "
                     f"{len(found['cells'])} cells of this launch at {config['cell']}, each the planned cell "
                     f"{config['base_cell']} with its entry and the two factors, and {len(found['pairs'])} pairs through "
                     f"the pair checker of protocol W: each differs in one key, "
                     + ", ".join(f"{sum(1 for pair in found['pairs'] if pair[2] == key)} in {key}" for key in gs.VARY)
                     + f"; {per_entry[1]} launches")
        return {"cells": [cell["id"] for cell in found["cells"]], "pairs": [list(pair) for pair in found["pairs"]]}

    def run_control():
        with grader.accepted("control", "the control case of Sprint 4.1"):
            return driver.run_control(setup, grader, s36_run, None, cusense, presence, split)

    def run_schedule():
        with grader.accepted("schedule", "the schedule case of Sprint 4.1"):
            return driver.run_schedule(setup, grader)

    try:
        measured["build"] = guarded("build", run_build, {})
        measured["control"] = guarded("control", run_control, {})
        measured["cells"] = guarded("cells", run_cells, {})
        if passed("build") and passed("control") and passed("cells"):
            measured["schedule"] = guarded("schedule", run_schedule, {})
        if passed("schedule"):
            (harness / "arms").mkdir()
            for entry in found["launch"]:
                guarded(entry, lambda entry=entry: run_entry(grader, setup, state, entry, rows))
            measured["parity"] = guarded("parity", lambda: run_parity(grader, state, config))
    finally:
        # Whatever happened, the daemon is left in the default state: a deployment of the demonstration follows.
        def restore():
            made = daemon.restore_default()
            grader.check("restore", "default state", made["ok"],
                         "after the sweep the daemon of this checkout was started again in the default state and read "
                         "back: " + "; ".join(f"{item['step']} {item['text'][:60]!r}" for item in made["steps"])
                         if made["ok"] else f"the default state does not read back: {made['reason']}")
            return made
        measured["restore"] = guarded("restore", restore)

    blocked = [row for row in rows if row["status"] == "blocked"]
    executed = [row for row in rows if row["status"] == "executed"]
    contention = [row["id"] for row in executed if row["contention_cell"]]
    matrix = {
        "schema": gs.MATRIX_SCHEMA, "run_id": run_id, "index": INDEX, "selector": SELECTOR, "family": gs.FAMILY,
        "host": platform.node(), "receiver": config["receiver"], "cell": config["cell"], "graded": False,
        "what": "what each sharing entry of the sensor's client does to the receiver and to the sensor on one offered "
                "schedule of the staged harness, under the overlap settings of this launch. Every time is a distribution "
                "with its sample count. Nothing is graded, and no detection is stated",
        "contention_rule": "a cell is called a contention cell only where its measured overlap is not zero",
        "sharing_record": {"path": config["sharing"], "sha256": digest(ROOT / config["sharing"])},
        "entries": {entry: {key: value for key, value in parameters.items() if key != "what"}
                    for entry, parameters in found["record"]["entries"].items()},
        "schedule": measured.get("schedule"), "daemon_states": state["daemon_states"], "pairs": measured.get("cells", {}).get("pairs"),
        "cells": rows, "blocked_cells": [{"id": row["id"], "reason": row["reason"]} for row in blocked],
        "contention_cells": contention, "parity": measured.get("parity"), "restore": measured.get("restore")}
    write_json(out / gs.MATRIX_FILE, matrix)
    if rows and len(rows) == len(found["cells"]):
        grader.check("record", gs.MATRIX_FILE, True,
                     f"{len(rows)} cells: {len(executed)} executed, each with its setting read back, its measured "
                     f"overlap, the PUSCH service time and the sensor's latency with their sample counts and the decodes "
                     f"against the arm with the tap off; {len(blocked)} blocked"
                     + (": " + ", ".join(row["id"] for row in blocked) + ", each with its reason in the line of its "
                        "entry" if blocked else "")
                     + f"; {len(contention)} contention cells, whose overlap is not zero: "
                     + (", ".join(contention) or "none"))
    for case in cases:
        if not any(item["case"] == case for item in grader.results):
            grader.check(case, "prerequisite", False, "an earlier case left nothing to run this one on")

    failed = [item for item in grader.results if not item["passed"]]
    passed_cases = [case for case in cases if all(item["passed"] for item in grader.results if item["case"] == case)]
    complete = not failed and len(passed_cases) == len(cases)
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": run_id, "cases": len(cases),
        "cases_passed": len(passed_cases), "cases_failed": len(cases) - len(passed_cases),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail", "hardware_gate": "closed" if complete else "open",
        "acceptance": "build accepted: every time is recorded as its distribution and none is graded",
        "blocked_cells": len(blocked), "contention_cells": len(contention),
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results, "notes_of_accepted_cases": grader.notes}
    write_json(out / "grade.json", grade)
    lock = {item["name"]: item["commit"] for item in json.loads((ROOT / "ext/lock.json").read_text())["dependencies"]}
    write_json(out / "manifest.json", {
        "run_id": run_id, "selector": SELECTOR, "index": INDEX,
        "purpose": "workshop step I-05: the five sharing entries of the sensor's client, each read back or blocked, with "
                   "the overlap factors window_phase and sensor_load on the staged harness",
        "command": shlex.join([sys.executable, *sys.argv]), "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
        "parent_commit": git_commit(), "locked_sources": lock,
        "inputs": {str(args.config): digest(args.config), config["sharing"]: digest(ROOT / config["sharing"]),
                   config["pacing_config"]: digest(ROOT / config["pacing_config"]),
                   config["pacing_driver"]: digest(ROOT / config["pacing_driver"]),
                   CELLS_FILE: digest(ROOT / CELLS_FILE), PROTOCOL_FILE: digest(ROOT / PROTOCOL_FILE),
                   str(found["profile_path"].relative_to(ROOT)): digest(found["profile_path"])},
        "driver_sha256": digest(__file__), "launcher_sha256": digest(ROOT / "scripts" / "run_sharing.py"),
        "inner_launcher_sha256": digest(ROOT / "scripts" / "run_m1.py"),
        "reader_sha256": digest(ROOT / "src/ocudu_cuda_isac/episodes/gpu_sharing.py"),
        "core_sources_sha256": core["sources_sha256"], "study_host": (measured.get("build") or {}).get("study_host"),
        "s36_run": str(s36_run),
        "axes": {"split": "staged_harness", "receiver_stage": "o3_executed", "sensing_source": "pusch_dmrs",
                 "ue_realization": "replayed channel, no UE", "placement": "one_spark", "runtime": "native",
                 "gpu_sharing": list(found["launch"]), "factors": list(gs.FACTORS)},
        "environment": {key: os.environ[key] for key in ("VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES") if key in os.environ},
        "judgment": grade["judgment"], "reason": grade["reason"]})
    summary = (f"{SELECTOR}: {grade['cases_passed']} of {grade['cases']} cases passed, "
               f"{grade['checks_passed']} of {grade['checks']} checks, {len(blocked)} blocked cells")
    (out / "grade.txt").write_text("\n".join(grader.lines + [summary]) + "\n", encoding="ascii")
    print(summary)
    print(f"Run artifacts: {out}")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
