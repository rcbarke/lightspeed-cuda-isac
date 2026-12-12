#!/usr/bin/env python3
"""Workshop step I-11 integration driver (selector split_profiles): the scheduled gNB of record.

A lean pass of Sprint 5.4: the monolithic profile at the second cell. No split-8 profile, no radio
and no new ingress. The gNB is du_gnb as Sprint 5.1 built it and step I-04 accepted it, behind the
dummy radio unit of the pin and fed at the upper-PHY grid, launched at demo_20mhz first and then
at ota_100mhz. Nothing is written again: the drivers of Sprint 5.1, of I-04 and of I-05 are loaded
as they are, their cases run on the profile of each cell, and the arms of a sharing cell are
launched by scripts/run_sharing.py through scripts/run_du.py.

  build          the DU build verifies against its receipt and is the binary of both profiles; the
                 consumers of the ring exist: obs_tail, sense_host and sense_overlap
  profiles       each profile against its registered cell and against the accepted profile, and
                 the cells of the sharing record at each cell with their pairs
  <cell> set     the declared grant set of the cell and its stimulus: the cases of Sprint 5.1,
                 and the generated set is the set of this profile at this cell
  <cell> s51     at a cell that asks for them, the checks of Sprint 5.1 on live allocations: every
                 offered grant once in both record files, the known payloads decoded with the tap
                 off and on, and the three parity classes
  <cell> sensor  the sensor of the cell, by its hashes, and the MPS daemon in its default state
  <cell> tap_off, capture_only, concurrent, payloads
                 the arms of I-04 on the gNB at this cell: the cases of that driver
  <cell> <entry> one case per entry of gpu_sharing: every cell of it from its own state of the
                 daemon, with the arms tap_off, capture_only and concurrent. An entry that does
                 not read back is a blocked cell with its reason, and nothing runs under it
  <cell> census  one launch with the scheduler's slot decisions in the log: the occasions per
                 second of each of the eight sources, beside the default entry that is staged
  <cell> row     the monolithic row of the cell: executed, or blocked with what the run showed
  restore        the default state of the daemon, read back after the last launch
  record         split_matrix.json, du_sensing.json, sharing_matrix.json, scheduled_sources.json

    python tests/integration/split_profiles.py --config configs/integration/split_profiles.json --plan
    python tests/integration/split_profiles.py --config configs/integration/split_profiles.json \\
        --output-dir results/runs/i11-spark-001/split_profiles

--plan resolves the configuration, both profiles, the cells with their pairs and the inputs by
hash, says which builds and runs of record this host holds, and launches nothing. --only CELL
launches at one cell: it is for a quick check, and such a run closes no step. This is a build
acceptance: every time is recorded as its distribution and none is graded. Every line of a sensor
beside the gNB carries the label load_only.
"""

import argparse
import contextlib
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

from ocudu_cuda_isac.episodes import du_grants as dg  # noqa: E402
from ocudu_cuda_isac.episodes import du_sensing as ds  # noqa: E402
from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402
from ocudu_cuda_isac.episodes import split_profiles as sp  # noqa: E402
from ocudu_cuda_isac.episodes.du_grants import DuGrantsError  # noqa: E402
from ocudu_cuda_isac.episodes.du_sensing import DuSensingError  # noqa: E402
from ocudu_cuda_isac.episodes.gpu_sharing import SharingError  # noqa: E402
from ocudu_cuda_isac.episodes.split_profiles import SplitProfilesError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop  # noqa: E402
from ocudu_cuda_isac.evaluation.workshop import WorkshopError  # noqa: E402
import native_adapter  # noqa: E402
import native_core  # noqa: E402
import native_du  # noqa: E402
import run_du  # noqa: E402
import run_m1  # noqa: E402
import run_sharing  # noqa: E402

INDEX, SELECTOR = sp.INDEX, sp.SELECTOR
CONFIG_SCHEMA = "integration-config/split_profiles/v1"
GRADE_SCHEMA = "integration-grade/split_profiles/v1"
CONFIG_FIELDS = ("schema", "selector", "index", "grants_driver", "soak_driver", "sharing_driver", "accepted_profile",
                 "du_build", "adapter_build", "core_build", "sharing", "matrix_study", "cells", "accept_blocked",
                 "stop_after_grants", "ring", "window", "sensor", "mps", "timeouts", "launch", "warmup", "census", "expect")
CELL_FIELDS = ("cell", "grants_config", "allocation", "base_cell", "s51", "sensor", "expect")
SENSOR_FIELDS = ("sense_core", "cusense_frontend", "wait", "budget_us", "record_bytes", "engines_of")
CELLS_FILE = "experiments/infocom_ws/cells.jsonl"
PROTOCOL_FILE = "experiments/infocom_ws/protocol.json"
GRANTS_NAMES = ("load_config", "run_build", "run_grant_set", "run_stimulus", "run_arm", "run_tap", "run_parity",
                "run_fallbacks", "class_table", "launch_seconds", "launch_record", "outside")
SOAK_NAMES = ("load_config", "resolve", "resolve_sensor", "run_arm", "run_payloads", "Arm")
SHARING_NAMES = ("study_host", "readback_said", "brief")
FIXED_CASES = ("build", "profiles")
CLOSING_CASES = ("restore", "record")
SERVICE_RULE = ("the PUSCH service time of the gNB is the time from the grid of a slot, as the ingress wrote it, to the "
                "result of its decode, over the members of the declared set: t_complete_ns minus t_deliver_ns of "
                "radio.jsonl")


class ConfigError(ValueError):
    """The configuration or the run setup is unusable. Nothing was graded."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="ascii")


def read_json(path, what):
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"cannot read {what} {path}: {error}") from None


def git_commit():
    return run_m1.Host().run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], timeout=30)[1].strip() or None


def shown(path):
    path = Path(path)
    return str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path)


# ---------------------------------------------------------------- the grade
class Grade:
    """Collects the checks of the run and prints each as it is made.

    The summary of a gate holds 80 lines, and this run has a line for every cell of two cells. The
    checks of a case that an accepted driver runs are therefore kept one by one in the grade and
    said in one line: accepted() folds them. A check that fails is never folded, and the notes
    that an accepted case makes behind a failed check are printed with it: they hold the end of
    the log of the process that failed.
    """

    def __init__(self):
        self.results, self.lines, self.notes = [], [], []
        self._folded, self._failed = None, False

    def _line(self, kind, said):
        text = f"{kind}  {gs.printable(said)}"
        self.lines.append(text)
        print(text, flush=True)

    def check(self, case, name, passed, detail):
        detail = gs.printable(str(detail))
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": detail})
        if passed and self._folded is not None:
            self._folded.append(name)
            return True
        self._failed = self._failed or (not passed and self._folded is not None)
        self._line("PASS" if passed else "FAIL", f"{INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, text):
        if self._folded is not None:
            self.notes.append({"case": case, "note": gs.printable(str(text))})
            if not self._failed:
                return
        self._line("NOTE", f"{INDEX} {case} {text}")

    @contextlib.contextmanager
    def accepted(self, case, what):
        """The checks of a case of an accepted driver: each in the grade with its detail, one line for those that passed."""
        self._folded, self._failed, before = [], False, len(self.results)
        try:
            yield
        finally:
            names, self._folded, self._failed = self._folded, None, False
            total = len(self.results) - before
            if names:
                said = ", ".join(names)
                self._line("PASS", f"{INDEX} {case} accepted case: {len(names)} of {total} checks of {what} passed"
                                   + (f", {said}" if len(said) <= 260 else "")
                                   + ": each is in grade.json with its detail, and its notes beside them")


class CellView:
    """The checks of one cell of the gNB, as an accepted driver makes them: each case under the name of its cell.

    Where the configuration accepts a cell as blocked, a check of that cell that does not hold
    fails no gate: it is kept with its detail, said as such, and the row of the cell is blocked
    with it. Without that decision in the configuration every check fails as it does elsewhere.
    """

    def __init__(self, grader, cell, tolerant):
        self.grader, self.cell, self.tolerant = grader, cell, tolerant
        self.withheld, self.made, self._case = [], 0, None
        self._hold, self.held = (), []

    def named(self, case):
        return f"{self.cell} {self._case or case}"

    def check(self, case, name, passed, detail):
        label = name if self._case is None or self._case == case else f"{case} {name}"
        self.made += 1
        if not passed and name in self._hold:
            # A check that an accepted driver makes with no share of its own: it is held with its detail, and
            # settle() says it, as it was made or as what the launch holds shows it.
            self.held.append({"case": case, "check": name, "detail": gs.printable(str(detail)),
                              "notes": len(self.grader.notes)})
            self.made -= 1
            return False
        if not passed and self.tolerant:
            self.withheld.append({"case": self.named(case), "check": label, "detail": gs.printable(str(detail))})
            self.grader.check(self.named(case), f"blocked ({label})", True,
                              "BLOCKED CELL, accepted as blocked by the configuration. This check did not hold: "
                              + str(detail))
            return False
        return self.grader.check(self.named(case), label, passed, detail)

    def note(self, case, text):
        self.grader.note(self.named(case), text)

    def say(self, case, text):
        """A note that is printed where it is made, inside an accepted case as well: an event of a launch."""
        self.grader.notes.append({"case": self.named(case), "note": gs.printable(str(text))})
        self.grader._line("NOTE", f"{INDEX} {self.named(case)} {text}")

    @contextlib.contextmanager
    def under(self, case, what, hold=()):
        """Every check that an accepted driver makes inside is a check of one case of this step, folded.

        A check named in hold that does not pass is not said when it is made: settle() says it.
        One that was held and never settled is said as it was made when the case ends.
        """
        self._case, self._hold = case, tuple(hold)
        try:
            with self.grader.accepted(f"{self.cell} {case}", what):
                try:
                    yield
                finally:
                    self._hold = ()
                    for item in list(self.held):
                        self.settle(item, [item["detail"]], None)
        finally:
            self._case = None

    def settle(self, item, problems, passed_detail):
        """Say a held check: failed with its problems, or passed with what the launch holds."""
        self.held.remove(item)
        hold, self._hold = self._hold, ()
        try:
            if not problems:
                return self.check(item["case"], item["check"], True, passed_detail)
            made = self.check(item["case"], item["check"], False, "; ".join(problems))
        finally:
            self._hold = hold
        for note in self.grader.notes[item["notes"]:]:
            # What the accepted case noted behind the check while it was held: the end of a log among it.
            self.grader._line("NOTE", f"{INDEX} {note['case']} {note['note']}")
        return made

    def failed(self):
        """The checks of this cell that did not hold: those the grade failed, and those that were withheld."""
        prefix = self.cell + " "
        return [item for item in self.grader.results if item["case"].startswith(prefix) and not item["passed"]] \
            + self.withheld


# ---------------------------------------------------------------- the accepted drivers
def load_driver(path, names, label):
    """An accepted driver, loaded as it is: this step runs its cases and edits none."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"the accepted driver {path} is not a file")
    spec = importlib.util.spec_from_file_location(f"{label}_accepted_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in names:
        if getattr(module, name, None) is None:
            raise ConfigError(f"the accepted driver {path.name} has no {name}: this step runs its cases as they are")
    return module


# ---------------------------------------------------------------- the configuration
def setting_of(item):
    if not isinstance(item, list) or len(item) != 2:
        raise ConfigError("an overlap setting of the launch is a pair: the window phase and the sensor load")
    return {"window_phase": item[0], "sensor_load": item[1]}


def load_config(path):
    config = read_json(path, "the configuration")
    if not isinstance(config, dict) or set(config) != set(CONFIG_FIELDS) or config["schema"] != CONFIG_SCHEMA \
            or config["selector"] != SELECTOR or config["index"] != INDEX:
        raise ConfigError(f"the configuration must be a {CONFIG_SCHEMA} object of {INDEX} for the selector {SELECTOR}, "
                          "with exactly " + ", ".join(CONFIG_FIELDS))
    cells = config["cells"]
    if not isinstance(cells, list) or not cells or len({item.get("cell") for item in cells if isinstance(item, dict)}) \
            != len(cells):
        raise ConfigError("cells lists the cells of the step, each once, in the order of their launch")
    for item in cells:
        if not isinstance(item, dict) or set(item) != set(CELL_FIELDS) or type(item["s51"]) is not bool:
            raise ConfigError("a cell requires exactly " + ", ".join(CELL_FIELDS) + ", and s51 is true or false")
        sensor = item["sensor"]
        if not isinstance(sensor, dict) or set(sensor) != {"of", "run"} or sensor["of"] not in sp.SENSOR_SOURCES:
            raise ConfigError(f"the sensor of the cell {item['cell']} names where it is taken from, one of "
                              + " and ".join(sp.SENSOR_SOURCES) + ", and its run or null")
        expect = item["expect"]
        if not isinstance(expect, dict) or set(expect) != {"min_admitted", "min_complete_windows"} \
                or any(type(value) is not int or value < 1 for value in expect.values()):
            raise ConfigError(f"expect of the cell {item['cell']} requires exactly min_admitted and "
                              "min_complete_windows, positive integers")
    if config["cells"][0]["s51"]:
        raise ConfigError("the first cell is the cell at which the gNB is accepted: the checks of Sprint 5.1 are asked "
                          "for at a cell behind it")
    known = [item["cell"] for item in cells]
    blocked = config["accept_blocked"]
    if not isinstance(blocked, list) or any(name not in known[1:] for name in blocked) or len(set(blocked)) != len(blocked):
        raise ConfigError("accept_blocked names cells of this configuration behind the first one, each once, or none: "
                          "the cell at which the gNB is accepted cannot be accepted as blocked")
    if type(config["stop_after_grants"]) is not int or config["stop_after_grants"] < 1:
        raise ConfigError("stop_after_grants is a positive integer")
    try:
        ds.check_ring(config["ring"])
        window = config["window"]
        if not isinstance(window, dict) or set(window) != {"period_slots", "slots"}:
            raise DuSensingError("window requires exactly period_slots and slots")
        ds.windows([], [], [], window["period_slots"], window["slots"])
    except DuSensingError as error:
        raise ConfigError(str(error)) from None
    sensor = config["sensor"]
    if not isinstance(sensor, dict) or set(sensor) != set(SENSOR_FIELDS) or sensor["wait"] not in ("spin", "wait") \
            or not isinstance(sensor["budget_us"], list) or len(sensor["budget_us"]) != 4 \
            or type(sensor["record_bytes"]) is not int or sensor["record_bytes"] < 32768 \
            or not isinstance(sensor["engines_of"], str):
        raise ConfigError("sensor requires " + ", ".join(SENSOR_FIELDS) + ": four budgets, record_bytes from 32768, and "
                          "the host of the protocol draft whose engines the job of I-06 is compared with")
    mps = config["mps"]
    if not isinstance(mps, dict) or set(mps) != {"pipe_dir", "log_dir", "inventory_period_ms"}:
        raise ConfigError("mps requires exactly pipe_dir, log_dir and inventory_period_ms")
    if not isinstance(config["timeouts"], dict) or set(config["timeouts"]) != set(run_du.TIMEOUT_FIELDS):
        raise ConfigError("timeouts requires exactly " + ", ".join(run_du.TIMEOUT_FIELDS))
    launch = config["launch"]
    if not isinstance(launch, dict) or list(launch) != [name for name in gs.ENTRIES if name in launch] \
            or gs.BASE_ENTRY not in launch or any(not isinstance(value, list) or not value for value in launch.values()):
        raise ConfigError("launch names entries of gpu_sharing in the order of the registry, each with its overlap "
                          f"settings, and {gs.BASE_ENTRY} among them")
    if type(config["warmup"]) is not int or not 0 <= config["warmup"] <= 4:
        raise ConfigError("warmup is a count of launches from 0 to 4")
    census = config["census"]
    if not isinstance(census, dict) or set(census) != {"grants"} or type(census["grants"]) is not int \
            or census["grants"] < 1:
        raise ConfigError("census requires exactly grants, the declared grants of its one launch")
    expect = config["expect"]
    if not isinstance(expect, dict) or set(expect) != {"min_window_share", "max_unanswered_share"} \
            or not isinstance(expect["min_window_share"], (int, float)) or not 0 < expect["min_window_share"] <= 1:
        raise ConfigError("expect requires exactly min_window_share, a share up to 1, and max_unanswered_share")
    try:
        sp.allowed_unanswered(1, expect["max_unanswered_share"])
    except SplitProfilesError as error:
        raise ConfigError(f"expect.max_unanswered_share: {error}") from None
    return config


def soak_config(config, cell, soak):
    """The configuration of the driver of I-04 for one cell of this step, checked by that driver."""
    made = {"schema": soak.CONFIG_SCHEMA, "selector": soak.SELECTOR, "index": soak.INDEX,
            "grants_driver": config["grants_driver"], "grants_config": cell["grants_config"],
            "du_build": config["du_build"], "adapter_build": config["adapter_build"], "core_build": config["core_build"],
            "cell": cell["cell"], "allocation": cell["allocation"], "stop_after_grants": config["stop_after_grants"],
            "ring": config["ring"], "window": config["window"],
            "sensor": dict({key: value for key, value in config["sensor"].items() if key != "engines_of"},
                           s36_run=cell["sensor"]["run"] if cell["sensor"]["of"] == "s36" else None),
            "mps": config["mps"], "timeouts": config["timeouts"], "arms": list(ds.ARMS), "expect": cell["expect"]}
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "du-soak-config.json"
        write_json(path, made)
        try:
            return soak.load_config(path)
        except soak.ConfigError as error:
            raise ConfigError(f"the accepted driver of I-04 refuses the configuration of the cell {cell['cell']}: "
                              f"{error}") from None


def matrix_job(config, cell):
    """The directory of the kept job of I-06 that a cell takes its sensor from."""
    if cell["sensor"]["run"]:
        return Path(cell["sensor"]["run"]) if Path(cell["sensor"]["run"]).is_absolute() else ROOT / cell["sensor"]["run"]
    job_of = read_json(ROOT / config["matrix_study"], "the study that names the job of I-06")["job_of"]
    return ROOT / "results" / "runs" / f"i06-matrix-{job_of['plan_sha256_16']}"


def resolve_sensor(config, cell, state):
    """The sensor of a cell: the engine of the accepted Sprint 3.6 run, or the deployed chain of the job of I-06."""
    if cell["sensor"]["of"] == "s36":
        try:
            made = state["soak"].resolve_sensor(cell["soak_config"])
        except state["soak"].ConfigError as error:
            raise ConfigError(str(error)) from None
        return dict(made, of="s36", said=f"the engine {str(made['engine_sha256'])[:16]} of the accepted Sprint 3.6 run "
                                         f"{made['s36_run'].name}, built from the artifact "
                                         f"{made['artifact_sha256'][:16]} of {made['s35_run'].name}")
    try:
        made = sp.matrix_sensor(matrix_job(config, cell), cell["cell"],
                                state["protocol"]["engines"].get(config["sensor"]["engines_of"]))
    except SplitProfilesError as error:
        raise ConfigError(str(error)) from None
    return dict(made, said=f"the deployed chain {made['artifact_id']} of {sp.MATRIX_INDEX}: the engine "
                           f"{made['engine_sha256'][:16]} of the artifact {made['artifact_sha256'][:16]}, in the kept "
                           f"job {made['job'].name}, by the hashes of the protocol draft")


def resolve(config, only=None):
    """The inputs of a run that need no build: the drivers, the profiles at their cells, the cells and their pairs."""
    grants = load_driver(ROOT / config["grants_driver"], GRANTS_NAMES, "du_grants")
    soak = load_driver(ROOT / config["soak_driver"], SOAK_NAMES, "du_soak")
    sharing = load_driver(ROOT / config["sharing_driver"], SHARING_NAMES, "memory_paths")
    known = [item["cell"] for item in config["cells"]]
    if only is not None and only not in known:
        raise ConfigError(f"--only names the cell {only}, and the configuration holds " + ", ".join(known))
    try:
        accepted = dg.load_profile(ROOT / config["accepted_profile"])
        cells = workshop.load_cells(ROOT / CELLS_FILE)
        protocol = workshop.load_json(ROOT / PROTOCOL_FILE)
        family = workshop.families_of(protocol)[gs.FAMILY]
    except (DuGrantsError, WorkshopError) as error:
        raise ConfigError(str(error)) from None
    if sorted(family["vary"]) != sorted(gs.VARY):
        raise ConfigError(f"the family {gs.FAMILY} of the protocol varies {family['vary']}, and this step {list(gs.VARY)}")
    made = []
    for cell in config["cells"]:
        if only is not None and cell["cell"] != only:
            continue
        item = dict(cell, soak_config=soak_config(config, cell, soak))
        try:
            item["setup"] = setup = soak.resolve(item["soak_config"])
        except soak.ConfigError as error:
            raise ConfigError(str(error)) from None
        profile = setup["profile"]
        reserved = setup["grants_config"]["limits"]["max_grants"]
        if config["census"]["grants"] > reserved:
            raise ConfigError(f"the launch of the census declares {config['census']['grants']} grants, beyond the "
                              f"{reserved} that the accepted configuration of the cell {cell['cell']} reserves")
        item["record"] = record = read_json(setup["cell_file"], "the registered cell")
        try:
            item["facts"] = sp.check_at_cell(profile, record, accepted)
            sp.check_base_grant(profile, record, read_json(ROOT / profile["grant_set"]["base_grant"], "the base grant"))
            slots = record["tdd"]["ul_slots"]
            if list(config["window"]["slots"]) != list(slots) or config["window"]["period_slots"] != \
                    len(record["tdd"]["pattern"]):
                raise SplitProfilesError(f"the window of the step is the uplink slots of a TDD period of the cell "
                                         f"{cell['cell']}: {slots} of {len(record['tdd']['pattern'])}")
            sharing_record = gs.load_sharing(ROOT / config["sharing"], len(slots))
            if sp.RECEIVER not in sharing_record["receivers"]:
                raise SplitProfilesError(f"the sharing record does not name the receiver {sp.RECEIVER}")
            launch = {entry: [gs.check_setting(setting_of(pair), len(slots)) for pair in settings]
                      for entry, settings in config["launch"].items()}
            offered = gs.settings_of(sharing_record, len(slots))
            for entry, settings in launch.items():
                for setting in settings:
                    if setting not in offered:
                        raise SplitProfilesError(f"launch.{entry} names the overlap setting {gs.setting_name(setting)}, "
                                                 "which the sharing record does not hold")
            base = next((entry for entry in cells if entry["id"] == cell["base_cell"]), None)
            if base is None or base["family"] != gs.FAMILY or base["cell_profile"] != cell["cell"] \
                    or base["run"]["axes"]["gpu_sharing"] != gs.BASE_ENTRY or base["run"]["axes"]["split"] != sp.SPLIT \
                    or sp.LABEL not in (base.get("labels") or []):
                raise SplitProfilesError(f"base_cell names the planned cell of the family {gs.FAMILY} at {cell['cell']} "
                                         f"with the entry {gs.BASE_ENTRY} on the split {sp.SPLIT} and the label "
                                         f"{sp.LABEL}: {cell['base_cell']} is not it")
            prefix = cell["base_cell"].rsplit("-" + gs.BASE_ENTRY, 1)[0]
            planned = [entry for name, settings in launch.items() for entry in gs.cells_of(base, [name], settings, prefix)]
            if launch[gs.BASE_ENTRY][0] != {key: sharing_record["base"][key] for key in gs.FACTORS}:
                raise SplitProfilesError(f"the first overlap setting of {gs.BASE_ENTRY} is the base of every pair")
            pairs = gs.check_pairs(planned, sharing_record, workshop.check_pair)
        except (SplitProfilesError, SharingError, WorkshopError, DuGrantsError) as error:
            raise ConfigError(f"{cell['cell']}: {error}") from None
        item.update(profile=profile, launch=launch, planned=planned, pairs=pairs, sharing_record=sharing_record,
                    tolerant=cell["cell"] in config["accept_blocked"])
        made.append(item)
    return {"grants": grants, "soak": soak, "sharing": sharing, "accepted": accepted, "protocol": protocol, "cells": made,
            "config": config, "only": only, "known": known}


def launches_of(cell, config):
    """The launches of one cell of the gNB: its arms, its sharing cells, its census and the checks of Sprint 5.1."""
    count = sum(len(settings) for settings in cell["launch"].values())
    s51 = len(cell["setup"]["grants_config"]["arms"]) if cell["s51"] else 0
    return count, s51 + len(ds.ARMS) + count * (len(ds.ARMS) + config["warmup"]) + 1


def build_state(name, action):
    """For --plan: what this host holds of one build or run of record, in one line. Nothing is built."""
    try:
        return f"  {name}: {action()}"
    except Exception as error:  # every reader has its own error type: whatever one raises is the state
        return f"  {name}: not on this host ({type(error).__name__}: {str(error)[:160]})"


def plan(config, args):
    found = resolve(config, args.only)
    print(f"{SELECTOR}: {INDEX}, the gNB of record at " + " and then at ".join(cell["cell"] for cell in found["cells"])
          + (f" (--only {args.only}: a quick check, and no run of the step)" if args.only else ""))
    for name in (args.config, ROOT / config["grants_driver"], ROOT / config["soak_driver"], ROOT / config["sharing_driver"],
                 ROOT / config["accepted_profile"], ROOT / config["sharing"], ROOT / CELLS_FILE, ROOT / PROTOCOL_FILE,
                 ROOT / "scripts" / "run_sharing.py", ROOT / "scripts" / "run_du.py",
                 ROOT / "src" / "ocudu_cuda_isac" / "episodes" / "split_profiles.py"):
        print(f"  {shown(name)}: {digest(name)[:16]}")
    states = [
        build_state("DU build", lambda: "verified, du_gnb " + native_du.verified_receipt(
            args.du_build or ROOT / config["du_build"])["executables"]["du_gnb"]["sha256"][:12]),
        build_state("O3 adapter", lambda: "verified, obs_tail " + native_adapter.verified_receipt(
            ROOT / config["adapter_build"])["executables"]["obs_tail"]["sha256"][:12]),
        build_state("sensing core", lambda: "verified, sense_host " + native_core.verified_receipt(
            ROOT / config["core_build"])["executables"]["sense_host"]["sha256"][:12])]
    total = 0
    for cell in found["cells"]:
        profile, facts, setup = cell["profile"], cell["facts"], cell["setup"]
        allocation = setup["allocation"]
        where = ds.place(0, allocation["prb_start"], allocation["prb_count"], profile["carrier"]["grid_size_rb"])
        cells, launches = launches_of(cell, config)
        total += launches
        print(f"  cell {cell['cell']}: profile {profile['profile_id']} "
              f"{digest(ROOT / setup['grants_config']['profile'])[:16]}, {facts['grid_size_rb']} blocks, split "
              f"{profile['split']}, binary {profile['binary']['name']}, timing label {profile['timing_label']}; "
              f"allocations " + ", ".join(f"{name} blocks {first} to {last}" for name, (first, last)
                                          in facts["allocations"].items())
              + f"; launched on {cell['allocation']}, a record of {where['subcarrier_count']} of "
              f"{where['frame_subcarriers']} subcarriers, {where['covered']:.3f} of the frame")
        print(f"    {shown(ROOT / cell['grants_config'])}: {digest(ROOT / cell['grants_config'])[:16]}; "
              f"{shown(setup['cell_file'])}: {digest(setup['cell_file'])[:16]}; the checks of Sprint 5.1 "
              + ("run at this cell" if cell["s51"] else "are those of its accepted run and are not repeated")
              + ("; a check that does not hold blocks the row of this cell and fails no gate (accept_blocked)"
                 if cell["tolerant"] else ""))
        print(f"    {cells} sharing cells from {cell['base_cell']}, {len(cell['pairs'])} pairs; {launches} launches: "
              + "; ".join(f"{entry} " + " ".join(gs.setting_name(setting) for setting in settings)
                          for entry, settings in cell["launch"].items()))
        for first, second, key in cell["pairs"]:
            print(f"    pair {first} against {second}: {key}")
        states.append(build_state(f"sensor at {cell['cell']}", lambda cell=cell: resolve_sensor(config, cell, found)["said"]))
    print(f"  arms: {', '.join(ds.ARMS)}; {config['stop_after_grants']} declared grants per launch, "
          f"{config['census']['grants']} in the launch of the census; window: slots {config['window']['slots']} of a "
          f"period of {config['window']['period_slots']}; label {sp.LABEL}; receiver {sp.RECEIVER} by "
          f"{run_sharing.RECEIVERS[sp.RECEIVER]['launcher']}; {total} launches in all")
    for line in states:
        print(line)
    absent = sum("not on this host" in line for line in states)
    print(f"{SELECTOR}: the plan resolves; {absent} of {len(states)} builds and runs of record are not on this host; "
          "nothing was launched or written")
    return 0


# ---------------------------------------------------------------- one launch of the gNB under a sharing entry
class Launch:
    """One launch of the gNB: its arm under its entry, its specification, its record, and what it wrote, verified."""

    def __init__(self, entry, parameters, arm, setting, label, directory, place, grants, profile=None, graded=True):
        self.entry, self.parameters, self.arm, self.setting = entry, parameters, arm, setting
        self.label, self.directory, self.place, self.grants = label, directory, place, grants
        self.profile, self.graded = profile, graded
        self.name = arm    # the accepted payload comparison names a launch by its arm
        self.plan = self.record = self.run = self.account = self.said = self.observer = self.found = self.sensor = None
        self.consumer_counts, self.log_text, self.problems, self.events = None, "", [], None

    def ok(self):
        return not self.problems and self.record is not None and self.record["status"] == "launched"

    def told(self):
        return "; ".join(self.problems[:2]) or "clean"

    def inner(self):
        return (self.record or {}).get("launch") or {}


def build_spec(state, cell, item):
    """The sharing-arm/v1 specification of one launch, with the plan and the configuration of its DU written."""
    config, setup, where = state["config"], cell["setup"], item.directory
    grants_config, tools = setup["grants_config"], state["tools"]
    (where / "du").mkdir(parents=True)
    run_id = f"{state['run_id']}-{item.label}"
    limits = dict(grants_config["limits"], stop_after_grants=item.grants)
    item.plan = dg.du_plan(run_id, item.arm, where / "du", setup["profile"], cell["members"], cell["tb_paths"],
                           cell["stimuli"], grants_config["order"], limits, dict(grants_config["tap"], mode="none"))
    write_json(where / "plan.json", item.plan)
    (where / "gnb.yml").write_text(dg.arm_configuration(item.profile or setup["profile"], cell["allocation"],
                                                        where / "gnb.log", grants_config["time_scaling"]), encoding="ascii")
    observer = consumer = None
    kind = ds.CONSUMERS[item.arm]
    if kind is not None:
        (where / "ring").mkdir()
        (where / "consumer").mkdir()
        socket, observer, room = where / "ring" / "o3.sock", where / "observer.json", item.grants + 64
        write_json(observer, ds.check_observer_plan(ds.observer_plan(run_id, item.arm, socket, config["ring"])))
        if kind == "obs_tail":
            consumer = run_du.consumer_spec("obs_tail", run_m1.tail_command(
                tools["obs_tail"], socket, where / "consumer", room, config["sensor"]["wait"],
                config["sensor"]["record_bytes"]), False)
        else:
            # The sensor of the study, with the command of sense_host, the overlap setting of the cell and room
            # for every submission of every window.
            sensor, ready, load = cell["sensor_made"], where / "consumer.ready", item.setting["sensor_load"]
            command = run_m1.sense_host_command(
                tools[gs.TOOL], socket, sensor["artifact_dir"], where / "consumer", ready, sensor["artifact_sha256"],
                sensor["engine_dir"], "cuda", "tensorrt", config["sensor"]["wait"], "immediate", 0,
                config["sensor"]["budget_us"], room * load + 1024, room)
            command += ["--window-phase", item.setting["window_phase"], "--sensor-load", load]
            consumer = run_du.consumer_spec("sense_host", command, True, ready)
    timeouts = dict(config["timeouts"], run_s=min(float(config["timeouts"]["run_s"]), state["grants"].launch_seconds(
        grants_config, {"stop_after_grants": item.grants})))
    inner = run_du.arm_spec(item.arm, setup["facts"]["path"], where / "gnb.yml", where / "plan.json", observer, consumer,
                            run_sharing.OUTSIDE[sp.RECEIVER] if item.entry == "time_slicing" else "mps", timeouts,
                            config["mps"]["inventory_period_ms"])
    return run_sharing.arm_spec(sp.RECEIVER, item.entry, item.parameters, item.arm,
                                item.setting if item.arm in gs.SENSOR_ARMS else None, inner)


def launch_events(state, grants_config, run, account, log_text):
    """(events, problems) of one launch of the gNB: what did not end as its class says, held to the declared share."""
    found = sp.grant_events(run.grants, run.radio, grants_config["order"], grants_config["tail_grants"], log_text)
    problems = sp.judge_events(found, run.report.get("ledger"), state["config"]["expect"]["max_unanswered_share"])
    if not account["outcomes"]["decoded"]:
        problems.append("no known payload was decoded")
    return found, problems


def unanswered_said(found, share, ledger=None):
    """The grants without a result of a launch that holds under the declared share, in one line."""
    allowed = sp.allowed_unanswered(found["admitted"], share)
    return (f"REAL TIME NOT KEPT: {found['unanswered_count']} of {found['admitted']} admitted grants are without a "
            f"result, within the {allowed} that the declared share {share:g} allows; {sp.ledger_said(ledger)}. "
            "Recorded with the row and not graded: "
            + "; ".join(sp.event_said(item) for item in found["unanswered"][:2]))


def read_launch(state, cell, item):
    """What a launch wrote, verified. Whatever does not verify is a problem of the launch."""
    setup, where = cell["setup"], item.directory
    inner = item.record["launch"]
    statuses = {process["role"]: process["status"] for process in inner["processes"]}
    item.problems += inner["problems"]
    for role, status in statuses.items():
        if status != 0:
            item.problems.append(f"the {role} process ended with status {status} ({item.place}/{role}.log)")
    if inner["stopped_by_the_launcher"]:
        item.problems.append("the DU did not close at its declared grants and had to be stopped")
    kind = ds.CONSUMERS[item.arm]
    try:
        log_text = (where / "du.log").read_text(errors="replace") if (where / "du.log").is_file() else ""
        item.log_text = (where / "gnb.log").read_text(errors="replace") if (where / "gnb.log").is_file() else ""
        item.said = dg.check_startup(setup["profile"], log_text)
        item.run = dg.Run(where / "du")
        report = item.run.report
        if report["closed"] is not True or report["run_id"] != item.plan["run_id"] or item.said["tap"] != "none":
            item.problems.append(f"the DU reports the run {report['run_id']}, closed {report['closed']}, with the tap "
                                 f"{item.said['tap']}")
        item.account = account = dg.recount(item.run, item.plan, cell["tb_bytes"])
        write_json(where / "account.json", account)
        if account["violations"] or account["offered"] != account["keys"] or account["offered"] < item.grants:
            item.problems.append(f"the account of the launch does not hold: {account['offered']} offered grants under "
                                 f"{account['keys']} keys, {len(account['violations'])} violation(s)"
                                 + (f", first: {account['violations'][0]}" if account["violations"] else ""))
        item.events, faults = launch_events(state, setup["grants_config"], item.run, account, item.log_text)
        if item.graded:
            item.problems += faults
            if account["admissions"]["admitted"] < cell["expect"]["min_admitted"] * item.grants \
                    / state["config"]["stop_after_grants"]:
                item.problems.append(f"{account['admissions']['admitted']} grants are members of the allocation "
                                     f"{cell['allocation']}")
        label = inner["sharing"]
        wanted = run_sharing.OUTSIDE[sp.RECEIVER] if item.entry == "time_slicing" else "mps"
        if label["label"] != wanted or (wanted == "mps" and not label["verified"]):
            item.problems.append(f"the launch does not carry the label {wanted}: {label['reason']}")
        if kind is None:
            return item
        said = run_du.observer_said(log_text)
        if said["start"] is None or said["end"] is None:
            item.problems.append("the observer of the DU printed no start or end line")
        item.observer = ds.ObserverRun(where / "du")
        item.found = found = ds.reconcile(item.observer.report, item.observer.lines, item.run.grants, item.run.radio)
        write_json(where / "reconcile.json", found)
        if found["violations"] or not found["outcomes"]["published"] or item.observer.report["label"] != sp.LABEL:
            item.problems.append(f"the observer does not reconcile: {len(found['violations'])} violation(s)"
                                 + (f", first: {found['violations'][0]}" if found["violations"] else "")
                                 + f"; {found['outcomes']['published']} records published under the label "
                                 f"{item.observer.report['label']}")
        if kind == "obs_tail":
            item.consumer_counts = counts = json.loads((where / "consumer" / "consumer.json").read_text()).get("counts", {})
            if counts.get("read") != found["outcomes"]["published"] or counts.get("stale", 0) != 0:
                item.problems.append(f"obs_tail read {counts.get('read')} of {found['outcomes']['published']} published "
                                     f"records, {counts.get('stale', 0)} stale")
        elif statuses.get("consumer") == 0:
            item.sensor = gs.open_overlap(where / "consumer")
    except Exception as error:  # every reader has its own error type: whatever one raises is a problem of the launch
        item.problems.append(f"an output does not verify: {type(error).__name__}: {error}")
    return item


def launch_arm(state, cell, item):
    """Launch one arm of the gNB under its entry, by the launcher of I-05, and verify what it wrote."""
    try:
        spec = build_spec(state, cell, item)
        write_json(item.directory / "spec.json", spec)
        item.record = run_sharing.launch(spec, item.directory, state["daemon"], state["host"],
                                         receivers=state.get("receivers"))
        write_json(item.directory / "launch.json", item.record)
    except (run_sharing.LaunchError, run_m1.LaunchError, run_du.LaunchError, SharingError, DuGrantsError, DuSensingError,
            OSError) as error:
        item.problems.append(f"the arm was not launched: {error}")
        return item
    if item.record["status"] != "launched":
        return item    # blocked before a process existed, or not read back: the case of the entry says which
    return read_launch(state, cell, item)


def log_tail(item, lines=3):
    """The last lines of the logs of the processes of a launch that did not end with the status zero.

    Where every process ended with the status zero and the launch is no clean one all the same,
    the end of the log of each is given: what a launch printed is what a cause is read from.
    """
    found = []
    processes = item.inner().get("processes", [])
    wanted = [process for process in processes if process["status"] != 0] or processes
    for process in wanted:
        try:
            text = (item.directory / process["log"]).read_text(errors="replace")
        except OSError:
            continue
        kept = [line.strip()[:260] for line in text.splitlines() if line.strip()][-lines:]
        found += [f"{item.place}/{process['log']}: {line}" for line in kept]
    return found


def radio_row(item):
    """The radio side of one launch: what was offered and decoded, the service time, and whether real time was kept."""
    account = item.account
    times = ds.radio_times(item.run.grants, item.run.radio)
    return {"offered": account["offered"], "admitted": account["admissions"]["admitted"],
            "outcomes": account["outcomes"], "decoded": account["outcomes"]["decoded"],
            "crc_fail": account["outcomes"]["crc_fail"], "service": times["grid_to_result_members"],
            "service_all_results": times["grid_to_result_all"],
            "real_time": sp.real_time(account, item.log_text, item.events),
            "directory": item.place}


class Quiet:
    """Collects the checks of an accepted case without a line: the case of this step says them in its own."""

    def __init__(self):
        self.results = []

    def check(self, case, name, passed, detail):
        self.results.append({"check": f"{case} {name}", "passed": bool(passed), "detail": gs.printable(str(detail))})
        return bool(passed)

    def note(self, case, text):
        pass


def kept_real_time(rows):
    late = sum(row["real_time"]["late"] for row in rows)
    unanswered = sum(max(row["real_time"]["missing"], row["real_time"].get("unanswered", 0)) for row in rows)
    return late == 0 and unanswered == 0, f"{late} grants too late and {unanswered} without a result"


def cell_said(row, brief):
    """One executed sharing cell in one line of the grade: what is graded of it, then what is recorded and not graded."""
    beside, radio = row["sensor"], row["radio"]
    windows, seen, overlap = beside["windows"], beside["sensor_windows"], beside["overlap"]
    kept, said = kept_real_time(list(radio.values()))
    text = (f"{seen['of_complete']} of {windows['complete']} complete windows of the phase {row['window_phase']} "
            f"submitted, {beside['counts']['submissions']} submissions, every line {sp.LABEL} and refused by a detection "
            f"count; the known payloads decode alike with the tap off and in both arms with a ring. Overlap, measured: "
            f"{overlap['overlapping']} of {overlap['submissions']} submissions meet a decode of the gNB "
            f"({overlap['fraction']:.3f}), {overlap['decodes_met']} of {overlap['decodes']} decodes met")
    text += (f", shared {brief(overlap['shared_us'])}: a contention cell" if overlap["contention_cell"]
             else ": no contention cell, it compares nothing about contention")
    return text + (f". Recorded, not graded, us median/p99/max: PUSCH service {brief(radio['tap_off']['service'])} tap "
                   f"off, {brief(radio['capture_only']['service'])} capture only, "
                   f"{brief(radio['concurrent']['service'])} concurrent; sensor latency "
                   f"{brief(beside['times']['cusense_boundary'])}, one submission {brief(beside['times']['on_device'])}; "
                   + ("real time kept in the three arms" if kept else f"REAL TIME NOT KEPT: {said}"))


# ---------------------------------------------------------------- one entry at one cell of the gNB
def run_entry(view, state, cell, entry, rows):
    """The sharing cells of one entry at one cell of the gNB. Every cell starts from its own state of the daemon.

    Appends one row per sharing cell to rows. The first cell of an entry that is blocked blocks
    the cells behind it with its reason: what a release does not offer, it does not offer twice.
    """
    config, record, daemon, soak = state["config"], cell["sharing_record"], state["daemon"], state["soak"]
    settings = cell["launch"][entry]
    parameters = {key: value for key, value in record["entries"][entry].items() if key != "what"}
    planned = {gs.setting_name(setting): next(item for item in cell["planned"]
                                              if item["run"]["axes"]["gpu_sharing"] == entry
                                              and item["factors"] == setting) for setting in settings}
    partners = {first: (second, key) for first, second, key in cell["pairs"]}
    base = entry == gs.BASE_ENTRY
    root = cell["out"] / "sharing" / entry
    brief = state["sharing"].brief

    def block(reason, behind, launches=()):
        for setting in behind:
            item = planned[gs.setting_name(setting)]
            rows.append({"id": item["id"], "cell": cell["cell"], "receiver": sp.RECEIVER, "entry": entry,
                         "window_phase": setting["window_phase"], "sensor_load": setting["sensor_load"],
                         "status": "blocked", "reason": reason, "paired_with": partners.get(item["id"], (None, None))[0],
                         "varies": partners.get(item["id"], (None, None))[1],
                         "daemon": {"mode": gs.DAEMON_MODES[entry], "cell_steps": list(daemon.cell_steps)},
                         "launches": [launch.place for launch in launches]})
        view.check(entry, "blocked", not base,
                   f"BLOCKED CELL: {', '.join(planned[gs.setting_name(setting)]['id'] for setting in behind)}: the "
                   f"entry {entry} is no run beside the gNB on this host and no default stands in its place"
                   + (": the base of every pair cannot be blocked" if base else "") + f". Reason: {str(reason)[:360]}")

    ran, failed = [], []
    for position, setting in enumerate(settings):
        name = gs.setting_name(setting)
        refusal = daemon.open_cell(entry, parameters)
        state["daemon_states"][planned[name]["id"]] = {"mode": daemon.mode, "cell_steps": list(daemon.cell_steps),
                                                       "partitions": dict(daemon.partitions), "refusal": refusal}
        if refusal is not None:
            block(refusal, settings[position:])
            break
        made = []

        def run(arm, label, made=made, setting=setting, name=name):
            item = launch_arm(state, cell, Launch(
                entry, parameters, arm, setting if arm in gs.SENSOR_ARMS else None,
                f"{cell['short']}-{entry}-{name}-{label}", root / name / label, f"sharing/{entry}/{name}/{label}",
                config["stop_after_grants"]))
            made.append(item)
            return item

        for number in range(config["warmup"]):
            run("tap_off", f"warmup-{number}")    # no sample, and graded by no check
        warm = list(made)
        made.clear()
        off, capture, beside = run("tap_off", "tap_off"), run("capture_only", "capture_only"), \
            run("concurrent", "concurrent")
        records = [item.record for item in warm + made if item.record is not None]
        status, reason = sp.sharing_state(records) if records else ("executed", None)
        first = (warm + made)[0]
        if status == "executed" and daemon.mode == "static" and not first.ok():
            # The receiver names no partition. Whether it runs beside a daemon with static partitioning is shown
            # by the first launch of the cell, which has no sensor, and is assumed nowhere.
            status, reason = "blocked", ("the receiver names no partition, and beside the daemon with static "
                                         f"partitioning the first launch of the cell did not run clean: {first.told()}")
        if status == "blocked":
            block(reason, settings[position:], warm + made)
            break
        bad = [item for item in made if not item.ok() or (item.arm == "concurrent" and item.sensor is None)]
        other, key = partners.get(planned[name]["id"], (None, None))
        if bad:
            failed.append((name, bad[0], len(bad), len(made)))
            rows.append({"id": planned[name]["id"], "cell": cell["cell"], "receiver": sp.RECEIVER, "entry": entry,
                         "window_phase": setting["window_phase"], "sensor_load": setting["sensor_load"],
                         "status": "failed", "reason": f"{bad[0].place}: {bad[0].told()}", "paired_with": other,
                         "varies": key, "launches": [item.place for item in made]})
            continue
        radio = {item.arm: radio_row(item) for item in made}
        quiet = Quiet()
        soak.run_payloads(quiet, cell["setup"], cell["members"], made)
        measured = sp.beside(beside.run.grants, beside.run.radio, beside.observer.lines, beside.sensor, config["window"],
                             setting, config["expect"]["min_window_share"])
        problems = measured.pop("problems") + [f"{item['check']}: {item['detail'][:240]}" for item in quiet.results
                                               if not item["passed"]]
        client = beside.sensor.report["client"]
        row = {
            "id": planned[name]["id"], "cell": cell["cell"], "receiver": sp.RECEIVER, "entry": entry,
            "window_phase": setting["window_phase"], "sensor_load": setting["sensor_load"], "status": "executed",
            "reason": None, "paired_with": other, "varies": key, "label": sp.LABEL,
            "setting_read_back": {"ok": beside.record["readback"]["ok"], "daemon_mode": beside.record["daemon"]["mode"],
                                  "steps": beside.record["daemon"]["cell_steps"] + beside.record["daemon"]["steps"],
                                  "partitions": beside.record["daemon"]["partitions"],
                                  "sensor_environment": beside.record["sensor_environment"],
                                  "receiver_environment": beside.record["receiver_environment"]},
            "sensor_client": {"pid": client["pid"], "multiprocessors": client["multiprocessors"],
                              "environment": client["environment"]},
            "sharing_label": "time_slicing" if entry == "time_slicing" else "mps",
            "overlap": measured["overlap"], "contention_cell": measured["contention_cell"], "radio": radio,
            "decodes_against_tap_off": quiet.results,
            "observer": {arm: {key: item.found[key] for key in ("members_dispatched", "lines", "outcomes", "credits",
                                                                "high_water", "ring")}
                         for arm, item in (("capture_only", capture), ("concurrent", beside))},
            "observer_times": ds.observer_times(beside.observer.lines), "sensor": measured,
            "launches": {"tap_off": off.place, "capture_only": capture.place, "concurrent": beside.place}}
        rows.append(row)
        ran.append({"name": name, "made": list(made), "row": row, "problems": problems, "beside": beside})

    launches = [item for done in ran for item in done["made"]]
    if ran or failed:
        if failed:
            name, item, count, of = failed[0]
            said = (f"{len(failed)} cell(s) hold a launch that did not run clean, first {name}: {count} of {of} "
                    f"launches, first {item.place}: {item.told()}")
        else:
            decoded = sum(item.account["outcomes"]["decoded"] for item in launches)
            unanswered = sum(item.events["unanswered_count"] for item in launches if item.events)
            said = (f"each of {len(ran)} cell(s) from its own state of the daemon, {gs.DAEMON_MODES[entry]}; "
                    f"{len(launches)} launches of {sp.RECEIVER} by scripts/run_sharing.py through scripts/run_du.py ended "
                    "with status 0 and every output verifies: per cell tap_off, capture_only and concurrent. In each "
                    "all that was set read back from the MPS control interface before the sensor and before the gNB "
                    f"started: {state['sharing'].readback_said(ran[0]['beside'].record)[:200]}. Every offered grant is "
                    f"in both record files once, {decoded} known payloads were decoded to their bytes and every "
                    "admitted grant that the gNB answered ended as its stimulus class says"
                    + (f", with {unanswered} without a result under the declared share, each in a note"
                       if unanswered else "")
                    + "; the observer published one record per dispatched member and every credit came back")
        view.check(entry, "launches", not failed, said)
        for line in log_tail(failed[0][1]) if failed else ():
            view.note(entry, line)
        share = config["expect"]["max_unanswered_share"]
        for item in launches:
            if item.events and item.events["unanswered_count"]:
                view.note(entry, f"{item.place}: "
                                 + unanswered_said(item.events, share, item.run.report.get("ledger")))
    for done in ran:
        view.check(entry, f"cell {done['name']}", not done["problems"],
                   cell_said(done["row"], brief) if not done["problems"] else "; ".join(done["problems"])[:520])


def settle_outcomes(view, state, grants_config, arm, min_admitted=None):
    """The check outcomes of an arm that an accepted driver ran, said by what the launch holds.

    The accepted check fails an arm for one admitted grant that did not end as its class says. It
    is held while its driver runs (CellView.under), and said here: failed, with the reading of
    this step, where a decode contradicts its class, where a result was lost on this side of the
    seam, where more grants are without a result than the declared share allows, or where one of
    the other conditions of the accepted check does not hold; passed, with the event recorded,
    where the grants without a result lie under that share. The events of the arm are kept on it
    either way, for its row.
    """
    held = [item for item in view.held if item["check"] == "outcomes"]
    if arm is None or getattr(arm, "run", None) is None or getattr(arm, "account", None) is None:
        return None    # nothing to read: what was held is said as it was made when the case ends
    log = arm.directory / "gnb.log"
    found, problems = launch_events(state, grants_config, arm.run, arm.account,
                                    log.read_text(errors="replace") if log.is_file() else "")
    arm.events = found
    account, share = arm.account, state["config"]["expect"]["max_unanswered_share"]
    admitted, decoded, failed = account["admissions"]["admitted"], account["outcomes"]["decoded"], \
        account["outcomes"]["crc_fail"]
    if not failed:
        problems.append("no grant of the CRC failure fixture failed its CRC")
    if min_admitted is not None and admitted < min_admitted:
        problems.append(f"{admitted} grants are members of the allocation, under the {min_admitted} that the "
                        "configuration expects")
    ledger, scheduler = arm.run.report.get("ledger") or {}, arm.run.report.get("scheduler") or {}
    said = unanswered_said(found, share, ledger)
    for item in held:
        view.settle(item, problems, f"{decoded} known payloads were decoded to the bytes of their transport blocks and "
                                    f"{failed} grants of the CRC failure fixture failed their CRC; {found['open_tail']} "
                                    f"grants at the close have no result. {said}")
    # The check of Sprint 5.1 on the stale results of a launch: a stale result is one that came for a grant which
    # was not waiting for it, and one may stand for each grant without a result that the launch records. A stale
    # read, a duplicate result or an overflow of the offers is no such thing and fails as accepted.
    for item in [item for item in view.held if item["check"] == "no stale read"]:
        beyond = [f"{ledger.get(name)} {name.replace('_', ' ')}" for name in ("stale_reads", "duplicate_completions")
                  if ledger.get(name)] + ([f"{scheduler.get('overflow')} offers beyond the ledger"]
                                          if scheduler.get("overflow") else [])
        stale = ledger.get("stale_completions") or 0
        if stale > found["unanswered_count"]:
            beyond.append(f"{stale} stale results beside {found['unanswered_count']} grants without a result")
        view.settle(item, ([item["detail"]] + beyond) if beyond or problems else [],
                    f"{stale} stale result(s) beside {found['unanswered_count']} grant(s) without a result that the "
                    f"launch records, no stale read, no duplicate result and no offer beyond the ledger. {said}")
    if found["unanswered_count"] and not problems:
        view.say(arm.name, f"arm {arm.name}: {said}")
    return found


# ---------------------------------------------------------------- the census
def run_census(view, state, cell):
    """One launch with the slot decisions of the scheduler in the log, and what it issued for each source."""
    case, config, daemon = "census", state["config"], state["daemon"]
    carrier = cell["profile"]["carrier"]
    refusal = daemon.open_cell(gs.BASE_ENTRY, {})
    item = Launch(gs.BASE_ENTRY, {}, "tap_off", None, f"{cell['short']}-census", cell["out"] / "census", "census",
                  config["census"]["grants"], profile=sp.census_profile(cell["profile"]), graded=False)
    if refusal is None:
        launch_arm(state, cell, item)
    view.check(case, "launch", refusal is None and item.ok(),
               f"du_gnb closed at its {item.grants} declared grants with the log options "
               + ", ".join(f"{key} {value}" for key, value in sp.CENSUS_OPTIONS.items())
               + " and the tap off; nothing of this launch is a time of the step" if refusal is None and item.ok() else
               f"the launch of the census did not run clean: {refusal or item.told()}")
    made = {"cell": cell["cell"], "profile": cell["profile"]["profile_id"], "status": "not_counted",
            "reason": refusal or item.told(), "launch": item.place, "rows": []}
    if item.run is None:
        return made
    counted = sp.census(item.log_text, carrier["scs_khz"], carrier["slots_per_frame"])
    rows = sp.source_rows(counted, cell["record"])
    by_source = {row["source"]: row for row in rows}
    readable = counted["slot_lines"] > 0 and counted["slot_lines_not_read"] == 0 \
        and counted["entries_dropped_by_the_logger"] == 0
    view.check(case, "log", readable,
               f"the log of the application holds {counted['slot_lines']} lines of slot decisions with "
               f"{counted['entries']} allocations behind them, each read; the census is taken over "
               f"{counted['window']['of']}, {counted['span_slots']} slots, {counted['seconds']:g} s" if readable else
               f"the log holds {counted['slot_lines']} lines of slot decisions that were read, "
               f"{counted['slot_lines_not_read']} in another form and {counted['entries_dropped_by_the_logger']} entries "
               f"that its logger dropped (census/gnb.log)")
    placed = [row for row in rows if row["state"] == "placed"]
    sane = readable and by_source["pusch_dmrs"]["state"] == "placed" and by_source["ssb"]["state"] == "placed"
    view.check(case, "sources", sane,
               "occasions per second that the scheduled gNB issued, with the default entry that is staged in "
               "parentheses: " + "; ".join(
                   f"{row['source']} " + (f"{row['occasions_per_second']:g}" if row["state"] == "placed" else "not placed")
                   + (f" ({row['staged']['occasions_per_second']:g})" if row["staged"] else "") for row in rows)
               if sane else "the log shows no PUSCH of a UE or no SSB: it is no census of a cell that serves a UE")
    if sane:
        account, behind = item.account, ds.tail(item.run.report)
        view.note(case, f"recorded: {len(placed)} of {len(rows)} sources are placed by the scheduler under this profile. "
                        f"The log holds {by_source['pusch_dmrs']['occasions']} PUSCH of a UE in its window, and the "
                        f"ledger of the DU {account['offered']} offered grants with {behind['grants_after_close']} "
                        "behind its close. Apart, and no occasion: "
                        f"{counted['apart']['pucch_format_0']} PUCCH of format 0, which has no DM-RS, "
                        f"{counted['apart']['csi_rs_zero_power']} zero-power CSI-RS, {counted['apart']['prach']} PRACH "
                        f"occasions (scheduled_sources.json)")
        made.update(status="counted", reason=None, rows=rows, census={key: counted[key] for key in counted
                                                                      if key != "sources"},
                    ledger={"offered": account["offered"], "grants_after_close": behind["grants_after_close"]},
                    log_options=dict(sp.CENSUS_OPTIONS))
    else:
        made["reason"] = "the log of the launch could not be read as slot decisions of a cell that serves a UE"
    return made


# ---------------------------------------------------------------- one cell of the gNB
def run_cell(grader, state, cell, receipt, guarded_in):
    """Every case of one cell of the gNB. Returns what the records of the run hold of it."""
    config, grants, soak, daemon = state["config"], state["grants"], state["soak"], state["daemon"]
    setup, profile, out = cell["setup"], cell["profile"], cell["out"]
    grants_config = setup["grants_config"]
    view = CellView(grader, cell["cell"], cell["tolerant"])
    kept = {"view": view, "arms": [], "sharing": [], "census": None, "s51": None, "payloads": None}

    def guarded(case, action, default=None):
        return guarded_in(view, case, action, default)

    def passed(*cases):
        names = {view.named(case) for case in cases}
        mine = [item for item in grader.results if item["case"] in names]
        return bool(mine) and all(item["passed"] for item in mine) \
            and not any(item["case"] in names for item in view.withheld)

    # ---- The declared set of this cell and its stimulus, by the cases of Sprint 5.1.
    def declared():
        with view.under("set", "the grant set and the stimulus of Sprint 5.1"):
            members, stores = grants.run_grant_set(view, grants_config, profile, receipt, out)
            stimuli = grants.run_stimulus(view, grants_config, profile, receipt, members, stores, out) if stores else None
        count = sp.check_grant_set(profile, read_json(out / "grant_set.json", "the generated grant set"))
        view.check("set", "at its cell", bool(stores) and bool(stimuli),
                   f"the generated set names the profile {profile['profile_id']} and the cell {cell['cell']}, and its "
                   f"{count} members are the declared set of that profile: slots {profile['grant_set']['slots']} by "
                   + ", ".join(f"{name} blocks {first} to {last}" for name, (first, last) in cell["facts"]["allocations"]
                               .items()) + f", on a carrier of {cell['facts']['grid_size_rb']} blocks")
        return members, stores, stimuli

    members, stores, stimuli = guarded("set", declared, (None, None, None))
    if not (members and stores and stimuli and passed("set")):
        return kept
    cell.update(members=members, stimuli=stimuli, tb_bytes=[len(member.grant.tb) for member in members],
                tb_paths=[Path(store.directory).resolve() / "tb.bin" for store in stores])

    # ---- The checks of Sprint 5.1 at a cell that asks for them, outside every daemon, as they were accepted.
    if cell["s51"]:
        def s51():
            daemon.quiet()
            arms = []
            with view.under("s51", "the arms, the tap, the parity and the fallbacks of Sprint 5.1 on live allocations",
                            hold=("outcomes", "no stale read")):
                for spec in grants_config["arms"]:
                    arm = grants.run_arm(view, grants_config, profile, setup["facts"], members, stores, stimuli, out, spec)
                    settle_outcomes(view, state, grants_config, arm)
                    arms.append(arm)
                tap = grants.run_tap(view, grants_config, members, arms)
                parity = grants.run_parity(view, grants_config, profile, members, stimuli, arms, out)
                fallbacks = grants.run_fallbacks(view, grants_config, arms, out)
            write_json(out / "du_account.json", {
                "schema": dg.ACCOUNT_SCHEMA, "run_id": state["run_id"], "cell": cell["cell"],
                "arms": [dict(arm.account, tap=arm.spec["tap"], allocation=arm.spec["allocation"]) for arm in arms
                         if arm.account]})
            offered = sum(arm.account["offered"] for arm in arms if arm.account)
            return {"arms": [arm.name for arm in arms], "offered": offered, "tap": tap, "parity": parity,
                    "fallbacks": fallbacks,
                    "outside_the_set": {arm.name: grants.outside(arm.run)[:6] for arm in arms if arm.run is not None}}
        kept["s51"] = guarded("s51", s51)
        if kept["s51"] and kept["s51"]["outside_the_set"]:
            first = next(iter(kept["s51"]["outside_the_set"].items()))
            view.note("s51", f"recorded: what the scheduler issued outside the declared set in the arm {first[0]}, the "
                             "most frequent first: " + ("; ".join(first[1]) or "nothing"))

    # ---- The sensor of the cell and the daemon in its default state.
    def sensor():
        made = cell["sensor_made"] = resolve_sensor(config, cell, state)
        view.check("sensor", "engine", True, f"the sensor beside the gNB at {cell['cell']} is {made['said']}")
        refusal = daemon.open_cell(gs.BASE_ENTRY, {})
        found = run_m1.Mps.inventory(daemon) if refusal is None else {"clients": {}, "devices": []}
        clients = [pid for listed in found["clients"].values() for pid in listed]
        view.check("sensor", "mps", refusal is None and len(found["devices"]) == 1 and not clients,
                   f"the MPS control daemon on {daemon.pipe_dir} was started in its default state and answers; it "
                   f"serves {len(found['devices'])} device(s) and has no client before the first arm"
                   if refusal is None and not clients else
                   f"the daemon is not in its default state without a client: {refusal or clients}")
        return made
    made = guarded("sensor", sensor)
    if not (made and passed("sensor")):
        return kept
    setup.update(tools=state["tools"], sensor=made, host=state["host"], mps=daemon)

    # ---- The arms of I-04 at this cell, by the cases of that driver.
    for name in ds.ARMS:
        def one(name=name):
            with view.under(name, f"the arm {name} of I-04", hold=("outcomes",)):
                arm = soak.run_arm(view, cell["soak_config"], setup, members, stores, stimuli, out, name)
                settle_outcomes(view, state, grants_config, arm, cell["soak_config"]["expect"]["min_admitted"])
                return arm
        arm = guarded(name, one)
        if arm is not None:
            kept["arms"].append(arm)
    if len(kept["arms"]) == len(ds.ARMS):
        def payloads():
            with view.under("payloads", "the payload comparison of I-04"):
                return soak.run_payloads(view, setup, members, kept["arms"])
        kept["payloads"] = guarded("payloads", payloads)
    done = [arm for arm in kept["arms"] if arm.account is not None]
    if done:
        for arm in done:
            # The row of the accepted driver holds two counts: the events of the arm stand beside them.
            found = getattr(arm, "events", None) or {"unanswered": [], "unanswered_count": 0}
            arm.row["real_time"].update(unanswered=found["unanswered_count"], events=found["unanswered"])
        rows = [dict(arm.row["real_time"], arm=arm.name) for arm in done]
        view.note("arms", "recorded, not graded, us median/p99/max: PUSCH service "
                  + ", ".join(f"{state['sharing'].brief(arm.row['times']['grid_to_result_members'])} {arm.name}"
                              for arm in done)
                  + "; real time: " + ", ".join(f"{row['arm']} {row['late']} too late and "
                                                f"{max(row['missing'], row.get('unanswered', 0))} without a result"
                                                for row in rows)
                  + ". The service time is from the grid of a slot to its result, over the members of the set")

    # ---- The sharing cells, entry by entry, and the census.
    if passed(*ds.ARMS):
        for entry in cell["launch"]:
            guarded(entry, lambda entry=entry: run_entry(view, state, cell, entry, kept["sharing"]))
        off = [row["radio"]["tap_off"]["service"]["median_us"] for row in kept["sharing"] if row["status"] == "executed"]
        if len(off) > 1:
            view.note("sharing", f"recorded, not graded: the median PUSCH service time of the arm tap_off over the "
                                 f"{len(off)} sharing cells of this cell of the gNB, each a launch of its own, lies "
                                 f"from {min(off):g} to {max(off):g} us: a difference between two arms inside that "
                                 "spread states no cost")
    kept["census"] = guarded("census", lambda: run_census(view, state, cell))
    return kept


# ---------------------------------------------------------------- the run
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="new directory for the run")
    parser.add_argument("--du-build", type=Path, help="DU build (default: the one the configuration names)")
    parser.add_argument("--only", help="launch at this cell alone: a quick check, and no run of the step")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan(config, args)
        state = resolve(config, args.only)
    except (ConfigError, SplitProfilesError, SharingError, WorkshopError, DuSensingError, DuGrantsError, OSError) as error:
        parser.exit(2, f"{SELECTOR}: {error}\n")
    if args.output_dir is None:
        parser.exit(2, f"{SELECTOR}: name a new directory with --output-dir, or ask for --plan\n")
    if args.output_dir.exists():
        parser.exit(2, f"{SELECTOR}: {args.output_dir} already exists. Evidence is never overwritten.\n")
    try:
        receipt = native_du.verified_receipt(args.du_build or ROOT / config["du_build"])
        adapter = native_adapter.verified_receipt(ROOT / config["adapter_build"])
        core = native_core.verified_receipt(ROOT / config["core_build"])
        for cell in state["cells"]:
            dg.check_build(cell["profile"], receipt)
    except (DuGrantsError, native_adapter.AdapterError, native_core.CoreError) as error:
        parser.exit(2, f"{SELECTOR}: {error}\n")
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    run_id = out.parent.name
    write_json(out / "du-receipt.json", receipt)
    host = run_m1.Host()
    daemon = run_sharing.Daemon(host, ROOT / config["mps"]["pipe_dir"], ROOT / config["mps"]["log_dir"])
    state.update(run_id=run_id, host=host, daemon=daemon, daemon_states={}, tools={})
    grader, measured, cells = Grade(), {}, state["cells"]
    for cell in cells:
        cell["short"] = str(cell["facts"]["bandwidth_mhz"])
        cell["out"] = out / cell["cell"]

    def guarded_in(view, case, action, default=None):
        """An unexpected fault fails its case and keeps the remaining cases. A case that made no check failed."""
        target = view or grader
        before = (view.made if view else len(grader.results))
        try:
            return action()
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            name = f"driver-error-{(view.cell + '-') if view else ''}{case}.txt"
            (out / name).write_text(traceback.format_exc())
            target.check(case, "driver", False, f"{type(error).__name__}: {error} ({name})")
            return default
        finally:
            if (view.made if view else len(grader.results)) == before:
                target.check(case, "driver", False, "the case produced no check")

    def passed(case):
        return any(item["case"] == case for item in grader.results) \
            and all(item["passed"] for item in grader.results if item["case"] == case)

    def run_build():
        first = cells[0]
        with grader.accepted("build", "the build case of Sprint 5.1"):
            built = state["grants"].run_build(grader, first["setup"]["grants_config"], first["profile"], receipt, out)
        for cell in cells:
            cell["setup"]["facts"] = dg.check_build(cell["profile"], receipt)
        path, said = state["sharing"].study_host(core)
        state["tools"].update(obs_tail=Path(adapter["executables"]["obs_tail"]["path"]),
                              sense_host=Path(core["executables"]["sense_host"]["path"]))
        state["tools"][gs.TOOL] = path
        grader.check("build", "one binary", all(tool.is_file() for tool in state["tools"].values())
                     and core["device"] == "cuda",
                     f"du_gnb {built['facts']['sha256'][:12]} is the binary of "
                     + " and of ".join(cell["profile"]["profile_id"] for cell in cells)
                     + f", with the build options each requires; obs_tail {adapter['executables']['obs_tail']['sha256'][:12]}"
                     f", sense_host {core['executables']['sense_host']['sha256'][:12]} and {gs.TOOL} {digest(path)[:12]} "
                     f"verify against their receipts, and {gs.TOOL} names the sources {core['sources_sha256'][:16]} of "
                     "its build: no native file was written or rebuilt for this step")
        return {"du_gnb": built["facts"]["sha256"], gs.TOOL: {"path": str(path), "sha256": digest(path), "said": said}}

    def run_profiles():
        accepted = state["accepted"]
        for cell in cells:
            profile, facts = cell["profile"], cell["facts"]
            count, launches = launches_of(cell, config)
            grader.check("profiles", cell["cell"], len(cell["pairs"]) == len(cell["planned"]) - 1,
                         f"{profile['profile_id']} {digest(ROOT / cell['setup']['grants_config']['profile'])[:16]} states "
                         f"the registered cell {cell['cell']}: {facts['grid_size_rb']} blocks, {facts['bandwidth_mhz']} "
                         f"MHz, uplink slots {facts['uplink_slots']}; "
                         + ("it is the accepted profile" if profile["profile_id"] == accepted["profile_id"] else
                            f"the binary, split, adapter, seam, build options and timing label of the accepted profile "
                            f"{accepted['profile_id']}, which is not edited")
                         + f"; its base grant is a grant of that cell; {count} sharing cells from {cell['base_cell']} "
                         f"with {len(cell['pairs'])} pairs through the pair checker of protocol W, "
                         + ", ".join(f"{sum(1 for pair in cell['pairs'] if pair[2] == key)} in {key}" for key in gs.VARY)
                         + f"; {launches} launches")
        return {cell["cell"]: {"cells": [item["id"] for item in cell["planned"]],
                               "pairs": [list(pair) for pair in cell["pairs"]]} for cell in cells}

    kept = {}
    try:
        measured["build"] = guarded_in(None, "build", run_build, {})
        measured["profiles"] = guarded_in(None, "profiles", run_profiles, {})
        if passed("build") and passed("profiles"):
            for cell in cells:
                cell["out"].mkdir()
                kept[cell["cell"]] = run_cell(grader, state, cell, receipt, guarded_in)
    finally:
        # Whatever happened, the daemon is left in the default state: a deployment of the demonstration follows.
        def restore():
            made = daemon.restore_default()
            grader.check("restore", "default state", made["ok"],
                         "after the last launch the daemon of this checkout was started again in the default state and "
                         "read back: " + "; ".join(f"{item['step']} {item['text'][:60]!r}" for item in made["steps"])
                         if made["ok"] else f"the default state does not read back: {made['reason']}")
            return made
        measured["restore"] = guarded_in(None, "restore", restore)

    # ---- The row of each cell: executed, or blocked with what the run showed.
    rows, sensing, sharing, sources = [], [], [], []
    for cell in cells:
        mine = kept.get(cell["cell"])
        view = mine["view"] if mine else CellView(grader, cell["cell"], cell["tolerant"])
        failed = view.failed()
        arms = (mine or {}).get("arms") or []
        shared = (mine or {}).get("sharing") or []
        census = (mine or {}).get("census")
        complete = bool(mine) and len(arms) == len(ds.ARMS) and all(arm.run is not None for arm in arms) \
            and len(shared) == len(cell["planned"]) and census is not None
        status = "executed" if complete and not failed else "blocked"
        reason = None
        if status == "blocked":
            first = failed[0] if failed else None
            reason = (f"{len(failed)} check(s) of this cell did not hold in the run {run_id}, first: {first['case']} "
                      f"{first['check']}: {first['detail'][:400]}" if first else
                      f"a case of this cell left nothing to run the cases behind it on in the run {run_id}")
        executed = [row for row in shared if row["status"] == "executed"]
        radio = {arm.name: {"service": arm.row["times"]["grid_to_result_members"], "real_time": arm.row["real_time"],
                            "admitted": arm.row["admitted"], "offered": arm.row["offered"]}
                 for arm in arms if arm.account is not None}
        every = [row["radio"][arm]["real_time"] for row in executed for arm in ds.ARMS] \
            + [item["real_time"] for item in radio.values()]
        late = sum(item["late"] for item in every)
        missing = sum(max(item["missing"], item.get("unanswered", 0)) for item in every)
        events = [dict(event, launch=where) for where, item in
                  [(f"sharing {row['id']} {arm}", row["radio"][arm]["real_time"]) for row in executed for arm in ds.ARMS]
                  + [(f"arm {name}", item["real_time"]) for name, item in radio.items()]
                  for event in item.get("events", ())]
        rows.append(sp.matrix_row(cell["profile"], cell["facts"], status, reason, run_id, {
            "profile_sha256": digest(ROOT / cell["setup"]["grants_config"]["profile"]),
            "binary_sha256": receipt["executables"]["du_gnb"]["sha256"], "allocation": cell["allocation"],
            "sensor": {key: str(value) for key, value in (cell.get("sensor_made") or {}).items() if key != "said"},
            "s51": (mine or {}).get("s51") if cell["s51"] else "accepted in Sprint 5.1 at this cell, and not repeated",
            "arms": radio, "service_rule": SERVICE_RULE,
            "real_time": {"launches": len(every), "late": late, "missing": missing,
                          "kept": bool(every) and late == 0 and missing == 0,
                          "max_unanswered_share": config["expect"]["max_unanswered_share"], "events": events[:24]},
            "sharing": {"cells": len(shared), "executed": len(executed),
                        "blocked": sum(row["status"] == "blocked" for row in shared),
                        "failed": sum(row["status"] == "failed" for row in shared),
                        "contention_cells": [row["id"] for row in executed if row["contention_cell"]]},
            "census": None if census is None else census["status"], "accepted_as_blocked": cell["tolerant"],
            "checks_that_did_not_hold": [f"{item['case']} {item['check']}" for item in failed][:12]}))
        case = f"{cell['cell']} row"
        if status == "executed":
            grader.check(case, "executed", True,
                         f"the monolithic row at {cell['cell']} is executed: the arms of I-04, {len(executed)} of "
                         f"{len(shared)} sharing cells with {len(shared) - len(executed)} blocked, and the census "
                         f"({census['status']}); "
                         + (f"the gNB kept real time in every one of {len(every)} launches" if late == 0 and missing == 0
                            else f"THE gNB DID NOT KEEP REAL TIME: {late} grants too late and {missing} without a result "
                                 f"over {len(every)} launches")
                         + f"; label {sp.LABEL}, timing label {cell['profile']['timing_label']}")
        elif cell["tolerant"]:
            grader.check(case, "blocked", True,
                         f"BLOCKED CELL: the monolithic row at {cell['cell']} is blocked with what this run showed, and "
                         f"the configuration accepts it so (accept_blocked). {reason[:420]}. The families of execution "
                         "are reported at this cell on the staged harness, under its own name")
        else:
            grader.check(case, "executed", False,
                         f"the monolithic row at {cell['cell']} is not executed. {reason[:380]}. Where the gNB cannot run "
                         "at this cell, name the cell under accept_blocked in the configuration: the row is then "
                         "blocked with what the run shows, and the gate accepts it as such")
        if arms:
            sensing.append({"cell": cell["cell"], "allocation": cell["allocation"], "profile": cell["profile"]["profile_id"],
                            "window": config["window"], "ring": config["ring"],
                            "stop_after_grants": config["stop_after_grants"], "payloads": (mine or {}).get("payloads"),
                            "scheduler_attach": [arm.name for arm in arms if arm.row.get("scheduler_attach")],
                            "arms": [arm.row for arm in arms]})
        sharing += shared
        sources.append(census or {"cell": cell["cell"], "profile": cell["profile"]["profile_id"],
                                  "status": "not_counted", "reason": "the launch of the census was not reached",
                                  "launch": None, "rows": []})

    names = [cell["cell"] for cell in cells]
    partial = state["only"] is not None
    common = {"run_id": run_id, "index": INDEX, "selector": SELECTOR, "host": platform.node(), "graded": False,
              "label": sp.LABEL, "timing_label": sp.TIMING_LABEL, "host_of_record": sp.HOST_OF_RECORD,
              "cells_of_the_step": state["known"], "complete": not partial}
    matrix = dict(common, schema=sp.MATRIX_SCHEMA, split=sp.SPLIT, binary=sp.RECEIVER,
                  what="the monolithic row of the families of execution at each cell: executed, or blocked with what a "
                       "run showed. Every time is a distribution with its sample count, and nothing is graded",
                  rows=rows)
    write_json(out / sp.MATRIX_FILE, matrix)
    write_json(out / sp.SENSING_FILE, dict(
        common, schema=ds.SENSING_SCHEMA, split=sp.SPLIT, binary=sp.RECEIVER,
        what="what sensing costs the scheduled gNB and how long the sensor takes there, on the stimulus classes of "
             "Sprint 5.1, at each cell: no episode is replayed, and no decision is in a sensing count",
        cells=sensing))
    blocked = [row for row in sharing if row["status"] == "blocked"]
    contention = [row["id"] for row in sharing if row["status"] == "executed" and row["contention_cell"]]
    write_json(out / sp.SHARING_FILE, dict(
        common, schema=gs.MATRIX_SCHEMA, family=gs.FAMILY, receiver=sp.RECEIVER,
        what="what each sharing entry of the sensor's client does to the scheduled gNB and to the sensor beside it, "
             "under the overlap settings of this launch, at each cell. Nothing is graded, and no detection is stated",
        contention_rule="a cell is called a contention cell only where its measured overlap is not zero",
        overlap_rule=sp.OVERLAP_RULE, service_rule=SERVICE_RULE,
        sharing_record={"path": config["sharing"], "sha256": digest(ROOT / config["sharing"])},
        daemon_states=state["daemon_states"], pairs=measured.get("profiles"), cells=sharing,
        blocked_cells=[{"id": row["id"], "reason": row["reason"]} for row in blocked], contention_cells=contention,
        restore=measured.get("restore")))
    census_record = dict(
        common, schema=sp.SOURCES_SCHEMA,
        what="the occasions per second that the scheduler of the pinned gNB issued for each of the eight sources, from "
             "the slot decisions of its own log in one launch per cell, beside the default entry that is staged. A "
             "source without an entry is not placed. No source is tapped on the DU by this step",
        sources=list(sp.SOURCES), cells=sources)
    write_json(out / sp.SOURCES_FILE, census_record)

    def record():
        counts = sp.check_matrix(matrix, names)
        found = sp.check_sources(census_record, names)
        grader.check("record", "four records", True,
                     f"{sp.MATRIX_FILE}: the monolithic row at " + " and ".join(names)
                     + f", {counts['executed']} executed and {counts['blocked']} blocked; {sp.SENSING_FILE}: the arms of "
                     f"I-04 at {len(sensing)} cell(s); {sp.SHARING_FILE}: {len(sharing)} sharing cells on the gNB, "
                     f"{sum(row['status'] == 'executed' for row in sharing)} executed and {len(blocked)} blocked, "
                     f"{len(contention)} contention "
                     f"cells: {', '.join(contention) or 'none'}; {sp.SOURCES_FILE}: {found['placed']} sources placed and "
                     f"{found['not_placed']} not placed over the cells that were counted, {found['not_counted']} cell(s) "
                     f"not counted. Every line of a sensor carries the label {sp.LABEL}")
        if partial:
            grader.note("record", f"PARTIAL: this run launched at {names[0]} alone (--only), of "
                                  f"{', '.join(state['known'])}. It is a quick check and closes no step")
    guarded_in(None, "record", record)

    cases = list(FIXED_CASES) + [f"{cell['cell']} row" for cell in cells] + list(CLOSING_CASES)
    for case in cases:
        if not any(item["case"] == case for item in grader.results):
            grader.check(case, "prerequisite", False, "an earlier case left nothing to run this one on")
    listed = list(dict.fromkeys(item["case"] for item in grader.results))
    failed = [item for item in grader.results if not item["passed"]]
    passed_cases = [case for case in listed if all(item["passed"] for item in grader.results if item["case"] == case)]
    complete = not failed and len(passed_cases) == len(listed)
    withheld = [item for mine in kept.values() for item in mine["view"].withheld]
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": run_id, "cases": len(listed),
        "cases_passed": len(passed_cases), "cases_failed": len(listed) - len(passed_cases),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail", "hardware_gate": "closed" if complete else "open",
        "acceptance": "build accepted: every time is recorded as its distribution and none is graded",
        "partial": partial, "rows": {row["cell"]: row["status"] for row in rows},
        "blocked_sharing_cells": len(blocked), "contention_cells": len(contention),
        "checks_withheld_at_a_cell_accepted_as_blocked": withheld,
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "results": grader.results, "notes_of_accepted_cases": grader.notes}
    write_json(out / "grade.json", grade)
    lock = {item["name"]: item["commit"] for item in json.loads((ROOT / "ext/lock.json").read_text())["dependencies"]}
    inputs = {str(args.config): digest(args.config), config["sharing"]: digest(ROOT / config["sharing"]),
              config["accepted_profile"]: digest(ROOT / config["accepted_profile"]),
              CELLS_FILE: digest(ROOT / CELLS_FILE), PROTOCOL_FILE: digest(ROOT / PROTOCOL_FILE)}
    for name in ("grants_driver", "soak_driver", "sharing_driver"):
        inputs[config[name]] = digest(ROOT / config[name])
    for cell in cells:
        inputs[cell["grants_config"]] = digest(ROOT / cell["grants_config"])
        inputs[cell["setup"]["grants_config"]["profile"]] = digest(ROOT / cell["setup"]["grants_config"]["profile"])
        inputs[shown(cell["setup"]["cell_file"])] = digest(cell["setup"]["cell_file"])
    write_json(out / "manifest.json", {
        "run_id": run_id, "selector": SELECTOR, "index": INDEX,
        "purpose": "workshop step I-11: the scheduled gNB of record at both cells, with the arms of I-04, the sharing "
                   "cells of I-05 and the census of the sources that its scheduler places",
        "command": shlex.join([sys.executable, *sys.argv]), "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": platform.node(), "machine": platform.machine(), "python": platform.python_version(),
        "parent_commit": git_commit(), "locked_sources": lock, "inputs": inputs,
        "driver_sha256": digest(__file__), "launcher_sha256": digest(ROOT / "scripts" / "run_sharing.py"),
        "inner_launcher_sha256": digest(ROOT / "scripts" / "run_du.py"),
        "reader_sha256": digest(ROOT / "src/ocudu_cuda_isac/episodes/split_profiles.py"),
        "binary_sha256": receipt["executables"]["du_gnb"]["sha256"], "tools": measured.get("build"),
        "sensors": {cell["cell"]: {key: str(value) for key, value in (cell.get("sensor_made") or {}).items()}
                    for cell in cells},
        "axes": {"split": sp.SPLIT, "receiver_stage": "o3_native_estimate", "sensing_source": "pusch_dmrs",
                 "ue_realization": "test mode of the pin: one test UE, no UE and no core attached",
                 "placement": "one_spark", "runtime": "native", "gpu_sharing": list(config["launch"]),
                 "factors": list(gs.FACTORS), "cells": names, "transport": "obs-ring/v1 in host shared memory"},
        "environment": {key: os.environ[key] for key in ("VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES") if key in os.environ},
        "judgment": grade["judgment"], "reason": grade["reason"]})
    summary = (f"{SELECTOR}: {grade['cases_passed']} of {grade['cases']} cases passed, {grade['checks_passed']} of "
               f"{grade['checks']} checks; rows: " + ", ".join(f"{row['cell']} {row['status']}" for row in rows)
               + f"; {len(blocked)} blocked sharing cells")
    (out / "grade.txt").write_text("\n".join(grader.lines + [summary]) + "\n", encoding="ascii")
    print(summary)
    print(f"Run artifacts: {out}")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
