#!/usr/bin/env python3
"""Implementation index I-13 integration driver (selector mig_bridge). A command of the gate, not part of unit discovery.

It launches no worker. The cells of the station are launched by scripts/run_m3.py, one session in
each state of the station, outside any gate: a change of state is made by the administrator, and
no gate spans it. This driver reads what the sessions left, as the gates of I-03, of I-06 and of
I-12 read their jobs. Two modes:

  station    on the station, the gate of the step. Cases:
    inputs     the study of the station verifies, the profiles and the overlays of the chain
               resolve, every cell of both states is a planned cell of family F11 with its
               overlap setting, and every pair passes the pair checker of protocol W
    sessions   this host is the station of the study, and it holds one session in each state,
               each run on the study as this tree holds it, with every part executed
    inventory  the inventory of each state as it was read: MIG off without an instance, MIG on
               with the declared layout, and the binding proven from a probe in each instance
    bindings   every launch of every executed cell of the state MIG on was given the UUID of
               the instance of its role, read again from the records of the launches, and the
               sensor reported the instance it was told; no launch of the state MIG off named one
    matrix     every cell of both states has a row; each executed row is read against the
               DSP-only control of its own session and instance; every pair is on this host
    framework  the cells of the Framework's pipeline are blocked cells with the message of the
               station, and none was launched
    record     mig_inventory.json and station_matrix.json
  check      on any host with a profile, the quick check of the step. Cases: inputs, and
    host       the state of this host as nvidia-smi answers now, and what the next command is
    quick      the quick sessions that this host holds, read as the gate reads its sessions.
               A host that holds none is told how to run one

    python tests/integration/mig_bridge.py --config configs/integration/mig_bridge.json \\
        --output-dir results/runs/i13-station-001/mig_bridge
    python tests/integration/mig_bridge.py --config configs/integration/mig_bridge.json --plan

The output directory must be new. --plan resolves the configuration, the study, the profiles,
the overlays and the cells of both states for every profile, launches nothing and writes
nothing: the quick check of the step runs it first. This is a build acceptance: every time is
recorded as its distribution and none is graded. The exit status is 0 only when every check of
every case passed. ASCII only.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402
from ocudu_cuda_isac.episodes import mig_bridge as mb  # noqa: E402
from ocudu_cuda_isac.episodes.mig_bridge import MigError  # noqa: E402
from ocudu_cuda_isac.evaluation import host_chain as hc  # noqa: E402
from ocudu_cuda_isac.evaluation.host_chain import HostChainError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop  # noqa: E402
from ocudu_cuda_isac.evaluation.workshop import WorkshopError  # noqa: E402
import host_chain as chain_tool  # noqa: E402
import run_m3 as tool  # noqa: E402

CONFIG_SCHEMA = "integration-config/mig_bridge/v1"
GRADE_SCHEMA = "integration-grade/v1"
SELECTOR, INDEX = mb.SELECTOR, mb.INDEX
MODES = {"station": ("inputs", "sessions", "inventory", "bindings", "matrix", "framework", "record"),
         "check": ("inputs", "host", "quick")}
KIND_OF = {"station": "session", "check": "quick"}
CONFIG_FIELDS = ("schema", "selector", "index", "mode", "study", "profiles", "runs", "expect")


class DriverError(ValueError):
    """The configuration of the driver cannot be used. The message says why."""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="ascii")


class Grader:
    """The checks of a run: one PASS or FAIL line each, and NOTE lines that grade nothing."""

    def __init__(self):
        self.results, self.lines = [], []

    def check(self, case, name, passed, detail):
        self.results.append({"case": case, "check": name, "passed": bool(passed), "detail": gs.printable(str(detail))})
        self._line("PASS" if passed else "FAIL", f"{INDEX} {case} {name}: {detail}")
        return bool(passed)

    def note(self, case, detail):
        self._line("NOTE", f"{INDEX} {case} {detail}")

    def failed(self, case=None):
        return [item for item in self.results if not item["passed"] and case in (None, item["case"])]

    def _line(self, kind, said):
        # A line of a grade is its kind, two spaces, and one line of printable text, whatever a record held: the
        # gate reads the kind of a line by those two spaces.
        line = f"{kind}  {gs.printable(str(said))}"
        self.lines.append(line)
        print(line, flush=True)


def load_config(path):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise DriverError(f"cannot read {path}: {error}") from None
    if not isinstance(config, dict) or config.get("schema") != CONFIG_SCHEMA or config.get("selector") != SELECTOR \
            or config.get("index") != INDEX or set(config) != set(CONFIG_FIELDS):
        raise DriverError(f"{path} is no {CONFIG_SCHEMA} object of {INDEX} with exactly " + ", ".join(CONFIG_FIELDS))
    if config["mode"] not in MODES:
        raise DriverError(f"the mode is one of {', '.join(MODES)}")
    for name in ("study", "profiles", "runs"):
        hc.check_relative(config[name], name)
    expect = config["expect"]
    if not isinstance(expect, dict) or set(expect) != {"parts", "framework_cells"} \
            or any(type(value) is not int or value < 1 for value in expect.values()):
        raise DriverError("expect names the count of the parts of a session and of the cells of the Framework's pipeline")
    return config


# ---------------------------------------------------------------- the inputs, on any host
def resolve(config, root=ROOT):
    """The inputs of a run that need no host: the study, the profiles, the overlays and the cells of both states."""
    root, kind = Path(root), KIND_OF[config["mode"]]
    study = mb.load_study(root / config["study"])
    profiles = {}
    for path in sorted((root / config["profiles"]).glob("*.json")):
        profile = hc.check_profile(hc.load_json(path, "the profile"))
        profiles[profile["host"]] = profile
    stations = sorted(name for name, profile in profiles.items() if profile["protocol_host"] == study["protocol_host"])
    if not stations:
        raise DriverError(f"{config['profiles']} holds no profile of the host {study['protocol_host']} of the protocol")
    listing, _ = chain_tool.load_list(root, root / study["chain"]["list"])
    cells = workshop.load_cells(root / tool.CELLS_FILE)
    protocol = workshop.load_json(root / tool.PROTOCOL_FILE)
    family = workshop.families_of(protocol)[mb.FAMILY]
    if sorted(family["vary"]) != sorted(mb.VARY):
        raise DriverError(f"the family {mb.FAMILY} of the protocol varies {family['vary']}, and this step {list(mb.VARY)}")
    parts, every, pairs, overlays = [], {}, [], []
    for name in stations:
        profile = profiles[name]
        lenient = tool.resolver(root, profile, listing, lenient=True)
        for state in mb.STATES:
            for part in tool.parts_of(study):
                if part["receiver"] == "staged_harness":
                    found = tool.staged_inputs(study, kind, state, profile, listing, cells, lenient)
                else:
                    found = tool.du_inputs(study, kind, state, profile, listing, cells, protocol, lenient, part["cell"])
                parts.append({"host": name, "state": state, "part": part["name"],
                              "cells": [cell["id"] for cell in found["cells"]],
                              "config": tool.shown(found["frozen_path"], root)})
                if name == stations[0]:
                    for cell in found["every"]:
                        every[cell["id"]] = cell
                    pairs += [pair for pair in found["pairs"] if pair not in pairs]
                    if state == mb.STATES[0]:
                        overlays.append({"part": part["name"], "name": found["overlay"]["name"],
                                         "of": found["overlay"]["of"], "changes": found["changes"]})
    framework = mb.framework_rows(study, cells, stations[0])
    return {"study": study, "profiles": profiles, "stations": stations, "listing": listing, "cells": cells,
            "protocol": protocol, "kind": kind, "parts": parts, "every": every, "pairs": pairs, "overlays": overlays,
            "framework": framework}


def run_inputs(setup, grader):
    case, config = "inputs", setup["config"]
    found = setup["found"] = resolve(config, setup["root"])
    study, kind = found["study"], found["kind"]
    layout = study["layout"]
    grader.check(case, "study", True,
                 f"{config['study']} {digest(setup['root'] / config['study'])[:16]} verifies: the states "
                 + " and ".join(f"{mb.STATE_WORDS[state]} with {', '.join(item['entries'])}"
                                for state, item in study["states"].items())
                 + f"; the entry mig is launched as {mb.LAUNCHED_AS['mig']} with each worker bound to its instance; the "
                 f"layout on GPU {layout['gpu']}: " + "; ".join(
                     f"{role} in device {item['device']}, {item['profile']}, at least {item['min_memory_mib']} MiB"
                     for role, item in layout["roles"].items())
                 + f"; receivers {', '.join(f'{name} at ' + ' and '.join(item['cells']) for name, item in study['receivers'].items())}")
    mine = [part for part in found["parts"] if part["host"] == found["stations"][0]]
    count = {state: sum(len(part["cells"]) for part in mine if part["state"] == state) for state in mb.STATES}
    names = sorted({part["part"] for part in mine})
    grader.check(case, "cells", len(names) == config["expect"]["parts"] and all(count.values())
                 and len(found["every"]) == sum(count.values()),
                 f"a {kind} of the station holds {len(names)} parts (expected {config['expect']['parts']}), "
                 f"{', '.join(names)}: {count['mig_off']} cells with MIG off and {count['mig_on']} with MIG on, each the "
                 f"planned cell of its entry in family {mb.FAMILY} with its overlap setting; {len(found['pairs'])} pairs "
                 "through the pair checker of protocol W, "
                 + ", ".join(f"{sum(1 for pair in found['pairs'] if pair[2] == key)} in {key}" for key in mb.VARY))
    grader.check(case, "overlays", True,
                 f"the profiles {', '.join(found['stations'])} of the host {study['protocol_host']} resolve the overlays "
                 "that the short chain accepted: " + "; ".join(
                     f"{item['name']} of {item['of']} ("
                     + (", ".join(f"{change['key']} {json.dumps(change['frozen'])} -> {json.dumps(change['host'])}"
                                  for change in item["changes"]) or "no value differs") + ")"
                     for item in found["overlays"] if item["part"] != "du_gnb-ota_100mhz"))
    grader.check(case, "framework", len(found["framework"]) == config["expect"]["framework_cells"],
                 f"the cell list holds {len(found['framework'])} cells of the Framework's pipeline in family {mb.FAMILY} "
                 f"(expected {config['expect']['framework_cells']}), each a blocked cell: "
                 + ", ".join(row["id"] for row in found["framework"]))
    return {"cells": sorted(found["every"]), "pairs": [list(pair) for pair in found["pairs"]], "parts": names}


# ---------------------------------------------------------------- what the sessions left
def here(setup):
    """The profile of this host, or None with a failed check."""
    node = setup["site"].node()
    return node, setup["found"]["profiles"].get(node)


def read_session(setup, host, kind, state):
    path = tool.session_directory(setup["home"], kind, state, host) / tool.SESSION_FILE
    return tool.read_json(path, "the record of the session") if path.is_file() else None


def read_parts(setup, record):
    """The record of the newest attempt of every part of a session: {part: station-part/v1}."""
    made = {}
    for name, last in tool.newest(record).items():
        part = tool.read_json(setup["home"] / last["directory"] / tool.PART_FILE, "the record of the part")
        if part.get("schema") != mb.PART_SCHEMA or part.get("session") != record["session"]:
            raise DriverError(f"{last['directory']} holds no {mb.PART_SCHEMA} record of the session {record['session']}")
        made[name] = dict(part, directory=last["directory"])
    return made


def call_of(record, number):
    return next(call for call in record["calls"] if call["number"] == number)


def session_said(record, parts, study):
    done, missing = tool.whole(record, study)
    commits = sorted({str(part["commit"])[:7] for part in parts.values()})
    return done, (f"{record['session']}: {len(record['calls'])} call(s), "
                  + ("every part executed in its newest attempt" if done else "; ".join(missing))
                  + "; " + "; ".join(f"{name} attempt {part['attempt'].rsplit('.', 1)[-1]}: {part['counts']['executed']} "
                                     f"executed, {part['counts']['blocked']} blocked, {part['counts']['failed']} failed, "
                                     f"{part['seconds']:.0f} s" for name, part in sorted(parts.items()))
                  + f"; at the commit(s) {', '.join(commits)}"
                  + ("" if all(part["committed"] for part in parts.values()) else
                     ", of which a part ran on a tree with uncommitted changes"))


def run_sessions(setup, grader):
    case, found, config = "sessions", setup["found"], setup["config"]
    study, kind = found["study"], found["kind"]
    node, profile = here(setup)
    station = profile is not None and profile["protocol_host"] == study["protocol_host"]
    grader.check(case, "host", station,
                 f"this host, {node}, is the host {study['protocol_host']} of the protocol, {profile['model']}: the cells "
                 f"of family {mb.FAMILY} are launched here" if station else
                 f"this host, {node}, " + ("has no profile under " + config["profiles"] if profile is None else
                                           f"is the host {profile['protocol_host']} of the protocol")
                 + f": the cells of family {mb.FAMILY} are those of the host {study['protocol_host']}, and the gate of "
                 "this step is run there. Here the quick check is: make check-i13")
    if not station:
        return None
    sessions = {}
    for state in mb.STATES:
        record = read_session(setup, node, kind, state)
        if record is None:
            grader.check(case, mb.STATE_WORDS[state], False,
                         f"this host holds no session of the state {mb.STATE_WORDS[state]}: "
                         f"{tool.shown(tool.session_directory(setup['home'], kind, state, node), setup['home'])} does not "
                         "exist. The administrator brings the station into that state (python scripts/run_m3.py layout), "
                         "and python scripts/run_m3.py session runs its cells")
            continue
        parts = read_parts(setup, record)
        done, said = session_said(record, parts, study)
        same = record["study"]["sha256"] == digest(setup["root"] / config["study"])
        grader.check(case, mb.STATE_WORDS[state], done and same and record["state"] == state,
                     said + ("" if same else ". The study of the station has other bytes than when the session ran: a "
                                           "file that a session hashes is not edited behind it (rule 17)"))
        sessions[state] = {"record": record, "parts": parts}
    setup["sessions"] = sessions
    return {state: {"session": item["record"]["session"], "calls": len(item["record"]["calls"]),
                    "parts": {name: part["attempt"] for name, part in item["parts"].items()}}
            for state, item in sessions.items()}


def inventories_of(setup, item):
    """The inventory of every call that ran the newest attempt of a part of a session: {call number: inventory}."""
    made = {}
    for part in item["parts"].values():
        call = call_of(item["record"], part["call"])
        if call["number"] not in made:
            inventory = mb.check_inventory(tool.read_json(setup["home"] / call["directory"] / "inventory.json",
                                                          "the inventory of the call"))
            if inventory["identity_sha256"] != part["inventory_sha256"]:
                raise DriverError(f"the part {part['attempt']} names another inventory than its call kept")
            made[call["number"]] = {"call": call, "inventory": inventory}
    return made


def run_inventory(setup, grader):
    case, study = "inventory", setup["found"]["study"]
    sessions = setup.get("sessions") or {}
    record = {"schema": mb.RECORD_SCHEMA, "index": INDEX, "selector": SELECTOR, "host": setup["site"].node(),
              "layout": study["layout"], "states": {},
              "host_change": "the state of MIG is changed by the administrator of the station, with the commands of the "
                             "layout, and is a host change under rule G7. This record holds the inventory and the host "
                             "state of every call of both sessions: they are the record of the change"}
    if not sessions:
        grader.check(case, "sessions", False, "no session was read")
        return None
    for state, item in sessions.items():
        found = inventories_of(setup, item)
        kept, problems = [], []
        for number, entry in sorted(found.items()):
            call, inventory = entry["call"], entry["inventory"]
            wanted = state if inventory["state"] != mb.NOT_CAPABLE else "mig_off"
            if wanted != state or inventory["state"] not in mb.STATES or inventory["problems"]:
                problems.append(f"call {number} read the state {inventory['state']}"
                                + (f" with {inventory['problems'][0]}" if inventory["problems"] else ""))
            made = {"call": number, "read_utc": inventory["read_utc"], "identity_sha256": inventory["identity_sha256"],
                    "inventory": {key: inventory[key] for key in ("state", "gpus", "devices", "gpu_instances",
                                                                  "compute_instances", "read", "problems")},
                    "host_state": call.get("host_state"), "commit": call.get("commit"), "binding": None, "proof": None,
                    "full_device": call.get("full_device")}
            if state == "mig_on":
                try:
                    binding = mb.bind(inventory, study["layout"])
                except MigError as error:
                    problems.append(f"call {number}: {error}")
                    binding = None
                proof = call.get("proof")
                if binding is not None and (call.get("binding") != binding or proof is None or not proof["proven"]
                                            or proof["inventory_sha256"] != inventory["identity_sha256"]):
                    problems.append(f"call {number}: " + (
                        "the binding that the call kept is not the one of its inventory and the layout"
                        if call.get("binding") != binding else mb.proof_said(proof) if proof else
                        "the call kept no proof of its binding"))
                made.update(binding=binding, proof=proof)
            kept.append(made)
        record["states"][state] = {"session": item["record"]["session"], "calls": kept}
        first = kept[0] if kept else None
        if state == "mig_off":
            grader.check(case, mb.STATE_WORDS[state], bool(kept) and not problems,
                         f"{len(kept)} call(s) read the full device: {mb.inventory_said(found[first['call']]['inventory'])}"
                         if kept and not problems else "; ".join(problems) or "no call ran a part")
            if first and first.get("full_device"):
                grader.note(case, f"{mb.STATE_WORDS[state]}: {first['full_device'].get('said')}")
        else:
            grader.check(case, mb.STATE_WORDS[state], bool(kept) and not problems,
                         f"{len(kept)} call(s) read the declared layout: "
                         f"{mb.inventory_said(found[first['call']]['inventory'])}. {first['binding']['isolation']}"
                         if kept and not problems else "; ".join(problems) or "no call ran a part")
            grader.check(case, "binding proven", bool(kept) and not problems,
                         "; ".join(f"call {entry['call']}: {mb.proof_said(entry['proof'])}" for entry in kept)
                         if kept and not problems else
                         "the binding of the state MIG on is not proven in every call that ran a part: "
                         + ("; ".join(problems) or "no call ran a part"))
            for entry in kept:
                for role, part in ((entry["proof"] or {}).get("roles") or {}).items():
                    for note in part["notes"]:
                        grader.note(case, f"{mb.STATE_WORDS[state]} call {entry['call']} {role}: {note}")
    setup["inventory_record"] = record
    return {state: len(item["calls"]) for state, item in record["states"].items()}


def launches_of(setup, part, row):
    """The sharing-launch/v1 records of the launches of an executed row, read again from the run: {arm: record}."""
    made = {}
    base = setup["home"] / part["directory"] / part["launch_root"]
    for arm, place in (row.get("launches") or {}).items():
        made[arm] = tool.read_json(base / place / "launch.json", "the record of a launch")
    return made


def given(record):
    """What one launch gave its workers: (the device of the receiver, that of the sensor), each a UUID or None."""
    steps = record["daemon"]["cell_steps"] + record["daemon"]["steps"]
    receiver = next((step["value"] for step in steps if step["step"] == "receiver_environment"), None)
    return receiver, (record.get("sensor_environment") or {}).get(mb.VARIABLE)


def run_bindings(setup, grader):
    case, study = "bindings", setup["found"]["study"]
    sessions = setup.get("sessions") or {}
    if not sessions:
        grader.check(case, "sessions", False, "no session was read")
        return None
    measured = {}
    for state, item in sessions.items():
        launches, problems, rows, counts = 0, [], 0, []
        for name, part in sorted(item["parts"].items()):
            call = call_of(item["record"], part["call"])
            inventory = mb.check_inventory(tool.read_json(setup["home"] / call["directory"] / "inventory.json",
                                                          "the inventory of the call"))
            for row in part["rows"]:
                if row["status"] != "executed":
                    continue
                rows += 1
                try:
                    found = launches_of(setup, part, row)
                except tool.RunError as error:
                    problems.append(f"{row['id']}: {error}")
                    continue
                for arm, record in sorted(found.items()):
                    launches += 1
                    receiver, sensor = given(record)
                    mode = next((step["value"] for step in record["daemon"]["cell_steps"]
                                 if step["step"] == "mig_state"), None)
                    if mode != inventory["state"]:
                        problems.append(f"{row['id']} {arm}: the cell read the state {mode!r} before its launches")
                    if state == "mig_off":
                        if receiver is not None or sensor is not None:
                            problems.append(f"{row['id']} {arm}: a launch on the full device named an instance")
                        continue
                    wanted = arm in gs.SENSOR_ARMS
                    try:
                        mb.check_binding({"receiver": receiver,
                                          "sensor": sensor if wanted else part["binding"]["sensor"]["uuid"]},
                                         inventory, study["layout"])
                        if not wanted and sensor is not None:
                            raise MigError("an arm without a sensor named the instance of a sensor")
                    except MigError as error:
                        problems.append(f"{row['id']} {arm}: {error}")
                if state == "mig_on":
                    device = row["sensor_device"]
                    if device["told"] != part["binding"]["sensor"]["uuid"]:
                        problems.append(f"{row['id']}: the sensor reports the device {device['told']!r}")
                    counts.append((row["id"], device["multiprocessors_seen"], device["multiprocessors_of_its_instance"],
                                   device["agree"]))
        measured[state] = {"rows": rows, "launches": launches, "problems": problems}
        if state == "mig_off":
            grader.check(case, mb.STATE_WORDS[state], rows > 0 and not problems,
                         f"{launches} launches of {rows} executed cells read again from their records: each cell read "
                         "the state MIG off before its launches, and no launch named a GPU instance: the workers shared "
                         "the full device" if rows and not problems else
                         f"{len(problems)} problem(s) in {launches} launches, first: {problems[0]}" if problems else
                         "no executed cell")
        else:
            grader.check(case, mb.STATE_WORDS[state], rows > 0 and not problems,
                         f"{launches} launches of {rows} executed cells read again from their records: in each the "
                         f"launcher held the UUID of the instance of the receiver in {mb.VARIABLE}, every arm with a "
                         "sensor added the UUID of the instance of the sensor to the sensor alone, the two differ, both "
                         "are the instances of the declared layout in the inventory of their call, and the sensor of "
                         "every cell reported the instance it was told" if rows and not problems else
                         f"{len(problems)} problem(s) in {launches} launches, first: {problems[0]}" if problems else
                         "no executed cell")
            if counts:
                same = sum(1 for item in counts if item[3] is True)
                unknown = sum(1 for item in counts if item[3] is None)
                grader.note(case, f"{mb.STATE_WORDS[state]}: recorded, not graded: the sensor asked the CUDA runtime for "
                                  f"the multiprocessors of its own device: {counts[0][1]} in {counts[0][0]}, and the "
                                  f"inventory holds {counts[0][2]} for its instance; the two agree in {same} of "
                                  f"{len(counts)} cells" + (f", and in {unknown} one of them was not read" if unknown else ""))
            grader.note(case, "the receiver of the pin prints no identifier of its device: its binding is the environment "
                              "it was started with, which a probe in that environment named as the instance of the "
                              "receiver before the launches, and which lists that instance as its one device")
    return measured


def said_us(made):
    if not made or not made.get("samples"):
        return "none n 0"

    def us(value):
        return f"{value:.0f}" if value >= 100 else f"{value:.1f}"
    return f"{us(made['median_us'])}/{us(made['p99_us'])}/{us(made['longest_us'])} n {made['samples']}"


def rows_said(rows):
    """The executed rows of one receiver at one cell under one entry, in one line. Nothing of it is graded.

    A summary of a gate keeps 80 lines of 600 characters, so the rows of an entry share a line:
    per overlap setting the service time alone and beside the sensor, the slowdown of the medians
    and of the 99th percentiles, and the share of the submissions that met a decode. The whole
    of a row is in station_matrix.json.
    """
    first = rows[0]
    where = (f"in {first['instance']['profile']} beside {first['sensor_instance']['profile']}"
             if first["instance"]["kind"] == "gpu_instance" else "on the full device")
    made = []
    for row in rows:
        slow, overlap = row["slowdown"], row.get("overlap") or {}
        share = overlap.get("fraction")
        made.append(f"{row['window_phase']}-x{row['sensor_load']} {said_us(row['control']['service'])} alone, "
                    f"{said_us(row['service'].get('concurrent'))} beside, slowdown {slow['median']['ratio']:.3f} and "
                    f"{slow['p99']['ratio']:.3f}, overlap " + ("not measured" if share is None else f"{share:.3f}")
                    + (", a contention cell" if row.get("contention_cell") else ""))
    return (f"{first['receiver']} at {first['cell']}, {first['gpu_sharing']} {where}. Recorded, not graded: PUSCH service "
            "in us as median/p99 with its samples, the slowdown of the medians and of the 99th percentiles against the "
            "DSP-only control of the cell, and the share of submissions that meet a decode: " + "; ".join(made))


def say_rows(grader, case, rows):
    """One NOTE line per receiver, cell and entry for the executed rows, and one for each row that is not."""
    groups = {}
    for row in rows:
        if row["status"] == "executed":
            groups.setdefault((row["receiver"], row["cell"], row["gpu_sharing"]), []).append(row)
        else:
            grader.note(case, f"{row['id']}: " + ("BLOCKED CELL" if row["status"] == "blocked" else row["status"].upper())
                        + f": {str(row['reason'])[:400]}")
    for _, found in sorted(groups.items()):
        grader.note(case, rows_said(found))


def build_matrix(setup, sessions, kind):
    """station_matrix.json of the sessions of one kind: (the matrix, the cells of that kind that have no row)."""
    found = setup["found"]
    study, node = found["study"], setup["site"].node()
    rows, listed = [], {}
    for state, item in sorted(sessions.items()):
        listed[state] = {"session": item["record"]["session"], "state": state, "host": item["record"]["host"],
                         "placement": item["record"]["placement"], "kind": item["record"]["kind"],
                         "parts": {name: {"attempt": part["attempt"], "status": part["status"], "commit": part["commit"],
                                          "seconds": part["seconds"], "engine": part.get("engine"),
                                          "control_run": part.get("control_run")}
                                   for name, part in sorted(item["parts"].items())}}
        for name, part in sorted(item["parts"].items()):
            rows += part["rows"]
    matrix = mb.matrix_of(study, rows, list(found["every"].values()), workshop.check_pair, node, listed,
                          found["framework"], quick=kind == "quick")
    matrix.update(kind=kind, created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    return matrix, sorted(set(found["every"]) - {row["id"] for row in rows})


def run_matrix(setup, grader):
    case, found = "matrix", setup["found"]
    sessions = setup.get("sessions") or {}
    if set(sessions) != set(mb.STATES):
        grader.check(case, "sessions", False, "the matrix is formed from the sessions of both states, and "
                     + (" and ".join(mb.STATE_WORDS[state] for state in mb.STATES if state not in sessions))
                     + " was not read")
        return None
    matrix, missing = build_matrix(setup, sessions, found["kind"])
    setup["matrix"] = matrix
    counts = matrix["counts"]
    rows = matrix["cells"]
    grader.check(case, "rows", not missing and not counts["failed"],
                 f"{counts['cells']} cells of both states have a row: {counts['executed']} executed, each with the "
                 "service time of its receiver alone and beside the sensor as distributions with their sample counts, and "
                 f"{counts['blocked']} blocked" + (": " + ", ".join(item["id"] for item in matrix["blocked_cells"]
                                                                    if item["id"] in found["every"])
                                                   if counts["blocked"] else "") if not missing and not counts["failed"]
                 else (f"{len(missing)} cell(s) have no row, first {missing[0]}" if missing else
                       f"{counts['failed']} cell(s) failed, first: "
                       + next(f"{row['id']}: {str(row['reason'])[:300]}" for row in rows if row["status"] == "failed")))
    base = [row for row in rows if row["gpu_sharing"] == mb.BASE_ENTRY]
    grader.check(case, "controls", bool(base) and all(row["status"] == "executed" for row in base),
                 f"the {len(base)} cells of {mb.BASE_ENTRY} on this station were executed: they are what a cell of "
                 "time_slicing or of mig is read against, and none is blocked. Every executed row carries the DSP-only "
                 "control of its own launches: the same session, state, receiver, cell and instance size"
                 if base and all(row["status"] == "executed" for row in base) else
                 "a cell of mps_default on the station is not executed: " + ", ".join(
                     row["id"] for row in base if row["status"] != "executed")[:300])
    formed = [pair for pair in matrix["pairs"] if pair["formed"]]
    open_ = [pair for pair in matrix["pairs"] if not pair["formed"]]
    grader.check(case, "pairs", not matrix["pair_problems"] and len(matrix["pairs"]) == len(found["pairs"]),
                 f"{len(formed)} of {len(matrix['pairs'])} pairs are formed on this host through the pair checker of "
                 "protocol W, " + ", ".join(f"{sum(1 for pair in formed if pair['varies'] == key)} in {key}"
                                            for key in mb.VARY if key != "placement")
                 + "; no pair names the Spark, and the pair of the placement is the planned cell on the Spark, which is "
                 "no control" + (f"; {len(open_)} not formed, because a cell of it is not executed: "
                                 + ", ".join(pair["cell"] for pair in open_) if open_ else "")
                 if not matrix["pair_problems"] else f"the pair checker refused: {matrix['pair_problems'][0]}")
    say_rows(grader, case, rows)
    grader.note(case, f"every cell states the acquisition time of the window that its engine reads, "
                      f"{matrix['window_acquisition_ms']} ms; nothing of F13 or of F14 is timed here")
    return counts


def run_framework(setup, grader):
    case, found = "framework", setup["found"]
    rows, framework = found["framework"], found["study"]["framework"]
    grader.check(case, "blocked", bool(rows) and all(row["status"] == "blocked" and row["launched"] is False for row in rows),
                 f"{len(rows)} cells of the Framework's pipeline are blocked cells and none was launched: "
                 + ", ".join(row["id"] for row in rows) + f". Reason, as {framework['page']} records it: "
                 f"{framework['message']} Versions of the pin: "
                 + ", ".join(f"{key} {value}" for key, value in framework["versions"].items())
                 + f". Decided {framework['decided']}: no pin is changed for this paper, no container is bound to a GPU "
                 "instance")
    return {"cells": [row["id"] for row in rows]}


def run_record(setup, grader):
    case, out = "record", setup["out"]
    inventory, matrix = setup.get("inventory_record"), setup.get("matrix")
    if inventory is None or matrix is None:
        grader.check(case, "records", False, "an earlier case left no inventory or no matrix to write")
        return None
    mb.check_matrix(matrix)
    write_json(out / mb.INVENTORY_FILE, inventory)
    write_json(out / mb.MATRIX_FILE, matrix)
    counts = matrix["counts"]
    grader.check(case, mb.INVENTORY_FILE, True,
                 f"the inventory of both states as it was read, the declared layout, the binding of each worker and its "
                 f"proof, {digest(out / mb.INVENTORY_FILE)[:16]}")
    grader.check(case, mb.MATRIX_FILE, True,
                 f"{counts['cells']} cells of the two states with their controls and the receiver each ran on, "
                 f"{counts['executed']} executed and {counts['blocked']} blocked, {counts['pairs_formed']} of "
                 f"{counts['pairs']} pairs, {counts['framework_blocked']} blocked cells of the Framework's pipeline; "
                 f"contention cells, whose measured overlap is not zero: "
                 + (", ".join(counts["contention_cells"]) or "none") + f"; {digest(out / mb.MATRIX_FILE)[:16]}")
    return {"files": [mb.INVENTORY_FILE, mb.MATRIX_FILE]}


# ---------------------------------------------------------------- the quick check
def run_host(setup, grader):
    case, found = "host", setup["found"]
    study = found["study"]
    node, profile = here(setup)
    if profile is None:
        grader.check(case, "profile", False, f"this host, {node}, has no profile under {setup['config']['profiles']}: a "
                                             "host is a profile, named by what hostname prints")
        return None
    inventory = tool.read_inventory(setup["machine"], node)
    setup["inventory_now"] = inventory
    grader.check(case, "inventory", inventory["state"] is not None and not inventory["problems"],
                 f"as nvidia-smi answers now: {mb.inventory_said(inventory)}; read from: "
                 + "; ".join(f"{key} {value or 'not read'}" for key, value in inventory["read"].items())
                 if inventory["state"] is not None and not inventory["problems"] else
                 "the inventory of this host is not whole: " + "; ".join(inventory["problems"] or ["no GPU was named"]))
    station = profile["protocol_host"] == study["protocol_host"]
    if inventory["state"] == "mig_on":
        try:
            binding = mb.bind(inventory, study["layout"])
            grader.check(case, "layout", True, f"the instances are the declared layout: {mb.binding_said(binding)}. "
                                               f"{binding['isolation']}. It is proven by: python scripts/run_m3.py bind")
        except MigError as error:
            grader.check(case, "layout", False, f"the instances are not the declared layout: {error}")
    if not station:
        grader.note(case, f"this host is the host {profile['protocol_host']} of the protocol: the cells of family "
                          f"{mb.FAMILY} are those of the host {study['protocol_host']}. What runs here is a rehearsal of "
                          "the launcher on the full device: python scripts/run_m3.py session --quick")
    else:
        state = inventory["state"] if inventory["state"] in mb.STATES else None
        held = {name: read_session(setup, node, "session", name) is not None for name in mb.STATES}
        grader.note(case, "sessions of the gate on this host: " + ", ".join(
            f"{mb.STATE_WORDS[name]} {'present' if held[name] else 'not run'}" for name in mb.STATES)
            + (f". In the present state, {mb.STATE_WORDS[state]}: python scripts/run_m3.py session --quick, then python "
               "scripts/run_m3.py session" if state else "")
            + ". The other state is reached by the administrator: python scripts/run_m3.py layout")
    return {"state": inventory["state"], "station": station}


def run_quick(setup, grader):
    case, found = "quick", setup["found"]
    node, profile = here(setup)
    if profile is None:
        grader.check(case, "profile", False, f"this host, {node}, has no profile")
        return None
    sessions = {}
    for state in mb.STATES:
        record = read_session(setup, node, "quick", state)
        if record is not None:
            sessions[state] = {"record": record, "parts": read_parts(setup, record)}
    if not sessions:
        grader.check(case, "sessions", True, "this host holds no quick session yet, and nothing is read. It is run "
                                             "with: python scripts/run_m3.py session --quick")
        return None
    for state, item in sorted(sessions.items()):
        done, said = session_said(item["record"], item["parts"], found["study"])
        grader.check(case, mb.STATE_WORDS[state], done, said)
    station = profile["protocol_host"] == found["study"]["protocol_host"]
    matrix, _ = build_matrix(setup, sessions, "quick")
    matrix["note"] = "a quick session: the quick check of the launcher. No row of it is a row of the gate" + (
        "" if station else f", and this host is not the host {found['study']['protocol_host']} of the protocol")
    mb.check_matrix(matrix)
    write_json(setup["out"] / mb.MATRIX_FILE, matrix)
    counts = matrix["counts"]
    grader.check(case, "rows", counts["cells"] > 0 and not counts["failed"],
                 f"{counts['cells']} rows of the quick session(s) of this host: {counts['executed']} executed, each read "
                 f"against the DSP-only control of its own launches, {counts['blocked']} blocked, {counts['failed']} "
                 f"failed; {counts['pairs_formed']} of {counts['pairs']} pairs formed ({mb.MATRIX_FILE}, no record of the "
                 "gate)")
    say_rows(grader, case, matrix["cells"])
    return counts


RUNNERS = {"inputs": run_inputs, "sessions": run_sessions, "inventory": run_inventory, "bindings": run_bindings,
           "matrix": run_matrix, "framework": run_framework, "record": run_record, "host": run_host, "quick": run_quick}


def plan(config, args, root=ROOT):
    found = resolve(config, root)
    study = found["study"]
    print(f"{SELECTOR}: {INDEX}, the mode {config['mode']}, cases {', '.join(MODES[config['mode']])}; the sessions it "
          f"reads are of the kind {found['kind']}")
    for name in (args.config, root / config["study"], root / study["chain"]["list"], root / tool.CELLS_FILE,
                 root / tool.PROTOCOL_FILE, root / "scripts" / "run_m3.py", root / "scripts" / "run_sharing.py",
                 root / "src" / "ocudu_cuda_isac" / "episodes" / "mig_bridge.py"):
        print(f"  {tool.shown(name, root)}: {digest(name)[:16]}")
    print(f"  profiles: {', '.join(sorted(found['profiles']))}; the host {study['protocol_host']} of the protocol is "
          f"{', '.join(found['stations'])}")
    for item in found["parts"]:
        print(f"  {item['host']} {mb.STATE_WORDS[item['state']]} {item['part']}: {len(item['cells'])} cells from "
              f"{item['config']}: {', '.join(item['cells'])}")
    for first, second, key in found["pairs"]:
        print(f"  pair {first} against {second}: {key}")
    for item in found["overlays"]:
        print(f"  overlay {item['name']} of {item['of']} for {item['part']}: {len(item['changes'])} value(s) differ")
    print(f"  blocked cells of the Framework's pipeline: {', '.join(row['id'] for row in found['framework'])}")
    if len({item["part"] for item in found["parts"]}) != config["expect"]["parts"] \
            or len(found["framework"]) != config["expect"]["framework_cells"]:
        print(f"{SELECTOR}: the study holds other counts than the configuration expects", file=sys.stderr)
        return 1
    print(f"{SELECTOR}: the plan resolves; nothing was launched or written")
    return 0


def main(argv=None, root=ROOT, site=None, machine=None, home=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the records of this run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.plan:
            return plan(config, args, root)
    except (DriverError, MigError, HostChainError, WorkshopError, tool.RunError, gs.SharingError) as error:
        parser.exit(2, f"{SELECTOR}: {error}\n")
    if args.output_dir is None:
        parser.exit(2, f"{SELECTOR}: name a new directory with --output-dir, or ask for --plan\n")
    out = args.output_dir
    if out.exists():
        parser.exit(2, f"{SELECTOR}: {out} already exists. Evidence is never overwritten.\n")
    out.mkdir(parents=True)
    out = out.resolve()
    grader, cases = Grader(), MODES[config["mode"]]
    # The sessions are read under home, which is the checkout unless a unit case keeps them elsewhere.
    setup = {"config": config, "out": out, "root": Path(root), "home": Path(home or root), "found": None,
             "site": site or chain_tool.Site(), "machine": machine or tool.Machine()}
    measured = {}
    for case in cases:
        before = len(grader.results)
        try:
            if case != "inputs" and setup["found"] is None:
                grader.check(case, "inputs", False, "the inputs did not resolve")
                continue
            measured[case] = RUNNERS[case](setup, grader)
        except Exception as error:  # an unexpected fault fails its case and keeps the remaining cases
            (out / f"driver-error-{case}.txt").write_text(traceback.format_exc())
            grader.check(case, "driver", False, f"{type(error).__name__}: {error} (driver-error-{case}.txt)")
        finally:
            if len(grader.results) == before:
                grader.check(case, "driver", False, "the case produced no check")
    failed = grader.failed()
    cases_passed = [case for case in cases if not grader.failed(case)]
    complete = not failed
    grade = {
        "schema": GRADE_SCHEMA, "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name, "mode": config["mode"],
        "cases": len(cases), "cases_passed": len(cases_passed), "cases_failed": len(cases) - len(cases_passed),
        "checks": len(grader.results), "checks_passed": len(grader.results) - len(failed), "checks_failed": len(failed),
        "judgment": "pass" if complete else "fail",
        "hardware_gate": "closed" if complete else "open: a check failed",
        "acceptance": "build accepted: every time is recorded as its distribution and none is graded",
        "reason": "every check of every case passed" if not failed else
                  f"{len(failed)} check(s) failed, first: {failed[0]['case']} {failed[0]['check']}",
        "measured": measured, "results": grader.results}
    grader.lines.append(f"{SELECTOR}: {len(cases_passed)} of {len(cases)} cases passed, "
                        f"{len(grader.results) - len(failed)} of {len(grader.results)} checks")
    write_json(out / "grade.json", grade)
    (out / "grade.txt").write_bytes(("\n".join(grader.lines) + "\n").encode("ascii", "backslashreplace"))
    commit = None
    if (Path(root) / ".git").exists():
        try:
            commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=False, timeout=20).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "manifest.json")
    write_json(out / "manifest.json", {
        "schema": "integration-manifest/v1", "selector": SELECTOR, "index": INDEX, "run_id": out.parent.name,
        "host": platform.node(), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": commit,
        "python": platform.python_version(), "config": {"path": str(args.config), "sha256": digest(args.config)},
        "launched": "no worker: the cells are launched by scripts/run_m3.py, one session in each state of the station, "
                    "and this driver reads what the sessions left",
        "files": {path.name: digest(path) for path in files}})
    print(f"{SELECTOR}: {grade['judgment']}, hardware gate {grade['hardware_gate']} ({out / 'grade.json'})")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
