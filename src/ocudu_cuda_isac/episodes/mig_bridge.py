"""The GPU instances of the station and their controls (workshop step I-13, selector mig_bridge).

A pass of Sprints 8.1 and 8.2. The station has two states, MIG off and MIG on, and a change of
state is made by its administrator. With MIG off the receiver and the sensor share the full
device, under MPS or outside every daemon. With MIG on each of the two is bound to a GPU instance
of its own by the MIG UUID of its compute instance, and the ring between them is host memory.
This module holds what needs no device and no process:

  the inventory     what nvidia-smi printed, read into a mig-inventory/v1 record: the GPU, the
                    state of MIG, and every instance with its identifiers, its profile and its
                    memory. What could not be read is listed and assumed nowhere.
  the binding       the layout that the study declares against an inventory. Two compute
                    instances on one GPU instance, reversed roles, a wrong parent GPU, a
                    duplicate UUID and too little memory are refused before a worker starts.
  the proof         what a probe that ran in the environment of a worker said of its own device,
                    beside the process table of the driver: proven, contradicted or not shown.
  the cells         the cells of a state from the planned cells of family F11, the launch mode
                    of each, and their pairs through the pair checker of protocol W.
  the controls      a cell is read against the DSP-only control of its own session, on its own
                    host, in its own state and on an instance of its own size. A measurement of
                    another host, of another state, of another receiver or of an instance of
                    another size is refused as a control.
  the slowdown      the service time beside a sensor over the service time alone, at one stated
                    boundary.
  the matrix        station_matrix.json from the rows that the sessions kept.

Nothing here is graded: every time is a distribution with its sample count. The launcher is
scripts/run_m3.py, and the gate driver tests/integration/mig_bridge.py. Standard library only.
ASCII only.
"""

import copy
import hashlib
import json
from pathlib import Path
import re

INDEX, SELECTOR, FAMILY = "I-13", "mig_bridge", "F11"
TICKETS = ("S8.1", "S8.2")
STUDY_SCHEMA = "ws-station/v1"
INVENTORY_SCHEMA = "mig-inventory/v1"
BINDING_SCHEMA = "mig-binding/v1"
PROOF_SCHEMA = "mig-binding-proof/v1"
SESSION_SCHEMA = "station-session/v1"
PART_SCHEMA = "station-part/v1"
RECORD_SCHEMA = "mig-inventory-record/v1"
MATRIX_SCHEMA = "station-matrix/v1"
INVENTORY_FILE, MATRIX_FILE = "mig_inventory.json", "station_matrix.json"
STUDY_FILE = "experiments/infocom_ws/station/station.json"
# The two states of the station, and what a host without the capability is.
STATES = ("mig_off", "mig_on")
NOT_CAPABLE = "not_capable"
STATE_WORDS = {"mig_off": "MIG off", "mig_on": "MIG on", NOT_CAPABLE: "no MIG capability"}
# The entries of the axis gpu_sharing that the family launches, the state each needs, and the launch mode of
# the accepted launcher that runs it. The entry mig is launched as two processes outside every MPS daemon,
# each with the MIG UUID of its instance in its environment.
ENTRIES = ("mps_default", "time_slicing", "mig")
ENTRIES_OF = {"mig_off": ("mps_default", "time_slicing"), "mig_on": ("mig",)}
LAUNCHED_AS = {"mps_default": "mps_default", "time_slicing": "time_slicing", "mig": "time_slicing"}
BASE_ENTRY = "mps_default"
# How the planned cells of the family name an entry in their identifier.
SHORT = {"mps_default": "mps", "time_slicing": "time_slicing", "mig": "mig"}
ROLES = ("receiver", "sensor")
RECEIVERS = ("staged_harness", "du_gnb")
SPLITS = {"staged_harness": "staged_harness", "du_gnb": "monolithic"}
HOST_AXIS = "deepsig_ocudu"
FRAMEWORK_AXIS = "aerial_framework"
FACTORS = ("window_phase", "sensor_load")
# The keys that a pair of the family may differ in, as the family F11 of protocol W lists them.
VARY = ("placement", "gpu_sharing", "factor.sensor_load")
VARIABLE = "CUDA_VISIBLE_DEVICES"
KINDS = ("session", "quick")
PART_STATES = ("executed", "blocked", "failed")
ROW_STATES = ("executed", "blocked", "failed")
STUDY_FIELDS = ("schema", "index", "family", "tickets", "decided", "protocol_host", "placement", "states", "entries",
                "layout", "bridge", "receivers", "launch", "base", "chain", "window_acquisition_ms", "framework", "rules",
                "note")
LAYOUT_FIELDS = ("gpu", "roles", "create", "remove", "basis")
ROLE_FIELDS = ("device", "profile", "min_memory_mib")
RECEIVER_FIELDS = ("split", "cells", "driver", "config", "quick_config", "overlay", "arms", "control_arm", "boundary")
FRAMEWORK_FIELDS = ("status", "cells", "reason", "message", "versions", "page", "decided")
RULE_FIELDS = ("control", "pair", "slowdown", "blocked", "binding")
MIG_MODES = ("Enabled", "Disabled")
RAW_LIMIT = 24000
PROFILE = re.compile(r"^(?:(\d+)c\.)?(\d+)g\.(\d+)gb(\+[a-z0-9.+]+)?$")
HEX_UUID = re.compile(r"^(?:MIG-|GPU-)?([0-9a-fA-F]{8})-([0-9a-fA-F]{4})-([0-9a-fA-F]{4})-([0-9a-fA-F]{4})-([0-9a-fA-F]{12})$")
BUS = re.compile(r"^GPU [0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f]$")
GPU_LINE = re.compile(r"^GPU (\d+):\s*(.*?)\s*\(UUID:\s*([^)\s]+)\)")
MIG_LINE = re.compile(r"^MIG\s+(\S+)\s+Device\s+(\d+):\s*\(UUID:\s*([^)\s]+)\)")
GI_ROW = re.compile(r"^\|\s+(\d+)\s+MIG\s+(\S+)\s+(\d+)\s+(\d+)\s+(\d+):(\d+)\s+\|")
CI_ROW = re.compile(r"^\|\s+(\d+)\s+(\d+)\s+MIG\s+(\S+)\s+(\d+)\s+(\d+)(?:\s+(\d+):(\d+))?\s+\|")
# A row of the box "Processes" of nvidia-smi. The box "MIG devices" above it holds rows of numbers too, with
# further cells: a row of a process is one cell, and it is read behind the line that names its box.
PROCESS_HEAD = re.compile(r"^\|\s*Processes:")
PROCESS_ROW = re.compile(r"^\|\s+(\d+)\s+(\d+|N/A)\s+(\d+|N/A)\s+(\d+)\s+([A-Za-z+]+)\s+([^|]+?)\s+(\d+\s*MiB|N/A)\s+\|$")
# The questions that an inventory asks of nvidia-smi, by name. The first three are the ones that the accepted
# launcher and the preflight of the hosts ask; the others are asked where a GPU reports MIG as enabled.
QUESTIONS = {
    "gpus": ("--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"),
    "modes": ("--query-gpu=index,mig.mode.current,mig.mode.pending", "--format=csv,noheader"),
    "listing": ("-L",),
    "query": ("-q",),
    "gpu_instances": ("mig", "-lgi"),
    "compute_instances": ("mig", "-lci"),
}
ALWAYS = ("gpus", "modes", "listing")


class MigError(ValueError):
    """An inventory, a binding, a control or a record of the station is refused. The message says why."""


# ---------------------------------------------------------------- small things
def sha256_of(value):
    """The hash of a JSON value in its canonical form."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                          .encode("ascii")).hexdigest()


def printable(text):
    """What a tool printed, as one line of printable ASCII."""
    made = []
    for char in " | ".join(part.strip() for part in str(text).splitlines() if part.strip()):
        made.append(char if " " <= char <= "~" else "\\x%02x" % (ord(char) & 0xff))
    return re.sub(r" {2,}", " ", "".join(made))


def known(value):
    """A cell of nvidia-smi, or None where the driver has no value for it."""
    if value is None:
        return None
    text = str(value).strip()
    return None if text.strip("[]").strip() in ("", "N/A", "Not Supported", "None") else text


def number(value):
    """The first integer of a cell such as "126000 MiB", or None."""
    found = re.search(r"-?\d+", str(value)) if known(value) is not None else None
    return int(found.group(0)) if found else None


def uuid_hex(uuid):
    """The 32 hexadecimal digits of a UUID as nvidia-smi prints it, GPU-... or MIG-..., in lower case, or None.

    The CUDA runtime gives the 16 bytes of the identifier of a device, and a tool of the core
    prints them as 32 digits. The two forms are compared by their digits.
    """
    text = str(uuid or "").strip()
    found = HEX_UUID.match(text)
    if found:
        return "".join(found.groups()).lower()
    return text.lower() if re.fullmatch(r"[0-9a-fA-F]{32}", text) else None


def profile_of(name):
    """What the name of an instance says: its compute slices, its GPU slices and its nominal memory. None if no name.

    3g.126gb is a GPU instance of three slices and 126 GB with a compute instance that spans it.
    1c.3g.126gb is a compute instance of one slice on such a GPU instance.
    """
    found = PROFILE.match(str(name or ""))
    if not found:
        return None
    compute, slices, memory, suffix = found.groups()
    return {"compute_slices": int(compute) if compute else int(slices), "gpu_slices": int(slices),
            "nominal_memory_mib": int(memory) * 1024, "spans": compute is None, "suffix": suffix}


# ---------------------------------------------------------------- what nvidia-smi printed
def rows_of(text, width):
    """The rows of a csv,noheader answer of nvidia-smi: lists of exactly width cells, each stripped."""
    rows = []
    for line in (text or "").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) == width and any(cells):
            rows.append(cells)
    return rows


def parse_gpus(text):
    """--query-gpu=index,uuid,name,memory.total: one GPU per row."""
    return [{"index": int(row[0]), "uuid": known(row[1]), "name": known(row[2]), "memory_mib": number(row[3])}
            for row in rows_of(text, 4) if row[0].isdigit()]


def parse_modes(text):
    """--query-gpu=index,mig.mode.current,mig.mode.pending: the mode of each GPU now and after its next reset."""
    return [{"gpu": int(row[0]), "current": known(row[1]), "pending": known(row[2])}
            for row in rows_of(text, 3) if row[0].isdigit()]


def parse_listing(text):
    """nvidia-smi -L: (the GPUs, the instances under them), each with the UUID that a process is bound by."""
    gpus, devices, gpu = [], [], None
    for line in (text or "").splitlines():
        head = GPU_LINE.match(line.strip())
        if head:
            gpu = int(head.group(1))
            gpus.append({"index": gpu, "name": head.group(2) or None, "uuid": head.group(3)})
            continue
        found = MIG_LINE.match(line.strip())
        if found:
            devices.append({"gpu": gpu, "name": found.group(1), "device": int(found.group(2)), "uuid": found.group(3)})
    return gpus, devices


def parse_query(text):
    """nvidia-smi -q: per GPU its UUID, its MIG mode, its MIG devices and its processes.

    The listing is a tree of "key : value" lines by indentation. A MIG device names its index,
    its GPU instance and its compute instance, the multiprocessors it holds and its memory. A
    process names the GPU instance and the compute instance it runs in. A release that prints
    another form gives fewer fields here, and the inventory says which.

    Two forms of a device are read. The driver 595.58.03 of the station prints each device as a
    block "MIG Device" directly under its GPU, with its memory under "Shared FB Memory Usage" and
    its multiprocessors under "Device Attributes", "Shared". The other form has one line
    "MIG devices" above the blocks and the memory under "FB Memory Usage".
    """
    gpus, current, section, level, device, memory = [], None, None, 0, None, False
    pending, order = {}, None
    for raw in (text or "").splitlines():
        if not raw.strip():
            continue
        indent, line = len(raw) - len(raw.lstrip(" ")), raw.strip()
        if indent == 0 and BUS.match(line):
            current = {"bus": line[4:], "uuid": None, "name": None, "mode": None, "pending": None, "devices": [],
                       "processes": [], "process_form": None}
            gpus.append(current)
            section, device, memory, pending, order = None, None, False, {}, None
            continue
        if current is None:
            continue
        key, separator, value = line.partition(":")
        key, value = key.strip().lower(), (value.strip() if separator else None)
        if section is not None and indent <= level:
            section, device, memory = None, None, False
        if section is None:
            if key == "gpu uuid":
                current["uuid"] = known(value)
            elif key == "product name":
                current["name"] = known(value)
            elif key == "mig mode" and value is None:
                section, level = "mode", indent
            elif key == "mig devices" and value is None:
                section, level = "devices", indent
            elif key == "mig device" and value is None:
                # No line stands above the devices: the block of a device ends where the next key of the GPU begins.
                section, level, memory = "devices", indent, False
                device = {"device": None, "gpu_instance": None, "compute_instance": None, "multiprocessors": None,
                          "memory_mib": None}
                current["devices"].append(device)
            elif key == "processes" and value is None:
                section, level, pending, order = "processes", indent, {}, None
            continue
        if section == "mode":
            if key == "current":
                current["mode"] = known(value)
            elif key == "pending":
                current["pending"] = known(value)
        elif section == "devices":
            if key == "mig device" and value is None:
                device = {"device": None, "gpu_instance": None, "compute_instance": None, "multiprocessors": None,
                          "memory_mib": None}
                current["devices"].append(device)
                memory = False
            elif device is None:
                continue
            elif key == "index":
                device["device"] = number(value)
            elif key == "gpu instance id":
                device["gpu_instance"] = number(value)
            elif key == "compute instance id":
                device["compute_instance"] = number(value)
            elif key == "multiprocessor count":
                device["multiprocessors"] = number(value)
            elif key in ("fb memory usage", "shared fb memory usage") and value is None:
                memory = True
            elif memory and key == "total":
                device["memory_mib"], memory = number(value), False
            elif value is None:
                memory = False
        elif section == "processes":
            if key in ("gpu instance id", "compute instance id"):
                name = "gpu_instance" if key.startswith("gpu") else "compute_instance"
                if order is None:
                    order = "after" if current["processes"] else "before"
                    current["process_form"] = f"the instance identifiers stand {order} the process identifier"
                if order == "before":
                    pending[name] = number(value)
                elif current["processes"]:
                    current["processes"][-1][name] = number(value)
            elif key == "process id":
                current["processes"].append({"pid": number(value), "gpu_instance": pending.get("gpu_instance"),
                                             "compute_instance": pending.get("compute_instance"), "type": None,
                                             "name": None, "memory_mib": None})
                pending = {}
            elif current["processes"] and key == "type":
                current["processes"][-1]["type"] = known(value)
            elif current["processes"] and key == "name":
                current["processes"][-1]["name"] = known(value)
            elif current["processes"] and key == "used gpu memory":
                current["processes"][-1]["memory_mib"] = number(value)
    return gpus


def parse_gpu_instances(text):
    """nvidia-smi mig -lgi: the GPU instances, each with its profile, its identifier and its placement."""
    made = []
    for line in (text or "").splitlines():
        found = GI_ROW.match(line.strip())
        if found:
            gpu, name, profile, instance, start, size = found.groups()
            made.append({"gpu": int(gpu), "name": name, "profile_id": int(profile), "gpu_instance": int(instance),
                         "placement": {"start": int(start), "size": int(size)}})
    return made


def parse_compute_instances(text):
    """nvidia-smi mig -lci: the compute instances, each with the GPU instance it lies on."""
    made = []
    for line in (text or "").splitlines():
        found = CI_ROW.match(line.strip())
        if found:
            gpu, parent, name, profile, instance = found.groups()[:5]
            made.append({"gpu": int(gpu), "gpu_instance": int(parent), "name": name, "profile_id": int(profile),
                         "compute_instance": int(instance)})
    return made


def parse_process_table(text):
    """The process table of nvidia-smi without an option: GPU, GI, CI, PID, type, name and memory per row.

    Only the box "Processes" is read. With MIG enabled the driver prints a box "MIG devices"
    above it, whose rows begin with a GPU, a GPU instance, a compute instance and the index of a
    device: read as a process, such a row would name the index of a device as a process.
    """
    made, inside = [], False
    for line in (text or "").splitlines():
        line = line.strip()
        if PROCESS_HEAD.match(line):
            inside = True
            continue
        found = PROCESS_ROW.match(line) if inside else None
        if found:
            gpu, parent, instance, pid, kind, name, memory = found.groups()
            made.append({"gpu": int(gpu), "gpu_instance": number(parent), "compute_instance": number(instance),
                         "pid": int(pid), "type": kind, "name": name.strip(), "memory_mib": number(memory)})
    return made


def processes_of(query_text=None, table_text=None):
    """Every process that the driver lists on a GPU, with the instance it runs in: (rows, where they were read).

    The listing nvidia-smi -q is read first, and the table of nvidia-smi without an option where
    the listing names no process. A row without an instance is a process on the full device.
    """
    rows = [dict(process, gpu=place) for place, gpu in enumerate(parse_query(query_text)) for process in gpu["processes"]
            if process["pid"] is not None]
    if rows:
        return rows, "nvidia-smi -q"
    rows = parse_process_table(table_text)
    return rows, ("nvidia-smi" if rows else None)


# ---------------------------------------------------------------- the inventory
def state_of(modes):
    """The state of a host from the MIG mode of its GPUs: mig_on, mig_off or not_capable, and what is in the way."""
    problems = []
    current = [mode["current"] for mode in modes]
    if not modes:
        return None, ["the driver named no GPU with its MIG mode"]
    if all(value is None for value in current):
        return NOT_CAPABLE, problems
    wrong = sorted({str(value) for value in current if value is not None and value not in MIG_MODES})
    if wrong:
        problems.append(f"the driver reports the MIG mode {', '.join(wrong)}: a mode is Enabled or Disabled")
    for mode in modes:
        if mode["pending"] is not None and mode["current"] is not None and mode["pending"] != mode["current"]:
            problems.append(f"GPU {mode['gpu']} is {mode['current']} now and {mode['pending']} after its next reset: a "
                            "change of state is pending, and a session runs in one state")
    if "Enabled" in current and "Disabled" in current:
        problems.append("one GPU of the host has MIG enabled and another has not: a session runs in one state")
    return ("mig_on" if "Enabled" in current else "mig_off"), problems


def inventory_of(answers, host=None, read_utc=None):
    """The mig-inventory/v1 record of what nvidia-smi answered.

    answers maps a name of QUESTIONS to {"status", "text"}. The GPUs, the modes and the listing
    are needed. The instances are read from the listing, which gives the UUID of each; their
    GPU instance, their compute instance, their multiprocessors and their memory are read from
    nvidia-smi -q where it prints them, and the tables of nvidia-smi mig stand beside both. What
    could not be read is a problem of the record, and nothing takes its place.
    """
    def said(name):
        item = answers.get(name) or {}
        return item.get("text") or "" if item.get("status") == 0 else ""

    problems = []
    for name in ALWAYS:
        item = answers.get(name)
        if item is None or item.get("status") != 0:
            problems.append(f"nvidia-smi {' '.join(QUESTIONS[name])} " + (
                "was not asked" if item is None else
                f"ended with status {item.get('status')}: {printable(item.get('text') or '')[:200]}"))
    gpus = parse_gpus(said("gpus"))
    listed, devices = parse_listing(said("listing"))
    if not gpus:
        gpus = [{"index": item["index"], "uuid": item["uuid"], "name": item["name"], "memory_mib": None} for item in listed]
    queried = parse_query(said("query"))
    modes = parse_modes(said("modes"))
    read = {"modes": "query-gpu" if modes else None, "devices": "nvidia-smi -L" if devices else None,
            "instances": None, "memory": None, "tables": None}
    if not modes and queried and any(gpu["mode"] is not None or gpu["pending"] is not None for gpu in queried):
        modes = [{"gpu": place, "current": gpu["mode"], "pending": gpu["pending"]} for place, gpu in enumerate(queried)]
        read["modes"] = "nvidia-smi -q"
    if not modes and gpus and (answers.get("modes") or {}).get("status") == 0:
        modes = [{"gpu": gpu["index"], "current": None, "pending": None} for gpu in gpus]
        read["modes"] = "no mode is reported"
    state, found = state_of(modes)
    problems += found
    by_gpu = {mode["gpu"]: mode for mode in modes}
    for gpu in gpus:
        gpu["mig"] = {"current": (by_gpu.get(gpu["index"]) or {}).get("current"),
                      "pending": (by_gpu.get(gpu["index"]) or {}).get("pending")}
    # What nvidia-smi -q says of each instance, by the GPU and by the index that the listing gives it.
    detail = {}
    for place, gpu in enumerate(queried):
        index = next((item["index"] for item in gpus if item["uuid"] and item["uuid"] == gpu["uuid"]), place)
        for item in gpu["devices"]:
            if item["device"] is not None:
                detail[(index, item["device"])] = item
    made = []
    for device in devices:
        more = detail.get((device["gpu"], device["device"])) or {}
        named = profile_of(device["name"]) or {}
        made.append({"gpu": device["gpu"], "device": device["device"], "name": device["name"], "uuid": device["uuid"],
                     "gpu_instance": more.get("gpu_instance"), "compute_instance": more.get("compute_instance"),
                     "multiprocessors": more.get("multiprocessors"), "memory_mib": more.get("memory_mib"),
                     "nominal_memory_mib": named.get("nominal_memory_mib")})
    if made and all(device["gpu_instance"] is not None and device["compute_instance"] is not None for device in made):
        read["instances"] = "nvidia-smi -q"
    if made and all(device["memory_mib"] is not None for device in made):
        read["memory"] = "nvidia-smi -q"
    elif made and all(device["nominal_memory_mib"] is not None for device in made):
        read["memory"] = "the name of the profile"
    gpu_instances = parse_gpu_instances(said("gpu_instances"))
    compute_instances = parse_compute_instances(said("compute_instances"))
    if made and read["instances"] is None and gpu_instances and compute_instances:
        read["instances"] = "nvidia-smi mig -lgi and -lci, without the UUID of an instance"
    # The two tables are answered to the administrator alone on some hosts. What they said is kept, and
    # an inventory whose listing names the instance of every device needs neither.
    refused = []
    for name in ("gpu_instances", "compute_instances"):
        item = answers.get(name)
        if item is not None and item.get("status") != 0:
            lines = (item.get("text") or "").strip().splitlines()
            refused.append(f"nvidia-smi {' '.join(QUESTIONS[name])} ended with status {item.get('status')}: "
                           + printable(lines[0] if lines else "no output")[:120])
    if gpu_instances and compute_instances:
        read["tables"] = "nvidia-smi mig -lgi and -lci"
    elif refused:
        read["tables"] = "not answered: " + "; ".join(refused)
    if state == "mig_on" and not made:
        problems.append("MIG is enabled and nvidia-smi -L lists no instance: none was created, or the listing has "
                        "another form than 'MIG <profile> Device <n>: (UUID: MIG-...)'")
    if state in ("mig_off", NOT_CAPABLE) and made:
        problems.append(f"nvidia-smi -L lists {len(made)} instance(s) and the driver reports no enabled MIG mode")
    if made and gpu_instances and len(compute_instances) != len(made):
        problems.append(f"nvidia-smi -L lists {len(made)} instance(s) and nvidia-smi mig -lci {len(compute_instances)} "
                        "compute instance(s)")
    record = {"schema": INVENTORY_SCHEMA, "host": host, "read_utc": read_utc, "state": state, "gpus": gpus,
              "devices": made, "gpu_instances": gpu_instances, "compute_instances": compute_instances, "read": read,
              "problems": problems,
              "raw": {name: {"command": ["nvidia-smi", *QUESTIONS[name]], "status": item.get("status"),
                             "text": (item.get("text") or "")[:RAW_LIMIT]}
                      for name, item in sorted(answers.items()) if name in QUESTIONS}}
    record["identity_sha256"] = identity_of(record)
    return record


def identity_of(inventory):
    """The hash of what an inventory is: the host, the state, the GPUs and the instances. No time and no raw text."""
    return sha256_of({"host": inventory.get("host"), "state": inventory.get("state"),
                      "gpus": [{key: gpu.get(key) for key in ("index", "uuid", "name", "mig")}
                               for gpu in inventory.get("gpus", [])],
                      "devices": [{key: device.get(key) for key in ("gpu", "device", "name", "uuid", "gpu_instance",
                                                                    "compute_instance", "memory_mib")}
                                  for device in inventory.get("devices", [])]})


def check_inventory(inventory):
    """A mig-inventory/v1 record as a file holds it. Raises MigError where it is none or was changed."""
    if not isinstance(inventory, dict) or inventory.get("schema") != INVENTORY_SCHEMA:
        raise MigError(f"an inventory is a {INVENTORY_SCHEMA} object")
    for name in ("state", "gpus", "devices", "gpu_instances", "compute_instances", "read", "problems", "identity_sha256"):
        if name not in inventory:
            raise MigError(f"the inventory names no {name}")
    if inventory["state"] not in STATES + (NOT_CAPABLE, None):
        raise MigError(f"the inventory names the state {inventory['state']!r}: " + ", ".join(STATES + (NOT_CAPABLE,)))
    if inventory["identity_sha256"] != identity_of(inventory):
        raise MigError("the inventory does not have the hash it names: it was changed after it was read")
    return inventory


def inventory_said(inventory):
    """An inventory in one line."""
    gpus = "; ".join(f"GPU {gpu['index']} {gpu['name']} {gpu['uuid']}"
                     + (f", {gpu['memory_mib']} MiB" if gpu.get("memory_mib") else "")
                     + f", MIG {(gpu.get('mig') or {}).get('current') or 'not reported'}" for gpu in inventory["gpus"])
    devices = "; ".join(
        f"device {device['device']} on GPU {device['gpu']}: {device['name']} {device['uuid']}"
        + (f", GPU instance {device['gpu_instance']} compute instance {device['compute_instance']}"
           if device["gpu_instance"] is not None else "")
        + (f", {device['memory_mib']} MiB" if device["memory_mib"] is not None else "")
        + (f", {device['multiprocessors']} multiprocessors" if device["multiprocessors"] is not None else "")
        for device in inventory["devices"])
    return (f"state {STATE_WORDS.get(inventory['state'], 'not read')}: {gpus or 'no GPU was named'}"
            + (f"; {len(inventory['devices'])} instance(s): {devices}" if inventory["devices"] else "; no instance"))


# ---------------------------------------------------------------- the study record
def check_layout(layout):
    """The layout of the instances that the study declares: which instance of which profile each role is bound to."""
    if not isinstance(layout, dict) or set(layout) != set(LAYOUT_FIELDS):
        raise MigError("a layout names exactly " + ", ".join(LAYOUT_FIELDS))
    if type(layout["gpu"]) is not int or layout["gpu"] < 0:
        raise MigError("a layout names its GPU by the index that nvidia-smi gives it")
    roles = layout["roles"]
    if not isinstance(roles, dict) or tuple(roles) != ROLES:
        raise MigError("a layout names the roles " + " and ".join(ROLES) + ", in that order")
    for role, item in roles.items():
        if not isinstance(item, dict) or set(item) != set(ROLE_FIELDS) or type(item["device"]) is not int \
                or item["device"] < 0 or type(item["min_memory_mib"]) is not int or item["min_memory_mib"] < 1:
            raise MigError(f"the {role} of a layout names exactly " + ", ".join(ROLE_FIELDS)
                           + ": the index of its instance, its profile and the memory it needs")
        named = profile_of(item["profile"])
        if named is None or not named["spans"]:
            raise MigError(f"the {role} of a layout names the profile {item['profile']!r}: a GPU instance whose one "
                           "compute instance spans it is named as 3g.126gb")
    if roles["receiver"]["device"] == roles["sensor"]["device"]:
        raise MigError("the layout binds the receiver and the sensor to one instance: each has a GPU instance of its own")
    for name in ("create", "remove"):
        if not isinstance(layout[name], list) or not layout[name] \
                or any(not isinstance(line, str) or not line.strip() for line in layout[name]):
            raise MigError("a layout lists the commands by which the administrator creates it and removes it")
    if not isinstance(layout["basis"], str) or not layout["basis"].strip():
        raise MigError("a layout says what it rests on")
    return layout


def check_setting(item, phases):
    if not isinstance(item, list) or len(item) != 2 or item[0] not in phases or type(item[1]) is not int or item[1] < 1:
        raise MigError(f"an overlap setting is a pair of a window phase of {', '.join(phases)} and a load: {item!r}")
    return {"window_phase": item[0], "sensor_load": item[1]}


def setting_name(setting):
    return f"{setting['window_phase']}-x{setting['sensor_load']}"


def check_study(study, phases=("third", "first", "second")):
    """The record ws-station/v1. Raises MigError with the rule that it breaks."""
    if not isinstance(study, dict) or set(study) != set(STUDY_FIELDS) or study["schema"] != STUDY_SCHEMA:
        raise MigError(f"the study of the station is a {STUDY_SCHEMA} object with exactly " + ", ".join(STUDY_FIELDS))
    if study["index"] != INDEX or study["family"] != FAMILY or study["tickets"] != list(TICKETS):
        raise MigError(f"the study of the station is of {INDEX}, of the family {FAMILY} and of the tickets "
                       + ", ".join(TICKETS))
    states = study["states"]
    if not isinstance(states, dict) or tuple(states) != STATES:
        raise MigError("states names " + " and ".join(STATES) + ", in that order")
    for state, item in states.items():
        if not isinstance(item, dict) or set(item) != {"entries", "what"} or tuple(item["entries"]) != ENTRIES_OF[state]:
            raise MigError(f"the state {state} launches " + ", ".join(ENTRIES_OF[state]) + ", and says what it is")
    entries = study["entries"]
    if not isinstance(entries, dict) or tuple(entries) != ENTRIES:
        raise MigError("entries names " + ", ".join(ENTRIES) + ", in that order")
    for entry, item in entries.items():
        if not isinstance(item, dict) or set(item) != {"launched_as", "what"} or item["launched_as"] != LAUNCHED_AS[entry]:
            raise MigError(f"the entry {entry} is launched as {LAUNCHED_AS[entry]}, and says what it is")
    check_layout(study["layout"])
    receivers = study["receivers"]
    if not isinstance(receivers, dict) or tuple(receivers) != RECEIVERS:
        raise MigError("receivers names " + " and ".join(RECEIVERS) + ", in that order")
    for name, item in receivers.items():
        if not isinstance(item, dict) or set(item) != set(RECEIVER_FIELDS) or item["split"] != SPLITS[name]:
            raise MigError(f"the receiver {name} names exactly " + ", ".join(RECEIVER_FIELDS) + f", on the split "
                           f"{SPLITS[name]}")
        if not isinstance(item["cells"], list) or not item["cells"] or len(set(item["cells"])) != len(item["cells"]):
            raise MigError(f"the receiver {name} lists the cells it is launched at, each once")
        overlay = item["overlay"]
        if not isinstance(overlay, dict) or set(overlay) != {"gate", "name"}:
            raise MigError(f"the receiver {name} names the gate of the chain whose overlay it takes, and the overlay")
        if not isinstance(item["arms"], list) or item["control_arm"] not in item["arms"]:
            raise MigError(f"the receiver {name} lists its arms, and its DSP-only control is one of them")
        for key in ("driver", "config", "quick_config", "boundary"):
            if not isinstance(item[key], str) or not item[key].strip():
                raise MigError(f"the receiver {name} names its {key}")
    launch = study["launch"]
    if not isinstance(launch, dict) or tuple(launch) != KINDS:
        raise MigError("launch names " + " and ".join(KINDS) + ", in that order")
    for kind, item in launch.items():
        if not isinstance(item, dict) or tuple(item) != ENTRIES:
            raise MigError(f"launch.{kind} names " + ", ".join(ENTRIES) + ", in that order")
        for entry, settings in item.items():
            if not isinstance(settings, list) or not settings:
                raise MigError(f"launch.{kind}.{entry} lists its overlap settings")
            made = [check_setting(setting, phases) for setting in settings]
            if len({setting_name(setting) for setting in made}) != len(made):
                raise MigError(f"launch.{kind}.{entry} names an overlap setting twice")
        # Every cell of another entry is read against MPS on the same station under its own setting.
        offered = {setting_name(check_setting(setting, phases)) for setting in item[BASE_ENTRY]}
        for entry in ENTRIES:
            missing = [setting_name(check_setting(setting, phases)) for setting in item[entry]
                       if setting_name(check_setting(setting, phases)) not in offered]
            if missing:
                raise MigError(f"launch.{kind}.{entry} names {missing[0]}, which {BASE_ENTRY} does not run: a cell is "
                               "read against MPS on the same station under its own overlap setting")
    base = study["base"]
    if base != {"gpu_sharing": BASE_ENTRY, "window_phase": phases[0], "sensor_load": 1}:
        raise MigError(f"the base of the family is {BASE_ENTRY} with the window of the demonstration, {phases[0]}, and "
                       "one submission per window: the workload of the baseline of the Spark")
    if [base["window_phase"], base["sensor_load"]] not in launch["session"][BASE_ENTRY]:
        raise MigError("the sessions launch the workload of the baseline of the Spark under MPS")
    chain = study["chain"]
    if not isinstance(chain, dict) or set(chain) != {"list", "sense_core_gate"}:
        raise MigError("chain names the list of the short chain and its gate of the sensing core")
    if not isinstance(study["window_acquisition_ms"], (int, float)) or isinstance(study["window_acquisition_ms"], bool) \
            or study["window_acquisition_ms"] <= 0:
        raise MigError("window_acquisition_ms is the acquisition time of the window that the engine of a cell reads")
    framework = study["framework"]
    if not isinstance(framework, dict) or set(framework) != set(FRAMEWORK_FIELDS) or framework["status"] != "blocked" \
            or not isinstance(framework["cells"], list) or not framework["cells"] \
            or not isinstance(framework["versions"], dict) or not framework["versions"]:
        raise MigError("framework names exactly " + ", ".join(FRAMEWORK_FIELDS) + ": its cells are blocked cells")
    for key in ("reason", "message", "page", "decided"):
        if not isinstance(framework[key], str) or not framework[key].strip():
            raise MigError(f"framework names its {key}")
    rules = study["rules"]
    if not isinstance(rules, dict) or set(rules) != set(RULE_FIELDS) \
            or any(not isinstance(text, str) or not text.strip() for text in rules.values()):
        raise MigError("rules states exactly " + ", ".join(RULE_FIELDS))
    for key in ("decided", "protocol_host", "placement", "bridge", "note"):
        if not isinstance(study[key], str) or not study[key].strip():
            raise MigError(f"the study of the station names its {key}")
    return study


def load_study(path, phases=("third", "first", "second")):
    try:
        study = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise MigError(f"cannot read the study of the station {path}: {error}") from None
    return check_study(study, phases)


def launch_of(study, kind, state):
    """What a session of a kind launches in a state: {the launch mode: [(the entry, its overlap settings)]} in order.

    A launch mode is an entry of the accepted launcher. In one state every mode runs one entry
    of the family, so a row of the accepted driver is the row of one cell.
    """
    if kind not in KINDS:
        raise MigError(f"a session is one of {', '.join(KINDS)}, not {kind!r}")
    if state not in STATES:
        raise MigError(f"a session runs in one of the states {', '.join(STATES)}, not {state!r}")
    made = {}
    for entry in ENTRIES_OF[state]:
        mode = LAUNCHED_AS[entry]
        if mode in made:
            raise MigError(f"two entries of the state {state} are launched as {mode}")
        made[mode] = {"entry": entry, "settings": [check_setting(item, ("third", "first", "second"))
                                                   for item in study["launch"][kind][entry]]}
    return made


# ---------------------------------------------------------------- the binding
def _others(role):
    return ROLES[1 - ROLES.index(role)]


def isolation_basis(inventory, first, second):
    """Why two instances are two GPU instances, as the inventory shows it. Raises MigError where it does not."""
    if first["gpu_instance"] is not None and second["gpu_instance"] is not None:
        if first["gpu_instance"] == second["gpu_instance"]:
            raise MigError(f"the instances {first['uuid']} and {second['uuid']} are two compute instances on one GPU "
                           f"instance, {first['gpu_instance']}: they share its memory and its multiprocessors, and a "
                           "worker of each role has a GPU instance of its own")
        return (f"the receiver runs in the GPU instance {first['gpu_instance']} and the sensor in "
                f"{second['gpu_instance']}, as nvidia-smi -q names them")
    gpu = first["gpu"]
    parents = [item for item in inventory["gpu_instances"] if item["gpu"] == gpu]
    children = [item for item in inventory["compute_instances"] if item["gpu"] == gpu]
    devices = [item for item in inventory["devices"] if item["gpu"] == gpu]
    crowded = sorted({item["gpu_instance"] for item in children
                      if sum(other["gpu_instance"] == item["gpu_instance"] for other in children) > 1})
    if crowded:
        raise MigError(f"the GPU instance {crowded[0]} of GPU {gpu} holds two compute instances, and the inventory does "
                       "not say which UUID lies on which GPU instance: a worker of each role has a GPU instance of its "
                       "own, with the one compute instance that spans it")
    if len(parents) >= 2 and len(parents) == len(children) == len(devices) \
            and {item["gpu_instance"] for item in children} == {item["gpu_instance"] for item in parents}:
        return (f"GPU {gpu} holds {len(parents)} GPU instances with one compute instance each and {len(devices)} "
                "devices, as nvidia-smi mig -lgi and -lci list them: two devices are two GPU instances")
    tables = str((inventory.get("read") or {}).get("tables") or "")
    raise MigError("the inventory does not show that the two instances are compute instances of two GPU instances: "
                   "nvidia-smi -q named no GPU instance for them, and nvidia-smi mig -lgi and -lci list "
                   f"{len(parents)} GPU instance(s) and {len(children)} compute instance(s) for {len(devices)} device(s)"
                   + (f" ({tables})" if tables.startswith("not answered") else ""))


def bind(inventory, layout):
    """The binding of the two roles in an inventory, by the declared layout. Raises MigError before a worker starts.

    Refused: a state that is not MIG on, a pending change of state, a problem of the inventory,
    a UUID that two instances share, an instance on another GPU than the layout names, a profile
    that is not the declared one (with the roles reversed where each holds the profile of the
    other), two compute instances on one GPU instance, and an instance with less memory than
    its role needs.
    """
    check_layout(layout)
    if inventory.get("state") != "mig_on":
        raise MigError(f"the host is in the state {STATE_WORDS.get(inventory.get('state'), 'that was not read')}: a "
                       "worker is bound to a GPU instance where MIG is enabled")
    if inventory.get("problems"):
        raise MigError("the inventory is not whole: " + "; ".join(inventory["problems"][:3]))
    devices = inventory["devices"]
    seen = set()
    for device in devices:
        if not device.get("uuid") or device["uuid"] in seen:
            raise MigError(f"the inventory names the UUID {device.get('uuid')!r} for two instances: a worker is bound "
                           "by a UUID that names one instance")
        seen.add(device["uuid"])
    gpu = next((item for item in inventory["gpus"] if item["index"] == layout["gpu"]), None)
    if gpu is None:
        raise MigError(f"the layout names GPU {layout['gpu']}, and the inventory holds "
                       + (", ".join(f"GPU {item['index']}" for item in inventory["gpus"]) or "none"))
    found = {}
    for role in ROLES:
        wanted = layout["roles"][role]
        mine = [device for device in devices if device["gpu"] == layout["gpu"] and device["device"] == wanted["device"]]
        if not mine:
            elsewhere = [device for device in devices if device["device"] == wanted["device"]
                         and device["gpu"] != layout["gpu"]]
            if elsewhere:
                raise MigError(f"the instance of the {role}, device {wanted['device']}, lies on GPU "
                               f"{elsewhere[0]['gpu']} and the layout names GPU {layout['gpu']}: a wrong parent GPU. "
                               "Both instances are instances of the one GPU that the layout names")
            raise MigError(f"the layout binds the {role} to device {wanted['device']} of GPU {layout['gpu']}, and "
                           f"nvidia-smi -L lists there: "
                           + (", ".join(f"device {device['device']} {device['name']}" for device in devices
                                        if device["gpu"] == layout["gpu"]) or "no instance"))
        found[role] = mine[0]
    basis = isolation_basis(inventory, found["receiver"], found["sensor"])
    wrong = [role for role in ROLES if found[role]["name"] != layout["roles"][role]["profile"]]
    if wrong:
        reversed_ = all(found[role]["name"] == layout["roles"][_others(role)]["profile"] for role in ROLES)
        role = wrong[0]
        raise MigError((f"the roles are reversed: device {found['receiver']['device']} holds the profile of the sensor, "
                        f"{found['receiver']['name']}, and device {found['sensor']['device']} that of the receiver, "
                        f"{found['sensor']['name']}" if reversed_ else
                        f"the instance of the {role} is {found[role]['name']}, and the layout declares "
                        f"{layout['roles'][role]['profile']}") + ". The administrator creates the declared layout: "
                       + "; ".join(layout["create"]))
    made = {"schema": BINDING_SCHEMA, "variable": VARIABLE, "inventory_sha256": inventory["identity_sha256"],
            "gpu": {"index": gpu["index"], "uuid": gpu["uuid"], "name": gpu["name"]}, "isolation": basis}
    for role in ROLES:
        device, wanted = found[role], layout["roles"][role]
        memory = device["memory_mib"] if device["memory_mib"] is not None else device["nominal_memory_mib"]
        if memory is None or memory < wanted["min_memory_mib"]:
            raise MigError(f"the instance of the {role}, {device['name']} {device['uuid']}, has "
                           + ("no memory that the inventory could read" if memory is None else f"{memory} MiB")
                           + f", and the {role} needs {wanted['min_memory_mib']} MiB: too little memory")
        made[role] = {"uuid": device["uuid"], "gpu": device["gpu"], "device": device["device"], "profile": device["name"],
                      "gpu_instance": device["gpu_instance"], "compute_instance": device["compute_instance"],
                      "memory_mib": memory,
                      "memory_read_from": "nvidia-smi -q" if device["memory_mib"] is not None else "the name of the profile",
                      "multiprocessors": device["multiprocessors"]}
    return made


def check_binding(stated, inventory, layout):
    """A binding as a launch states it, {role: UUID}, against the inventory and the layout. Returns the binding.

    It is the check before a worker starts and the check of a record after it: a launch whose
    workers were given the UUIDs of each other ran with reversed roles and is refused.
    """
    if not isinstance(stated, dict) or set(stated) != set(ROLES):
        raise MigError("a launch states the UUID of the instance of the receiver and of the sensor")
    made = bind(inventory, layout)
    if stated["receiver"] == stated["sensor"]:
        raise MigError(f"the receiver and the sensor are bound to one UUID, {stated['receiver']}: a duplicate UUID. Each "
                       "worker has an instance of its own")
    if stated["receiver"] == made["sensor"]["uuid"] and stated["sensor"] == made["receiver"]["uuid"]:
        raise MigError(f"the roles are reversed: the receiver is bound to {stated['receiver']}, the instance of the "
                       f"sensor, and the sensor to {stated['sensor']}, the instance of the receiver")
    for role in ROLES:
        if stated[role] != made[role]["uuid"]:
            raise MigError(f"the {role} is bound to {stated[role]}, and its instance by the layout is "
                           f"{made[role]['uuid']}")
    return made


def binding_said(binding):
    return "; ".join(
        f"{role} {binding[role]['profile']} {binding[role]['uuid']}"
        + (f" (GPU instance {binding[role]['gpu_instance']}, compute instance {binding[role]['compute_instance']})"
           if binding[role]["gpu_instance"] is not None else "")
        + f", {binding[role]['memory_mib']} MiB" for role in ROLES)


# ---------------------------------------------------------------- the proof, from a worker's own device
def judge_probe(role, device, parent_uuid, other_uuids, report, processes=None, pid=None):
    """What a probe that ran in the environment of a role shows of its own device: a mig-binding-proof/v1 part.

    device is the part of a binding for the role. report is the sense-probe/v1 object that the
    probe printed, or None. processes are the rows of the process table of the driver that were
    read while a probe of that environment held its context, and pid is its process identifier.
    The binding is proven where the process saw exactly one device and one reading names its
    instance: the CUDA runtime gave the UUID of the instance, or the driver lists the process in
    its GPU instance and its compute instance. It is contradicted where a reading names another
    instance or the process saw another count of devices. A reading that names neither is said
    and decides nothing.
    """
    basis, against, notes = [], [], []
    seen = (report or {}).get("device") or {}
    if report is None:
        notes.append("the probe printed no report")
    else:
        count, named = seen.get("devices"), uuid_hex(seen.get("uuid"))
        if count != 1:
            against.append(f"the process saw {count!r} devices, and a process that is bound to one instance sees one")
        if named is None:
            notes.append(f"the CUDA runtime gave no UUID that can be read: {seen.get('uuid')!r}")
        elif named == uuid_hex(device["uuid"]):
            basis.append("the CUDA runtime gave the UUID of the instance for the one device of the process")
        elif named in {uuid_hex(other) for other in other_uuids}:
            against.append(f"the CUDA runtime gave the UUID {seen.get('uuid')} of another instance")
        elif parent_uuid is not None and named == uuid_hex(parent_uuid):
            notes.append("the CUDA runtime gave the UUID of the parent GPU for the device of the process, which names "
                         "no instance")
        else:
            notes.append(f"the CUDA runtime gave the UUID {seen.get('uuid')}, which the inventory does not hold")
    if processes is None or pid is None:
        notes.append("the process table of the driver was not read while a probe ran")
    else:
        mine = [row for row in processes if row.get("pid") == pid]
        if not mine:
            notes.append(f"the process table of the driver did not list the probe {pid}")
        elif device["gpu_instance"] is None:
            notes.append(f"the driver lists the probe {pid} in the GPU instance {mine[0].get('gpu_instance')}, and the "
                         "inventory named no GPU instance for the instance of the role")
        elif (mine[0].get("gpu_instance"), mine[0].get("compute_instance")) \
                == (device["gpu_instance"], device["compute_instance"]):
            basis.append(f"the driver lists the probe {pid} in the GPU instance {device['gpu_instance']} and the compute "
                         f"instance {device['compute_instance']}")
        elif mine[0].get("gpu_instance") is None:
            notes.append(f"the driver lists the probe {pid} without an instance")
        else:
            against.append(f"the driver lists the probe {pid} in the GPU instance {mine[0].get('gpu_instance')} and the "
                           f"compute instance {mine[0].get('compute_instance')}, and the instance of the {role} is "
                           f"{device['gpu_instance']} and {device['compute_instance']}")
    return {"role": role, "uuid": device["uuid"], "proven": bool(basis) and not against, "basis": basis,
            "contradictions": against, "notes": notes,
            "device_seen": {key: seen.get(key) for key in ("name", "uuid", "capability", "devices", "cuda_runtime",
                                                           "cuda_driver")} if seen else None,
            "pid": pid}


def proof_of(binding, parts):
    """The proof of a binding from the judgment of each role: proven only where both are, and never by one alone."""
    if [part["role"] for part in parts] != list(ROLES):
        raise MigError("a proof judges the receiver and the sensor, in that order")
    against = [f"{part['role']}: {text}" for part in parts for text in part["contradictions"]]
    if binding["receiver"]["uuid"] == binding["sensor"]["uuid"]:
        against.append("the two workers are bound to one UUID: their bindings are not disjoint")
    missing = [part["role"] for part in parts if not part["basis"]]
    proven = not against and not missing
    return {"schema": PROOF_SCHEMA, "inventory_sha256": binding["inventory_sha256"], "proven": proven,
            "reason": None if proven else "; ".join(against) if against else
            f"no reading names the instance of the {' and of the '.join(missing)}: "
            + "; ".join(f"{part['role']}: {'; '.join(part['notes']) or 'nothing was read'}" for part in parts
                        if not part["basis"]),
            "roles": {part["role"]: part for part in parts}}


def proof_said(proof):
    if not proof["proven"]:
        return f"the binding is not proven: {proof['reason']}"
    return "the binding is proven from a probe in the environment of each worker: " + "; ".join(
        f"{role}: {'; '.join(part['basis'])}" for role, part in proof["roles"].items())


# ---------------------------------------------------------------- cells and pairs
def planned_cell(cells, cell_profile, receiver, entry, placement):
    """The planned cell of the family for one entry on one receiver at one cell profile, or MigError."""
    found = [cell for cell in cells if cell["family"] == FAMILY and cell["cell_profile"] == cell_profile
             and cell["run"]["axes"].get("gpu_sharing") == entry and cell["run"]["axes"].get("placement") == placement
             and cell["run"]["axes"].get("split") == SPLITS[receiver] and cell["run"]["axes"].get("host") == HOST_AXIS]
    if len(found) != 1:
        raise MigError(f"the cell list holds {len(found)} cells of the family {FAMILY} at {cell_profile} with the entry "
                       f"{entry} on the split {SPLITS[receiver]} and the placement {placement}: the cells of a session "
                       "are those of exactly one planned cell each")
    return found[0]


def station_cell(planned, setting):
    """One cell of a session: the planned cell of its entry with the two factors of its overlap setting."""
    return {"id": f"{planned['id']}-{setting_name(setting)}", "family": FAMILY, "planned": planned["id"],
            "run": {"schema": planned["run"]["schema"], "axes": dict(planned["run"]["axes"])},
            "factors": {"window_phase": setting["window_phase"], "sensor_load": setting["sensor_load"]}}


def launch_view(cell):
    """A cell as the accepted driver finds it: under the launch mode of its entry, with its own identifier."""
    made = copy.deepcopy(cell)
    made["run"]["axes"]["gpu_sharing"] = LAUNCHED_AS[cell["run"]["axes"]["gpu_sharing"]]
    return made


def cells_of(cells, study, cell_profile, receiver, kind, entries=None):
    """Every cell that a kind of session launches at a cell profile on a receiver, over both states, in order."""
    made = []
    for entry in entries or ENTRIES:
        planned = planned_cell(cells, cell_profile, receiver, entry, study["placement"])
        for item in study["launch"][kind][entry]:
            made.append(station_cell(planned, check_setting(item, ("third", "first", "second"))))
    if len({cell["id"] for cell in made}) != len(made):
        raise MigError("two cells of a session name the same entry and the same overlap setting")
    return made


def partner_of(cell, cells, base, quick=False):
    """The cell that a cell of the station is compared with, or None.

    A cell of another entry than mps_default is compared with mps_default on the same station
    under its own overlap setting. A cell of mps_default under a load is compared with the cell
    of its phase with one submission per window. A cell of mps_default with one submission per
    window has no partner on the station: the pair of the placement is the planned cell on the
    Spark, and it is no control. A quick session launches one overlap setting, so its cell of
    mps_default under a load has no cell of its phase to be compared with, and has no partner.
    """
    entry = cell["run"]["axes"]["gpu_sharing"]
    phase, load = cell["factors"]["window_phase"], cell["factors"]["sensor_load"]
    if entry != base["gpu_sharing"]:
        wanted = (base["gpu_sharing"], phase, load)
    elif load != base["sensor_load"]:
        wanted = (entry, phase, base["sensor_load"])
    else:
        return None
    for other in cells:
        if other["run"]["axes"]["split"] == cell["run"]["axes"]["split"] \
                and other["run"]["axes"]["cell"] == cell["run"]["axes"]["cell"] \
                and (other["run"]["axes"]["gpu_sharing"], other["factors"]["window_phase"],
                     other["factors"]["sensor_load"]) == wanted:
            return other
    if quick and entry == base["gpu_sharing"]:
        return None
    raise MigError(f"the cell {cell['id']} has no cell to be compared with: the launch holds no cell of {wanted[0]} "
                   f"with the window phase {wanted[1]} and the load {wanted[2]}")


def check_pairs(cells, base, checker, quick=False):
    """Every pair of the cells of a kind of session through the pair checker of protocol W: [(cell, other, the key)].

    checker is workshop.check_pair. It refuses a pair that differs in no key, in two, or in a
    key that the family does not vary.
    """
    pairs = []
    for cell in cells:
        other = partner_of(cell, cells, base, quick)
        if other is not None:
            pairs.append((cell["id"], other["id"], checker(cell, other, list(VARY))))
    return pairs


# ---------------------------------------------------------------- the controls and the slowdown
def slowdown(alone, beside, boundary_alone, boundary_beside):
    """The slowdown of a receiver beside a sensor: its service time beside over its service time alone.

    alone and beside are distributions in microseconds with their sample counts. Both are
    stated at one boundary, which is named with the result. A service time of 4 ms alone and
    6 ms beside is a slowdown of 1.5. It is a ratio of two medians and of two 99th percentiles,
    recorded and never graded.
    """
    if boundary_alone != boundary_beside or not isinstance(boundary_alone, str) or not boundary_alone.strip():
        raise MigError("a slowdown is stated at one boundary: the service time alone and the service time beside the "
                       f"sensor are measured at {boundary_alone!r} and at {boundary_beside!r}")
    made = {"boundary": boundary_alone, "samples": {"alone": (alone or {}).get("samples"),
                                                    "concurrent": (beside or {}).get("samples")}}
    for name in ("median_us", "p99_us"):
        first, second = (alone or {}).get(name), (beside or {}).get(name)
        if not (alone or {}).get("samples") or not (beside or {}).get("samples") or first is None or second is None:
            raise MigError("a slowdown needs a service time alone and a service time beside the sensor, each with its "
                           "samples")
        if first <= 0:
            raise MigError(f"the service time alone is {first} us: a slowdown divides by a time that is positive")
        made[name.replace("_us", "")] = {"alone_us": first, "concurrent_us": second, "ratio": round(second / first, 4)}
    return made


def instance_of(binding, role="receiver"):
    """What a control says of the instance its receiver ran on: the profile and the memory, or the full device."""
    if binding is None:
        return {"kind": "full_device", "profile": None, "memory_mib": None}
    return {"kind": "gpu_instance", "profile": binding[role]["profile"], "memory_mib": binding[role]["memory_mib"]}


def check_control(row, control):
    """The DSP-only control of a cell. Raises MigError where it is no control of that cell.

    row and control each name: host, placement, state, receiver, cell, session, attempt,
    boundary and instance. A control is the receiver of the cell, alone, in the session of the
    cell: on its host, in its state, at its cell and on an instance of the size of its receiver.
    """
    names = f"the control {control.get('id')} of the cell {row.get('id')}"
    if control.get("host") != row.get("host") or control.get("placement") != row.get("placement"):
        raise MigError(f"{names} is a measurement of {control.get('host')} ({control.get('placement')}), and the cell "
                       f"ran on {row.get('host')} ({row.get('placement')}): isolation is read on the station against "
                       "the same station, and never against another machine")
    if control.get("state") != row.get("state"):
        raise MigError(f"{names} ran in the state {STATE_WORDS.get(control.get('state'), control.get('state'))}, and "
                       f"the cell in {STATE_WORDS.get(row.get('state'), row.get('state'))}: nothing is compared across "
                       "a change of state")
    if control.get("receiver") != row.get("receiver") or control.get("cell") != row.get("cell"):
        raise MigError(f"{names} is the receiver {control.get('receiver')} at {control.get('cell')}, and the cell "
                       f"{row.get('receiver')} at {row.get('cell')}: a receiver is read against its own control")
    if (control.get("session"), control.get("attempt")) != (row.get("session"), row.get("attempt")):
        raise MigError(f"{names} is of the session {control.get('session')} {control.get('attempt')}, and the cell of "
                       f"{row.get('session')} {row.get('attempt')}: each session has its own DSP-only control")
    if control.get("instance") != row.get("instance"):
        mine, theirs = row.get("instance") or {}, control.get("instance") or {}
        raise MigError(f"{names} is an isolated run on {theirs.get('profile') or 'the full device'} with "
                       f"{theirs.get('memory_mib')} MiB, and the receiver of the cell ran on "
                       f"{mine.get('profile') or 'the full device'} with {mine.get('memory_mib')} MiB: an isolated run "
                       "on an instance of another size is no control")
    if control.get("boundary") != row.get("boundary"):
        raise MigError(f"{names} is stated at another boundary than the cell")
    return control


def check_isolation_pair(row, other, cell, other_cell, checker):
    """A cell against MPS on the same station, or against its phase without a load. Returns the key they differ in.

    Refused: a row of another host, a row of another receiver (a cell of the Framework's
    pipeline against a cell of DeepSig-OCUDU among them), a row at another cell profile, and
    whatever the pair checker of protocol W refuses.
    """
    names = f"the cells {row.get('id')} and {other.get('id')}"
    if row.get("host") != other.get("host") or row.get("placement") != other.get("placement"):
        raise MigError(f"{names} ran on {row.get('host')} and on {other.get('host')}: isolation is read on the station "
                       "against MPS on the same station, and never against the Spark")
    if row.get("receiver") != other.get("receiver") \
            or cell["run"]["axes"].get("host") != other_cell["run"]["axes"].get("host"):
        raise MigError(f"{names} name two receivers, {row.get('receiver')} on {cell['run']['axes'].get('host')} and "
                       f"{other.get('receiver')} on {other_cell['run']['axes'].get('host')}: a receiver is read against "
                       "its own control, and no service time of one is ranked against the other")
    if row.get("cell") != other.get("cell"):
        raise MigError(f"{names} are at {row.get('cell')} and at {other.get('cell')}: a pair is at one cell")
    return checker(cell, other_cell, list(VARY))


# ---------------------------------------------------------------- the rows of a part
def _service(source, receiver, arm):
    radio = (source.get("radio") or {}).get(arm) or {}
    return radio.get("service")


def _sensor_times(source, receiver):
    sensor = source.get("sensor") or {}
    if receiver == "staged_harness":
        return {"beside_receiver": ((sensor.get("beside_receiver") or {}).get("times") or {}),
                "alone": ((sensor.get("alone") or {}).get("times") or {})}
    return {"beside_receiver": sensor.get("times") or {}, "alone": None}


def station_row(source, cell, part):
    """One row of station_matrix.json from the row that an accepted driver wrote for a cell.

    part names what the row ran in: host, placement, state, receiver, cell, session, attempt,
    boundary, control_arm, binding (None on the full device), engine, window_acquisition_ms.
    The row keeps the entry of the family, the launch mode it ran as, the binding of each
    worker, the service time of every arm with a receiver, the slowdown against its own
    DSP-only control, the sensor beside it and the measured overlap. A blocked or failed row
    keeps its reason and no time.
    """
    entry = cell["run"]["axes"]["gpu_sharing"]
    receiver, binding = part["receiver"], part.get("binding")
    made = {"id": cell["id"], "planned": cell.get("planned"), "family": FAMILY, "host": part["host"],
            "placement": part["placement"], "state": part["state"], "receiver": receiver, "cell": part["cell"],
            "gpu_sharing": entry, "launched_as": LAUNCHED_AS[entry],
            "window_phase": cell["factors"]["window_phase"], "sensor_load": cell["factors"]["sensor_load"],
            "status": source.get("status"), "reason": source.get("reason"),
            "session": part["session"], "attempt": part["attempt"], "boundary": part["boundary"],
            "instance": instance_of(binding), "sensor_instance": instance_of(binding, "sensor"),
            "binding": None if binding is None else {role: {key: binding[role][key] for key in (
                "uuid", "profile", "gpu_instance", "compute_instance", "memory_mib", "multiprocessors")} for role in ROLES},
            "window_acquisition_ms": part["window_acquisition_ms"], "engine": part.get("engine"),
            "labels": ["load_only"] if receiver == "du_gnb" else ["window", "load_only"],
            "launches": source.get("launches"), "source_row": source.get("id")}
    if made["status"] not in ROW_STATES:
        raise MigError(f"the row of {cell['id']} has the status {made['status']!r}: " + ", ".join(ROW_STATES))
    if made["status"] != "executed":
        made.update(control=None, service=None, slowdown=None, sensor=None, overlap=None, contention_cell=None,
                    environment=None, sensor_client=None)
        return made
    arms = [arm for arm in ("tap_off", "capture_only", "concurrent") if _service(source, receiver, arm) is not None]
    service = {arm: _service(source, receiver, arm) for arm in arms}
    alone = service.get(part["control_arm"])
    read = source.get("setting_read_back") or {}
    made.update(
        control={"id": f"{cell['id']}:{part['control_arm']}", "arm": part["control_arm"], "host": part["host"],
                 "placement": part["placement"], "state": part["state"], "receiver": receiver, "cell": part["cell"],
                 "session": part["session"], "attempt": part["attempt"], "boundary": part["boundary"],
                 "instance": instance_of(binding), "service": alone,
                 "launch": (source.get("launches") or {}).get(part["control_arm"])},
        service=service, sensor=_sensor_times(source, receiver), overlap=source.get("overlap"),
        contention_cell=source.get("contention_cell"),
        environment={"sensor": read.get("sensor_environment"), "receiver": read.get("receiver_environment"),
                     "steps": [{key: step.get(key) for key in ("step", "value", "expect", "ok")}
                               for step in read.get("steps") or [] if step.get("expect") is not None]},
        sensor_client=source.get("sensor_client"), sensor_device=sensor_device(source, binding),
        sharing_label=source.get("sharing_label"),
        real_time={arm: ((source.get("radio") or {}).get(arm) or {}).get("real_time") for arm in arms}
        if receiver == "du_gnb" else None,
        decodes=source.get("decodes_against_tap_off"))
    check_control(made, made["control"])
    made["slowdown"] = slowdown(alone, service.get("concurrent"), part["boundary"], part["boundary"])
    return made


def sensor_device(source, binding):
    """What the sensor of a cell reported of its own device, beside what the inventory holds of its instance.

    The sensor asks the CUDA runtime for the multiprocessors of the device its context is on and
    records the device it was told to use. Both are recorded with the cell. Whether the count is
    the one of its instance is said where both were read, and decides nothing: the binding is
    proven before a launch.
    """
    client = source.get("sensor_client") or {}
    seen = client.get("multiprocessors")
    held = None if binding is None else binding["sensor"]["multiprocessors"]
    return {"multiprocessors_seen": seen, "multiprocessors_of_its_instance": held,
            "agree": None if seen is None or held is None else seen == held,
            "told": (client.get("environment") or {}).get(VARIABLE)}


def stated_binding(row):
    """The UUIDs that the launches of an executed row of the state MIG on were given, as the row kept them, or None."""
    environment = row.get("environment") or {}
    sensor = (environment.get("sensor") or {}).get(VARIABLE)
    receiver = next((step.get("value") for step in environment.get("steps") or []
                     if step.get("step") == "receiver_environment"), None)
    if sensor is None and receiver is None:
        return None
    return {"receiver": receiver, "sensor": sensor}


# ---------------------------------------------------------------- the records of the gate
def framework_rows(study, cells, host):
    """The cells of the Framework's pipeline as rows: blocked, each with the reason that the station gave."""
    framework, made = study["framework"], []
    for name in framework["cells"]:
        cell = next((item for item in cells if item["id"] == name), None)
        if cell is None or cell["family"] != FAMILY or cell["run"]["axes"].get("host") != FRAMEWORK_AXIS \
                or cell["status"] != "blocked":
            raise MigError(f"the study names the cell {name} of the Framework's pipeline, and the cell list holds no "
                           f"blocked cell of the family {FAMILY} on {FRAMEWORK_AXIS} under that name")
        made.append({"id": name, "planned": name, "family": FAMILY, "host": host, "placement": study["placement"],
                     "state": "mig_on" if cell["run"]["axes"]["gpu_sharing"] == "mig" else "mig_off",
                     "receiver": "framework_pusch_pipeline", "cell": cell["cell_profile"],
                     "gpu_sharing": cell["run"]["axes"]["gpu_sharing"], "status": "blocked",
                     "reason": framework["reason"], "message": framework["message"], "versions": framework["versions"],
                     "page": framework["page"], "launched": False,
                     "window_acquisition_ms": study["window_acquisition_ms"]})
    listed = [cell["id"] for cell in cells if cell["family"] == FAMILY
              and cell["run"]["axes"].get("host") == FRAMEWORK_AXIS]
    if sorted(listed) != sorted(framework["cells"]):
        raise MigError(f"the cell list holds the cells {', '.join(sorted(listed))} of the Framework's pipeline in the "
                       f"family {FAMILY}, and the study names {', '.join(sorted(framework['cells']))}")
    return made


def matrix_of(study, rows, cells, checker, host, sessions, framework, quick=False):
    """station_matrix.json: the rows of both states with their controls, their pairs and the blocked cells.

    rows are the station rows of the newest attempt of every part of the sessions, cells the
    cells of the session kind over both states, and checker the pair checker of protocol W. A
    pair is formed where both of its rows were executed, and is listed with what is missing
    where one was not.
    """
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise MigError("a cell has two rows: the matrix takes the newest attempt of each part")
    known_cells = {cell["id"]: cell for cell in cells}
    unknown = sorted(set(by_id) - set(known_cells))
    if unknown:
        raise MigError(f"the row {unknown[0]} is the row of no cell of this kind of session")
    pairs, problems = [], []
    for cell in cells:
        other = partner_of(cell, cells, study["base"], quick)
        if other is None:
            continue
        row, partner = by_id.get(cell["id"]), by_id.get(other["id"])
        made = {"cell": cell["id"], "against": other["id"], "varies": None, "formed": False, "reason": None}
        if row is None or partner is None:
            made["reason"] = f"no session holds a row of {(cell if row is None else other)['id']}"
        else:
            try:
                made["varies"] = check_isolation_pair(row, partner, cell, known_cells[other["id"]], checker)
            except MigError as error:
                problems.append(str(error))
                made["reason"] = str(error)
            else:
                if row["status"] == "executed" and partner["status"] == "executed":
                    made.update(formed=True, slowdown={"cell": row["slowdown"], "against": partner["slowdown"]},
                                contention={"cell": row["contention_cell"], "against": partner["contention_cell"]})
                else:
                    blocked = row if row["status"] != "executed" else partner
                    made["reason"] = f"{blocked['id']} is {blocked['status']}: {str(blocked['reason'])[:300]}"
        pairs.append(made)
    executed = [row for row in rows if row["status"] == "executed"]
    blocked = [row for row in rows if row["status"] == "blocked"]
    return {
        "schema": MATRIX_SCHEMA, "index": INDEX, "selector": SELECTOR, "family": FAMILY, "host": host,
        "placement": rows[0]["placement"] if rows else study["placement"], "graded": False,
        "what": "what the placement of the receiver and of the sensor on the station does to each of them: the full "
                "device under MPS, the full device outside every daemon, and two GPU instances, on the staged harness "
                "and on the gNB of record. Every time is a distribution with its sample count. Nothing is graded, and "
                "no detection is stated",
        "rules": study["rules"], "bridge": study["bridge"], "window_acquisition_ms": study["window_acquisition_ms"],
        "window_acquisition_note": "the acquisition time of the window that the engine of every cell reads, one TDD "
                                   "period: it stands beside the deadline of a cell. The rows of F13 and F14 have no "
                                   "native unit, and nothing of them is timed here",
        "sessions": sessions,
        "receivers": {name: {"split": item["split"], "boundary": item["boundary"], "control_arm": item["control_arm"]}
                      for name, item in study["receivers"].items()},
        "cells": rows, "pairs": pairs, "pair_problems": problems,
        "blocked_cells": [{"id": row["id"], "reason": row["reason"]} for row in blocked]
        + [{"id": row["id"], "reason": row["reason"]} for row in framework],
        "framework_cells": framework,
        "counts": {"cells": len(rows), "executed": len(executed), "blocked": len(blocked),
                   "failed": sum(row["status"] == "failed" for row in rows),
                   "pairs": len(pairs), "pairs_formed": sum(pair["formed"] for pair in pairs),
                   "contention_cells": [row["id"] for row in executed if row["contention_cell"]],
                   "framework_blocked": len(framework)}}


def check_matrix(matrix):
    """A station-matrix/v1 record as the gate wrote it: every row with its control, every pair on one host."""
    if not isinstance(matrix, dict) or matrix.get("schema") != MATRIX_SCHEMA or matrix.get("graded") is not False:
        raise MigError(f"the matrix is a {MATRIX_SCHEMA} object that grades nothing")
    for row in matrix["cells"]:
        if row["host"] != matrix["host"]:
            raise MigError(f"the row {row['id']} is of {row['host']}, and the matrix of {matrix['host']}")
        if row["status"] == "executed":
            check_control(row, row["control"])
            if row["window_acquisition_ms"] != matrix["window_acquisition_ms"]:
                raise MigError(f"the row {row['id']} states another acquisition time than the matrix")
        elif not row.get("reason"):
            raise MigError(f"the row {row['id']} is {row['status']} and gives no reason")
    for row in matrix["framework_cells"]:
        if row["status"] != "blocked" or row.get("launched") is not False or not row.get("message"):
            raise MigError(f"the cell {row['id']} of the Framework's pipeline is a blocked cell with the message of the "
                           "station, and none was launched")
    return matrix
