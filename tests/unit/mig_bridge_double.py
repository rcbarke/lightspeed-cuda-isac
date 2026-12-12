#!/usr/bin/env python3
"""Doubles of the station for the unit modules of workshop step I-13 (selector mig_bridge). No test of its own.

    python tests/unit/mig_bridge_double.py write     write tests/unit/mig_bridge_inventories.json again

What the unit modules cannot have: a GPU, the driver, nvidia-smi, a built probe and a receiver.
This module stands in for them, and each stand-in says here what it is and what it is not.

  the saved inventories   what nvidia-smi prints for a layout, in the forms that the MIG User Guide
                          of NVIDIA shows for nvidia-smi -L, nvidia-smi mig -lgi and -lci and for
                          the process table, and in the form of nvidia-smi -q as the tools of this
                          tree read it. The names are those of the station. No line of them was
                          printed by the station.
  the answers of the      mig_bridge_station.json: what nvidia-smi of the driver 595.58.03 printed
  station                 on the station on 2026-12-12 with MIG enabled, as scripts/run_m3.py
                          received it, with the identifiers of the board replaced. Its listing
                          nvidia-smi -q has another form than the saved inventories, its two
                          tables are answered to the administrator alone, and its answer without
                          an option holds a box of the devices above the box of the processes.
                          Both forms are read, and the saved inventories keep the first.
  Machine                 nvidia-smi and the probe. It answers the questions of an inventory from
                          a saved one, prints for a probe what the CUDA runtime would say of the
                          device that its environment names, and lists a probe that holds its
                          context in the process table. Its switches take a reading away or make
                          it name another instance, as a release or a fault would.
  Site                    the host object of the tool: a node name, a commit, the lock of rule G5.
  runner                  a receiver that starts no process. It opens every cell on the daemon of
                          the station, hands every arm to scripts/run_sharing.py with a launcher
                          that asks the accepted launchers what environment each process would be
                          given, keeps the record of every launch where the gate reads it, and
                          writes the row of a cell in the form of the accepted drivers with times
                          that are stated and not measured.
"""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import gpu_sharing as gs  # noqa: E402
from ocudu_cuda_isac.episodes import mig_bridge as mb  # noqa: E402
import run_du  # noqa: E402
import run_m1  # noqa: E402
import run_m3 as tool  # noqa: E402
import run_sharing  # noqa: E402

SAVED = Path(__file__).with_name("mig_bridge_inventories.json")
STATION_ANSWERS = Path(__file__).with_name("mig_bridge_station.json")
GPU = "GPU-5b1e2c64-7f3a-4d0e-9a11-0c2d3e4f5a6b"
OTHER_GPU = "GPU-8c7d6e5f-4a3b-4c2d-8e1f-0a9b8c7d6e5f"
RECEIVER = "MIG-41ccc4b6-f1a1-5c2c-9e5e-6a3e1b5b0c1e"
SENSOR = "MIG-9d2f7a10-3b4c-5d6e-8f90-a1b2c3d4e5f6"
NAME = "NVIDIA GB300"
BOUNDARY = "the service time of a double, stated and not measured"


def device(index, uuid, name="3g.126gb", gpu=0, gi=None, ci=0, sm=60, memory=124416, start=None, profile=9):
    """One GPU instance with its compute instance, as the texts below print it."""
    slices = (mb.profile_of(name) or {"gpu_slices": 1})["gpu_slices"]
    return {"gpu": gpu, "device": index, "uuid": uuid, "name": name, "gi": index + 1 if gi is None else gi, "ci": ci,
            "sm": sm, "memory": memory, "start": 4 * index if start is None else start, "size": slices,
            "profile": profile}


TWO = [device(0, RECEIVER), device(1, SENSOR)]


# ---------------------------------------------------------------- what nvidia-smi prints
def listing(devices, gpus=((0, NAME, GPU),)):
    """nvidia-smi -L. Form: MIG User Guide, 'GPU 0: ... (UUID: GPU-...)' and '  MIG 3g.20gb Device 0: (UUID: MIG-...)'."""
    lines = []
    for index, name, uuid in gpus:
        lines.append(f"GPU {index}: {name} (UUID: {uuid})")
        lines += [f"  MIG {item['name']}    Device  {item['device']}: (UUID: {item['uuid']})"
                  for item in devices if item["gpu"] == index]
    return "\n".join(lines) + "\n"


def query(devices, mode=("Enabled", "Enabled"), gpus=((0, NAME, GPU),), processes=(), form="before"):
    """nvidia-smi -q, as far as the tools of this tree read it: a tree of 'key : value' lines by indentation."""
    lines = ["", "==============NVSMI LOG==============", "", "Timestamp                                 : Sat Dec 12 "
             "20:00:00 2026", "Driver Version                            : 595.58.03",
             "CUDA Version                              : 13.2", "", f"Attached GPUs                             : {len(gpus)}"]
    for index, name, uuid in gpus:
        lines += [f"GPU 0000000{index}:01:00.0", f"    Product Name                          : {name}",
                  f"    GPU UUID                              : {uuid}", "    MIG Mode",
                  f"        Current                           : {mode[0]}", f"        Pending                           : {mode[1]}"]
        mine = [item for item in devices if item["gpu"] == index]
        if mine:
            lines.append("    MIG devices")
        for item in mine:
            lines += ["        MIG device", f"            Index                         : {item['device']}",
                      f"            GPU Instance ID               : {item['gi']}",
                      f"            Compute Instance ID           : {item['ci']}", "            Device Attributes",
                      "                Shared", f"                    Multiprocessor count  : {item['sm']}",
                      "                    Copy Engine count     : 3", "            ECC Error Count",
                      "                Volatile Count", "                    SRAM Uncorrectable    : 0",
                      "            FB Memory Usage", f"                Total                     : {item['memory']} MiB",
                      "                Used                      : 13 MiB", "            BAR1 Memory Usage",
                      "                Total                     : 131072 MiB"]
        lines.append("    Accounting Mode                       : Disabled")
        listed = [item for item in processes if item.get("gpu", 0) == index]
        if not listed:
            lines.append("    Processes                             : None")
            continue
        lines.append("    Processes")
        for item in listed:
            where = [f"        GPU instance ID                   : {'N/A' if item['gi'] is None else item['gi']}",
                     f"        Compute instance ID               : {'N/A' if item['ci'] is None else item['ci']}"]
            what = [f"        Process ID                        : {item['pid']}",
                    "            Type                          : C",
                    f"            Name                          : {item.get('name', 'sense_probe')}",
                    "            Used GPU Memory               : 302 MiB"]
            lines += where + what if form == "before" else what + where
    return "\n".join(lines) + "\n"


def gi_table(devices):
    """nvidia-smi mig -lgi. Form: MIG User Guide, '|   0  MIG 3g.20gb       9        1          4:4     |'."""
    seen, lines = set(), ["+-------------------------------------------------------+",
                          "| GPU instances:                                        |",
                          "| GPU   Name             Profile  Instance   Placement  |",
                          "|                          ID       ID       Start:Size |",
                          "|=======================================================|"]
    for item in devices:
        if (item["gpu"], item["gi"]) in seen:
            continue
        seen.add((item["gpu"], item["gi"]))
        name = item["name"].split(".", 1)[1] if item["name"][:2] in ("1c", "2c", "3c") else item["name"]
        lines += [f"|   {item['gpu']}  MIG {name:<13s}  {item['profile']:>3d}       {item['gi']:>2d}          "
                  f"{item['start']}:{item['size']}     |", "+-------------------------------------------------------+"]
    return "\n".join(lines) + "\n"


def ci_table(devices):
    """nvidia-smi mig -lci. Form: MIG User Guide, '|   0      1       MIG 1c.3g.20gb       0         0     |'."""
    lines = ["+--------------------------------------------------------------------+",
             "| Compute instances:                                                 |",
             "| GPU     GPU       Name             Profile   Instance   Placement  |",
             "|       Instance                       ID        ID       Start:Size |",
             "|         ID                                                         |",
             "|====================================================================|"]
    for item in devices:
        lines += [f"|   {item['gpu']}     {item['gi']:>2d}       MIG {item['name']:<14s}   2        {item['ci']:>2d}          "
                  f"0:{item['size']}     |", "+--------------------------------------------------------------------+"]
    return "\n".join(lines) + "\n"


def process_table(rows, devices=()):
    """nvidia-smi without an option, behind the box of the GPUs: the box of the devices and the box of the processes.

    The two boxes, their header lines and the row of a device are those that the driver 595.58.03
    printed on the station. The station listed no process then: the row of a process stands
    under the columns of its header, as the MIG User Guide shows one.
    """
    edge = "+-----------------------------------------------------------------------------------------+"
    lines = []
    if devices:
        inner = "+------------------+----------------------------------+-----------+-----------------------+"
        lines += [edge, "| MIG devices:                                                                            |", inner,
                  "| GPU  GI  CI  MIG |              Shared Memory-Usage |        Vol|        Shared         |",
                  "|      ID  ID  Dev |                Shared BAR1-Usage | SM     Unc| CE ENC  DEC  OFA  JPG |",
                  "|                  |                                  |        ECC|                       |",
                  "|==================+==================================+===========+=======================|"]
        for item in devices:
            usage = f"46MiB / {item['memory']}MiB"
            lines += [f"|  {item['gpu']}  {item['gi']:>3}  {item['ci']:>2}  {item['device']:>2}  | {usage:>30s}   "
                      f"| {item['sm']:>2}      0 |  6   0    3    0    3 |",
                      "|                  |               0MiB / 134143MiB   |           |                       |", inner]
        lines.append("")
    lines += [edge, "| Processes:                                                                              |",
              "|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |",
              "|        ID   ID                                                               Usage      |",
              "|=========================================================================================|"]
    if not rows:
        lines.append("|  No running processes found                                                             |")
    for item in rows:
        gi, ci = ("N/A" if item[name] is None else item[name] for name in ("gi", "ci"))
        row = f"|    {item.get('gpu', 0)}  {gi:>3}  {ci:>3}  {item['pid']:>15}      C   {item.get('name', './sense_probe')}"
        lines.append(row.ljust(len(edge) - 11) + "   302MiB |")
    return "\n".join(lines + [edge]) + "\n"


def answers(devices=(), mode=("Enabled", "Enabled"), gpus=((0, NAME, GPU),), memory="256703", with_query=True,
            with_tables=True):
    """What nvidia-smi answers to the questions of an inventory, by the name of each question."""
    devices = list(devices)
    made = {"gpus": "".join(f"{index}, {uuid}, {name}, {memory}\n" for index, name, uuid in gpus),
            "modes": "".join(f"{index}, {mode[0]}, {mode[1]}\n" for index, _, _ in gpus),
            "listing": listing(devices, gpus)}
    if with_query:
        made["query"] = query(devices, mode, gpus)
    if with_tables:
        made["gpu_instances"], made["compute_instances"] = gi_table(devices), ci_table(devices)
    return {name: {"status": 0, "text": text} for name, text in made.items()}


def saved_inventories():
    """The saved inventories of the unit vectors: each with the layout it is read against and what is expected."""
    asymmetric = {"receiver": "4g.126gb", "sensor": "3g.126gb"}
    two_gpus = ((0, NAME, GPU), (1, NAME, OTHER_GPU))
    return {
        "two_instances": {
            "what": "two GPU instances of the declared profile on the one GPU, each with the compute instance that "
                    "spans it",
            "layout": None, "expect": "bound", "answers": answers(TWO)},
        "two_instances_without_the_listing_of_instances": {
            "what": "the same layout where nvidia-smi -q is not asked: the two tables of nvidia-smi mig show one compute "
                    "instance on each of two GPU instances",
            "layout": None, "expect": "bound", "answers": answers(TWO, with_query=False)},
        "two_compute_instances_on_one_gpu_instance": {
            "what": "one GPU instance that was cut into two compute instances: both UUIDs share its memory",
            "layout": None, "expect": "two compute instances on one GPU instance",
            "answers": answers([device(0, RECEIVER, "1c.3g.126gb", gi=1, ci=0, sm=20),
                                device(1, SENSOR, "2c.3g.126gb", gi=1, ci=1, sm=40)])},
        "two_compute_instances_on_one_gpu_instance_in_the_tables": {
            "what": "the same where nvidia-smi -q is not asked: the table of compute instances shows two on one GPU "
                    "instance",
            "layout": None, "expect": "holds two compute instances",
            "answers": answers([device(0, RECEIVER, "1c.3g.126gb", gi=1, ci=0, sm=20),
                                device(1, SENSOR, "2c.3g.126gb", gi=1, ci=1, sm=40)], with_query=False)},
        "reversed_roles": {
            "what": "the layout with four slices for the receiver and three for the sensor, created the other way round",
            "layout": asymmetric, "expect": "the roles are reversed",
            "answers": answers([device(0, RECEIVER, "3g.126gb", profile=9), device(1, SENSOR, "4g.126gb", profile=5)])},
        "wrong_parent_gpu": {
            "what": "a host of two GPUs where the instance of the sensor was created on the other one",
            "layout": None, "expect": "a wrong parent GPU",
            "answers": answers([device(0, RECEIVER), device(0, "MIG-0a1b2c3d-4e5f-5a6b-8c7d-9e0f1a2b3c4d", gpu=1),
                                device(1, SENSOR, gpu=1)], gpus=two_gpus)},
        "duplicate_uuid": {
            "what": "a listing that names one UUID for both instances",
            "layout": None, "expect": "for two instances",
            "answers": answers([device(0, RECEIVER), device(1, RECEIVER)])},
        "too_little_memory": {
            "what": "two instances of the smallest kind, as the guide shows them for another GPU: 1g.10gb with 9856 MiB",
            "layout": {"receiver": "1g.10gb", "sensor": "1g.10gb"}, "expect": "too little memory",
            "answers": answers([device(0, RECEIVER, "1g.10gb", sm=14, memory=9856, profile=19),
                                device(1, SENSOR, "1g.10gb", sm=14, memory=9856, profile=19)])},
        "another_profile": {
            "what": "two instances of another profile than the declared one",
            "layout": None, "expect": "the layout declares 3g.126gb",
            "answers": answers([device(0, RECEIVER, "2g.63gb", sm=40, memory=62208, profile=14),
                                device(1, SENSOR, "2g.63gb", sm=40, memory=62208, profile=14)])},
        "mig_off": {
            "what": "the station as the preflight of 2026-12-12 read it: MIG capable and disabled, no instance",
            "layout": None, "expect": "MIG off", "answers": answers([], ("Disabled", "Disabled"), with_query=False,
                                                                    with_tables=False)},
        "not_capable": {
            "what": "the reference host: the driver reports no MIG mode and no memory of the device",
            "layout": None, "expect": "no MIG capability",
            "answers": answers([], ("[N/A]", "[N/A]"), gpus=((0, "NVIDIA GB10", GPU),), memory="[N/A]", with_query=False,
                               with_tables=False)},
        "pending_change": {
            "what": "MIG was enabled and the GPU was not reset: the mode is pending",
            "layout": None, "expect": "a change of state is pending",
            "answers": answers([], ("Disabled", "Enabled"), with_query=False, with_tables=False)},
        "enabled_without_an_instance": {
            "what": "MIG is enabled and no instance was created",
            "layout": None, "expect": "lists no instance", "answers": answers([])},
    }


def load_saved():
    return json.loads(SAVED.read_text(encoding="ascii"))


def layout_of(study, profiles=None, floor=None):
    """The layout of the study, or the same with other profiles: the alternative of the card of S8.1 among them."""
    layout = json.loads(json.dumps(study["layout"]))
    for role, name in (profiles or {}).items():
        layout["roles"][role]["profile"] = name
    for role in layout["roles"]:
        if floor is not None:
            layout["roles"][role]["min_memory_mib"] = floor
    return layout


# ---------------------------------------------------------------- the records of a test, which are its own
STATION, SPARK = "unit-station", "unit-spark"
AXES = {"source": "pusch_dmrs", "cell": None, "ue": "replayed_cfr", "stage": "o3_executed",
        "clutter": "background_magnitude", "detector": "frozen_threshold", "angle": "none", "model": "cusense_cnn",
        "heads": ["presence", "location_grid"], "training_domain": "receiver_executed", "memory_path": "pinned_host_ring",
        "gpu_sharing": None, "placement": None, "split": None, "host": "deepsig_ocudu", "runtime": "native",
        "chain": "project"}
CELLS = {"20": "demo_20mhz", "100": "ota_100mhz"}
FRAMEWORK_CELLS = tuple(f"f11-100-station-framework-{mb.SHORT[entry]}" for entry in mb.ENTRIES)


def planned(name, cell, split, entry, placement="gb300_instances", host="deepsig_ocudu", status="planned"):
    """One planned cell of family F11, as far as the step reads a cell."""
    return {"schema": "ws-cell/v1", "id": name, "family": mb.FAMILY, "claim": "C2",
            "run": {"schema": "isac-run/v1", "axes": dict(AXES, cell=cell, split=split, gpu_sharing=entry,
                                                          placement=placement, host=host)},
            "cell_profile": cell, "status": status,
            "reason": None if status == "planned" else "the pin builds no engine on this GPU"}


def own_cells():
    """The cells of family F11 that a unit case reads: its own list, and never the draft of the repository (rule 43)."""
    made = []
    for short, cell in CELLS.items():
        for split, part in (("staged_harness", ""), ("monolithic", "monolithic-")):
            made += [planned(f"f11-{short}-station-{part}{mb.SHORT[entry]}", cell, split, entry) for entry in mb.ENTRIES]
    made += [planned(name, "ota_100mhz", "staged_harness", entry, host="aerial_framework", status="blocked")
             for name, entry in zip(FRAMEWORK_CELLS, mb.ENTRIES)]
    return made


def own_study():
    """The study of a unit case: the form of the record of the tree, with a layout and launches that the case owns."""
    study = json.loads((ROOT / mb.STUDY_FILE).read_text(encoding="ascii"))
    study["layout"].update(gpu=0, roles={"receiver": {"device": 0, "profile": "3g.126gb", "min_memory_mib": 16384},
                                         "sensor": {"device": 1, "profile": "3g.126gb", "min_memory_mib": 16384}})
    study["launch"] = {"session": {"mps_default": [["third", 1], ["first", 1], ["first", 4]],
                                   "time_slicing": [["third", 1], ["first", 4]],
                                   "mig": [["third", 1], ["first", 1], ["first", 4]]},
                       "quick": {"mps_default": [["first", 4]], "time_slicing": [["first", 4]], "mig": [["first", 4]]}}
    study["framework"]["cells"] = list(FRAMEWORK_CELLS)
    return mb.check_study(study)


def own_profile(host=STATION):
    """The profile of a host of a unit case: a station, or a reference host that states the frozen configurations."""
    station = host == STATION
    return {"schema": "host-profile/v1", "host": host, "role": "station" if station else "reference",
            "protocol_host": "station" if station else "spark", "model": "GB300 station" if station else "DGX Spark",
            "cpus": {"online": 72 if station else 20, "phy": "5-9,15-19", "sensor": "4", "observer": "3",
                     "tools": "0-2,10-14"},
            "gpu": {"name": NAME if station else "NVIDIA GB10", "compute_capability": "10.3" if station else "12.1",
                    "cuda_architecture": 103 if station else 121},
            "receiver": {"machine": "local" if station else "spark", "mcpu": "neoverse-v2" if station else None,
                         "build": "build/ocudu-local" if station else "build/ocudu-spark",
                         "patched_build": "build/ocudu-spark-o3"},
            "mps": {"pipe_dir": "build/mps/pipe", "log_dir": "build/mps/log"}, "recorded": "2026-12-12",
            "basis": "a host of a unit case"}


def own_protocol():
    return {"protocol": "W", "version": 1, "status": "draft",
            "hosts": {"spark": {"model": "DGX Spark", "placement": "one_spark", "role": "the reference host"},
                      "station": {"model": "GB300 station", "placement": "gb300_instances", "role": "family F11"}},
            "families": [{"id": mb.FAMILY, "title": "Placement and isolation", "claim": "C2", "vary": list(mb.VARY),
                          "freeze": "offered schedule, chain and cell", "at": list(CELLS.values()),
                          "built_in": ["I-12", "I-13"], "required": False, "note": "a family of a unit case"}],
            "engines": {"spark": [], "station": []}}


def own_tree(root, hosts=(STATION, SPARK)):
    """The records that the gate driver reads under a checkout, written under root: the study, the profiles, the lists."""
    root = Path(root)
    study = own_study()
    for path, value in ((root / mb.STUDY_FILE, study), (root / tool.PROTOCOL_FILE, own_protocol())):
        tool.write_json(path, value, sort_keys=False)
    for host in hosts:
        tool.write_json(root / "configs" / "hosts" / f"{host}.json", own_profile(host), sort_keys=False)
    (root / tool.CELLS_FILE).write_text("\n".join(json.dumps(cell) for cell in own_cells()) + "\n", encoding="ascii")
    # The list of the short chain is the accepted record of I-12: its two overlays are what a part reads of it.
    target = root / study["chain"]["list"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((ROOT / study["chain"]["list"]).read_bytes())
    return study


# ---------------------------------------------------------------- the machine
class Process:
    """A probe that holds its context until it is ended."""

    def __init__(self, pid, machine):
        self.pid, self.machine, self.ended = pid, machine, None

    def poll(self):
        return self.ended

    def kill(self):
        self.ended = -9
        self.machine.held.pop(self.pid, None)

    def wait(self, timeout=None):
        return self.ended


def load_station():
    """The answers of the station: (the file as it is, the devices of its listing as the builders above take them)."""
    held = json.loads(STATION_ANSWERS.read_text(encoding="ascii"))
    inventory = mb.inventory_of(held["answers"], held["host"], held["read_utc"])
    devices = [device(item["device"], item["uuid"], item["name"], item["gpu"], item["gpu_instance"],
                      item["compute_instance"], item["multiprocessors"], item["memory_mib"])
               for item in inventory["devices"]]
    return held, devices


class Machine:
    """nvidia-smi and the probe of the core, as scripts/run_m3.py reaches them.

    cuda says what the CUDA runtime names for the one device of a bound process: the instance
    ("instance"), its parent GPU ("parent"), the other instance ("other") or nothing readable
    ("none"). table says how the driver lists a probe that holds its context: in its instance
    ("listed"), in the other one ("wrong"), without an instance ("unnamed"), or not at all
    ("absent"). form is the order of the lines of a process in nvidia-smi -q, and seen the count
    of devices that a bound process sees. A switch that is not the default takes a reading away
    or turns it against the binding.
    """

    def __init__(self, saved, devices=(), cuda="instance", table="listed", form="before", seen=1, in_table_only=False,
                 status=0):
        self.saved, self.devices = saved, list(devices)
        self.cuda, self.table, self.form, self.seen, self.in_table_only = cuda, table, form, seen, in_table_only
        # The status with which a probe ends. A probe that printed its report and then failed a round ends with another.
        self.status = status
        self.held, self.asked, self.probes, self.started = {}, [], [], []
        self._pid, self._clock = 7000, 0.0

    def _bound(self, env):
        uuid = (env or {}).get(mb.VARIABLE)
        return next((item for item in self.devices if item["uuid"] == uuid), None)

    def _rows(self):
        rows = []
        for pid, env in sorted(self.held.items()):
            mine = self._bound(env)
            if self.table == "absent" or mine is None:
                continue
            other = next((item for item in self.devices if item["uuid"] != mine["uuid"]), mine)
            chosen = {"listed": mine, "wrong": other}.get(self.table)
            rows.append({"pid": pid, "gpu": mine["gpu"], "gi": chosen["gi"] if chosen else None,
                         "ci": chosen["ci"] if chosen else None})
        return rows

    def smi(self, words, timeout=120):
        words = tuple(words)
        self.asked.append(words)
        if not words:
            return 0, process_table(self._rows(), self.devices)
        name = next((key for key, question in mb.QUESTIONS.items() if tuple(question) == words), None)
        item = self.saved.get(name)
        if item is None:
            return 6, f"nvidia-smi: this double holds no answer to {' '.join(words)}"
        if name == "query" and item["status"] == 0 and self.held and not self.in_table_only:
            mode = next(iter(mb.parse_modes(self.saved["modes"]["text"])), {"current": "Enabled", "pending": "Enabled"})
            gpus = tuple((gpu["index"], gpu["name"], gpu["uuid"]) for gpu in mb.parse_gpus(self.saved["gpus"]["text"]))
            return 0, query(self.devices, (mode["current"], mode["pending"]), gpus, self._rows(), self.form)
        return item["status"], item["text"]

    def report(self, env):
        mine = self._bound(env)
        other = next((item for item in self.devices if mine is not None and item["uuid"] != mine["uuid"]), None)
        gpu = mb.parse_gpus(self.saved["gpus"]["text"])[0]
        named = {"instance": mine["uuid"] if mine else gpu["uuid"], "parent": gpu["uuid"],
                 "other": other["uuid"] if other else gpu["uuid"], "none": None}[self.cuda]
        return {"schema": "sense-probe/v1", "tensorrt": {"headers": "11.5.0.63", "library": "11.5.0.63"},
                "device": {"kind": "cuda", "index": 0, "name": gpu["name"], "uuid": mb.uuid_hex(named) or "",
                           "capability": "10.3", "cuda_runtime": 13020, "cuda_driver": 13020, "devices": self.seen},
                "problems": []}

    def run(self, command, env=None, timeout=120):
        self.probes.append({"command": [str(word) for word in command], mb.VARIABLE: (env or {}).get(mb.VARIABLE),
                            "mps": sorted(name for name in (env or {}) if name.startswith("CUDA_MPS"))})
        return self.status, "sense_probe: a double\n" + json.dumps(self.report(env)) + "\n"

    def start(self, command, env, log):
        Path(log).write_text("a probe that holds its context, of a double\n", encoding="ascii")
        self._pid += 1
        self.held[self._pid] = dict(env or {})
        self.started.append({"pid": self._pid, mb.VARIABLE: (env or {}).get(mb.VARIABLE),
                             "command": [str(word) for word in command]})
        return Process(self._pid, self)

    def now(self):
        return "2026-12-12T20:00:00Z"

    def clock(self):
        self._clock += 1.0
        return self._clock

    def sleep(self, seconds):
        self._clock += seconds


class Site:
    """The host object of the tool, without a host: a node name, a commit and the lock of rule G5."""

    def __init__(self, node="ai-ran-foundry", free=True, changed=()):
        self.name, self.free, self.dirty = node, free, list(changed)
        self.held, self.released, self.commands = [], 0, []

    def node(self):
        return self.name

    def online(self):
        return 72

    def python(self, root):
        return sys.executable

    def commit(self, root):
        return "1f2c7ab0c4d5e6f708192a3b4c5d6e7f8091a2b3"

    def changed(self, root):
        return list(self.dirty)

    def run(self, command, log, env=None, timeout=None, cwd=None):
        self.commands.append({"command": [str(word) for word in command], "env": dict(env or {})})
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text("a double runs no tool\n", encoding="ascii")
        return 1

    def hold(self, root, run_id, log):
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text(f"lock --hold {run_id}\n", encoding="ascii")
        if self.free:
            self.held.append(run_id)
        return self.free

    def release(self, root, log):
        self.released += 1


# ---------------------------------------------------------------- a receiver that starts no process
def times(median, count=200):
    """A distribution in the form of gpu_sharing.distribution, stated and not measured."""
    return {"samples": count, "median_us": float(median), "p99_us": float(median) * 1.5, "mean_us": float(median) * 1.02,
            "shortest_us": float(median) * 0.8, "longest_us": float(median) * 2.0}


def fake_receivers(asked):
    """The receivers of scripts/run_sharing.py with launchers that start nothing.

    Each launcher asks the accepted launcher of its receiver what environment every process of
    the arm would be given, with the function that launcher uses, keeps the answers in asked and
    in the record it returns, and takes the reading of the daemon where the real one takes it.
    """
    def staged(inner, directory, daemon, host, base_env):
        mps = daemon if inner["sharing"] == "mps" else None
        made = []
        for number, item in enumerate(list(inner["consumers"]) + [inner["producer"]]):
            env = run_m1._environment(dict(base_env), inner, item, mps)
            entry = {"role": item["role"], "kind": item["kind"], "pid": 4200 + number, "status": 0, "cuda": item["cuda"],
                     "env": dict(item["env"]), "given": {name: env.get(name) for name in (mb.VARIABLE, ) + run_m1.MPS_ENV}}
            if item is inner["producer"] and mps is not None:
                mps.inventory()
            made.append(entry)
            asked.append(dict(entry, receiver="staged_harness", arm=inner["arm"]))
        return {"processes": made, "problems": [], "sharing": {"label": "mps" if mps else "time_slicing", "verified": bool(mps)}}

    def du(inner, directory, daemon, host, base_env):
        mps = daemon if inner["sharing"] == "mps" else None
        made, consumer = [], inner["consumer"]
        if consumer is not None:
            env = run_du.environment(dict(base_env), inner, mps, consumer["env"])
            made.append({"role": "consumer", "kind": consumer["kind"], "pid": 4301, "status": 0, "cuda": consumer["cuda"],
                         "env": dict(consumer["env"]),
                         "given": {name: env.get(name) for name in (mb.VARIABLE, ) + run_m1.MPS_ENV}})
        if mps is not None:
            mps.inventory()
        env = run_du.environment(dict(base_env), inner, mps, {run_du.PLAN_VARIABLE: inner["plan"]})
        made.append({"role": "du", "kind": "du_gnb", "pid": 4300, "status": 0, "cuda": True, "env": {},
                     "given": {name: env.get(name) for name in (mb.VARIABLE, ) + run_m1.MPS_ENV}})
        asked.extend(dict(entry, receiver="du_gnb", arm=inner["arm"]) for entry in made)
        return {"processes": made, "problems": [], "stopped_by_the_launcher": False,
                "sharing": {"label": "mps" if mps else "none", "verified": bool(mps)}}

    return {"staged_harness": dict(run_sharing.RECEIVERS["staged_harness"], launch=staged),
            "du_gnb": dict(run_sharing.RECEIVERS["du_gnb"], launch=du)}


def staged_inner(arm, sharing, setting):
    """The specification of an arm of the staged harness, as the accepted driver hands it to the launcher."""
    def tail(role):
        return run_m1.process_spec(role, "obs_tail", ["obs_tail", "--socket", role], False, "3")

    sensor = run_m1.process_spec("sensor", "sense_host", [
        "sense_overlap", "--socket", "o3", "--window-phase", (setting or {}).get("window_phase", "third"),
        "--sensor-load", (setting or {}).get("sensor_load", 1)], True, "4", None, "sensor.ready")
    receiver = run_m1.process_spec("producer", "pilot_ls", ["pilot_ls", "--plan", "plan.json"], True, "5-9")
    feed = run_m1.process_spec("producer", "sense_feed", ["sense_feed", "--socket", "o3"], False, "0")
    made = {"tap_off": ("dsp_only", receiver, []), "capture_only": ("capture_only", receiver, [tail("o3"), tail("o2")]),
            "sensor_only": ("ai_only", feed, [sensor]), "concurrent": ("concurrent", receiver, [sensor, tail("o2")])}[arm]
    return run_m1.arm_spec(made[0], f"unit-{arm}", made[1], made[2], sharing)


def du_inner(arm, sharing, setting, where):
    """The specification of an arm of the gNB of record, as the accepted driver hands it to the launcher."""
    observer = consumer = None
    if arm == "capture_only":
        observer, consumer = where / "observer.json", run_du.consumer_spec("obs_tail", ["obs_tail", "--socket", "o3"], False)
    elif arm == "concurrent":
        observer = where / "observer.json"
        consumer = run_du.consumer_spec("sense_host", ["sense_overlap", "--socket", "o3", "--window-phase",
                                                       setting["window_phase"], "--sensor-load", setting["sensor_load"]],
                                        True, where / "consumer.ready")
    return run_du.arm_spec(arm, "du_gnb", where / "gnb.yml", where / "plan.json", observer, consumer, sharing)


def accepted_row(cell, receiver, mode, setting, records, launches, asked, alone, beside, multiprocessors):
    """The row of one executed cell in the form of the accepted driver of its receiver, from the records of its launches."""
    last = records["concurrent"]
    sensor = next(entry for entry in asked if entry["kind"] == "sense_host" and entry["arm"] == "concurrent")
    client = {"pid": sensor["pid"], "multiprocessors": multiprocessors, "multiprocessors_reason": None,
              "environment": {"CUDA_MPS_PIPE_DIRECTORY": sensor["given"].get("CUDA_MPS_PIPE_DIRECTORY"),
                              "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": None, "CUDA_MPS_CLIENT_PRIORITY": None,
                              "CUDA_MPS_SM_PARTITION": None, mb.VARIABLE: sensor["given"].get(mb.VARIABLE)}}
    overlap = {"submissions": 400, "overlapping": 120 if setting["sensor_load"] > 1 else 0,
               "fraction": 0.3 if setting["sensor_load"] > 1 else 0.0, "decodes": 600,
               "decodes_met": 110 if setting["sensor_load"] > 1 else 0, "shared_us": times(40, 120),
               "contention_cell": setting["sensor_load"] > 1}
    row = {"id": cell["id"], "entry": mode, "window_phase": setting["window_phase"], "sensor_load": setting["sensor_load"],
           "status": "executed", "reason": None, "paired_with": None, "varies": None,
           "setting_read_back": {"ok": last["readback"]["ok"], "daemon_mode": last["daemon"]["mode"],
                                 "steps": last["daemon"]["cell_steps"] + last["daemon"]["steps"],
                                 "partitions": last["daemon"]["partitions"],
                                 "sensor_environment": last["sensor_environment"],
                                 "receiver_environment": last["receiver_environment"]},
           "sensor_client": client, "sharing_label": "time_slicing" if mode == "time_slicing" else "mps",
           "overlap": overlap, "contention_cell": overlap["contention_cell"], "launches": dict(launches)}
    if receiver == "staged_harness":
        row.update(radio={"tap_off": {"service": times(alone)}, "capture_only": {"service": times(alone * 1.01)},
                          "concurrent": {"service": times(beside)}},
                   sensor={"beside_receiver": {"counts": {"windows": 96}, "times": {"cusense_boundary": times(150)}},
                           "alone": {"counts": {"windows": 96}, "times": {"cusense_boundary": times(140)}},
                           "ring": {}, "windows_expected": 96},
                   decodes_against_tap_off={"true_crc_and_bytes": True, "same_opportunities": True})
    else:
        real = {"late": 0, "missing": 0, "unanswered": 0}
        row.update(cell=cell["run"]["axes"]["cell"], receiver="du_gnb", label="load_only",
                   radio={arm: {"service": times(alone if arm != "concurrent" else beside), "real_time": dict(real)}
                          for arm in ("tap_off", "capture_only", "concurrent")},
                   sensor={"times": {"cusense_boundary": times(150)}, "overlap": overlap, "windows": {"complete": 96},
                           "counts": {"submissions": 400}},
                   decodes_against_tap_off=[])
    return row


def runner(control_class, alone=180.0, slow=None, fault=None):
    """A runner of a part for scripts/run_m3.py that starts no process. See the head of this module.

    slow maps an entry of the family to the factor by which its concurrent arm is slower than
    its control. fault names a cell whose arm concurrent the double launches with the instance
    of the receiver for the sensor: the launch of that cell then states a binding that is not
    the declared one.
    """
    slow = dict({"mps_default": 1.5, "time_slicing": 1.8, "mig": 1.02}, **(slow or {}))

    def run(ctx, part, attempt, lines):
        found = ctx.inputs(part, attempt)
        control = control_class()
        daemon = ctx.daemon(control, attempt / "pipe", attempt / "log")
        daemon.base_env = {"PATH": os.environ.get("PATH", "")}
        view = tool.View(lines, part["name"], found["names"])
        arms = ctx.study["receivers"][part["receiver"]]["arms"]
        rows, root = [], attempt / "launches"
        try:
            for mode, settings in found["launch"].items():
                entry = found["names"][mode]
                ctx.say_entry(view, mode, entry)
                for setting in settings:
                    cell = next(item for item in found["views"] if item["run"]["axes"]["gpu_sharing"] == mode
                                and item["factors"] == setting)
                    refusal = daemon.open_cell(mode, {})
                    if refusal is not None:
                        rows.append({"id": cell["id"], "status": "blocked", "reason": refusal})
                        view.check(mode, "blocked", mode != gs.BASE_ENTRY, f"BLOCKED CELL: {cell['id']}: {refusal}")
                        continue
                    asked, records, launches = [], {}, {}
                    for arm in arms:
                        place = f"{mode}/{gs.setting_name(setting)}/{arm}"
                        where = root / place
                        where.mkdir(parents=True)
                        outside = run_sharing.OUTSIDE[part["receiver"]]
                        sharing = outside if mode == "time_slicing" else "mps"
                        inner = staged_inner(arm, sharing, setting) if part["receiver"] == "staged_harness" else \
                            du_inner(arm, sharing, setting, where)
                        spec = run_sharing.arm_spec(part["receiver"], mode, {}, arm,
                                                    setting if arm in gs.SENSOR_ARMS else None, inner)
                        if fault == cell["id"] and arm == "concurrent" and daemon.binding is not None:
                            kept, daemon.binding = daemon.binding, dict(daemon.binding, sensor=daemon.binding["receiver"])
                            try:
                                record = run_sharing.launch(spec, where, daemon, control, receivers=fake_receivers(asked))
                            finally:
                                daemon.binding = kept
                        else:
                            record = run_sharing.launch(spec, where, daemon, control, receivers=fake_receivers(asked))
                        tool.write_json(where / "launch.json", record)
                        records[arm], launches[arm] = record, place
                    if any(record["status"] != "launched" for record in records.values()):
                        first = next(record for record in records.values() if record["status"] != "launched")
                        rows.append({"id": cell["id"], "status": "blocked", "reason": first["readback"]["reason"]})
                        view.check(mode, "blocked", True, f"BLOCKED CELL: {cell['id']}: {first['readback']['reason']}")
                        continue
                    seen = 60 if daemon.binding is not None else 140
                    rows.append(accepted_row(cell, part["receiver"], mode, setting, records, launches, asked, alone,
                                             alone * (slow[entry] if setting["sensor_load"] > 1 else 1.0), seen))
                    view.check(mode, f"cell {gs.setting_name(setting)}", True, f"{len(arms)} arms of a double")
        finally:
            daemon.release()
        restore = ctx.restore(view, daemon, attempt)
        engine = None if ctx.binding is None else {
            "engine_dir": str(attempt / "engine"), "sha256": "ee" * 32, "artifact_sha256": "aa" * 32,
            "device": {"name": NAME, "uuid": mb.uuid_hex(ctx.binding["sensor"]["uuid"])}, "library": "tensorrt 11.5.0.63",
            "precision": "fp32", "built_in_instance": ctx.binding["sensor"]["uuid"], "built_for_this_session": True,
            "reused_in_this_session": False}
        return {"rows": rows, "cells": found["cells"], "pairs": found["pairs"], "engine": engine, "restore": restore,
                "launch_root": "launches", "daemon_states": {}, "inputs": {}, "control_run": None}
    return run


if __name__ == "__main__":
    if sys.argv[1:] != ["write"]:
        sys.exit(__doc__)
    SAVED.write_text(json.dumps({
        "note": "The saved inventories of the unit vectors of workshop step I-13: for each layout what nvidia-smi answers "
                "to the questions of an inventory, by the name of the question. Written by tests/unit/mig_bridge_double.py "
                "write. The forms of nvidia-smi -L, of nvidia-smi mig -lgi and -lci and of the process table are those "
                "that the MIG User Guide of NVIDIA shows, and the form of nvidia-smi -q is the one that the tools of this "
                "tree read. The names are those of the station, and no line was printed by it: a fixture of a tool's "
                "output is copied from that tool (docs/dev/TESTING.md, rule 10), and the record of python "
                "scripts/run_m3.py inventory on the station replaces these texts once that command has run there.",
        "inventories": saved_inventories()}, indent=1, sort_keys=True) + "\n", encoding="ascii")
    print(f"mig_bridge_double: wrote {SAVED.name} with {len(saved_inventories())} inventories")
