"""Record and check the host state that a timing claim depends on (Sprint 5.6, selector host_tuning_slo, first pass).

    python scripts/host_state.py record --output FILE [--phy-cpus LIST]   write one host-state/v1 record
    python scripts/host_state.py check FILE                               the quiet-host check on a record
    python scripts/host_state.py show FILE                                the settings, the hash and the check

A record holds two things. The settings are what a run inherits and what a later run must find
again: the kernel and its command line, the scaling governor of every CPU, the CPU set of the PHY,
the settings that the upstream script scripts/ocudu_performance applies (the governor, the polling
of DRM KMS, the network buffer sizes), the graphics and compute clients of the GPU, the desktop
session and the MPS daemon with its settings. They are hashed, and state_sha256 is the name of the
host state: a calibration cites it, and S4.6 refuses one whose hash differs from the run that cites
it. The readings are what was seen at that moment and belongs to no hash: temperatures, clock
frequencies, the load and process numbers.

The quiet-host check is asked of an evidence run: a compute client, a desktop session or a governor
other than performance fails it, and the cause is named. This tool reads the host and changes
nothing of it. It tunes nothing: the tuning is the second pass of the ticket, in the stage T8.

Standard library only, so a record is readable on any host.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys

SCHEMA = "host-state/v1"
GOVERNOR = "performance"
# What scripts/ocudu_performance of the pinned source sets, as the kernel shows it afterwards.
UPSTREAM_SCRIPT = "scripts/ocudu_performance"
UPSTREAM_BUFFER_BYTES = 33554432
UPSTREAM_BUFFERS = ("wmem_max", "rmem_max", "wmem_default", "rmem_default")
# A process with one of these names is a desktop session, or the greeter of one.
DESKTOP_PROCESSES = ("Xorg", "Xwayland", "gnome-shell", "gdm-x-session", "gdm-wayland-session", "gnome-session-binary",
                     "kwin_x11", "kwin_wayland", "plasmashell", "sddm", "lightdm", "xfce4-session", "weston", "sway")
MPS_CONTROL, MPS_SERVER = "nvidia-cuda-mps-control", "nvidia-cuda-mps-server"
MPS_VARIABLES = ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
                 "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT")
CAUSES = ("compute_client", "desktop_session", "governor")


class HostStateError(ValueError):
    """A record cannot be written or read. The message says why."""


def read_value(path):
    """A one-line kernel or driver setting, or None where the host does not expose it."""
    try:
        return Path(path).read_text(errors="replace").strip() or None
    except OSError:
        return None


def run_tool(command, environment=None, text=None, timeout=20):
    """The output of one read-only tool, or None where it is absent, fails or does not answer."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False, input=text,
                              env=environment)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def cpu_list(text):
    """The CPUs of a kernel list such as "0-3,8,10-11", in order."""
    cpus = []
    for part in (text or "").replace("\n", ",").split(","):
        part = part.strip()
        if not part:
            continue
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not match or (match[2] and int(match[2]) < int(match[1])):
            raise HostStateError(f"{text!r} is no list of CPUs")
        cpus.extend(range(int(match[1]), int(match[2] or match[1]) + 1))
    if len(set(cpus)) != len(cpus):
        raise HostStateError(f"{text!r} names a CPU twice")
    return sorted(cpus)


def cpu_text(cpus):
    """A list of CPUs as the kernel writes it."""
    cpus, parts, index = sorted(cpus), [], 0
    while index < len(cpus):
        last = index
        while last + 1 < len(cpus) and cpus[last + 1] == cpus[last] + 1:
            last += 1
        parts.append(str(cpus[index]) if last == index else f"{cpus[index]}-{cpus[last]}")
        index = last + 1
    return ",".join(parts)


def governors(sysfs):
    """The scaling governor of every CPU that has one, by CPU number."""
    found = {}
    for policy in sorted(Path(sysfs).glob("devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor")):
        value = read_value(policy)
        if value:
            found[int(policy.parent.parent.name[3:])] = value
    return dict(sorted(found.items()))


def high_capacity_cpus(sysfs):
    """The CPUs of the largest capacity, where the kernel states one. On a DGX Spark these are its ten large cores."""
    capacity = {}
    for path in Path(sysfs).glob("devices/system/cpu/cpu[0-9]*/cpu_capacity"):
        value = read_value(path)
        if value and value.isdigit():
            capacity[int(path.parent.name[3:])] = int(value)
    if not capacity:
        return []
    return sorted(cpu for cpu, value in capacity.items() if value == max(capacity.values()))


def gpu_clients(listing):
    """The clients in the Processes section of `nvidia-smi -q`: pid, type (C, G, C+G or M+C), name and memory.

    The tool prints the whole command line of a client as its name. The name that is kept is the
    executable, its first word: the arguments of a browser or of a desktop program hold numbers of
    one process and of one session, which say nothing about the host and would change the digest
    of an unchanged host, and they are not this record's to keep.
    """
    clients = []
    for line in (listing or "").splitlines():
        key, _, value = (part.strip() for part in line.partition(":"))
        if key == "Process ID":
            clients.append({"pid": value, "type": None, "name": None, "used_gpu_memory": None})
        elif clients and key == "Name":
            clients[-1]["name"] = value.split()[0] if value.split() else None
        elif clients and key in ("Type", "Used GPU Memory"):
            clients[-1][key.lower().replace(" ", "_")] = value
    return clients


def gpu_fact(listing, key):
    """The first value of one key of `nvidia-smi -q`, or None."""
    match = re.search(r"^\s*" + re.escape(key) + r"\s*:\s*(.+?)\s*$", listing or "", re.MULTILINE)
    return match[1] if match else None


def processes(proc, names):
    """Every process whose name is one of names: pid, name and the variables of MPS in its environment."""
    found = []
    for entry in Path(proc).glob("[0-9]*"):
        name = read_value(entry / "comm")
        if name in names:
            try:
                variables = dict(item.split("=", 1) for item in (entry / "environ").read_bytes().decode("utf-8", "replace")
                                 .split("\0") if "=" in item)
            except OSError:
                variables = {}
            found.append({"pid": int(entry.name), "name": name,
                          "environment": {key: variables[key] for key in MPS_VARIABLES if key in variables}})
    return sorted(found, key=lambda item: item["pid"])


def thermal(sysfs):
    """The thermal zones of the kernel: type and temperature in degrees Celsius."""
    zones = []
    for zone in sorted(Path(sysfs).glob("class/thermal/thermal_zone[0-9]*")):
        value = read_value(zone / "temp")
        if value and value.lstrip("-").isdigit():
            zones.append({"zone": zone.name, "type": read_value(zone / "type"), "celsius": int(value) / 1000.0})
    return zones


def collect(sysfs="/sys", proc="/proc", tool=run_tool, phy_cpus=None, now=None, affinity=None):
    """Read the host once and return its host-state/v1 record. Nothing of the host is changed."""
    sysfs, proc = Path(sysfs), Path(proc)
    listing = tool(["nvidia-smi", "-q"])
    clients = gpu_clients(listing)
    scaling = governors(sysfs)
    by_governor = {}
    for cpu, value in scaling.items():
        by_governor.setdefault(value, []).append(cpu)
    large = high_capacity_cpus(sysfs)
    if phy_cpus is None:
        phy, origin = large, "the CPUs of the largest capacity" if large else "none stated and no capacity exposed"
    else:
        phy, origin = cpu_list(phy_cpus) if isinstance(phy_cpus, str) else sorted(phy_cpus), "stated by the caller"
    desktop = [{"pid": item["pid"], "name": item["name"]} for item in processes(proc, DESKTOP_PROCESSES)]
    mps = processes(proc, (MPS_CONTROL, MPS_SERVER))
    daemon = next((item for item in mps if item["name"] == MPS_CONTROL), None)
    default_percentage = None
    if daemon and daemon["environment"].get("CUDA_MPS_PIPE_DIRECTORY"):
        # A question to the daemon. It changes no setting of it.
        environment = dict(os.environ, **daemon["environment"])
        answer = tool([MPS_CONTROL], environment, "get_default_active_thread_percentage\n", 5)
        default_percentage = answer.strip() if answer and answer.strip() else None
    buffers = {name: read_value(proc / "sys/net/core" / name) for name in UPSTREAM_BUFFERS}
    polling = read_value(sysfs / "module/drm_kms_helper/parameters/poll")
    compute = [item for item in clients if "C" in (item.get("type") or "") and (item.get("name") or "").split("/")[-1]
               != MPS_SERVER]
    graphics = [item for item in clients if "G" in (item.get("type") or "")]
    settings = {
        "kernel": platform.release(), "machine": platform.machine(),
        "kernel_command_line": read_value(proc / "cmdline"),
        "cpus_online": read_value(sysfs / "devices/system/cpu/online"),
        "cpus_isolated": read_value(sysfs / "devices/system/cpu/isolated") or "",
        "cpus_nohz_full": read_value(sysfs / "devices/system/cpu/nohz_full") or "",
        "governors": {name: cpu_text(cpus) for name, cpus in sorted(by_governor.items())},
        "phy_cpu_set": {"cpus": cpu_text(phy), "origin": origin},
        "upstream_performance": {
            "script": UPSTREAM_SCRIPT,
            "governor_performance": bool(scaling) and set(scaling.values()) == {GOVERNOR},
            "drm_kms_polling": polling, "drm_kms_polling_disabled": polling == "N",
            "network_buffers": buffers,
            "network_buffers_set": all(value == str(UPSTREAM_BUFFER_BYTES) for value in buffers.values())},
        "gpu": {"name": gpu_fact(listing, "Product Name"), "driver": gpu_fact(listing, "Driver Version"),
                "persistence_mode": gpu_fact(listing, "Persistence Mode"), "compute_mode": gpu_fact(listing, "Compute Mode"),
                "listing_read": listing is not None},
        "compute_clients": sorted({str(item.get("name")) for item in compute}),
        "graphics_clients": sorted({str(item.get("name")) for item in graphics}),
        "desktop_session": sorted({item["name"] for item in desktop}),
        "mps": {"daemon": daemon is not None, "server": any(item["name"] == MPS_SERVER for item in mps),
                "environment": daemon["environment"] if daemon else {},
                "default_active_thread_percentage": default_percentage},
    }
    try:
        load = list(os.getloadavg())
    except OSError:
        load = None
    frequency = {}
    for cpu in scaling:
        value = read_value(sysfs / f"devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
        if value and value.isdigit():
            frequency[str(cpu)] = int(value)
    readings = {
        "load_average": load, "cpu_frequency_khz": frequency, "thermal_zones": thermal(sysfs),
        "gpu_temperature": gpu_fact(listing, "GPU Current Temp"), "gpu_power_draw": gpu_fact(listing, "Power Draw")
        or gpu_fact(listing, "Average Power Draw"), "gpu_utilization": gpu_fact(listing, "GPU") or gpu_fact(listing, "Gpu"),
        "gpu_clients": clients, "desktop_processes": desktop, "mps_processes": mps,
        "affinity_of_this_process": cpu_text(affinity if affinity is not None else
                                             (os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else [])),
        "clocksource": read_value(sysfs / "devices/system/clocksource/clocksource0/current_clocksource"),
    }
    report = {"schema": SCHEMA, "recorded_utc": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "hostname": socket.gethostname(), "settings": settings, "readings": readings}
    report["state_sha256"] = state_hash(report)
    report["quiet_host"] = quiet_host(report)
    return report


def state_hash(report):
    """The name of a host state: the SHA-256 of its settings in canonical JSON. Readings are in no hash."""
    if not isinstance(report, dict) or report.get("schema") != SCHEMA or not isinstance(report.get("settings"), dict):
        raise HostStateError(f"the record is no {SCHEMA} record with settings")
    text = json.dumps({"schema": SCHEMA, "hostname": report.get("hostname"), "settings": report["settings"]},
                      sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def quiet_host(report):
    """The quiet-host check of an evidence run: {"quiet": bool, "causes": [{"cause", "detail"}]}.

    A compute client, a desktop session and a governor other than performance each fail it. Every
    cause that holds is named, in the order of CAUSES. The clients of the GPU are named by their
    executable and counted by it: several processes of one program are one name.
    """
    if not isinstance(report, dict) or report.get("schema") != SCHEMA or not isinstance(report.get("settings"), dict):
        raise HostStateError(f"the record is no {SCHEMA} record with settings")
    settings = report["settings"]
    causes = []
    compute = settings.get("compute_clients") or []
    if compute:
        causes.append({"cause": "compute_client",
                       "detail": f"{len(compute)} program(s) hold the GPU as a compute client: {', '.join(compute)}"})
    desktop = list(settings.get("desktop_session") or [])
    graphics = list(settings.get("graphics_clients") or [])
    if desktop or graphics:
        named = ", ".join(desktop) if desktop else "none by name"
        causes.append({"cause": "desktop_session",
                       "detail": f"a desktop session runs: processes {named}; {len(graphics)} program(s) hold the GPU as a "
                                 "graphics client" + (f": {', '.join(graphics)}" if graphics else "")})
    scaling = settings.get("governors")
    if not isinstance(scaling, dict) or not scaling:
        causes.append({"cause": "governor", "detail": "the host exposes no scaling governor, so none is known to be "
                                                      f"{GOVERNOR}"})
    else:
        other = {name: cpus for name, cpus in sorted(scaling.items()) if name != GOVERNOR}
        if other:
            causes.append({"cause": "governor",
                           "detail": "the governor is not " + GOVERNOR + ": "
                                     + "; ".join(f"{name} on CPUs {cpus}" for name, cpus in other.items())})
    return {"quiet": not causes, "causes": causes}


def load(path):
    try:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise HostStateError(f"cannot read {path}: {error}") from None
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise HostStateError(f"{path} is no {SCHEMA} record")
    if report.get("state_sha256") != state_hash(report):
        raise HostStateError(f"{path}: the settings do not have the hash the record names")
    return report


def write(report, path):
    """Write a record to a new file. A record is never overwritten."""
    path = Path(path)
    if path.exists():
        raise HostStateError(f"{path} already exists. A record of the host state is never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="ascii")
    return path


def summary(report):
    settings, check = report["settings"], quiet_host(report)
    upstream = settings["upstream_performance"]
    lines = [f"host state {report['state_sha256'][:16]} of {report['hostname']}, recorded {report['recorded_utc']}",
             "governors: " + ("; ".join(f"{name} on CPUs {cpus}" for name, cpus in settings["governors"].items())
                              or "none exposed"),
             f"PHY CPU set: {settings['phy_cpu_set']['cpus'] or 'none'} ({settings['phy_cpu_set']['origin']}); isolated: "
             f"{settings['cpus_isolated'] or 'none'}",
             f"{UPSTREAM_SCRIPT}: governor {'set' if upstream['governor_performance'] else 'not set'}, DRM KMS polling "
             f"{'disabled' if upstream['drm_kms_polling_disabled'] else 'not disabled'}, network buffers "
             f"{'set' if upstream['network_buffers_set'] else 'not set'}",
             f"GPU clients: {len(settings['compute_clients'])} compute, {len(settings['graphics_clients'])} graphics; desktop "
             f"session: {', '.join(settings['desktop_session']) or 'none'}; MPS daemon: "
             f"{'running' if settings['mps']['daemon'] else 'not running'}",
             "quiet host: yes" if check["quiet"] else "quiet host: no"]
    lines += [f"  {item['cause']}: {item['detail']}" for item in check["causes"]]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="read the host once and write its record to a new file")
    record.add_argument("--output", required=True, type=Path)
    record.add_argument("--phy-cpus", help='the CPU set of the PHY, as "0-3,8" (default: the CPUs of the largest capacity)')
    check = commands.add_parser("check", help="the quiet-host check on a record: status 1 names every cause")
    check.add_argument("record", type=Path)
    show = commands.add_parser("show", help="print the settings of a record, its hash and its check")
    show.add_argument("record", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            report = collect(phy_cpus=args.phy_cpus)
            write(report, args.output)
            print(summary(report))
            print(f"host_state: wrote {args.output}")
            return 0
        report = load(args.record)
        if args.command == "show":
            print(summary(report))
            return 0
        found = quiet_host(report)
        if found["quiet"]:
            print(f"host_state: quiet host: no compute client, no desktop session, every governor {GOVERNOR} "
                  f"({report['state_sha256'][:16]})")
            return 0
        for item in found["causes"]:
            print(f"host_state: not a quiet host: {item['cause']}: {item['detail']}")
        return 1
    except HostStateError as error:
        print(f"host_state: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
