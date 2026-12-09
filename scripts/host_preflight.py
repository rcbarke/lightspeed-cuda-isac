#!/usr/bin/env python3
"""Read what a host says about itself before the accepted chain is carried to it (Sprint 0.4, selector host_chain; first built by implementation index I-01).

    python3 host_preflight.py                                   write host_preflight.json into this directory
    python3 host_preflight.py record --output FILE [--path DIR]  the same, to a file of another name
    python3 host_preflight.py compare --reference REFERENCE.json REPORT.json [--output FILE]
    python3 host_preflight.py show REPORT.json

This is one file of the standard library. It is copied to a host that holds no checkout, such
as the GB300 station before its chain is built or a unit before it is lent, and run there by its
owner without a privilege. It reads and changes nothing: every command it starts is a query,
and the record lists each of them with its exit status. It writes one file, the record
host-preflight/v1:

  host        the model of the machine, its architecture, its CPUs and its memory
  os          the distribution with its release, and the kernel
  driver      the NVIDIA driver, and the CUDA release that the driver serves
  cuda        the CUDA toolkit: its compiler and its release
  tensorrt    TensorRT: the release its headers name, its libraries, its packages and its wheel
  gpus        every GPU with its name, its memory, its compute capability and its UUID
  mig         whether each GPU can be partitioned, its mode now and pending, and its instances
  disk        the free bytes of the root, of the home of this user and of each path that is named
  container   the container runtimes on the path, with the NVIDIA container toolkit
  gpu_holders who holds the GPU: every compute and graphics client with its user, and the MPS
              control daemon and server where they run

compare lays a record beside that of the reference host and says what follows before a build
starts. A host builds what belongs to it, so every difference is listed and none is a failure.
Two decisions follow from the differences by rule. An engine is built on the GPU and by the
TensorRT that run it: where the TensorRT release, the GPU or its compute capability differ from
the reference, every engine is rebuilt on this host. A frozen artifact, its weights and its
threshold, is never fitted again on another host: it is copied and verified by hash, whatever
differs.

Nothing here needs the repository. Python 3.6 or newer. ASCII only.
"""

import argparse
from datetime import datetime, timezone
import getpass
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys

SCHEMA = "host-preflight/v1"
COMPARE_SCHEMA = "host-preflight-compare/v1"
DEFAULT_OUTPUT = "host_preflight.json"
MPS_PROCESSES = ("nvidia-cuda-mps-control", "nvidia-cuda-mps-server")
RUNTIMES = ("docker", "podman", "nerdctl", "ctr", "enroot", "apptainer", "singularity")
NVIDIA_RUNTIME_TOOLS = ("nvidia-ctk", "nvidia-container-cli", "nvidia-container-runtime")
WHEELS = ("tensorrt", "tensorrt-cu13", "tensorrt_cu13", "tensorrt-cu12", "tensorrt_cu12")
MIG_MODES = ("Enabled", "Disabled")
# What a comparison reads of two records: the name of a fact and where a record holds it.
FACTS = (("model", ("host", "model")), ("architecture", ("host", "machine")), ("cpus", ("host", "cpus")),
         ("os", ("os", "pretty_name")), ("kernel", ("os", "kernel")), ("driver", ("driver", "version")),
         ("cuda_toolkit", ("cuda", "toolkit_version")), ("tensorrt", ("tensorrt", "version")),
         ("gpu", ("gpu_summary", "names")), ("compute_capability", ("gpu_summary", "compute_capabilities")),
         ("mig_capable", ("mig", "capable")), ("mig_mode", ("mig", "modes")),
         ("container_runtimes", ("container", "names")), ("python", ("python", "version")))
ENGINE_FACTS = ("tensorrt", "gpu", "compute_capability")


class PreflightError(ValueError):
    """A record cannot be read or written. The message says why."""


# ---------------------------------------------------------------- asking the host
def run_tool(command, timeout=20):
    """One read-only command: (exit status or None where the tool is absent or does not answer, its output, what it
    said beside it)."""
    try:
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                              timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return None, "", type(error).__name__
    return done.returncode, done.stdout, done.stderr


def read_text(path):
    """A small text file of the host, or None where it is absent or unreadable."""
    try:
        with open(path, "r", errors="replace") as stream:
            return stream.read(1 << 20).replace("\0", "").strip() or None
    except OSError:
        return None


def first(values):
    return next((value for value in values if value), None)


def interpreter_wheels():
    """The TensorRT wheels of the interpreter that runs this tool: name -> version."""
    found = {}
    try:
        from importlib import metadata
    except ImportError:
        return found
    for name in WHEELS:
        try:
            found[name.replace("-", "_")] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


class Host:
    """The questions that this tool asks: files under a root, commands, the path, the environment and the wheels.

    A unit case gives a directory in place of the root and a table in place of the commands, so
    that every parser is run on a known answer. On a host the root is "/" and nothing is
    replaced.
    """

    def __init__(self, root="/", tool=run_tool, which=shutil.which, environ=None, wheels=interpreter_wheels):
        self.root, self.tool, self.which, self.wheels = root, tool, which, wheels
        self.environ = os.environ if environ is None else environ
        self.commands = []

    def path(self, name):
        return os.path.join(self.root, name.lstrip("/"))

    def text(self, name):
        return read_text(self.path(name))

    def ask(self, command, timeout=20, partial=False):
        """The output of one command, or None. Every command is recorded with its exit status.

        With partial the output of a command that ended with another status is still read: a
        package query that found one pattern and not another prints what it found.
        """
        status, output, beside = self.tool(list(command), timeout)
        self.commands.append({"command": " ".join(command), "status": status,
                              "said": None if status == 0 else (beside or output or "").strip().splitlines()[-1:] or None})
        return output if status == 0 or (partial and status is not None and output.strip()) else None

    def files(self, pattern):
        return sorted(glob.glob(self.path(pattern)))


# ---------------------------------------------------------------- parsers
def key_values(text):
    """The first value of every "key : value" line of a listing such as nvidia-smi -q or lscpu."""
    found = {}
    for line in (text or "").splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() and value.strip() and key.strip() not in found:
            found[key.strip()] = value.strip()
    return found


def os_release(text):
    found = {}
    for line in (text or "").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            found[key.strip()] = value.strip().strip('"')
    return found


def csv_rows(text, width):
    """The rows of a csv,noheader answer of nvidia-smi: lists of exactly width cells, each stripped."""
    rows = []
    for line in (text or "").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) == width and any(cells):
            rows.append(cells)
    return rows


def known(value):
    """A cell of nvidia-smi, or None where the driver has no value for it."""
    return None if value is None or value.strip().strip("[]").strip() in ("", "N/A", "Not Supported") else value.strip()


def header_version(text):
    """The TensorRT release that NvInferVersion.h names, or None: major.minor.patch.build."""
    parts = []
    for part in ("MAJOR", "MINOR", "PATCH", "BUILD"):
        found = re.search(r"#define (?:TRT_%s_ENTERPRISE|NV_TENSORRT_%s)\s+(\d+)" % (part, part), text or "")
        if not found:
            return None
        parts.append(found.group(1))
    return ".".join(parts)


def toolkit_version(text):
    """The release that nvcc --version prints: 13.5.37 of "Cuda compilation tools, release 13.5, V13.5.37"."""
    found = re.search(r"release\s+[\d.]+,\s*V([\d.]+)", text or "")
    return found.group(1) if found else None


def mig_devices(listing):
    """The GPU instances that nvidia-smi -L lists under their GPU: profile, index and UUID."""
    devices, gpu = [], None
    for line in (listing or "").splitlines():
        head = re.match(r"GPU (\d+):", line.strip())
        if head:
            gpu = int(head.group(1))
            continue
        found = re.match(r"MIG\s+(\S+)\s+Device\s+(\d+):\s*\(UUID:\s*([^)\s]+)\)", line.strip())
        if found:
            devices.append({"gpu": gpu, "profile": found.group(1), "device": int(found.group(2)), "uuid": found.group(3)})
    return devices


def mig_section(listing):
    """(current, pending) of the section MIG Mode of nvidia-smi -q, for a driver whose query has no such field."""
    lines = (listing or "").splitlines()
    for place, line in enumerate(lines):
        if line.strip() == "MIG Mode":
            found = key_values("\n".join(lines[place + 1:place + 3]))
            return known(found.get("Current")), known(found.get("Pending"))
    return None, None


def smi_clients(listing):
    """The clients in the Processes section of nvidia-smi -q: pid, type, executable and memory."""
    clients = []
    for line in (listing or "").splitlines():
        key, _, value = (part.strip() for part in line.partition(":"))
        if key == "Process ID":
            clients.append({"pid": int(value) if value.isdigit() else value, "type": None, "name": None, "memory": None})
        elif clients and key == "Name":
            clients[-1]["name"] = value.split()[0] if value.split() else None
        elif clients and key == "Type":
            clients[-1]["type"] = value
        elif clients and key == "Used GPU Memory":
            clients[-1]["memory"] = value
    return clients


# ---------------------------------------------------------------- the parts of a record
def host_part(host):
    cpu = key_values(host.text("proc/cpuinfo"))
    memory = re.search(r"MemTotal:\s+(\d+)\s*kB", host.text("proc/meminfo") or "")
    listed = key_values(host.ask(["lscpu"])) if host.which("lscpu") else {}
    return {"hostname": socket.gethostname(),
            "model": first([host.text("sys/devices/virtual/dmi/id/product_name"), host.text("sys/class/dmi/id/product_name"),
                            host.text("proc/device-tree/model")]),
            "vendor": first([host.text("sys/devices/virtual/dmi/id/sys_vendor"), host.text("sys/class/dmi/id/sys_vendor")]),
            "product_version": host.text("sys/devices/virtual/dmi/id/product_version"),
            "board": host.text("sys/devices/virtual/dmi/id/board_name"),
            "machine": platform.machine(), "cpus": os.cpu_count(),
            "cpu_model": first([listed.get("Model name"), cpu.get("model name"), cpu.get("Model")]),
            "memory_kib": int(memory.group(1)) if memory else None}


def os_part(host):
    release = os_release(host.text("etc/os-release"))
    return {"id": release.get("ID"), "version_id": release.get("VERSION_ID"), "pretty_name": release.get("PRETTY_NAME"),
            "kernel": platform.release(), "kernel_version": platform.version()}


def cuda_part(host, facts):
    compilers = [host.which("nvcc")] + [os.path.join(root, "bin", "nvcc") for root in
                                        [host.environ.get(name) for name in ("CUDA_HOME", "CUDA_PATH")]
                                        + sorted(host.files("usr/local/cuda*"), reverse=True) if root]
    compiler = first([path for path in compilers if path and os.path.isfile(path)])
    said = host.ask([compiler, "--version"]) if compiler else None
    line = next((text.strip() for text in (said or "").splitlines() if "release" in text), None)
    version = None
    try:
        version = json.loads(host.text("usr/local/cuda/version.json") or "{}").get("cuda", {}).get("version")
    except (ValueError, AttributeError):
        pass
    return {"served_by_driver": known(facts.get("CUDA Version")), "nvcc": compiler, "nvcc_says": line,
            "toolkit_version": toolkit_version(said) or version,
            "toolkit_roots": [path[len(host.root.rstrip("/")):] or path for path in host.files("usr/local/cuda*")]}


def tensorrt_part(host):
    triplet = "%s-linux-gnu" % platform.machine()
    includes = ["usr/include/" + triplet, "usr/include", "usr/local/include"]
    libraries = ["usr/lib/" + triplet, "usr/lib64", "usr/local/lib"]
    named = host.environ.get("TENSORRT_ROOT")
    if named:
        includes.insert(0, os.path.join(named, "include"))
        libraries[:0] = [os.path.join(named, "lib"), os.path.join(named, "lib64")]
    header = None
    for directory in includes:
        version = header_version(host.text(os.path.join(directory, "NvInferVersion.h")))
        if version:
            header = {"version": version, "directory": "/" + directory.lstrip("/")}
            break
    found = sorted({os.path.basename(path) for directory in libraries
                    for path in host.files(os.path.join(directory, "libnvinfer.so*"))})
    packages = {}
    if host.which("dpkg-query"):
        said = host.ask(["dpkg-query", "-W", "-f", "${Package} ${Version}\\n", "libnvinfer*", "tensorrt*"], partial=True)
        for line in (said or "").splitlines():
            name, _, version = line.partition(" ")
            if name and version.strip():
                packages[name] = version.strip()
    wheels = dict(host.wheels())
    library = next((re.search(r"\.so\.(\d+(?:\.\d+)+)$", name) for name in reversed(found)
                    if re.search(r"\.so\.(\d+(?:\.\d+)+)$", name)), None)
    package = next((packages[name] for name in sorted(packages) if name.startswith("libnvinfer")), None)
    version, origin = None, None
    for value, where in ((header and header["version"], "the headers"), (first(wheels.values()), "a wheel of this "
                         "interpreter"), (package and re.split(r"[-+~]", package)[0], "a package"),
                         (library and library.group(1), "the name of its library")):
        if value:
            version, origin = value, where
            break
    return {"version": version, "version_from": origin, "header": header, "libraries": found, "packages": packages,
            "wheels": wheels, "interpreter": sys.executable}


def gpu_part(host, listing):
    fields = ("index", "name", "uuid", "memory.total", "compute_cap")
    rows = csv_rows(host.ask(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader"]), len(fields))
    if not rows:  # a driver whose query has no compute_cap
        fields = fields[:-1]
        rows = csv_rows(host.ask(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader"]), len(fields))
    gpus = [{"index": int(row[0]) if row[0].isdigit() else row[0], "name": known(row[1]), "uuid": known(row[2]),
             "memory_total": known(row[3]), "compute_capability": known(row[4]) if len(row) > 4 else None} for row in rows]
    if not gpus and listing:
        name = key_values(listing).get("Product Name")
        gpus = [{"index": 0, "name": name, "uuid": key_values(listing).get("GPU UUID"), "memory_total": None,
                 "compute_capability": None}] if name else []
    return gpus


def mig_part(host, listing, gpus):
    rows = csv_rows(host.ask(["nvidia-smi", "--query-gpu=index,mig.mode.current,mig.mode.pending",
                              "--format=csv,noheader"]), 3)
    modes = [{"gpu": int(row[0]) if row[0].isdigit() else row[0], "current": known(row[1]), "pending": known(row[2])}
             for row in rows]
    if not modes and gpus:
        current, pending = mig_section(listing)
        modes = [{"gpu": gpus[0]["index"], "current": current, "pending": pending}]
    devices = mig_devices(host.ask(["nvidia-smi", "-L"]))
    capable = None if not modes else any(mode["current"] in MIG_MODES for mode in modes)
    return {"capable": capable,
            "capable_basis": "the driver reports a MIG mode for the GPU" if capable else
                             "the driver reports no MIG mode for a GPU" if capable is False else "no GPU answered",
            "modes": [mode["current"] for mode in modes], "by_gpu": modes, "instances": devices,
            "enabled": any(mode["current"] == "Enabled" for mode in modes)}


def owner_of(host, pid):
    """The user that owns a process, or None: /proc/<pid> is readable without a privilege."""
    try:
        uid = os.stat(host.path("proc/%s" % pid)).st_uid
    except OSError:
        return None
    try:
        import pwd
        return pwd.getpwuid(uid).pw_name
    except (ImportError, KeyError):
        return str(uid)


def holders_part(host, listing):
    clients = smi_clients(listing)
    for client in clients:
        client["user"] = owner_of(host, client["pid"])
    daemons = []
    for directory in host.files("proc/[0-9]*"):
        name = read_text(os.path.join(directory, "comm"))
        if name in MPS_PROCESSES:
            pid = os.path.basename(directory)
            daemons.append({"pid": int(pid), "name": name, "user": owner_of(host, pid)})
    compute = [client for client in clients if "C" in (client.get("type") or "")]
    return {"clients": clients, "compute_clients": len(compute),
            "graphics_clients": sum("G" in (client.get("type") or "") for client in clients),
            "users": sorted({client["user"] for client in clients if client.get("user")}),
            "mps": sorted(daemons, key=lambda item: item["pid"]), "mps_daemon": any(
                item["name"] == MPS_PROCESSES[0] for item in daemons), "listing_read": listing is not None}


def disk_part(host, paths):
    found, seen = [], set()
    for path in ["/", os.path.expanduser("~"), os.getcwd()] + list(paths):
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        try:
            usage = shutil.disk_usage(real)
            found.append({"path": real, "total_bytes": usage.total, "free_bytes": usage.free})
        except OSError as error:
            found.append({"path": real, "problem": str(error)})
    return found


def container_part(host):
    runtimes, toolkit = {}, {}
    for name in RUNTIMES:
        path = host.which(name)
        if path:
            said = host.ask([name, "--version"])
            runtimes[name] = {"path": path, "version": (said or "").strip().splitlines()[0] if said else None}
    for name in NVIDIA_RUNTIME_TOOLS:
        path = host.which(name)
        if path:
            said = host.ask([name, "--version"]) if name != "nvidia-container-runtime" else None
            toolkit[name] = {"path": path, "version": (said or "").strip().splitlines()[0] if said else None}
    daemon = None
    try:
        settings = json.loads(host.text("etc/docker/daemon.json") or "null")
        if isinstance(settings, dict):
            daemon = {"default_runtime": settings.get("default-runtime"), "runtimes": sorted(settings.get("runtimes") or {})}
    except ValueError:
        daemon = {"problem": "/etc/docker/daemon.json is no JSON object"}
    groups = []
    try:
        import grp
        groups = sorted({grp.getgrgid(gid).gr_name for gid in os.getgroups()})
    except (ImportError, KeyError, OSError):
        pass
    return {"runtimes": runtimes, "names": sorted(runtimes), "nvidia_toolkit": toolkit, "docker_daemon": daemon,
            "user_in_docker_group": "docker" in groups if "docker" in runtimes else None}


def collect(host=None, paths=(), now=None):
    """Read the host once and return its host-preflight/v1 record. Nothing of the host is changed."""
    host = host or Host()
    listing = host.ask(["nvidia-smi", "-q"]) if host.which("nvidia-smi") else None
    facts = key_values(listing)
    gpus = gpu_part(host, listing) if listing is not None else []
    try:
        user = getpass.getuser()
    except (KeyError, OSError):
        user = None
    report = {
        "schema": SCHEMA, "tool_version": 1,
        "recorded_utc": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "changed": "nothing: every command of this tool is a query, and each is listed under commands",
        "host": host_part(host), "os": os_part(host),
        "driver": {"version": known(facts.get("Driver Version")) or (re.search(
            r"Kernel Module\s+(?:for \S+\s+)?([\d.]+)", host.text("proc/driver/nvidia/version") or "") or [None, None])[1],
                   "module": (host.text("proc/driver/nvidia/version") or "").splitlines()[:1] or None,
                   "nvidia_smi": host.which("nvidia-smi")},
        "cuda": cuda_part(host, facts), "tensorrt": tensorrt_part(host), "gpus": gpus,
        "gpu_summary": {"count": len(gpus), "names": sorted({gpu["name"] for gpu in gpus if gpu["name"]}),
                        "compute_capabilities": sorted({gpu["compute_capability"] for gpu in gpus
                                                        if gpu["compute_capability"]})},
        "mig": mig_part(host, listing, gpus) if listing is not None else {
            "capable": None, "capable_basis": "nvidia-smi is not on the path or did not answer", "modes": [], "by_gpu": [],
            "instances": [], "enabled": False},
        "disk": disk_part(host, paths), "container": container_part(host),
        "gpu_holders": holders_part(host, listing),
        "user": {"name": user, "uid": os.getuid() if hasattr(os, "getuid") else None,
                 "privileged": hasattr(os, "geteuid") and os.geteuid() == 0},
        "python": {"version": platform.python_version(), "executable": sys.executable},
    }
    report["commands"] = host.commands
    report["facts"] = facts_of(report)
    report["facts_sha256"] = hashlib.sha256(json.dumps(report["facts"], sort_keys=True, separators=(",", ":"))
                                            .encode("ascii", "backslashreplace")).hexdigest()
    return report


# ---------------------------------------------------------------- two records
def facts_of(report):
    """What a comparison reads of a record: one value per fact, None where the host did not say."""
    found = {}
    for name, keys in FACTS:
        value = report
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        found[name] = value
    return found


def check(report):
    if not isinstance(report, dict) or report.get("schema") != SCHEMA or not isinstance(report.get("host"), dict):
        raise PreflightError("this is no %s record" % SCHEMA)
    return report


def compare(report, reference):
    """What differs between a host and the reference host, and what follows for engines and artifacts."""
    mine, theirs = facts_of(check(report)), facts_of(check(reference))
    differences = [{"fact": name, "here": mine[name], "reference": theirs[name]} for name, _ in FACTS
                   if mine[name] != theirs[name]]
    unknown = [name for name in ENGINE_FACTS if not mine[name] or not theirs[name]]
    moved = [item["fact"] for item in differences if item["fact"] in ENGINE_FACTS]
    because = ["%s is %s here and %s on the reference host" % (item["fact"], json.dumps(item["here"]),
                                                               json.dumps(item["reference"]))
               for item in differences if item["fact"] in ENGINE_FACTS]
    because += ["%s is not known on %s" % (name, "this host" if not mine[name] else "the reference host")
                for name in unknown if name not in moved]
    rebuild = bool(moved or unknown)
    return {
        "schema": COMPARE_SCHEMA, "host": report["host"].get("hostname"), "reference": reference["host"].get("hostname"),
        "recorded_utc": report.get("recorded_utc"), "reference_recorded_utc": reference.get("recorded_utc"),
        "facts_sha256": report.get("facts_sha256"), "reference_facts_sha256": reference.get("facts_sha256"),
        "differences": differences,
        "engines": {"rebuild": "all" if rebuild else "none",
                    "because": because or ["TensorRT, the GPU and its compute capability are those of the reference host"],
                    "buildable_here": bool(mine["tensorrt"]),
                    "rule": "an engine is built on the GPU and by the TensorRT that run it"},
        "artifacts": {"refit": "none",
                      "because": "a frozen artifact is copied and verified by hash: no difference of a host fits a model "
                                 "again",
                      "rule": "the chain of a further host rebuilds what belongs to the host and never trains"},
        "mig": {"capable_here": report["mig"].get("capable"), "enabled_here": report["mig"].get("enabled"),
                "instances_here": len(report["mig"].get("instances") or [])},
        "gpu_held_here_by": report["gpu_holders"].get("users"),
        "compute_clients_here": report["gpu_holders"].get("compute_clients"),
    }


# ---------------------------------------------------------------- files and words
def load(path):
    try:
        with open(path, "r") as stream:
            return check(json.load(stream))
    except (OSError, ValueError) as error:
        raise PreflightError("cannot read %s: %s" % (path, error))


def write(value, path):
    """Write a record to a file that does not exist yet: a record is never overwritten."""
    if os.path.exists(path):
        raise PreflightError("%s already exists. A record is never overwritten: name another file with --output" % path)
    with open(path, "w") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n")


def said(value):
    """A fact as a person reads it: a query without an answer is null in the record and is named as such."""
    return "not reported" if value is None else value


def summary(report):
    """The lines that say what a record holds, for a person."""
    host, mig, holders = report["host"], report["mig"], report["gpu_holders"]
    gpus = ", ".join("%s (memory %s, compute capability %s)" % (said(gpu["name"]), said(gpu["memory_total"]),
                                                                said(gpu["compute_capability"]))
                     for gpu in report["gpus"]) or "none answered"
    free = "; ".join("%s %.1f GB free" % (item["path"], item["free_bytes"] / 1e9) for item in report["disk"]
                     if "free_bytes" in item)
    return [
        "host         %s: model %s, %s, %s CPUs" % (said(host["hostname"]), said(host["model"]), said(host["machine"]),
                                                    said(host["cpus"])),
        "os           %s, kernel %s" % (said(report["os"]["pretty_name"]), said(report["os"]["kernel"])),
        "driver       %s, serving CUDA %s" % (said(report["driver"]["version"]), said(report["cuda"]["served_by_driver"])),
        "cuda         toolkit %s (nvcc: %s)" % (said(report["cuda"]["toolkit_version"]), said(report["cuda"]["nvcc"])),
        ("tensorrt     %s, from %s" % (report["tensorrt"]["version"], said(report["tensorrt"]["version_from"]))
         if report["tensorrt"]["version"] else "tensorrt     not found by its headers, its packages or a wheel"),
        "gpu          " + gpus,
        "mig          capable: %s (%s); mode %s; %d instance(s)" % (
            said(mig["capable"]), said(mig["capable_basis"]),
            ", ".join(mode or "not reported" for mode in mig["modes"]) or "none", len(mig["instances"])),
        "disk         " + (free or "not read"),
        "container    %s; NVIDIA toolkit: %s" % (", ".join(report["container"]["names"]) or "no runtime on the path",
                                                 ", ".join(sorted(report["container"]["nvidia_toolkit"])) or "none"),
        "gpu holders  %d compute and %d graphics client(s) of %s; MPS daemon: %s" % (
            holders["compute_clients"], holders["graphics_clients"], ", ".join(holders["users"]) or "no user",
            "runs" if holders["mps_daemon"] else "does not run"),
        "facts        %s" % report["facts_sha256"][:16]]


def compared(found):
    lines = ["%s against the reference host %s: %d difference(s)" % (found["host"], found["reference"],
                                                                     len(found["differences"]))]
    lines += ["  %-20s here %s, reference %s" % (item["fact"], json.dumps(item["here"]), json.dumps(item["reference"]))
              for item in found["differences"]]
    lines.append("engines      rebuild %s: %s" % (found["engines"]["rebuild"], "; ".join(found["engines"]["because"])))
    lines.append("artifacts    refit %s: %s" % (found["artifacts"]["refit"], found["artifacts"]["because"]))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command")
    record = commands.add_parser("record", help="read this host and write its record (the default)")
    for target in (parser, record):
        target.add_argument("--output", default=DEFAULT_OUTPUT, help="default: %s in this directory" % DEFAULT_OUTPUT)
        target.add_argument("--path", action="append", default=[], metavar="DIR",
                            help="a directory whose free space is read as well; may be repeated")
    beside = commands.add_parser("compare", help="lay a record beside that of the reference host")
    beside.add_argument("--reference", required=True)
    beside.add_argument("report")
    beside.add_argument("--output", default=None, help="write the comparison to this new file as well")
    shown = commands.add_parser("show", help="print what a record holds")
    shown.add_argument("report")
    args = parser.parse_args(argv)
    try:
        if args.command == "compare":
            found = compare(load(args.report), load(args.reference))
            if args.output:
                write(found, args.output)
            print("\n".join(compared(found)))
            return 0
        if args.command == "show":
            print("\n".join(summary(load(args.report))))
            return 0
        if os.path.exists(args.output):
            raise PreflightError("%s already exists. A record is never overwritten: name another file with --output"
                                 % args.output)
        report = collect(paths=args.path)
        write(report, args.output)
    except PreflightError as error:
        print("host_preflight: %s" % error, file=sys.stderr)
        return 2
    print("\n".join(summary(report)))
    print("host_preflight: nothing of this host was changed. %d queries were made, and the record is %s"
          % (len(report["commands"]), args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
