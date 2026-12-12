#!/usr/bin/env python3
"""Carry the accepted builds to a further host and prove them there: the short chain (Sprint 0.4, implementation index I-12).

The reference host hands on what a host cannot build for itself, by hash. The further host runs an
ordered list of gates, stops at the first that fails and resumes there, and writes host_chain.json:
the verdict of every gate, what was rebuilt and what was copied, and every difference from the
reference host. The list is a file, experiments/infocom_ws/hosts/chain.json, and a host is a
profile, configs/hosts/<hostname>.json. Nothing here names a host, an address or a path of one.

  On the reference host:
    python scripts/host_chain.py carry                  stage what is copied, with its record, and print
                                                        the one command that sends it
  On the further host:
    python scripts/host_chain.py plan                   the profile, the list and every overlay, resolved.
                                                        Launches nothing and writes nothing
    python scripts/host_chain.py run                    run the chain from its first gate that has not
                                                        passed; stop at the first that fails
    python scripts/host_chain.py status                 the verdict of every gate so far
    python scripts/host_chain.py engines [--write]      the engines that this host built beside those the
                                                        protocol draft holds for it; --write fills the draft
    python scripts/host_chain.py record                 write host_chain.json again from what the chain kept

A gate is a list of steps. A step is a command of the tree, run as it is, which passes with
status 0 and, where it names one, with the grade of its accepted driver; or an action of this
tool: carried, facts, packages, place, scores, templates, engines, verdict. A driver that reads
a frozen configuration is given an overlay of it: the frozen file with the values of the host
profile in place of its own, written into the attempt and recorded with every key it changed.
No frozen file, no driver and no gate of the tree is edited.

The chain fits no model. The frozen artifacts of the reference host are copied, verified against
the record of the carry and against the hashes of the protocol draft, and scored on the windows
that this host replayed, beside the scores that the reference host kept.

The chain directory is results/runs/i12-chain-<host>, and a second call resumes in it. Every
attempt of a gate is a new directory: evidence is never overwritten. The tool holds the host by
rule G5 while a gate that launches runs. ASCII only.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import host_chain as hc  # noqa: E402
from ocudu_cuda_isac.evaluation.host_chain import HostChainError  # noqa: E402

LIST = "experiments/infocom_ws/hosts/chain.json"
PROFILES = "configs/hosts"
PROTOCOL = "experiments/infocom_ws/protocol.json"
CONTROLS_STUDY = "experiments/infocom_ws/matrix/controls.json"
RUNS = "results/runs"
CARRY_PREFIX, CHAIN_PREFIX = "i12-carry-", "i12-chain-"
CARRY_FILE, STATE_FILE, RECORD_FILE, SCORES_FILE = "carry.json", "chain_state.json", "host_chain.json", "host_scores.json"
MATRIX_INDEX, CONTROLS_INDEX = "I-06", "I-06.5"
# A recorded path of a run: an absolute path that leads into results/runs or into data/episodes of a checkout.
RECORDED = re.compile(r"(/[^\"\\\s,';]*?)/(results/runs|data/episodes)/([^\"\\\s,';]+)")
SCANNED_BYTES = 4 * 1024 * 1024
RECEIPTS = {"receiver": "isac-native.json", "patched_receiver": "isac-native.json", "adapter": "isac-adapter.json",
            "o3_adapter": "isac-adapter.json", "core": "isac-core.json", "du": "isac-du.json"}
BUILDS = {"adapter": "build/ocudu-adapter", "o3_adapter": "build/ocudu-adapter-o3", "core": "build/sense-core",
          "du": "build/ocudu-du-o3"}
# A receipt binds the bytes of the builds of one host. The accepted driver of Sprint 4.1 compares the adapter
# receipt that it finds in the run of Sprint 3.5 with the adapter of the host it runs on, tool by tool.
HOST_RECEIPTS = ("adapter-receipt.json", "o3-adapter-receipt.json", "du-receipt.json", "isac-core.json")
VERDICT_NOTE = ("NOTE  The line below is the verdict line of the gate of Sprint {sprint}, in the words of that gate. It is "
                "written here by scripts/host_chain.py and not by the gate script: {reason} What ran on this host is "
                "above: the accepted driver of the sprint, on an overlay of its frozen configuration, with the grade it "
                "wrote. The host is {host}, {device}; it is no DGX Spark, and host_chain.json of this host says so. "
                "Read by: {reads}.")


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, value, sort_keys=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=sort_keys) + "\n", encoding="ascii")
    return path


def write_new(path, value):
    """A record is never overwritten."""
    if Path(path).exists():
        raise HostChainError(f"{path} already exists. Evidence is never overwritten.")
    return write_json(path, value)


def read_json(path, what="the file"):
    return hc.load_json(path, what)


def shown(path, root):
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


class Site:
    """What the tool asks of the machine. A unit case answers through a double of this class."""

    def node(self):
        return platform.node()

    def online(self):
        try:
            return len(hc.parse_cpus(Path("/sys/devices/system/cpu/online").read_text().strip()))
        except (OSError, HostChainError):
            return os.cpu_count()

    def now(self):
        return utc_now()

    def clock(self):
        return time.monotonic()

    def python(self, root):
        found = Path(root) / "isac" / "bin" / "python"
        return str(found) if found.is_file() else sys.executable

    def git(self, root, *words):
        if not (Path(root) / ".git").exists():
            return None
        done = subprocess.run(["git", "-C", str(root), *words], capture_output=True, text=True, check=False)
        return done.stdout.strip() if done.returncode == 0 else None

    def commit(self, root):
        return self.git(root, "rev-parse", "HEAD")

    def changed(self, root):
        """The lines of git status --short: empty for a committed tree, None without Git metadata."""
        found = self.git(root, "status", "--short")
        return None if found is None else [line for line in found.splitlines() if line.strip()]

    def run(self, command, log, env=None, timeout=None, cwd=None):
        """Run one command with its output in a log. Returns its status, 124 where it was stopped."""
        log = Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as stream:
            stream.write((" ".join(str(word) for word in command) + "\n").encode("ascii", "replace"))
            stream.flush()
            try:
                # No step of a chain asks a question: a tool that would ask for a password finds no terminal input.
                return subprocess.run([str(word) for word in command], stdin=subprocess.DEVNULL, stdout=stream,
                                      stderr=subprocess.STDOUT, cwd=cwd, env=env, timeout=timeout,
                                      check=False).returncode
            except subprocess.TimeoutExpired:
                stream.write(f"stopped after {timeout} s\n".encode("ascii"))
                return 124
            except OSError as error:
                stream.write(f"could not be started: {error}\n".encode("ascii", "replace"))
                return 127

    def hold(self, root, run_id, log):
        return self.run([self.python(root), Path(root) / "scripts" / "demo_guard.py", "lock", "--hold", run_id, "--pid",
                         str(os.getpid())], log, cwd=root) == 0

    def release(self, root, log):
        self.run([self.python(root), Path(root) / "scripts" / "demo_guard.py", "lock", "--release", "--pid",
                  str(os.getpid())], log, cwd=root)

    def preflight(self, paths=()):
        import host_preflight
        return host_preflight.collect(paths=list(paths))

    def compare_preflight(self, report, reference):
        import host_preflight
        return host_preflight.compare(report, reference)

    def freeze(self, root):
        done = subprocess.run([self.python(root), "-m", "pip", "freeze", "--all"], capture_output=True, text=True,
                              check=False)
        return done.stdout if done.returncode == 0 else None

    def matrix_plan(self, root):
        """The first 16 digits of the plan of the job of I-06 as this tree and this host resolve it."""
        import stage_matrix
        plan, _, _ = stage_matrix.resolve()
        return plan["sha256"][:16]

    def template_scores(self, samples, templates, sha256):
        """The three statistics of copied templates on the windows of a sample set: (windows, statistics, nearest)."""
        from ocudu_cuda_isac.sensing import cusense
        from ocudu_cuda_isac.sensing import template_control as control
        manifest, held = control.open_templates(templates, sha256)
        found = cusense.read_samples(samples)
        scores, nearest = control.score(found.means, found.counts, held, manifest["delay"]["bin"])
        return [row["window"] for row in found.rows], scores, nearest


# ---------------------------------------------------------------- what a host is given
def load_profile(root, site, path=None, check_host=True):
    path = Path(path) if path else Path(root) / PROFILES / f"{site.node()}.json"
    if not path.is_file():
        raise HostChainError(f"this host, {site.node()}, has no profile: {shown(path, root)} does not exist. A host is a "
                             f"profile under {PROFILES}/, named by what hostname prints")
    profile = read_json(path, "the profile")
    hc.check_profile(profile, site.online() if check_host else None, site.node() if check_host else None)
    return profile, path


def load_list(root, path=None):
    path = Path(path) if path else Path(root) / LIST
    return hc.check_list(read_json(path, "the list of the chain")), path


def matrix_names(root):
    """The directory names of the two kept jobs that the study of I-06.5 leads to: (the job of I-06, its plan)."""
    job_of = read_json(Path(root) / CONTROLS_STUDY, "the study that names the job of I-06")["job_of"]
    return f"i06-matrix-{job_of['plan_sha256_16']}", job_of["plan_sha256_16"]


def receipt_facts(root, profile):
    """What the receipts of the builds of a host say of its toolchain, flat, so that two hosts are compared by name."""
    root, made = Path(root), {}
    builds = dict(BUILDS, receiver=profile["receiver"]["build"], patched_receiver=profile["receiver"]["patched_build"])
    for name, directory in sorted(builds.items()):
        path = root / directory / RECEIPTS[name]
        try:
            receipt = json.loads(path.read_text())
        except (OSError, ValueError):
            made[f"{name}.receipt"] = None
            continue
        made[f"{name}.receipt"] = "present"
        if name in ("receiver", "patched_receiver"):
            tools = receipt.get("toolchain") or {}
            made.update({f"{name}.machine": receipt.get("machine"), f"{name}.cuda_architecture": receipt.get("cuda_arch"),
                         f"{name}.cpu_target": receipt.get("cpu_target"), f"{name}.commit": receipt.get("commit"),
                         f"{name}.cxx": {key: (tools.get("cxx") or {}).get(key) for key in ("id", "version")},
                         f"{name}.cuda_compiler": {key: (tools.get("cuda") or {}).get(key) for key in ("id", "version")}})
        elif name == "core":
            tools, tensorrt = receipt.get("toolchain") or {}, receipt.get("tensorrt") or {}
            made.update({"core.device": receipt.get("device"), "core.cuda_architectures": receipt.get("cuda_architectures"),
                         "core.cxx_compiler": tools.get("cxx_compiler"), "core.cuda_compiler": tools.get("cuda_compiler"),
                         "core.tensorrt.version": tensorrt.get("version"), "core.tensorrt.origin": tensorrt.get("origin"),
                         "core.sources_sha256": receipt.get("sources_sha256"),
                         "core.gpu": {key: (receipt.get("gpu") or {}).get(key) for key in ("name", "compute_capability",
                                                                                       "driver")}})
        else:
            made.update({f"{name}.sources_sha256": receipt.get("sources_sha256"),
                         f"{name}.patch": (receipt.get("patch") or {}).get("series_sha256")})
    return made


# ---------------------------------------------------------------- the carry, on the reference host
def newest_accepted(root, pattern, sprint):
    """The newest run under results/runs that holds the accepted verdict of a sprint without a failed line, or None."""
    found = None
    for candidate in sorted((Path(root) / RUNS).glob(pattern)):
        try:
            text = (candidate / "summary.txt").read_text(errors="replace")
        except OSError:
            continue
        if f"Sprint {sprint}: ACCEPTED on this " in text and "\nFAIL  " not in "\n" + text:
            found = candidate
    return found


def files_under(path, skip=()):
    """Every file under a path, or the path itself where it is a file. Links are not followed out of the tree."""
    path = Path(path)
    if path.is_file():
        return [path]
    made = []
    for directory, names, files in os.walk(path):
        names[:] = sorted(name for name in names if ".interrupted-" not in name)
        for name in sorted(files):
            if not any(name.endswith(suffix) for suffix in skip):
                made.append(Path(directory) / name)
    return made


def recorded_paths(path, root):
    """The paths of this checkout that a JSON file records by their absolute form: [(prefix, kind, the path)]."""
    path = Path(path)
    if path.suffix != ".json" or path.stat().st_size > SCANNED_BYTES:
        return []
    made, real_root = [], os.path.realpath(root)
    text = path.read_text(encoding="utf-8", errors="replace")
    for match in RECORDED.finditer(text):
        prefix, kind, rest = match[1], match[2], match[3].rstrip(".:)]}")
        if os.path.realpath(prefix) != real_root:
            continue
        made.append((prefix, kind, Path(root) / kind / rest))
    return made


def gather(root, starts, say=print):
    """The closure of what some runs name: every recorded path under results/runs, and what those name in turn.

    A run directory holds one directory for each driver that wrote into it. A record that names
    a path inside such a directory is given the whole of it, since a driver reads its control by
    more than the one file that a record names, and the files that lie directly in the run, its
    summary among them. A record that names a run is given the run. The receipts of the builds
    of this host that lie in those runs are left out and named: a receipt binds the bytes of a
    host's builds, and a driver that finds one in its control compares it with the builds of the
    host it runs on. Returns (the files to copy in place, the prefixes that the records name the
    checkout by, the episode sets that they name under data/episodes, the paths that are named
    and absent, the receipts that were left out).
    """
    root = Path(root)
    base = root.resolve()
    runs = (root / RUNS).resolve()
    files, prefixes, sets, absent, queue, seen, left = {}, set(), set(), set(), list(starts), set(), set()
    while queue:
        item = Path(queue.pop())
        try:
            parts = item.resolve().relative_to(runs).parts
        except (OSError, ValueError):
            continue
        if not parts:
            continue
        wanted = [runs / parts[0]] if len(parts) == 1 else \
            [runs / parts[0] / parts[1]] + [path for path in (runs / parts[0]).glob("*") if path.is_file()]
        if not (runs / Path(*parts)).exists():
            absent.add(str(Path(RUNS, *parts)))
        for real in wanted:
            if real in seen:
                continue
            seen.add(real)
            if not real.exists():
                continue
            for found in files_under(real):
                name = str(found.resolve().relative_to(base))
                if name in files:
                    continue
                if found.name in HOST_RECEIPTS:
                    left.add(name)
                    continue
                files[name] = found
                for prefix, kind, named in recorded_paths(found, root):
                    prefixes.add(prefix)
                    if kind == "data/episodes":
                        sets.add("/".join(Path(named).relative_to(root).parts[:3]))
                    else:
                        queue.append(named)
    return files, prefixes, sets, absent, left


def controls_job(root, plan16, named=None):
    """The kept job of I-06.5 that reads the job of I-06 of a plan: the complete one, the newest where several are."""
    root = Path(root)
    if named:
        return Path(named)
    found = []
    for job in sorted((root / RUNS).glob("i06-controls-*/job.json")):
        try:
            plan = json.loads(job.read_text()).get("plan") or {}
        except (OSError, ValueError):
            continue
        if plan.get("mode") == "matrix" and str((plan.get("source") or {}).get("plan_sha256", "")).startswith(plan16) \
                and all((job.parent / name / "stage_controls.json").is_file() for name in plan.get("cells", {})):
            found.append(job.parent)
    if not found:
        raise HostChainError(f"this host holds no complete job of {CONTROLS_INDEX} on the job of {MATRIX_INDEX} of the "
                             f"plan {plan16} under {RUNS}/i06-controls-*: name it with --controls-job")
    return max(found, key=lambda path: (path / "job.json").stat().st_mtime)


def reference_files(job, kind):
    """The files of a kept job that are copied as the reference: its records, its artifacts and its scores. No log."""
    job, made = Path(job), {}
    plan = (json.loads((job / "job.json").read_text()).get("plan") or {})
    made["job.json"] = job / "job.json"
    names = {"matrix": ("replay.json", "fits.json", "runtime_parity.json", "domain_matrix.json", "model_registry.json",
                        "split.json"),
             "controls": ("heads.json", "scores.json", "control.json", "stage_controls.json", "controls_registry.json",
                          "stage_fidelity.json", "fit_spread.json")}[kind]
    trees = {"matrix": ("fits", "scores"), "controls": ("fits", "scores", "templates")}[kind]
    for cell in sorted(plan.get("cells", {})):
        for name in names:
            if not (job / cell / name).is_file():
                raise HostChainError(f"the kept job {job.name} holds no {cell}/{name}: it is not complete")
            made[f"{cell}/{name}"] = job / cell / name
        for tree in trees:
            for found in files_under(job / cell / tree, skip=(".log",)):
                made[str(found.relative_to(job))] = found
    return made, sorted(plan.get("cells", {}))


def stage(source, destination):
    """One file of a carry in its staging tree: a hard link where the file system gives one, a copy otherwise."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def make_carry(root, site, profile, output=None, s36_run=None, controls=None, limit_gb=40.0, dry_run=False, say=print):
    """Stage what the reference host hands on and write its record. Returns the directory, or None for a dry run."""
    root = Path(root)
    if profile["role"] != "reference":
        raise HostChainError(f"a carry is made on the reference host, and the profile of {profile['host']} has the role "
                             f"{profile['role']}")
    stamp = site.now().replace("-", "").replace(":", "")
    carry_id = f"{CARRY_PREFIX}{profile['host']}-{stamp}"
    out = Path(output) if output else root / RUNS / carry_id
    carry_id = out.name
    if out.exists():
        raise HostChainError(f"{shown(out, root)} already exists. A carry is never overwritten.")
    # The controls of the demonstration: the artifact of Sprint 3.5 that the accepted Sprint 3.6 run was built from.
    run36 = Path(s36_run) if s36_run else newest_accepted(root, "s36-*", "3.6")
    if run36 is None or not (run36 / "sense_core" / "manifest.json").is_file():
        raise HostChainError(f"this host holds no accepted Sprint 3.6 run with its manifest under {RUNS}/s36-*: name it "
                             "with --s36-run")
    run35 = Path(read_json(run36 / "sense_core" / "manifest.json", "the manifest of the Sprint 3.6 run")["s35_run"])
    run35 = run35 if run35.is_absolute() else root / run35
    if not (run35 / "cusense_frontend" / "recover.json").is_file():
        raise HostChainError(f"the Sprint 3.5 run {run35} that {run36.name} names holds no frozen artifact")
    # The two kept jobs, and the reference entries whose transmit grids the replay of the first one bound.
    matrix_name, plan16 = matrix_names(root)
    matrix = root / RUNS / matrix_name
    if not (matrix / "job.json").is_file():
        raise HostChainError(f"this host holds no kept job of {MATRIX_INDEX} at {RUNS}/{matrix_name}")
    kept, cells = {}, []
    kept["matrix"], cells = reference_files(matrix, "matrix")
    controls = controls_job(root, plan16, controls)
    kept["controls"], _ = reference_files(controls, "controls")
    entries = {}
    for cell in cells:
        entry = read_json(matrix / cell / "replay.json", "the record of the replay")["reference_entry"]
        entry = Path(entry) if Path(entry).is_absolute() else root / entry
        if not (entry / "manifest.json").is_file():
            raise HostChainError(f"the reference entry {entry} of {cell}, which the job of {MATRIX_INDEX} bound, is absent")
        entries[cell] = entry
    starts = [run35] + [entry.parent.parent for entry in entries.values()]
    say(f"host_chain: following what {run35.name} and {len(entries)} reference entries name under {RUNS}")
    files, prefixes, sets, absent, left = gather(root, starts, say)
    reference = f"{RUNS}/{carry_id}/reference"
    for kind, name in (("matrix", matrix_name), ("controls", controls.name)):
        for relative, source in kept[kind].items():
            files[f"{reference}/{name}/{relative}"] = source
    for relative in ("summary.txt", "sense_core/manifest.json", "sense_core/grade.json", "sense_core/runtime_parity.json",
                     "sense_core/runtime_latency.json", "sense_core/engine/engine/engine.json", "isac-core.json"):
        if (run36 / relative).is_file():
            files[f"{reference}/{run36.name}/{relative}"] = run36 / relative
    total = sum(path.stat().st_size for path in files.values())
    by_run = {}
    for name, path in files.items():
        parts = Path(name).parts
        by_run[parts[2]] = by_run.get(parts[2], 0) + path.stat().st_size
    for name, size in sorted(by_run.items(), key=lambda item: -item[1])[:12]:
        say(f"  {size / 1e6:12.1f} MB  {RUNS}/{name}")
    say(f"host_chain: {len(files)} files, {total / 1e9:.2f} GB, of {len(by_run)} directories under {RUNS}; "
        f"{len(absent)} named path(s) are absent on this host and are not copied; {len(left)} receipt(s) of the builds "
        "of this host are left out")
    if total > limit_gb * 1e9:
        raise HostChainError(f"the carry holds {total / 1e9:.1f} GB, more than the {limit_gb:g} GB that --limit-gb allows: "
                             "the largest directories are listed above")
    keys = {"s35_run": f"{RUNS}/{run35.resolve().relative_to((root / RUNS).resolve())}",
            "s36_reference": f"{reference}/{run36.name}",
            "matrix_reference": f"{reference}/{matrix_name}", "controls_reference": f"{reference}/{controls.name}",
            "matrix_job": f"{RUNS}/{matrix_name}", "host_facts": f"{reference}/host"}
    for cell, entry in entries.items():
        keys[f"reference_entry.{cell}"] = str(entry.resolve().relative_to(root.resolve()))
        keys[f"reference_run.{cell}"] = str(entry.parent.parent.parent.resolve().relative_to(root.resolve()))
    if dry_run:
        say("host_chain: a dry run stages nothing and writes nothing")
        return None
    tree = out / "tree"
    listed = {}
    for name, source in sorted(files.items()):
        stage(source, tree / name)
        listed[name] = (source.stat().st_size, hc.digest(source))
    # What this host says of itself, for the differences that the further host lists.
    facts = {"host": profile["host"], "commit": site.commit(root), "profile": profile,
             "receipts": receipt_facts(root, profile), "recorded_utc": site.now()}
    host_dir = tree / reference / "host"
    write_json(host_dir / "facts.json", facts)
    write_json(host_dir / "host_preflight.json", site.preflight([str(root)]))
    (host_dir / "pip-freeze.txt").write_text(site.freeze(root) or "", encoding="ascii", errors="replace")
    for name in ("facts.json", "host_preflight.json", "pip-freeze.txt"):
        listed[f"{reference}/host/{name}"] = ((host_dir / name).stat().st_size, hc.digest(host_dir / name))
    manifest = hc.carry_manifest(profile["host"], site.commit(root), listed, keys, prefixes,
                                 {"data_sets": sorted(sets), "absent": sorted(absent), "left_out": sorted(left),
                                  "cells": cells,
                                  "matrix_plan_16": plan16, "controls_job": controls.name, "s36_run": run36.name,
                                  "s35_run": run35.name}, site.now())
    write_json(tree / RUNS / carry_id / CARRY_FILE, manifest)
    write_json(out / CARRY_FILE, manifest)
    say(f"host_chain: the carry {carry_id} holds {len(listed)} files and {manifest['bytes'] / 1e9:.2f} GB, record "
        f"{manifest['sha256'][:16]}")
    say("host_chain: send it with one command, from this directory, to the checkout of the further host:")
    say(f"  rsync -aH --info=progress2 {shown(tree, root)}/ USER@HOST:PATH-OF-ITS-CHECKOUT/")
    say(f"host_chain: the records name this checkout as {', '.join(sorted(prefixes)) or 'no absolute path'}: on the "
        "further host each of these paths is a link to its checkout before the chain runs (make relink FROM=PATH)")
    return out


# ---------------------------------------------------------------- the chain, on the further host
class Chain:
    """One chain on one host: its profile, its list, its directory and its carry."""

    def __init__(self, root, site, profile, listing, directory, carry=None, jobs=None, trial=False, say=print):
        self.root, self.site, self.profile, self.listing = Path(root), site, profile, listing
        self.directory, self.jobs, self.trial, self.say = Path(directory), jobs, trial, say
        self.carry_dir = Path(carry) if carry else None
        self.state_path = self.directory / STATE_FILE
        self.state = read_json(self.state_path, "the state of the chain") if self.state_path.is_file() \
            else hc.new_state(profile["host"], hc.sha256_of(listing))
        if self.state.get("host") != profile["host"]:
            raise HostChainError(f"{shown(self.directory, self.root)} holds the chain of {self.state.get('host')}, and "
                                 f"this host is {profile['host']}")
        self._manifest = None

    # ---- what a step may name
    def find_carry(self):
        if self.carry_dir is None:
            found = sorted((self.root / RUNS).glob(f"{CARRY_PREFIX}*/{CARRY_FILE}"),
                           key=lambda path: path.stat().st_mtime)
            if not found:
                raise HostChainError(f"this host holds no carry under {RUNS}/{CARRY_PREFIX}*: make one on the reference "
                                     "host with 'python scripts/host_chain.py carry' and send it, or name it with --carry")
            self.carry_dir = found[-1].parent
        return self.carry_dir

    def manifest(self):
        if self._manifest is None:
            self._manifest = hc.check_carry(read_json(self.find_carry() / CARRY_FILE, "the record of the carry"))
        return self._manifest

    def gate_of(self, name):
        return next(gate for gate in self.listing["gates"] if gate["id"] == name)

    def values(self, attempt):
        """What fills the placeholders of a word: a function of the name and its argument."""
        def value(name, argument):
            if name == "python":
                return self.site.python(self.root)
            if name == "root":
                return str(self.root)
            if name == "jobs":
                return str(self.jobs or min(32, self.site.online() or 4))
            if name == "gate":
                return str(attempt)
            if name == "chain":
                return str(self.directory)
            if name == "host":
                return self.profile["host"]
            if name == "carry":
                return str(self.find_carry())
            if name == "profile":
                return str(hc.profile_value(self.profile, argument))
            if name == "overlay":
                return str(Path(attempt) / "overlays" / f"{argument}.json")
            if name == "carried":
                keys = self.manifest()["keys"]
                if argument not in keys:
                    raise HostChainError(f"the carry names no {argument}: it holds {', '.join(sorted(keys))}")
                return str(self.root / keys[argument])
            if name == "passed":
                found = hc.passed_attempt(self.state, self.gate_of(argument))
                if found is None:
                    raise HostChainError(f"the gate {argument} has not passed")
                return str(self.root / found["directory"])
            raise HostChainError(f"nothing fills {{{name}}}")
        return value

    def environment(self, extra=None):
        # No PYTHONPATH: scripts/verify_environment.py reads the receipt of pip, and a source tree ahead of the
        # environment shadows it. The drivers and the tools put src on their own path, as under scripts/ws_gate.sh.
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        venv = self.root / "isac"
        env.update(VIRTUAL_ENV=str(venv), PATH=str(venv / "bin") + os.pathsep + env.get("PATH", ""))
        env.update(extra or {})
        return env

    # ---- one attempt of one gate
    def attempt(self, gate, number):
        directory = self.directory / "gates" / f"{gate['id']}.{number}"
        if directory.exists():
            raise HostChainError(f"{shown(directory, self.root)} already exists. Evidence is never overwritten.")
        directory.mkdir(parents=True)
        changed = self.site.changed(self.root)
        made = {"directory": shown(directory, self.root), "began_utc": self.site.now(), "commit": self.site.commit(self.root),
                "committed": None if changed is None else not changed, "steps": [], "overlays": [], "facts": {}}
        began, held = self.site.clock(), False
        try:
            if gate["holds_host"]:
                held = self.site.hold(self.root, f"{self.directory.name}-{gate['id']}", directory / "lock.log")
                if not held:
                    made.update(passed=False, reason="the host is not free: a deployment of the demonstration, an MPS "
                                                     "client or another run of the study holds it (lock.log)")
                    return made
            values = self.values(directory)
            for step in gate["steps"]:
                started = self.site.clock()
                try:
                    ok, said, facts = self.step(gate, step, directory, values, made)
                except (HostChainError, OSError, ValueError, KeyError, TypeError) as error:
                    ok, said, facts = False, f"{type(error).__name__}: {error}", {}
                made["steps"].append({"label": step["label"], "passed": ok, "said": said, "log": f"{step['log']}.log",
                                      "seconds": round(self.site.clock() - started, 3)})
                for name, value in (facts or {}).items():
                    if name == "scores":
                        made["facts"].setdefault(name, {}).update(value)
                    elif name == "verdict_lines":
                        made["facts"].setdefault(name, []).extend(value)
                    else:
                        made["facts"][name] = value
                self.say(f"  {'PASS' if ok else 'FAIL'}  {gate['id']}: {step['label']}: {said}")
                if not ok:
                    made.update(passed=False, reason=f"{step['label']}: {said} ({made['directory']}/{step['log']}.log)")
                    return made
            made.update(passed=True, reason=f"{len(gate['steps'])} step(s)")
            return made
        finally:
            if held:
                self.site.release(self.root, directory / "lock.log")
            made["seconds"] = round(self.site.clock() - began, 3)
            write_json(directory / "attempt.json", dict(made, gate=gate, number=number))

    def step(self, gate, step, directory, values, made):
        if "action" in step:
            return getattr(self, f"action_{step['action']}")(gate, step, directory, values)
        if "overlay" in step:
            made["overlays"].append(self.write_overlay(step["overlay"], directory, values))
        command = [hc.fill(word, values) for word in step["command"]]
        env = self.environment({key: hc.fill(str(value), values) for key, value in (step.get("env") or {}).items()})
        status = self.site.run(command, directory / f"{step['log']}.log", env, step.get("timeout_s"), self.root)
        if status not in step.get("accept_status", [0]):
            if step.get("optional"):
                return True, f"ended with status {status}, which is recorded and decides nothing", {}
            return False, f"ended with status {status}", {}
        said = f"status {status}"
        if step.get("grade"):
            path = Path(hc.fill(step["grade"], values))
            try:
                grade = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                return False, f"its driver left no readable grade at {shown(path, self.root)}: {error}", {}
            ok, said = hc.grade_passed(grade, step.get("hardware_gate", "closed"))
            if not ok:
                failed = [f"{item.get('case')} {item.get('check')}: {str(item.get('detail'))[:200]}"
                          for item in grade.get("results", []) if not item.get("passed")][:3]
                return False, said + ("; " + "; ".join(failed) if failed else ""), {}
        return True, said, {}

    def write_overlay(self, item, directory, values):
        source = self.root / item["of"]
        frozen = read_json(source, "the frozen configuration")
        made, changes = hc.overlay(frozen, item["set"], self.profile, lambda word: hc.fill(word, values))
        # In the order of the keys of the frozen file: a driver may read an order as part of what is declared, as
        # the driver of I-11 reads its launches in the order of the registry.
        path = directory / "overlays" / f"{item['name']}.json"
        if path.exists():
            raise HostChainError(f"{path} already exists. Evidence is never overwritten.")
        write_json(path, made, sort_keys=False)
        return hc.overlay_record(item["name"], item["of"], hc.digest(source), hc.digest(path), changes)

    def action_verdict(self, gate, step, directory, values):
        """The summary of an accepted driver run by this chain, in the form that later drivers read.

        The drivers of Sprints 4.1 and later, and those of I-04, I-05 and I-11, find the run of
        Sprint 3.6 by the verdict line of its gate, which they read by its text. That gate cannot
        close on a host whose GPU is not the one its frozen configuration names. The line is
        therefore written here, after the driver of the sprint passed on its overlay, under a
        NOTE that says who wrote it and why. It is the one line of a chain that a gate script of
        the tree did not write, and the record of the host lists it.
        """
        item = step["with"]
        lines = [f"Short chain of {hc.INDEX} on {self.profile['host']}, {self.site.now()}: the gate {gate['id']}",
                 f"commit {self.site.commit(self.root)}"]
        for grade in sorted(Path(directory).glob("*/grade.txt")):
            lines += [line for line in grade.read_text(encoding="utf-8", errors="replace").splitlines()
                      if line[:6] in ("PASS  ", "FAIL  ", "NOTE  ")]
        if any(line.startswith("FAIL  ") for line in lines) or not any(line.startswith("PASS  ") for line in lines):
            return False, "the driver of this gate left no grade without a failed line: no verdict is written", {}
        lines.append(VERDICT_NOTE.format(sprint=item["sprint"], reason=item["reason"], host=self.profile["host"],
                                         device=self.profile["gpu"]["name"], reads=item["reads"]))
        lines.append(f"Sprint {item['sprint']}: ACCEPTED on this DGX Spark")
        path = Path(directory) / "summary.txt"
        if path.exists():
            raise HostChainError(f"{shown(path, self.root)} already exists. Evidence is never overwritten.")
        path.write_text("\n".join(lines) + "\n", encoding="ascii", errors="backslashreplace")
        return True, f"summary.txt holds the lines of the driver and the verdict line of Sprint {item['sprint']}", \
            {"verdict_lines": [{"gate": gate["id"], "sprint": item["sprint"], "file": shown(path, self.root),
                                "written_by": "scripts/host_chain.py", "reason": item["reason"], "reads": item["reads"]}]}

    # ---- the actions of this tool
    def action_carried(self, gate, step, directory, values):
        """The carry against its record, before anything is replayed, and the paths that its records name."""
        carry, manifest = self.find_carry(), self.manifest()
        problems = hc.verify_files(self.root, manifest["files"])
        write_json(Path(directory) / "carry-problems.json", problems)
        if problems:
            return False, (f"{len(problems)} of {len(manifest['files'])} files of the carry {carry.name} are refused: "
                           + "; ".join(problems[:3])), {}
        unresolved = [prefix for prefix in manifest["recorded_roots"]
                      if os.path.realpath(prefix) != os.path.realpath(self.root)]
        if unresolved:
            return False, ("the records of the carry name the checkout of the reference host as "
                           + ", ".join(unresolved) + ", and that path is not this checkout. Leave a link there: "
                           + "; ".join(f"sudo mkdir -p {Path(prefix).parent} && sudo ln -s {self.root} {prefix}"
                                       for prefix in unresolved)), {}
        missing = [name for name in manifest["reference"].get("data_sets", []) if not (self.root / name).is_dir()]
        if missing:
            return False, f"the carried runs read the episode set {missing[0]}, which this host does not hold", {}
        # The frozen artifacts by the hashes of the protocol draft, which the tree holds.
        protocol = read_json(self.root / PROTOCOL, "the protocol draft")
        held = {}
        for cell in manifest["reference"]["cells"]:
            registry = read_json(self.root / manifest["keys"]["matrix_reference"] / cell / "model_registry.json")
            held.update({item["id"]: item["artifact_sha256"] for item in registry["artifacts"]})
            registry = read_json(self.root / manifest["keys"]["controls_reference"] / cell / "controls_registry.json")
            held.update({item["id"]: item["artifact_sha256"] for item in registry["heads"]})
            held.update({item["id"]: item["sha256"] for item in registry["templates"]})
        wanted = {item["id"]: item["sha256"] for item in protocol["artifacts"]
                  if item.get("built_in") in (MATRIX_INDEX, CONTROLS_INDEX)}
        other = sorted(name for name, value in wanted.items() if held.get(name) != value)
        if other:
            return False, (f"{len(other)} of {len(wanted)} artifacts of the protocol draft are absent from the carry or "
                           f"have another hash there: {', '.join(other[:4])}"), {}
        here = self.site.commit(self.root)
        return True, (f"the carry {carry.name} of {manifest['host']} verifies: {len(manifest['files'])} files and "
                      f"{manifest['bytes'] / 1e9:.2f} GB by hash, {len(wanted)} artifacts by the hashes of the protocol "
                      f"draft, {len(manifest['recorded_roots'])} recorded path(s) of the checkout resolve here"), \
            {"carry": {"name": carry.name, "host": manifest["host"], "sha256": manifest["sha256"],
                       "commit": manifest["commit"], "commit_here": here, "same_commit": manifest["commit"] == here,
                       "artifacts_by_protocol": len(wanted)}}

    def action_facts(self, gate, step, directory, values):
        """What this host says of itself, beside the record of the reference host. A difference is no failure."""
        manifest = self.manifest()
        theirs = read_json(self.root / manifest["keys"]["host_facts"] / "host_preflight.json")
        report = self.site.preflight([str(self.root)])
        write_json(Path(directory) / "host_preflight.json", report)
        found = self.site.compare_preflight(report, theirs)
        write_json(Path(directory) / "host_compare.json", found)
        names = [item["fact"] for item in found["differences"]]
        return True, (f"{len(names)} difference(s) from {manifest['host']}: {', '.join(names) or 'none'}; engines: "
                      f"rebuild {found['engines']['rebuild']}; artifacts: refit {found['artifacts']['refit']}"), \
            {"preflight": {"differences": found["differences"], "engines": found["engines"],
                           "artifacts": found["artifacts"]}}

    def action_packages(self, gate, step, directory, values):
        """The packages of the two environments. The packages that the step names hold one version on both hosts."""
        manifest = self.manifest()
        theirs = (self.root / manifest["keys"]["host_facts"] / "pip-freeze.txt").read_text(encoding="ascii", errors="replace")
        mine = self.site.freeze(self.root)
        if mine is None:
            return False, "pip freeze did not answer in the environment of this host", {}
        (Path(directory) / "pip-freeze.txt").write_text(mine, encoding="ascii", errors="replace")
        found = hc.package_differences(mine, theirs)
        write_json(Path(directory) / "packages.json", found)
        same = [name.lower().replace("_", "-") for name in (step.get("with") or {}).get("same", [])]
        moved = [item for item in found["differ"] if item["package"] in same]
        alone = [name for name in same if name in found["here_alone"] or name in found["reference_alone"]]
        said = (f"{found['here']} packages here and {found['reference']} on {manifest['host']}: {len(found['differ'])} "
                f"differ in version, {len(found['here_alone'])} are here alone and {len(found['reference_alone'])} there "
                "alone (packages.json)")
        if moved or alone:
            return False, said + "; of the packages that a paired row rests on: " + "; ".join(
                [f"{item['package']} {item['here']} here and {item['reference']} there" for item in moved]
                + [f"{name} on one host alone" for name in alone]), {"packages": found}
        return True, said + f"; the {len(same)} packages that a paired row rests on hold one version on both hosts", \
            {"packages": {key: found[key] for key in ("here", "reference", "differ", "here_alone", "reference_alone")}}

    def action_place(self, gate, step, directory, values):
        """Put the copied artifacts where the job of this host reads them. Nothing is fitted and nothing is replaced."""
        manifest, item = self.manifest(), step["with"]
        if item["job"] == "matrix":
            plan16 = manifest["reference"]["matrix_plan_16"]
            here = self.site.matrix_plan(self.root)
            if here != plan16:
                return False, (f"this tree and this host resolve the job of {MATRIX_INDEX} as the plan {here}, and the "
                               f"carry holds the fits of the plan {plan16}: the study, a set or a cell profile differs"), {}
            source = self.root / manifest["keys"]["matrix_reference"]
            destination = self.root / manifest["keys"]["matrix_job"]
        else:
            source = self.root / manifest["keys"]["controls_reference"]
            destination = Path(hc.fill(item["into"], values))
        prefix = f"{shown(source, self.root)}/"
        placed, kept = 0, 0
        for name in sorted(manifest["files"]):
            if not name.startswith(prefix):
                continue
            relative = name[len(prefix):]
            parts = Path(relative).parts
            if len(parts) < 2 or not (parts[1] in item["trees"] or relative.split("/", 1)[1] in item["files"]):
                continue
            target = destination / relative
            if target.exists():
                if hc.digest(target) != manifest["files"][name]["sha256"]:
                    return False, f"{shown(target, self.root)} exists with other bytes than the carry holds", {}
                kept += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.root / name, target)
            placed += 1
        if not placed and not kept:
            return False, f"the carry holds nothing of {item['trees']} or {item['files']} under {prefix}", {}
        # A fit whose frozen record is absent would be fitted here by the tool of its job: that is refused first.
        record = "fits.json" if item["job"] == "matrix" else "heads.json"
        absent = []
        for cell in manifest["reference"]["cells"]:
            for fit in read_json(source / cell / record)["fits"]:
                freeze = destination / cell / fit["directory"] / "freeze.json"
                if not freeze.is_file() or read_json(freeze)["artifact"]["sha256"] != fit["artifact_sha256"]:
                    absent.append(f"{cell}/{fit['directory']}")
        if absent:
            return False, (f"{len(absent)} frozen fit(s) are not whole in {shown(destination, self.root)}, and the tool of "
                           f"the job would fit them again: {', '.join(absent[:3])}"), {}
        return True, (f"{placed} file(s) placed and {kept} already there with the bytes of the carry, in "
                      f"{shown(destination, self.root)}; every frozen fit is whole, so nothing is fitted here"), {}

    def score_rows(self, item, values):
        """The rows of one job: every copied artifact on every stage it is tested on, on this host and on the reference."""
        manifest, tolerance = self.manifest(), item["tolerance"]
        reference_matrix = self.root / manifest["keys"]["matrix_reference"]
        host_matrix = self.root / manifest["keys"]["matrix_job"]
        rows = []
        for cell in manifest["reference"]["cells"]:
            theirs = read_json(reference_matrix / cell / "replay.json")["samples"]
            mine = read_json(host_matrix / cell / "replay.json", "the record of the replay of this host")["samples"]

            def kind(chain, arm):
                try:
                    equal = theirs[chain][arm]["validation"]["files"] == mine[chain][arm]["validation"]["files"]
                except KeyError:
                    equal = False
                return "equal_input" if equal else "other_input"

            if item["job"] == "templates":
                reference = self.root / manifest["keys"]["controls_reference"] / cell
                for arm, found in sorted(read_json(reference / "control.json")["arms"].items()):
                    kept = read_json(reference / found["scores"]["file"])
                    windows, scores, nearest = self.site.template_scores(
                        host_matrix / cell / mine["cusense_like"][arm]["validation"]["file"],
                        reference / found["directory"], found["templates_sha256"])
                    agree = sum(first == second for first, second in zip(nearest, kept["nearest"]))
                    for name in sorted(kept["statistics"]):
                        def logs(names, numbers):
                            return {window: math.log(max(float(value), 1e-300)) for window, value in zip(names, numbers)}
                        entry = kind("cusense_like", arm)
                        # A statistic may declare a tolerance of its own for the windows of this host's receiver.
                        own = (item.get("statistics") or {}).get(name) or {}
                        bound = own.get(entry, tolerance[entry])
                        rows.append({"id": f"{cell}/templates/{arm}/{name}", "cell": cell, "chain": "template_control",
                                     "artifact_sha256": found["templates_sha256"], "tested_on": arm, "input": entry,
                                     "tolerance": f"{name}.{entry}" if entry in own else entry,
                                     "compared": "the natural logarithm of the statistic, so the tolerance is relative",
                                     "nearest_agree": {"windows": len(kept["nearest"]), "agree": agree},
                                     "comparison": hc.compare_scores(logs(kept["windows"], kept["statistics"][name]),
                                                                     logs(windows, scores[name]), bound)})
                continue
            if item["job"] == "matrix":
                reference, host, record = reference_matrix / cell, host_matrix / cell, "fits.json"
            else:
                reference = self.root / manifest["keys"]["controls_reference"] / cell
                host, record = Path(hc.fill(item["host_job"], values)) / cell, "heads.json"
            for fit in read_json(reference / record)["fits"]:
                if item["job"] == "matrix":
                    label = "head" if fit["seed"] is None else f"seed-{fit['seed']}"
                    name = f"scores/{fit['chain']}/{fit['arm']}/{label}.json"
                else:
                    name = f"scores/delay_doppler/{fit['window']}/{fit['arm']}.json"
                kept, made = read_json(reference / name), read_json(host / name, "the scores of this host")
                if kept["artifact_sha256"] != fit["artifact_sha256"] or made["artifact_sha256"] != fit["artifact_sha256"]:
                    raise HostChainError(f"{cell}/{name} was scored with another artifact than {fit['id']}")
                for arm in sorted(kept["tested"]):
                    if arm not in made["tested"]:
                        raise HostChainError(f"{cell}/{name}: this host did not score the stage {arm}")
                    entry = kind(fit["chain"], arm)
                    frozen = fit["threshold"]["logit"] if arm == fit["arm"] else None
                    named, bound = hc.tolerance_of(tolerance, entry, arm == fit["arm"])
                    rows.append({"id": f"{cell}/{fit['id']}/{arm}", "cell": cell, "chain": fit["chain"],
                                 "artifact": fit["id"], "artifact_sha256": fit["artifact_sha256"],
                                 "trained_on": fit["trained_on"], "tested_on": arm, "window": fit.get("window"),
                                 "input": entry, "tolerance": named,
                                 "comparison": hc.compare_scores(
                                     dict(zip(kept["tested"][arm]["windows"], kept["tested"][arm]["logits"])),
                                     dict(zip(made["tested"][arm]["windows"], made["tested"][arm]["logits"])),
                                     bound, frozen)})
        return rows

    def action_scores(self, gate, step, directory, values):
        """Every copied artifact scored on this host beside the scores of the reference host."""
        item = dict(step["with"])
        item["tolerance"] = item.get("tolerance") or self.listing["tolerance"]
        hc.check_tolerance(item["tolerance"], f"the gate {gate['id']}")
        for name, own in (item.get("statistics") or {}).items():
            if not isinstance(own, dict) or set(own) != {"other_input"} or type(own["other_input"]) not in (int, float) \
                    or not own["other_input"] >= item["tolerance"]["other_input"]:
                raise HostChainError(f"the gate {gate['id']} declares for the statistic {name} one tolerance, other_input, "
                                     "no smaller than that of the list")
        rows = self.score_rows(item, values)
        record = hc.scores_record(self.profile["host"], self.manifest()["host"], rows, item["tolerance"])
        write_new(Path(directory) / f"{step['log']}-{SCORES_FILE}", record)
        counts = record["counts"]
        worst = max((row["comparison"]["largest"]["difference"] for row in rows if row["comparison"]["largest"]),
                    default=None)
        said = (f"{counts['rows']} rows of {item['job']}: {counts['windows']} windows joined, {counts['equal_input']} rows "
                f"on equal bytes and {counts['other_input']} on windows of this host's receiver, the largest difference "
                f"{worst if worst is None else format(worst, '.3e')}, {counts['beyond']} beyond the tolerance, "
                f"{counts['flips']} flip(s) listed"
                + (f", the widest margin of a flip {counts['flips_margin_largest']:.3e}" if counts["flips"] else "")
                + f" ({step['log']}-{SCORES_FILE})")
        facts = {"scores": {item["job"]: dict(counts, largest=worst, tolerance=item["tolerance"],
                                              file=f"{shown(directory, self.root)}/{step['log']}-{SCORES_FILE}")}}
        if record["failed"]:
            return False, said + "; first failed rows: " + ", ".join(record["failed"][:3]), facts
        return (bool(rows), said if rows else "no row was formed", facts)

    def built_engines(self):
        """The engine of the deployed chain of I-06 at each cell as this host built it, in the form of the draft."""
        manifest, made = self.manifest(), []
        for cell in manifest["reference"]["cells"]:
            parity = read_json(self.root / manifest["keys"]["matrix_job"] / cell / "runtime_parity.json",
                               "the export record of this host")
            engine, artifact = parity["engine"], parity["artifact"]
            library, device = engine.get("library") or {}, engine.get("device") or {}
            made.append({"artifact": artifact["id"], "cell_profile": cell, "built_in": MATRIX_INDEX,
                         "sha256": engine["sha256"], "artifact_sha256": artifact["sha256"],
                         "onnx_sha256": engine.get("onnx_sha256"),
                         "library": f"{library.get('name', 'tensorrt')} {library.get('version')}"
                         if isinstance(library, dict) else str(library),
                         "device": device.get("name") if isinstance(device, dict) else str(device),
                         "precision": engine.get("precision"), "input": (engine.get("input") or {}).get("shape")})
        return made

    def action_engines(self, gate, step, directory, values):
        """The engines that this host built are those that the protocol draft holds for it."""
        key = self.profile["protocol_host"]
        built = self.built_engines()
        write_json(Path(directory) / "engines.json", {"host": self.profile["host"], "protocol_host": key, "engines": built})
        held = read_json(self.root / PROTOCOL, "the protocol draft")["engines"].get(key)
        facts = {"engines": built}
        if held != built:
            return False, (f"the protocol draft holds {len(held or [])} engine(s) for the host {key!r}, and this host "
                           f"built {len(built)} other(s). Fill the draft and commit it on this host, then run the chain "
                           "again: python scripts/host_chain.py engines --write"), facts
        return True, (f"the protocol draft holds the {len(built)} engines that this host built, under {key!r}: "
                      + ", ".join(f"{item['cell_profile']} {item['sha256'][:16]}" for item in built)), facts

    # ---- the run and its record
    def keep(self, state):
        write_json(self.state_path, state)

    def run(self, through=None):
        changed = self.site.changed(self.root)
        if changed and not self.trial:
            raise HostChainError(f"the tree holds {len(changed)} uncommitted change(s), {changed[0].strip()} among them: "
                                 "a chain runs on a committed tree. --trial runs it as it is, and its attempts say so")
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            self.state, failed = hc.run_chain(self.listing["gates"], self.state, self.attempt, through, self.say,
                                              self.keep)
        finally:
            write_json(self.state_path, self.state)
        record = self.record()
        return failed, record

    def record(self):
        """host_chain.json, written again from the state: the one record that is rewritten, since it sums up the rest."""
        facts, overlays, lines = {}, [], []
        for gate in self.listing["gates"]:
            found = hc.passed_attempt(self.state, gate)
            if found is None:
                continue
            overlays += [dict(item, gate=gate["id"]) for item in found.get("overlays", [])]
            for name, value in (found.get("facts") or {}).items():
                if name == "verdict_lines":
                    lines += value
                elif name == "scores":
                    facts.setdefault("scores", {}).update(value)
                else:
                    facts[name] = value
        reference = None
        try:
            manifest = self.manifest()
            reference = read_json(self.root / manifest["keys"]["host_facts"] / "facts.json")
        except (HostChainError, KeyError):
            manifest = None
        mine = receipt_facts(self.root, self.profile)
        theirs = (reference or {}).get("receipts") or {}
        cpus = {name: self.profile["cpus"][name] for name in hc.CPU_SETS}
        their_cpus = {name: ((reference or {}).get("profile") or {}).get("cpus", {}).get(name) for name in hc.CPU_SETS}
        extra = {"reference_host": None if manifest is None else manifest["host"],
                 "differences": {"preflight": (facts.pop("preflight", None) or {}).get("differences"),
                                 "builds": hc.differences(mine, theirs) if reference else None,
                                 "cpu_map": hc.differences(cpus, their_cpus) if reference else None,
                                 "packages": facts.pop("packages", None)},
                 "builds": mine, "overlays": overlays, "verdict_lines": lines, "scores": facts.pop("scores", {}),
                 "engines": facts.pop("engines", None), "carried": facts.pop("carry", None),
                 "trial": [gate["id"] for gate in self.listing["gates"]
                           if (hc.passed_attempt(self.state, gate) or {}).get("committed") is False]}
        record = hc.chain_record(self.profile["host"], self.profile, self.listing, self.state, manifest, extra,
                                 self.site.now())
        hc.check_record(record)
        write_json(self.directory / RECORD_FILE, record)
        return record


def write_engines(root, key, built):
    """Fill the engines of one host in the protocol draft, in the text of the file: no other byte of it changes."""
    path = Path(root) / PROTOCOL
    text = path.read_text(encoding="ascii")
    protocol = json.loads(text)
    if protocol.get("status") != "draft":
        raise HostChainError("the protocol is frozen: its engines are not written again")
    if protocol["engines"].get(key) == built:
        return f"{PROTOCOL} holds the {len(built)} engines of this host under {key!r} already: nothing was written"
    start = text.find('"engines": {')
    empty = f'    "{key}": []'
    if start < 0 or text.count(empty, start) != 1 or protocol["engines"].get(key) != []:
        raise HostChainError(f"{PROTOCOL} holds engines under {key!r} that are not those of this host, or no empty slot "
                             f"{empty.strip()!r} for them: the draft is edited by hand, with the output above")
    lines = ",\n".join("      " + json.dumps(item) for item in built)
    made = text[:start] + text[start:].replace(empty, f'    "{key}": [\n{lines}\n    ]', 1)
    after = json.loads(made)
    if after["engines"][key] != built or {name: value for name, value in after.items() if name != "engines"} \
            != {name: value for name, value in protocol.items() if name != "engines"}:
        raise HostChainError(f"{PROTOCOL} could not be filled without changing another field: it is left as it was")
    path.write_text(made, encoding="ascii")
    return (f"{PROTOCOL} now holds the {len(built)} engines of this host under {key!r}: commit it here, push it, and "
            "run the chain again")


def chain_directory(root, host, named=None):
    return Path(named) if named else Path(root) / RUNS / f"{CHAIN_PREFIX}{host}"


def describe(chain, say=print):
    """The plan of a chain: every gate with its steps and every overlay with what it changes. Launches nothing."""
    profile, listing = chain.profile, chain.listing
    cpus = profile["cpus"]
    say(f"host         {profile['host']}, role {profile['role']}, {profile['model']}: {cpus['online']} CPUs, PHY "
        f"{cpus['phy']}, sensor {cpus['sensor']}, second consumer {cpus['observer']}, tools {cpus['tools']}")
    say(f"gpu          {profile['gpu']['name']}, compute capability {profile['gpu']['compute_capability']}, CUDA "
        f"architecture {profile['gpu']['cuda_architecture']}; receiver profile {profile['receiver']['machine']}"
        + (f" with -mcpu={profile['receiver']['mcpu']}" if profile["receiver"]["mcpu"] else ""))
    say(f"mps          pipe {profile['mps']['pipe_dir']}, log {profile['mps']['log_dir']}")
    say(f"list         {len(listing['gates'])} gates, {hc.sha256_of(listing)[:16]}; chain directory "
        f"{shown(chain.directory, chain.root)}")
    lines = hc.verdicts(listing["gates"], chain.state)
    for gate, line in zip(listing["gates"], lines):
        # An attempt is recorded when it ends: its directory is there from its start.
        begun = (chain.directory / "gates" / f"{gate['id']}.{line['attempts'] + 1}").is_dir()
        shown_verdict = "started" if begun and line["verdict"] != "passed" else line["verdict"]
        say(f"  {shown_verdict:<12} {gate['id']:<14} {gate['ticket']:<6} {gate['title']}")
        for step in gate["steps"]:
            if "overlay" in step:
                item = step["overlay"]
                frozen = read_json(chain.root / item["of"], "the frozen configuration")
                _, changes = hc.overlay(frozen, item["set"], profile, lambda word: word)
                held = [change for change in changes if "{" not in str(change["host"])]
                say(f"      overlay {item['name']} of {item['of']}: "
                    + (", ".join(f"{change['key']} {json.dumps(change['frozen'])} -> {json.dumps(change['host'])}"
                                 for change in held) or "the values of the profile are those of the frozen file")
                    + (f"; {len(changes) - len(held)} key(s) take a path of the run" if len(changes) != len(held) else ""))
    return lines


def main(argv=None, root=ROOT, site=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("plan", "carry", "run", "status", "engines", "record"))
    parser.add_argument("--profile", type=Path, help=f"the profile of this host (default: {PROFILES}/<hostname>.json)")
    parser.add_argument("--list", type=Path, dest="listing", help=f"the list of the chain (default: {LIST})")
    parser.add_argument("--chain", type=Path, help=f"the chain directory (default: {RUNS}/{CHAIN_PREFIX}<host>)")
    parser.add_argument("--carry", type=Path, help="run: the directory of the carry (default: the newest under "
                        f"{RUNS}/{CARRY_PREFIX}*)")
    parser.add_argument("--through", help="run: stop behind this gate")
    parser.add_argument("--jobs", type=int, help="run: the jobs of a build (default: the CPUs of the host, at most 32)")
    parser.add_argument("--trial", action="store_true", help="run: on a tree with uncommitted changes; the attempts say so")
    parser.add_argument("--output", type=Path, help="carry: its new directory (default: a new one under results/runs)")
    parser.add_argument("--s36-run", type=Path, help="carry: the accepted Sprint 3.6 run (default: the newest)")
    parser.add_argument("--controls-job", type=Path, help=f"carry: the kept job of {CONTROLS_INDEX} (default: the complete one)")
    parser.add_argument("--limit-gb", type=float, default=40.0, help="carry: refuse a carry that is larger (default: 40)")
    parser.add_argument("--dry-run", action="store_true", help="carry: say what would be copied, and stage nothing")
    parser.add_argument("--write", action="store_true", help="engines: fill the protocol draft with what this host built")
    args = parser.parse_args(argv)
    site, root = site or Site(), Path(root)
    try:
        # A plan or a status may be read for the profile of another host, which --profile then names: nothing runs.
        elsewhere = args.profile is not None and args.command in ("plan", "status")
        profile, _ = load_profile(root, site, args.profile, check_host=not elsewhere)
        if args.command == "carry":
            made = make_carry(root, site, profile, args.output, args.s36_run, args.controls_job, args.limit_gb, args.dry_run)
            return 0 if made is not None or args.dry_run else 1
        listing, _ = load_list(root, args.listing)
        chain = Chain(root, site, profile, listing, chain_directory(root, profile["host"], args.chain), args.carry,
                      args.jobs, args.trial)
        if args.command == "plan":
            describe(chain)
            print("host_chain: the profile and the list resolve; nothing was launched or written")
            return 0
        if args.command == "status":
            lines = describe(chain)
            done = sum(line["verdict"] == "passed" for line in lines)
            print(f"host_chain: {done} of {len(lines)} gates passed on {profile['host']}")
            return 0 if done == len(lines) else 1
        if args.command == "engines":
            built = chain.built_engines()
            key = profile["protocol_host"]
            print(json.dumps(built, indent=2))
            if args.write:
                said = write_engines(root, key, built)
                print(f"host_chain: {said}")
            return 0
        if args.command == "record":
            record = chain.record()
            print(f"host_chain: {shown(chain.directory / RECORD_FILE, root)}: {record['evidence']}")
            return 0 if record["passed"] else 1
        failed, record = chain.run(args.through)
        print(f"host_chain: {shown(chain.directory / RECORD_FILE, root)}: {record['evidence']}")
        return 1 if failed else 0 if record["passed"] or args.through else 1
    except HostChainError as error:
        print(f"host_chain: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
