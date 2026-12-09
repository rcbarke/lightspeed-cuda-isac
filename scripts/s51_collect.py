#!/usr/bin/env python3
"""Collect the evidence of one run of the Sprint 5.1 gate into one small archive.

    cd ~/lightspeed-cuda-isac                    (any checkout: the script reads the one it is run in)
    python3 s51_collect.py --state               what is on the disk and what is running; packs nothing
    python3 s51_collect.py --state --lost NAME   and where the run directory of this name went
    python3 s51_collect.py                       pack the newest run of results/runs
    python3 s51_collect.py --run NAME            pack the run of this name
    python3 s51_collect.py --log FILE            add a file to the archive, for example the saved terminal output

It reads. It writes two files, both in the home directory and neither in the checkout: the
report of --state as s51-state-<time>.txt, and the archive as s51-evidence-<run>.zip. It changes,
moves and removes nothing, so it can be run on a run directory as the gate left it. It refuses to
pack while a gate, the driver or the DU is running, because a run directory is complete only when
the gate has printed its last line.

What the archive holds of a run: every file but the grids, the stores of the transmit grids and
the estimates, which are large and bound by hash in the files that are kept, and but the
deployment of the demonstration that the guard of a full gate makes (guard-deployed/deployment
and guard-deployed/replay), whose result is in deployed.txt and deployed.json. The decoded blocks
are small and are kept. Beside the files it holds four reports that the script makes:

    COLLECT/state.txt          the checkout, the run directories with their times, what holds the
                               host, what is running, and where a run directory went that is
                               named in a state file and is no longer in results/runs
    COLLECT/analysis-ARM.txt   grants.jsonl and radio.jsonl of one arm, counted again without the
                               driver: admissions, reasons, shapes, terminal states by class,
                               times from the offer to the grid and from the grid to the result
    COLLECT/included.txt       every file of the archive with its size
    COLLECT/skipped.txt        every file that was left out, with its size and the reason

Standard library only. ASCII only.
"""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.parse
import zipfile

GATE = "scripts/accept_s5_1.sh"
RUNS = "results/runs"
HOLD = "build/study/current"
RUN_NAME = re.compile(r"^s51-(quick-)?.+-(\d{8}T\d{6}Z)$")
# A process that means a run is not complete: the gate, the driver, the DU and the build of the DU.
BUSY = ("accept_s5_1.sh", "tests/integration/du_grants.py", "scripts/native_du.py")
BUSY_NAMES = ("du_gnb",)
# Large binary evidence that the kept files bind by hash.
LARGE_SUFFIXES = {".c64": "a grid", ".npy": "an array of a store", ".cfp16": "an estimate", ".mask": "the mask of an estimate"}
ESTIMATE_SUFFIXES = (".cfp16", ".mask")
# Trees of a full gate that are the demonstration's own evidence and not this ticket's.
DEPLOYMENT_TREES = ("guard-deployed/deployment", "guard-deployed/replay")
WHOLE_FILE_LIMIT = 48 * 1024 * 1024
PART_BYTES = 4 * 1024 * 1024
# What is text is kept whole up to the limit above. Any other file is kept when it is small.
TEXT_SUFFIXES = (".json", ".jsonl", ".txt", ".log", ".yml", ".yaml", ".sh", ".cmake", ".md", ".csv")
OTHER_FILE_LIMIT = 1024 * 1024
WARN_ARCHIVE = 20 * 1024 * 1024
FILE_COMMANDS = re.compile(r"(^|[\s;&|(])(rm|mv|cp|zip|tar|rsync|find|trash|trash-put|gio|rmdir|unlink)\s")
TRASH_WORDS = ("s51-", "results/runs")
FIRST_LINES = 30
SHAPES = 16
WRONG = 12


def utc(seconds):
    return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def local(seconds):
    return time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(seconds))


def both(seconds):
    return f"{utc(seconds)} ({local(seconds)})"


def said(command, cwd=None):
    """The output of one command that only reads, or a line that says why there is none."""
    try:
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=60, check=False)
        return (done.stdout + done.stderr).rstrip() or "(no output)"
    except (OSError, subprocess.SubprocessError) as error:
        return f"({type(error).__name__}: {error})"


def ascii_line(text, width=400):
    return "".join(letter if 32 <= ord(letter) < 127 or letter == "\t" else "?" for letter in text)[:width]


# ---------------------------------------------------------------- what is running
def command_line(pid):
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    return raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()


def start_of(pid):
    """Field 22 of /proc/<pid>/stat, the start of a process in clock ticks: what a hold of the host names."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    try:
        return text[text.rindex(")") + 2:].split()[19]
    except (ValueError, IndexError):
        return None


def running():
    """[(pid, working directory, command line)] of every process that means a run is not complete."""
    found = []
    for entry in sorted(Path("/proc").iterdir(), key=lambda path: path.name):
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        line = command_line(entry.name)
        if not line:
            continue
        words = line.split()
        # The DU by its name. A script by an interpreter that was given it: an editor or a pager
        # that shows one of these files, or a shell whose text only mentions one, is no run.
        program = Path(words[0]).name
        interpreted = re.fullmatch(r"(ba|da|z)?sh|python[0-9.]*", program) is not None
        if program in BUSY_NAMES or (interpreted and any(word.endswith(mark) for word in words[1:3] for mark in BUSY)):
            try:
                cwd = os.readlink(f"/proc/{entry.name}/cwd")
            except OSError:
                cwd = "?"
            found.append((int(entry.name), cwd, line))
    return found


# ---------------------------------------------------------------- the disk
def mount_of(path):
    """(mount point, device, file system) of the mount a path lies in."""
    real, best = os.path.realpath(path), ("?", "?", "?")
    try:
        lines = Path("/proc/mounts").read_text().splitlines()
    except OSError:
        return best
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        point = parts[1].replace("\\040", " ")
        if (real == point or real.startswith(point.rstrip("/") + "/")) and (best[0] == "?" or len(point) > len(best[0])):
            best = (point, parts[0], parts[2])
    return best


def tree_size(path):
    files = size = 0
    for directory, _, names in os.walk(path):
        for name in names:
            try:
                size += os.lstat(os.path.join(directory, name)).st_size
                files += 1
            except OSError:
                pass
    return files, size


def describe(path):
    """One line about a path: what it is, and its times."""
    try:
        status = os.lstat(path)
    except OSError as error:
        return f"{path}: {error.strerror}"
    kind = "symbolic link to " + os.readlink(path) if os.path.islink(path) else \
        "directory" if os.path.isdir(path) else "file"
    return f"{path}: {kind}, changed {both(status.st_mtime)}, status changed {both(status.st_ctime)}"


def run_time(name):
    match = RUN_NAME.match(name)
    return match[2] if match else None


def run_facts(path):
    """What a run directory says of itself: the first line of its summary, its commit, its last line."""
    summary = path / "summary.txt"
    facts = {"summary": summary.is_file(), "grade": (path / "du_grants/grade.json").is_file(),
             "arms": sorted(item.name for item in (path / "du_grants/arms").iterdir())
             if (path / "du_grants/arms").is_dir() else []}
    if summary.is_file():
        try:
            lines = [line for line in summary.read_text(errors="replace").splitlines() if line.strip()]
        except OSError:
            lines = []
        facts["first"] = lines[0] if lines else ""
        facts["commit"] = next((line for line in lines if line.startswith("commit ")), "")
        facts["last"] = lines[-1] if lines else ""
    return facts


def trash_directories(mount_point):
    home = Path.home()
    found = [home / ".local/share/Trash"]
    if os.environ.get("XDG_DATA_HOME"):
        found.append(Path(os.environ["XDG_DATA_HOME"]) / "Trash")
    if mount_point not in ("?", "/"):
        found += [Path(mount_point) / f".Trash-{os.getuid()}", Path(mount_point) / ".Trash" / str(os.getuid())]
    return [path for index, path in enumerate(found) if path not in found[:index]]


def trash_entries(mount_point):
    """[(deletion date, original path, trash directory)] of trashed items that name a run directory."""
    found = []
    for trash in trash_directories(mount_point):
        info = trash / "info"
        if not info.is_dir():
            continue
        for item in sorted(info.glob("*.trashinfo")):
            try:
                text = item.read_text(errors="replace")
            except OSError:
                continue
            path = re.search(r"^Path=(.*)$", text, re.M)
            date = re.search(r"^DeletionDate=(.*)$", text, re.M)
            original = urllib.parse.unquote(path[1]) if path else ""
            if any(word in original for word in TRASH_WORDS):
                found.append((date[1] if date else "?", original, str(trash)))
    return sorted(found)


def find_named(roots, needle):
    """Paths under [(root, depth)] whose last part contains a text. Fetched sources and environments are skipped."""
    found, skipped = [], {".git", "ext", "isac", "node_modules", "__pycache__", ".cache", "snap"}
    for root, depth in roots:
        root = str(root)
        if not os.path.isdir(root):
            continue
        base = root.rstrip("/").count("/")
        for directory, names, files in os.walk(root):
            if directory.count("/") - base >= depth:
                names[:] = []
            names[:] = [name for name in names if name not in skipped and not name.startswith("ocudu-")]
            for name in names + files:
                if needle in name:
                    found.append(os.path.join(directory, name))
            names[:] = [name for name in names if needle not in name]
    return sorted(set(found))


def history_lines(limit=40):
    """Lines of the saved shell history that run a file command on a run directory, newest last.

    Only lines that name results/runs or a run of this gate and start a file command are read out.
    A terminal that is still open has usually not saved its lines yet.
    """
    found = []
    for name in (".bash_history", ".zsh_history"):
        path = Path.home() / name
        try:
            lines = path.read_text(errors="replace").splitlines()
        except OSError:
            continue
        stamp = None
        for line in lines:
            if re.fullmatch(r"#\d{9,11}", line):
                stamp = int(line[1:])
                continue
            text = line
            extended = re.match(r"^: (\d{9,11}):\d+;(.*)$", line)
            if extended:
                stamp, text = int(extended[1]), extended[2]
            if ("results/runs" in text or "s51-" in text) and FILE_COMMANDS.search(text):
                found.append(f"{name}: " + (f"[{both(stamp)}] " if stamp else "") + ascii_line(text, 300))
            stamp = None
    return found[-limit:]


def state_report(repo, lost=()):
    """The lines of the report on the checkout, the run directories, the host and the processes.

    lost names run directories that are looked for by name where they are not in results/runs.
    """
    now = time.time()
    out = [f"s51_collect state, {both(now)}", f"host {os.uname().nodename}, user {os.environ.get('USER', '?')}, "
           f"python {sys.version.split()[0]}", f"checkout {repo}", ""]
    out += ["== The checkout", "git rev-parse HEAD: " + said(["git", "-C", str(repo), "rev-parse", "HEAD"]),
            "git log --oneline -5:"] + ["  " + line for line in said(["git", "-C", str(repo), "log", "--oneline",
                                                                      "-5"]).splitlines()]
    status = said(["git", "--no-optional-locks", "-C", str(repo), "status", "--short"]).splitlines()
    status = [] if status == ["(no output)"] else status
    out += [f"git status --short: {len(status)} line(s)"] + ["  " + line for line in status[:20]] + [""]

    runs = repo / RUNS
    point, device, system = mount_of(runs)
    out += ["== Where the run directories are", describe(repo / "results"), describe(runs),
            f"real path {os.path.realpath(runs)}", f"mount {point} on {device} ({system})"]
    try:
        space = os.statvfs(runs)
        out.append(f"free space {space.f_bavail * space.f_frsize / 2 ** 30:.1f} GiB of "
                   f"{space.f_blocks * space.f_frsize / 2 ** 30:.1f} GiB, free inodes {space.f_favail}")
    except OSError as error:
        out.append(f"statvfs: {error.strerror}")
    out += ["The time a directory changed is the time an entry of it was last added, removed or renamed.", ""]
    out.append("== The entries of results/runs that changed last, newest first")
    latest = []
    if runs.is_dir():
        for item in runs.iterdir():
            try:
                status = os.lstat(item)
            except OSError:
                continue
            latest.append((status.st_mtime, status.st_ctime, item.name))
        out.append(f"results/runs holds {len(latest)} entries")
    for changed, status_changed, name in sorted(latest, reverse=True)[:12]:
        out.append(f"  {name}: changed {both(changed)}, status changed {both(status_changed)}")
    out.append("")

    out.append("== The runs of this gate in results/runs, oldest first")
    entries = []
    if runs.is_dir():
        for item in sorted(runs.iterdir(), key=lambda path: path.name):
            if item.name.startswith("s51"):
                entries.append(item)
    for item in sorted(entries, key=lambda path: (run_time(path.name) or re.sub(r"\D", "", path.name), path.name)):
        files, size = tree_size(item)
        facts = run_facts(item) if item.is_dir() else {}
        try:
            status = os.lstat(item)
            times = f"changed {both(status.st_mtime)}"
        except OSError:
            times = "times unreadable"
        out.append(f"{item.name}" + ("" if run_time(item.name) else "   [no name the gate gives: a copy or a renamed run]"))
        out.append(f"    {files} files, {size / 2 ** 20:.1f} MiB, {times}")
        if facts:
            out.append(f"    summary.txt {'present' if facts['summary'] else 'ABSENT'}, grade.json "
                       f"{'present' if facts['grade'] else 'absent'}, arms: {', '.join(facts['arms']) or 'none'}")
            for key in ("first", "commit", "last"):
                if facts.get(key):
                    out.append(f"    {key}: {ascii_line(facts[key], 200)}")
    if not entries:
        out.append("(none)")
    out.append("")

    out.append("== What holds the host (" + HOLD + ")")
    hold, named = repo / HOLD, None
    if hold.is_file():
        try:
            text = hold.read_text(errors="replace")
        except OSError as error:
            text = f"unreadable: {error.strerror}"
        out += ["  " + ascii_line(line) for line in text.splitlines()]
        fields = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        named, pid = fields.get("run"), fields.get("pid")
        began = start_of(pid) if pid else None
        alive = began is not None and began == fields.get("start")
        out.append(f"  process {pid}: " + ("ALIVE: a run of the study holds the host" if alive else
                                           "gone: nothing holds the host, and the next gate takes it"))
        if named:
            there = (runs / named).is_dir()
            out.append(f"  the run it names, {named}: " + ("is in results/runs" if there else
                                                            "IS NOT IN results/runs"))
            if not there:
                out.append("  The gate writes this file when it takes the host and removes it with its last step. A "
                           "file that is left names a gate that could not write into its run directory any more.")
    else:
        out.append("  no file: no run holds the host")
    out.append("")

    out.append("== Processes of a gate, the driver, the DU build or the DU")
    busy = running()
    out += [f"  pid {pid}, in {cwd}: {ascii_line(line, 260)}" for pid, cwd, line in busy] or ["  none"]
    out.append("")

    out.append("== Where a missing run directory went")
    wanted = list(lost) + ([named] if named and named not in lost else [])
    if not wanted:
        out.append("No run was named with --lost, and no state file names a run.")
    for name in wanted:
        if (runs / name).is_dir():
            out.append(f"{name}: is in results/runs")
            continue
        stamp = run_time(name) or name
        roots = [(repo, 6), (Path.home(), 4), (Path("/tmp"), 3), (Path("/var/tmp"), 3)] \
            + [(trash / "files", 2) for trash in trash_directories(point)]
        found = find_named(roots, stamp)
        out.append(f"{name}: IS NOT IN results/runs. Searched the checkout, the home directory, /tmp, /var/tmp and the "
                   f"trash for a name that holds {stamp}:")
        out += ["  FOUND " + describe(path) for path in found] or ["  nothing has that name: the directory was removed, "
                                                                  "or moved further away than was searched"]
    out.append("")

    out.append("== Trashed items that name a run directory")
    trashed = trash_entries(point)
    out += [f"  deleted {date}: {ascii_line(path, 300)}   (in {trash})" for date, path, trash in trashed] or \
        ["  none in " + ", ".join(str(trash) for trash in trash_directories(point))]
    out.append("")

    out.append("== File commands on a run directory in the saved shell history")
    out += ["  " + line for line in history_lines()] or ["  none saved (a terminal that is still open saves its lines "
                                                         "when it closes)"]
    out.append("")
    return out, busy


# ---------------------------------------------------------------- one arm, counted again
def read_jsonl(path):
    """(records, lines that are no JSON object) of a JSON-lines file, or (None, reason)."""
    try:
        text = path.read_text(errors="replace")
    except OSError as error:
        return None, error.strerror
    records, bad = [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(record, dict):
            records.append(record)
        else:
            bad += 1
    return records, bad


def counts_text(counts):
    return ", ".join(f"{count} {name}" for name, count in sorted(counts.items(), key=lambda item: (-item[1], str(item[0])))) \
        or "none"


def spread(values):
    """min, median, 99th percentile and max of some milliseconds."""
    if not values:
        return "no value"
    ordered = sorted(values)
    pick = lambda share: ordered[min(len(ordered) - 1, int(share * len(ordered)))]  # noqa: E731
    return (f"min {ordered[0]:.3f}, median {pick(0.5):.3f}, p99 {pick(0.99):.3f}, max {ordered[-1]:.3f} ms over "
            f"{len(ordered)}")


def column(value, width, left=False):
    text = "-" if value is None else str(value)
    return text.ljust(width) if left else text.rjust(width)


def blocks(line):
    allocation = line.get("allocation", {})
    start, count = allocation.get("prb_start"), allocation.get("prb_count")
    return f"{start} to {start + count - 1}" if isinstance(start, int) and isinstance(count, int) else "?"


def analyze_arm(arm):
    """The lines of the report on one arm."""
    out = [f"arm {arm.name}: grants.jsonl and radio.jsonl counted again by s51_collect, without the driver", ""]
    plan, order, stimuli = None, [], []
    try:
        plan = json.loads((arm / "plan.json").read_text())
        order, stimuli = plan.get("order", []), plan.get("stimuli", [])
        out.append(f"plan: order {order}, limits {plan.get('limits')}, tap {plan.get('tap')}")
        members = plan.get("members", [])
        out.append("members: " + ", ".join(f"{item['member_id']} (slot {item['slot']}, blocks {item['prb_start']} to "
                                           f"{item['prb_start'] + item['prb_count'] - 1}, mask {item['dmrs_symbol_mask']})"
                                           for item in members))
    except (OSError, ValueError, KeyError, TypeError) as error:
        out.append(f"plan.json: unreadable ({type(error).__name__}: {error})")
    pusch = []
    try:
        for line in (arm / "gnb.yml").read_text(errors="replace").splitlines():
            if re.match(r"\s+(start_rb|end_rb|min_rb_size|max_rb_size|min_ue_mcs|max_ue_mcs|mcs_table|all_level|du_level|"
                        r"time_scaling|prach_config_index):", line):
                pusch.append(line.strip())
        out.append("gnb.yml: " + "; ".join(pusch))
    except OSError as error:
        out.append(f"gnb.yml: {error.strerror}")
    out.append("")

    try:
        report = json.loads((arm / "du/du_run.json").read_text())
        out.append("du_run.json, the report of the DU:")
        for key in ("closed", "scheduler", "ledger", "outcomes", "tap"):
            out.append(f"  {key}: {json.dumps(report.get(key), sort_keys=True)}")
        for sector in (report.get("ingress") or {}).get("sectors", []):
            out.append(f"  ingress sector: {json.dumps(sector, sort_keys=True)}")
        out.append("  seams: " + "; ".join(f"{item.get('name')} {item.get('calls')} calls"
                                            + ("" if item.get("installed") else " (not installed)")
                                            for item in report.get("seams", [])))
    except (OSError, ValueError) as error:
        out.append(f"du_run.json: unreadable ({type(error).__name__}: {error}): the DU wrote no report")
    out.append("")

    grants, bad_grants = read_jsonl(arm / "du/grants.jsonl")
    radio, bad_radio = read_jsonl(arm / "du/radio.jsonl")
    if grants is None or radio is None:
        out.append(f"grants.jsonl: {'unreadable: ' + str(bad_grants) if grants is None else str(len(grants)) + ' lines'}; "
                   f"radio.jsonl: {'unreadable: ' + str(bad_radio) if radio is None else str(len(radio)) + ' lines'}")
        return out
    out.append(f"grants.jsonl: {len(grants)} lines ({bad_grants} unreadable); radio.jsonl: {len(radio)} lines "
               f"({bad_radio} unreadable); {len({line.get('key') for line in grants})} different keys")
    results = {item.get("sequence"): item for item in radio}
    if not grants:
        out.append("The scheduler issued no PUSCH grant in this launch.")
        return out
    first, last = grants[0], grants[-1]
    out.append(f"first grant frame {first.get('sfn')} slot {first.get('slot')}, last frame {last.get('sfn')} slot "
               f"{last.get('slot')}: {last.get('absolute_slot', 0) - first.get('absolute_slot', 0) + 1} slots, "
               f"{(last.get('t_offer_ns', 0) - first.get('t_offer_ns', 0)) / 1e9:.3f} s from the first offer to the last")

    def kind_of(line):
        index = line.get("stimulus")
        if isinstance(index, int) and 0 <= index < len(stimuli):
            return stimuli[index].get("stimulus_id", "?"), stimuli[index].get("expect", "?")
        return "-", None

    admissions, reasons, outcomes, stages, shapes, by_slot = {}, {}, {}, {}, {}, {}
    classes, per_member, wrong, lead, grid_to_start, decode = {}, {}, [], [], [], []
    flags = {"uci": 0, "retransmissions": 0, "resident": 0, "not resident": 0, "without a result": 0}
    for line in grants:
        result = results.get(line.get("sequence"), {})
        admission, reason = line.get("admission", "?"), line.get("reason") or ""
        outcome, why = result.get("outcome", "no line"), result.get("reason") or ""
        admissions[admission] = admissions.get(admission, 0) + 1
        ended = outcome + (f" ({why})" if why and outcome != "no_stimulus" else "")
        outcomes[ended] = outcomes.get(ended, 0) + 1
        stages[result.get("stage", "?")] = stages.get(result.get("stage", "?"), 0) + 1
        if admission != "admitted":
            reasons[reason or "?"] = reasons.get(reason or "?", 0) + 1
        shape = (line.get("slot"), blocks(line), line.get("tbs_bytes"), line.get("dmrs", {}).get("symbol_mask"),
                 line.get("mcs", {}).get("index"), line.get("k2"), admission + (f" ({reason})" if reason else ""))
        shapes[shape] = shapes.get(shape, 0) + 1
        slot = by_slot.setdefault(line.get("slot"), {})
        slot[admission] = slot.get(admission, 0) + 1
        flags["uci"] += bool(line.get("uci"))
        flags["retransmissions"] += bool(not line.get("new_data", True) or line.get("nof_retxs"))
        if result.get("completed"):
            flags["resident" if result.get("resident") else "not resident"] += 1
            stamps = [result.get(key) for key in ("t_offer_ns", "t_deliver_ns", "t_dispatch_ns", "t_complete_ns")]
            if all(isinstance(stamp, int) for stamp in stamps):
                lead.append((stamps[1] - stamps[0]) / 1e6)
                grid_to_start.append((stamps[2] - stamps[1]) / 1e6)
                decode.append((stamps[3] - stamps[1]) / 1e6)
        else:
            flags["without a result"] += 1
        if admission == "admitted":
            kind, expect = kind_of(line)
            of_class = classes.setdefault(kind, {})
            of_class[outcome] = of_class.get(outcome, 0) + 1
            member = per_member.setdefault(line.get("member_id"), {})
            member[kind] = member.get(kind, 0) + 1
            if expect is not None and outcome != expect:
                wrong.append((line, result, kind, expect))
    out += ["", f"admissions: {counts_text(admissions)}", f"reasons of the grants outside the set: {counts_text(reasons)}",
            f"terminal states: {counts_text(outcomes)}", f"stage reached: {counts_text(stages)}",
            f"flags: {counts_text(flags)}", "",
            "by slot of the frame: " + "; ".join(
                f"slot {slot}: {counts_text(found)}" for slot, found in
                sorted(by_slot.items(), key=lambda item: (not isinstance(item[0], int), item[0] if isinstance(item[0], int)
                                                          else str(item[0]))))]
    out += ["", f"the {min(SHAPES, len(shapes))} most frequent shapes of {len(shapes)} (grants x slot, blocks, bytes, "
            "DM-RS mask, MCS, k2, admission):"]
    for shape, count in sorted(shapes.items(), key=lambda item: (-item[1], str(item[0])))[:SHAPES]:
        out.append(f"  {count:6d} x slot {shape[0]}, blocks {shape[1]}, {shape[2]} B, mask {shape[3]}, MCS {shape[4]}, "
                   f"k2 {shape[5]}, {shape[6]}")
    out += ["", "admitted grants by stimulus class, with their terminal states:"]
    out += [f"  {kind}: {counts_text(found)}" for kind, found in sorted(classes.items())] or ["  none admitted"]
    out += ["admitted grants by member, with the classes each met:"]
    out += [f"  {member}: {counts_text(found)}" for member, found in sorted(per_member.items(), key=lambda item: str(item[0]))] \
        or ["  none admitted"]
    numerology = (plan or {}).get("cell", {}).get("numerology", 1)
    slot_ms = 1.0 / (1 << numerology) if isinstance(numerology, int) and 0 <= numerology <= 4 else 0.5
    window = (plan or {}).get("limits", {}).get("completion_slots")
    out += ["", "times of the grants with a result:",
            f"  from the offer of the scheduler to the grid of the slot: {spread(lead)}",
            f"  from the grid to the hand-over to the receiver:          {spread(grid_to_start)}",
            f"  from the grid to the result of the receiver:            {spread(decode)}",
            f"  results later than one slot ({slot_ms:g} ms) after their grid: {sum(value > slot_ms for value in decode)} "
            f"of {len(decode)}; later than the completion window of the plan ({window} slots): "
            + (str(sum(value > slot_ms * window for value in decode)) if isinstance(window, int) else "?")]
    out += ["", f"admitted grants that did not end as their class expects: {len(wrong)}"]
    for line, result, kind, expect in wrong[:WRONG]:
        out.append(f"  grant {line.get('sequence')}, frame {line.get('sfn')} slot {line.get('slot')}, {line.get('member_id')}, "
                   f"class {kind} expects {expect}: {result.get('outcome', 'no line')}"
                   + (f" ({result.get('reason')})" if result.get("reason") else "")
                   + f", stage {result.get('stage')}, crc_ok {result.get('crc_ok')}, bytes_equal {result.get('bytes_equal')}, "
                   f"first differing byte {result.get('first_differing_byte')}, SINR {result.get('sinr_db')} dB")
    if len(wrong) > WRONG:
        positions = [item[0].get("sequence") for item in wrong]
        out.append(f"  ... and {len(wrong) - WRONG} more; their places in the run: first {positions[0]}, last {positions[-1]}; "
                   f"in the first 100 grants: {sum(place < 100 for place in positions if isinstance(place, int))}")
    out += ["", f"the first {min(FIRST_LINES, len(grants))} grants: sequence, frame.slot, harq, blocks, bytes, mask, "
            "admission, member, class, terminal state, stage, CRC, ms from the grid to the result:"]
    for line in grants[:FIRST_LINES]:
        result = results.get(line.get("sequence"), {})
        done, began = result.get("t_complete_ns"), result.get("t_deliver_ns")
        took = f"{(done - began) / 1e6:.3f}" if result.get("completed") and isinstance(done, int) \
            and isinstance(began, int) else "-"
        out.append(f"  {column(line.get('sequence'), 5)} {column(line.get('sfn'), 4)}.{column(line.get('slot'), 2, True)} "
                   f"h{column(line.get('harq_id'), 2, True)} blocks {column(blocks(line), 9, True)} "
                   f"{column(line.get('tbs_bytes'), 5)} B mask {column(line.get('dmrs', {}).get('symbol_mask'), 5)} "
                   f"{line.get('admission')}" + (f" ({line.get('reason')})" if line.get("reason") else "")
                   + f" {line.get('member_id') or '-'} {kind_of(line)[0]} {result.get('outcome', 'no line')}"
                   + (f" ({result.get('reason')})" if result.get("reason") else "")
                   + f" {result.get('stage', '?')} crc {result.get('crc_ok')} {took}")
    estimates, bad = read_jsonl(arm / "du/estimates.jsonl")
    if estimates is not None:
        shapes_seen = {}
        for item in estimates:
            shapes_seen[str(item.get("shape"))] = shapes_seen.get(str(item.get("shape")), 0) + 1
        out += ["", f"estimates.jsonl: {len(estimates)} records ({bad} unreadable); by shape: {counts_text(shapes_seen)}"]
    return out


# ---------------------------------------------------------------- the archive
def newest_run(repo):
    runs = repo / RUNS
    named = [item for item in runs.iterdir() if item.is_dir() and run_time(item.name)] if runs.is_dir() else []
    return max(named, key=lambda path: (run_time(path.name), path.name)) if named else None


def output_path(wanted, name, repo):
    path = Path(wanted).expanduser() if wanted else Path.home() / name
    path = path.resolve()
    if str(path).startswith(str((repo / "results").resolve()) + os.sep):
        sys.exit("s51_collect: the output is written outside results/, so that no run directory changes")
    if path.exists():
        path = path.with_name(f"{path.stem}-{time.strftime('%H%M%S')}{path.suffix}")
    return path


def pack(repo, run, target, logs, with_estimates, with_deployment, state_lines):
    included, skipped, reports = [], [], {}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        def add_text(name, lines):
            data = ("\n".join(ascii_line(line, 4000) for line in lines) + "\n").encode("ascii")
            archive.writestr(name, data)
            reports[name] = len(data)

        for directory, names, files in os.walk(run):
            names.sort()
            if not with_deployment:
                for name in list(names):
                    tree = (Path(directory) / name).relative_to(run).as_posix()
                    if tree in DEPLOYMENT_TREES:
                        count, size = tree_size(Path(directory) / name)
                        skipped.append((tree + "/", size, f"the deployment of the demonstration by the guard, {count} "
                                        "files: its result is in deployed.txt and deployed.json"))
                        names.remove(name)
            for name in sorted(files):
                path = Path(directory) / name
                relative = path.relative_to(run)
                try:
                    status = os.lstat(path)
                except OSError as error:
                    skipped.append((str(relative), 0, error.strerror))
                    continue
                if os.path.islink(path):
                    skipped.append((str(relative), 0, "a symbolic link to " + os.readlink(path)))
                    continue
                suffix = path.suffix.lower()
                if suffix in LARGE_SUFFIXES and not (with_estimates and suffix in ESTIMATE_SUFFIXES):
                    skipped.append((str(relative), status.st_size, LARGE_SUFFIXES[suffix]))
                    continue
                if suffix not in TEXT_SUFFIXES + ESTIMATE_SUFFIXES and status.st_size > OTHER_FILE_LIMIT:
                    skipped.append((str(relative), status.st_size, f"no text, and larger than {OTHER_FILE_LIMIT >> 20} MiB"))
                    continue
                try:
                    if status.st_size > WHOLE_FILE_LIMIT:
                        with path.open("rb") as stream:
                            head = stream.read(PART_BYTES)
                            stream.seek(-PART_BYTES, os.SEEK_END)
                            tail = stream.read(PART_BYTES)
                        archive.writestr(f"{run.name}/{relative}.head", head)
                        archive.writestr(f"{run.name}/{relative}.tail", tail)
                        skipped.append((str(relative), status.st_size, f"larger than {WHOLE_FILE_LIMIT >> 20} MiB: its "
                                        f"first and last {PART_BYTES >> 20} MiB are kept as .head and .tail"))
                    else:
                        archive.write(path, f"{run.name}/{relative}")
                        included.append((str(relative), status.st_size))
                except OSError as error:
                    skipped.append((str(relative), status.st_size, f"unreadable: {error.strerror}"))
        add_text("COLLECT/state.txt", state_lines)
        arms = run / "du_grants/arms"
        analyses = {}
        if arms.is_dir():
            for arm in sorted(item for item in arms.iterdir() if item.is_dir()):
                try:
                    analyses[arm.name] = analyze_arm(arm)
                except Exception as error:  # a report that cannot be made is said, and the archive is still written
                    analyses[arm.name] = [f"arm {arm.name}: the analysis failed: {type(error).__name__}: {error}"]
                add_text(f"COLLECT/analysis-{arm.name}.txt", analyses[arm.name])
        for number, log in enumerate(logs):
            path = Path(log).expanduser()
            try:
                archive.write(path, f"COLLECT/log-{number}-{path.name}")
                included.append((f"(log) {path}", path.stat().st_size))
            except OSError as error:
                skipped.append((f"(log) {path}", 0, f"unreadable: {error.strerror}"))
        for path in sorted(Path.home().glob("s51-state-*.txt")):
            try:
                archive.write(path, f"COLLECT/earlier-{path.name}")
            except OSError:
                pass
        for name in ("configs/integration/du_grants.json", "experiments/splits/gnb_monolithic.json", HOLD):
            path = repo / name
            if path.is_file():
                archive.write(path, f"COLLECT/checkout/{name}")
        add_text("COLLECT/included.txt", [f"{size:12d}  {name}" for name, size in included])
        add_text("COLLECT/skipped.txt", [f"{size:12d}  {name}: {reason}" for name, size, reason in skipped]
                 or ["nothing was left out"])
    return included, skipped, analyses


def headline(run):
    """A few lines about the run for the terminal."""
    out = []
    facts = run_facts(run)
    for key in ("first", "commit", "last"):
        if facts.get(key):
            out.append(ascii_line(facts[key], 220))
    if not facts["summary"]:
        out.append("summary.txt is ABSENT: the gate did not write into this directory, or the directory is a part of a run")
    try:
        grade = json.loads((run / "du_grants/grade.json").read_text())
        out.append(f"grade: {grade.get('cases_passed')} of {grade.get('cases')} cases, {grade.get('checks_passed')} of "
                   f"{grade.get('checks')} checks, judgment {grade.get('judgment')}")
        failed = [item for item in grade.get("results", []) if not item.get("passed")]
        out += [f"  FAIL {item.get('case')} {item.get('check')}: {ascii_line(str(item.get('detail')), 260)}"
                for item in failed[:12]]
        if len(failed) > 12:
            out.append(f"  ... and {len(failed) - 12} more failed checks")
    except (OSError, ValueError) as error:
        out.append(f"du_grants/grade.json: unreadable ({type(error).__name__}): the driver did not finish")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="the checkout (default: the current directory)")
    parser.add_argument("--state", action="store_true", help="report the state of the disk and the host, and pack nothing")
    parser.add_argument("--lost", action="append", default=[], metavar="NAME", help="a run directory that is missing from "
                        "results/runs: look for it by name; may be repeated")
    parser.add_argument("--run", help="the run to pack: a name in results/runs or a path (default: the newest run)")
    parser.add_argument("--log", action="append", default=[], metavar="FILE", help="a file to add, for example the saved "
                        "terminal output; may be repeated")
    parser.add_argument("--out", help="the archive to write (default: s51-evidence-<run>.zip in the home directory)")
    parser.add_argument("--with-estimates", action="store_true", help="keep the captured estimates too")
    parser.add_argument("--with-deployment", action="store_true", help="keep the deployment of the demonstration that "
                        "the guard of a full gate made")
    parser.add_argument("--force", action="store_true", help="pack although a gate or a DU is running")
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    if not (repo / GATE).is_file():
        parser.exit(2, f"s51_collect: {repo} is no checkout with {GATE}. Run it in the checkout, or name it with --repo.\n")
    state_lines, busy = state_report(repo, args.lost)
    if args.state:
        print("\n".join(ascii_line(line, 600) for line in state_lines))
        target = Path.home() / f"s51-state-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.txt"
        target.write_text("\n".join(ascii_line(line, 4000) for line in state_lines) + "\n", encoding="ascii")
        print(f"s51_collect: this report is kept as {target}. Nothing else was written.")
        print("s51_collect: " + ("a gate or a DU is running: wait for its last line before anything else"
                                 if busy else "no gate and no DU is running: the gate can be started"))
        return 0
    if busy and not args.force:
        print("s51_collect: a run is not complete. These processes are alive:", file=sys.stderr)
        for pid, cwd, line in busy:
            print(f"  pid {pid}, in {cwd}: {ascii_line(line, 200)}", file=sys.stderr)
        print("s51_collect: wait for the last line of the gate, then run this again. Nothing was written.", file=sys.stderr)
        return 3
    if args.run:
        run = Path(args.run).expanduser()
        run = run if run.is_dir() else repo / RUNS / args.run
    else:
        run = newest_run(repo)
    if run is None or not run.is_dir():
        parser.exit(2, f"s51_collect: no run to pack: {args.run or 'results/runs holds no run of this gate'}. "
                       "python3 s51_collect.py --state lists what is there.\n")
    run = run.resolve()
    target = output_path(args.out, f"s51-evidence-{run.name}.zip", repo)
    included, skipped, analyses = pack(repo, run, target, args.log, args.with_estimates, args.with_deployment,
                                       state_lines)
    size = target.stat().st_size
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"s51_collect: packed the run {run.name}")
    for line in headline(run):
        print("  " + line)
    for name, lines in analyses.items():
        wanted = [line for line in lines if line.startswith(("grants.jsonl:", "admissions:", "terminal states:",
                                                             "admitted grants that did not end", "The scheduler issued no"))]
        print(f"  {name}: " + " | ".join(ascii_line(line, 200) for line in wanted))
    print(f"s51_collect: {len(included)} files kept, {sum(size for _, size in included) / 2 ** 20:.1f} MiB; "
          f"{len(skipped)} left out, {sum(size for _, size, _ in skipped) / 2 ** 20:.1f} MiB (COLLECT/skipped.txt)")
    print(f"s51_collect: {target}")
    print(f"s51_collect: {size / 2 ** 20:.2f} MiB, SHA-256 {digest}")
    if size > WARN_ARCHIVE:
        print("s51_collect: the archive is large. Its largest files:")
        for name, bytes_kept in sorted(included, key=lambda item: -item[1])[:8]:
            print(f"  {bytes_kept / 2 ** 20:8.1f} MiB  {name}")
    print("s51_collect: nothing in the checkout was changed. Upload this one file.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
