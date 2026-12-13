#!/usr/bin/env python3
"""Runner of the cell list of protocol W: the rehearsal, the freeze and the collection (workshop step I-15, selector ws_protocol).

A lean pass of the runner of Sprint 9.4 and of the freeze of Sprint 9.1. The two lists of the
protocol are experiments/infocom_ws/campaign/lists.json: the units of the dataset, which replay
and decide and are not timed, and the timed units. A unit is one or more steps of tools that
the build steps I-01 to I-14 accepted, started or loaded as they are. This tool executes the
units of the host it runs on, in the order of the protocol, and keeps the record campaign/v1,
one line per attempt.

Everything that it collects lies under results/infocom_ws, apart from the runs of the build
steps under results/runs:

    results/infocom_ws/quick/hosts/<host>/         run --quick: every step at its smallest size. No rehearsal
    results/infocom_ws/rehearsal/hosts/<host>/     the rehearsal, on validation entries. Graded by nothing
    results/infocom_ws/w1/hosts/<host>/            the collection under the frozen protocol, version 1
        campaign.jsonl                             campaign/v1: one line per attempt of this host
        sessions/<n>/                              one call of run: host state, lock, preflight, order
        units/<unit>/job/                          a unit of the dataset: one directory, which a later start resumes
        units/<unit>/attempts/r<rep>-a<n>/         every attempt: its logs, and the output of a timed unit

    python scripts/run_workshop.py plan                       the lists, the cells of every unit, the order. Launches nothing
    python scripts/run_workshop.py block [--write]            the cells that a rule of the lists writes as blocked
    python scripts/run_workshop.py preflight                  the host: lock, receipts, engines, host state. Launches no unit
    python scripts/run_workshop.py run --entries validation --quick
                                                              every step at its smallest size: it shows that a unit launches
    python scripts/run_workshop.py run --entries validation   the rehearsal: both lists once, on the open groups
    python scripts/run_workshop.py record                     what this host showed, as a record of the tree, once
                                                              every unit of its rehearsal is executed (--partial: before)
    python scripts/run_workshop.py derive [--write]           the levels that the validation runs of the rehearsal give
    python scripts/run_workshop.py freeze --by NAME           protocol W frozen by hash, once
    python scripts/run_workshop.py run --entries held_out --protocol SEAL
                                                              the collection: every group but reserve, under the seal
    python scripts/run_workshop.py files                      this host's files of a stage by hash, and how they are copied
    python scripts/run_workshop.py take --host NAME           the reference host: verify a copied host, merge the records
    python scripts/run_workshop.py index                      the index of the dataset, ws-dataset/v1
    python scripts/run_workshop.py status                     what the records of this host hold

A session runs what the record does not hold as executed: an executed attempt is never run
again and never overwritten, a failed attempt stays in the record, and its repetition is a line
more. A failed attempt is run again at once, at most twice (--retries), and says the FAIL lines
of its driver. A launch of a driver that ran to its end and failed only checks that its step
declares as adverse results is executed, and its line says which. An attempt that was
interrupted is found at the next start and written as that. In a rehearsal
a unit of the dataset may be asked for once more by name (--again UNIT): it is a further attempt
with a line of its own in the job directory of the unit, whose stages keep the records they
have and make again what they set aside, as the SRS replay does with a launch in which the
device dropped an estimate. A unit of the collection is collected once. A unit
whose inputs no longer have the hashes of the protocol is refused by name. Before the first
unit the tool checks that the lock of rule G5 is free, that the receipts of the builds verify,
that the engines of the protocol are those of this host, and that the host state is recorded
and quiet. It holds the lock while a unit launches, unless the tool of the unit holds it itself.

With the entries validation a run is the rehearsal: it reads the open groups under the draft
and writes into a record that no graded run reads. With the entries held_out it names the
frozen protocol by its seal, which it holds against the records of the tree before a unit starts.

This is a tool of the study and no shared tool of the demonstration. Standard library only. No
process is started with a shell. ASCII only.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.evaluation.campaign import CampaignError  # noqa: E402

RECORDS = "experiments/infocom_ws"
PROFILES = "configs/hosts"
DATA_ROOT = "data/episodes"
STAGE_TOOL = "scripts/ws_stage.py"
# The files of the runner, whose hashes the freeze holds: a changed runner is a changed study.
RUNNER_FILES = ("scripts/run_workshop.py", STAGE_TOOL, "src/ocudu_cuda_isac/evaluation/campaign.py",
                "src/ocudu_cuda_isac/evaluation/workshop.py")
SESSION_FILE, BEGAN_FILE, UNIT_FILE = "session.json", "began.json", "unit.json"
FAULT_FILE = "runner-fault.txt"
GRACE_S = 90        # what a command that is stopped is given to restore what it changed, before it is killed
SPACE_FACTOR = {"rehearsal": 1.0, "campaign": 1.5}   # the output of a dataset unit against its kept job, by stage


# ---------------------------------------------------------------- stopping a command with what it started
def below(pid):
    """The processes below one process, by /proc: {pid: its start time in clock ticks}. Empty where /proc is not read."""
    parents, started = {}, {}
    try:
        entries = [entry for entry in Path("/proc").iterdir() if entry.name.isdigit()]
    except OSError:
        return {}
    for entry in entries:
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            parents.setdefault(int(fields[1]), []).append(int(entry.name))
            started[int(entry.name)] = int(fields[19])
        except (OSError, ValueError, IndexError):
            continue
    made, queue = {}, [pid]
    while queue:
        for child in parents.get(queue.pop(0), []):
            if child not in made:
                made[child] = started.get(child)
                queue.append(child)
    return made


def start_of(pid):
    try:
        return int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def stop_tree(process, grace=GRACE_S, asked=False):
    """Stop a command that ran out of its time, or whose session is stopped by hand. Returns what it did, in words.

    The command is asked first, with the signal of an interrupt: an accepted driver then restores
    what it changed, the sharing state of the GPU above all, and ends its own launches. What is
    left of it after the grace, and of the processes that it started, is killed. A process is
    killed only where it is still the one that was seen below the command: by its start time.
    asked says that the interrupt of the session has reached the command already, as one from
    the terminal does: it is given its time before it is asked again, since a second interrupt
    would cut short what the first one started.
    """
    seen, ended = below(process.pid), False
    if asked:
        try:
            process.wait(timeout=grace)
            ended = True
        except subprocess.TimeoutExpired:
            pass
    if not ended:
        try:
            process.send_signal(signal.SIGINT)
        except OSError:
            pass
        try:
            process.wait(timeout=grace)
            ended = True
        except subprocess.TimeoutExpired:
            pass
    seen.update(below(process.pid))
    killed = 0
    if not ended:
        process.kill()
        killed += 1
    for pid, started in sorted(seen.items()):
        if started is not None and start_of(pid) == started:
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except OSError:
                pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    return (("it ended within" if ended else "it did not end within") + f" {grace} s of the interrupt it was sent"
            + (f"; {killed} process(es) of it were killed" if killed else "; nothing of it was left to kill"))


# ---------------------------------------------------------------- the host, behind one seam
class Site:
    """Everything that this tool asks of the machine it runs on. A unit case answers through a double of it."""

    def host(self):
        return platform.node()

    def python(self, root):
        mine = Path(root) / "isac" / "bin" / "python"
        return str(mine) if mine.is_file() else sys.executable

    def now(self):
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def clock(self):
        return time.monotonic()

    def environment(self, root):
        """The environment of a tool that this tool starts: that of the gates, and no source path (rule 45)."""
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        venv = Path(root) / "isac"
        if venv.is_dir():
            env.update(VIRTUAL_ENV=str(venv), PATH=str(venv / "bin") + os.pathsep + env.get("PATH", ""))
        return env

    def run(self, command, log, timeout, root, env=None):
        """One command with its output in a log. Returns (status, its last line as one line of text)."""
        command = [str(word) for word in command]
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "wb") as stream:
            stream.write((shlex.join(command) + "\n").encode())
            stream.flush()
            try:
                process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=str(root),
                                           env=env or self.environment(root))
            except OSError as error:
                stream.write(f"{type(error).__name__}: {error}\n".encode())
                process, status = None, 127
            if process is not None:
                try:
                    status = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    said = stop_tree(process, self.grace_s)
                    stream.write(f"run_workshop: stopped after {timeout} s: {said}\n".encode())
                    status = 124
                except BaseException:
                    # The session is stopped by hand, or the runner fails: the command is not left behind, and it is
                    # given its time to restore what it changed.
                    said = stop_tree(process, self.grace_s, asked=True)
                    stream.write(f"run_workshop: stopped with its session: {said}\n".encode())
                    raise
        text = Path(log).read_text(errors="replace").strip().splitlines()
        return status, cp.printable(text[-1] if len(text) > 1 else "")

    grace_s = GRACE_S

    def free_bytes(self, path):
        """The free space of the file system that holds a path, or None where it cannot be read."""
        path = Path(path)
        while not path.exists() and path != path.parent:
            path = path.parent
        try:
            return shutil.disk_usage(path).free
        except OSError:
            return None

    def tree_bytes(self, path):
        """The bytes of every file below a directory, or None where it is not on this host."""
        path = Path(path)
        if not path.is_dir():
            return None
        total = 0
        for directory, _, names in os.walk(path):
            for name in names:
                try:
                    total += os.lstat(os.path.join(directory, name)).st_size
                except OSError:
                    continue
        return total

    def git(self, root, *words):
        if not (Path(root) / ".git").exists():
            return None
        found = subprocess.run(["git", "-C", str(root), *words], capture_output=True, text=True, check=False)
        return found.stdout.strip() if found.returncode == 0 else None

    def commit(self, root):
        return self.git(root, "rev-parse", "HEAD")

    def changed(self, root):
        """What Git reports as changed or untracked, or None where the tree holds no Git metadata."""
        found = self.git(root, "status", "--short")
        return None if found is None else [line for line in found.splitlines() if line.strip()]

    def state(self, protocol_host, lists):
        """The state of the GPU of this host, as the lists name it: full_device, mig_off or mig_on."""
        states = lists["hosts"][protocol_host]["states"]
        if states == [cp.FULL_DEVICE]:
            return cp.FULL_DEVICE
        try:
            found = subprocess.run(["nvidia-smi", "--query-gpu=mig.mode.current", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=120, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise CampaignError(f"the state of MIG on this host cannot be read: {error}") from None
        words = [line.strip().lower() for line in found.stdout.splitlines() if line.strip()]
        if found.returncode != 0 or not words:
            raise CampaignError("nvidia-smi names no state of MIG on this host: " + cp.printable(found.stderr or found.stdout))
        return "mig_on" if words[0] == "enabled" else "mig_off"

    def hold(self, root, run_id, log):
        return self.run([self.python(root), "scripts/demo_guard.py", "lock", "--hold", run_id, "--pid", str(os.getpid())],
                        log, 600, root)[0] == 0

    def release(self, root, log):
        self.run([self.python(root), "scripts/demo_guard.py", "lock", "--release", "--pid", str(os.getpid())],
                 Path(str(log) + ".release"), 600, root)

    def host_state(self, root, directory, phy_cpus):
        """The host state of rule 6 beside a session: (recorded, quiet, what was said)."""
        target = Path(directory) / "host_state.json"
        command = [self.python(root), "scripts/host_state.py", "record", "--output", target]
        status, last = self.run(command + (["--phy-cpus", phy_cpus] if phy_cpus else []),
                                Path(directory) / "host-state.log", 300, root)
        if status != 0 or not target.is_file():
            return False, False, f"scripts/host_state.py record ended with status {status}: {last}"
        status, last = self.run([self.python(root), "scripts/host_state.py", "check", target],
                                Path(directory) / "host-quiet.log", 300, root)
        return True, status == 0, last


# ---------------------------------------------------------------- what a call works with
class Context:
    """The tree, the host and the records of the protocol, read once for a call."""

    def __init__(self, root=ROOT, site=None, say=print, results=None, records=RECORDS, quick=False):
        self.root, self.site, self.say, self.quick = Path(root), site or Site(), say, bool(quick)
        self.records_dir = self.root / records
        self.records = ws.Records(self.records_dir)
        self.protocol, self.cells = self.records.protocol, self.records.cells
        self.lists = cp.load_json(self.records_dir / cp.LISTS_FILE)
        cp.check_lists(self.lists)
        self.results = Path(results) if results else self.root / self.lists["results_root"]
        self.host = self.site.host()
        self.profile = self._profile()
        self.protocol_host = self.profile["protocol_host"]
        self.coverage = cp.coverage(self.lists, self.cells)
        self.cells_of = cp.cells_of_units(self.coverage)

    def _profile(self):
        path = self.root / PROFILES / f"{self.host}.json"
        if not path.is_file():
            raise CampaignError(f"this host, {self.host}, has no profile {path.relative_to(self.root)}: a host of the "
                                "campaign is a host-profile/v1 record of the tree, as I-12 wrote it for the station")
        profile = cp.load_json(path)
        if profile.get("protocol_host") not in self.lists["hosts"]:
            raise CampaignError(f"the profile of {self.host} names the host {profile.get('protocol_host')!r} of the protocol, "
                                "which the lists do not hold")
        return profile

    def shown(self, path):
        try:
            return str(Path(path).resolve().relative_to(self.root.resolve()))
        except ValueError:
            return str(path)

    def host_dir(self, entries):
        return cp.host_directory(self.results, entries, self.protocol, self.host, self.quick)

    def named(self, entries, given):
        """The seal that a run on held-out entries names, held against the records of the tree. None for a rehearsal."""
        if entries != "held_out":
            return None
        seal = cp.check_frozen(self.protocol, (self.records_dir / ws.CELLS_FILE).read_bytes())
        if not given or len(given) < 16 or not seal.startswith(given.lower()):
            raise CampaignError("a run on held-out entries names the frozen protocol by its seal: --protocol with its "
                                f"first 16 digits or more. The tree holds the seal {seal[:16]}, and the run names {given!r}")
        held = (self.protocol.get(ws.CAMPAIGN_FIELD) or {}).get("lists", {}).get("sha256")
        if held != cp.file_sha256(self.records_dir / cp.LISTS_FILE):
            raise CampaignError("the lists of the campaign have another hash than the frozen protocol holds: a changed "
                                "unit is a new version")
        return seal


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="ascii")
    return path


def write_new(path, value):
    if Path(path).exists():
        raise CampaignError(f"{path} already exists. Evidence is never overwritten.")
    return write_json(path, value)


# ---------------------------------------------------------------- one unit
def job_dir(host_dir, unit_id):
    return Path(host_dir) / "units" / unit_id / "job"


def run_name(ctx, entries, unit, repetition, attempt):
    """The name of one attempt of a unit inside the records of an accepted driver: letters, digits and hyphens.

    An accepted driver names its run by the directory above the one it writes into, and that
    name is in its plans and in every record it leaves. The name says the stage (q for a quick
    run, r for the rehearsal, w and the version for the collection), the unit, the repetition
    and the attempt, so that no two attempts of a host carry one name.
    """
    word = "q" if ctx.quick else "r" if cp.entries_of(entries)["stage"] == "rehearsal" else f"w{ctx.protocol['version']}"
    text = f"i15-{word}-{unit}-r{repetition}a{attempt}".lower()
    return "".join(letter if letter.isalnum() and letter.isascii() else "-" for letter in text)


def step_command(ctx, unit, number, step, out, entries, seal, quick, run=""):
    """The command of one step of a unit, as a list of words."""
    python, host_dir = ctx.site.python(ctx.root), ctx.host_dir(entries)
    if step["kind"] == "process":
        def word(text):
            if text.startswith("{config:") and text.endswith("}"):
                name = text[len("{config:"):-1]
                quick_file = ctx.root / "configs" / "integration" / f"{name}_check.json"
                return str(Path("configs") / "integration" / (f"{name}_check.json" if quick and quick_file.is_file()
                                                             else f"{name}.json"))
            return text.replace("{python}", python).replace("{out}", str(out)).replace("{root}", str(ctx.root)) \
                .replace("{run}", run)
        return [word(text) for text in step["command"]]
    command = [python, STAGE_TOOL, "--lists", str(ctx.records_dir / cp.LISTS_FILE), "--unit", unit["id"], "--step",
               str(number), "--job", str(out), "--units", str(host_dir / "units"), "--entries", entries]
    if seal:
        command += ["--protocol", seal]
    return command + (["--quick"] if quick else [])


def run_unit(ctx, found, session, item, unit, lines, entries, seal, quick, record_path):
    """One attempt of one unit, as one line of the record. Returns the line.

    A fault of this tool itself while it runs an attempt is a failed attempt, with the fault as
    its reason and its trace beside it: a session of hours does not end at one unit.
    """
    site, host_dir = ctx.site, ctx.host_dir(entries)
    cells = ctx.cells_of.get(unit["id"], [])
    number = cp.next_attempt(lines, unit["id"], item["repetition"])
    attempt = host_dir / "units" / unit["id"] / "attempts" / f"r{item['repetition']}-a{number}"
    began, clock, written = site.now(), site.clock(), []

    def line(outcome, reason, inputs=None, steps=None, note=None):
        made = cp.line_of(found, session, item, unit, cells, number, outcome, reason, began, site.now(),
                          round(site.clock() - clock, 3), ctx.shown(attempt), inputs, steps)
        if note:
            made["note"] = cp.printable(note, 1200)
        written.append(cp.append_line(record_path, made))
        return written[-1]

    if attempt.exists():
        raise CampaignError(f"{ctx.shown(attempt)} already exists. Evidence is never overwritten.")
    try:
        return attempt_unit(ctx, session, item, unit, lines, entries, seal, quick, host_dir, number, attempt, began, line)
    except KeyboardInterrupt:
        raise
    except Exception as error:  # noqa: BLE001 - whatever it is, it is one attempt and not the session
        if written:
            return written[-1]
        try:
            attempt.mkdir(parents=True, exist_ok=True)
            (attempt / FAULT_FILE).write_text(traceback.format_exc(), encoding="ascii", errors="replace")
        except OSError:
            pass
        return line("failed", f"a fault of the runner itself, {type(error).__name__}: {error} "
                              f"({ctx.shown(attempt / FAULT_FILE)})")


def attempt_unit(ctx, session, item, unit, lines, entries, seal, quick, host_dir, number, attempt, began, line):
    """What one attempt does: its inputs, its lock, its steps and its line."""
    site = ctx.site
    try:
        inputs = cp.inputs_of(unit, ctx.lists, ctx.protocol, ctx.root, DATA_ROOT)
    except CampaignError as error:
        return line("refused", str(error))
    before = [old for old in lines if old["unit"] == unit["id"] and old["outcome"] == "executed"]
    moved = cp.changed_inputs(inputs, before[-1]["inputs_sha256"]) if before else []
    if moved:
        return line("refused", f"the input {moved[0]} has another hash than at the executed attempt of this unit in "
                               f"{before[-1]['directory']}: a unit is collected on one set of inputs", inputs)
    done = cp.executed(lines)
    waiting = [name for name in unit["needs"] if (name, 1) not in done]
    if waiting:
        return line("refused", f"the unit reads what {waiting[0]} leaves, and the record holds no executed attempt of it",
                    inputs)
    attempt.mkdir(parents=True)
    out = job_dir(host_dir, unit["id"]) if unit["list"] == "dataset" else attempt / "out"
    out.mkdir(parents=True, exist_ok=True)
    run = run_name(ctx, entries, unit["id"], item["repetition"], number)
    if unit["list"] == "timed":
        (out / run).mkdir(exist_ok=True)   # the directory that names the run of an accepted driver
    write_new(attempt / BEGAN_FILE, {"unit": unit["id"], "repetition": item["repetition"], "attempt": number,
                                     "order": item["order"], "began_utc": began, "session": session["session"],
                                     "inputs_sha256": inputs, "out": ctx.shown(out), "run": run})
    held, steps, outcome, reason, kept = False, [], "executed", None, []
    try:
        if unit["lock"] == "runner":
            held = site.hold(ctx.root, f"{session['session']}-{unit['id']}", attempt / "lock.log")
            if not held:
                return line("refused", "the host is not free: a deployment of the demonstration, an MPS client or another "
                                       f"run of the study holds it ({ctx.shown(attempt / 'lock.log')})", inputs)
        for index, step in enumerate(unit["steps"], 1):
            command = step_command(ctx, unit, index, step, out, entries, seal, quick, run)
            log = attempt / f"step-{index}.log"
            started = site.clock()
            status, last = site.run(command, log, unit["timeout_s"], ctx.root)
            expects = step["expects"].replace("{run}", run) if step.get("expects") else None
            missing = expects is not None and not (out / expects).is_file()
            steps.append({"step": index, "kind": step["kind"], "adapter": step.get("adapter"), "status": status,
                          "seconds": round(site.clock() - started, 3), "log": ctx.shown(log)})
            if status != 0 and not missing and step.get("adverse"):
                # The driver ran to its end and wrote its grade. Where every check that it failed is an adverse result
                # that the step declares, the launch is kept with what it showed, and it is not repeated until it passes.
                adverse, failures = adverse_of(out / expects, step["adverse"])
                if adverse and not failures:
                    steps[-1]["adverse"] = adverse
                    kept += [f"{found_['case']} {found_['check']}: {found_['detail']}" for found_ in adverse]
                    continue
            if status != 0 or missing:
                outcome = "failed"
                said, more = cp.failed_lines(log.read_text(errors="replace") if log.is_file() else "")
                steps[-1]["failed_lines"] = said
                why = " | ".join(said) + (f" | and {more} more" if more else "") if said else last
                reason = (f"step {index} ({step.get('adapter') or 'process'}) ended with status {status}: {why} "
                          f"({ctx.shown(log)})" if status != 0 else
                          f"step {index} left no {expects} in {ctx.shown(out)} ({ctx.shown(log)})")
                break
    except KeyboardInterrupt:
        line("interrupted", "the attempt was stopped by hand", inputs, steps)
        raise
    finally:
        if held:
            site.release(ctx.root, attempt / "lock.log")
    note = None if not kept or outcome != "executed" else (
        f"{len(kept)} check(s) of the driver failed, each an adverse result that its step declares. The launch is kept "
        "with what it showed: " + " | ".join(kept))
    made = line(outcome, reason, inputs, steps, note)
    write_json(attempt / UNIT_FILE, {"schema": cp.UNIT_SCHEMA, "line": made, "out": ctx.shown(out)})
    return made


def adverse_of(path, declared):
    """The failed checks of the grade record that a process left, apart: (adverse results, failures)."""
    try:
        grade = cp.load_json(path)
    except (CampaignError, OSError, ValueError) as error:
        return [], [{"case": None, "check": None, "detail": f"the grade record cannot be read: {error}"}]
    return cp.adverse_results(grade, declared)


def close_interrupted(ctx, found, session, units, lines, entries, record_path):
    """Attempts that an earlier start began and never wrote into the record: each becomes a line interrupted."""
    host_dir, known = ctx.host_dir(entries), {line["directory"] for line in lines}
    by_id = {unit["id"]: unit for unit in ctx.lists["units"]}
    made = []
    for began in sorted(host_dir.glob("units/*/attempts/*/" + BEGAN_FILE)):
        attempt = began.parent
        if ctx.shown(attempt) in known:
            continue
        kept = cp.load_json(began)
        unit = by_id.get(kept["unit"])
        if unit is None:
            continue
        item = {"unit": kept["unit"], "list": unit["list"], "repetition": kept["repetition"], "order": kept["order"],
                "sample": kept["repetition"] > 0}
        line = cp.line_of(found, dict(session, session=kept["session"]), item, unit, ctx.cells_of.get(unit["id"], []),
                          kept["attempt"], "interrupted", "an earlier start began this attempt and wrote no line for it",
                          kept["began_utc"], None, None, ctx.shown(attempt), kept["inputs_sha256"], [])
        made.append(cp.append_line(record_path, line))
        ctx.say(f"NOTE  {cp.INDEX} {kept['unit']}: the attempt in {ctx.shown(attempt)} was interrupted, and is in the "
                "record as that")
    return made


# ---------------------------------------------------------------- the preflight of a session
SPACE_FLOOR = 5 * 10 ** 9     # below this much free space no session starts


def space_of(ctx, which, entries):
    """The free space for the results, against what the units of the dataset of this host are taken to write.

    A unit of the dataset forms again what the job of its build step formed, for the groups of
    its run. What that job holds for the cell of the unit, on this host, is the measure: once
    for a rehearsal, and one and a half times for the campaign, which adds a group. A unit that
    has a job directory here already has written, and is left out. Returns {"free_bytes",
    "estimate_bytes", "factor", "units": {unit: bytes of its kept job}}.
    """
    site = ctx.site
    stage = cp.entries_of(entries)["stage"] if entries in cp.ENTRIES else "rehearsal"
    made = {"free_bytes": site.free_bytes(ctx.results), "estimate_bytes": 0, "factor": SPACE_FACTOR[stage], "units": {}}
    if which == "timed":
        return made
    try:
        host_dir = ctx.host_dir(entries)
    except (CampaignError, KeyError):
        host_dir = None
    for unit in ctx.lists["units"]:
        if not unit["built"] or unit["list"] != "dataset" or unit["host"] != ctx.protocol_host:
            continue
        if host_dir is not None and job_dir(host_dir, unit["id"]).exists():
            continue
        kept = [step["kept"] for step in unit["steps"] if step["kind"] == "decide" and step.get("kept")] \
            or list(unit["inputs"].get("kept") or [])
        cell = next((step["cell"] for step in unit["steps"] if step.get("cell")), None)
        if not kept or cell is None or kept[-1] not in ctx.lists["kept"]:
            continue
        size = site.tree_bytes(ctx.root / ctx.lists["kept"][kept[-1]]["directory"] / cell)
        if size:
            made["units"][unit["id"]] = size
    made["estimate_bytes"] = int(made["factor"] * sum(made["units"].values()))
    return made


def preflight(ctx, directory, which, entries):
    """What is checked before the first unit of a session. Returns (problems that stop it, notes, facts)."""
    site, problems, notes, facts = ctx.site, [], [], {"checks": {}}
    directory = Path(directory)
    held = site.hold(ctx.root, f"{cp.INDEX.lower()}-preflight", directory / "lock.log")
    if held:
        site.release(ctx.root, directory / "lock.log")
    else:
        problems.append("the host is not free: a deployment of the demonstration, an MPS client or another run of the "
                        f"study holds it ({ctx.shown(directory / 'lock.log')})")
    facts["lock_free"] = held
    for check in ctx.lists["preflight"]:
        if ctx.protocol_host not in check["hosts"] or (which is not None and which not in check.get("lists", cp.LISTS)):
            continue
        command = [word.replace("{python}", site.python(ctx.root)) for word in check["command"]]
        status, last = site.run(command, directory / f"preflight-{check['id']}.log", check["timeout_s"], ctx.root)
        facts["checks"][check["id"]] = {"status": status, "last": last}
        if status != 0:
            problems.append(f"the check {check['id']} failed with status {status}: {last} "
                            f"({ctx.shown(directory / ('preflight-' + check['id'] + '.log'))}): {check['what']}")
    engines = (ctx.protocol.get("engines") or {}).get(ctx.protocol_host) or []
    device = (ctx.profile.get("gpu") or {}).get("name")
    wrong = [engine["artifact"] for engine in engines if engine.get("device") != device]
    facts["engines"] = {"host": ctx.protocol_host, "device": device, "held": len(engines), "of_another_device": wrong}
    if not engines:
        problems.append(f"the protocol holds no engine of the host {ctx.protocol_host}: an engine is built on the host that "
                        "runs it and is in the protocol by hash")
    elif wrong:
        problems.append(f"the engine of {wrong[0]} in the protocol was built on another device than {device}, the GPU of "
                        "this host by its profile")
    space = space_of(ctx, which, entries)
    facts["space"] = space
    if space["free_bytes"] is not None:
        need = space["estimate_bytes"]
        text = (f"{space['free_bytes'] / 1e9:.0f} GB are free for {ctx.shown(ctx.results)}"
                + (f"; the {len(space['units'])} unit(s) of the dataset that have no job directory here yet are taken to "
                   f"write about {need / 1e9:.0f} GB, {space['factor']:g} times what the kept jobs of their build steps hold"
                   if need else ""))
        if space["free_bytes"] < max(need, SPACE_FLOOR):
            problems.append(text + ": a session would run out of space after hours. Free space first")
        else:
            notes.append(text)
    recorded, quiet, said = site.host_state(ctx.root, directory, (ctx.profile.get("cpus") or {}).get("phy"))
    facts["host_state"] = {"recorded": recorded, "quiet": quiet, "said": said}
    if not recorded:
        problems.append(f"the host state was not recorded: {said}")
    elif not quiet:
        timed = which in (None, "timed")
        text = f"this is no quiet host: {said} ({ctx.shown(directory / 'host-quiet.log')})"
        if timed and entries == "held_out":
            problems.append(text + ". A timed session of the campaign runs on a quiet host (rule 6)")
        else:
            notes.append(text + (". A level that this rehearsal derives says so" if timed else
                                 ". The units of the dataset are not timed"))
    return problems, notes, facts


# ---------------------------------------------------------------- a session
def run_session(ctx, entries, which=None, only=None, stop=False, uncommitted=False, given=None, retries=cp.RETRIES,
                again=None):
    """One call of run: the units of this host that the record does not hold as executed. Returns (lines, order, status).

    An attempt that failed is run again at once, at most retries times, each a line of its own:
    a session ends with every attempt of its order executed, or it says which one failed, how
    often and with which words of its driver. A unit that still fails is left, and the session
    goes on to the next one, which may be refused where it reads what the failed one leaves.

    again names units of the dataset that a rehearsal runs once more although its record holds
    them as executed: a further attempt, a line of its own, in the job directory of the unit,
    whose stages keep every record they have and make again what they set aside. A unit of
    the collection is collected once and is not run again.
    """
    site, quick = ctx.site, ctx.quick
    host_dir = ctx.host_dir(entries)   # a quick run on held-out entries is refused here, before anything is read
    seal = ctx.named(entries, given)
    found = cp.check_entries(entries, ctx.protocol, seal)
    bound = cp.check_campaign_field(ctx.protocol).get("derived_levels")
    if found["stage"] != "rehearsal" and bound:
        # The levels that the freeze bound are those that this collection is reported beside.
        levels = ctx.records_dir / cp.DERIVED_FILE
        if not levels.is_file() or cp.file_sha256(levels) != bound["sha256"]:
            raise CampaignError(f"{ctx.shown(levels)} is not the record that the frozen protocol binds by the hash "
                                f"{bound['sha256'][:16]}: the derived levels are those of the rehearsal, and a level that "
                                "is derived behind the freeze is of no version of the protocol")
    state = site.state(ctx.protocol_host, ctx.lists)
    units = cp.session_units(ctx.lists, ctx.protocol_host, state, which, only)
    rehearsal = found["stage"] == "rehearsal"
    order = cp.attempts_of(units, ctx.protocol["resampling"]["seed"], rehearsal)
    again = sorted(set(again or []))
    if again and not rehearsal:
        raise CampaignError("--again runs a unit of a rehearsal once more: a unit of the collection is collected once")
    for name in again:
        if not any(unit["id"] == name and unit["list"] == "dataset" for unit in units):
            raise CampaignError(f"--again names a built unit of the dataset that this session runs, and {name!r} is none: "
                                "a timed unit is not run again, and with --unit the unit is named there as well")
    record_path = host_dir / cp.CAMPAIGN_FILE
    changed = site.changed(ctx.root)
    if changed and not (rehearsal and uncommitted):
        raise CampaignError(f"the tree holds {len(changed)} changed or untracked file(s), {changed[0].strip()} among them: a "
                            "run that will be cited starts on a committed tree (rules 27 and 34)"
                            + (". A rehearsal may be asked to run on it and says so: --uncommitted" if rehearsal else ""))
    number = 1 + len(list((host_dir / "sessions").iterdir())) if (host_dir / "sessions").is_dir() else 1
    session_dir = host_dir / "sessions" / str(number)
    word = cp.QUICK_STAGE if ctx.quick else found["stage"]
    session = {"schema": cp.SESSION_SCHEMA, "session": f"{word}-{ctx.host}-{state}-{number}", "host": ctx.host,
               "protocol_host": ctx.protocol_host, "state": state, "commit": site.commit(ctx.root),
               "committed": None if changed is None else not changed, "entries": entries, "stage": found["stage"],
               "protocol": found["protocol"], "quick": bool(quick), "list": which, "only": only, "began_utc": site.now()}
    session_dir.mkdir(parents=True)
    ctx.say(f"NOTE  {cp.INDEX} session {session['session']}: {len(units)} unit(s) of the host {ctx.protocol_host} in the "
            f"state {state}, {len(order)} attempt(s) in the order of the protocol, on {entries} entries "
            f"({'a quick run, which is no rehearsal' if ctx.quick else found['stage']}); evidence under "
            f"{ctx.shown(host_dir)}")
    problems, notes, facts = preflight(ctx, session_dir, which, entries)
    for text in notes:
        ctx.say(f"NOTE  {cp.INDEX} preflight: {text}")
    session.update(preflight=facts, order=order)
    if problems:
        session.update(ended_utc=site.now(), refused=problems)
        write_new(session_dir / SESSION_FILE, session)
        raise CampaignError("the session does not start: " + "; ".join(problems))
    lines = cp.read_lines(record_path)
    lines += close_interrupted(ctx, found, session, units, lines, entries, record_path)
    by_id = {unit["id"]: unit for unit in units}
    due = {(item["unit"], item["repetition"]) for item in cp.remaining(order, lines)}
    once_more = [item for item in order if item["unit"] in again and (item["unit"], item["repetition"]) not in due]
    for item in once_more:
        ctx.say(f"NOTE  {cp.INDEX} {item['unit']} r{item['repetition']}: the record holds it as executed, and it is run "
                "once more as a further attempt in its job directory (--again)")
    left = [item for item in order if (item["unit"], item["repetition"]) in due or item in once_more]
    left, ran = cp.with_warmup(left, order), []
    if not left:
        ctx.say(f"NOTE  {cp.INDEX} every attempt of this order is in the record as executed: nothing is run again")
    try:
        for item in left:
            unit, again = by_id[item["unit"]], 0
            while True:
                ctx.say(f"NOTE  {cp.INDEX} {unit['id']} r{item['repetition']}: started {site.now()}"
                        + ("" if item["sample"] else " (the warm-up of the session, which is no sample)")
                        + (f" (again, {again} of at most {retries})" if again else ""))
                line = run_unit(ctx, found, session, item, unit, lines, entries, seal, quick, record_path)
                lines.append(line)
                ran.append(line)
                kind = "PASS" if line["outcome"] == "executed" else "FAIL"
                ctx.say(f"{kind}  {cp.INDEX} {unit['id']} r{item['repetition']} attempt {line['attempt']}: "
                        f"{line['outcome']} in {line['seconds']:.0f} s" + (f": {line['reason']}" if line["reason"] else "")
                        + f" ({line['directory']})")
                if line.get("note"):
                    ctx.say(f"NOTE  {cp.INDEX} {unit['id']} r{item['repetition']} attempt {line['attempt']}: {line['note']}")
                if line["outcome"] != "failed" or again >= retries or stop:
                    break
                again += 1
            if line["outcome"] != "executed" and stop:
                break
    finally:
        session.update(ended_utc=site.now(), attempts=[{"unit": line["unit"], "repetition": line["repetition"],
                                                        "attempt": line["attempt"], "outcome": line["outcome"]}
                                                       for line in ran])
        write_new(session_dir / SESSION_FILE, session)
    left = cp.remaining(order, lines)
    return lines, order, 0 if not left else 1


# ---------------------------------------------------------------- commands
def cmd_plan(ctx, args):
    made = cp.check_all(ctx.records_dir)
    state = args.state or ctx.site.state(ctx.protocol_host, ctx.lists)
    ctx.say(f"run_workshop: protocol {ctx.protocol['protocol']} version {ctx.protocol['version']}, "
            f"{ctx.protocol['status']}; this host, {ctx.host}, is the host {ctx.protocol_host} of the protocol in the "
            f"state {state}; the data of the campaign lies under {ctx.shown(ctx.results)}")
    for unit in ctx.lists["units"]:
        cells = ctx.cells_of.get(unit["id"], [])
        here = unit["host"] == ctx.protocol_host and state in unit["states"]
        ctx.say(f"  {unit['list']:8s} {unit['id']:20s} {unit['host']:8s} {'/'.join(unit['states']):16s} "
                f"{len(cells):3d} cell(s), {len(unit['steps'])} step(s), "
                + ("built" if unit["built"] else "NOT BUILT") + ("" if here or not unit["built"] else ", of another host or state"))
        if not unit["built"]:
            ctx.say(f"           owed: {unit['owed']}")
    cover = made["coverage"]
    ctx.say(f"  {cover['cells']} cells: {cover['realized']} realized by a built unit, {cover['blocked']} blocked, "
            f"{cover['withdrawn']} withdrawn, {len(cover['unit_not_built'])} of a unit that is not built, "
            f"{len(cover['without_a_unit'])} without a unit, {len(cover['to_block'])} that a rule writes as blocked or as "
            "withdrawn and that are still planned")
    for name in cover["without_a_unit"][:8]:
        ctx.say(f"    without a unit: {name}")
    units = cp.session_units(ctx.lists, ctx.protocol_host, state, args.list, args.unit)
    for entries in ([args.entries] if args.entries else list(cp.ENTRIES)):
        order = cp.attempts_of(units, ctx.protocol["resampling"]["seed"], cp.entries_of(entries)["stage"] == "rehearsal")
        ctx.say(f"  on {entries} entries this host runs {len(order)} attempt(s): "
                + ", ".join(f"{item['unit']} r{item['repetition']}" for item in order[:12])
                + (f" and {len(order) - 12} more" if len(order) > 12 else ""))
    ctx.say(f"  {made['comparisons']['comparisons']} comparisons would be declared by a freeze of this draft, stated "
            f"{made['comparisons']['stated']} times over their scopes and deadlines")
    freezable = not cover["without_a_unit"] and not cover["unit_not_built"] and not cover["to_block"]
    ctx.say("run_workshop: the plan resolves; nothing was launched or written. "
            + ("Every planned cell has a built unit" if freezable else
               "A freeze is refused until every planned cell has a built unit or is blocked with its reason"))
    return 0


def cmd_block(ctx, args):
    found = cp.blocked_by_rules(ctx.lists, ctx.cells)
    if ctx.protocol["status"] != "draft" and found:
        raise CampaignError("the protocol is frozen: a cell is written as blocked or as withdrawn before the freeze")
    for name, reason in found:
        ctx.say(f"  {name}: {reason[:200]}")
    if args.write and found:
        made, changed = cp.apply_blocked(ctx.lists, ctx.cells)
        (ctx.records_dir / ws.CELLS_FILE).write_text(cp.cells_text(made), encoding="ascii")
        states = cp.states_by_rules(ctx.lists, ctx.cells)
        ctx.say(f"run_workshop: {len(changed)} cell(s) written in {ctx.shown(ctx.records_dir / ws.CELLS_FILE)}: "
                + ", ".join(f"{sum(status == name for status, _ in states.values())} as {name}"
                            for name in ("blocked", "withdrawn")))
    else:
        ctx.say(f"run_workshop: {len(found)} planned cell(s) are blocked or withdrawn by a rule of the lists"
                + ("" if not found else ": write them with --write"))
    return 0


def cmd_preflight(ctx, args):
    directory = ctx.results / "preflight" / f"{ctx.host}-{ctx.site.now().replace(':', '')}"
    directory.mkdir(parents=True)
    problems, notes, facts = preflight(ctx, directory, args.list, args.entries or "validation")
    write_json(directory / "preflight.json", {"host": ctx.host, "problems": problems, "notes": notes, "facts": facts})
    for text in notes:
        ctx.say(f"NOTE  {cp.INDEX} preflight: {text}")
    for text in problems:
        ctx.say(f"FAIL  {cp.INDEX} preflight: {text}")
    ctx.say(f"run_workshop: the preflight of {ctx.host} " + ("passed" if not problems else "found what stops a session")
            + f" ({ctx.shown(directory)})")
    return 1 if problems else 0


def cmd_run(ctx, args):
    lines, order, status = run_session(ctx, args.entries, args.list, args.unit, args.stop, args.uncommitted, args.protocol,
                                       args.retries, args.again)
    found = cp.summary_of([line for line in lines if line["host"] == ctx.host], order)
    ctx.say(f"run_workshop: {len(order) - len(found['remaining'])} of {len(order)} attempt(s) of this order are executed"
            + ("" if not found["remaining"] else "; still to run: " + ", ".join(found["remaining"][:10])))
    for name in sorted({text.rsplit(" r", 1)[0] for text in found["remaining"] or []}):
        last = (found["units"].get(name) or {}).get("last_reason")
        if last:
            ctx.say(f"run_workshop: {name}, its last attempt that was not executed: {last}")
    if ctx.quick:
        ctx.say("run_workshop: a quick run shows that the units launch. It is no rehearsal: python scripts/run_workshop.py "
                "run --entries validation")
    elif args.entries == "validation" and status == 0:
        ctx.say("run_workshop: write what this host showed into the tree: python scripts/run_workshop.py record")
    return status


def cmd_status(ctx, args):
    state = args.state or ctx.site.state(ctx.protocol_host, ctx.lists)
    units = cp.session_units(ctx.lists, ctx.protocol_host, state)
    for entries in (("validation",) if ctx.quick else tuple(cp.ENTRIES)):
        path = ctx.host_dir(entries) / cp.CAMPAIGN_FILE
        lines = cp.read_lines(path)
        order = cp.attempts_of(units, ctx.protocol["resampling"]["seed"], entries == "validation")
        found = cp.summary_of(lines, order)
        ctx.say(f"{cp.entries_of(entries)['stage']:10s} {ctx.shown(path)}: {found['lines']} line(s); "
                f"{len(order) - len(found['remaining'])} of {len(order)} attempt(s) of the state {state} executed")
        for name, item in sorted(found["units"].items()):
            ctx.say(f"    {name:20s} {item['executed']} executed of {item['attempts']} attempt(s)"
                    + (f", {sum(item['seconds']):.0f} s" if item["seconds"] else "")
                    + (f"; last not executed: {item['last_reason']}" if item["last_reason"] and not item["executed"] else ""))
    return 0


def ties_of_host(ctx, entries="validation"):
    """What the deciders of this host wrote of the ties of every frozen threshold."""
    made = []
    for path in sorted(ctx.host_dir(entries).glob("units/*/job/*/decide/*/summary.json")):
        found = cp.load_json(path)
        for item in found.get("artifacts", []):
            made.append({"unit": path.parts[-6], "cell": found.get("cell"), "adapter": found.get("adapter"),
                         "artifact": item["id"], "arm": item.get("arm"), "role": item.get("role"),
                         "ties": item["ties"], "windows": item["windows"], "reported_by": item["reported_by"]})
    return made


def spreads_of(path, summary):
    """The spread of the scores of each parity row of a summary, in the order of its rows, from the files of scores.

    A summary that was written before a row held its spread is read with its files: the row of
    an artifact and an arm is that of the validation file with the same artifact and arm, the
    first with the first where a step wrote several, as a statistic of the templates does.
    """
    job, files, taken, made = Path(path).parents[3], {}, {}, []
    for line in summary.get("artifacts") or []:
        if line.get("role") == "validation":
            files.setdefault((line["id"], line["arm"]), []).append(line["file"])
    for row in summary["parity"]["rows"]:
        key = (row["id"], row["arm"])
        number = taken.get(key, 0)
        taken[key] = number + 1
        mine = files.get(key) or []
        try:
            made.append(cp.spread_of(cp.load_json(job / mine[min(number, len(mine) - 1)])["scores"]) if mine else None)
        except (CampaignError, OSError, KeyError, ValueError):
            made.append(None)
    return made


def parity_of_host(ctx, entries="validation"):
    """What the deciders of this host wrote of the parity of their validation scores with the kept jobs."""
    made = []
    for path in sorted(ctx.host_dir(entries).glob("units/*/job/*/decide/*/summary.json")):
        summary = cp.load_json(path)
        made.append(cp.parity_entry(path.parts[-6], summary, spreads_of(path, summary)))
    return made


def cmd_record(ctx, args):
    entries = "validation"
    found = cp.check_entries(entries, ctx.protocol)
    state = args.state or ctx.site.state(ctx.protocol_host, ctx.lists)
    units = cp.session_units(ctx.lists, ctx.protocol_host, state)
    order = cp.attempts_of(units, ctx.protocol["resampling"]["seed"], True)
    lines = cp.read_lines(ctx.host_dir(entries) / cp.CAMPAIGN_FILE)
    session = {"host": ctx.host, "protocol_host": ctx.protocol_host, "state": state}
    record = cp.rehearsal_record(found, session, order, lines, ties_of_host(ctx), ctx.site.now(), parity_of_host(ctx))
    path = ctx.records_dir / cp.REHEARSAL_DIR / f"{ctx.host}-{state}.json"
    for name, unit in record["units"].items():
        ctx.say(f"  {name:20s} " + (f"executed in {unit['seconds']:.0f} s" if unit["executed"] else
                                    f"NOT EXECUTED: {unit['reason']}"))
    if not record["whole"] and not args.partial:
        # A record of a part is an untracked file that stops the run which would complete it. It is asked for by name.
        left = sum(not unit["executed"] for unit in record["units"].values())
        ctx.say(f"run_workshop: nothing was written: {left} of {len(record['units'])} unit(s) of {ctx.host} in the state "
                f"{state} have no executed attempt of a rehearsal, and a quick run is none. Run them first: python "
                "scripts/run_workshop.py run --entries validation. The record of a part is written with --partial")
        return 1
    write_json(path, record)
    depends = [item for item in record["ties"] if item["reported_by"] != "count"]
    ctx.say(f"  {len(record['ties'])} frozen threshold(s) were read against the scores of their rows; "
            f"{len(depends)} row(s) depend on the reading of a tie by more than one window and are reported by their "
            "area under the curve")
    for entry in record["parity"]:
        problem = cp.parity_problem(entry, ctx.lists)
        ctx.say(f"  parity {entry['unit']:14s} {entry['adapter']:14s} {entry['compared']} row(s), {entry['joined']} windows "
                "joined with the kept job, largest difference of a score "
                + ("none" if entry["largest_difference"] is None else f"{entry['largest_difference']:.3g}")
                + (", by arm: " + ", ".join(f"{arm} {value:.3g}" for arm, value in entry["by_arm"].items())
                   if entry["largest_difference"] else "")
                + ("; against the spread of its row: " + ", ".join(
                    f"{arm} " + ("no spread" if value is None else f"{value:.3g}")
                    for arm, value in entry["over_spread_by_arm"].items() if arm not in cp.REPEATED_ARMS and value != 0)
                   if any(value != 0 for arm, value in entry["over_spread_by_arm"].items()
                          if arm not in cp.REPEATED_ARMS) else "")
                + ("" if problem is None else f". BEYOND WHAT THE LISTS ALLOW: {problem}"))
    ctx.say(f"run_workshop: {ctx.shown(path)} written: " + ("every unit of this host and state was executed" if record["whole"]
                                                          else "units remain") + ". Commit it with the tree")
    return 0 if record["whole"] else 1


def cmd_derive(ctx, args):
    entries = "validation"
    rule = cp.check_campaign_field(ctx.protocol)["derivation"]
    state = args.state or ctx.site.state(ctx.protocol_host, ctx.lists)
    if state not in ctx.lists["hosts"][ctx.protocol_host]["states"]:
        raise CampaignError(f"the host {ctx.protocol_host} has no state {state!r}")
    lines = [line for line in cp.read_lines(ctx.host_dir(entries) / cp.CAMPAIGN_FILE)
             if line["outcome"] == "executed" and line["sample"] and line["state"] == state]
    if not lines:
        raise CampaignError(f"the rehearsal of this host holds no executed attempt in the state {state}: a level is "
                            "derived from its validation runs")
    cp.check_derived_inputs(rule, min(line["began_utc"] for line in lines), entries, ws.OPEN_GROUPS)
    by_cell, silent = {}, []
    for reader in ctx.lists["levels"]:
        files = taken = 0
        mine_units = [line for line in lines if line["unit"] in reader["units"]]
        for line in mine_units:
            out = ctx.root / line["directory"] / "out"
            for path in sorted(out.glob(reader["glob"])):
                relative = path.relative_to(out)
                if not cp.reads(reader, relative):
                    continue
                files += 1
                samples, read, left = cp.samples_of(reader, [path.read_text(encoding="ascii", errors="replace")])
                if not samples:
                    continue
                taken += len(samples)
                key = (reader["receiver"], cell_of_path(relative), reader["level"])
                entry = by_cell.setdefault(key, {"samples": [], "files": 0, "read": 0, "left": 0, "boundary": reader["boundary"]})
                entry["samples"] += samples
                entry["files"] += 1
                entry["read"] += read
                entry["left"] += left
        if mine_units and not taken:
            silent.append(f"{reader['level']} of {reader['receiver']}: {files} file(s) match {reader['glob']} under the "
                          f"executed attempts of {', '.join(sorted({line['unit'] for line in mine_units}))}, and none "
                          f"holds a line with {reader['value']}")
    for text in silent:
        ctx.say(f"NOTE  {cp.INDEX} derive: no sample for {text}")
    mine = {}
    for (receiver, cell, level), entry in sorted(by_cell.items()):
        try:
            made = dict(cp.derive(entry["samples"], rule), state="derived")
        except CampaignError as error:
            made = {"state": "not derived", "reason": str(error), "samples": len(entry["samples"])}
        made.update(files=entry["files"], lines_read=entry["read"], lines_left_out=entry["left"],
                    boundary=entry["boundary"])
        mine.setdefault(f"{ctx.host}:{state}:{receiver}", {}).setdefault(cell, {})[level] = made
        ctx.say(f"  {receiver:14s} {cell:11s} {level:16s} "
                + (f"{made['us']:.1f} us: the quantile {rule['quantile']:g} of {made['samples']} samples in "
                   f"{made['files']} file(s) is {made['quantile_us']:.1f} us, times {rule['margin']:g}"
                   if made["state"] == "derived" else f"not derived: {made['reason']}"))
    if not mine:
        raise CampaignError("no reader of the lists found a sample under the executed timed attempts of this host: "
                            "see the readers under levels in " + ctx.shown(ctx.records_dir / cp.LISTS_FILE))
    path = ctx.records_dir / cp.DERIVED_FILE
    hosts = cp.load_json(path)["hosts"] if path.is_file() else {}
    hosts = {name: found for name, found in hosts.items() if not name.startswith(f"{ctx.host}:{state}:")}
    hosts.update(mine)
    record = cp.derived_levels(ctx.records.levels, rule, hosts, ctx.site.now())
    if args.write:
        write_json(path, record)
        ctx.say(f"run_workshop: {ctx.shown(path)} written, under the status derived: it grades and ranks nothing. Commit "
                "it with the tree")
    else:
        ctx.say("run_workshop: nothing was written: --write keeps these levels beside the declared ones")
    return 0


def cell_of_path(path):
    """The cell profile that the path of a raw record names. A path that names none is of the demonstration cell.

    The attribution is by the names that the drivers give their run directories, and it is said
    with every level: a derived level is reported, and grades and ranks nothing.
    """
    text = "/" + Path(path).as_posix().lower() + "/"
    marks = ("ota_100mhz", "monolithic_100", "gnb100", "-100-", "-100/", "_100-", "_100/", "_100_", "-100.")
    return "ota_100mhz" if any(mark in text for mark in marks) else "demo_20mhz"


def registries_of(ctx):
    """What the kept jobs registered: {step: [artifact entries]}, each entry with its identifier and its hash.

    The artifacts of a registry are taken. The frozen records of the SDK baseline, which the
    registries of I-08 and I-08.5 hold beside them, are taken by the part of the step that
    builds the baseline units.
    """
    made = {}
    for name, job in sorted(ctx.lists["kept"].items()):
        for relative in job.get("registry") or []:
            path = ctx.root / job["directory"] / relative
            if not path.is_file():
                raise CampaignError(f"the registry {ctx.shown(path)} of the kept job of {job['index']} is not on this host: "
                                    "the freeze is made on the host that holds the kept jobs")
            found = cp.load_json(path)
            for entry in found.get("artifacts") or []:
                item = dict(entry)
                item["sha256"] = item.get("sha256") or item.pop("artifact_sha256", None)
                item.setdefault("cell_profile", item.pop("cell", None) if "cell" in item else None)
                item.setdefault("built_in", job["index"])
                item["registry"] = f"{job['directory']}/{relative}"
                item["registry_sha256"] = cp.file_sha256(path)
                made.setdefault(job["index"], []).append(item)
    return made


def cmd_freeze(ctx, args):
    if not args.by or not args.by.strip() or not args.by.isascii():
        raise CampaignError("a freeze names who freezes, in ASCII: --by NAME")
    changed = ctx.site.changed(ctx.root)
    if changed and not args.dry_run:
        raise CampaignError(f"the tree holds {len(changed)} changed or untracked file(s): the freeze is made on a "
                            "committed tree, which holds the records of every rehearsal")
    directory = ctx.records_dir / cp.REHEARSAL_DIR
    rehearsals = [cp.load_json(path) for path in sorted(directory.glob("*.json"))] if directory.is_dir() else []
    runner = {name: cp.file_sha256(ctx.root / name) for name in RUNNER_FILES}
    lists_sha256 = cp.file_sha256(ctx.records_dir / cp.LISTS_FILE)
    levels = ctx.records_dir / cp.DERIVED_FILE
    derived = {"sha256": cp.file_sha256(levels), "record": cp.load_json(levels)} if levels.is_file() else None
    protocol, cells, record = cp.freeze(ctx.records, ctx.lists, rehearsals, registries_of(ctx), runner, lists_sha256,
                                        args.by.strip(), ctx.site.now(), ctx.site.commit(ctx.root), args.cut,
                                        ctx.lists["comparisons"].get("scopes"), derived)
    ctx.say(f"run_workshop: protocol {protocol['protocol']} version {protocol['version']} freezes as {record['seal'][:16]}: "
            f"{record['cells']['planned']} planned, {record['cells']['blocked']} blocked and "
            f"{record['cells']['withdrawn']} withdrawn cells, {record['artifacts']} "
            f"artifacts by hash, {record['comparisons']['comparisons']} comparisons stated "
            f"{record['comparisons']['stated']} times, {len(rehearsals)} rehearsal record(s)")
    # The frozen records are written beside a copy of the tree's records first, and held there by both validators:
    # a freeze that does not validate leaves the tree as it was.
    with tempfile.TemporaryDirectory(prefix="ws-freeze-") as scratch:
        copy = Path(scratch) / "records"
        shutil.copytree(ctx.records_dir, copy)
        write_frozen(copy, protocol, cells, record)
        seal = cp.check_frozen(ws.Records(copy).protocol, (copy / ws.CELLS_FILE).read_bytes())
        ws.check_records(ws.Records(copy))
        cp.check_all(copy)
    if seal != record["seal"]:
        raise CampaignError("the seal of the frozen protocol does not read back as the freeze computed it")
    if args.dry_run:
        ctx.say("run_workshop: a dry run: the frozen records validate, and nothing was written")
        return 0
    write_frozen(ctx.records_dir, protocol, cells, record)
    archive = ctx.results / cp.stage_name("held_out", protocol) / "protocol" / seal[:16]
    archive.mkdir(parents=True, exist_ok=True)
    for name in (ws.PROTOCOL_FILE, ws.CELLS_FILE, ws.LEVELS_FILE, ws.CLAIMS_FILE, cp.LISTS_FILE, cp.FREEZE_FILE):
        shutil.copyfile(ctx.records_dir / name, archive / Path(name).name)
    tag = record["tag"]
    ctx.say(f"run_workshop: frozen. The records are in {ctx.shown(ctx.records_dir)} and a copy by hash in "
            f"{ctx.shown(archive)}. Commit and tag the tree, then pull it on the other host before its first session:")
    ctx.say(f"    git add {RECORDS} && git commit -m \"Workshop step I-15: protocol W version {protocol['version']} frozen "
            f"as {seal[:16]}\" && git tag {tag}")
    ctx.say(f"    python scripts/run_workshop.py run --entries held_out --protocol {seal[:16]}")
    return 0


def write_frozen(directory, protocol, cells, record):
    """The frozen records into a directory of records. The protocol keeps the order of its keys."""
    directory = Path(directory)
    (directory / ws.CELLS_FILE).write_text(cp.cells_text(cells), encoding="ascii")
    (directory / ws.PROTOCOL_FILE).write_text(json.dumps(protocol, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    write_json(directory / cp.FREEZE_FILE, record)


def cmd_files(ctx, args):
    entries = args.entries or "held_out"
    directory = ctx.host_dir(entries)
    if not directory.is_dir():
        raise CampaignError(f"this host holds no {ctx.shown(directory)}")
    record = cp.files_record(directory, ctx.host, ctx.site.now())
    write_json(directory / cp.FILES_FILE, record)
    relative = directory.relative_to(ctx.root) if directory.is_relative_to(ctx.root) else directory
    ctx.say(f"run_workshop: {len(record['files'])} files, {record['bytes'] / 1e9:.2f} GB, recorded by hash in "
            f"{ctx.shown(directory / cp.FILES_FILE)}")
    ctx.say("  Copy the directory to the same place in the checkout of the reference host, for example from there:")
    ctx.say(f"    rsync -a --info=progress2 USER@{ctx.host}:{directory}/ {relative}/")
    ctx.say(f"  and verify it there: python scripts/run_workshop.py take --host {ctx.host} --entries {entries}")
    return 0


def cmd_take(ctx, args):
    entries = args.entries or "held_out"
    stage = ctx.results / cp.stage_name(entries, ctx.protocol)
    directory = stage / "hosts" / args.host
    if not (directory / cp.FILES_FILE).is_file():
        raise CampaignError(f"{ctx.shown(directory / cp.FILES_FILE)} is not here: the host {args.host} records its files "
                            "with the command files, and the directory is copied whole")
    found = cp.verify_files(directory, cp.load_json(directory / cp.FILES_FILE))
    ctx.say(f"run_workshop: the copy of {args.host} verifies: {found['files']} files, {found['bytes'] / 1e9:.2f} GB"
            + (f"; {len(found['not_in_the_record'])} file(s) lie beside them that its record does not hold"
               if found["not_in_the_record"] else ""))
    lines = cp.merged(sorted(stage.glob("hosts/*/" + cp.CAMPAIGN_FILE)))
    (stage / cp.CAMPAIGN_FILE).write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines),
                                          encoding="ascii")
    hosts = sorted({line["host"] for line in lines})
    ctx.say(f"run_workshop: {ctx.shown(stage / cp.CAMPAIGN_FILE)} holds {len(lines)} line(s) of the host(s) "
            + ", ".join(hosts))
    return 0


def cmd_index(ctx, args):
    entries = args.entries or "held_out"
    host_dir = ctx.host_dir(entries)
    lines = cp.read_lines(host_dir / cp.CAMPAIGN_FILE)
    done = {line["unit"]: line for line in lines if line["outcome"] == "executed"}
    made = []
    for unit in ctx.lists["units"]:
        if unit["list"] != "dataset" or unit["id"] not in done:
            continue
        job = job_dir(host_dir, unit["id"])
        made += cp.dataset_lines(unit, job, ctx.shown(job), done[unit["id"]]["commit"])
    stage = ctx.results / cp.stage_name(entries, ctx.protocol)
    text = "".join(json.dumps(line, sort_keys=True) + "\n" for line in made)
    (stage / cp.DATASET_FILE).write_text(text, encoding="ascii")
    ctx.say(f"run_workshop: {len(made)} record file(s) of {len(done)} executed unit(s) indexed in "
            f"{ctx.shown(stage / cp.DATASET_FILE)}, {sum(line['bytes'] for line in made) / 1e9:.2f} GB")
    if entries == "held_out":
        (ctx.records_dir / cp.DATASET_FILE).write_text(text, encoding="ascii")
        ctx.say(f"run_workshop: and in the tree, {ctx.shown(ctx.records_dir / cp.DATASET_FILE)}: commit it. The records "
                "stay on this host")
    return 0


COMMANDS = {"plan": cmd_plan, "block": cmd_block, "preflight": cmd_preflight, "run": cmd_run, "status": cmd_status,
            "record": cmd_record, "derive": cmd_derive, "freeze": cmd_freeze, "files": cmd_files, "take": cmd_take,
            "index": cmd_index}


def parser_of():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=tuple(COMMANDS))
    parser.add_argument("--entries", choices=tuple(cp.ENTRIES), help="validation: the rehearsal. held_out: the collection")
    parser.add_argument("--protocol", help="run on held-out entries: the seal of the frozen protocol, 16 digits or more")
    parser.add_argument("--list", choices=cp.LISTS, help="one list alone (default: the dataset, then the timed units)")
    parser.add_argument("--unit", action="append", help="one unit alone (repeatable)")
    parser.add_argument("--state", help="plan, status, record, derive: the state of the GPU, where it is not read from "
                                        "the host")
    parser.add_argument("--quick", action="store_true",
                        help="run, status: every step at its smallest size, kept apart. It shows that a unit launches")
    parser.add_argument("--stop", action="store_true", help="run: stop at the first attempt that is not executed")
    parser.add_argument("--retries", type=int, default=cp.RETRIES, choices=range(0, 6),
                        help=f"run: how often a failed attempt is run again at once (default {cp.RETRIES})")
    parser.add_argument("--again", action="append", metavar="UNIT",
                        help="run, in a rehearsal: a unit of the dataset that the record holds as executed is run once "
                             "more, as a further attempt in its job directory (repeatable)")
    parser.add_argument("--partial", action="store_true",
                        help="record: write the record although units of the rehearsal remain")
    parser.add_argument("--uncommitted", action="store_true", help="run: a rehearsal on a tree with uncommitted changes")
    parser.add_argument("--write", action="store_true", help="block, derive: write the record")
    parser.add_argument("--by", help="freeze: who freezes")
    parser.add_argument("--cut", action="append", help="freeze: what gave when a day was lost, in words (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="freeze: say what would be written, and write nothing")
    parser.add_argument("--host", help="take: the host whose copied directory is verified")
    return parser


def main(argv=None, site=None, root=ROOT, say=None):
    parser = parser_of()
    args = parser.parse_args(argv)
    say = say or (lambda text: print(text, flush=True))
    try:
        if args.command == "run" and not args.entries:
            raise CampaignError("run names its entries: --entries validation for the rehearsal, --entries held_out with "
                                "--protocol SEAL for the collection")
        if args.command == "take" and not args.host:
            raise CampaignError("take names the host whose directory was copied: --host NAME")
        if args.quick and args.command not in ("run", "status"):
            raise CampaignError("--quick is of the commands run and status: a quick run is no rehearsal, and nothing is "
                                "recorded, derived or frozen from it")
        ctx = Context(root, site, say, quick=args.quick)
        return COMMANDS[args.command](ctx, args)
    except (CampaignError, ws.WorkshopError) as error:
        print(f"run_workshop: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
