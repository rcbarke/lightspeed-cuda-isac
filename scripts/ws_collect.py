#!/usr/bin/env python3
"""The collection of protocol W on one host, as one command that is left to run (workshop step I-16, selector study_campaign).

    python scripts/ws_collect.py plan      what this host would run, in which order, and what would be asked of it.
                                           It changes nothing and asks for no password
    python scripts/ws_collect.py run       the collection of this host, from where its record stands to its end
    python scripts/ws_collect.py status    what the record holds, and the last events of a call
    python scripts/ws_collect.py close     on the host that holds the dataset, behind every host: the copy of a
                                           station where --from names it, take, index and the summary

    make collect-plan | make collect | make collect-status | make collect-close        (COLLECT passes options)

The sessions are those of scripts/run_workshop.py, the runner that the freeze holds by hash, called as its page
writes them and changed in nothing. This tool is what a person did between them, so that a collection of a
night needs nobody: it asks what the record still owes, starts the session that runs it, writes the state of
the host at the end of every session, and goes on until every unit of this host is executed or a round brings
nothing more.

  before the first unit   everything that can stop a session is asked while the person who started the call is
                          still there: a committed tree, the frozen records and the files of the runner by hash,
                          every input of every unit of this host, the lock, the receipts, the engines, the space,
                          sudo and the quiet host. A call that cannot run ends here, in the first minute.
  checkpoint              the record of the runner, one line per attempt: an executed attempt is never run again,
                          and a unit that was interrupted resumes in its job directory. The same command, started
                          again after anything at all, goes on where the record stands.
  self healing            a failed attempt is run again at once by the runner, at most twice. Behind a session the
                          next round runs what is left, at most --rounds times, and stops where two rounds bring
                          nothing. A lock that is held is waited for. A session that runs out of its time is
                          stopped and is one failed round. No fault of one unit ends the call.
  the quiet host          rule 6 asks a quiet host of a timed session. --quiet relax (the default, decided by the
                          owner on 2026-12-13 for a shared host) makes every effort, quiet_host.py with sudo
                          without a prompt, and where the host still is not quiet it runs the timed list as the
                          host is, with a record beside the session of who decided, what was tried and what kept
                          the host from being quiet. --quiet strict runs no timed session on such a host and says
                          so in the first minute. --quiet leave changes nothing of the host.
  the order               --order timed_early (the default): the units of the dataset that a timed unit reads,
                          then the timed list, then the rest of the dataset list. The hour that asks something of
                          the host comes first and the desktop is put back behind it. --order listed is the
                          dataset list and then the timed one.
  the station             its two states of MIG are two sessions. Between them the commands of the declared
                          layout are run with sudo without a prompt, each with what it answered in a record of
                          the host change (rule G7), and the state the host was found in is put back. Then the
                          files of the host are recorded by hash, as the last thing written below its directory.

sudo is asked for once, at the start, where a terminal is there to ask at, and kept for the length of the call.
Nothing waits for a person behind the first minute. Without sudo the programs of this user are still closed, and
a step that needs it is said and left.

This tool changes no record of the study and no file that the freeze holds. Its log and its events lie under
results/infocom_ws/w1/collect/<host>, outside the directory that a station records by hash. Standard library
only. ASCII only.
"""

import argparse
import getpass
import json
import os
from pathlib import Path
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import collection as col  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.evaluation.campaign import CampaignError  # noqa: E402
from ocudu_cuda_isac.evaluation.collection import CollectionError  # noqa: E402
import host_state as hs  # noqa: E402
import run_workshop as runner  # noqa: E402
import ws_collection as tool  # noqa: E402

ENTRIES = "held_out"
COLLECT_DIR = "collect"
QUIET_TOOL, QUIET_STATE = "quiet_host.py", "build/quiet_host.json"
STATION_STUDY = "experiments/infocom_ws/station/station.json"
EVENTS_FILE = "events.jsonl"
KEEPALIVE_S = 240          # how often sudo is asked to keep what it was given at the start
STOP_GRACE_S = 150         # what a session that is stopped is given: the runner gives its command 90 s of it
PIPE_GRACE_S = 15          # how long the output of a command that ended is read where something still holds it open
CLAIM_FILE = "collect.pid"
QUIET_TRIES = 6
ERRORS = (CampaignError, CollectionError, ws.WorkshopError)


# ---------------------------------------------------------------- the host, behind one seam
class Host(runner.Site):
    """What this tool asks of the machine beyond what the runner asks. A unit case answers through a double of it."""

    keeper = None

    def sleep(self, seconds):
        time.sleep(seconds)

    def interactive(self):
        try:
            return sys.stdin.isatty()
        except (AttributeError, ValueError):
            return False

    def is_root(self):
        return os.geteuid() == 0

    def who(self, root):
        return self.git(root, "config", "user.name") or getpass.getuser()

    def sudo(self, prompt=False):
        """Is sudo to be had without a prompt? With prompt it is asked for once, at the terminal."""
        try:
            if prompt:
                return subprocess.run(["sudo", "-v"], check=False).returncode == 0
            return subprocess.run(["sudo", "-n", "true"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, check=False, timeout=60).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def keep_sudo(self, say):
        """Keep what sudo was given at the start, for a call of hours: sudo -n -v from time to time, until it is refused."""
        if self.keeper is not None:
            return
        stop = threading.Event()

        def keep():
            while not stop.wait(KEEPALIVE_S):
                try:
                    found = subprocess.run(["sudo", "-n", "-v"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL, check=False, timeout=60)
                except (OSError, subprocess.SubprocessError):
                    found = None
                if found is None or found.returncode != 0:
                    say("NOTE  sudo no longer answers without a prompt: a later step that needs it is said and left")
                    return

        self.keeper = stop
        threading.Thread(target=keep, daemon=True).start()

    def drop_sudo(self):
        if self.keeper is not None:
            self.keeper.set()
            self.keeper = None

    def claim(self, path):
        """Mark this host as collected by this process. Returns None, or the process that holds the mark and still runs."""
        path = Path(path)
        try:
            held = json.loads(path.read_text(encoding="ascii"))
            pid = int(held["pid"])
            if pid != os.getpid() and held.get("started") is not None and runner.start_of(pid) == held["started"]:
                return pid
        except (OSError, ValueError, KeyError, TypeError):
            pass
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"pid": os.getpid(), "started": runner.start_of(os.getpid())}) + "\n", encoding="ascii")
        return None

    def unclaim(self, path):
        try:
            if int(json.loads(Path(path).read_text(encoding="ascii"))["pid"]) == os.getpid():
                Path(path).unlink()
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def quiet_check(self, phy_cpus=None):
        """The quiet-host check of scripts/host_state.py on this host, now: {"quiet", "causes"}."""
        try:
            return hs.quiet_host(hs.collect(phy_cpus=phy_cpus))
        except (hs.HostStateError, OSError, ValueError) as error:
            return {"quiet": False, "causes": [{"cause": "not_read", "detail": f"the host state was not read: {error}"}]}

    def stream(self, command, log, timeout, root, say, env=None):
        """One command with its output in a log and, line by line, to say. Returns its status, 124 where it was stopped.

        A command that runs out of its time is sent the signal of an interrupt, as a person at
        the terminal would send it: the runner then stops its unit with what that unit started
        and closes its session. It is killed where it does not end within the grace.
        """
        command = [str(word) for word in command]
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab") as out:
            out.write((shlex.join(command) + "\n").encode())
            out.flush()
            try:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, cwd=str(root), env=env or self.environment(root))
            except OSError as error:
                out.write(f"{type(error).__name__}: {error}\n".encode())
                say(f"{command[0]} cannot be started: {error}")
                return 127
            lines = queue.Queue()

            def pump():
                for raw in process.stdout:
                    lines.put(raw)
                lines.put(None)

            threading.Thread(target=pump, daemon=True).start()
            deadline, stopped, kill_at, gone = time.monotonic() + timeout, False, None, None
            try:
                while True:
                    try:
                        raw = lines.get(timeout=1.0)
                    except queue.Empty:
                        now = time.monotonic()
                        if process.poll() is not None:
                            # The command ended. What it started may still hold its output open: that is not waited for.
                            gone = gone or now
                            if now - gone > PIPE_GRACE_S:
                                out.write(b"ws_collect: the command ended and its output was still held open: not waited for\n")
                                break
                            continue
                        if not stopped and now > deadline:
                            stopped, kill_at = True, now + STOP_GRACE_S
                            out.write(f"ws_collect: stopped after {timeout:.0f} s: sent the signal of an interrupt\n".encode())
                            try:
                                process.send_signal(signal.SIGINT)
                            except OSError:
                                pass
                        elif stopped and kill_at is not None and now > kill_at:
                            kill_at = None
                            out.write(b"ws_collect: it did not end within its grace and was killed\n")
                            process.kill()
                        continue
                    if raw is None:
                        break
                    out.write(raw)
                    out.flush()
                    say(raw.decode(errors="replace").rstrip("\n"))
            except KeyboardInterrupt:
                # The interrupt of the terminal reached the command as well: it is given its time to close what it began.
                try:
                    process.wait(timeout=STOP_GRACE_S)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise
            status = process.wait()
        return 124 if stopped else status

    def session(self, root, which, only, seal, relaxed, log, timeout, say):
        """One session of the runner on held-out entries, as its page writes the command. Returns its status.

        relaxed is None, or who decided that a timed list runs on a host that is not quiet: the
        session is then started by the command session of this tool, which is the same call of
        the runner with one answer of its site changed and recorded.
        """
        if relaxed is None:
            command = [self.python(root), "scripts/run_workshop.py", "run", "--entries", ENTRIES, "--protocol", seal,
                       "--list", which]
        else:
            command = [self.python(root), "scripts/ws_collect.py", "session", "--protocol", seal, "--list", which,
                       "--by", relaxed["by"], "--quiet", relaxed["mode"], "--effort", json.dumps(relaxed["effort"])]
        for name in only or []:
            command += ["--unit", name]
        return self.stream(command, log, timeout, root, say)


class Relaxed:
    """A site of the runner on a host that could not be made quiet, by a decision of the owner (2026-12-13).

    The runner asks its site whether the host is quiet and starts no timed session of the
    campaign where it is not (rule 6). This site records the state of the host as every site
    does, and where the check fails it writes the record of the decision beside the session,
    with what kept the host from being quiet and what was tried, and answers that the session
    may start. Nothing of the runner is changed and nothing of the host is hidden: the record of
    the host state and the log of its check are those of the host, and the summary and the gate
    of the step read them.
    """

    def __init__(self, site, by, mode, effort, say=None):
        self.site, self.by, self.mode, self.effort, self.say = site, by, mode, list(effort), say or (lambda text: None)

    def __getattr__(self, name):
        return getattr(self.site, name)

    def host_state(self, root, directory, phy_cpus):
        recorded, quiet, said = self.site.host_state(root, directory, phy_cpus)
        if not recorded or quiet:
            return recorded, quiet, said
        causes = []
        try:
            check = hs.load(Path(directory) / col.START_STATE_FILE).get("quiet_host") or {}
            causes = [f"{item.get('cause')}: {item.get('detail')}" for item in check.get("causes") or []]
        except (hs.HostStateError, OSError, ValueError):
            pass
        record = col.relaxed_record(self.by, self.mode, self.site.now(), self.site.host(), said, causes or [said],
                                    self.effort)
        runner.write_new(Path(directory) / col.RELAXED_FILE, record)
        text = (f"NOT A QUIET HOST, and the session runs on it as it is, by the decision of {self.by} "
                f"({col.RELAXED_FILE}): {said}")
        self.say(f"NOTE  {col.INDEX} preflight: {text}")
        return True, True, text


# ---------------------------------------------------------------- the log of a call
class Journal:
    """What a call says and does, kept beside the record: a log of every line and one event per act.

    It lies outside the directory of the host, which a station records by hash as the last
    thing it writes. A terminal that is gone stops no call: what cannot be printed is in the log.
    """

    def __init__(self, directory, now, echo=None):
        self.directory, self.now = Path(directory), now
        self.directory.mkdir(parents=True, exist_ok=True)
        stamp, number = "run-" + now().replace(":", "").replace("-", ""), 1
        self.name = stamp
        while (self.directory / f"{self.name}.log").exists():      # two calls of one second are two logs
            number += 1
            self.name = f"{stamp}-{number}"
        self.log = self.directory / f"{self.name}.log"
        self.log.touch()
        self.echo = echo or (lambda text: print(text, flush=True))
        self.numbers = {}

    def path(self, kind, suffix="log"):
        self.numbers[kind] = self.numbers.get(kind, 0) + 1
        return self.directory / f"{self.name}-{kind}-{self.numbers[kind]:02d}.{suffix}"

    def say(self, text):
        try:
            with open(self.log, "a", encoding="ascii", errors="replace") as out:
                out.write(text + "\n")
        except OSError:
            pass
        try:
            self.echo(text)
        except (OSError, ValueError):
            pass

    def fault(self, where):
        """A fault of this tool itself, with its trace in the log: it is said, and it ends no call."""
        text = traceback.format_exc()
        try:
            with open(self.log, "a", encoding="ascii", errors="replace") as out:
                out.write(text)
        except OSError:
            pass
        last = text.strip().splitlines()[-1] if text.strip() else "no trace"
        self.say(f"FAIL  {col.INDEX} a fault of this tool itself, {where}: {cp.printable(last, 400)} (its trace is in "
                 f"{self.log.name})")
        self.event("fault", where=where, error=last)

    def event(self, kind, **facts):
        line = dict({"utc": self.now(), "event": kind}, **facts)
        try:
            with open(self.directory / EVENTS_FILE, "a", encoding="ascii") as out:
                out.write(json.dumps(line, sort_keys=True, default=str) + "\n")
        except OSError:
            pass
        return line


# ---------------------------------------------------------------- what the record still owes
def seed_of(ctx):
    return ctx.protocol["resampling"]["seed"]


def host_lines(ctx):
    return cp.read_lines(ctx.host_dir(ENTRIES) / cp.CAMPAIGN_FILE)


def left_of(ctx, state, which=None, only=None):
    return col.attempts_left(ctx.lists, seed_of(ctx), ctx.protocol_host, state, host_lines(ctx), which, only)


def states_of(ctx):
    return list(ctx.lists["hosts"][ctx.protocol_host]["states"])


def holds_dataset(ctx):
    """Is this the host that holds the dataset? Every other host records its files and is copied to it."""
    return any(unit["host"] == ctx.protocol_host and unit["list"] == "dataset" and unit["built"]
               for unit in ctx.lists["units"])


def said_of(left):
    names = sorted({item["unit"] for item in left})
    return f"{len(left)} attempt(s) of {', '.join(names)}" if left else "nothing"


def last_reasons(ctx, left):
    """For every unit that is still owed, what its last attempt that was not executed said: {unit: text}."""
    lines, made = host_lines(ctx), {}
    for name in sorted({item["unit"] for item in left}):
        mine = [line for line in lines if line["unit"] == name and line["outcome"] != "executed"]
        if mine:
            made[name] = f"{mine[-1]['outcome']}: {cp.printable(mine[-1].get('reason') or 'no reason is recorded', 500)}"
    return made


# ---------------------------------------------------------------- before the first unit
def start_problems(ctx):
    """What would stop every session of this host, read once before anything is started. Returns a list of texts."""
    problems = []
    changed = ctx.site.changed(ctx.root)
    if changed:
        problems.append(f"the tree holds {len(changed)} changed or untracked file(s), {changed[0].strip()} among them: a "
                        "session of the collection starts on a committed tree with nothing beside it in the checkout "
                        "(rules 27 and 34). Commit, and keep a patch outside the checkout")
    try:
        seal = tool.seal_of(ctx)
        ctx.named(ENTRIES, seal[:16])
        cp.check_entries(ENTRIES, ctx.protocol, seal)
        bound = cp.check_campaign_field(ctx.protocol).get("derived_levels")
        levels = ctx.records_dir / cp.DERIVED_FILE
        if bound and (not levels.is_file() or cp.file_sha256(levels) != bound["sha256"]):
            problems.append(f"{ctx.shown(levels)} is not the record that the frozen protocol binds by the hash "
                            f"{bound['sha256'][:16]}")
    except ERRORS as error:
        problems.append(f"the frozen records: {error}")
        return problems
    try:
        frozen = dict((ctx.protocol.get("runner") or {}).get("files") or {})
        found = {name: cp.file_sha256(ctx.root / name) if (ctx.root / name).is_file() else None for name in frozen}
        record = ctx.records_dir / col.DECISIONS_FILE
        decided = col.check_decisions(cp.load_json(record)) if record.is_file() else {}
        for name, mine, held in col.runner_problems(found, frozen, decided):
            problems.append(f"{name} has the hash {str(mine)[:16]} and the freeze holds {held[:16]}: a file of the runner "
                            f"that changed behind the freeze is a decision of the owner, recorded in {col.DECISIONS_FILE}")
    except ERRORS as error:
        problems.append(f"the files of the runner: {error}")
    for state in states_of(ctx):
        for unit in cp.session_units(ctx.lists, ctx.protocol_host, state):
            try:
                cp.inputs_of(unit, ctx.lists, ctx.protocol, ctx.root, runner.DATA_ROOT)
            except CampaignError as error:
                problems.append(f"the unit {unit['id']} would be refused: {error}")
    return problems


def preflight(ctx, host, journal, args):
    """The preflight of the runner for every list of this host, with a lock that is held waited for. Returns problems."""
    lists = [name for name in cp.LISTS if any(
        unit["list"] == name for state in states_of(ctx) for unit in cp.session_units(ctx.lists, ctx.protocol_host, state))]
    deadline = host.clock() + args.lock_wait
    while True:
        problems, locked = [], False
        for which in lists:
            directory = journal.path(f"preflight-{which}", "d")
            directory.mkdir(parents=True, exist_ok=True)
            # A timed list is asked as a rehearsal asks it: whether the host is quiet is settled by this tool, below.
            try:
                found, notes, facts = runner.preflight(ctx, directory, which,
                                                       ENTRIES if which == "dataset" else "validation")
            except ERRORS + (hs.HostStateError, OSError) as error:
                found, notes, facts = [f"the preflight of the runner could not be made: {error}"], [], {"lock_free": True}
            for text in notes:
                if not text.startswith("this is no quiet host"):
                    journal.say(f"NOTE  {col.INDEX} preflight of the {which} list: {text}")
            problems += [f"the {which} list: {text}" for text in found]
            locked = locked or not facts.get("lock_free")
        if not problems or not locked or host.clock() >= deadline:
            return problems
        journal.say(f"NOTE  {col.INDEX} the host is not free: waiting for its lock, at most {args.lock_wait:.0f} s in all")
        host.sleep(30.0)


def sudo_of(host, journal, args, wanted):
    """How sudo is to be had for this call: root, ready, none or off. It is asked for once where a person can answer."""
    if args.no_sudo:
        return "off"
    if host.is_root():
        return "root"
    if host.sudo():
        return "ready"
    if not wanted:
        return "none"
    if host.interactive():
        journal.say(f"ws_collect: sudo is asked for once, now, for {wanted}. It is kept for the length of this call, and "
                    "nothing asks again")
        if host.sudo(prompt=True):
            return "ready"
    journal.say(f"NOTE  {col.INDEX} sudo is not to be had without a prompt: {wanted} cannot be done by this call, and "
                "each is said where it is left")
    return "none"


# ---------------------------------------------------------------- the quiet host
def causes_of(found):
    return [f"{item['cause']}: {item['detail']}" for item in found.get("causes") or []]


def make_quiet(ctx, host, journal, args, sudo):
    """Every effort for a quiet host, by the mode of the call. Returns {"quiet", "causes", "effort"}."""
    phy = (ctx.profile.get("cpus") or {}).get("phy")
    found = host.quiet_check(phy)
    if found["quiet"]:
        return {"quiet": True, "causes": [], "effort": ["the host was quiet"]}
    if args.quiet == "leave":
        return {"quiet": False, "causes": causes_of(found),
                "effort": ["nothing of the host was changed, as the call was asked (--quiet leave)"]}
    effort, deadline = [], host.clock() + args.quiet_wait
    for number in range(1, QUIET_TRIES + 1):
        command = [host.python(ctx.root), QUIET_TOOL, "quiet", "--batch"] + list(args.quiet_arg or [])
        status = host.stream(command, journal.path("quiet"), 300, ctx.root, journal.say)
        found = host.quiet_check(phy)
        effort.append(f"{QUIET_TOOL} quiet --batch" + "".join(f" {word}" for word in args.quiet_arg or [])
                      + f", try {number}: status {status}"
                      + ("" if sudo in ("ready", "root") else "; sudo was not to be had without a prompt"))
        if found["quiet"] or host.clock() >= deadline:
            break
        host.sleep(20.0)
    journal.event("quiet", quiet=found["quiet"], causes=causes_of(found), effort=effort)
    return {"quiet": found["quiet"], "causes": causes_of(found), "effort": effort}


def restore_quiet(ctx, host, journal):
    """Start again what quiet stopped, where it stopped something. Returns whether nothing is left stopped."""
    if not (ctx.root / QUIET_STATE).is_file():
        return True
    status = host.stream([host.python(ctx.root), QUIET_TOOL, "restore", "--batch"], journal.path("unquiet"), 300, ctx.root,
                         journal.say)
    journal.event("unquiet", status=status)
    if status != 0:
        journal.say(f"NOTE  {col.INDEX} what quiet stopped could not be started again without a prompt of sudo: make "
                    "unquiet does it")
    return status == 0


# ---------------------------------------------------------------- the states of a station
def switch_state(ctx, host, journal, wanted, sudo, by):
    """Change the state of MIG by the commands of the declared layout, and record the change.

    Returns (the state that the host is in behind it, whether that is the state asked for with its declared layout).

    The commands are those of the study record of I-13, which its page gives the administrator.
    Each is run as it is written, with sudo without a prompt, and every one is run: a command
    that removes what is not there fails and stops nothing. What is judged is the state that
    the host is in behind them, and for MIG on the layout that the tool of I-13 binds.
    """
    before = host.state(ctx.protocol_host, ctx.lists)
    if sudo not in ("ready", "root"):
        journal.say(f"NOTE  {col.INDEX} the state of MIG is not changed from {before} to {wanted}: sudo is not to be had "
                    "without a prompt")
        return before, False
    layout = cp.load_json(ctx.root / STATION_STUDY)["layout"]
    record = {"schema": col.HOST_CHANGE_SCHEMA, "index": col.INDEX, "host": ctx.host, "from": before, "to": wanted,
              "by": by, "began_utc": host.now(), "rule": "a change of the state of MIG is a host change under rule G7",
              "study": STATION_STUDY, "commands": []}
    for line in layout["create" if wanted == "mig_on" else "remove"]:
        words = shlex.split(line)
        if words and words[0] == "sudo":
            words = words[1:] if sudo == "root" else ["sudo", "-n"] + words[1:]
        log = journal.path("mig")
        status = host.stream(words, log, 600, ctx.root, journal.say)
        text = Path(log).read_text(errors="replace").strip().splitlines() if Path(log).is_file() else []
        record["commands"].append({"command": line, "status": status, "answer": [cp.printable(item, 300) for item in text[1:9]]})
    reached = host.state(ctx.protocol_host, ctx.lists)
    bound = None
    if reached == wanted == "mig_on":
        bound = host.stream([host.python(ctx.root), "scripts/run_m3.py", "layout"], journal.path("mig-layout"), 600,
                            ctx.root, journal.say) == 0
    record.update(state_after=reached, layout_bound=bound, reached=reached == wanted and bound is not False)
    if not record["reached"] and wanted == "mig_on":
        # A change that did not take is taken back, so that no mode is left pending and no instance without its layout.
        record["taken_back"] = []
        for line in layout["remove"]:
            words = shlex.split(line)
            if words and words[0] == "sudo":
                words = words[1:] if sudo == "root" else ["sudo", "-n"] + words[1:]
            record["taken_back"].append({"command": line, "status": host.stream(words, journal.path("mig"), 600, ctx.root,
                                                                                journal.say)})
        reached = host.state(ctx.protocol_host, ctx.lists)
        record["state_after"] = reached
    record["utc"] = host.now()
    directory = ctx.host_dir(ENTRIES) / col.HOST_CHANGES_DIR
    number = 1 + len(list(directory.glob("*.json"))) if directory.is_dir() else 1
    runner.write_new(directory / f"{number:02d}-{wanted}.json", record)
    journal.event("host_change", **{key: record[key] for key in ("from", "to", "state_after", "reached")})
    journal.say(f"{'PASS' if record['reached'] else 'FAIL'}  {col.INDEX} the state of MIG: from {before} to {wanted}, "
                + ("reached" if record["reached"] else f"NOT reached: the host is in the state {reached}"
                   + ("" if bound is not False else ", and its layout is not the declared one"))
                + f" ({ctx.shown(directory / f'{number:02d}-{wanted}.json')})")
    return reached, record["reached"]


# ---------------------------------------------------------------- sessions
def session_numbers(ctx):
    directory = ctx.host_dir(ENTRIES) / "sessions"
    return sorted(int(path.name) for path in directory.iterdir() if path.is_dir() and path.name.isdigit()) \
        if directory.is_dir() else []


def end_of_sessions(ctx, journal, before):
    """The state of the host at the end of every session that a leg started, written once behind it."""
    for number in [number for number in session_numbers(ctx) if number not in before]:
        target = ctx.host_dir(ENTRIES) / "sessions" / str(number) / col.END_STATE_FILE
        if target.exists():
            continue
        try:
            _, facts, _ = tool.end_state(ctx, ENTRIES, number)
            journal.say(f"NOTE  {col.INDEX} session {number}: the state of the host at its end: "
                        + (facts["problem"] if "problem" in facts else
                           ("a quiet host" if facts["quiet"] else "no quiet host")
                           + f", GPU {facts['gpu_temperature']}, hottest zone {facts['hottest_zone_celsius']} C")
                        + f" ({ctx.shown(target)})")
        except ERRORS + (OSError,) as error:
            journal.say(f"NOTE  {col.INDEX} session {number}: the state of the host at its end was not written: {error}. "
                        f"python scripts/ws_collection.py end --session {number}")


def leg_timeout(ctx, left, retries=cp.RETRIES):
    """After how many seconds a session is stopped by this tool: what the lists allow its attempts, each with its retries."""
    by_id = {unit["id"]: unit for unit in ctx.lists["units"]}
    return 1800.0 + sum(by_id[item["unit"]]["timeout_s"] * (1 + retries) for item in left)


def rehearsed(ctx, state, left):
    """What the attempts of a leg took in the rehearsal of this host, in words, or an empty text where no record says."""
    record = tool.load(ctx.records_dir / cp.REHEARSAL_DIR / f"{ctx.host}-{state}.json") or {}
    units = record.get("units") if isinstance(record.get("units"), dict) else {}
    seconds = [(units.get(item["unit"]) or {}).get("seconds") for item in left]
    if not left or any(not isinstance(value, (int, float)) for value in seconds):
        return ""
    if any(item["list"] == "timed" for item in left):
        return (f"; about {sum(seconds) / 3600:.1f} h by the seconds that one repetition of each unit took in the "
                "rehearsal of this host")
    return (f"; its units took {sum(seconds) / 3600:.1f} h in the rehearsal of this host, on the open groups alone: the "
            "collection adds the held-out one")


def run_leg(ctx, host, journal, args, state, leg, seal, sudo, by):
    """One session of the runner for one leg of the order. Returns its status, or None where it was not started."""
    which, only = leg["list"], leg["units"]
    left = left_of(ctx, state, which, only)
    relaxed = None
    if which == "timed":
        found = make_quiet(ctx, host, journal, args, sudo)
        if not found["quiet"] and args.quiet == "strict":
            journal.say(f"FAIL  {col.INDEX} the timed list is not started: this is no quiet host, and the call was asked "
                        f"to run no timed session on one (--quiet strict): {'; '.join(found['causes'])}")
            journal.event("leg", list=which, started=False, why="not quiet", causes=found["causes"])
            return None
        if not found["quiet"]:
            relaxed = {"by": by, "mode": args.quiet, "effort": found["effort"]}
            journal.say(f"NOTE  {col.INDEX} THIS IS NO QUIET HOST, and the timed list runs on it as it is, by the decision "
                        f"of {by} (--quiet {args.quiet}): {'; '.join(found['causes'])}. A record beside the session "
                        "says so, and its rows are stated with it")
    before = session_numbers(ctx)
    journal.say(f"ws_collect: {host.now()}: a session of {leg['why']}"
                + (f" ({', '.join(only)})" if only else "") + f" in the state {state}: {said_of(left)}")
    began = host.clock()
    try:
        status = host.session(ctx.root, which, only, seal[:16], relaxed, journal.path(f"session-{which}"),
                              leg_timeout(ctx, left), journal.say)
    finally:
        end_of_sessions(ctx, journal, before)
    still = left_of(ctx, state, which, only)
    journal.event("leg", list=which, units=only, state=state, status=status, seconds=round(host.clock() - began, 1),
                  left_before=len(left), left_after=len(still), relaxed=relaxed is not None)
    journal.say(f"ws_collect: {host.now()}: that session ended with status {status}: "
                + ("every attempt of it is executed" if not still else f"still owed: {said_of(still)}"))
    return status


def run_state(ctx, host, journal, args, state, seal, sudo, by):
    """Every leg of one state, round after round, until nothing is owed or two rounds bring nothing. Returns what is left."""
    legs = col.legs_of(ctx.lists, ctx.protocol_host, state, args.order)
    stalls = 0
    for number in range(1, args.rounds + 1):
        before = len(cp.executed(host_lines(ctx)))
        for leg in legs:
            if not left_of(ctx, state, leg["list"], leg["units"]):
                continue
            try:
                run_leg(ctx, host, journal, args, state, leg, seal, sudo, by)
            except Exception:  # noqa: BLE001 - whatever it is, it is one session and not the night
                journal.fault(f"at a session of {leg['why']}")
            if leg["list"] == "timed" and holds_dataset(ctx) and not left_of(ctx, state, "timed"):
                # The hour that asked for a quiet host is over, and the rest of the night asks for none.
                restore_quiet(ctx, host, journal)
        left = left_of(ctx, state)
        if not left:
            return []
        stalls = stalls + 1 if len(cp.executed(host_lines(ctx))) == before else 0
        if stalls >= 2:
            journal.say(f"NOTE  {col.INDEX} two rounds brought no further executed attempt: the call goes on to what is "
                        "left of it and says what remains at its end")
            break
        if number < args.rounds:
            journal.say(f"ws_collect: round {number} of at most {args.rounds} left {said_of(left)}; the next one starts "
                        f"in {args.pause:.0f} s")
            host.sleep(args.pause)
    return left_of(ctx, state)


# ---------------------------------------------------------------- commands
def context_of(root, site, say):
    return runner.Context(root, site or Host(), say)


def journal_of(ctx, echo=None):
    return Journal(tool.stage_dir(ctx, ENTRIES) / COLLECT_DIR / ctx.host, ctx.site.now, echo)


def describe(ctx, host, say, args):
    """What a call of run would do on this host, as it stands now. Returns the attempts that are owed, by state."""
    current = host.state(ctx.protocol_host, ctx.lists)
    say(f"ws_collect: {ctx.host} is the host {ctx.protocol_host} of protocol {ctx.protocol['protocol']} version "
        f"{ctx.protocol['version']}, seal {tool.seal_of(ctx)[:16]}, in the state {current}; the record is "
        f"{ctx.shown(ctx.host_dir(ENTRIES) / cp.CAMPAIGN_FILE)}")
    owed = {}
    for state in [current] + [name for name in states_of(ctx) if name != current]:
        owed[state] = left_of(ctx, state)
        say(f"  state {state}: " + ("every attempt is executed" if not owed[state] else f"owed: {said_of(owed[state])}"))
        planned = set()
        for leg in col.legs_of(ctx.lists, ctx.protocol_host, state, args.order):
            # What an earlier session of this plan runs is not owed to a later one.
            left = [item for item in left_of(ctx, state, leg["list"], leg["units"])
                    if (item["unit"], item["repetition"]) not in planned]
            planned |= {(item["unit"], item["repetition"]) for item in left}
            if left:
                say(f"    a session of {leg['why']}" + (f" ({', '.join(leg['units'])})" if leg["units"] else "")
                    + f": {len(left)} attempt(s)" + rehearsed(ctx, state, left))
        if state != current and owed[state]:
            say(f"    before it the state of MIG is changed from {current} to {state}, by the commands of "
                f"{STATION_STUDY} with sudo" + (", and the state that the host was found in is put back behind it"
                                                if not args.keep_state else ""))
    return owed


def cmd_plan(ctx, host, args, say):
    owed = describe(ctx, host, say, args)
    found = host.quiet_check((ctx.profile.get("cpus") or {}).get("phy"))
    timed = any(item["list"] == "timed" for left in owed.values() for item in left)
    say("  the host is " + ("quiet now" if found["quiet"] else "not quiet now: " + "; ".join(causes_of(found))))
    if timed and not found["quiet"]:
        say({"relax": f"  --quiet relax: {QUIET_TOOL} quiet is tried first, with sudo without a prompt; where the host "
                      "still is not quiet, the timed list runs on it as it is and a record beside the session says so",
             "strict": f"  --quiet strict: {QUIET_TOOL} quiet is tried first; where the host still is not quiet, the "
                       "call ends in its first minute and runs no timed session",
             "leave": "  --quiet leave: nothing of the host is changed, and the timed list runs on it as it is, with a "
                      "record beside the session"}[args.quiet])
    say("  sudo is " + ("not used (--no-sudo)" if args.no_sudo else
                        "to be had without a prompt" if host.is_root() or host.sudo() else
                        "asked for once, at the start of run, where a terminal is there to ask at"))
    if timed and not found["quiet"] and args.quiet != "leave":
        say(f"  what {QUIET_TOOL} quiet would do on this host, as it says itself:")
        host.stream([host.python(ctx.root), QUIET_TOOL, "plan"], os.devnull, 120, ctx.root, lambda text: say(f"    {text}"))
    for text in start_problems(ctx):
        say(f"FAIL  {col.INDEX} {text}")
    if not holds_dataset(ctx):
        say("  behind the last session the files of this host are recorded by hash, and the command that copies its "
            "directory is printed")
    say("ws_collect: a plan: nothing was started, changed or asked for. make collect runs it")
    return 0


def finish(ctx, host, journal, args, first, sudo, by, left):
    """What a call does behind its last session, whatever came before: put the host back, record the files, report."""
    try:
        current = host.state(ctx.protocol_host, ctx.lists)
        if current != first and not args.keep_state:
            switch_state(ctx, host, journal, first, sudo, by)
    except ERRORS + (OSError,) as error:
        journal.say(f"NOTE  {col.INDEX} the state that the host was found in was not put back: {error}")
    if not holds_dataset(ctx) and ctx.host_dir(ENTRIES).is_dir():
        try:
            runner.cmd_files(ctx, argparse.Namespace(entries=ENTRIES))
        except ERRORS + (OSError,) as error:
            journal.say(f"FAIL  {col.INDEX} the files of this host were not recorded: {error}. python "
                        "scripts/run_workshop.py files")
    restore_quiet(ctx, host, journal)
    host.drop_sudo()
    owed = sum(len(items) for items in left.values())
    for state, items in left.items():
        for name, text in last_reasons(ctx, items).items():
            journal.say(f"FAIL  {col.INDEX} {name} ({state}) is not collected: {text}")
        named = set(last_reasons(ctx, items))
        for name in sorted({item["unit"] for item in items} - named):
            journal.say(f"FAIL  {col.INDEX} {name} ({state}) is not collected: no attempt of it is in the record")
    journal.event("end", owed=owed)
    if owed:
        journal.say(f"ws_collect: {host.now()}: {owed} attempt(s) of this host are still owed. The same command goes on "
                    f"where the record stands: make collect. The log of this call is {ctx.shown(journal.log)}")
        return 1
    journal.say(f"ws_collect: {host.now()}: every attempt of {ctx.host} is executed"
                + ("" if holds_dataset(ctx) else ", and its files are recorded: its directory is copied to the host "
                                                 "that holds the dataset")
                + (". Behind every host: make collect-close, the commit of the index and of the summary, and make "
                   "accept-i16" if holds_dataset(ctx) else "")
                + f". The log of this call is {ctx.shown(journal.log)}")
    return 0


def cmd_run(ctx, host, args, say):
    journal = journal_of(ctx, say)
    ctx.say = journal.say
    mark = journal.directory / CLAIM_FILE
    other = host.claim(mark)
    if other is not None:
        journal.say(f"FAIL  {col.INDEX} another call of this tool collects this host, process {other}: one call runs the "
                    "sessions of a host. make collect-status says where it stands")
        return 2
    try:
        return collect_host(ctx, host, args, journal)
    finally:
        host.unclaim(mark)


def collect_host(ctx, host, args, journal):
    by = args.by or host.who(ctx.root)
    journal.say(f"ws_collect: {host.now()}: the collection of {ctx.host}, started by {by}: --quiet {args.quiet}, --order "
                f"{args.order}, at most {args.rounds} round(s); the log is {ctx.shown(journal.log)}")
    journal.event("start", by=by, quiet=args.quiet, order=args.order, rounds=args.rounds, commit=host.commit(ctx.root))
    problems = start_problems(ctx)
    if problems:
        for text in problems:
            journal.say(f"FAIL  {col.INDEX} {text}")
        journal.say("ws_collect: nothing was started: what stands above stops every session of this host")
        journal.event("refused", problems=problems)
        return 2
    seal = tool.seal_of(ctx)
    owed = describe(ctx, host, journal.say, args)
    first = host.state(ctx.protocol_host, ctx.lists)
    if not any(owed.values()):
        return finish(ctx, host, journal, args, first, "none", by, owed)
    timed = any(item["list"] == "timed" for left in owed.values() for item in left)
    switch = any(left for state, left in owed.items() if state != first) and not args.no_switch
    wanted = " and ".join(text for text, asked in (("the quiet host of the timed list", timed and args.quiet != "leave"),
                                                   ("the change of the state of MIG", switch)) if asked)
    sudo = sudo_of(host, journal, args, wanted)
    if sudo == "ready" and wanted:
        host.keep_sudo(journal.say)
    left = dict(owed)
    try:
        problems = preflight(ctx, host, journal, args)
        if problems:
            for text in problems:
                journal.say(f"FAIL  {col.INDEX} preflight: {text}")
            journal.say("ws_collect: nothing was started: the preflight of the runner found what stops a session")
            journal.event("refused", problems=problems)
            host.drop_sudo()
            return 2
        if timed and args.quiet != "leave":
            found = make_quiet(ctx, host, journal, args, sudo)
            if not found["quiet"] and args.quiet == "strict":
                journal.say(f"FAIL  {col.INDEX} this host cannot be made quiet by this call: {'; '.join(found['causes'])}. "
                            "The call was asked to run no timed session on such a host (--quiet strict), and it ends "
                            "here, before a unit: remove the cause, or start it with --quiet relax")
                journal.event("refused", problems=found["causes"])
                restore_quiet(ctx, host, journal)
                host.drop_sudo()
                return 3
            if not found["quiet"]:
                journal.say(f"NOTE  {col.INDEX} this host is not quiet behind every effort of this call: "
                            f"{'; '.join(found['causes'])}. Unless that is gone when the timed list starts, it runs on "
                            "the host as it is, recorded (--quiet relax). A cause that only a person can remove is "
                            "removed now, while this call runs its first units")
        current = first
        for state in [first] + [name for name in states_of(ctx) if name != first]:
            if not left_of(ctx, state):
                left[state] = []
                continue
            if state != current:
                if args.no_switch:
                    journal.say(f"NOTE  {col.INDEX} the state {state} is left to a later call (--no-switch)")
                    continue
                current, reached = switch_state(ctx, host, journal, state, sudo, by)
                if not reached:
                    journal.say(f"FAIL  {col.INDEX} the units of the state {state} are not run: the host is not in it. The "
                                f"administrator changes it by the commands of {STATION_STUDY}, and the same command goes "
                                "on from there")
                    continue
            left[state] = run_state(ctx, host, journal, args, state, seal, sudo, by)
    except KeyboardInterrupt:
        journal.say(f"ws_collect: {host.now()}: stopped by hand. The record holds what was executed, and the same command "
                    "goes on from there: make collect. What quiet stopped is started again by make unquiet")
        journal.event("interrupted")
        host.drop_sudo()
        return 130
    except Exception:  # noqa: BLE001 - the host is put back and what is owed is said, whatever met this tool
        journal.fault("between two sessions")
    return finish(ctx, host, journal, args, first, sudo, by, {state: left_of(ctx, state) for state in left})


def cmd_status(ctx, host, args, say):
    status = tool.cmd_status(ctx, argparse.Namespace(entries=ENTRIES, state=None))
    path = tool.stage_dir(ctx, ENTRIES) / COLLECT_DIR / ctx.host / EVENTS_FILE
    lines = path.read_text(encoding="ascii", errors="replace").splitlines() if path.is_file() else []
    say(f"ws_collect: {len(lines)} event(s) of the calls of this host in {ctx.shown(path)}"
        + ("" if lines else ": no call of run has started here"))
    for text in lines[-args.events:]:
        say(f"  {cp.printable(text, 400)}")
    return status


def other_hosts(ctx):
    """The hosts of the lists that this one is not, by the profiles of the tree: {host name: protocol host}."""
    made = {}
    for path in sorted((ctx.root / runner.PROFILES).glob("*.json")):
        try:
            profile = cp.load_json(path)
        except CampaignError:
            continue
        name = profile.get("protocol_host")
        if name in ctx.lists["hosts"] and name != ctx.protocol_host and any(
                unit["host"] == name and unit["built"] for unit in ctx.lists["units"]):
            made[path.stem] = name
    return made


def cmd_close(ctx, host, args, say):
    """Behind every host, on the one that holds the dataset: the copy, take, index and the summary. Returns a status."""
    if not holds_dataset(ctx):
        raise CollectionError(f"{ctx.host} holds no unit of the dataset: close is run on the host that does, behind the "
                              "copy of every other host")
    journal = journal_of(ctx, say)
    ctx.say = journal.say
    stage = tool.stage_dir(ctx, ENTRIES)
    for state in states_of(ctx):
        left = left_of(ctx, state)
        if left:
            journal.say(f"NOTE  {col.INDEX} this host still owes {said_of(left)}: the summary of a part stays under the "
                        "results, and make collect goes on")
    for name in other_hosts(ctx):
        directory = stage / "hosts" / name
        if args.source:
            remote = args.source.rstrip("/") + "/" + ctx.shown(directory) + "/"
            directory.mkdir(parents=True, exist_ok=True)
            status = host.stream(["rsync", "-a", remote, str(directory) + "/"], journal.path("copy"), args.copy_timeout,
                                 ctx.root, journal.say)
            journal.say(f"{'PASS' if status == 0 else 'FAIL'}  {col.INDEX} the copy of {name} from {remote}: status {status}")
            if status != 0:
                return 1
        runner.cmd_take(ctx, argparse.Namespace(entries=ENTRIES, host=name))
    runner.cmd_index(ctx, argparse.Namespace(entries=ENTRIES))
    status = tool.cmd_summary(ctx, argparse.Namespace(entries=ENTRIES, write=True))
    records = ctx.shown(ctx.records_dir)
    journal.say("ws_collect: " + ("the collection is closed" if status == 0 else "the summary names what still stands "
                                                                              "before the acceptance") + ". Then:")
    journal.say(f"    git add {records}/{cp.DATASET_FILE} {records}/{col.SUMMARY_FILE}")
    journal.say('    git commit -m "Workshop step I-16: the index of the dataset and the summary of the campaign"')
    journal.say("    make accept-i16")
    return status


def cmd_session(ctx, host, args, say):
    """One session of the runner on a host that is not quiet, by a decision that is recorded: the command of a leg."""
    if not args.by or args.quiet == "strict" or not args.list:
        raise CollectionError("a session on a host that is not quiet names its list, who decided and the mode: it is "
                              "started by the command run of this tool")
    try:
        effort = json.loads(args.effort) if args.effort else []
    except ValueError:
        effort = [str(args.effort)]
    words = ["run", "--entries", ENTRIES, "--protocol", args.protocol or "", "--list", args.list]
    for name in args.unit or []:
        words += ["--unit", name]
    return runner.main(words, site=Relaxed(host, args.by, args.quiet, effort, say), root=ctx.root, say=say)


COMMANDS = {"plan": cmd_plan, "run": cmd_run, "status": cmd_status, "close": cmd_close, "session": cmd_session}


def parser_of():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=tuple(COMMANDS))
    parser.add_argument("--quiet", choices=col.QUIET_MODES, default="relax",
                        help="the quiet host of a timed session. relax (default): every effort, then the timed list on "
                             "the host as it is, recorded. strict: no timed session on a host that is not quiet. leave: "
                             "nothing of the host is changed")
    parser.add_argument("--quiet-wait", type=float, default=120.0,
                        help="run: for how many seconds the effort for a quiet host is repeated (default 120)")
    parser.add_argument("--quiet-arg", action="append", metavar="OPTION",
                        help=f"run: an option that is passed to {QUIET_TOOL} quiet, for example --quiet-arg=--kill")
    parser.add_argument("--order", choices=col.ORDERS, default="timed_early",
                        help="run: timed_early (default), the timed list as soon as the units it reads are executed; "
                             "listed, the dataset list and then the timed one")
    parser.add_argument("--rounds", type=int, default=4, choices=range(1, 13), metavar="N",
                        help="run: how often the sessions of a state are started for what is left (default 4)")
    parser.add_argument("--pause", type=float, default=60.0, help="run: seconds between two rounds (default 60)")
    parser.add_argument("--lock-wait", type=float, default=900.0,
                        help="run: for how many seconds a lock that is held is waited for at the start (default 900)")
    parser.add_argument("--by", help="run: who starts the call and decides what it records (default: user.name of Git)")
    parser.add_argument("--no-sudo", action="store_true", help="run: use sudo for nothing")
    parser.add_argument("--no-switch", action="store_true",
                        help="run, on a station: collect the state it is in and change no state of MIG")
    parser.add_argument("--keep-state", action="store_true",
                        help="run, on a station: leave the state of MIG that the last session ran in")
    parser.add_argument("--from", dest="source", metavar="USER@HOST:CHECKOUT",
                        help="close: copy the directory of the other host from its checkout before it is taken")
    parser.add_argument("--copy-timeout", type=float, default=7200.0, help="close: seconds that the copy may take")
    parser.add_argument("--events", type=int, default=12, help="status: how many of the last events are shown")
    parser.add_argument("--list", choices=cp.LISTS, help=argparse.SUPPRESS)
    parser.add_argument("--unit", action="append", help=argparse.SUPPRESS)
    parser.add_argument("--protocol", help=argparse.SUPPRESS)
    parser.add_argument("--effort", help=argparse.SUPPRESS)
    return parser


def main(argv=None, site=None, root=ROOT, say=None):
    args = parser_of().parse_args(argv)
    say = say or (lambda text: print(text, flush=True))
    try:
        host = site or Host()
        ctx = context_of(root, host, say)
        if args.command == "run":
            try:
                signal.signal(signal.SIGHUP, signal.SIG_IGN)   # a terminal that goes away ends no collection
            except (AttributeError, ValueError, OSError):
                pass
        return COMMANDS[args.command](ctx, host, args, say)
    except ERRORS as error:
        print(f"ws_collect: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
