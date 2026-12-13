#!/usr/bin/env python3
"""Make this host quiet for a timed session of the campaign, and put it back: a utility of the dataset generation.

    python quiet_host.py plan       what keeps the host from being quiet, and what quiet would do. Changes nothing
    python quiet_host.py quiet      close the programs, stop the desktop session, set the governor, then ask the check
    python quiet_host.py restore    start again what quiet stopped, and set the governors back

    make quiet-plan | make quiet | make unquiet

The judge is the quiet-host check of scripts/host_state.py, which the runner of the campaign asks before a
session and which this tool does not change: a compute client of the GPU, a desktop session or a graphics
client, or a governor other than performance. A timed session of the campaign is refused on a host that fails
it (rule 6). This tool removes those causes with the least that does it, and says each thing before it does it:

  programs   A browser of this user, and every other program of this user that holds the GPU, is asked to end
             (SIGTERM). Nothing is killed unless --kill is given. A program of another user, the MPS daemon and
             the shell that this tool runs in are left and named.
  desktop    The display manager is stopped and every graphical login session is ended, a session of a remote
             desktop among them: the compositor and the display server hold the GPU for as long as they run. A
             login over SSH is a session of another kind and is never touched. Asked from inside the desktop
             session itself, this step is refused, because it would end the shell that asked: log in over SSH
             and ask again. --keep-desktop leaves the desktop, and the check then still fails.
  governor   A CPU whose governor is not performance is set to it, and what it was is kept for restore.

Stopping the desktop and setting a governor need sudo, which asks for the password where it must. What was
stopped is written to build/quiet_host.json, which Git does not track, and restore reads it. --batch is for a
call that nobody watches, as the collection of the campaign makes it (scripts/ws_collect.py): sudo is asked
without a prompt (sudo -n), so a step that needs a password fails with the status of sudo and is said, and
nothing waits for a person. Standard library only. ASCII only.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import host_state as hs  # noqa: E402

STATE = ROOT / "build" / "quiet_host.json"
BROWSERS = ("chrome", "chromium", "chromium-browser", "firefox", "firefox-bin", "firefox-esr", "brave", "msedge", "opera",
            "vivaldi-bin")
GRAPHICAL = ("x11", "wayland", "mir")
DISPLAY_MANAGER = "display-manager"


def comm_of(pid, proc="/proc"):
    return hs.read_value(Path(proc) / str(pid) / "comm")


def uid_of(pid, proc="/proc"):
    try:
        return (Path(proc) / str(pid)).stat().st_uid
    except OSError:
        return None


def ancestry(pid=None, proc="/proc"):
    """This process and every process above it: none of them is ended by this tool."""
    found, pid = set(), os.getpid() if pid is None else pid
    while pid and pid not in found:
        found.add(pid)
        try:
            fields = (Path(proc) / str(pid) / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
            pid = int(fields[1])
        except (OSError, IndexError, ValueError):
            break
    return found


def sessions_of(tool, own):
    """The login sessions that logind holds: [{"id", "type", "user", "own"}]."""
    made = []
    for line in (tool(["loginctl", "list-sessions", "--no-legend"]) or "").splitlines():
        if not line.split():
            continue
        name = line.split()[0]
        shown = tool(["loginctl", "show-session", name, "-p", "Type", "-p", "Name"]) or ""
        facts = dict(item.split("=", 1) for item in shown.splitlines() if "=" in item)
        made.append({"id": name, "type": facts.get("Type"), "user": facts.get("Name"), "own": name == own})
    return made


def read_host(proc="/proc", sysfs="/sys", tool=hs.run_tool, environ=None):
    """What the plan is made from. Nothing of the host is changed."""
    environ = os.environ if environ is None else environ
    report = hs.collect(sysfs, proc, tool)
    clients = []
    for item in hs.gpu_clients(tool(["nvidia-smi", "-q"])):
        if str(item.get("pid") or "").isdigit():
            pid = int(item["pid"])
            clients.append({"pid": pid, "comm": comm_of(pid, proc), "uid": uid_of(pid, proc),
                            "kind": "compute" if "C" in (item.get("type") or "") else "graphics"})
    browsers = [{"pid": item["pid"], "comm": item["name"], "uid": uid_of(item["pid"], proc)}
                for item in hs.processes(proc, BROWSERS)]
    own = environ.get("XDG_SESSION_ID")
    sessions = sessions_of(tool, own)
    kind = next((item["type"] for item in sessions if item["own"]), None)
    if kind is None:    # no logind session of this shell is known: what its environment says
        kind = "tty" if environ.get("SSH_CONNECTION") else "x11" if environ.get("DISPLAY") else \
            "wayland" if environ.get("WAYLAND_DISPLAY") else None
    return {"report": report, "check": hs.quiet_host(report), "clients": clients, "browsers": browsers,
            "desktop": sorted({item["name"] for item in hs.processes(proc, hs.DESKTOP_PROCESSES)}),
            "governors": hs.governors(sysfs), "sessions": sessions, "session_type": kind,
            "display_manager": (tool(["systemctl", "is-active", DISPLAY_MANAGER]) or "").strip() == "active"}


def plan_of(found, uid, own, keep_desktop=False, force=False):
    """What quiet would do on this host: {"close", "left", "desktop", "governor"}. Nothing is done here."""
    close, left = {}, []
    for item in found["clients"] + found["browsers"]:
        pid, name = item["pid"], item["comm"] or "?"
        if name in hs.DESKTOP_PROCESSES or pid in close:
            continue
        if name in (hs.MPS_CONTROL, hs.MPS_SERVER):
            left.append({"pid": pid, "name": name, "why": "the MPS daemon is left to the tool that started it: make mps-stop"})
        elif pid in own:
            left.append({"pid": pid, "name": name, "why": "this shell runs inside it: ask again from a login over SSH"})
        elif uid != 0 and item["uid"] != uid:
            left.append({"pid": pid, "name": name, "why": "a program of another user"})
        else:
            close[pid] = name
    graphics = any(item["kind"] == "graphics" for item in found["clients"])
    desktop = {"needed": bool(found["desktop"]) or graphics, "stop_display_manager": False, "terminate": [], "refused": None}
    if desktop["needed"] and keep_desktop:
        desktop["refused"] = "the desktop session is left as asked (--keep-desktop): the check will still fail on it"
    elif desktop["needed"] and found["session_type"] in GRAPHICAL and not force:
        desktop["refused"] = ("this shell is inside the desktop session, and ending the session would end the shell: log in "
                              "over SSH and ask again (--force stops it from here)")
    elif desktop["needed"]:
        desktop["stop_display_manager"] = bool(found["display_manager"])
        desktop["terminate"] = [item["id"] for item in found["sessions"] if item["type"] in GRAPHICAL
                                and (force or not item["own"])]
    return {"close": [{"pid": pid, "name": name} for pid, name in sorted(close.items())], "left": left, "desktop": desktop,
            "governor": sorted(cpu for cpu, name in found["governors"].items() if name != hs.GOVERNOR)}


def leftover(desktop, uid, own, proc="/proc"):
    """The processes of a desktop session that still run behind the display manager: (those to end, those to name).

    A session that logind does not hold as a graphical one, as some remote desktops are, leaves
    its display server running. One of this user is asked to end. One of another user is named
    with the command that ends it.
    """
    end, name = [], []
    for item in desktop:
        owner = uid_of(item["pid"], proc)
        if item["pid"] in own:
            name.append(dict(item, why="this shell runs inside it"))
        elif uid == 0 or owner == uid:
            end.append(item)
        else:
            name.append(dict(item, why=f"of another user: sudo kill {item['pid']}"))
    return end, name


def describe(plan, found, say):
    check = found["check"]
    say("quiet_host: the check says: " + ("quiet host" if check["quiet"] else "; ".join(
        f"{item['cause']}: {item['detail']}" for item in check["causes"])))
    for item in plan["close"]:
        say(f"  close    {item['name']} (pid {item['pid']}): asked to end")
    for item in plan["left"]:
        say(f"  left     {item['name']} (pid {item['pid']}): {item['why']}")
    desktop = plan["desktop"]
    if desktop["refused"]:
        say(f"  desktop  not stopped: {desktop['refused']}")
    elif desktop["needed"]:
        say("  desktop  " + ("the display manager is stopped" if desktop["stop_display_manager"] else
                             "no display manager is active")
            + (f", and the graphical session(s) {', '.join(desktop['terminate'])} are ended" if desktop["terminate"] else "")
            + f" (processes: {', '.join(found['desktop']) or 'none by name'}). A login over SSH is not touched")
    if plan["governor"]:
        say(f"  governor {len(plan['governor'])} CPU(s) are set to {hs.GOVERNOR}")
    if not (plan["close"] or plan["left"] or desktop["needed"] or plan["governor"]):
        say("  nothing to do")


def command(words, text=None, prompt=True):
    """Run one command that changes the host, with sudo where this user is not root. Returns its status.

    prompt False asks sudo for no password (sudo -n) and gives the command no terminal to read
    from: where a password is needed the command fails with the status of sudo, and nothing
    waits for a person.
    """
    words = [str(word) for word in words]
    if os.geteuid() != 0:
        words = ["sudo"] + ([] if prompt else ["-n"]) + words
    quiet = {} if prompt or text is not None else {"stdin": subprocess.DEVNULL}
    try:
        return subprocess.run(words, input=text, text=True, stdout=subprocess.DEVNULL if text else None,
                              check=False, **quiet).returncode
    except OSError as error:
        print(f"quiet_host: {words[0]} cannot be started: {error}", file=sys.stderr)
        return 127


def batch(words, text=None):
    """The command of a call that nobody watches: sudo without a prompt."""
    return command(words, text, prompt=False)


def alive(pid, proc="/proc"):
    return (Path(proc) / str(pid)).exists()


def apply(plan, say, run=command, kill=os.kill, wait=10.0, hard=False, sleep=time.sleep, living=alive,
          governor_path="/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor", governors=None):
    """Do what a plan says. Returns what restore needs: {"display_manager", "governors"}."""
    made = {"display_manager": False, "governors": {}}
    for item in plan["close"]:
        try:
            kill(item["pid"], signal.SIGTERM)
        except (ProcessLookupError, PermissionError) as error:
            say(f"  close    {item['name']} (pid {item['pid']}): {type(error).__name__}")
    deadline = time.monotonic() + wait
    while any(living(item["pid"]) for item in plan["close"]) and time.monotonic() < deadline:
        sleep(0.2)
    for item in plan["close"]:
        if living(item["pid"]):
            if hard:
                kill(item["pid"], signal.SIGKILL)
                say(f"  close    {item['name']} (pid {item['pid']}): did not end when asked, and was killed (--kill)")
            else:
                say(f"  close    {item['name']} (pid {item['pid']}): still runs. --kill ends it")
    desktop = plan["desktop"]
    if desktop["stop_display_manager"]:
        status = run(["systemctl", "stop", DISPLAY_MANAGER])
        made["display_manager"] = status == 0
        say(f"  desktop  systemctl stop {DISPLAY_MANAGER}: " + ("done" if status == 0 else f"status {status}"))
    for name in desktop["terminate"]:
        status = run(["loginctl", "terminate-session", name])
        say(f"  desktop  loginctl terminate-session {name}: " + ("done" if status == 0 else f"status {status}"))
    for cpu in plan["governor"]:
        status = run(["tee", governor_path.format(cpu=cpu)], hs.GOVERNOR + "\n")
        if status == 0:
            made["governors"][str(cpu)] = (governors or {}).get(cpu)
        else:
            say(f"  governor CPU {cpu}: status {status}")
    if plan["governor"]:
        say(f"  governor {len(made['governors'])} of {len(plan['governor'])} CPU(s) set to {hs.GOVERNOR}")
    return made


def restore(state, say, run=command, governor_path="/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"):
    """Start again what quiet stopped. Returns 0 where every command did."""
    failed = 0
    if state.get("display_manager"):
        status = run(["systemctl", "start", DISPLAY_MANAGER])
        failed += status != 0
        say(f"quiet_host: systemctl start {DISPLAY_MANAGER}: " + ("done" if status == 0 else f"status {status}"))
    for cpu, name in sorted((state.get("governors") or {}).items(), key=lambda item: int(item[0])):
        if name:
            failed += run(["tee", governor_path.format(cpu=cpu)], name + "\n") != 0
    if state.get("governors"):
        say(f"quiet_host: the governor of {len(state['governors'])} CPU(s) is set back")
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("plan", "quiet", "restore"))
    parser.add_argument("--keep-desktop", action="store_true", help="quiet: leave the desktop session; the check still fails")
    parser.add_argument("--force", action="store_true", help="quiet: stop the desktop session from inside it")
    parser.add_argument("--kill", action="store_true", help="quiet: kill a program that does not end when asked")
    parser.add_argument("--wait", type=float, default=10.0, help="quiet: seconds a program is given to end (default 10)")
    parser.add_argument("--batch", action="store_true",
                        help="quiet, restore: ask sudo without a prompt; a step that needs a password fails and is said")
    args = parser.parse_args(argv)
    say = lambda text: print(text, flush=True)  # noqa: E731
    run = batch if args.batch else command
    if args.action == "restore":
        if not STATE.is_file():
            shown = STATE.relative_to(ROOT) if STATE.is_relative_to(ROOT) else STATE
            say(f"quiet_host: {shown} is not here: quiet stopped nothing that restore would start")
            return 0
        status = restore(json.loads(STATE.read_text(encoding="ascii")), say, run)
        if status == 0:
            STATE.unlink()
        return status
    found = read_host()
    plan = plan_of(found, os.getuid(), ancestry(), args.keep_desktop, args.force)
    describe(plan, found, say)
    if args.action == "plan":
        say("quiet_host: a plan: nothing was changed. make quiet does it")
        return 0 if found["check"]["quiet"] else 1
    made = apply(plan, say, run=run, wait=args.wait, hard=args.kill, governors=found["governors"])
    if made["display_manager"] or made["governors"]:
        before = json.loads(STATE.read_text(encoding="ascii")) if STATE.is_file() else {}
        kept = {"display_manager": bool(made["display_manager"] or before.get("display_manager")),
                "governors": dict(made["governors"], **(before.get("governors") or {})),
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(kept, indent=2, sort_keys=True) + "\n", encoding="ascii")
    time.sleep(2.0)     # a session that was ended lets go of the GPU
    desktop = plan["desktop"]
    if desktop["needed"] and not desktop["refused"]:
        end, named = leftover(hs.processes("/proc", hs.DESKTOP_PROCESSES), os.getuid(), ancestry())
        for item in end:
            say(f"  desktop  {item['name']} (pid {item['pid']}) still runs behind the display manager: asked to end")
            try:
                os.kill(item["pid"], signal.SIGTERM)
            except (ProcessLookupError, PermissionError) as error:
                say(f"  desktop  {item['name']} (pid {item['pid']}): {type(error).__name__}")
        for item in named:
            say(f"  desktop  {item['name']} (pid {item['pid']}) still runs and is left: {item['why']}")
        if end:
            time.sleep(2.0)
    check = hs.quiet_host(hs.collect())
    if check["quiet"]:
        say("quiet_host: quiet host: no compute client, no desktop session, every governor " + hs.GOVERNOR
            + ". make unquiet puts the desktop back")
        return 0
    for item in check["causes"]:
        say(f"quiet_host: not a quiet host yet: {item['cause']}: {item['detail']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
