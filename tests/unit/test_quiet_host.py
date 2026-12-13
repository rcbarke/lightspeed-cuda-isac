"""Unit cases of quiet_host.py, the utility that makes a host quiet for a timed session: python tests/unit/test_quiet_host.py

No process is ended, no command is run and no host is read: the plan is made from facts that a
case states, and what a plan does is handed to stand-ins. The vectors:

  * a browser and a program that holds the GPU are asked to end; the display server and the
    compositor are not ended one by one, but with their session;
  * the shell that asks, a program of another user and the MPS daemon are left and named;
  * from a login over SSH the display manager is stopped and every graphical session is ended,
    and the SSH session is not; from inside the desktop session the step is refused;
  * restore starts the display manager only where quiet stopped it, and sets the governors back.
"""

from pathlib import Path
import signal
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import quiet_host as qh  # noqa: E402


def host(session="tty", manager=True, governors=None, clients=None, browsers=None):
    return {
        "clients": clients if clients is not None else [
            {"pid": 100, "comm": "Xorg", "uid": 1000, "kind": "graphics"},
            {"pid": 101, "comm": "gnome-shell", "uid": 1000, "kind": "graphics"},
            {"pid": 200, "comm": "chrome", "uid": 1000, "kind": "graphics"},
            {"pid": 300, "comm": "nautilus", "uid": 1000, "kind": "graphics"},
            {"pid": 400, "comm": "python3", "uid": 1000, "kind": "compute"},
            {"pid": 500, "comm": "python3", "uid": 2000, "kind": "compute"},
            {"pid": 600, "comm": "nvidia-cuda-mps-server", "uid": 1000, "kind": "compute"},
            {"pid": 700, "comm": "kitty", "uid": 1000, "kind": "graphics"}],
        "browsers": browsers if browsers is not None else [{"pid": 200, "comm": "chrome", "uid": 1000},
                                                           {"pid": 201, "comm": "chrome", "uid": 1000},
                                                           {"pid": 210, "comm": "firefox", "uid": 1000}],
        "desktop": ["Xorg", "gdm-x-session", "gnome-shell"], "session_type": session, "display_manager": manager,
        "sessions": [{"id": "2", "type": "x11", "user": "ryan", "own": session == "x11"},
                     {"id": "c7", "type": "x11", "user": "ryan", "own": False},
                     {"id": "9", "type": "tty", "user": "ryan", "own": session == "tty"}],
        "governors": governors if governors is not None else {0: "performance", 1: "ondemand", 2: "ondemand"},
        "check": {"quiet": False, "causes": [{"cause": "desktop_session", "detail": "a desktop session runs"}]}}


class Plan(unittest.TestCase):
    def test_programs_are_asked_to_end_and_the_shell_another_user_and_the_mps_daemon_are_left(self):
        plan = qh.plan_of(host(), uid=1000, own={700, 1})
        self.assertEqual([(item["pid"], item["name"]) for item in plan["close"]],
                         [(200, "chrome"), (201, "chrome"), (210, "firefox"), (300, "nautilus"), (400, "python3")])
        left = {item["pid"]: item["why"] for item in plan["left"]}
        self.assertEqual(sorted(left), [500, 600, 700])
        self.assertIn("another user", left[500])
        self.assertIn("make mps-stop", left[600])
        self.assertIn("this shell runs inside it", left[700])
        # The display server and the compositor are no program to close: they end with their session.
        self.assertFalse({100, 101} & {item["pid"] for item in plan["close"] + plan["left"]})

    def test_from_ssh_the_display_manager_is_stopped_and_every_graphical_session_ended_but_not_the_ssh_one(self):
        desktop = qh.plan_of(host("tty"), 1000, set())["desktop"]
        self.assertEqual((desktop["needed"], desktop["stop_display_manager"], desktop["terminate"], desktop["refused"]),
                         (True, True, ["2", "c7"], None))
        # A remote desktop that no display manager started is a graphical session as well.
        self.assertEqual(qh.plan_of(host("tty", manager=False), 1000, set())["desktop"]["stop_display_manager"], False)
        self.assertEqual(qh.plan_of(host("tty", manager=False), 1000, set())["desktop"]["terminate"], ["2", "c7"])

    def test_from_inside_the_desktop_session_the_step_is_refused_and_the_programs_are_still_closed(self):
        plan = qh.plan_of(host("x11"), 1000, set())
        self.assertIn("log in over SSH", plan["desktop"]["refused"])
        self.assertEqual((plan["desktop"]["stop_display_manager"], plan["desktop"]["terminate"]), (False, []))
        self.assertTrue(plan["close"])
        forced = qh.plan_of(host("x11"), 1000, set(), force=True)["desktop"]
        self.assertEqual((forced["refused"], forced["stop_display_manager"], forced["terminate"]), (None, True, ["2", "c7"]))
        kept = qh.plan_of(host("tty"), 1000, set(), keep_desktop=True)["desktop"]
        self.assertIn("--keep-desktop", kept["refused"])
        self.assertEqual(kept["terminate"], [])

    def test_a_host_without_a_desktop_needs_no_step_and_only_other_governors_are_set(self):
        plan = qh.plan_of(dict(host(clients=[], browsers=[]), desktop=[]), 1000, set())
        self.assertEqual((plan["close"], plan["desktop"]["needed"], plan["governor"]), ([], False, [1, 2]))
        self.assertEqual(qh.plan_of(host(governors={0: "performance"}), 1000, set())["governor"], [])

    def test_what_still_runs_behind_the_display_manager_is_ended_for_this_user_and_named_for_another(self):
        import tempfile
        with tempfile.TemporaryDirectory() as scratch:
            for pid in (800, 801, 802):
                (Path(scratch) / str(pid)).mkdir()
            mine = (Path(scratch) / "800").stat().st_uid
            desktop = [{"pid": 800, "name": "Xorg"}, {"pid": 801, "name": "gnome-shell"}]
            end, named = qh.leftover(desktop, mine, {801}, scratch)
            self.assertEqual(([item["pid"] for item in end], [item["pid"] for item in named]), ([800], [801]))
            end, named = qh.leftover(desktop, mine + 1, set(), scratch)
            self.assertEqual(end, [])
            self.assertIn("sudo kill 800", named[0]["why"])


class Apply(unittest.TestCase):
    def setUp(self):
        self.said, self.commands, self.signals, self.gone = [], [], [], set()

    def run_(self, words, text=None):
        self.commands.append((list(words), text))
        return 0

    def kill(self, pid, sent):
        self.signals.append((pid, sent))
        if pid != 400:          # one program does not end when asked
            self.gone.add(pid)

    def test_quiet_asks_programs_to_end_stops_the_desktop_and_sets_the_governors(self):
        plan = qh.plan_of(host(), 1000, {700})
        made = qh.apply(plan, self.said.append, self.run_, self.kill, wait=0.0, sleep=lambda seconds: None,
                        living=lambda pid: pid not in self.gone, governors={0: "performance", 1: "ondemand", 2: "ondemand"})
        self.assertEqual(self.signals, [(pid, signal.SIGTERM) for pid in (200, 201, 210, 300, 400)])
        self.assertTrue(any("pid 400" in text and "still runs. --kill ends it" in text for text in self.said))
        self.assertEqual([words for words, _ in self.commands][:3],
                         [["systemctl", "stop", "display-manager"], ["loginctl", "terminate-session", "2"],
                          ["loginctl", "terminate-session", "c7"]])
        self.assertEqual([(words[0], words[1].split("/cpu/")[1], text) for words, text in self.commands[3:]],
                         [("tee", "cpu1/cpufreq/scaling_governor", "performance\n"),
                          ("tee", "cpu2/cpufreq/scaling_governor", "performance\n")])
        self.assertEqual(made, {"display_manager": True, "governors": {"1": "ondemand", "2": "ondemand"}})

    def test_a_program_that_does_not_end_is_killed_only_where_that_is_asked(self):
        plan = qh.plan_of(host(), 1000, {700})
        qh.apply(plan, self.said.append, self.run_, self.kill, wait=0.0, hard=True, sleep=lambda seconds: None,
                 living=lambda pid: pid not in self.gone)
        self.assertEqual(self.signals[-1], (400, signal.SIGKILL))

    def test_a_refused_desktop_step_runs_no_command_on_the_session(self):
        plan = qh.plan_of(host("x11", governors={0: "performance"}), 1000, set())
        made = qh.apply(plan, self.said.append, self.run_, self.kill, wait=0.0, sleep=lambda seconds: None,
                        living=lambda pid: False)
        self.assertEqual((self.commands, made), ([], {"display_manager": False, "governors": {}}))

    def test_restore_starts_only_what_quiet_stopped_and_sets_the_governors_back(self):
        status = qh.restore({"display_manager": True, "governors": {"2": "ondemand", "1": "schedutil"}}, self.said.append,
                            self.run_)
        self.assertEqual(status, 0)
        self.assertEqual(self.commands[0], (["systemctl", "start", "display-manager"], None))
        self.assertEqual([(words[1].split("/cpu/")[1], text) for words, text in self.commands[1:]],
                         [("cpu1/cpufreq/scaling_governor", "schedutil\n"), ("cpu2/cpufreq/scaling_governor", "ondemand\n")])
        self.commands.clear()
        self.assertEqual(qh.restore({"display_manager": False, "governors": {}}, self.said.append, self.run_), 0)
        self.assertEqual(self.commands, [])


class Host(unittest.TestCase):
    def test_the_processes_above_this_one_are_found_and_the_plan_of_this_host_resolves(self):
        mine = qh.ancestry()
        self.assertIn(__import__("os").getpid(), mine)
        self.assertIn(__import__("os").getppid(), mine)
        found = qh.read_host(tool=lambda words, *rest: None)    # no tool answers: no client, no session, no manager
        plan = qh.plan_of(found, __import__("os").getuid(), mine)
        self.assertEqual((found["clients"], found["sessions"], found["display_manager"]), ([], [], False))
        said = []
        qh.describe(plan, found, said.append)
        self.assertTrue(said[0].startswith("quiet_host: the check says: "))


if __name__ == "__main__":
    unittest.main()
