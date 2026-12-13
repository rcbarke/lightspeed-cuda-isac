"""Unit gate of the one command that collects a host (workshop step I-16): python tests/unit/test_ws_collect.py

scripts/ws_collect.py starts the sessions of the frozen runner one behind the other until the
record of a host owes nothing, and is left to run for a night. Its cases take it through whole
collections on trees of the double tests/unit/ws_collection_double.py, with the runner itself
in every session: its preflight, its order, its retries, its record and its session records.
What is asked of a machine is answered by one double of the seam of the tool, the class
Machine below, and each case sets what the machine is like. The vectors:

  * the order of a host: the units that a timed unit reads, the timed list, the rest; and the
    order of the card where it is asked for;
  * a call that cannot run ends before a unit: a tree with a file beside it, a receipt that does
    not verify, a lock that stays held, a host that --quiet strict cannot make quiet;
  * a failed unit is run again by the next round, a unit that reads it with it, and a unit that
    never executes ends the call with its name and its reason and takes no other unit with it;
  * a call that was stopped goes on where the record stands, and runs nothing twice;
  * a host that cannot be made quiet runs its timed list as it is, with the record of the
    decision beside the session, which the summary reads; --quiet leave changes nothing of it;
  * the two states of a station, with the commands of the declared layout between them, the
    record of each change, the state put back, and the files of the host recorded last;
  * without sudo a station collects the state it is in and says what is left.

Turned off, each named here (line 11 of the split): the sessions run in this process and not
as a command (the method session of the seam; the command line it would start is asserted by
one case, and the method that starts a command is run on three small commands of its own);
sudo, the quiet-host tool and nvidia-smi are answered by the double and are first run on a
host by make collect-plan and make collect; and the inputs of a unit by hash, as in the double.

    python tests/unit/test_ws_collect.py -v
"""

import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import collection as col  # noqa: E402
import host_state as hs  # noqa: E402
import run_workshop as runner  # noqa: E402
import ws_collect as collect  # noqa: E402
import ws_collection as tool  # noqa: E402
import ws_collection_double as double  # noqa: E402

SPARK_LEGS = [("dataset", ("pusch-20", "pusch-100")), ("timed", ()), ("dataset", ())]


class Machine(double.Site):
    """Everything that the tool asks of a machine, answered from what a case set, with what was asked kept in order."""

    def __init__(self, root, host=double.SPARK, state="full_device"):
        super().__init__(host, state)
        self.root = Path(root)
        self.quiet = False          # a host with a desktop, until quiet is asked
        self.can_quiet = True       # does the quiet-host tool make it quiet
        self.sudo_ready, self.sudo_given, self.tty, self.prompts = True, True, True, 0
        self.can_switch, self.layout_bound = True, True
        self.timeline, self.slept, self.kept = [], [], False
        self.interrupt_at = None    # the number of the session at which the call is stopped by hand
        self.claimed_by, self.unclaimed = None, False
        self.on_sleep = None

    # -- the seam of the tool
    def sleep(self, seconds):
        self.slept.append(seconds)
        if self.on_sleep:
            self.on_sleep()

    def interactive(self):
        return self.tty

    def is_root(self):
        return False

    def who(self, root):
        return "Unit Owner"

    def sudo(self, prompt=False):
        if prompt:
            self.prompts += 1
            self.sudo_ready = self.sudo_given
        return self.sudo_ready

    def claim(self, path):
        return self.claimed_by

    def unclaim(self, path):
        self.unclaimed = True

    def keep_sudo(self, say):
        self.kept = True

    def drop_sudo(self):
        self.kept = False

    def quiet_check(self, phy_cpus=None):
        return hs.quiet_host(self.report())

    def stream(self, command, log, timeout, root, say, env=None):
        words = [str(word) for word in command]
        state = self.root / collect.QUIET_STATE
        if len(words) > 2 and words[1] == collect.QUIET_TOOL:
            self.timeline.append(("quiet_host", words[2], tuple(words[3:])))
            if words[2] == "plan":
                say("quiet_host: the check says: governor: the governor is not performance")
                return 1
            if words[2] == "quiet":
                if self.can_quiet and self.sudo_ready:
                    self.quiet = True
                    double.write(state, {"display_manager": True, "governors": {}})
                say("quiet_host: " + ("quiet host" if self.quiet else "not a quiet host yet"))
                return 0 if self.quiet else 1
            if not self.sudo_ready:
                return 1
            state.unlink(missing_ok=True)
            self.quiet = False
            return 0
        self.timeline.append(("command", tuple(words)))
        if "nvidia-smi" in words and "-mig" in words:
            if words[:2] != ["sudo", "-n"]:
                return 1
            if self.can_switch:
                self.gpu_state = "mig_on" if words[-1] == "1" else "mig_off"
            say("Enabled MIG Mode" if words[-1] == "1" else "Disabled MIG Mode")
            return 0
        if "nvidia-smi" in words or words[0] == "make":
            say("done")
            return 0
        if len(words) > 1 and words[1] == "scripts/run_m3.py":
            return 0 if self.layout_bound else 1
        if words[0] == "rsync":
            return 0
        return 127

    def session(self, root, which, only, seal, relaxed, log, timeout, say):
        self.timeline.append(("session", which, tuple(only or ()), None if relaxed is None else relaxed["mode"], self.gpu_state))
        if self.interrupt_at == sum(1 for item in self.timeline if item[0] == "session"):
            raise KeyboardInterrupt
        words = ["run", "--entries", "held_out", "--protocol", seal, "--list", which]
        for name in only or []:
            words += ["--unit", name]
        site = self if relaxed is None else collect.Relaxed(self, relaxed["by"], relaxed["mode"], relaxed["effort"], say)
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            status = runner.main(words, site=site, root=root, say=say)
        for text in errors.getvalue().splitlines():
            say(text)
        return status

    # -- what a case reads
    def sessions(self):
        return [item[1:3] for item in self.timeline if item[0] == "session"]

    def kinds(self):
        return [item[0] if item[0] != "quiet_host" else item[1] for item in self.timeline
                if item[0] in ("session", "quiet_host")]


def call(root, site, *words):
    """One call of the tool on a tree of the double: (its status, what it said)."""
    said = []
    with double.no_sets(), contextlib.redirect_stderr(io.StringIO()) as errors:
        status = collect.main(list(words), site=site, root=root, say=said.append)
    return status, said + errors.getvalue().splitlines()


def lines_of(root, host):
    return cp.read_lines(Path(root) / cp.RESULTS_ROOT / "w1" / "hosts" / host / cp.CAMPAIGN_FILE)


def executed(root, host):
    return sorted(cp.executed(lines_of(root, host)))


def session_dir(root, host, number):
    return Path(root) / cp.RESULTS_ROOT / "w1" / "hosts" / host / "sessions" / str(number)


class Case(unittest.TestCase):
    """A tree of the double for each case, copied from one that the class made once."""

    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.template = double.tree(Path(cls.scratch.name) / "template")

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name) / "tree"
        shutil.copytree(self.template, self.root)

    def said(self, lines, text):
        self.assertTrue(any(text in line for line in lines), f"{text!r} is in none of:\n" + "\n".join(lines[-40:]))


class Orders(unittest.TestCase):
    def setUp(self):
        self.lists = cp.load_json(ROOT / double.RECORDS / cp.LISTS_FILE)
        self.seed = json.loads((ROOT / double.RECORDS / "protocol.json").read_text())["resampling"]["seed"]

    def test_the_timed_list_follows_the_units_it_reads_and_the_rest_of_the_dataset_follows_it(self):
        legs = col.legs_of(self.lists, "spark", "full_device")
        self.assertEqual([(leg["list"], tuple(leg["units"] or ())) for leg in legs], SPARK_LEGS)
        # No unit is in two legs by name: the last leg is the list, which runs what the record does not hold.
        self.assertEqual([(leg["list"], leg["units"]) for leg in col.legs_of(self.lists, "spark", "full_device", "listed")],
                         [("dataset", None), ("timed", None)])
        for state in ("mig_off", "mig_on"):
            for order in col.ORDERS:
                self.assertEqual([leg["list"] for leg in col.legs_of(self.lists, "station", state, order)], ["timed"])
        with self.assertRaisesRegex(col.CollectionError, "timed_early, listed"):
            col.legs_of(self.lists, "spark", "full_device", "at_random")

    def test_what_a_host_still_owes_is_what_a_session_of_the_runner_would_run(self):
        left = col.attempts_left(self.lists, self.seed, "spark", "full_device", [])
        self.assertEqual((len(left), sum(item["list"] == "dataset" for item in left),
                          sum(item["list"] == "timed" and item["sample"] for item in left),
                          sum(not item["sample"] for item in left)), (23, 13, 9, 1))
        first = col.attempts_left(self.lists, self.seed, "spark", "full_device", [], "dataset", ["pusch-20", "pusch-100"])
        self.assertEqual([item["unit"] for item in first], ["pusch-20", "pusch-100"])
        done = [{"unit": "pusch-20", "repetition": 1, "outcome": "executed"},
                {"unit": "pusch-100", "repetition": 1, "outcome": "failed"}]
        self.assertEqual([item["unit"] for item in col.attempts_left(self.lists, self.seed, "spark", "full_device", done,
                                                                    "dataset", ["pusch-20", "pusch-100"])], ["pusch-100"])
        self.assertEqual(len(col.attempts_left(self.lists, self.seed, "station", "mig_on", [])), 4)


class Reference(Case):
    """The host that holds the dataset: one state, both lists."""

    def test_a_host_that_is_left_to_run_collects_everything_in_the_order_of_the_call_and_puts_its_desktop_back(self):
        site = Machine(self.root)
        status, said = call(self.root, site, "run", "--pause", "0")
        self.assertEqual(status, 0, "\n".join(said[-30:]))
        self.assertEqual(site.sessions(), SPARK_LEGS)
        self.assertEqual(len(executed(self.root, double.SPARK)), 23)
        # Quiet is asked before a unit, while the person is there, and again before the timed list, which finds the
        # host quiet and runs nothing. The desktop is put back behind the timed list and not at the end of the night.
        self.assertEqual(site.kinds(), ["quiet", "session", "session", "restore", "session"])
        self.assertEqual((site.prompts, site.kept, site.quiet), (0, False, False))
        self.assertFalse((self.root / collect.QUIET_STATE).exists())
        for number in (1, 2, 3):
            self.assertTrue((session_dir(self.root, double.SPARK, number) / col.END_STATE_FILE).is_file(), number)
            self.assertFalse((session_dir(self.root, double.SPARK, number) / col.RELAXED_FILE).exists(), number)
        self.said(said, "every attempt of unit-spark is executed")
        self.said(said, "make collect-close")
        # The tree is as it was: everything of a call lies under the results.
        events = self.root / cp.RESULTS_ROOT / "w1" / collect.COLLECT_DIR / double.SPARK / collect.EVENTS_FILE
        kinds = [json.loads(text)["event"] for text in events.read_text().splitlines()]
        self.assertEqual((kinds[0], kinds[-1], kinds.count("leg")), ("start", "end", 3))
        self.assertFalse((self.root / double.RECORDS / cp.DATASET_FILE).exists())
        # A second call finds nothing owed and starts nothing.
        again = Machine(self.root)
        status, said = call(self.root, again, "run")
        self.assertEqual((status, again.timeline), (0, []))
        self.said(said, "state full_device: every attempt is executed")

    def test_the_order_of_the_card_is_kept_where_it_is_asked_for(self):
        site = Machine(self.root)
        status, _ = call(self.root, site, "run", "--order", "listed", "--pause", "0")
        self.assertEqual((status, site.sessions()), (0, [("dataset", ()), ("timed", ())]))
        self.assertEqual(site.kinds(), ["quiet", "session", "session", "restore"])

    def test_sudo_is_asked_for_once_at_the_start_and_kept(self):
        site = Machine(self.root)
        site.sudo_ready = False
        kept = []
        site.keep_sudo = lambda say: kept.append(True)
        status, said = call(self.root, site, "run", "--pause", "0")
        self.assertEqual((status, site.prompts, kept), (0, 1, [True]), "\n".join(said[-20:]))
        self.said(said, "sudo is asked for once, now, for the quiet host of the timed list")

    def test_a_host_that_cannot_be_made_quiet_runs_its_timed_list_as_it_is_with_the_record_of_the_decision(self):
        site = Machine(self.root)
        site.can_quiet = False
        status, said = call(self.root, site, "run", "--pause", "0", "--quiet-wait", "0")
        self.assertEqual(status, 0, "\n".join(said[-30:]))
        self.assertEqual([item[1:4] for item in site.timeline if item[0] == "session"],
                         [("dataset", ("pusch-20", "pusch-100"), None), ("timed", (), "relax"), ("dataset", (), None)])
        self.assertEqual(len(executed(self.root, double.SPARK)), 23)
        record = json.loads((session_dir(self.root, double.SPARK, 2) / col.RELAXED_FILE).read_text())
        self.assertEqual((record["schema"], record["by"], record["mode"]), (col.RELAXED_SCHEMA, "Unit Owner", "relax"))
        self.assertTrue(record["causes"][0].startswith("governor: the governor is not performance"))
        self.assertIn("quiet_host.py quiet --batch, try 1: status 1", record["effort"][0])
        # The record of the host state is that of the host, and the session of the runner says what it was told.
        self.assertFalse(hs.load(session_dir(self.root, double.SPARK, 2) / col.START_STATE_FILE)["quiet_host"]["quiet"])
        session = json.loads((session_dir(self.root, double.SPARK, 2) / col.SESSION_FILE).read_text())
        self.assertIn("NOT A QUIET HOST", session["preflight"]["host_state"]["said"])
        self.said(said, "THIS IS NO QUIET HOST, and the timed list runs on it as it is, by the decision of Unit Owner")
        self.said(said, "A cause that only a person can remove is removed now")
        # The summary states it, and a session of that kind fails nothing: it is said.
        content, _ = tool.collect(double.context(self.root, site), "held_out")
        timed = [entry for entry in content["sessions"] if entry["timed_samples"]]
        self.assertEqual([(entry["number"], entry["quiet_relaxed"]["by"]) for entry in timed], [(2, "Unit Owner")])
        problems, notes = col.session_problems(content["sessions"])
        self.assertEqual(problems, [])
        self.assertTrue(any("on a host that was NOT QUIET, as the host was, by the decision of Unit Owner (relax)" in text
                            for text in notes))

    def test_strict_ends_in_the_first_minute_on_a_host_that_cannot_be_made_quiet(self):
        site = Machine(self.root)
        site.can_quiet = False
        status, said = call(self.root, site, "run", "--quiet", "strict", "--quiet-wait", "0")
        self.assertEqual((status, site.sessions()), (3, []))
        self.said(said, "it ends here, before a unit: remove the cause, or start it with --quiet relax")
        self.assertFalse((self.root / cp.RESULTS_ROOT / "w1" / "hosts").exists())

    def test_strict_runs_no_timed_session_on_a_host_that_lost_its_quiet_and_collects_the_rest(self):
        site = Machine(self.root)
        asked = []

        def quiet_once(phy_cpus=None, check=site.quiet_check):
            asked.append(len(asked))
            site.can_quiet = len(asked) < 3     # quiet at the start, and a desktop that came back for good behind it
            site.quiet = site.quiet and site.can_quiet
            return check(phy_cpus)

        site.quiet_check = quiet_once
        status, said = call(self.root, site, "run", "--quiet", "strict", "--quiet-wait", "0", "--pause", "0")
        self.assertEqual(status, 1, "\n".join(said[-30:]))
        self.assertTrue(all(which == "dataset" for which, _ in site.sessions()))
        self.assertEqual(sorted({unit for unit, _ in executed(self.root, double.SPARK)}),
                         sorted(unit["id"] for unit in double.lists_of(self.root)["units"]
                                if unit["host"] == "spark" and unit["list"] == "dataset"))
        self.said(said, "the timed list is not started: this is no quiet host")
        self.said(said, "spark-gnb (full_device) is not collected: no attempt of it is in the record")

    def test_leave_changes_nothing_of_the_host(self):
        site = Machine(self.root)
        status, said = call(self.root, site, "run", "--quiet", "leave", "--pause", "0")
        self.assertEqual(status, 0, "\n".join(said[-30:]))
        self.assertEqual([item for item in site.timeline if item[0] == "quiet_host"], [])
        self.assertEqual((site.prompts, site.quiet), (0, False))
        record = json.loads((session_dir(self.root, double.SPARK, 2) / col.RELAXED_FILE).read_text())
        self.assertEqual((record["mode"], record["effort"]),
                         ("leave", ["nothing of the host was changed, as the call was asked (--quiet leave)"]))

    def test_a_unit_that_fails_is_run_again_by_the_next_round_with_the_unit_that_reads_it(self):
        site = Machine(self.root)
        site.fail_first = {"srs-20": 3}         # once, and both times that the runner runs it again at once
        status, said = call(self.root, site, "run", "--pause", "7")
        self.assertEqual(status, 0, "\n".join(said[-30:]))
        self.assertEqual(site.sessions(), SPARK_LEGS + [("dataset", ())])
        lines = lines_of(self.root, double.SPARK)
        self.assertEqual([line["outcome"] for line in lines if line["unit"] == "srs-20"], ["failed"] * 3 + ["executed"])
        self.assertEqual([line["outcome"] for line in lines if line["unit"] == "baseline-20"], ["refused", "executed"])
        self.assertEqual(site.slept, [7.0])
        self.said(said, "round 1 of at most 4 left 2 attempt(s) of baseline-20, srs-20")
        # No executed attempt was run a second time.
        ran = [(line["unit"], line["repetition"]) for line in lines if line["outcome"] == "executed" and line["sample"]]
        self.assertEqual(len(ran), len(set(ran)))

    def test_a_unit_that_never_executes_ends_the_call_with_its_reason_and_takes_no_other_unit_with_it(self):
        site = Machine(self.root)
        site.fail_first = {"framework-100": 99}
        status, said = call(self.root, site, "run", "--pause", "0")
        self.assertEqual(status, 1)
        self.assertEqual(len(executed(self.root, double.SPARK)), 22)
        # The round that ran everything else, and two that brought nothing: then the call stops asking.
        self.assertEqual(site.sessions(), SPARK_LEGS + [("dataset", ())] * 2)
        self.said(said, "two rounds brought no further executed attempt")
        self.said(said, "framework-100 (full_device) is not collected: failed: step 1 (framework_replay) ended with status 2")
        self.said(said, "1 attempt(s) of this host are still owed. The same command goes on where the record stands")

    def test_a_call_that_is_stopped_goes_on_where_the_record_stands(self):
        site = Machine(self.root)
        site.interrupt_at = 2
        status, said = call(self.root, site, "run", "--pause", "0")
        self.assertEqual(status, 130)
        self.assertEqual(sorted({unit for unit, _ in executed(self.root, double.SPARK)}), ["pusch-100", "pusch-20"])
        self.said(said, "stopped by hand. The record holds what was executed")
        again = Machine(self.root)
        status, said = call(self.root, again, "run", "--pause", "0")
        self.assertEqual(status, 0, "\n".join(said[-30:]))
        self.assertEqual(again.sessions(), SPARK_LEGS[1:])
        self.assertEqual(len(executed(self.root, double.SPARK)), 23)
        self.assertEqual(again.launched.count("pusch-20"), 0)

    def test_a_call_that_cannot_run_ends_before_a_unit(self):
        site = Machine(self.root)
        site.dirty = ["?? sprint-i16.patch"]
        status, said = call(self.root, site, "run")
        self.assertEqual((status, site.timeline), (2, []))
        self.said(said, "1 changed or untracked file(s), ?? sprint-i16.patch among them")
        self.said(said, "nothing was started")
        site = Machine(self.root)
        site.bad_checks = {"native_core.py"}
        status, said = call(self.root, site, "run")
        self.assertEqual((status, site.sessions()), (2, []))
        self.said(said, "the check core failed with status 1")
        runner_file = self.root / "scripts/ws_stage.py"
        runner_file.write_text(runner_file.read_text() + "\n# changed behind the freeze\n")
        status, said = call(self.root, Machine(self.root), "run")
        self.assertEqual(status, 2)
        self.said(said, "scripts/ws_stage.py has the hash")

    def test_a_lock_that_is_held_is_waited_for_and_stops_the_call_where_it_stays_held(self):
        site = Machine(self.root)
        site.free = False
        site.on_sleep = lambda: setattr(site, "free", True)
        status, said = call(self.root, site, "run", "--pause", "0")
        self.assertEqual((status, site.slept[0]), (0, 30.0), "\n".join(said[-20:]))
        self.said(said, "the host is not free: waiting for its lock")
        held = Machine(self.root)
        held.free = False
        other = Path(self.work.name) / "other"
        shutil.copytree(self.template, other)
        status, said = call(other, held, "run", "--lock-wait", "0")
        self.assertEqual((status, held.sessions()), (2, []))
        self.said(said, "the host is not free")

    def test_one_call_collects_a_host_at_a_time(self):
        site = Machine(self.root)
        site.claimed_by = 4242
        status, said = call(self.root, site, "run")
        self.assertEqual((status, site.timeline, site.unclaimed), (2, [], False))
        self.said(said, "another call of this tool collects this host, process 4242")
        free = Machine(self.root)
        self.assertEqual(call(self.root, free, "run", "--pause", "0")[0], 0)
        self.assertTrue(free.unclaimed)

    def test_the_plan_says_what_a_call_would_do_and_changes_nothing(self):
        site = Machine(self.root)
        status, said = call(self.root, site, "plan")
        self.assertEqual(status, 0)
        self.said(said, "state full_device: owed: 23 attempt(s)")
        self.said(said, "a session of the units of the dataset that a timed unit reads (pusch-20, pusch-100): 2 attempt(s)")
        self.said(said, "a session of the timed list: 10 attempt(s)")
        self.said(said, "a session of the dataset list, which runs what the record does not hold: 11 attempt(s)")
        self.said(said, "the host is not quiet now: governor")
        self.said(said, "--quiet relax: quiet_host.py quiet is tried first")
        self.said(said, "nothing was started, changed or asked for")
        self.assertEqual([item for item in site.timeline if item[:2] != ("quiet_host", "plan")], [])
        self.assertEqual((site.prompts, sorted(path.name for path in (self.root / "results").iterdir())
                          if (self.root / "results").is_dir() else []), (0, []))


class Station(Case):
    """The host with two states of MIG and one timed unit in each."""

    def station(self, state="mig_off"):
        return Machine(self.root, double.STATION, state)

    def test_both_states_are_collected_with_the_change_between_them_recorded_and_the_files_recorded_last(self):
        site = self.station()
        status, said = call(self.root, site, "run", "--pause", "0")
        self.assertEqual(status, 0, "\n".join(said[-30:]))
        self.assertEqual([item[1:] for item in site.timeline if item[0] == "session"],
                         [("timed", (), None, "mig_off"), ("timed", (), None, "mig_on")])
        self.assertEqual(len(executed(self.root, double.STATION)), 8)
        commands = [" ".join(item[1]) for item in site.timeline if item[0] == "command"]
        self.assertEqual(commands[:5], ["make mps-stop", "sudo -n nvidia-smi -i 0 -mig 1",
                                        "sudo -n nvidia-smi mig -i 0 -cgi 3g.126gb,3g.126gb -C", "nvidia-smi -L",
                                        "python scripts/run_m3.py layout"])
        self.assertEqual(commands[5:], ["sudo -n nvidia-smi mig -i 0 -dci", "sudo -n nvidia-smi mig -i 0 -dgi",
                                        "sudo -n nvidia-smi -i 0 -mig 0", "nvidia-smi -L"])
        self.assertEqual(site.gpu_state, "mig_off")       # the state that the host was found in is put back
        host_dir = self.root / cp.RESULTS_ROOT / "w1" / "hosts" / double.STATION
        changes = sorted(path.name for path in (host_dir / col.HOST_CHANGES_DIR).iterdir())
        self.assertEqual(changes, ["01-mig_on.json", "02-mig_off.json"])
        first = json.loads((host_dir / col.HOST_CHANGES_DIR / changes[0]).read_text())
        self.assertEqual((first["schema"], first["from"], first["to"], first["reached"], first["layout_bound"], first["by"]),
                         (col.HOST_CHANGE_SCHEMA, "mig_off", "mig_on", True, True, "Unit Owner"))
        self.assertEqual([item["command"] for item in first["commands"]][1], "sudo nvidia-smi -i 0 -mig 1")
        # Nothing was written below the directory of the host behind its record of files: the copy verifies whole.
        found = cp.verify_files(host_dir, cp.load_json(host_dir / cp.FILES_FILE))
        self.assertEqual(found["not_in_the_record"], [])
        self.assertTrue(any(name.startswith(col.HOST_CHANGES_DIR) for name in cp.load_json(host_dir / cp.FILES_FILE)["files"]))
        self.said(said, "its files are recorded: its directory is copied to the host that holds the dataset")
        self.said(said, "rsync -a --info=progress2")
        self.assertEqual(site.kinds()[-1], "restore")
        content, _ = tool.collect(double.context(self.root, site), "held_out")
        self.assertEqual([(item["from"], item["to"], item["reached"]) for item in content["host_changes"][double.STATION]],
                         [("mig_off", "mig_on", True), ("mig_on", "mig_off", True)])

    def test_a_station_that_is_found_with_mig_on_runs_that_state_first(self):
        site = self.station("mig_on")
        status, _ = call(self.root, site, "run", "--pause", "0", "--keep-state")
        self.assertEqual(status, 0)
        self.assertEqual([item[4] for item in site.timeline if item[0] == "session"], ["mig_on", "mig_off"])
        self.assertEqual(site.gpu_state, "mig_off")       # left where the last session ran, as asked

    def test_without_sudo_the_state_it_is_in_is_collected_and_the_same_command_goes_on_later(self):
        site = self.station()
        site.sudo_ready, site.tty = False, False
        status, said = call(self.root, site, "run", "--pause", "0", "--quiet-wait", "0")
        self.assertEqual(status, 1)
        self.assertEqual([item[1:] for item in site.timeline if item[0] == "session"], [("timed", (), "relax", "mig_off")])
        self.said(said, "sudo is not to be had without a prompt")
        self.said(said, "the state of MIG is not changed from mig_off to mig_on")
        self.said(said, "station-mig_on (mig_on) is not collected: no attempt of it is in the record")
        host_dir = self.root / cp.RESULTS_ROOT / "w1" / "hosts" / double.STATION
        self.assertEqual(cp.verify_files(host_dir, cp.load_json(host_dir / cp.FILES_FILE))["not_in_the_record"], [])
        later = self.station()
        status, said = call(self.root, later, "run", "--pause", "0")
        self.assertEqual(status, 0, "\n".join(said[-30:]))
        self.assertEqual([item[4] for item in later.timeline if item[0] == "session"], ["mig_on"])
        self.assertEqual(cp.verify_files(host_dir, cp.load_json(host_dir / cp.FILES_FILE))["not_in_the_record"], [])

    def test_a_state_that_is_not_reached_runs_no_unit_of_it(self):
        site = self.station()
        site.can_switch = False
        status, said = call(self.root, site, "run", "--pause", "0")
        self.assertEqual(status, 1)
        self.assertEqual([item[4] for item in site.timeline if item[0] == "session"], ["mig_off"])
        self.said(said, "the state of MIG: from mig_off to mig_on, NOT reached: the host is in the state mig_off")
        self.said(said, "the units of the state mig_on are not run: the host is not in it")
        record = json.loads((self.root / cp.RESULTS_ROOT / "w1" / "hosts" / double.STATION / col.HOST_CHANGES_DIR
                             / "01-mig_on.json").read_text())
        self.assertEqual((record["reached"], record["state_after"]), (False, "mig_off"))
        # A change that did not take is taken back: no mode is left pending behind a call that nobody watches.
        self.assertEqual([item["command"] for item in record["taken_back"]],
                         ["sudo nvidia-smi mig -i 0 -dci", "sudo nvidia-smi mig -i 0 -dgi", "sudo nvidia-smi -i 0 -mig 0",
                          "nvidia-smi -L"])
        bound = self.station()
        bound.layout_bound = False
        other = Path(self.work.name) / "other"
        shutil.copytree(self.template, other)
        bound.root = other
        status, said = call(other, bound, "run", "--pause", "0")
        self.assertEqual(status, 1)
        self.said(said, "NOT reached: the host is in the state mig_off")
        self.assertEqual(bound.gpu_state, "mig_off")      # instances without the declared layout are removed again

    def test_a_station_that_is_asked_to_change_no_state_collects_the_one_it_is_in(self):
        site = self.station()
        status, said = call(self.root, site, "run", "--no-switch", "--pause", "0")
        self.assertEqual(status, 1)
        self.assertEqual([item for item in site.timeline if item[0] == "command"], [])
        self.said(said, "the state mig_on is left to a later call (--no-switch)")


class Close(Case):
    def test_behind_every_host_one_command_takes_indexes_and_writes_the_summary(self):
        self.assertEqual(call(self.root, Machine(self.root), "run", "--pause", "0")[0], 0)
        self.assertEqual(call(self.root, Machine(self.root, double.STATION, "mig_off"), "run", "--pause", "0")[0], 0)
        site = Machine(self.root)
        status, said = call(self.root, site, "close", "--from", "ryan@station:/home/ryan/checkout")
        self.assertEqual(status, 0, "\n".join(said[-30:]))
        copied = [item[1] for item in site.timeline if item[0] == "command" and item[1][0] == "rsync"]
        self.assertEqual(copied[0][1:3], ("-a", f"ryan@station:/home/ryan/checkout/results/infocom_ws/w1/hosts/{double.STATION}/"))
        self.assertTrue(copied[0][3].endswith(f"results/infocom_ws/w1/hosts/{double.STATION}/"))
        summary = json.loads((self.root / double.RECORDS / col.SUMMARY_FILE).read_text())
        self.assertTrue(summary["content"]["complete"])
        self.assertEqual(summary["content"]["cells"]["complete"], 190)
        self.assertTrue((self.root / double.RECORDS / cp.DATASET_FILE).is_file())
        self.said(said, "make accept-i16")
        # On a station the command is refused: it is of the host that holds the dataset.
        status, said = call(self.root, Machine(self.root, double.STATION, "mig_off"), "close")
        self.assertEqual(status, 2)
        self.said(said, "holds no unit of the dataset")

    def test_a_copy_that_fails_takes_nothing(self):
        self.assertEqual(call(self.root, Machine(self.root), "run", "--pause", "0")[0], 0)
        site = Machine(self.root)
        site.stream = lambda command, log, timeout, root, say, env=None: 12
        status, said = call(self.root, site, "close", "--from", "ryan@station:/x")
        self.assertEqual(status, 1)
        self.said(said, "status 12")
        self.assertFalse((self.root / double.RECORDS / col.SUMMARY_FILE).exists())


class Seam(unittest.TestCase):
    """The methods of the seam that every other case replaces, run on commands of their own."""

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)

    def test_a_command_is_streamed_line_by_line_into_its_log_and_ends_with_its_status(self):
        said, log = [], self.root / "logs" / "one.log"
        status = collect.Host().stream([sys.executable, "-c", "import sys; print('first'); print('second'); sys.exit(3)"],
                                       log, 60, self.root, said.append)
        self.assertEqual((status, said), (3, ["first", "second"]))
        text = log.read_text().splitlines()
        self.assertEqual((text[0].startswith(sys.executable), text[-2:]), (True, ["first", "second"]))
        self.assertEqual(collect.Host().stream(["no-such-command-of-this-step"], log, 60, self.root, said.append), 127)

    def test_a_command_that_runs_out_of_its_time_is_interrupted_and_is_one_failed_round(self):
        said, log = [], self.root / "two.log"
        code = ("import time\ntry:\n    print('started', flush=True)\n    time.sleep(120)\n"
                "except KeyboardInterrupt:\n    print('closed what it began', flush=True)\n")
        status = collect.Host().stream([sys.executable, "-c", code], log, 1.5, self.root, said.append)
        self.assertEqual((status, said), (124, ["started", "closed what it began"]))
        self.assertIn("stopped after 2 s: sent the signal of an interrupt", log.read_text())

    def test_the_command_of_a_session_is_that_of_the_page_and_a_relaxed_one_is_this_tool(self):
        asked = []
        host = collect.Host()
        host.python = lambda root: "python"
        host.stream = lambda command, log, timeout, root, say, env=None: asked.append(command) or 0
        host.session(self.root, "dataset", ["pusch-20", "pusch-100"], "bbea9c4d8c3cad00", None, "log", 1, print)
        host.session(self.root, "timed", None, "bbea9c4d8c3cad00", {"by": "Ryan Barker", "mode": "relax", "effort": ["a"]},
                     "log", 1, print)
        self.assertEqual(asked[0], ["python", "scripts/run_workshop.py", "run", "--entries", "held_out", "--protocol",
                                    "bbea9c4d8c3cad00", "--list", "dataset", "--unit", "pusch-20", "--unit", "pusch-100"])
        self.assertEqual(asked[1], ["python", "scripts/ws_collect.py", "session", "--protocol", "bbea9c4d8c3cad00", "--list",
                                    "timed", "--by", "Ryan Barker", "--quiet", "relax", "--effort", '["a"]'])

    def test_a_session_on_a_host_that_is_not_quiet_names_who_decided(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = double.tree(Path(scratch) / "tree")
            status, said = call(root, Machine(root), "session", "--list", "timed", "--protocol", double.seal_of(root)[:16])
            self.assertEqual(status, 2)
            self.assertTrue(any("names its list, who decided and the mode" in text for text in said))
            # With its decision it is the call of the runner, with one answer of its site changed and recorded.
            site = Machine(root)
            self.assertEqual(call(root, site, "run", "--order", "listed", "--rounds", "1", "--quiet", "leave")[0], 0)
            self.assertTrue((session_dir(root, double.SPARK, 2) / col.RELAXED_FILE).is_file())
        with self.assertRaisesRegex(col.CollectionError, "runs no timed session on a host that is not quiet"):
            col.relaxed_record("Ryan Barker", "strict", "2026-12-14T00:00:00Z", "host", "said", ["cause"], [])
        with self.assertRaisesRegex(col.CollectionError, "names who decided it"):
            col.relaxed_record(" ", "relax", "2026-12-14T00:00:00Z", "host", "said", ["cause"], [])
        self.assertIn("problem", col.relaxed_facts({"schema": col.RELAXED_SCHEMA, "by": "", "mode": "relax", "causes": []}))
        self.assertIsNone(col.relaxed_facts(None))

    def test_the_mark_of_a_call_is_held_while_its_process_runs_and_by_no_process_that_is_gone(self):
        host, mark = collect.Host(), self.root / "collect" / collect.CLAIM_FILE
        self.assertIsNone(host.claim(mark))
        self.assertIsNone(host.claim(mark))                       # the same process asks again
        mine = json.loads(mark.read_text())
        # Another process that still runs holds it: here the parent of this one, by its start time.
        import os
        parent = os.getppid()
        mark.write_text(json.dumps({"pid": parent, "started": runner.start_of(parent)}))
        self.assertEqual(host.claim(mark), parent)
        host.unclaim(mark)
        self.assertTrue(mark.is_file())                           # the mark of another process is not taken away
        # A process that is gone, or a number that another process has since been given, holds nothing.
        mark.write_text(json.dumps({"pid": parent, "started": (runner.start_of(parent) or 0) + 1}))
        self.assertIsNone(host.claim(mark))
        self.assertEqual(json.loads(mark.read_text())["pid"], mine["pid"])
        host.unclaim(mark)
        self.assertFalse(mark.exists())

    def test_a_command_that_ended_is_not_waited_for_where_something_it_started_holds_its_output(self):
        said, log = [], self.root / "three.log"
        code = ("import subprocess, sys\nprint('started', flush=True)\n"
                "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(8)'])\n")
        with unittest.mock.patch.object(collect, "PIPE_GRACE_S", 1.0):
            began = __import__("time").monotonic()
            status = collect.Host().stream([sys.executable, "-c", code], log, 120, self.root, said.append)
        self.assertEqual((status, said), (0, ["started"]))
        self.assertLess(__import__("time").monotonic() - began, 30)
        self.assertIn("its output was still held open", log.read_text())

    def test_a_terminal_that_is_gone_stops_no_call(self):
        def gone(text):
            raise OSError(5, "Input/output error")

        journal = collect.Journal(self.root / "collect", lambda: "2026-12-14T00:00:00Z", gone)
        journal.say("a line that no terminal shows")
        journal.event("leg", list="timed", status=0)
        self.assertEqual(journal.log.read_text(), "a line that no terminal shows\n")
        self.assertEqual(json.loads((self.root / "collect" / collect.EVENTS_FILE).read_text())["event"], "leg")
        self.assertNotEqual(journal.path("quiet"), journal.path("quiet"))


if __name__ == "__main__":
    unittest.main()
