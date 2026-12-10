#!/usr/bin/env python3
"""Unit gate of the driver and of the tool of implementation index I-03 (selector paired_episodes).

No case is rehearsed on doubles here: the driver has a mode --plan, and this module runs it. What
is checked beside it is what the driver and scripts/research_sets.py read and write on their own:
the two configurations, the gate file, the lines of a budget, and the rule that a trace does not
start without the recorded approval of the budget that the tree holds.

    python tests/unit/test_paired_episodes_driver.py -v
"""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.episodes import research_set as research  # noqa: E402
from ocudu_cuda_isac.episodes.research_set import ResearchError  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import research_sets  # noqa: E402

DRIVER = ROOT / "tests/integration/paired_episodes.py"
CONFIG = ROOT / "configs/integration/paired_episodes.json"
CHECK = ROOT / "configs/integration/paired_episodes_check.json"
GATE = ROOT / "experiments/infocom_ws/gates/i03.json"
NEW_FILES = ("src/ocudu_cuda_isac/episodes/research_set.py", "src/ocudu_cuda_isac/sensing/windows.py",
             "scripts/research_sets.py", "tests/integration/paired_episodes.py", "tests/unit/paired_episodes_double.py",
             "tests/unit/test_paired_episodes.py", "tests/unit/test_causal_windows.py",
             "tests/unit/test_paired_episodes_driver.py", "configs/episodes/ws_common.json",
             "docs/interfaces/RESEARCH_SETS.md")


def load_driver():
    spec = importlib.util.spec_from_file_location("paired_episodes_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tool(*arguments):
    """Run the tool in this process. Returns (status, standard output, standard error)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            status = research_sets.main([str(argument) for argument in arguments])
        except SystemExit as stop:
            status = stop.code
    return status, out.getvalue(), err.getvalue()


class Configuration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.driver = load_driver()
        cls.config = research_sets.load_config(CONFIG)
        cls.sets = research_sets.load_sets(cls.config)

    def test_the_acceptance_reads_the_sets_and_the_quick_check_traces_probes(self):
        check = research_sets.load_config(CHECK)
        self.assertEqual((self.config["mode"], check["mode"]), ("sets", "probe"))
        self.assertEqual({key: value for key, value in check.items() if key != "mode"},
                         {key: value for key, value in self.config.items() if key != "mode"})
        self.assertEqual(self.driver.CASES["probe"], ("configs", "probe", "budget", "index", "refusals"))
        self.assertEqual(self.driver.CASES["sets"], ("configs", "budget", "sets", "index", "refusals"))
        self.assertEqual(len(self.config["sets"]), 6)
        self.assertEqual(research_sets.bound_bytes(self.config), research.DEFAULT_BOUND_BYTES)
        self.assertEqual(self.config["variant"], "llvm_ad_mono_polarized")
        with tempfile.TemporaryDirectory() as temporary:
            other = Path(temporary) / "config.json"
            other.write_text(json.dumps(dict(self.config, mode="trace")), encoding="ascii")
            with self.assertRaises(ResearchError):
                research_sets.load_config(other)
            other.write_text(json.dumps({key: value for key, value in self.config.items() if key != "probe"}),
                             encoding="ascii")
            with self.assertRaises(ResearchError):
                research_sets.load_config(other)

    def test_the_probe_names_one_trajectory_of_every_group_and_meets_the_three_clutter_states(self):
        probe = self.sets[0].subset(self.config["probe"]["trajectories"], self.config["probe"]["periods"])
        plans = research.plan(probe)
        self.assertEqual({item["group"] for item in plans}, set(ws.GROUPS))
        self.assertEqual({item["condition"]["clutter"] for item in plans}, set(self.sets[0].common["clutter"]))
        self.assertEqual({item["condition"]["snr_db"] for item in plans}, {10.0, 20.0, 30.0})
        self.assertGreaterEqual(max(sum(item["condition"]["clutter"] == state for item in plans)
                                    for state in self.sets[0].common["clutter"]), 2,
                                "a tracer that traces a second episode gives the steady time of an opportunity")

    def test_the_draft_of_the_protocol_holds_a_slot_for_each_of_the_six_sets(self):
        protocol = ws.load_json(ROOT / self.config["records"] / ws.PROTOCOL_FILE)
        ws.check_protocol(protocol)
        self.assertEqual(sorted(protocol["sets"]), sorted(item.set_id for item in self.sets))
        for item in self.sets:
            slot = protocol["sets"][item.set_id]
            self.assertEqual((slot["cell_profile"], slot["built_in"]), (item.cell, "I-03"))
            named = slot["source"] if isinstance(slot["source"], list) else [slot["source"]]
            self.assertEqual(sorted(named), sorted(item.config["sources"]))

    def test_the_room_of_the_demonstration_has_one_hash(self):
        first = self.driver.demonstration_room_sha256(self.sets[0].common["scene"])
        self.assertEqual(first, self.driver.demonstration_room_sha256(self.sets[0].common["scene"]))
        self.assertEqual(first[:16], "da9d9a261d9bd745")

    def test_a_refusal_is_its_message_and_an_action_that_passes_is_none(self):
        self.assertIsNone(self.driver.refused(lambda: None))

        def fails():
            raise ResearchError("the reason")

        self.assertEqual(self.driver.refused(fails), "the reason")
        with self.assertRaises(KeyError):
            self.driver.refused(lambda: {}["absent"])


class Tool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.out = Path(cls.temporary.name)
        config = json.loads(CONFIG.read_text(encoding="ascii"))
        # The answers of the host are taken out of the cases: the sets and the approval of this tree are
        # read, and what is traced or approved on this machine is looked for in a new directory.
        config.update(sets=[str(ROOT / name) for name in config["sets"]], data_root=str(cls.out / "data"),
                      approval=str(cls.out / "approval.json"))
        cls.config_path = cls.out / "config.json"
        cls.config_path.write_text(json.dumps(config), encoding="ascii")
        status, cls.budget_text, _ = tool("--config", cls.config_path, "budget", "--output", cls.out / "set_budget.json")
        assert status == 0

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_the_budget_is_one_line_per_set_with_the_totals_and_what_each_chain_resolves(self):
        lines = self.budget_text.strip().split("\n")
        self.assertEqual([line.split()[0] for line in lines[1:8]],
                         ["ws_pusch_20", "ws_pusch_100", "ws_srs_20", "ws_srs_100", "ws_sources_20", "ws_sources_100", "total"])
        self.assertIn("bound: 300 GB and 12 h; within the bytes: True; trajectories cut to fit: 0", lines)
        self.assertIn("ws_srs_100 aerial_isac_sdk: 128 eligible validation negatives per set (episodes) resolve the target "
                      "0.03906; rule 2 needs 500 for 0.01", lines)
        self.assertIn("ws_pusch_20 cusense_like: 1152 eligible validation negatives per set (windows) resolve the target 0.01",
                      lines)
        record = json.loads((self.out / "set_budget.json").read_text(encoding="ascii"))
        self.assertEqual(lines[-1], f"plan {record['plan_sha256'][:16]}")
        self.assertTrue(self.budget_text.isascii())

    def test_a_trace_does_not_start_without_the_recorded_approval_of_this_budget(self):
        status, _, said = tool("--config", self.config_path, "trace")
        self.assertEqual(status, 2)
        self.assertIn("the budget is not approved", said)
        self.assertFalse((self.out / "data").exists())
        other = json.loads((self.out / "set_budget.json").read_text(encoding="ascii"))
        other["plan_sha256"] = "0" * 64
        (self.out / "other.json").write_text(json.dumps(other), encoding="ascii")
        status, _, said = tool("--config", self.config_path, "approve", "--budget", self.out / "other.json", "--by", "A Reviewer")
        self.assertEqual(status, 2)
        self.assertIn("write the budget of this tree first", said)
        self.assertFalse((self.out / "approval.json").exists())
        status, text, _ = tool("--config", self.config_path, "status")
        self.assertEqual(status, 0)
        self.assertEqual(text.count(": absent"), 6)
        self.assertIn("approval: none", text)
        status, text, _ = tool("--config", self.config_path, "verify")
        self.assertEqual((status, text.count("nothing to verify")), (1, 6))

    def test_an_approval_binds_the_plan_and_a_changed_plan_is_approved_again(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = json.loads(self.config_path.read_text(encoding="ascii"))
            config["approval"] = str(Path(temporary) / "sets" / "approval.json")
            path = Path(temporary) / "config.json"
            path.write_text(json.dumps(config), encoding="ascii")
            status, text, _ = tool("--config", path, "approve", "--budget", self.out / "set_budget.json", "--by", "A Reviewer",
                                   "--note", "reviewed")
            self.assertEqual(status, 0, text)
            approval = research_sets.read_approval(config)
            self.assertEqual((approval["approved_by"], approval["note"], approval["total"]["episodes"]),
                             ("A Reviewer", "reviewed", 2300))
            found = research_sets.load_sets(config)
            self.assertEqual(research_sets.approved(config, found)["plan_sha256"], approval["plan_sha256"])
            config["bound"] = {"gigabytes": 250, "hours": 12}
            with self.assertRaises(ResearchError) as caught:
                research_sets.approved(config, found)
            self.assertIn("A changed budget is reviewed and approved again", str(caught.exception))

    def test_a_path_outside_the_checkout_is_shown_as_it_is(self):
        self.assertEqual(research_sets.shown(ROOT / "data" / "episodes"), "data/episodes")
        self.assertEqual(research_sets.shown(self.out), str(self.out))


class Gate(unittest.TestCase):
    def test_the_plan_resolves_every_input_by_its_hash_and_launches_nothing(self):
        for config in (CONFIG, CHECK):
            made = subprocess.run([sys.executable, str(DRIVER), "--config", str(config), "--plan"], capture_output=True,
                                  text=True, check=False, timeout=120)
            self.assertEqual(made.returncode, 0, made.stderr)
            self.assertIn("the plan resolves", made.stdout)
            self.assertIn("nothing was launched or written", made.stdout)
            for name in ("ws_pusch_20", "ws_pusch_100", "ws_srs_20", "ws_srs_100", "ws_sources_20", "ws_sources_100"):
                self.assertIn(f"  {name}: ", made.stdout)
            self.assertIn("2300 pairs, 111808 opportunities", made.stdout)
        refused = subprocess.run([sys.executable, str(DRIVER), "--config", str(CONFIG)], capture_output=True, text=True,
                                 check=False, timeout=120)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("name a new directory with --output-dir, or ask for --plan", refused.stderr)
        again = subprocess.run([sys.executable, str(DRIVER), "--config", str(CONFIG), "--output-dir", str(ROOT / "docs")],
                               capture_output=True, text=True, check=False, timeout=120)
        self.assertEqual(again.returncode, 2)
        self.assertIn("Evidence is never overwritten", again.stderr)

    def test_the_gate_file_of_i03_names_files_of_this_tree_and_takes_no_lock(self):
        gate = json.loads(GATE.read_text(encoding="ascii"))
        self.assertEqual((gate["schema"], gate["index"], gate["selector"], gate["tickets"]),
                         ("ws-gate/v1", "I-03", "paired_episodes", ["S6.1", "S6.4"]))
        for name in gate["unit"] + [gate["driver"]["script"], gate["driver"]["config"], gate["driver"]["check_config"]]:
            self.assertTrue((ROOT / name).is_file(), name)
        self.assertEqual((gate["build"], gate["built"], gate["deployed"], gate["driver"]["holds_host"]),
                         ([], False, False, False), "the step adds no native file and launches no GPU client")
        self.assertEqual((gate["accepts"], gate["driver"]["output"]), ("BUILD ACCEPTED", "paired_episodes"))
        said = subprocess.run(["make", "-n", "-C", str(ROOT), "accept-i03", "check-i03"], capture_output=True, text=True,
                              check=False, timeout=60)
        self.assertEqual(said.returncode, 0, said.stderr)
        self.assertIn("scripts/ws_gate.sh --step i03", said.stdout)
        self.assertIn("--check", said.stdout)

    def test_the_step_adds_modules_and_edits_no_file_of_the_accepted_exporter(self):
        baseline = json.loads((ROOT / "experiments/demo/baseline.json").read_text(encoding="ascii"))
        watched = set(baseline["shared"]) | set(baseline["frozen"])
        for name in ("src/ocudu_cuda_isac/episodes/rt_channel.py", "src/ocudu_cuda_isac/episodes/episode_set.py",
                     "src/ocudu_cuda_isac/episodes/episode.py", "scripts/export_rt_episode.py"):
            self.assertIn(name, watched)
            self.assertEqual(research.file_sha256(ROOT / name), baseline["shared"][name], name)
        for name in NEW_FILES:
            self.assertTrue((ROOT / name).is_file(), name)
            self.assertNotIn(name, watched)
            text = (ROOT / name).read_bytes()
            self.assertTrue(text.isascii(), f"{name} holds a byte that is not ASCII")


if __name__ == "__main__":
    unittest.main()
