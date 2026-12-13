"""Unit gate of implementation index I-15 (selector ws_protocol): python tests/unit/test_ws_campaign_runner.py

The runner of the cell list (scripts/run_workshop.py) on a tree, a host and tools of the
double tests/unit/ws_campaign_double.py: no lock, no GPU, no clock and no process of the host
this module runs on is read, and what it writes lies in temporary directories. Standard
library only.

The vectors are those of the Unit field of the step that need the runner:

  * six cells with three repetitions give 18 attempts in the same seeded order on two hosts;
  * an interruption after the seventh attempt resumes with the remaining 11;
  * a failed attempt stays in the record, and its repetition is a 19th line;
  * a cell whose episode hash changed is refused with the entry named;
  * a cell that names a held-out entry under a protocol that is not frozen is refused;
  * a rehearsal writes no line into a record that a graded run reads;
  * 1,000 samples from 1 to 1,000 us derive 990 us times the margin, and five samples derive
    no level and say the count that is needed.
"""

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "unit"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import run_workshop as runner  # noqa: E402
import ws_campaign_double as double  # noqa: E402


def samples(lines):
    return [(line["unit"], line["repetition"]) for line in lines if line["sample"] and line["list"] == "timed"]


class Case(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = double.tree(Path(self.scratch.name) / "tree", sets=(double.SET,))
        self.site, self.said = double.Site(), []

    def context(self, site=None, quick=False):
        return double.context(self.root, site or self.site, self.said, quick)

    def run_all(self, entries="validation", site=None, **keys):
        return runner.run_session(self.context(site), entries, **keys)

    def campaign(self, site=None):
        """Freeze the tree with lists of the double, so that a run on held-out entries may start. Returns the seal."""
        lists = cp.load_json(self.root / double.RECORDS / cp.LISTS_FILE)
        protocol = json.loads((self.root / double.RECORDS / ws.PROTOCOL_FILE).read_text())
        cells = ws.load_cells(self.root / double.RECORDS / ws.CELLS_FILE)
        used = {name for unit in lists["units"] for selector in unit["covers"] for name in selector["ids"]}
        kept = []
        for cell in cells:
            if cell["id"] in used or cell["status"] == "blocked":
                kept.append(cell)
            else:
                kept.append(dict(cell, status="blocked", reason="not a cell of the lists of this unit case"))
        (self.root / double.RECORDS / ws.CELLS_FILE).write_text(cp.cells_text(kept))
        records = ws.Records(self.root / double.RECORDS)
        found = cp.check_entries("validation", protocol)
        order = cp.attempts_of(lists["units"], protocol["resampling"]["seed"], True)
        session = {"host": "unit-a", "protocol_host": "spark", "state": "full_device", "session": "r", "commit": "c",
                   "committed": True}
        by_id = {unit["id"]: unit for unit in lists["units"]}
        cells_of = cp.cells_of_units(cp.coverage(lists, records.cells))
        lines = [cp.line_of(found, session, item, by_id[item["unit"]], cells_of.get(item["unit"], []), 1, "executed", None,
                            "2026-12-14T00:00:00Z", "2026-12-14T00:00:30Z", 30.0, "d", {}, [])
                 for item in order]
        rehearsal = cp.rehearsal_record(found, session, order, lines, [], "2026-12-14T01:00:00Z")
        # The levels that the rehearsal derived are in the tree before the freeze, which binds them by hash.
        levels = cp.derived_levels(records.levels, protocol[ws.CAMPAIGN_FIELD]["derivation"], {
            "unit-a:full_device:staged_harness": {"demo_20mhz": {"radio_allowance": {"state": "derived", "us": 1.0}}}},
            "2026-12-14T01:30:00Z")
        path = self.root / double.RECORDS / cp.DERIVED_FILE
        path.write_text(json.dumps(levels, indent=2, sort_keys=True) + "\n")
        frozen, cells, record = cp.freeze(records, lists, [rehearsal], {}, {"scripts/run_workshop.py": "0" * 64},
                                          cp.file_sha256(self.root / double.RECORDS / cp.LISTS_FILE), "Unit Gate",
                                          "2026-12-14T02:00:00Z", derived={"sha256": cp.file_sha256(path), "record": levels})
        runner.write_frozen(self.root / double.RECORDS, frozen, cells, record)
        self.rehearsal = rehearsal
        return record["seal"]


class Levels(Case):
    """The derived levels at the freeze: bound by hash, asked of every host that timed a unit, and held by the campaign."""

    def test_the_freeze_binds_the_derived_levels_and_a_campaign_holds_them(self):
        seal = self.campaign()
        field = json.loads((self.root / double.RECORDS / ws.PROTOCOL_FILE).read_text())[ws.CAMPAIGN_FIELD]
        path = self.root / double.RECORDS / cp.DERIVED_FILE
        self.assertEqual(field["derived_levels"]["sha256"], cp.file_sha256(path))
        self.assertEqual(field["derived_levels"]["hosts"], ["unit-a:full_device:staged_harness"])
        ws.check_records(ws.Records(self.root / double.RECORDS))
        self.assertIsNone(ws.draft_of(json.loads((self.root / double.RECORDS / ws.PROTOCOL_FILE).read_text()))
                          [ws.CAMPAIGN_FIELD].get("derived_levels"))
        path.write_text(path.read_text().replace('"us": 1.0', '"us": 2.0'))
        with self.assertRaisesRegex(cp.CampaignError, "is not the record that the frozen protocol binds"):
            self.run_all("held_out", given=seal[:16])

    def test_a_host_that_timed_a_unit_and_derived_no_level_stops_the_freeze(self):
        self.campaign()
        levels = cp.load_json(self.root / double.RECORDS / cp.DERIVED_FILE)
        with self.assertRaisesRegex(cp.CampaignError, "is not in the tree, and 1 rehearsal"):
            cp.bound_levels([self.rehearsal], None)
        other = dict(levels, hosts={"unit-b:full_device:staged_harness": levels["hosts"]["unit-a:full_device:staged_harness"]})
        with self.assertRaisesRegex(cp.CampaignError, "holds no level of the host unit-a in the state full_device"):
            cp.bound_levels([self.rehearsal], {"sha256": "0" * 64, "record": other})
        dataset = dict(self.rehearsal, units={name: unit for name, unit in self.rehearsal["units"].items()
                                              if unit["list"] == "dataset"})
        self.assertIsNone(cp.bound_levels([dataset], None))


class Order(Case):
    def test_eighteen_attempts_in_one_order_on_two_hosts(self):
        seal = self.campaign()
        lines, order, status = self.run_all("held_out", given=seal[:16])
        self.assertEqual(status, 0)
        self.assertEqual(len(samples(lines)), 18)
        self.assertEqual(len(lines), 1 + 1 + 18)
        double.profile(self.root, "unit-b")
        other = double.Site("unit-b")
        theirs, _, _ = self.run_all("held_out", site=other, given=seal[:16])
        self.assertEqual(samples(lines), samples(theirs))
        self.assertEqual({line["host"] for line in theirs}, {"unit-b"})
        self.assertEqual(self.site.launched, other.launched)

    def test_the_dataset_runs_first_and_the_warmup_is_no_sample(self):
        seal = self.campaign()
        lines, _, _ = self.run_all("held_out", given=seal[:16])
        self.assertEqual((lines[0]["list"], lines[0]["unit"]), ("dataset", "data-0"))
        self.assertEqual((lines[1]["repetition"], lines[1]["sample"], lines[1]["graded"]), (0, False, False))
        self.assertEqual(lines[1]["unit"], lines[2]["unit"])
        self.assertTrue(all(line["graded"] for line in lines if line["sample"]))
        self.assertEqual(len(cp.graded_lines(lines, seal)), 19)

    def test_an_interruption_after_the_seventh_attempt_resumes_with_the_remaining_eleven(self):
        seal = self.campaign()
        self.site.stop_at = 1 + 1 + 7   # the unit of the dataset, the warm-up and seven timed attempts
        with self.assertRaises(double.Interrupted):
            self.run_all("held_out", given=seal[:16])
        path = self.context().host_dir("held_out") / cp.CAMPAIGN_FILE
        before = cp.read_lines(path)
        self.assertEqual(len(samples([line for line in before if line["outcome"] == "executed"])), 7)
        self.assertEqual(before[-1]["outcome"], "interrupted")
        again = double.Site()
        lines, order, status = self.run_all("held_out", site=again, given=seal[:16])
        self.assertEqual(status, 0)
        self.assertEqual(len([name for name in again.launched]), 1 + 11)   # a new warm-up, and the remaining eleven
        done = [line for line in lines if line["outcome"] == "executed"]
        self.assertEqual(len(samples(done)), 18)
        self.assertEqual(len(set(samples(done))), 18)
        self.assertEqual(samples(done), [(item["unit"], item["repetition"]) for item in order
                                         if item["sample"] and item["list"] == "timed"])
        third = double.Site()
        self.run_all("held_out", site=third, given=seal[:16])
        self.assertEqual(third.launched, [])

    def test_a_failed_attempt_stays_and_its_repetition_is_a_nineteenth_line(self):
        seal = self.campaign()
        order = cp.attempts_of(cp.session_units(self.context().lists, "spark", "full_device", "timed"),
                               self.context().protocol["resampling"]["seed"])
        failing = order[5]["unit"]
        self.site.failing = {failing}
        lines, _, status = self.run_all("held_out", given=seal[:16], which="timed", retries=0, stop=True)
        self.assertEqual(status, 1)
        self.assertEqual(lines[-1]["outcome"], "failed")
        self.assertIn("said no", lines[-1]["reason"])
        lines, _, status = self.run_all("held_out", site=double.Site(), given=seal[:16], which="timed")
        self.assertEqual(status, 0)
        timed = [line for line in lines if line["sample"]]
        self.assertEqual(len(timed), 19)
        failed = [line for line in timed if line["outcome"] == "failed"]
        self.assertEqual(len(failed), 1)
        repeated = [line for line in timed if (line["unit"], line["repetition"]) == (failed[0]["unit"], failed[0]["repetition"])]
        self.assertEqual([(line["attempt"], line["outcome"]) for line in repeated], [(1, "failed"), (2, "executed")])
        self.assertTrue((self.root / failed[0]["directory"] / "step-1.log").is_file())
        self.assertNotEqual(repeated[0]["directory"], repeated[1]["directory"])


class Again(Case):
    """A session ends whole or says what failed: the attempt run again, the words of a driver, and an adverse result."""

    def timed(self):
        return cp.attempts_of(cp.session_units(self.context().lists, "spark", "full_device", "timed"),
                              self.context().protocol["resampling"]["seed"], True)

    def test_an_attempt_that_failed_once_is_run_again_at_once_and_the_session_ends_whole(self):
        order = self.timed()
        name = order[3]["unit"]
        self.site.failing_times = {name: 1}
        lines, _, status = self.run_all(which="timed")
        self.assertEqual(status, 0)
        mine = [line for line in lines if line["unit"] == name]
        first = [line for line in mine if line["repetition"] == mine[0]["repetition"]]
        self.assertEqual([(line["attempt"], line["outcome"]) for line in first], [(1, "failed"), (2, "executed")])
        self.assertEqual(sum(line["outcome"] == "failed" for line in lines), 1)
        self.assertEqual(lines.index(first[1]), lines.index(first[0]) + 1)
        self.assertTrue(any("(again, 1 of at most 2)" in text for text in self.said))

    def test_a_unit_that_keeps_failing_is_left_after_its_attempts_and_the_session_goes_on(self):
        order = self.timed()
        name = [item["unit"] for item in order if item["sample"]][0]
        self.site.failing = {name}
        self.site.says = {name: ["PASS  S9 arm tap_off: 384 of 384 decoded",
                                 "FAIL  S9 time_slicing cell first-x4: the receiver decoded 380 of 384",
                                 "FAIL  S9 time_slicing cell first-x4: the receiver decoded 380 of 384",
                                 "Run artifacts: /somewhere/out"]}
        lines, _, status = self.run_all(which="timed")
        self.assertEqual(status, 1)
        mine = [line for line in lines if line["unit"] == name]
        by_repetition = {}
        for line in mine:
            by_repetition.setdefault(line["repetition"], []).append(line["outcome"])
        self.assertTrue(all(found == ["failed"] * 3 for found in by_repetition.values()), by_repetition)
        self.assertIn("FAIL S9 time_slicing cell first-x4: the receiver decoded 380 of 384", mine[0]["reason"])
        self.assertNotIn("Run artifacts", mine[0]["reason"])
        self.assertEqual(mine[0]["steps"][0]["failed_lines"],
                         ["FAIL S9 time_slicing cell first-x4: the receiver decoded 380 of 384"])
        others = [line for line in lines if line["unit"] != name and line["sample"]]
        self.assertTrue(others and all(line["outcome"] == "executed" for line in others))
        self.assertEqual(self.run_all(which="timed", retries=0)[2], 1)
        self.assertEqual(runner.main(["run", "--entries", "validation", "--list", "timed", "--retries", "0"], site=self.site,
                                     root=self.root, say=self.said.append), 1)
        self.assertTrue(any(text.startswith(f"run_workshop: {name}, its last attempt that was not executed") and
                            "the receiver decoded 380 of 384" in text for text in self.said))

    def test_a_step_without_a_line_fail_keeps_the_last_line_of_its_log_as_its_reason(self):
        name = [item["unit"] for item in self.timed() if item["sample"]][0]
        self.site.failing = {name}
        self.site.says = {name: ["ws_stage: demo_20mhz replay: started 2026-12-13T00:00:00Z"]}
        lines, _, _ = self.run_all(which="timed", only=[name], retries=0)
        failed = [line for line in lines if line["outcome"] == "failed"]
        self.assertTrue(failed and all("said no" in line["reason"] for line in failed))
        self.assertEqual(failed[0]["steps"][0]["failed_lines"], [])

    def adverse_lists(self, name):
        path = self.root / double.RECORDS / cp.LISTS_FILE
        lists = cp.load_json(path)
        for unit in lists["units"]:
            if unit["id"] == name:
                unit["steps"][0].update(expects="grade.json", adverse=[
                    {"problem": r"beside the receiver: \d+ of \d+ windows were submitted",
                     "what": "the share of its windows that the sensor submitted beside the receiver"}])
        cp.check_lists(lists)
        path.write_text(json.dumps(lists, indent=1) + "\n")
        return lists

    def grade(self, *details):
        results = [{"case": "arms", "check": "decoded", "passed": True, "detail": "384 of 384"}]
        results += [{"case": "time_slicing", "check": "cell first-x4", "passed": False, "detail": detail}
                    for detail in details]
        return {"judgment": "fail" if details else "pass", "results": results}

    def test_a_launch_that_missed_a_declared_bar_is_kept_as_what_it_showed(self):
        name = [item["unit"] for item in self.timed() if item["sample"]][0]
        self.adverse_lists(name)
        self.site.grades = {name: self.grade("beside the receiver: 50 of 56 windows were submitted")}
        lines, _, status = self.run_all(which="timed")
        self.assertEqual(status, 0)
        mine = [line for line in lines if line["unit"] == name]
        self.assertTrue(all(line["outcome"] == "executed" and line["attempt"] == 1 for line in mine))
        self.assertIn("50 of 56 windows were submitted", mine[0]["note"])
        self.assertIn("adverse result", mine[0]["note"])
        self.assertEqual(mine[0]["steps"][0]["status"], 1)
        self.assertEqual(mine[0]["steps"][0]["adverse"][0]["case"], "time_slicing")
        self.assertTrue(any(text.startswith("NOTE") and "50 of 56 windows were submitted" in text for text in self.said))

    def test_any_other_failed_check_fails_the_attempt_beside_an_adverse_one_or_alone(self):
        name = [item["unit"] for item in self.timed() if item["sample"]][0]
        self.adverse_lists(name)
        for details in (("alone: 50 of 56 windows were submitted",),
                        ("beside the receiver: 50 of 56 windows were submitted; the plan made a device call while a "
                         "window was open",),
                        ("beside the receiver: 50 of 56 windows were submitted", "the receiver decoded 380 of 384")):
            with self.subTest(details=details):
                site = double.Site()
                site.grades = {name: self.grade(*details)}
                lines, _, status = self.run_all(site=site, which="timed", only=[name], retries=0, uncommitted=True)
                self.assertEqual(status, 1)
                self.assertEqual(lines[-1]["outcome"], "failed")
                self.assertNotIn("note", lines[-1])

    def test_the_parts_of_a_grade_are_told_apart(self):
        declared = [{"problem": r"\d+ of \d+ complete windows were submitted", "what": "the share of the windows"}]
        adverse, failures = cp.adverse_results(self.grade("51 of 60 complete windows were submitted"), declared)
        self.assertEqual((len(adverse), failures), (1, []))
        adverse, failures = cp.adverse_results(self.grade("x51 of 60 complete windows were submitted"), declared)
        self.assertEqual((adverse, len(failures)), ([], 1))
        for nothing in ({}, {"results": []}, None, {"results": "none"}):
            self.assertEqual(cp.adverse_results(nothing, declared)[0], [])
            self.assertEqual(len(cp.adverse_results(nothing, declared)[1]), 1)
        self.assertEqual(cp.adverse_results(self.grade(), declared), ([], []))
        self.assertEqual(cp.adverse_results(self.grade("51 of 60 complete windows were submitted"), []), ([], [
            {"case": "time_slicing", "check": "cell first-x4", "detail": "51 of 60 complete windows were submitted"}]))
        lists = double.small_lists(ws.load_cells(self.root / double.RECORDS / ws.CELLS_FILE))
        lists["units"][0]["steps"][0]["adverse"] = [{"problem": "(", "what": "a pattern that does not compile"}]
        with self.assertRaisesRegex(cp.CampaignError, "names its problem as a pattern"):
            cp.check_lists(lists)
        lists["units"][0]["steps"][0]["adverse"] = []
        with self.assertRaisesRegex(cp.CampaignError, "declares one or more"):
            cp.check_lists(lists)

    def test_the_words_of_a_failed_step_are_its_lines_that_say_so(self):
        text = "\n".join(["python driver.py --output-dir out", "PASS  I-05 arms: decoded", "NOTE  I-05 something",
                          "FAIL  I-05 time_slicing cell first-x4: beside the receiver: 50 of 56 windows were submitted",
                          "ws_stage: the kept job of I-06 is not on this host (results/runs/x)",
                          "ValueError: could not convert", "Run artifacts: /a/b"])
        said, more = cp.failed_lines(text)
        self.assertEqual(said, ["FAIL I-05 time_slicing cell first-x4: beside the receiver: 50 of 56 windows were submitted"])
        self.assertEqual(more, 0)
        self.assertEqual(cp.failed_lines("FAILED to open\nFAIL: numbers do not agree")[0], ["FAIL: numbers do not agree"])
        many, more = cp.failed_lines("\n".join(f"FAIL  check {index}" for index in range(9)))
        self.assertEqual((len(many), more), (cp.FAILED_LINES, 3))
        self.assertEqual(cp.failed_lines("nothing of that kind\nRun artifacts: /a/b"), ([], 0))


class Long(Case):
    """What keeps a session of hours going: a fault of the runner is one attempt, and the space is asked before the start."""

    def test_a_fault_of_the_runner_is_a_failed_attempt_with_its_trace_and_the_session_goes_on(self):
        order = cp.attempts_of(cp.session_units(self.context().lists, "spark", "full_device", "timed"),
                               self.context().protocol["resampling"]["seed"], True)
        name = [item["unit"] for item in order if item["sample"]][0]
        self.site.raising = {name: OSError(28, "No space left on device")}
        lines, _, status = self.run_all(which="timed", retries=0)
        self.assertEqual(status, 1)
        mine = [line for line in lines if line["unit"] == name]
        self.assertTrue(mine and all(line["outcome"] == "failed" for line in mine))
        self.assertIn("a fault of the runner itself, OSError", mine[0]["reason"])
        self.assertIn("No space left on device", mine[0]["reason"])
        trace = self.root / mine[0]["directory"] / runner.FAULT_FILE
        self.assertIn("OSError", trace.read_text())
        others = [line for line in lines if line["unit"] != name and line["sample"]]
        self.assertTrue(others and all(line["outcome"] == "executed" for line in others))
        # The next start numbers its attempt behind the failed one, and a host that is well again runs it.
        lines, _, status = self.run_all(site=double.Site(), which="timed")
        self.assertEqual(status, 0)
        self.assertEqual([line["attempt"] for line in lines if line["unit"] == name][-1], 2)

    def test_an_interrupt_is_no_fault_and_ends_the_session(self):
        name = self.context().lists["units"][0]["id"]
        self.site.raising = {name: KeyboardInterrupt()}
        with self.assertRaises(KeyboardInterrupt):
            self.run_all()
        lines = cp.read_lines(self.context().host_dir("validation") / cp.CAMPAIGN_FILE)
        self.assertEqual([line["outcome"] for line in lines], ["interrupted"])

    def kept_lists(self):
        path = self.root / double.RECORDS / cp.LISTS_FILE
        lists = cp.load_json(path)
        lists["kept"] = {"k": {"index": "I-06", "directory": "results/runs/kept-k", "record": "job.json", "host": "spark"}}
        unit = lists["units"][0]
        unit["steps"][0]["cell"] = "demo_20mhz"
        unit["inputs"] = dict(unit["inputs"], kept=["k"])
        cp.check_lists(lists)
        path.write_text(json.dumps(lists, indent=1) + "\n")
        (self.root / "results/runs/kept-k/demo_20mhz").mkdir(parents=True)
        (self.root / "results/runs/kept-k/job.json").write_text("{}\n")
        return unit["id"]

    def test_a_session_does_not_start_where_the_space_is_short_of_what_its_units_wrote_before(self):
        name = self.kept_lists()
        self.site.kept_bytes, self.site.space = 40 * 10 ** 9, 30 * 10 ** 9
        with self.assertRaisesRegex(cp.CampaignError, "30 GB are free .* about 40 GB.*run out of space"):
            self.run_all()
        self.assertEqual(self.site.launched, [])
        # The timed list writes little, and is asked for the floor alone.
        self.assertEqual(self.run_all(which="timed")[2], 0)
        self.site.space = 50 * 10 ** 9
        self.assertEqual(self.run_all()[2], 0)
        self.assertTrue(any("50 GB are free" in text and "about 40 GB" in text for text in self.said))
        # A unit that has its job directory has written: it is asked for no space again.
        found = runner.space_of(self.context(), None, "validation")
        self.assertEqual((found["units"], found["estimate_bytes"], found["factor"]), ({}, 0, 1.0))
        self.assertTrue(runner.job_dir(self.context().host_dir("validation"), name).is_dir())

    def test_no_session_starts_below_the_floor_and_the_campaign_is_taken_to_write_more(self):
        self.site.space = 10 ** 9
        with self.assertRaisesRegex(cp.CampaignError, "1 GB are free"):
            self.run_all(which="timed")
        self.site.space = None     # a file system that cannot be read is no reason
        self.assertEqual(self.run_all(which="timed")[2], 0)
        self.assertEqual(runner.SPACE_FACTOR, {"rehearsal": 1.0, "campaign": 1.5})


class Stop(unittest.TestCase):
    """A command that runs out of its time: asked first, so that it restores what it changed, then killed with its own."""

    def site(self, grace):
        site = runner.Site()
        site.grace_s = grace
        return site

    def run_script(self, text, timeout, grace):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        (root / "tool.py").write_text(text)
        status, last = self.site(grace).run([sys.executable, root / "tool.py", root], root / "step.log", timeout, root,
                                            env=dict(os.environ))
        return root, status, last

    def test_a_driver_that_is_stopped_restores_what_it_changed_and_its_launches_are_gone(self):
        root, status, last = self.run_script(
            "import subprocess, sys, time\n"
            "from pathlib import Path\n"
            "root = Path(sys.argv[1])\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
            "(root / 'child.pid').write_text(str(child.pid))\n"
            "try:\n"
            "    time.sleep(600)\n"
            "finally:\n"
            "    (root / 'restored.txt').write_text('the default state')\n", timeout=2, grace=20)
        self.assertEqual(status, 124)
        self.assertIn("stopped after 2 s: it ended within 20 s of the interrupt it was sent", last)
        self.assertEqual((root / "restored.txt").read_text(), "the default state")
        self.assertFalse(self.alive(int((root / "child.pid").read_text())))

    def test_a_command_that_does_not_answer_is_killed_with_what_it_started(self):
        root, status, last = self.run_script(
            "import signal, subprocess, sys, time\n"
            "from pathlib import Path\n"
            "root = Path(sys.argv[1])\n"
            "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
            "code = 'import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(600)'\n"
            "child = subprocess.Popen([sys.executable, '-c', code])\n"
            "(root / 'child.pid').write_text(str(child.pid))\n"
            "time.sleep(600)\n", timeout=2, grace=1)
        self.assertEqual(status, 124)
        self.assertIn("it did not end within 1 s", last)
        self.assertIn("2 process(es) of it were killed", last)
        self.assertFalse(self.alive(int((root / "child.pid").read_text())))

    def test_a_command_that_the_interrupt_of_its_session_reached_is_given_its_time_first(self):
        import subprocess
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        done = Path(scratch.name) / "restored.txt"
        # What a driver does behind an interrupt from the terminal: it restores, which takes a moment, and ends.
        code = f"import time; time.sleep(1.5); open({str(done)!r}, 'w').write('the default state')"
        process = subprocess.Popen([sys.executable, "-c", code])
        said = runner.stop_tree(process, grace=20, asked=True)
        self.assertIn("it ended within 20 s", said)
        self.assertIn("nothing of it was left to kill", said)
        self.assertEqual((process.returncode, done.read_text()), (0, "the default state"))

    def test_a_command_that_ends_in_its_time_is_left_as_it_was(self):
        root, status, last = self.run_script("print('PASS  all of it')\nprint('Run artifacts: here')\n", timeout=60, grace=5)
        self.assertEqual((status, last), (0, "Run artifacts: here"))
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        status, last = self.site(1).run(["no-such-tool-of-the-unit-gate"], Path(scratch.name) / "step.log", 5, scratch.name,
                                        env=dict(os.environ))
        self.assertEqual(status, 127)
        self.assertIn("FileNotFoundError", last)

    @staticmethod
    def alive(pid):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                state = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0]
            except OSError:
                return False
            if state == "Z":
                return False
            time.sleep(0.1)
        return True


class Refusals(Case):
    def test_a_changed_episode_refuses_the_unit_with_the_entry_named(self):
        entry = self.root / "data" / "episodes" / double.SET / "episodes" / "ep-002" / "manifest.json"
        entry.write_text(entry.read_text() + " ")
        lines, _, status = self.run_all()
        self.assertEqual(status, 1)
        refused = [line for line in lines if line["unit"] == "data-0"]
        self.assertEqual([line["outcome"] for line in refused], ["refused"])
        self.assertIn("the entry ep-002 of the set ws_pusch_20", refused[0]["reason"])
        self.assertNotIn("data-0", self.site.launched)

    def test_an_input_that_changed_since_the_executed_attempt_is_refused(self):
        lines = cp.read_lines(self.context().host_dir("validation") / cp.CAMPAIGN_FILE)
        self.assertEqual(lines, [])
        unit = cp.session_units(self.context().lists, "spark", "full_device", "dataset")[0]
        ctx = self.context()
        found = cp.check_entries("validation", ctx.protocol)
        session = {"host": "unit-a", "protocol_host": "spark", "state": "full_device", "session": "s", "commit": "c",
                   "committed": True}
        item = {"unit": unit["id"], "list": "dataset", "repetition": 1, "order": 1, "sample": True}
        before = cp.line_of(found, session, item, unit, [], 1, "executed", None, "2026-12-14T00:00:00Z",
                            "2026-12-14T00:00:01Z", 1.0, "d", {f"set:{double.SET}": "0" * 64}, [])
        path = ctx.host_dir("validation") / cp.CAMPAIGN_FILE
        made = runner.run_unit(ctx, found, session, dict(item, repetition=2), unit, [before], "validation", None, False, path)
        self.assertEqual(made["outcome"], "refused")
        self.assertIn(f"the input set:{double.SET} has another hash", made["reason"])

    def test_held_out_entries_under_a_draft_are_refused_before_anything_is_written(self):
        with self.assertRaisesRegex(cp.CampaignError, "the protocol is not frozen"):
            self.run_all("held_out", given="0" * 16)
        self.assertEqual(self.site.launched, [])
        self.assertFalse((self.root / "results").exists())

    def test_held_out_entries_name_the_seal_of_the_tree(self):
        seal = self.campaign()
        with self.assertRaisesRegex(cp.CampaignError, "names the frozen protocol by its seal"):
            self.run_all("held_out")
        with self.assertRaisesRegex(cp.CampaignError, "names the frozen protocol by its seal"):
            self.run_all("held_out", given="0" * 16)
        with self.assertRaisesRegex(cp.CampaignError, "names the frozen protocol by its seal"):
            self.run_all("held_out", given=seal[:8])
        self.assertEqual(self.site.launched, [])

    def test_changed_lists_or_a_changed_cell_list_stop_a_run_under_the_frozen_protocol(self):
        seal = self.campaign()
        path = self.root / double.RECORDS / cp.LISTS_FILE
        path.write_text(path.read_text().replace('"timeout_s": 60', '"timeout_s": 61', 1))
        with self.assertRaisesRegex(cp.CampaignError, "a changed unit is a new version"):
            self.run_all("held_out", given=seal[:16])
        cells = self.root / double.RECORDS / ws.CELLS_FILE
        cells.write_text(cells.read_text().replace("not a cell of the lists", "no cell of the lists", 1))
        with self.assertRaisesRegex(cp.CampaignError, "the cell list has the hash"):
            self.run_all("held_out", given=seal[:16])

    def test_a_rehearsal_is_refused_once_the_protocol_is_frozen(self):
        self.campaign()
        with self.assertRaisesRegex(cp.CampaignError, "a rehearsal is run before the freeze"):
            self.run_all("validation")

    def test_a_host_that_is_not_free_starts_no_unit(self):
        self.site.free = False
        with self.assertRaisesRegex(cp.CampaignError, "the host is not free"):
            self.run_all()
        self.assertEqual(self.site.launched, [])
        session = json.loads((self.context().host_dir("validation") / "sessions" / "1" / "session.json").read_text())
        self.assertTrue(session["refused"])

    def test_a_receipt_that_does_not_verify_starts_no_unit(self):
        self.site.bad_checks = {"receipt"}
        with self.assertRaisesRegex(cp.CampaignError, "the check receipt failed"):
            self.run_all()
        self.assertEqual(self.site.launched, [])

    def test_engines_of_another_device_start_no_unit(self):
        double.profile(self.root, "unit-a", gpu="NVIDIA GB300")
        with self.assertRaisesRegex(cp.CampaignError, "built on another device than NVIDIA GB300"):
            self.run_all()
        self.assertEqual(self.site.launched, [])

    def test_a_host_that_is_not_quiet_is_said_in_a_rehearsal_and_stops_a_timed_session_of_the_campaign(self):
        self.site.quiet = False
        _, _, status = self.run_all()
        self.assertEqual(status, 0)
        self.assertTrue(any("this is no quiet host" in text for text in self.said))
        seal = self.campaign()
        other = double.Site()
        other.quiet = False
        with self.assertRaisesRegex(cp.CampaignError, "runs on a quiet host"):
            self.run_all("held_out", site=other, given=seal[:16])
        self.assertEqual(other.launched, [])

    def test_a_tree_with_changes_is_refused_unless_a_rehearsal_asks_for_it(self):
        self.site.dirty = [" M scripts/run_workshop.py"]
        with self.assertRaisesRegex(cp.CampaignError, "starts on a committed tree"):
            self.run_all()
        lines, _, status = self.run_all(uncommitted=True)
        self.assertEqual(status, 0)
        self.assertTrue(all(line["committed"] is False for line in lines))

    def test_a_host_without_a_profile_is_refused(self):
        with self.assertRaisesRegex(cp.CampaignError, "has no profile"):
            self.context(double.Site("unknown-host"))


class Rehearsal(Case):
    def test_a_rehearsal_runs_every_unit_once_and_writes_no_graded_line(self):
        lines, order, status = self.run_all()
        self.assertEqual(status, 0)
        self.assertEqual(len(order), 1 + 1 + 6)
        self.assertEqual(len(samples(lines)), 6)
        self.assertFalse(any(line["graded"] for line in lines))
        self.assertEqual({line["stage"] for line in lines}, {"rehearsal"})
        path = self.context().host_dir("validation") / cp.CAMPAIGN_FILE
        self.assertIn("results/infocom_ws/rehearsal/hosts/unit-a", path.as_posix())
        self.assertFalse((self.root / "results" / "infocom_ws" / "w1").exists())
        self.assertFalse((self.root / "results" / "runs").exists())
        self.assertEqual(cp.graded_lines(lines, lines[0]["protocol"]["sha256"]), [])

    def test_a_rehearsal_goes_on_behind_a_unit_that_fails_and_says_what_remains(self):
        self.site.failing = {"timed-2"}
        lines, order, status = self.run_all()
        self.assertEqual(status, 1)
        self.assertEqual(len([line for line in lines if line["outcome"] == "executed" and line["sample"]]), 1 + 5)
        self.assertEqual([item["unit"] for item in cp.remaining(order, lines)], ["timed-2"])

    def test_the_host_is_held_while_a_unit_launches_and_released_behind_it(self):
        self.run_all(which="dataset")
        self.assertEqual(self.site.held[:2], ["i-15-preflight", "released"])
        self.assertIn("data-0", self.site.held[2])
        self.assertEqual(self.site.held[3], "released")

    def test_evidence_is_never_overwritten(self):
        lines, _, _ = self.run_all()
        with self.assertRaisesRegex(cp.CampaignError, "Evidence is never overwritten"):
            runner.write_new(self.root / lines[0]["directory"] / runner.UNIT_FILE, {})
        attempts = sorted(path.parent.name for path in (self.context().host_dir("validation") / "units").glob(
            "*/attempts/*/" + runner.BEGAN_FILE))
        self.assertEqual(len(attempts), len(lines))

    def test_a_quick_run_is_kept_apart_and_is_no_rehearsal(self):
        quick = self.context(quick=True)
        lines, _, status = runner.run_session(quick, "validation")
        self.assertEqual(status, 0)
        self.assertIn("results/infocom_ws/quick/hosts/unit-a", quick.host_dir("validation").as_posix())
        self.assertEqual(cp.read_lines(self.context().host_dir("validation") / cp.CAMPAIGN_FILE), [])
        with self.assertRaisesRegex(cp.CampaignError, "a quick run reads the open groups alone"):
            runner.run_session(quick, "held_out", given="0" * 16)
        self.assertEqual(runner.main(["record", "--quick"], site=self.site, root=self.root, say=self.said.append), 2)

    def test_no_record_is_written_while_units_of_the_rehearsal_remain_unless_it_is_asked_for(self):
        path = self.root / double.RECORDS / cp.REHEARSAL_DIR / "unit-a-full_device.json"
        quick = self.context(quick=True)
        self.assertEqual(runner.run_session(quick, "validation")[2], 0)
        # A quick run is no rehearsal: a record behind it holds no executed unit, and it is not written.
        self.assertEqual(runner.main(["record"], site=self.site, root=self.root, say=self.said.append), 1)
        self.assertFalse(path.exists())
        self.assertTrue(any("nothing was written" in text and "a quick run is none" in text for text in self.said))
        self.site.failing = {"timed-4"}
        self.run_all()
        self.assertEqual(runner.main(["record"], site=self.site, root=self.root, say=self.said.append), 1)
        self.assertFalse(path.exists())
        self.assertEqual(runner.main(["record", "--partial"], site=self.site, root=self.root, say=self.said.append), 1)
        self.assertFalse(json.loads(path.read_text())["whole"])

    def test_the_record_of_a_rehearsal_says_what_every_unit_did(self):
        self.site.failing = {"timed-4"}
        self.run_all()
        status = runner.main(["record", "--partial"], site=self.site, root=self.root, say=self.said.append)
        self.assertEqual(status, 1)
        record = json.loads((self.root / double.RECORDS / cp.REHEARSAL_DIR / "unit-a-full_device.json").read_text())
        self.assertEqual((record["schema"], record["whole"], record["graded"]), ("ws-rehearsal/v1", False, False))
        self.assertFalse(record["units"]["timed-4"]["executed"])
        self.assertIn("said no", record["units"]["timed-4"]["reason"])
        self.assertTrue(record["units"]["data-0"]["executed"])
        self.assertEqual(sorted(cp.rehearsed_units([record])), ["data-0"] + [f"timed-{index}" for index in (0, 1, 2, 3, 5)])
        self.run_all(site=double.Site())
        self.assertEqual(runner.main(["record"], site=self.site, root=self.root, say=self.said.append), 0)

    def test_a_unit_of_the_dataset_is_run_once_more_in_a_rehearsal_where_it_is_asked_for_by_name(self):
        lines, _, status = self.run_all(which="dataset")
        self.assertEqual((status, [(line["unit"], line["attempt"]) for line in lines]), (0, [("data-0", 1)]))
        self.assertEqual(len(self.run_all(which="dataset")[0]), 1)       # an executed unit is not run again by itself
        lines, order, status = self.run_all(which="dataset", again=["data-0"])
        self.assertEqual((status, cp.remaining(order, lines)), (0, []))
        self.assertEqual([(line["unit"], line["attempt"], line["outcome"]) for line in lines],
                         [("data-0", 1, "executed"), ("data-0", 2, "executed")])
        self.assertNotEqual(lines[0]["directory"], lines[1]["directory"])
        self.assertTrue(any("data-0 r1: the record holds it as executed" in text and "--again" in text
                            for text in self.said))
        # The record of the rehearsal reads the last executed attempt of the unit.
        found = cp.check_entries("validation", self.context().protocol)
        session = {"host": lines[1]["host"], "state": lines[1]["state"], "protocol_host": lines[1]["protocol_host"]}
        record = cp.rehearsal_record(found, session, order, lines, [], "2026-12-14T01:00:00Z")
        self.assertEqual((record["units"]["data-0"]["executed"], record["units"]["data-0"]["attempts"]), (True, 2))
        # A unit that the record does not hold as executed is run as it would be, and is no further attempt.
        lines, _, _ = self.run_all(again=["data-0"], site=double.Site())
        self.assertEqual(len([line for line in lines if line["unit"] == "data-0"]), 3)

    def test_a_timed_unit_an_unknown_unit_and_a_unit_of_the_collection_are_not_run_once_more(self):
        with self.assertRaisesRegex(cp.CampaignError, "--again names a built unit of the dataset .* 'timed-0' is none"):
            self.run_all(again=["timed-0"])
        with self.assertRaisesRegex(cp.CampaignError, "'no-unit' is none"):
            self.run_all(again=["no-unit"])
        self.assertEqual(cp.read_lines(self.context().host_dir("validation") / cp.CAMPAIGN_FILE), [])
        seal = self.campaign()
        with self.assertRaisesRegex(cp.CampaignError, "a unit of the collection is collected once"):
            runner.run_session(self.context(), "held_out", given=seal, again=["data-0"])

    def test_plan_and_status_launch_nothing(self):
        self.assertEqual(runner.main(["plan"], site=self.site, root=self.root, say=self.said.append), 0)
        self.assertEqual(runner.main(["status"], site=self.site, root=self.root, say=self.said.append), 0)
        self.assertEqual(self.site.launched, [])
        self.assertFalse((self.root / "results").exists())
        self.assertTrue(any("nothing was launched or written" in text for text in self.said))

    def test_a_run_names_its_entries(self):
        self.assertEqual(runner.main(["run"], site=self.site, root=self.root, say=self.said.append), 2)
        self.assertEqual(self.site.launched, [])


class Derive(Case):
    READER = {"level": "radio_allowance", "receiver": "staged_harness", "units": ["timed-0", "timed-1"],
              "glob": "**/radio/radio.jsonl", "value": "timing.service_us", "where": {"backend": "cuda"},
              "scale_to_us": 1.0, "boundary": "the service time of the double"}

    def with_reader(self):
        path = self.root / double.RECORDS / cp.LISTS_FILE
        lists = json.loads(path.read_text())
        lists["levels"] = [self.READER]
        path.write_text(json.dumps(lists, indent=1) + "\n")

    def test_a_thousand_samples_derive_990_us_times_the_margin_and_five_derive_nothing(self):
        self.with_reader()
        self.site.samples = {
            "timed-0": {"demo/radio/radio.jsonl": [{"backend": "cuda", "timing": {"service_us": float(value)}}
                                                   for value in range(1, 1001)]},
            "timed-1": {"run-100-a/radio/radio.jsonl": [{"backend": "cuda", "timing": {"service_us": float(value)}}
                                                         for value in range(1, 6)]}}
        self.run_all()
        self.assertEqual(runner.main(["derive", "--write"], site=self.site, root=self.root, say=self.said.append), 0)
        record = json.loads((self.root / double.RECORDS / cp.DERIVED_FILE).read_text())
        cp.check_derived(record)
        found = record["hosts"]["unit-a:full_device:staged_harness"]
        level = found["demo_20mhz"]["radio_allowance"]
        self.assertEqual((level["state"], level["quantile_us"], level["us"], level["samples"]),
                         ("derived", 990.0, 1237.5, 1000))
        refused = found["ota_100mhz"]["radio_allowance"]
        self.assertEqual(refused["state"], "not derived")
        self.assertIn("5 samples are refused for the quantile 0.99: it needs 100", refused["reason"])
        self.assertEqual(record["status"], "derived")
        declared = json.loads((self.root / double.RECORDS / ws.LEVELS_FILE).read_text())
        self.assertEqual(declared, json.loads((ROOT / double.RECORDS / ws.LEVELS_FILE).read_text()))

    def test_a_rule_written_after_the_rehearsal_began_derives_nothing(self):
        self.with_reader()
        self.site.samples = {"timed-0": {"demo/radio/radio.jsonl": [{"backend": "cuda", "timing": {"service_us": 1.0}}] * 200}}
        self.run_all()
        path = self.root / double.RECORDS / ws.PROTOCOL_FILE
        protocol = json.loads(path.read_text())
        protocol["campaign"]["derivation"]["written_utc"] = "2026-12-31T00:00:00Z"
        path.write_text(json.dumps(protocol, indent=2) + "\n")
        self.assertEqual(runner.main(["derive"], site=self.site, root=self.root, say=self.said.append), 2)
        self.assertFalse((self.root / double.RECORDS / cp.DERIVED_FILE).exists())


class RunName(Case):
    """An accepted driver names its run by the directory above its output: the runner gives each attempt a name."""

    def named(self):
        path = self.root / double.RECORDS / cp.LISTS_FILE
        lists = json.loads(path.read_text())
        for unit in lists["units"]:
            if unit["list"] == "timed":
                unit["steps"][0].update(command=["unit-tool", unit["id"], "{out}/{run}"], expects="{run}/done.json")
        path.write_text(json.dumps(lists, indent=1) + "\n")

    def test_every_attempt_of_a_timed_unit_has_a_run_name_of_its_own(self):
        self.named()
        lines, _, status = self.run_all()
        self.assertEqual(status, 0)
        runs = {}
        for line in lines:
            if line["list"] != "timed":
                continue
            began = json.loads((self.root / line["directory"] / runner.BEGAN_FILE).read_text())
            runs[(line["unit"], line["repetition"], line["attempt"])] = began["run"]
            self.assertTrue((self.root / line["directory"] / "out" / began["run"] / "done.json").is_file())
        self.assertEqual(len(set(runs.values())), len(runs))
        self.assertEqual(runs[("timed-0", 1, 1)], "i15-r-timed-0-r1a1")
        for name in runs.values():
            self.assertRegex(name, r"^i15-r-[a-z0-9-]+-r[0-9]+a[0-9]+$")
            self.assertNotEqual(name, "out")

    def test_the_name_says_the_stage_and_holds_letters_digits_and_hyphens(self):
        ctx = self.context()
        self.assertEqual(runner.run_name(ctx, "validation", "station-mig_off", 2, 3), "i15-r-station-mig-off-r2a3")
        self.assertEqual(runner.run_name(ctx, "held_out", "spark-gnb", 1, 1), "i15-w1-spark-gnb-r1a1")
        self.assertEqual(runner.run_name(self.context(quick=True), "validation", "spark-staged-20", 0, 1),
                         "i15-q-spark-staged-20-r0a1")

    def test_a_driver_that_leaves_no_grade_under_its_run_name_fails_the_attempt(self):
        self.named()
        path = self.root / double.RECORDS / cp.LISTS_FILE
        lists = json.loads(path.read_text())
        lists["units"][-1]["steps"][0]["expects"] = "{run}/grade.json"
        path.write_text(json.dumps(lists, indent=1) + "\n")
        lines, _, status = self.run_all()
        self.assertEqual(status, 1)
        failed = [line for line in lines if line["outcome"] == "failed"]
        self.assertTrue(failed)
        self.assertRegex(failed[0]["reason"], r"left no i15-r-timed-5-r[01]a1/grade.json")


class Station(unittest.TestCase):
    """A host with two states: a session runs the units of the state it is in, and a level is derived for one state."""

    READERS = [{"level": "radio_allowance", "receiver": "staged_harness", "units": ["timed-0", "timed-1"],
                "glob": "**/radio/radio.jsonl", "value": "timing.service_us", "scale_to_us": 1.0, "boundary": "b"},
               {"level": "sensing_deadline", "receiver": "staged_harness", "units": ["timed-0", "timed-1"],
                "glob": "**/submissions.jsonl", "value": "marks.t_decision_ns", "minus": "marks.t_ready_ns",
                "where": {"repeat": 0, "status": "ok"}, "scale_to_us": 0.001, "boundary": "b"}]

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        cells = ws.load_cells(ROOT / double.RECORDS / ws.CELLS_FILE)
        lists = double.small_lists(cells, dataset=0, timed=2, repetitions=1)
        for unit, state in zip(lists["units"], ("mig_off", "mig_on")):
            unit.update(host="station", states=[state], lock="self")
        lists["levels"] = self.READERS
        cp.check_lists(lists)
        self.root = double.tree(Path(self.scratch.name) / "tree", lists=lists, host="unit-s", protocol_host="station",
                                gpu="NVIDIA GB300")
        self.said = []

    def session(self, state, samples):
        site = double.Site("unit-s", state)
        site.samples = samples
        lines, _, status = runner.run_session(double.context(self.root, site, self.said), "validation")
        self.assertEqual(status, 0)
        return site, lines

    @staticmethod
    def radio(low, high):
        return [{"timing": {"service_us": float(value)}} for value in range(low, high + 1)]

    @staticmethod
    def sensor(us, count=200):
        lines = [{"repeat": 0, "status": "ok", "marks": {"t_ready_ns": 1000, "t_decision_ns": 1000 + 1000 * us}}] * count
        return lines + [{"repeat": 1, "status": "ok", "marks": {"t_ready_ns": 0, "t_decision_ns": 10 ** 9}},
                        {"repeat": 0, "status": "stale", "marks": {"t_ready_ns": 0, "t_decision_ns": 10 ** 9}}]

    def test_a_session_runs_the_unit_of_the_state_the_host_is_in(self):
        site, lines = self.session("mig_off", {})
        self.assertEqual({line["unit"] for line in lines}, {"timed-0"})
        self.assertEqual({line["state"] for line in lines}, {"mig_off"})
        self.assertEqual(site.held, ["i-15-preflight", "released"])   # the tool of the unit holds the host itself
        site, lines = self.session("mig_on", {})
        self.assertEqual({line["unit"] for line in lines if line["state"] == "mig_on"}, {"timed-1"})

    def test_a_level_is_derived_from_the_runs_of_one_state_and_never_from_both(self):
        self.session("mig_off", {"timed-0": {"run/radio/radio.jsonl": self.radio(1, 1000),
                                             "run/sensor/submissions.jsonl": self.sensor(40)}})
        site, _ = self.session("mig_on", {"timed-1": {"run/radio/radio.jsonl": self.radio(2001, 3000),
                                                      "run/sensor/submissions.jsonl": self.sensor(70)}})
        main = lambda *words: runner.main(list(words), site=site, root=self.root, say=self.said.append)  # noqa: E731
        self.assertEqual(main("derive", "--write"), 0)                        # the state the host is in: mig_on
        self.assertEqual(main("derive", "--write", "--state", "mig_off"), 0)  # the other one, from its kept records
        hosts = json.loads((self.root / double.RECORDS / cp.DERIVED_FILE).read_text())["hosts"]
        on, off = hosts["unit-s:mig_on:staged_harness"]["demo_20mhz"], hosts["unit-s:mig_off:staged_harness"]["demo_20mhz"]
        self.assertEqual((off["radio_allowance"]["quantile_us"], off["radio_allowance"]["samples"]), (990.0, 1000))
        self.assertEqual((on["radio_allowance"]["quantile_us"], on["radio_allowance"]["samples"]), (2990.0, 1000))
        self.assertEqual((off["sensing_deadline"]["quantile_us"], off["sensing_deadline"]["samples"]), (40.0, 200))
        self.assertEqual((on["sensing_deadline"]["quantile_us"], on["sensing_deadline"]["lines_left_out"]), (70.0, 2))
        self.assertEqual(main("derive", "--state", "full_device"), 2)

    def test_a_reader_that_finds_no_sample_is_said(self):
        site, _ = self.session("mig_off", {"timed-0": {"run/radio/radio.jsonl": self.radio(1, 1000),
                                                       "run/sensor/submissions.jsonl": [{"repeat": 0, "status": "ok"}]}})
        self.assertEqual(runner.main(["derive"], site=site, root=self.root, say=self.said.append), 0)
        notes = [text for text in self.said if "derive: no sample for" in text]
        self.assertEqual(len(notes), 1)
        self.assertIn("sensing_deadline of staged_harness: 1 file(s) match **/submissions.jsonl", notes[0])
        self.assertIn("none holds a line with marks.t_decision_ns", notes[0])


class Parity(Case):
    def test_the_record_of_a_rehearsal_holds_the_parity_of_every_decide_step(self):
        self.run_all()
        summary = {"cell": "demo_20mhz", "adapter": "cnn", "artifacts": [], "parity": {"rows": [
            {"id": "ws-20-cnn-o0-s1", "arm": "o2", "joined": 64, "held_by_one_side": 0, "largest_difference": 0.0},
            {"id": "ws-20-cnn-o0-s1", "arm": "o3", "joined": 64, "held_by_one_side": 0, "largest_difference": 0.0026}]}}
        path = self.context().host_dir("validation") / "units" / "data-0" / "job" / "demo_20mhz" / "decide" / "cnn"
        path.mkdir(parents=True)
        (path / "summary.json").write_text(json.dumps(summary))
        self.assertEqual(runner.main(["record"], site=self.site, root=self.root, say=self.said.append), 0)
        record = json.loads((self.root / double.RECORDS / cp.REHEARSAL_DIR / "unit-a-full_device.json").read_text())
        self.assertEqual(len(record["parity"]), 1)
        entry = record["parity"][0]
        self.assertEqual((entry["unit"], entry["adapter"], entry["joined"], entry["by_arm"]),
                         ("data-0", "cnn", 128, {"o2": 0.0, "o3": 0.0026}))
        said = [text for text in self.said if text.startswith("  parity")]
        self.assertEqual(len(said), 1)
        self.assertIn("by arm: o2 0, o3 0.0026", said[0])
        self.assertIn("BEYOND WHAT THE LISTS ALLOW", said[0])


class Copy(Case):
    def test_the_files_of_a_host_are_recorded_copied_and_verified_and_the_records_merge(self):
        seal = self.campaign()
        self.run_all("held_out", given=seal[:16])
        self.assertEqual(runner.main(["files"], site=self.site, root=self.root, say=self.said.append), 0)
        self.assertTrue(any("rsync -a" in text for text in self.said))
        self.assertEqual(runner.main(["take", "--host", "unit-a"], site=self.site, root=self.root, say=self.said.append), 0)
        merged = cp.read_lines(self.root / "results" / "infocom_ws" / "w1" / cp.CAMPAIGN_FILE)
        self.assertEqual(len(merged), 20)
        log = next((self.root / "results" / "infocom_ws" / "w1" / "hosts" / "unit-a" / "units").glob("*/attempts/*/step-1.log"))
        log.write_text("changed after the record\n")
        self.assertEqual(runner.main(["take", "--host", "unit-a"], site=self.site, root=self.root, say=self.said.append), 2)

    def test_the_rehearsal_of_a_second_host_is_copied_and_taken_before_the_freeze(self):
        # The copy of I-16, on the files of a rehearsal and under the draft: the second host records its files, its
        # directory is copied to the same place on the reference host, and the reference host verifies and merges.
        import shutil
        self.run_all()
        double.profile(self.root, "unit-b")
        other = double.Site("unit-b")
        theirs, _, status = self.run_all(site=other)
        self.assertEqual(status, 0)
        self.assertEqual(runner.main(["files", "--entries", "validation"], site=other, root=self.root,
                                     say=self.said.append), 0)
        stage = self.root / "results" / "infocom_ws" / "rehearsal"
        self.assertTrue((stage / "hosts" / "unit-b" / cp.FILES_FILE).is_file())
        self.assertTrue(any("rsync -a" in text and "unit-b" in text and "rehearsal/hosts/unit-b" in text
                            for text in self.said))
        self.assertTrue(any("take --host unit-b --entries validation" in text for text in self.said))
        with tempfile.TemporaryDirectory() as away:
            # What rsync does: the directory leaves the reference host and comes back whole.
            shutil.move(str(stage / "hosts" / "unit-b"), str(Path(away) / "unit-b"))
            self.assertEqual(runner.main(["take", "--host", "unit-b", "--entries", "validation"], site=self.site,
                                         root=self.root, say=self.said.append), 2)
            shutil.copytree(Path(away) / "unit-b", stage / "hosts" / "unit-b")
        self.assertEqual(runner.main(["take", "--host", "unit-b", "--entries", "validation"], site=self.site,
                                     root=self.root, say=self.said.append), 0)
        merged = cp.read_lines(stage / cp.CAMPAIGN_FILE)
        self.assertEqual({line["host"] for line in merged}, {"unit-a", "unit-b"})
        self.assertEqual(len(merged), len(cp.read_lines(stage / "hosts" / "unit-a" / cp.CAMPAIGN_FILE)) + len(theirs))
        self.assertEqual(ws.Records(self.root / double.RECORDS).protocol["status"], "draft")

    def test_the_index_of_the_dataset_is_written_from_the_executed_units(self):
        path = self.root / double.RECORDS / cp.LISTS_FILE
        lists = json.loads(path.read_text())
        lists["units"][0]["records"] = [{"glob": "done.json", "keys": {"set": double.SET, "cell": "demo_20mhz",
                                                                       "source": "pusch_dmrs", "stage": None,
                                                                       "receiver": "deepsig_ocudu", "pattern": "full",
                                                                       "kind": "the record of the double"}}]
        path.write_text(json.dumps(lists, indent=1) + "\n")
        self.run_all()
        self.assertEqual(runner.main(["index", "--entries", "validation"], site=self.site, root=self.root,
                                     say=self.said.append), 0)
        index = self.root / "results" / "infocom_ws" / "rehearsal" / cp.DATASET_FILE
        lines = [json.loads(text) for text in index.read_text().splitlines()]
        self.assertEqual([(line["schema"], line["unit"], line["set"]) for line in lines],
                         [("ws-dataset/v1", "data-0", double.SET)])
        self.assertFalse((self.root / double.RECORDS / cp.DATASET_FILE).exists())


if __name__ == "__main__":
    unittest.main()
