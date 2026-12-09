"""Unit vectors of the tuning ledger (Sprint 5.6, selector host_tuning_slo, first pass; built with Sprint 5.1).

    python tests/unit/test_tuning_ledger.py

The vectors of the card's bullet on the ledger, but for the refusal of a rule file, which S4.6 wires
in: a line without a run is refused; a closure tuned whose before and after come from two
deployments is refused; a before of 177.8 us and an after of 171.2 us over the loops of one
deployment is recorded as a gain of 6.6 us with its spread; a line is closed and never removed.
Standard library only.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import tuning_ledger as ledger  # noqa: E402

NOW = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)
SEEN = dict(ticket="S5.1", run="s51-spark-001", placement="one_spark", cell="demo_20mhz",
            quantity="completion after dispatch, p99", owner="ran", value=412.0, unit="us",
            read_against="the staged harness of the demonstration, 380 us")
BEFORE = [177.5, 178.1, 177.8]
AFTER = [171.0, 171.4, 171.2]


def tuned(path, line_id="TL-0001", after_deployment="s56-spark-003"):
    return ledger.close_line(path, line_id, "tuned", now=NOW, patch="1f2e3d4c", gates=["accept-s5.3"],
                             before={"deployment": "s56-spark-003", "entries": "demo_set/validation", "loops": BEFORE},
                             after={"deployment": after_deployment, "entries": "demo_set/validation", "loops": AFTER})


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "conference" / "tuning_ledger.jsonl"

    def test_a_line_names_what_was_seen_and_the_ledger_is_one_record_per_line_of_the_file(self):
        self.assertEqual(ledger.read(self.path), [])
        first = ledger.append_line(self.path, now=NOW, **SEEN)
        second = ledger.append_line(self.path, now=NOW, **dict(SEEN, owner="host", quantity="GPU clock", value=3.2))
        self.assertEqual((first["line_id"], second["line_id"]), ("TL-0001", "TL-0002"))
        self.assertEqual(first["schema"], "tuning-ledger/v1")
        self.assertEqual({key: first[key] for key in SEEN}, SEEN)
        text = self.path.read_text(encoding="ascii")
        self.assertEqual(len(text.splitlines()), 2)
        self.assertTrue(text.endswith("\n"))
        self.assertEqual([record["line_id"] for record in ledger.read(self.path)], ["TL-0001", "TL-0002"])
        self.assertEqual([line["line_id"] for line in ledger.open_lines(self.path)], ["TL-0001", "TL-0002"])
        self.assertEqual([line["line_id"] for line in ledger.open_lines(self.path, "station")], [])

    def test_a_line_without_a_run_is_refused(self):
        for run in (None, "", "  "):
            with self.assertRaisesRegex(ledger.LedgerError, "a line without a run is refused"):
                ledger.append_line(self.path, now=NOW, **dict(SEEN, run=run))
        self.assertFalse(self.path.exists())

    def test_a_line_names_an_owner_of_the_split_and_a_finite_value(self):
        with self.assertRaisesRegex(ledger.LedgerError, "owner must be one of air_time, ran, transport, isac"):
            ledger.append_line(self.path, now=NOW, **dict(SEEN, owner="the scheduler"))
        with self.assertRaisesRegex(ledger.LedgerError, "value must be a finite number"):
            ledger.append_line(self.path, now=NOW, **dict(SEEN, value=float("nan")))
        with self.assertRaisesRegex(ledger.LedgerError, "read_against must be one nonempty line"):
            ledger.append_line(self.path, now=NOW, **dict(SEEN, read_against=""))
        self.assertFalse(self.path.exists())

    def test_a_tuning_from_two_deployments_is_refused(self):
        ledger.append_line(self.path, now=NOW, **SEEN)
        with self.assertRaisesRegex(ledger.LedgerError, "from one deployment, because two sessions of one build differ "
                                                        "by 10 to 14 us in the median"):
            tuned(self.path, after_deployment="s56-spark-004")
        self.assertEqual(len(ledger.read(self.path)), 1)
        self.assertEqual(len(ledger.open_lines(self.path)), 1)

    def test_a_gain_of_6_6_us_over_the_loops_of_one_deployment_is_recorded_with_its_spread(self):
        ledger.append_line(self.path, now=NOW, **SEEN)
        closure = tuned(self.path)
        found = closure["gain"]
        self.assertEqual((found["before_mean"], found["after_mean"], found["gain"], found["loops"]), (177.8, 171.2, 6.6, 3))
        self.assertEqual((found["spread"]["min"], found["spread"]["max"], found["spread"]["range"]), (6.5, 6.7, 0.2))
        self.assertAlmostEqual(found["spread"]["stdev"], 0.1, places=6)
        self.assertEqual((closure["deployment"], closure["entries"], closure["patch"], closure["gates"]),
                         ("s56-spark-003", "demo_set/validation", "1f2e3d4c", ["accept-s5.3"]))
        self.assertEqual(ledger.open_lines(self.path), [])
        self.assertIn("a gain of 6.6 us over 3 loops", ledger.describe(ledger.lines(ledger.read(self.path))["TL-0001"]))

    def test_one_loop_gives_no_spread_and_unequal_entries_or_loops_give_no_comparison(self):
        ledger.append_line(self.path, now=NOW, **SEEN)
        side = {"deployment": "d", "entries": "e", "loops": [177.8]}
        with self.assertRaisesRegex(ledger.LedgerError, "one loop yields no spread"):
            ledger.close_line(self.path, "TL-0001", "tuned", patch="p", gates=["g"], before=side,
                              after=dict(side, loops=[171.2]))
        with self.assertRaisesRegex(ledger.LedgerError, "compared loop by loop"):
            ledger.close_line(self.path, "TL-0001", "tuned", patch="p", gates=["g"], before=dict(side, loops=BEFORE),
                              after=dict(side, loops=AFTER[:2]))
        with self.assertRaisesRegex(ledger.LedgerError, "compared on equal entries"):
            ledger.close_line(self.path, "TL-0001", "tuned", patch="p", gates=["g"], before=dict(side, loops=BEFORE),
                              after=dict(side, loops=AFTER, entries="another"))
        with self.assertRaisesRegex(ledger.LedgerError, "names the gates that were run again"):
            ledger.close_line(self.path, "TL-0001", "tuned", patch="p", gates=[], before=dict(side, loops=BEFORE),
                              after=dict(side, loops=AFTER))
        self.assertEqual(len(ledger.read(self.path)), 1)

    def test_a_line_is_closed_and_never_removed(self):
        ledger.append_line(self.path, now=NOW, **SEEN)
        ledger.append_line(self.path, now=NOW, **dict(SEEN, quantity="gap of the ring", owner="transport"))
        ledger.append_line(self.path, now=NOW, **dict(SEEN, quantity="tail of the copy", owner="isac"))
        before = self.path.read_text(encoding="ascii")
        ledger.close_line(self.path, "TL-0002", "kept", now=NOW, reason="inside the budget of the slot")
        ledger.close_line(self.path, "TL-0003", "not_reproduced", now=NOW, runs=["s53-spark-002", "s53-spark-003"])
        after = self.path.read_text(encoding="ascii")
        # A closure is a further record: the three lines stand in the file as they were written.
        self.assertTrue(after.startswith(before))
        self.assertEqual(len(after.splitlines()), 5)
        found = ledger.lines(ledger.read(self.path))
        self.assertEqual([item["closure"]["closure"] if item["closure"] else None for item in found.values()],
                         [None, "kept", "not_reproduced"])
        self.assertEqual([line["line_id"] for line in ledger.open_lines(self.path, "one_spark")], ["TL-0001"])
        with self.assertRaisesRegex(ledger.LedgerError, "TL-0002 is closed already, as kept"):
            ledger.close_line(self.path, "TL-0002", "kept", reason="again")
        with self.assertRaisesRegex(ledger.LedgerError, "holds no line TL-0009"):
            ledger.close_line(self.path, "TL-0009", "kept", reason="none")
        with self.assertRaisesRegex(ledger.LedgerError, "names the runs that looked for it"):
            ledger.close_line(self.path, "TL-0001", "not_reproduced", runs=[])
        with self.assertRaisesRegex(ledger.LedgerError, "reason must be one nonempty line"):
            ledger.close_line(self.path, "TL-0001", "kept", reason=None)
        # A record that is removed, or edited where another follows it, is seen by every later command.
        kept = after.splitlines()
        for damaged in ("\n".join(kept[:1] + kept[2:]) + "\n", after.replace("412.0", "312.0", 1),
                        "\n".join(kept[1:]) + "\n"):
            self.path.write_text(damaged, encoding="ascii")
            with self.assertRaisesRegex(ledger.LedgerError, "a record was removed, moved or edited"):
                ledger.read(self.path)
            with self.assertRaises(ledger.LedgerError):
                ledger.append_line(self.path, now=NOW, **SEEN)
            with self.assertRaises(ledger.LedgerError):
                ledger.open_lines(self.path)

    def test_the_command_line_appends_closes_lists_and_checks(self):
        tool = [sys.executable, str(ROOT / "scripts/tuning_ledger.py"), "--ledger", str(self.path)]

        def run(*words):
            return subprocess.run(tool + list(words), capture_output=True, text=True, check=False)

        refused = run("append", "--ticket", "S5.1", "--placement", "one_spark", "--cell", "demo_20mhz", "--quantity", "q",
                      "--owner", "ran", "--value", "1", "--unit", "us", "--against", "nothing")
        self.assertEqual(refused.returncode, 2)
        self.assertIn("a line without a run is refused", refused.stderr)
        added = run("append", "--ticket", "S5.1", "--run", "s51-spark-001", "--placement", "one_spark", "--cell",
                    "demo_20mhz", "--quantity", "completion after dispatch, p99", "--owner", "ran", "--value", "412",
                    "--unit", "us", "--against", "the staged harness, 380 us")
        self.assertEqual((added.returncode, added.stderr), (0, ""))
        self.assertEqual(run("list", "--open").returncode, 1)
        two = run("close", "TL-0001", "--tuned", "--patch", "1f2e3d4c", "--gate", "accept-s5.3", "--deployment", "d1",
                  "--after-deployment", "d2", "--entries", "e", "--before", "177.5,178.1,177.8", "--after",
                  "171.0,171.4,171.2")
        self.assertEqual(two.returncode, 2)
        self.assertIn("from one deployment", two.stderr)
        one = run("close", "TL-0001", "--tuned", "--patch", "1f2e3d4c", "--gate", "accept-s5.3", "--deployment", "d1",
                  "--entries", "e", "--before", "177.5,178.1,177.8", "--after", "171.0,171.4,171.2")
        self.assertEqual((one.returncode, one.stdout.strip()), (0, "tuning_ledger: closed TL-0001 as tuned"))
        listed = run("list")
        self.assertIn("177.8 to 171.2, a gain of 6.6 us over 3 loops of d1, spread 6.5 to 6.7", listed.stdout)
        self.assertEqual(run("list", "--open").returncode, 0)
        checked = run("check")
        self.assertIn("holds 1 line(s) of tuning-ledger/v1, 0 open, 1 closed", checked.stdout)
        self.assertEqual(json.loads(run("list", "--json").stdout)[0]["closure"]["gain"]["gain"], 6.6)

    def test_the_ledger_of_the_checkout_is_readable_and_lies_beside_the_matrix(self):
        self.assertEqual(ledger.DEFAULT, ROOT / "experiments/conference/tuning_ledger.jsonl")
        self.assertTrue((ROOT / "experiments/conference/MATRIX.md").is_file())
        ledger.lines(ledger.read(ledger.DEFAULT))  # a ledger with no line yet is none, and a ledger with lines verifies


if __name__ == "__main__":
    unittest.main()
