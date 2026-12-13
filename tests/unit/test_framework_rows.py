"""Unit gate of the rows of family F9 on a part of a group: python tests/unit/test_framework_rows.py

The command research of scripts/framework_replay.py forms the rows of the frozen models on the
windows of both receivers. Its first run, on 96 opportunities of a kept capture on 2026-12-12,
ended in a fault of its own code: it read the two receivers on different windows, and it kept
the count of alerts of the operating point on a set with another count of target-absent
windows. The two rules that replace that are in src/ocudu_cuda_isac/evaluation/receivers.py and
are held here on hand-checkable vectors (workshop step I-15, selector ws_protocol). NumPy is
needed, as the module under test needs it: where it is not installed this module loads, the
cases that call it are skipped and the two that read the text of the command run. No process
is started.

  * the operating point 5 of 144 is 6 of 200, 5 of 144 and 0 of 16: the same share, rounded down;
  * a set without a target-absent window has no threshold;
  * an arm that holds 32 windows of a capture and one that holds 400 are read on the 32;
  * a window that two arms label differently is refused.
"""

from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the module under test, evaluation/receivers.py, is NumPy where it is imported"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# The hosted workflow runs the twin suite on two interpreters without NumPy, where this module loads, the
# cases that call the module under test skip and the cases that read the text of the command run.
if np is not None:
    from ocudu_cuda_isac.evaluation import receivers  # noqa: E402

POINT = {"alerts": 5, "of": 144}
REGISTRY = {"artifact_sha256": "a" * 64, "cell": "ota_100mhz", "chain": "cusense_like", "trained_on": "o2_pilot_ls",
            "seed": 20261213}


def arm(count, first=0, shift=0.0):
    """An arm of count windows, target-absent and target-present in turn, with a logit that rises with the window."""
    windows = [f"w{index:04d}" for index in range(first, first + count)]
    labels = [index % 2 for index in range(first, first + count)]
    logits = [float(index) + shift for index in range(first, first + count)]
    return logits, labels, windows


@unittest.skipIf(np is None, NEEDS)
class OperatingPoint(unittest.TestCase):
    def test_the_point_of_the_study_stands_on_its_own_count(self):
        self.assertEqual(receivers.point_at(POINT, 144), POINT)
        self.assertIsNot(receivers.point_at(POINT, 144), POINT)

    def test_another_count_takes_the_same_share_rounded_down(self):
        self.assertEqual(receivers.point_at(POINT, 200), {"alerts": 6, "of": 200, "of_the_study": POINT})
        self.assertEqual(receivers.point_at(POINT, 16), {"alerts": 0, "of": 16, "of_the_study": POINT})
        self.assertEqual(receivers.point_at(POINT, 72)["alerts"], 2)
        for absent in range(1, 400):
            found = receivers.point_at(POINT, absent)
            self.assertLessEqual(found["alerts"] * POINT["of"], POINT["alerts"] * absent, absent)
            self.assertLess(found["alerts"], absent + (absent == 0))

    def test_a_set_without_a_target_absent_window_has_no_threshold(self):
        for absent in (0, -1, 2.5, None):
            with self.assertRaisesRegex(receivers.ReceiversError, "has no threshold"):
                receivers.point_at(POINT, absent)

    def test_the_fault_of_the_first_run_and_the_row_that_replaces_it(self):
        logits, labels, windows = arm(8)   # four target-absent windows: fewer than the five alerts of the study
        with self.assertRaisesRegex(receivers.ReceiversError, "allows fewer alerts than it has windows"):
            receivers.threshold_of(logits, labels, POINT["alerts"], 4)
        row = receivers.row("deepsig_ocudu", "o2", None, False, REGISTRY, logits, labels, receivers.point_at(POINT, 4),
                            windows, "unit")
        self.assertEqual(row["operating_point"], {"alerts": 0, "of": 4, "of_the_study": POINT})
        self.assertEqual(row["decisions"]["threshold"], 6.0)   # the largest target-absent logit: no alert is allowed
        self.assertEqual(row["decisions"]["target_absent"], {"of": 4, "alerts": 0})
        self.assertEqual(row["decisions"]["target_present"], {"of": 4, "detected": 1})

    def test_a_row_on_two_hundred_target_absent_windows_allows_six_alerts(self):
        logits, labels, windows = arm(400)
        row = receivers.row("aerial_framework", "o3", "free_energy_filter", False, REGISTRY, logits, labels,
                            receivers.point_at(POINT, 200), windows, "unit")
        self.assertEqual(row["decisions"]["target_absent"], {"of": 200, "alerts": 6})
        self.assertEqual(row["windows"], 400)


@unittest.skipIf(np is None, NEEDS)
class CommonWindows(unittest.TestCase):
    def test_a_limited_arm_and_a_whole_arm_are_read_on_the_windows_of_both(self):
        whole, limited = arm(400), arm(32, shift=0.5)
        made, shared = receivers.on_common({"deepsig_ocudu-o2": whole, "aerial_framework-o3-free_energy_filter": limited})
        self.assertEqual(shared, 32)
        for name, (logits, labels, windows) in made.items():
            self.assertEqual((len(logits), len(labels), len(windows)), (32, 32, 32), name)
            self.assertEqual(windows, [f"w{index:04d}" for index in range(32)], name)
            self.assertEqual(labels.count(0), 16, name)
        self.assertEqual(made["deepsig_ocudu-o2"][0], whole[0][:32])
        self.assertEqual(made["aerial_framework-o3-free_energy_filter"][0], limited[0])

    def test_each_arm_keeps_its_own_order_and_arms_that_share_no_window_share_none(self):
        first = ([1.0, 2.0, 3.0], [0, 1, 0], ["a", "b", "c"])
        second = ([30.0, 10.0], [0, 0], ["c", "a"])
        made, shared = receivers.on_common({"first": first, "second": second})
        self.assertEqual(shared, 2)
        self.assertEqual(made["first"], ([1.0, 3.0], [0, 0], ["a", "c"]))
        self.assertEqual(made["second"], ([30.0, 10.0], [0, 0], ["c", "a"]))
        made, shared = receivers.on_common({"first": arm(4), "second": arm(4, first=10)})
        self.assertEqual((shared, made["first"]), (0, ([], [], [])))

    def test_one_arm_is_its_own_common_set(self):
        made, shared = receivers.on_common({"only": arm(6)})
        self.assertEqual((shared, made["only"]), (6, arm(6)))

    def test_what_is_no_set_of_arms_is_refused(self):
        with self.assertRaisesRegex(receivers.ReceiversError, "no arm was scored"):
            receivers.on_common({})
        with self.assertRaisesRegex(receivers.ReceiversError, "carries two labels"):
            receivers.on_common({"first": ([1.0], [0], ["a"]), "second": ([1.0], [1], ["a"])})
        with self.assertRaisesRegex(receivers.ReceiversError, "each window once"):
            receivers.on_common({"first": ([1.0, 2.0], [0, 0], ["a", "a"])})
        with self.assertRaisesRegex(receivers.ReceiversError, "each window once"):
            receivers.on_common({"first": ([1.0, 2.0], [0], ["a", "b"])})

    def test_the_rows_of_two_receivers_on_a_limited_run_share_one_operating_point(self):
        scored = {"deepsig_ocudu-o2": arm(400), "aerial_framework-o2": arm(32, shift=0.25)}
        made, _ = receivers.on_common(scored)
        points = {name: receivers.point_at(POINT, labels.count(0)) for name, (_, labels, _) in made.items()}
        self.assertEqual(set(map(str, points.values())), {str({"alerts": 0, "of": 16, "of_the_study": POINT})})
        rows = [receivers.row(*where, REGISTRY, *made[name][:2], points[name], made[name][2], "unit")
                for name, where in (("deepsig_ocudu-o2", ("deepsig_ocudu", "o2", None, False)),
                                    ("aerial_framework-o2", ("aerial_framework", "o2", None, False)))]
        self.assertEqual([row["windows"] for row in rows], [32, 32])
        self.assertEqual([row["decisions"]["target_absent"]["of"] for row in rows], [16, 16])


class Record:
    """What on_matched reads of an observation record: its header."""

    def __init__(self, opportunity, stage, episode=7, grant=1):
        self.header = {"episode": episode, "opportunity": opportunity, "grant": grant, "stage": stage}


@unittest.skipIf(np is None, NEEDS)
class Views(unittest.TestCase):
    """The estimate that a receiver executed is handed to a frozen chain on the record of its least squares."""

    def test_every_filtered_estimate_is_viewed_on_the_least_squares_of_its_opportunity(self):
        matched = [Record(index, "O2") for index in (3, 1, 2)]
        filtered = [Record(index, "O3") for index in (1, 2, 3)]
        made = receivers.on_matched(filtered, matched, lambda base, record: (base.header["stage"], base.header["opportunity"],
                                                                             record.header["stage"]))
        self.assertEqual(made, [("O2", 1, "O3"), ("O2", 2, "O3"), ("O2", 3, "O3")])
        self.assertEqual(receivers.on_matched([], matched, lambda base, record: record), [])

    def test_an_estimate_without_its_least_squares_is_refused_and_so_are_two_of_one_opportunity(self):
        matched = [Record(1, "O2"), Record(2, "O2")]
        with self.assertRaisesRegex(receivers.ReceiversError, "1 of 2 filtered estimates have no least-squares record"):
            receivers.on_matched([Record(1, "O3"), Record(9, "O3")], matched, lambda base, record: record)
        with self.assertRaisesRegex(receivers.ReceiversError, "1 of 1 filtered estimates"):
            receivers.on_matched([Record(1, "O3", episode=8)], matched, lambda base, record: record)
        with self.assertRaisesRegex(receivers.ReceiversError, "two least-squares records are of one opportunity"):
            receivers.on_matched([], matched + [Record(2, "O2")], lambda base, record: record)

    def test_an_arm_without_a_window_is_said_in_the_words_of_its_stream(self):
        counts = {"records": 96, "passed": 0, "resets": 0, "ok": 0, "insufficient_history": 0, "gap": 0, "invalid": 0,
                  "rejected": 96}
        said = receivers.no_window("aerial_framework-o3-identity_filter", 96, {
            "counts": counts, "refused": ["the record is O3 of pusch_dmrs in the layout ocudu_o2_comb_c64 as <c8, and the "
                                          "specification reads O2 of pusch_dmrs in the layout ocudu_o2_comb_c64"]})
        self.assertIn("the arm aerial_framework-o3-identity_filter gave no window", said)
        self.assertIn("of 96 record(s) the window stream answered 96 rejected", said)
        self.assertIn("the record is O3 of pusch_dmrs", said)
        self.assertIn("answered nothing", receivers.no_window("an-arm", 0, None))


class Command(unittest.TestCase):
    def test_the_command_forms_its_rows_by_the_two_rules(self):
        text = (ROOT / "scripts" / "framework_replay.py").read_text(encoding="ascii")
        body = text[text.index("def frozen_rows("):text.index("def main(")]
        self.assertIn("receivers.on_common(scored)", body)
        self.assertIn("receivers.point_at(point,", body)
        self.assertNotIn("dict(point, of=absent)", body)

    def test_the_command_hands_the_estimate_of_the_framework_over_as_a_view_and_says_an_empty_arm(self):
        text = (ROOT / "scripts" / "framework_replay.py").read_text(encoding="ascii")
        body = text[text.index("def frozen_rows("):text.index("def main(")]
        self.assertIn('receivers.on_matched(archives["o3"].records, archives["o2"].records, as_view)', body)
        self.assertNotIn('arms.append(("aerial_framework", "o3", name, archives["o3"].records))', body)
        self.assertIn("views.view_record(base, *views.o2_view(record), views.steps_of(record))", body)
        self.assertIn("receivers.no_window(label, len(held), account)", body)
        self.assertLess(body.index("receivers.no_window("), body.index("receivers.on_common(scored)"))


if __name__ == "__main__":
    unittest.main()
