"""Unit gate of the rows of family F9 on a part of a group: python tests/unit/test_framework_rows.py

The command research of scripts/framework_replay.py forms the rows of the frozen models on the
windows of both receivers. Its first run, on 96 opportunities of a kept capture on 2026-12-12,
ended in a fault of its own code: it read the two receivers on different windows, and it kept
the count of alerts of the operating point on a set with another count of target-absent
windows. The two rules that replace that are in src/ocudu_cuda_isac/evaluation/receivers.py and
are held here on hand-checkable vectors (workshop step I-15, selector ws_protocol). NumPy is
needed, as the module under test needs it. No process is started.

  * the operating point 5 of 144 is 6 of 200, 5 of 144 and 0 of 16: the same share, rounded down;
  * a set without a target-absent window has no threshold;
  * an arm that holds 32 windows of a capture and one that holds 400 are read on the 32;
  * a window that two arms label differently is refused.
"""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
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


class Command(unittest.TestCase):
    def test_the_command_forms_its_rows_by_the_two_rules(self):
        text = (ROOT / "scripts" / "framework_replay.py").read_text(encoding="ascii")
        body = text[text.index("def frozen_rows("):text.index("def main(")]
        self.assertIn("receivers.on_common(scored)", body)
        self.assertIn("receivers.point_at(point,", body)
        self.assertNotIn("dict(point, of=absent)", body)


if __name__ == "__main__":
    unittest.main()
