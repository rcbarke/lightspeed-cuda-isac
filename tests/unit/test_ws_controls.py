"""The unit gate of implementation index I-21: the two controls of the learned suppressor.

    python -m unittest tests.unit.test_ws_controls

The controls are frozen and collected once, on the Spark, behind the addendum of I-20. The cases
of Flow take the step through that act on a copy (rule 51 of the testing page): the tree and the
host of tests/unit/ws_addendum_double.py, with the addendum frozen and its unit of the suppressor
collected there, and the commands of scripts/ws_controls.py themselves on it. One thing is stood
in for, and named here: the process of the environment isac-sdk that a command starts,
baselines/aerial_isac_sdk/suppressor_controls.py, which is answered by notes of the shape that
the file writes. The SDK-side module, tests/unit/test_ws_controls_sdk.py, holds that file to the
pinned SDK itself. The cases of Rules hold the rules with no file, process or clock.
"""

import contextlib
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests" / "integration"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import controls as ct  # noqa: E402
import ws_addendum as base  # noqa: E402
import ws_controls as tool  # noqa: E402

STUDY = json.loads((ROOT / ct.STUDY_FILE).read_text(encoding="ascii"))
SAMPLING = {"unit": "episode", "seed": 20261209, "count": 200, "confidence": 0.95}
GATE = ROOT / "experiments/infocom_ws/gates/i21.json"
# What the step leaves in a checkout behind its freeze: its record and its reduction.
PRODUCTS = (ct.RECORD_FILE, ct.REDUCTION_DIR)


def refused(action, *errors):
    try:
        action()
    except (errors or (tool.ControlsToolError, ct.ControlsError, base.AddendumError)) as error:
        return str(error)
    return None


class Tree(unittest.TestCase):
    def test_the_declared_study_passes_its_checker_and_names_every_tool_of_the_step(self):
        study = tool.load_study(ROOT)
        self.assertEqual((study["index"], study["selector"], study["label"]), ("I-21", "srs_sdk_baseline", "control"))
        for name in study["tools"]:
            self.assertTrue((ROOT / name).is_file(), name)
        for name in ("scripts/ws_controls.py", "src/ocudu_cuda_isac/evaluation/controls.py",
                     "baselines/aerial_isac_sdk/suppressor_controls.py"):
            self.assertIn(name, study["tools"])
        # The path of the mover changes at a rate within the speeds of the release's training, and both of its
        # paths keep clear of the edge of the band over the whole trace: 57.3 to 72.0 m, read on the Spark by the
        # probe of I-20.
        inside, outside, empty = study["mover"]["members"]
        travel = abs(inside["target_rate_mps"]) * 1.25
        self.assertTrue(57.3 + 2.0 < inside["target_path_m"] - travel and inside["target_path_m"] + 0.0 < 72.0 - 2.0)
        self.assertLess(outside["target_path_m"] + travel, 57.3 - 10.0)
        self.assertEqual(empty["target_amplitude"], 0.0)
        self.assertIsNone(study["mover"]["pfa"], "the control of a mover runs at the setting of the shipped file")
        self.assertEqual(study["matched"]["detector"], {key: 0.0 for key in ct.DETECTOR_FIELDS})
        self.assertEqual(study["matched"]["operating_point"]["alerts"], 5)
        self.assertEqual(study["matched"]["operating_point"]["of"], 128)

    def test_a_study_that_reads_another_group_or_another_protocol_is_refused(self):
        for change, said in (
                (lambda made: made["stands_behind"].update(seal_16="0" * 16), "they change no field of either"),
                (lambda made: made["matched"]["grading_group"].update(group="reserve"), "is read on the group held_out"),
                (lambda made: made["matched"]["operating_point"].update(group="held_out"), "frozen on validation negatives"),
                (lambda made: made["mover"]["members"][0].update(target_rate_mps=-1.0), "names for its training"),
                (lambda made: made["mover"]["members"].reverse(), "in that order"),
                (lambda made: made["matched"]["detector"].pop("guard_extent_range_m"), "matched.detector holds the fields"),
                (lambda made: made["matched"].update(primary="another"), "of which one is the primary"),
                (lambda made: made.update(label="addendum"), "under the label control")):
            made = copy.deepcopy(STUDY)
            change(made)
            self.assertIn(said, refused(lambda made=made: ct.check_study(made)) or "")

    def test_the_step_writes_nothing_below_a_directory_that_the_addendum_holds_in_an_archive(self):
        addendum = json.loads((ROOT / base.STUDY_FILE).read_text(encoding="ascii"))
        roots = [item["path"].rstrip("*").rstrip("/") for item in addendum["archives"]["roots"]]
        for name in (ct.STUDY_FILE, ct.RECORD_FILE, ct.REDUCTION_DIR, f"{base.RUNS}/i21-controls-0123456789abcdef"):
            self.assertFalse(any(name == root or name.startswith(root + "/") or name.startswith(root)
                                 for root in roots), name)
        # And it edits no file that the freeze of the addendum holds by hash: none of them is a file of this step.
        gate = json.loads(GATE.read_text(encoding="ascii"))
        own = set(gate["unit"]) | {gate["driver"]["script"], gate["driver"]["config"], gate["driver"]["check_config"]}
        self.assertFalse(own & set(addendum["tools"]))
        for name in sorted(own):
            self.assertTrue((ROOT / name).is_file(), name)
            (ROOT / name).read_bytes().decode("ascii")


class Rules(unittest.TestCase):
    """What the module decides without a file, a process or a clock."""

    def lines(self, entries=8, condition="as_estimated", alike=False):
        """Lines of one condition: every entry with two decided intervals of each class. Before the network a target
        stands clear of every interval without one. Behind it the targets of the first six entries fall among them,
        or, with alike, both classes are lowered by the same amount."""
        lines = []
        for number in range(entries):
            for interval in (8, 9):
                for label in (1, 0):
                    before = (24.0 if label else 9.0) + 0.3 * number + 0.01 * interval
                    behind = before - (2.0 if alike or not label else 17.0 - 0.1 * number)
                    lines.append({"episode_id": f"ep-{number:02d}", "case": "p" if label else "n", "label": label,
                                  "condition": condition, "interval": interval,
                                  "scores": {name: {"before": before, "behind": behind} for name in ct.REGIONS}})
        return lines

    def test_a_threshold_is_the_score_of_the_validation_negative_that_the_allowed_count_names(self):
        scores = [float(value) for value in range(128)]
        found = ct.threshold_of(scores, 5, 128)
        self.assertEqual((found["allowed"], found["threshold"], found["exceeding"], found["negatives"]), (5, 122.0, 5, 128))
        # The count is a share of the negatives that hold a score, rounded down: of 16, none is allowed.
        self.assertEqual(ct.threshold_of(scores[:16], 5, 128)["allowed"], 0)
        self.assertEqual(ct.threshold_of(scores[:16], 5, 128)["threshold"], 15.0)
        self.assertEqual(ct.threshold_of(scores[:64], 5, 128)["allowed"], 2)
        # A score equal to its threshold is no alert, and a tie at the threshold never exceeds the allowed count.
        tied = ct.threshold_of([3.0, 3.0, 3.0, 1.0], 5, 16)
        self.assertEqual((tied["allowed"], tied["threshold"], tied["exceeding"]), (1, 3.0, 0))
        without = ct.threshold_of([None, None], 5, 128)
        self.assertEqual((without["threshold"], without["without_a_score"]), (None, 2))

    def test_the_counts_of_a_map_are_formed_at_its_threshold_with_every_denominator(self):
        lines = self.lines()
        point = ct.threshold_of([line["scores"]["whole"]["before"] for line in lines if not line["label"]], 5, 128)
        found = ct.counts_at(lines, "whole", "before", point["threshold"])
        self.assertEqual((found["detected"], found["target_present"], found["alerts"], found["target_absent"]),
                         (16, 16, 0, 16))
        self.assertEqual(found["tallies"]["ep-00"], [2, 2, 0, 2])
        behind = ct.counts_at(lines, "whole", "behind", ct.threshold_of(
            [line["scores"]["whole"]["behind"] for line in lines if not line["label"]], 5, 128)["threshold"])
        # Behind the network a target of the first six entries lies under the largest interval without one.
        self.assertEqual((behind["detected"], behind["alerts"]), (4, 0))
        self.assertEqual(behind["tallies"]["ep-07"], [2, 2, 0, 2])
        self.assertEqual(ct.counts_at(lines, "whole", "before", None)["detected"], 0)

    def test_the_matched_block_states_both_maps_the_paired_differences_and_the_area_with_no_threshold(self):
        lines = self.lines() + self.lines(condition="rx_drift", alike=True)
        thresholds = ct.thresholds_of(lines, STUDY["matched"]["operating_point"])
        block = ct.matched_block(lines, thresholds, SAMPLING)
        self.assertEqual(sorted(block), sorted(ct.REGIONS))
        found = block["whole"]["as_estimated"]
        self.assertEqual(found["counts"]["before"]["detected"], 16)
        self.assertEqual(found["counts"]["behind"]["detected"], 4)
        difference = found["detected_share_behind_minus_before"]
        self.assertEqual(difference["difference"], -0.75)
        self.assertLess(difference["interval"][1], 0.0)
        self.assertEqual((difference["episodes"], difference["paired"]), (8, True))
        self.assertEqual(difference["decision"], "difference")
        self.assertEqual(found["alert_share_behind_minus_before"]["difference"], 0.0)
        self.assertEqual(found["area_under_curve"]["before_the_network"]["area_under_curve"], 1.0)
        # Where the network lowers both classes alike, nothing differs and nothing is claimed.
        same = block["whole"]["rx_drift"]
        self.assertEqual(same["detected_share_behind_minus_before"]["difference"], 0.0)
        self.assertEqual(same["detected_share_behind_minus_before"]["decision"], "none")
        findings = ct.findings_of(block, "whole")
        self.assertEqual(len(findings), len(ct.REGIONS) * 2 * 3)
        self.assertEqual({item["primary"] for item in findings if item["region"] == "whole"}, {True})
        self.assertTrue(all(item["label"] == "control" and item["group"] == "held_out" for item in findings))

    def notes(self, reported, reading_outside=False):
        """Notes of one member of the control of a mover, on the decided intervals 8 and 9 and one before them."""
        made = []
        for order in (7, 8, 9):
            made.append({"imsi": None, "order": order, "after": {"not_numbers": 0, "peak_over_median_db": 30.0},
                         "observations": {"whole_map": int(reported), "in_window": int(reported)},
                         "strongest_cell": {"path_m": 30.0 if reading_outside else 65.0},
                         "detector": {"evaluated_path_m": [57.3, 72.0],
                                      "strongest_cell": {"evaluated": not reading_outside}}})
        return made

    def mover(self, inside_on=True, outside_on=False, empty_off=False):
        links = [{"imsi": f"00101000000000{index}"} for index in (1, 2, 3)]
        runs = {}
        for arm, reported in ((ct.ARMS[0], (inside_on, outside_on, False)), (ct.ARMS[1], (True, True, empty_off))):
            notes = []
            for link, seen, outside in zip(links, reported, (False, True, True)):
                notes += [dict(note, imsi=link["imsi"]) for note in self.notes(seen, outside)]
            runs[arm] = {"status": 0, "observer_faults": [], "stage_named_by_the_results": arm == ct.ARMS[0],
                         "intervals": notes}
        return {"links": links, "runs": runs}

    def test_the_control_of_a_mover_holds_only_where_the_band_decides_what_the_chain_reports(self):
        cadence = {"decided_intervals": [8, 9]}
        found = ct.mover_reading(self.mover(), cadence, STUDY)
        self.assertEqual((found["verdict"], found["differs"]), ("holds", []))
        self.assertEqual(found["members"]["inside_the_band"][ct.ARMS[0]],
                         {"intervals": 2, "reported": 2, "readings": {"above_the_threshold": 2},
                          "every_interval": {"intervals": 3, "reported": 3}})
        self.assertEqual(found["evaluated_path_m"], [57.3, 72.0])
        # The released weights report nothing inside the band: the chain reports no target, and that is said.
        silent = ct.mover_reading(self.mover(inside_on=False), cadence, STUDY)
        self.assertEqual(silent["verdict"], "does not hold")
        self.assertIn("inside_the_band, svd_neural_mti: reported in 0 of 2 decided intervals, where every was declared",
                      silent["differs"][0])
        self.assertIn("below_the_threshold", silent["differs"][0])
        # A report outside the band, or of a member with no mover, does not hold either.
        self.assertEqual(ct.mover_reading(self.mover(outside_on=True), cadence, STUDY)["verdict"], "does not hold")
        self.assertIn("no_mover, svd", ct.mover_reading(self.mover(empty_off=True), cadence, STUDY)["differs"][0])
        broken = self.mover()
        broken["runs"][ct.ARMS[1]]["stage_named_by_the_results"] = True
        self.assertIn("do not say that the stage was off", refused(lambda: ct.mover_reading(broken, cadence, STUDY)))

    def test_a_record_of_the_matched_detector_is_one_of_its_group_with_every_cell_evaluated(self):
        lines = [dict(line, evaluated_share=1.0, by_hand_relative=0.0)
                 for line in self.lines(2) + self.lines(2, condition="rx_drift")]
        made = {"schema": ct.MATCHED_SCHEMA, "label": "control", "graded": False, "group": "held_out",
                "checkpoint_sha256": "c" * 64, "lines": lines}
        made["sha256"] = ct.sha256_of(made)
        self.assertIs(ct.check_run(made, "held_out", "c" * 64), made)
        self.assertIn("another checkpoint", refused(lambda: ct.check_run(made, "held_out", "d" * 64)))
        self.assertIn("of validation entries", refused(lambda: ct.check_run(made, "validation")))
        for change, said in ((lambda item: item.update(evaluated_share=0.5), "left a cell of a map unevaluated"),
                             (lambda item: item.update(by_hand_relative=1e-2), "differs from the average"),
                             (lambda item: item["scores"].pop("whole"), "the ratio of both maps in each region")):
            other = copy.deepcopy(made)
            change(other["lines"][0])
            other["sha256"] = ct.sha256_of({key: value for key, value in other.items() if key != "sha256"})
            self.assertIn(said, refused(lambda other=other: ct.check_run(other, "held_out")))
        self.assertIn("does not have the hash it names", refused(lambda: ct.check_run(dict(made, host="x"), "held_out")))


def answer(command, log, counts):
    """What baselines/aerial_isac_sdk/suppressor_controls.py writes for a request, in its shape, without the SDK."""
    import ws_addendum_double as double

    words = [str(word) for word in command]
    request = double.read(words[words.index("--request") + 1])
    window = {"guard_bins": [10, 0], "training_bins": [12, 0], "wrap": [True, False], "method": "ca",
              "training_cells": 24, "evaluated_cells_share": 1.0}
    if "--mover" in words:
        counts["mover"] += 1
        intervals = request["links"]["intervals"]
        links = [{"imsi": f"00101000000010{index}"} for index in range(len(request["links"]["movers"]))]
        runs = {}
        for arm in request["arms"]:
            on = "--neural-mti" in arm["flags"]
            notes = []
            for index, link in enumerate(links):
                reported = index == 0 if on else index < 2
                found = double.probe_notes([{"imsi": link["imsi"], "label": 1}], {"intervals": intervals}, reported)
                for note in found:
                    note["observations"] = {"whole_map": int(reported), "in_window": int(reported)}
                    note["stage"] = "ran" if on else "off"
                notes += found
            runs[arm["name"]] = {"status": 0, "message": None, "argv": ["--capture", "trace"] + arm["flags"],
                                 "observer_faults": [], "stage_named_by_the_results": on, "results": None,
                                 "intervals": notes, "links": len(links)}
        made = {"schema": "suppressor-controls-mover/v1", "software": {"sdk": "1.1.0", "imports_this_project": False},
                "stand_in": None, "links": links, "runs": runs}
    else:
        counts["matched"].append(request["name"])
        trace = double.read(Path(request["argv"][request["argv"].index("--capture") + 1]).parent / "trace.json")
        label = int(request["name"].endswith("positives"))
        drift = "rx_drift" in request["name"]
        members = [{"imsi": link["imsi"], "label": label} for link in trace["links"]]
        notes = double.probe_notes(members, {"intervals": trace["cadence"]["intervals_per_member"]}, False)
        for number, note in enumerate(notes):
            before = (26.0 if drift else (22.0 if label else 6.0)) + 0.05 * (number % 7) + (0.5 if label and drift else 0.0)
            behind = before - (12.0 if drift else (19.5 if label else 3.0))
            cell = {"doppler_bin": 70, "range_bin": 4, "range_rate_mps": 1.5, "path_m": 4.9}
            note["matched"] = {"window": window, "regions": {
                name: {"cells": 900, "before_db": before - shift, "behind_db": behind - shift, "before_cell": cell,
                       "behind_cell": cell, "before_evaluated": 900, "behind_evaluated": 900,
                       "before_by_hand_relative": 0.0, "behind_by_hand_relative": 0.0}
                for name, shift in zip(ct.REGIONS, (0.0, 1.0))}}
        made = {"schema": "suppressor-controls-run/v1", "name": request["name"], "status": 0, "message": None,
                "argv": request["argv"], "observer_faults": [], "results": None, "links": len(members),
                "software": {"sdk": "1.1.0", "imports_this_project": False}, "intervals": notes,
                "stage_named_by_the_results": True, "matched_detector": request["matched"]}
    double.write(words[words.index("--output") + 1], made)
    Path(log).write_text(" ".join(words) + "\nsuppressor_controls: wrote\n", encoding="ascii")
    return 0, "suppressor_controls: wrote"


@unittest.skipIf(np is None, "the job of I-19 on its doubles is formed with NumPy")
class Flow(unittest.TestCase):
    """The step through its act on a copy: the addendum frozen and collected, then the controls, once."""

    @classmethod
    def setUpClass(cls):
        import ws_addendum_double as double

        cls.double = double
        cls.temporary = tempfile.TemporaryDirectory(prefix="i21-unit-")
        inner = double.reduction_double.tree

        def tree(target, *more):
            # The checkout of an owner who has frozen and reduced both steps, as the acceptance of this step meets
            # it: the copy holds what a host left behind the two freezes, and the flow starts before both.
            made = inner(target, *more)
            for name in (base.RECORD_FILE, ct.RECORD_FILE, f"{ct.REDUCTION_DIR}/metrics.json"):
                double.write(made / name, {"of": "a host"})
            return made

        with mock.patch.object(double.reduction_double, "tree", tree):
            cls.world = world = double.World(Path(cls.temporary.name) / "tree")
        try:
            cls.flow(world)
        except Exception:
            world.close()
            cls.temporary.cleanup()
            raise

    @classmethod
    @contextlib.contextmanager
    def answered(cls):
        job_tool = cls.double.job_tool
        baseline, inner = job_tool.baseline_tool, job_tool.baseline_tool.launch

        def launch(command, log, timeout, env=None, cwd=None):
            if not any(str(word).endswith(tool.SDK_FILE) for word in command):
                return inner(command, log, timeout, env, cwd)
            return answer(command, log, cls.counts)

        baseline.launch = launch
        try:
            yield
        finally:
            baseline.launch = inner

    @classmethod
    def places(cls, **named):
        world = cls.world
        return tool.Places(world.root, kept=world.kept, study_path=world.suppressor.study_path, quick=True,
                           tool=cls.double.job_tool, host_held=True, **named)

    @classmethod
    def flow(cls, world):
        root, held = world.root, {}
        cls.held, cls.said, cls.counts = held, [], {"mover": 0, "matched": []}
        # The tree is the one that the step starts from, whatever the checkout holds by now: what a host left behind
        # the freeze of the controls is left out, as the double of I-20 leaves out what lies behind its own.
        cls.left_out = cls.double.as_the_step_starts(root, PRODUCTS)
        study = json.loads((ROOT / ct.STUDY_FILE).read_text(encoding="ascii"))
        for name in [ct.STUDY_FILE] + study["tools"]:
            if not (root / name).is_file():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, root / name)
        # ---- the addendum of I-20, frozen and collected on the doubles of its own gate
        held["freeze_without_the_addendum"] = refused(lambda: tool.freeze(cls.places(), "Unit Gate"))
        world.freeze()
        world.collect_suppressor()
        held["collected"] = world.run()
        cls.before = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
        # ---- the controls, before their freeze
        held["run_without"] = refused(lambda: tool.run(cls.places()))
        held["freeze_without_the_mover"] = refused(lambda: tool.freeze(cls.places(), "Unit Gate"))
        with cls.answered():
            cls.moved = tool.mover(cls.places(), cls.said.append)
            held["freeze_without_validation"] = refused(lambda: tool.freeze(cls.places(), "Unit Gate"))
            cls.validated = tool.validate(cls.places(), cls.said.append)
            launches = (cls.counts["mover"], len(cls.counts["matched"]))
            tool.mover(cls.places(), cls.said.append)
            tool.validate(cls.places(), cls.said.append)
            held["launched_again"] = (cls.counts["mover"], len(cls.counts["matched"])) != launches
        held["without_a_name"] = refused(lambda: tool.freeze(cls.places(), " "))
        cls.out = cls.places().run_dir(cls.validated["plan_sha256"])
        mover_file = cls.out / tool.MOVER_FILE
        kept = mover_file.read_bytes()
        failing = cls.double.read(mover_file)
        failing["reading"].update(verdict="does not hold", differs=["inside_the_band, svd_neural_mti: reported in 0"])
        failing["sha256"] = ct.sha256_of({key: value for key, value in failing.items() if key != "sha256"})
        cls.double.write(mover_file, failing)
        held["mover_does_not_hold"] = refused(lambda: tool.freeze(cls.places(), "Unit Gate"))
        mover_file.write_bytes(kept)
        held["nothing_frozen"] = not (root / ct.RECORD_FILE).exists()
        # ---- the freeze, the held-out traces and the reduction
        cls.record = tool.freeze(cls.places(), "Unit Gate", cls.said.append, utc="2026-12-19T00:00:00Z", commit="c0ffee")
        held["twice"] = refused(lambda: tool.freeze(cls.places(), "Unit Gate"))
        held["mover_behind"] = refused(lambda: tool.mover(cls.places()))
        held["validate_behind"] = refused(lambda: tool.validate(cls.places()))
        study_file = root / ct.STUDY_FILE
        text = study_file.read_bytes()
        study_file.write_bytes(text.replace(b'"alerts": 5', b'"alerts": 9'))
        held["study_changed"] = refused(lambda: tool.run(cls.places()))
        study_file.write_bytes(text)
        held["reduce_without"] = refused(lambda: tool.reduce(cls.places()))
        with cls.answered():
            cls.read = tool.run(cls.places(), cls.said.append)
            launches = len(cls.counts["matched"])
            tool.run(cls.places(), cls.said.append)
            held["read_again"] = len(cls.counts["matched"]) != launches
        cls.metrics, cls.findings = tool.write_reduction(cls.places(), cls.said.append)
        out = root / ct.REDUCTION_DIR
        first = {name: (out / name).read_bytes() for name in (tool.METRICS_FILE, tool.FINDINGS_FILE, tool.NOTES_FILE)}
        tool.write_reduction(cls.places(), lambda text: None)
        held["same_bytes"] = all((out / name).read_bytes() == data for name, data in first.items())
        cls.after = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}

    @classmethod
    def tearDownClass(cls):
        cls.world.close()
        cls.temporary.cleanup()

    def test_the_flow_starts_before_both_freezes_on_a_checkout_that_holds_their_records(self):
        # Met on the Spark on 2026-12-18 by the gate of I-20: a copy that kept the record of a host was frozen before
        # its own freeze. What was left out here is what the two steps leave, and the freezes below were refused
        # and then made on the copy as on a tree that holds neither.
        self.assertEqual(self.left_out, list(PRODUCTS))
        self.assertIn("frozen", self.held["freeze_without_the_addendum"] or "")
        self.assertTrue((self.world.root / ct.RECORD_FILE).is_file())

    def test_the_controls_stand_behind_the_frozen_addendum_and_a_mover_that_holds(self):
        self.assertEqual(self.held["collected"], 0)
        self.assertIn("the addendum is not frozen", self.held["freeze_without_the_addendum"])
        self.assertIn("the controls are not frozen", self.held["run_without"])
        self.assertIn("mover.json is not on this host: python scripts/ws_controls.py mover",
                      self.held["freeze_without_the_mover"])
        self.assertIn("python scripts/ws_controls.py validate", self.held["freeze_without_validation"])
        self.assertIn("frozen by a named person", self.held["without_a_name"])
        self.assertIn("the control of a mover does not hold", self.held["mover_does_not_hold"])
        self.assertIn("send its record back", self.held["mover_does_not_hold"])
        self.assertTrue(self.held["nothing_frozen"])

    def test_the_control_of_a_mover_reads_three_members_under_both_arms_and_no_entry_of_a_set(self):
        made = self.moved
        self.assertEqual((made["schema"], made["label"], made["graded"]), (ct.MOVER_SCHEMA, "control", False))
        self.assertEqual(made["reading"]["verdict"], "holds")
        self.assertEqual(sorted(made["runs"]), sorted(ct.ARMS))
        self.assertEqual(self.counts["mover"], 1)
        request = self.double.read(self.out / "mover" / "request.json")
        self.assertEqual([item["target_path_m"] for item in request["links"]["movers"]],
                         [item["target_path_m"] for item in STUDY["mover"]["members"]])
        self.assertIsNone(request["links"]["pfa"])
        self.assertFalse(request["stand_in"])
        self.assertEqual(request["arms"][1]["flags"], ["--no-neural-mti"])
        self.assertNotIn("{checkpoint}", request["arms"][0]["flags"])
        self.assertIn("mover: HOLDS; with the stage on the detector evaluates path lengths of 57.3 to 72.0 m",
                      "\n".join(self.said))

    def test_every_threshold_is_formed_on_validation_negatives_before_the_freeze(self):
        made = self.validated
        self.assertIs(ct.check_run(made, "validation"), made)
        self.assertEqual(sorted(self.counts["matched"])[:4],
                         ["held_out/as_estimated/negatives", "held_out/as_estimated/positives",
                          "held_out/rx_drift/negatives", "held_out/rx_drift/positives"])
        self.assertEqual(len([name for name in self.counts["matched"] if name.startswith("validation/")]), 4)
        for region in ct.REGIONS:
            for condition in ("as_estimated", "rx_drift"):
                negatives = [line for line in made["lines"] if line["condition"] == condition and not line["label"]]
                for name in ct.MAPS:
                    point = made["thresholds"][region][condition][name]
                    self.assertEqual(point["negatives"], len(negatives))
                    self.assertEqual(point["allowed"], (5 * len(negatives)) // 128)
                    self.assertLessEqual(point["exceeding"], point["allowed"])
                    self.assertEqual(point["threshold"], sorted((line["scores"][region][name] for line in negatives),
                                                                reverse=True)[point["allowed"]])
        self.assertEqual(self.record["thresholds"], made["thresholds"])
        self.assertFalse(self.held["launched_again"], "a launch that has its record is never made twice")
        # The traces are those of the kept job, and nothing is written below it.
        request = self.double.read(self.out / "validation" / "as_estimated" / "positives" / "request.json")
        capture = request["argv"][request["argv"].index("--capture") + 1]
        self.assertTrue(capture.startswith(str(self.world.kept)))
        self.assertEqual(request["matched"], STUDY["matched"]["detector"])
        self.assertIn("--neural-mti", request["argv"])
        self.assertNotIn("--pfa", request["argv"])

    def test_the_record_is_written_once_with_its_seal_behind_the_seal_of_the_addendum(self):
        record = self.double.read(self.world.root / ct.RECORD_FILE)
        self.assertIs(ct.check_record(record), record)
        self.assertEqual(record, self.record)
        self.assertEqual(record["addendum_seal"], self.world.record["seal"]["sha256"])
        self.assertTrue(record["protocol_seal"].startswith("bbea9c4d8c3cad00"))
        self.assertEqual((record["frozen_by"], record["label"], record["graded"]), ("Unit Gate", "control", False))
        self.assertEqual(record["study"]["sha256"], cp.file_sha256(self.world.root / ct.STUDY_FILE))
        self.assertEqual(sorted(record["tools"]), sorted(STUDY["tools"]))
        self.assertEqual(record["mover"]["sha256"], self.moved["sha256"])
        self.assertIn("already exists: the controls are frozen once", self.held["twice"])
        self.assertIn("run before the freeze and bound by it", self.held["mover_behind"])
        self.assertIn("formed on validation entries before the freeze", self.held["validate_behind"])
        self.assertIn("nothing enters a control behind its freeze", self.held["study_changed"])
        self.assertIn("does not have the seal it names", refused(lambda: ct.check_record(dict(record, frozen_by="Another"))))

    def test_the_held_out_traces_of_the_unit_are_read_once_behind_the_freeze_and_nothing_is_thresholded_there(self):
        made, world = self.read, self.world
        self.assertIs(ct.check_run(made, "held_out", self.record["suppressor"]["checkpoint_sha256"]), made)
        self.assertEqual((made["controls_seal"], made["addendum_seal"]),
                         (self.record["seal"]["sha256"], self.record["addendum_seal"]))
        self.assertNotIn("thresholds", made)
        self.assertFalse(self.held["read_again"])
        job = world.host_dir() / "units" / self.double.SUPPRESSOR_UNIT / "job"
        request = self.double.read(self.out / "held_out" / "rx_drift" / "negatives" / "request.json")
        capture = request["argv"][request["argv"].index("--capture") + 1]
        self.assertTrue(capture.startswith(str(job)), "the held-out traces are those of the unit of the addendum")
        self.assertIn("is not on this host: python scripts/ws_controls.py run", self.held["reduce_without"])

    def test_the_step_adds_no_file_below_a_directory_of_the_addendum_or_of_a_kept_job(self):
        added = sorted(self.after - self.before)
        self.assertTrue(added)
        allowed = (ct.CONTROLS + "/", base.RUNS + "/" + self.out.name + "/")
        self.assertEqual([name for name in added if not name.startswith(allowed)], [])
        self.assertFalse(any(name.startswith(base.ADDENDUM + "/") for name in added))

    def test_the_reduction_states_both_maps_at_the_frozen_thresholds_and_is_formed_twice_alike(self):
        self.assertTrue(self.held["same_bytes"])
        metrics, findings = self.metrics, self.findings
        self.assertEqual((metrics["label"], metrics["graded"], metrics["mover"]["verdict"]), ("control", False, "holds"))
        self.assertEqual(findings["metrics_sha256"], ct.sha256_of(metrics))
        self.assertEqual(sorted(metrics["matched"]), ["held_out", "validation"])
        block = metrics["matched"]["held_out"]["whole"]["as_estimated"]
        self.assertEqual(block["thresholds"], {name: self.record["thresholds"]["whole"]["as_estimated"][name]["threshold"]
                                               for name in ct.MAPS})
        for name in ct.MAPS:
            counts = block["counts"][name]
            self.assertEqual(counts["target_present"], counts["target_absent"])
            self.assertGreater(counts["target_present"], 0)
        # The double lowers a target into the levels of its negatives behind the network, and leaves the drift alike.
        self.assertEqual(block["counts"]["before"]["detected"], block["counts"]["before"]["target_present"])
        self.assertEqual(block["counts"]["behind"]["detected"], 0)
        self.assertEqual(block["detected_share_behind_minus_before"]["difference"], -1.0)
        drift = metrics["matched"]["held_out"]["whole"]["rx_drift"]
        self.assertEqual(drift["detected_share_behind_minus_before"]["difference"], 0.0)
        self.assertEqual(len(findings["comparisons"]), 12)
        self.assertEqual(sum(item["primary"] for item in findings["comparisons"]), 6)
        text = (self.world.root / ct.REDUCTION_DIR / tool.NOTES_FILE).read_text(encoding="ascii")
        for head in ("## The control of a mover: the released checkpoint on a synthetic target",
                     "## The matched detector: one detector on the map before the network and on the map behind it",
                     "### held_out (behind the freeze)", "## What this does not say"):
            self.assertIn(head, text)
        self.assertIn("Verdict: **holds**", text)

    def test_the_gate_reads_the_records_of_the_tree_and_of_the_host_and_fails_a_reduction_that_was_changed(self):
        import study_controls as driver

        def drive(config, name):
            said = []
            status = driver.main(["--config", str(ROOT / config), "--output-dir",
                                  str(Path(self.temporary.name) / "runs" / name / driver.OUTPUT)],
                                 root=self.world.root, say=said.append, places=self.places())
            return status, "\n".join(said)

        status, said = drive("configs/integration/study_controls.json", "gate")
        self.assertEqual(status, 0, said)
        for text in ("PASS  I-21 tree seal_of_version_1:", "PASS  I-21 tree study:", "PASS  I-21 tree addendum_untouched:",
                     "PASS  I-21 record seal:", "PASS  I-21 record content: the control of a mover holds; 8 thresholds",
                     "PASS  I-21 collection mover:", "PASS  I-21 collection validation:", "PASS  I-21 collection held_out:",
                     "PASS  I-21 reduction same_bytes:", "study_controls: 4 of 4 cases passed"):
            self.assertIn(text, said)
        status, said = drive("configs/integration/study_controls_check.json", "check")
        self.assertEqual(status, 0, said)
        self.assertIn("the controls are frozen already", said)
        metrics = self.world.root / ct.REDUCTION_DIR / tool.METRICS_FILE
        kept = metrics.read_bytes()
        metrics.write_bytes(kept.replace(b'"graded": false', b'"graded": true', 1))
        try:
            status, said = drive("configs/integration/study_controls.json", "changed")
        finally:
            metrics.write_bytes(kept)
        self.assertEqual(status, 1)
        self.assertIn("FAIL  I-21 reduction same_bytes:", said)


if __name__ == "__main__":
    unittest.main()
