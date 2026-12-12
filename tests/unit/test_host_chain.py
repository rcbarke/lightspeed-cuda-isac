"""Unit gate of the short chain of a further host (implementation index I-12, Sprint 0.4): python tests/unit/test_host_chain.py

The rules of src/ocudu_cuda_isac/evaluation/host_chain.py and the tool scripts/host_chain.py on a
host that is a scratch directory and a table of answers. Nothing of this machine decides a case,
no GPU is asked and nothing is built:

  * a chain of five gates in which the third fails stops there and names it, the fourth is not
    started, and a second call resumes at the third;
  * an artifact that differs from the reference by one byte is refused before any replay;
  * a host profile whose PHY CPU set holds the core of its sensor is refused, and one that names
    CPU 24 on a host of 20 is refused with the count;
  * a reference logit of 8.8640 and a host logit of 8.8641 pass a tolerance of 1e-3 with their
    difference listed, and fail one of 1e-5;
  * the profile of the reference host states the values of the frozen configurations, so its
    overlay changes no key, and the profile of the station changes what its GPU makes other;
  * an overlay replaces a value and adds no key; a gate without a check, a gate named twice and a
    step that reads a gate it does not need are refused;
  * the tool: a carry follows what its runs name, is staged with its record and verifies on the
    further host; the copied fits are placed and never fitted; scores are compared by the bytes
    of their inputs; the engines of a host are written into the protocol draft without another
    byte of it changing; the verdict line of a sprint is written only behind a grade, under a
    note that says who wrote it; evidence is never overwritten.
"""

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import host_chain as hc  # noqa: E402
import host_chain as tool  # noqa: E402

PLAN16 = "0123456789abcdef"
SPARK = json.loads((ROOT / "configs/hosts/spark-ecf8.json").read_text())
STATION = json.loads((ROOT / "configs/hosts/ai-ran-foundry.json").read_text())
SHA = {name: (name * 64)[:64] for name in "abcdef"}


def gate(name, needs=(), **more):
    return dict({"id": name, "ticket": "S0.4", "title": f"the gate {name}", "holds_host": False, "needs": list(needs),
                 "steps": [{"label": f"the step of {name}", "log": name, "command": ["true"]}]}, **more)


def listing(gates):
    return {"schema": hc.LIST_SCHEMA, "index": hc.INDEX, "selector": hc.SELECTOR, "title": "a chain of a unit case",
            "tolerance": {"equal_input": 1e-3, "other_input": 0.05}, "gates": gates}


class Double(tool.Site):
    """A host that answers from a table: its name, its CPUs, the status of every command and what it launched."""

    def __init__(self, node, online, statuses=None, changed=()):
        self.name, self.cpus, self.statuses, self.dirty = node, online, dict(statuses or {}), list(changed)
        self.launched, self.held, self.ticks = [], [], 0

    def node(self):
        return self.name

    def online(self):
        return self.cpus

    def now(self):
        return "2026-12-12T08:00:00Z"

    def clock(self):
        self.ticks += 1
        return float(self.ticks)

    def python(self, root):
        return "python"

    def commit(self, root):
        return "c0ffee"

    def changed(self, root):
        return list(self.dirty)

    def run(self, command, log, env=None, timeout=None, cwd=None):
        words = [str(word) for word in command]
        self.launched.append(words)
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text(" ".join(words) + "\n")
        for key, status in self.statuses.items():
            if key in " ".join(words):
                return status(words) if callable(status) else status
        return 0

    def hold(self, root, run_id, log):
        self.held.append(run_id)
        return True

    def release(self, root, log):
        self.held.append("released")

    def preflight(self, paths=()):
        return {"host": {"hostname": self.name}}

    def compare_preflight(self, report, reference):
        return {"differences": [{"fact": "gpu", "here": "NVIDIA GB300", "reference": "NVIDIA GB10"}],
                "engines": {"rebuild": "all", "because": ["the GPU differs"]},
                "artifacts": {"refit": "none", "because": "a frozen artifact is copied"}}

    def freeze(self, root):
        return "torch==2.15.0\ntensorrt_cu13==11.5.0.63\nnumpy==2.3.0\n"

    def matrix_plan(self, root):
        return PLAN16


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, (dict, list)):
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    else:
        path.write_text(value)
    return path


class ProfileTests(unittest.TestCase):
    def test_the_profiles_of_the_tree_verify_on_their_hosts(self):
        self.assertEqual(hc.check_profile(SPARK, 20, "spark-ecf8")["role"], "reference")
        self.assertEqual(hc.check_profile(STATION, 72, "ai-ran-foundry")["gpu"]["cuda_architecture"], 103)
        with self.assertRaisesRegex(hc.HostChainError, "the profile is that of the host ai-ran-foundry, and this host is x"):
            hc.check_profile(STATION, 72, "x")
        with self.assertRaisesRegex(hc.HostChainError, "says that the host has 72 CPUs, and it has 20"):
            hc.check_profile(STATION, 20)

    def test_a_phy_cpu_set_that_holds_the_core_of_the_sensor_is_refused(self):
        profile = json.loads(json.dumps(SPARK))
        profile["cpus"]["sensor"] = "7"
        with self.assertRaisesRegex(hc.HostChainError, "the PHY CPU set 5-9,15-19 holds the core of its sensor, CPU 7"):
            hc.check_profile(profile)
        profile = json.loads(json.dumps(SPARK))
        profile["cpus"]["tools"] = "0-2,9-14"
        with self.assertRaisesRegex(hc.HostChainError, "holds a CPU of its tools, CPU 9"):
            hc.check_profile(profile)

    def test_a_cpu_that_the_host_does_not_have_is_refused_with_the_count(self):
        profile = json.loads(json.dumps(SPARK))
        profile["cpus"]["phy"] = "5-9,15-19,24"
        with self.assertRaisesRegex(hc.HostChainError, "the set phy names CPU 24 on a host of 20: its CPUs are 0 to 19"):
            hc.check_profile(profile)

    def test_a_profile_holds_no_address_and_no_path_outside_the_checkout(self):
        for name, value in (("pipe_dir", "/tmp/mps/pipe"), ("log_dir", "../mps/log")):
            profile = json.loads(json.dumps(STATION))
            profile["mps"][name] = value
            with self.assertRaisesRegex(hc.HostChainError, "is a path inside the checkout"):
                hc.check_profile(profile)
        profile = dict(STATION, address="10.0.0.2")
        with self.assertRaisesRegex(hc.HostChainError, "holds the field address, which it does not define"):
            hc.check_profile(profile)
        self.assertEqual(hc.parse_cpus("0-2, 10-14"), [0, 1, 2, 10, 11, 12, 13, 14])
        for text in ("", "a", "4-2", "1,1"):
            with self.assertRaises(hc.HostChainError):
                hc.parse_cpus(text)


class OverlayTests(unittest.TestCase):
    def overlays(self):
        chain = json.loads((ROOT / "experiments/infocom_ws/hosts/chain.json").read_text())
        return [(item["id"], step["overlay"]) for item in chain["gates"] for step in item["steps"] if "overlay" in step]

    def test_the_profile_of_the_reference_host_states_the_frozen_configurations(self):
        found = self.overlays()
        self.assertEqual([name for name, _ in found], ["sense-core", "two-clients", "gnb-of-record"])
        for name, item in found:
            frozen = json.loads((ROOT / item["of"]).read_text())
            made, changes = hc.overlay(frozen, item["set"], SPARK, lambda word: word)
            moved = [change for change in changes if "{" not in str(change["host"])]
            self.assertEqual(moved, [], name)
            # A key that takes a path of the run is the one thing that an overlay of the reference host sets.
            self.assertEqual({change["key"] for change in changes} - {"cells.0.sensor.run"}, set(), name)

    def test_the_profile_of_the_station_changes_what_its_gpu_and_its_protocol_entry_make_other(self):
        changed = {}
        for name, item in self.overlays():
            frozen = json.loads((ROOT / item["of"]).read_text())
            made, changes = hc.overlay(frozen, item["set"], STATION, lambda word: word.replace("{passed:sense-core}", "/run"))
            changed[name] = {change["key"]: (change["frozen"], change["host"]) for change in changes}
            self.assertEqual(set(made), set(frozen))
        self.assertEqual(changed["sense-core"], {"expect.cuda_architecture": (121, 103)})
        self.assertEqual(changed["two-clients"], {"expect.cuda_architecture": (121, 103)})
        self.assertEqual(changed["gnb-of-record"], {"sensor.engines_of": ("spark", "station"),
                                                    "cells.0.sensor.run": (None, "/run")})

    def test_an_overlay_replaces_a_value_and_adds_no_key(self):
        config = {"cpus": {"receiver": "5-9"}, "cells": [{"sensor": {"run": None}}]}
        made, changes = hc.overlay(config, {"cpus.receiver": "@cpus.phy", "cells.0.sensor.run": "x"}, STATION)
        self.assertEqual((made["cpus"]["receiver"], made["cells"][0]["sensor"]["run"]), ("5-9,15-19", "x"))
        self.assertEqual(config["cpus"]["receiver"], "5-9")
        self.assertEqual([change["key"] for change in changes], ["cells.0.sensor.run", "cpus.receiver"])
        for rules, words in (({"cpus.sensor": "4"}, "holds no cpus.sensor: an overlay replaces a value and adds no key"),
                             ({"cells.3.sensor.run": "x"}, "cells is a list of 1"),
                             ({"cpus.receiver": "@cpus.none"}, "holds no cpus.none")):
            with self.assertRaisesRegex(hc.HostChainError, words):
                hc.overlay(config, rules, STATION)


class ListTests(unittest.TestCase):
    def test_the_list_of_the_tree_verifies_and_names_the_gates_of_the_card_in_order(self):
        chain = hc.check_list(json.loads((ROOT / "experiments/infocom_ws/hosts/chain.json").read_text()))
        names = [item["id"] for item in chain["gates"]]
        self.assertEqual(names, ["carried", "environment", "receiver", "receiver-o3", "adapters", "core", "du", "decode",
                                 "parity", "sense-core", "two-clients", "matrix", "controls", "engines", "gnb",
                                 "gnb-of-record"])
        words = [word for item in chain["gates"] for step in item["steps"] for word in step.get("command", [])]
        # No gate script of a sprint is called: such a gate names the reference host in its verdict and reads
        # the verdict of the gate before it by that name. The tools and the accepted drivers are run as they are,
        # and no tool that fits a model is among them.
        self.assertFalse([word for word in words if "accept_s" in word or "train_" in word or word == "make"])
        self.assertTrue(json.dumps(chain).isascii())
        # The job of I-06 is run without its fits, whatever the directory holds.
        job = next(step for item in chain["gates"] if item["id"] == "matrix" for step in item["steps"] if step["log"] == "job")
        stages = [job["command"][index + 1] for index, word in enumerate(job["command"]) if word == "--stage"]
        self.assertEqual(stages, ["replay", "export", "score"])
        for item in chain["gates"]:
            for step in item["steps"]:
                for word in step.get("command", []):
                    if word.startswith(("scripts/", "tests/")):
                        self.assertTrue((ROOT / word).is_file(), word)
                if "overlay" in step:
                    self.assertTrue((ROOT / step["overlay"]["of"]).is_file())

    def test_what_closes_nothing_is_refused(self):
        hc.check_list(listing([gate("a"), gate("b", ["a"])]))
        cases = (
            ([gate("a"), gate("a")], "the gate a is named twice"),
            ([gate("a", steps=[])], "holds no step: a gate without a check closes nothing"),
            ([gate("a", ["b"]), gate("b")], "needs a gate that does not stand before it"),
            ([gate("a"), gate("b", steps=[{"label": "x", "log": "x", "command": ["ls", "{passed:a}"]}])],
             "reads the gate a, which the gate does not name under needs"),
            ([gate("a", steps=[{"label": "x", "log": "x", "command": ["ls", "{home}"]}])], "is no placeholder of a step"),
            ([gate("a", steps=[{"label": "x", "log": "x"}])], "is a command or an action of the tool"),
            ([gate("a", steps=[{"label": "x", "log": "x", "action": "train"}])], "is no action of the tool"),
            ([gate("a", steps=[{"label": "x", "log": "x", "command": ["true"], "optional": True}])],
             "holds optional steps alone"),
            ([gate("a", steps=[{"label": "x", "log": "x", "action": "verdict", "with": {"sprint": "3.6"}}])],
             "a verdict names the sprint, who reads its line and the reason"),
            ([gate("a", steps=[{"label": "x", "log": "x", "command": ["true"]}, {"label": "y", "log": "x", "command": ["true"]}])],
             "names one log for two steps"),
        )
        for gates, words in cases:
            with self.assertRaisesRegex(hc.HostChainError, words):
                hc.check_list(listing(gates))
        with self.assertRaisesRegex(hc.HostChainError, "declares the tolerances"):
            hc.check_list(dict(listing([gate("a")]), tolerance={"equal_input": 0.1, "other_input": 0.05}))


class ChainTests(unittest.TestCase):
    def test_a_chain_stops_at_the_gate_that_fails_and_a_second_call_resumes_there(self):
        gates = [gate(name) for name in "abcde"]
        started, fail = [], {"c"}

        def runner(item, number):
            started.append((item["id"], number))
            return {"passed": item["id"] not in fail, "reason": "said so"}

        said = []
        state, failed = hc.run_chain(gates, hc.new_state("h", "x"), runner, say=said.append)
        self.assertEqual((failed, started), ("c", [("a", 1), ("b", 1), ("c", 1)]))
        self.assertIn("host_chain: the chain stops at the gate c: said so", said)
        self.assertEqual(hc.first_open(gates, state), 2)
        self.assertEqual([line["verdict"] for line in hc.verdicts(gates, state)],
                         ["passed", "passed", "failed", "not started", "not started"])
        # The second call starts at the third gate. The two before it are not run again.
        fail.clear()
        del started[:]
        state, failed = hc.run_chain(gates, state, runner, say=said.append)
        self.assertEqual((failed, started), (None, [("c", 2), ("d", 1), ("e", 1)]))
        self.assertIn("host_chain: resuming at the gate c: 2 gate(s) before it passed", said)
        self.assertEqual([line["attempts"] for line in hc.verdicts(gates, state)], [1, 1, 2, 1, 1])
        # A third call runs nothing.
        del started[:]
        hc.run_chain(gates, state, runner, say=said.append)
        self.assertEqual(started, [])

    def test_a_gate_whose_definition_changed_has_not_passed_and_a_list_may_grow(self):
        gates = [gate(name) for name in "ab"]
        state, _ = hc.run_chain(gates, hc.new_state("h", "x"), lambda item, number: {"passed": True, "reason": ""},
                                say=lambda text: None)
        grown = gates + [gate("c")]
        self.assertEqual(hc.first_open(grown, state), 2)
        changed = [gates[0], dict(gates[1], title="another title")]
        self.assertEqual(hc.first_open(changed, state), 1)
        self.assertEqual(hc.verdicts(changed, state)[1]["verdict"], "changed since its last attempt")
        with self.assertRaisesRegex(hc.HostChainError, "the chain holds no gate z"):
            hc.run_chain(gates, state, None, through="z")

    def test_a_file_that_differs_by_one_byte_is_refused_before_any_replay(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            write(root / "results/runs/a/artifact/weights.bin", "0123456789")
            write(root / "results/runs/a/freeze.json", {"artifact": {"sha256": SHA["a"]}})
            files = {name: (path.stat().st_size, hc.digest(path))
                     for name, path in (("results/runs/a/artifact/weights.bin", root / "results/runs/a/artifact/weights.bin"),
                                        ("results/runs/a/freeze.json", root / "results/runs/a/freeze.json"))}
            manifest = hc.check_carry(hc.carry_manifest("ref", "c0ffee", files, {}, [], {}, "now"))
            self.assertEqual(hc.verify_files(root, manifest["files"]), [])
            (root / "results/runs/a/artifact/weights.bin").write_text("0123456780")
            self.assertEqual(hc.verify_files(root, manifest["files"]),
                             ["results/runs/a/artifact/weights.bin does not have the hash that the reference host recorded "
                              "for it"])
            (root / "results/runs/a/freeze.json").unlink()
            self.assertIn("results/runs/a/freeze.json is absent", hc.verify_files(root, manifest["files"]))
            with self.assertRaisesRegex(hc.HostChainError, "does not have the hash that it names"):
                hc.check_carry(dict(manifest, host="another"))

    def test_two_scores_are_compared_within_a_tolerance_and_a_difference_is_listed(self):
        reference, host = {"w/0": 8.8640, "w/1": -3.0}, {"w/0": 8.8641, "w/1": -3.0}
        found = hc.compare_scores(reference, host, 1e-3)
        self.assertTrue(found["passed"])
        self.assertEqual((found["largest"]["window"], found["beyond"]), ("w/0", 0))
        self.assertAlmostEqual(found["largest"]["difference"], 1.0e-4, places=9)
        found = hc.compare_scores(reference, host, 1e-5)
        self.assertFalse(found["passed"])
        self.assertEqual((found["beyond"], found["beyond_listed"][0]["reference"], found["beyond_listed"][0]["host"]),
                         (1, 8.8640, 8.8641))

    def test_an_artifact_off_the_stage_it_was_fitted_on_has_a_tolerance_of_its_own_on_other_bytes(self):
        declared = {"equal_input": 1e-3, "other_input": 0.05, "other_stage": 0.25}
        self.assertEqual(hc.tolerance_of(declared, "other_input", own_stage=False), ("other_stage", 0.25))
        self.assertEqual(hc.tolerance_of(declared, "other_input", own_stage=True), ("other_input", 0.05))
        self.assertEqual(hc.tolerance_of(declared, "equal_input", own_stage=False), ("equal_input", 1e-3))
        two = {"equal_input": 1e-3, "other_input": 0.05}
        self.assertEqual(hc.tolerance_of(two, "other_input", own_stage=False), ("other_input", 0.05))
        hc.check_tolerance(declared, "the list")
        hc.check_tolerance(two, "the list")
        for wrong in ({"equal_input": 1e-3, "other_input": 0.05, "other_stage": 0.01},
                      {"equal_input": 1e-3, "other_input": 0.05, "another": 1.0},
                      {"equal_input": 1e-3}):
            with self.assertRaisesRegex(hc.HostChainError, "declares the tolerances of a score"):
                hc.check_tolerance(wrong, "the list")
        # The first run on the station: 3.5626 there and 3.6696 here, on a stage the fit was not fitted on.
        found = hc.compare_scores({"w": 3.562633991241455}, {"w": 3.669564723968506}, 0.25)
        self.assertTrue(found["passed"])
        self.assertFalse(hc.compare_scores({"w": 3.562633991241455}, {"w": 3.669564723968506}, 0.05)["passed"])
        self.assertIsNone(found["flips_margin_largest"])

    def test_a_flip_is_listed_with_its_margin_and_fails_nothing_and_a_missing_window_fails(self):
        found = hc.compare_scores({"w/0": 1.004, "w/1": 5.0}, {"w/0": 0.998, "w/1": 5.0}, 0.05, threshold=1.0)
        self.assertTrue(found["passed"])
        self.assertEqual((found["flips"], found["flips_listed"][0]["window"]), (1, "w/0"))
        self.assertAlmostEqual(found["flips_listed"][0]["margin"], 0.002, places=9)
        found = hc.compare_scores({"w/0": 1.0, "w/1": 5.0}, {"w/0": 1.0}, 0.05)
        self.assertFalse(found["passed"])
        self.assertEqual(found["windows"], {"reference": 2, "host": 1, "joined": 1, "reference_alone": 1, "host_alone": 0})
        self.assertFalse(hc.compare_scores({}, {}, 0.05)["passed"])
        with self.assertRaisesRegex(hc.HostChainError, "declares a positive tolerance"):
            hc.compare_scores({}, {}, 0)

    def test_a_grade_of_a_driver_passes_with_every_case_and_a_closed_hardware_gate(self):
        grade = {"judgment": "pass", "cases": 3, "cases_passed": 3, "checks": 9, "checks_failed": 0,
                 "hardware_gate": "closed", "rehearsal": False}
        self.assertEqual(hc.grade_passed(grade), (True, "3 of 3 cases, 9 of 9 checks, judgment pass, hardware gate closed"))
        self.assertFalse(hc.grade_passed(dict(grade, hardware_gate="open: a rehearsal"))[0])
        self.assertTrue(hc.grade_passed(dict(grade, hardware_gate=None), "any")[0])
        self.assertFalse(hc.grade_passed(dict(grade, rehearsal=True))[0])
        self.assertFalse(hc.grade_passed(dict(grade, cases_passed=2))[0])
        self.assertFalse(hc.grade_passed({"judgment": "pass"})[0])

    def test_the_packages_of_two_environments_are_laid_side_by_side(self):
        found = hc.package_differences("torch==2.15.0\ntensorrt_cu13==11.5.0.63\nsionna @ file:///a\nonnx==1.2\n",
                                       "torch==2.15.0\ntensorrt-cu13==11.4.0\nsionna @ file:///b\npybind11==3\n")
        self.assertEqual(found["differ"], [{"package": "tensorrt-cu13", "here": "11.5.0.63", "reference": "11.4.0"}])
        self.assertEqual((found["here_alone"], found["reference_alone"]), (["onnx"], ["pybind11"]))


class Tree:
    """A reference host and a further host as two scratch checkouts, with what a carry reads of the first."""

    def __init__(self, scratch):
        self.scratch = Path(scratch)
        self.reference, self.station = self.scratch / "reference" / "checkout", self.scratch / "station" / "checkout"
        for root in (self.reference, self.station):
            for name in ("configs/hosts/spark-ecf8.json", "configs/hosts/ai-ran-foundry.json",
                         "configs/integration/sense_core.json"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / name, root / name)
            write(root / tool.CONTROLS_STUDY, {"job_of": {"plan_sha256_16": PLAN16}})
            write(root / tool.PROTOCOL, self.protocol())
        self.fill_reference()

    def protocol(self):
        text = (ROOT / tool.PROTOCOL).read_text()
        start = text.index('  "artifacts": [')
        end = text.index("  ],", start)
        artifacts = [{"id": "ws-20-cnn-o3-s1", "built_in": "I-06", "sha256": SHA["a"]},
                     {"id": "ws-20-dd-p8-o3", "built_in": "I-06.5", "sha256": SHA["b"]},
                     {"id": "ws-20-templates-o3", "built_in": "I-06.5", "sha256": SHA["c"]}]
        text = text[:start] + '  "artifacts": [\n' + ",\n".join("    " + json.dumps(item) for item in artifacts) + "\n" + text[end:]
        # The draft of a test tree holds no engines of the station, whatever the draft of this tree holds by now.
        slot = text.index('    "station": [', text.index('"engines": {'))
        none = '    "station": []'
        return text[:slot] + none + text[slot + len(none) if text.startswith(none, slot) else text.index("\n    ]", slot) + 6:]

    def fill_reference(self):
        root = self.reference
        runs = root / "results/runs"
        write(runs / "s36-ref-1/summary.txt", "PASS  x\nSprint 3.6: ACCEPTED on this DGX Spark. Next\n")
        write(runs / "s36-ref-1/sense_core/manifest.json", {"s35_run": str(runs / "s35-ref-1")})
        write(runs / "s36-ref-1/sense_core/grade.json", {"judgment": "pass"})
        write(runs / "s35-ref-1/summary.txt", "Sprint 3.5: ACCEPTED on this DGX Spark\n")
        write(runs / "s35-ref-1/cusense_frontend/recover.json", {"freeze": "freeze.json"})
        write(runs / "s35-ref-1/cusense_frontend/adapter-receipt.json", {"executables": {"obs_tail": {"sha256": SHA["f"]}}})
        write(runs / "s35-ref-1/cusense_frontend/manifest.json",
              {"s34_run": str(runs / "s34-ref-1"), "episodes": str(root / "data/episodes/demo-set-1/entries/e0"),
               "tool": str(root / "build/ocudu-adapter-o3/observer/pilot_ls"), "gone": str(runs / "s99-gone/x")})
        write(runs / "s34-ref-1/presence_head/head.json", {"weights": [1, 2]})
        write(runs / "s34-ref-1/summary.txt", "Sprint 3.4: ACCEPTED\n")
        write(runs / "s34-ref-1/unit-tests.log", "a log\n")
        write(runs / "s22-ref-1/summary.txt", "Sprint 2.2: ACCEPTED on this DGX Spark\n")
        write(runs / "s22-ref-1/episode_pair/reference_pair/store/manifest.json",
              {"grants": {"g": {"x": {"path": str(runs / "s21-ref-1/grant_fixture/g/store/x.npy")}}}})
        write(runs / "s21-ref-1/grant_fixture/g/store/x.npy", "grid")
        write(runs / "s21-ref-1/grant_fixture/other/store/x.npy", "another grid")
        write(runs / "s21-ref-1/unrelated/big.bin", "not named by any record")
        (root / "data/episodes/demo-set-1/entries/e0").mkdir(parents=True)
        cell = runs / f"i06-matrix-{PLAN16}" / "demo_20mhz"
        write(cell.parent / "job.json", {"plan": {"mode": "matrix", "sha256": PLAN16 + "0" * 48, "cells": {"demo_20mhz": {}}}})
        samples = {"cusense_like": {"o0": {"validation": {"file": "samples/cusense_like/o0/validation.jsonl",
                                                          "files": {"validation.jsonl": SHA["d"]}}},
                                    "o3": {"validation": {"file": "samples/cusense_like/o3/validation.jsonl",
                                                          "files": {"validation.jsonl": SHA["e"]}}}},
                   "delay_doppler": {"o3": {"validation": {"file": "x", "files": {"validation.jsonl": SHA["e"]}}}}}
        write(cell / "replay.json", {"reference_entry": "results/runs/s22-ref-1/episode_pair/reference_pair/store",
                                     "samples": samples})
        fit = {"id": "ws-20-cnn-o3-s1", "chain": "cusense_like", "arm": "o3", "trained_on": "o3_executed", "seed": 1,
               "directory": "fits/cusense_like/o3/seed-1", "artifact_sha256": SHA["a"], "threshold": {"logit": 1.0}}
        write(cell / "fits.json", {"fits": [fit]})
        write(cell / "fits/cusense_like/o3/seed-1/freeze.json", {"artifact": {"sha256": SHA["a"]}})
        write(cell / "fits/cusense_like/o3/seed-1/artifact/weights.bin", "weights")
        write(cell / "fits/cusense_like/o3/seed-1.log", "a log of the fit")
        write(cell / "scores/cusense_like/o3/seed-1.json",
              {"artifact_sha256": SHA["a"], "tested": {"o0": {"windows": ["e/0", "e/1"], "logits": [2.0, -2.0]},
                                                       "o3": {"windows": ["e/0", "e/1"], "logits": [1.004, -2.0]}}})
        for name in ("runtime_parity.json", "domain_matrix.json", "split.json"):
            write(cell / name, {})
        write(cell / "model_registry.json", {"artifacts": [{"id": "ws-20-cnn-o3-s1", "artifact_sha256": SHA["a"]}]})
        cell = runs / "i06-controls-feedface" / "demo_20mhz"
        write(cell.parent / "job.json", {"plan": {"mode": "matrix", "source": {"plan_sha256": PLAN16 + "0" * 48},
                                                  "cells": {"demo_20mhz": {}}}})
        head = {"id": "ws-20-dd-p8-o3", "chain": "delay_doppler", "window": "p8", "arm": "o3", "trained_on": "o3_executed",
                "directory": "fits/p8/o3/head", "artifact_sha256": SHA["b"], "threshold": {"logit": 0.0}}
        write(cell / "heads.json", {"fits": [head]})
        write(cell / "fits/p8/o3/head/freeze.json", {"artifact": {"sha256": SHA["b"]}})
        write(cell / "scores/delay_doppler/p8/o3.json",
              {"artifact_sha256": SHA["b"], "tested": {"o3": {"windows": ["e/0"], "logits": [0.5]}}})
        write(cell / "control.json", {"arms": {"o3": {"templates_sha256": SHA["c"], "directory": "templates/o3",
                                                      "scores": {"file": "scores/control/o3.json"}}}})
        write(cell / "scores/control/o3.json", {"windows": ["e/0", "e/1"], "nearest": ["s0", "s1"],
                                                "statistics": {"template_delay": [10.0, 20.0]}})
        write(cell / "templates/o3/templates.json", {"sha256": SHA["c"]})
        for name in ("scores.json", "stage_controls.json", "stage_fidelity.json", "fit_spread.json"):
            write(cell / name, {})
        write(cell / "controls_registry.json", {"heads": [{"id": "ws-20-dd-p8-o3", "artifact_sha256": SHA["b"]}],
                                                "templates": [{"id": "ws-20-templates-o3", "sha256": SHA["c"]}]})

    def carry(self):
        site = Double("spark-ecf8", 20)
        said = []
        out = tool.make_carry(self.reference, site, SPARK, say=said.append)
        return out, said

    def send(self, out):
        """What the one rsync command does: the staged tree into the checkout of the further host."""
        shutil.copytree(out / "tree", self.station, dirs_exist_ok=True)
        (self.station / "data/episodes/demo-set-1").mkdir(parents=True, exist_ok=True)

    def link(self):
        """The reference host is gone from this machine, and its path is a link to the checkout of the further host."""
        shutil.move(str(self.reference), str(self.scratch / "moved-away"))
        self.reference.symlink_to(self.station, target_is_directory=True)

    def chain(self, gates, site=None, **more):
        site = site or Double("ai-ran-foundry", 72)
        return tool.Chain(self.station, site, STATION, hc.check_list(listing(gates)),
                          tool.chain_directory(self.station, "ai-ran-foundry"), say=lambda text: None, **more), site


CARRIED = {"id": "carried", "ticket": "S0.4", "title": "the carry", "holds_host": False,
           "steps": [{"label": "the carry", "log": "carried", "action": "carried"},
                     {"label": "the facts", "log": "facts", "action": "facts"}]}


class CarryTests(unittest.TestCase):
    def test_a_carry_follows_what_its_runs_name_and_leaves_out_what_a_host_builds(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree = Tree(scratch)
            out, said = tree.carry()
            manifest = hc.check_carry(json.loads((out / "carry.json").read_text()))
            names = set(manifest["files"])
            # The Sprint 3.5 run whole, the run it names whole, and of the two others the directory of the driver
            # that a record names, with the files that lie directly in the run.
            for name in ("results/runs/s35-ref-1/cusense_frontend/recover.json", "results/runs/s34-ref-1/presence_head/head.json",
                         "results/runs/s34-ref-1/unit-tests.log", "results/runs/s22-ref-1/summary.txt",
                         "results/runs/s22-ref-1/episode_pair/reference_pair/store/manifest.json",
                         "results/runs/s21-ref-1/grant_fixture/g/store/x.npy",
                         "results/runs/s21-ref-1/grant_fixture/other/store/x.npy"):
                self.assertIn(name, names)
            self.assertNotIn("results/runs/s21-ref-1/unrelated/big.bin", names)
            self.assertFalse(any(name.startswith(("build/", "data/", "isac/")) for name in names))
            # The two kept jobs lie under the carry, not at the place of the jobs of the further host, without a log.
            reference = f"results/runs/{out.name}/reference"
            self.assertIn(f"{reference}/i06-matrix-{PLAN16}/demo_20mhz/fits/cusense_like/o3/seed-1/freeze.json", names)
            self.assertIn(f"{reference}/i06-controls-feedface/demo_20mhz/templates/o3/templates.json", names)
            self.assertIn(f"{reference}/host/pip-freeze.txt", names)
            self.assertFalse(any(name.endswith(".log") and "/reference/" in name for name in names))
            self.assertFalse(any(name.startswith(f"results/runs/i06-matrix-{PLAN16}/") for name in names))
            self.assertEqual(manifest["recorded_roots"], [str(tree.reference)])
            self.assertEqual(manifest["reference"]["data_sets"], ["data/episodes/demo-set-1"])
            self.assertEqual(manifest["reference"]["absent"], ["results/runs/s99-gone/x"])
            # The receipt of a build of the reference host is not handed on: it binds the bytes of that host.
            self.assertEqual(manifest["reference"]["left_out"], ["results/runs/s35-ref-1/cusense_frontend/adapter-receipt.json"])
            self.assertNotIn("results/runs/s35-ref-1/cusense_frontend/adapter-receipt.json", names)
            self.assertEqual(manifest["keys"]["reference_run.demo_20mhz"], "results/runs/s22-ref-1")
            self.assertEqual(manifest["keys"]["s35_run"], "results/runs/s35-ref-1")
            # The staged tree is the record: it verifies as it stands, and the command that sends it is said.
            self.assertEqual(hc.verify_files(out / "tree", manifest["files"]), [])
            self.assertTrue(any("rsync -aH" in line and f"{out.name}/tree/" in line for line in said))
            with self.assertRaisesRegex(hc.HostChainError, "a carry is made on the reference host"):
                tool.make_carry(tree.reference, Double("ai-ran-foundry", 72), STATION)
            with self.assertRaisesRegex(hc.HostChainError, "more than the 1e-09 GB that --limit-gb allows"):
                tool.make_carry(tree.reference, Double("spark-ecf8", 20), SPARK, output=tree.scratch / "small",
                                limit_gb=1e-9, say=lambda text: None)
            self.assertFalse((tree.scratch / "small").exists())

    def test_the_further_host_verifies_the_carry_before_anything_else(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree = Tree(scratch)
            out, _ = tree.carry()
            tree.send(out)
            chain, site = tree.chain([CARRIED])
            failed, record = chain.run()
            # The records name the checkout of the reference host by its path, which is not this checkout yet.
            self.assertEqual(failed, "carried")
            reason = chain.state["gates"]["carried"]["attempts"][0]["reason"]
            self.assertIn(f"sudo ln -s {tree.station} {tree.reference}", reason)
            self.assertFalse(record["passed"])
            tree.link()
            failed, record = chain.run()
            self.assertIsNone(failed)
            self.assertTrue(record["passed"])
            self.assertEqual(record["carried"]["artifacts_by_protocol"], 3)
            self.assertEqual(record["differences"]["preflight"][0]["fact"], "gpu")
            self.assertEqual(record["evidence"], "this host may produce evidence: every gate of its list has passed")
            self.assertEqual(site.launched, [])

    def test_one_changed_byte_of_a_copied_artifact_stops_the_chain_at_its_first_gate(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree = Tree(scratch)
            out, _ = tree.carry()
            tree.send(out)
            tree.link()
            weights = (tree.station / "results/runs" / out.name / "reference" / f"i06-matrix-{PLAN16}"
                       / "demo_20mhz/fits/cusense_like/o3/seed-1/artifact/weights.bin")
            weights.write_text("weightz")
            later = gate("replay", ["carried"])
            chain, site = tree.chain([CARRIED, later])
            failed, record = chain.run()
            self.assertEqual(failed, "carried")
            self.assertIn("artifact/weights.bin does not have the hash that the reference host recorded for it",
                          chain.state["gates"]["carried"]["attempts"][0]["reason"])
            self.assertEqual(site.launched, [])
            self.assertEqual(record["first_open"], "carried")

    def test_an_artifact_that_the_protocol_draft_names_otherwise_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree = Tree(scratch)
            out, _ = tree.carry()
            tree.send(out)
            tree.link()
            path = tree.station / tool.PROTOCOL
            path.write_text(path.read_text().replace(SHA["b"], SHA["f"]))
            chain, _ = tree.chain([CARRIED])
            failed, _ = chain.run()
            self.assertEqual(failed, "carried")
            self.assertIn("1 of 3 artifacts of the protocol draft are absent from the carry or have another hash there: "
                          "ws-20-dd-p8-o3", chain.state["gates"]["carried"]["attempts"][0]["reason"])


class ToolTests(unittest.TestCase):
    def ready(self, scratch):
        tree = Tree(scratch)
        out, _ = tree.carry()
        tree.send(out)
        tree.link()
        return tree, out

    def test_a_command_gate_runs_its_steps_on_an_overlay_and_reads_the_grade_of_its_driver(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, _ = self.ready(scratch)

            def driver(words):
                where = Path(words[words.index("--output-dir") + 1])
                grade = {"judgment": "pass", "cases": 2, "cases_passed": 2, "checks": 5, "checks_failed": 0,
                         "hardware_gate": "closed", "rehearsal": False}
                write(where / "grade.json", grade)
                write(where / "grade.txt", "PASS  S3.6 core device: cuda\nNOTE  S3.6 recorded\n")
                return 0

            core = {"id": "sense-core", "ticket": "S3.6", "title": "the core", "holds_host": True, "needs": ["carried"],
                    "steps": [{"label": "the driver", "log": "sense-core", "grade": "{gate}/sense_core/grade.json",
                               "command": ["{python}", "tests/integration/sense_core.py", "--config", "{overlay:sense_core}",
                                           "--s35-run", "{carried:s35_run}", "--output-dir", "{gate}/sense_core"],
                               "overlay": {"of": "configs/integration/sense_core.json", "name": "sense_core",
                                           "set": {"expect.cuda_architecture": "@gpu.cuda_architecture"}}},
                              {"label": "the verdict", "log": "verdict", "action": "verdict",
                               "with": {"sprint": "3.6", "reads": "the driver of Sprint 4.1", "reason": "its gate closes on "
                                        "no other GPU."}}]}
            chain, site = tree.chain([CARRIED, core], Double("ai-ran-foundry", 72, {"sense_core.py": driver}))
            failed, record = chain.run()
            self.assertIsNone(failed)
            attempt = tree.station / "results/runs/i12-chain-ai-ran-foundry/gates/sense-core.1"
            command = site.launched[0]
            self.assertEqual(command[:2], ["python", "tests/integration/sense_core.py"])
            self.assertEqual(command[command.index("--s35-run") + 1], str(tree.station / "results/runs/s35-ref-1"))
            overlay = json.loads(Path(command[command.index("--config") + 1]).read_text())
            frozen = json.loads((ROOT / "configs/integration/sense_core.json").read_text())
            self.assertEqual((overlay["expect"]["cuda_architecture"], frozen["expect"]["cuda_architecture"]), (103, 121))
            # The keys stand in the order of the frozen file, at every depth: a driver may read an order as declared.
            def order(value):
                return [(key, order(item)) for key, item in value.items()] if isinstance(value, dict) else None
            self.assertEqual(order(overlay), order(frozen))
            self.assertEqual(json.loads((tree.station / "configs/integration/sense_core.json").read_text()), frozen)
            self.assertEqual(record["overlays"][0]["changes"],
                             [{"key": "expect.cuda_architecture", "frozen": 121, "host": 103}])
            self.assertEqual(site.held, ["i12-chain-ai-ran-foundry-sense-core", "released"])
            # The verdict line stands behind the lines of the driver and under a note that says who wrote it.
            summary = (attempt / "summary.txt").read_text().splitlines()
            self.assertEqual(summary[-1], "Sprint 3.6: ACCEPTED on this DGX Spark")
            self.assertIn("written here by scripts/host_chain.py and not by the gate script", summary[-2])
            self.assertIn("The host is ai-ran-foundry, NVIDIA GB300; it is no DGX Spark", summary[-2])
            self.assertIn("PASS  S3.6 core device: cuda", summary)
            self.assertNotIn("\nFAIL  ", "\n" + "\n".join(summary))
            self.assertEqual(record["verdict_lines"][0]["written_by"], "scripts/host_chain.py")
            self.assertEqual((record["rebuilt"], record["passed"]), ([], True))

    def test_no_verdict_is_written_without_a_grade_and_a_failed_grade_stops_the_gate(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, _ = self.ready(scratch)
            verdict = {"label": "the verdict", "log": "verdict", "action": "verdict",
                       "with": {"sprint": "3.6", "reads": "x", "reason": "y."}}
            chain, _ = tree.chain([CARRIED, gate("bare", ["carried"], steps=[verdict])])
            failed, _ = chain.run()
            self.assertEqual(failed, "bare")
            self.assertIn("left no grade without a failed line: no verdict is written",
                          chain.state["gates"]["bare"]["attempts"][0]["reason"])
            self.assertFalse((tree.station / "results/runs/i12-chain-ai-ran-foundry/gates/bare.1/summary.txt").exists())

            def driver(words):
                where = Path(words[words.index("--output-dir") + 1])
                write(where / "grade.json", {"judgment": "fail", "cases": 2, "cases_passed": 1, "checks": 5,
                                             "checks_failed": 1, "hardware_gate": "closed",
                                             "results": [{"case": "core", "check": "device", "passed": False,
                                                          "detail": "CUDA architecture 103 (expected 121)"}]})
                return 1
            step = {"label": "the driver", "log": "driver", "grade": "{gate}/out/grade.json",
                    "command": ["drive", "--output-dir", "{gate}/out"], "accept_status": [0, 1]}
            chain, _ = tree.chain([CARRIED, gate("graded", ["carried"], steps=[step, verdict])],
                                  Double("ai-ran-foundry", 72, {"drive": driver}))
            failed, _ = chain.run()
            self.assertEqual(failed, "graded")
            self.assertIn("1 of 2 cases, 4 of 5 checks, judgment fail, hardware gate closed; core device: CUDA "
                          "architecture 103 (expected 121)", chain.state["gates"]["graded"]["attempts"][0]["reason"])

    def test_a_failed_gate_is_run_again_in_a_new_directory_and_an_optional_step_decides_nothing(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, _ = self.ready(scratch)
            statuses = {"build-it": 3, "stop-it": 1}
            steps = [{"label": "build", "log": "build", "command": ["build-it", "--jobs", "{jobs}"]},
                     {"label": "stop", "log": "stop", "command": ["stop-it"], "optional": True}]
            gates = [CARRIED, gate("receiver", ["carried"], steps=steps, rebuilds=["the receiver"]), gate("after", ["receiver"])]
            chain, site = tree.chain(gates, Double("ai-ran-foundry", 72, statuses), jobs=12)
            failed, record = chain.run()
            self.assertEqual(failed, "receiver")
            self.assertEqual(site.launched, [["build-it", "--jobs", "12"]])
            self.assertEqual(record["first_open"], "receiver")
            self.assertIn("this host produces no evidence yet: the gate receiver has not passed", record["evidence"])
            del statuses["build-it"]
            # A second tool, as a second call of the command is: it reads the state that the first one kept.
            chain, site = tree.chain(gates, Double("ai-ran-foundry", 72, statuses), jobs=12)
            failed, record = chain.run()
            self.assertIsNone(failed)
            self.assertEqual(site.launched, [["build-it", "--jobs", "12"], ["stop-it"], ["true"]])
            directory = tree.station / "results/runs/i12-chain-ai-ran-foundry/gates"
            self.assertEqual(sorted(path.name for path in directory.iterdir()),
                             ["after.1", "carried.1", "receiver.1", "receiver.2"])
            self.assertEqual(record["rebuilt"], ["the receiver"])
            lines = {line["id"]: line for line in record["gates"]}
            self.assertEqual((lines["receiver"]["attempts"], lines["receiver"]["attempt"], lines["carried"]["attempts"]),
                             (2, 2, 1))
            attempt = json.loads((directory / "receiver.2/attempt.json").read_text())
            self.assertIn("ended with status 1, which is recorded and decides nothing", attempt["steps"][1]["said"])

    def test_a_chain_runs_on_a_committed_tree_unless_it_is_a_trial(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, _ = self.ready(scratch)
            site = Double("ai-ran-foundry", 72, changed=[" M experiments/infocom_ws/protocol.json"])
            chain, _ = tree.chain([CARRIED], site)
            with self.assertRaisesRegex(hc.HostChainError, "1 uncommitted change.*a chain runs on a committed tree"):
                chain.run()
            chain, _ = tree.chain([CARRIED], site, trial=True)
            failed, record = chain.run()
            self.assertIsNone(failed)
            self.assertEqual(record["trial"], ["carried"])

    def test_the_copied_fits_are_placed_whole_and_a_fit_that_is_not_whole_is_refused(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, out = self.ready(scratch)
            place = {"label": "place", "log": "place", "action": "place",
                     "with": {"job": "matrix", "trees": ["fits"], "files": ["fits.json"]}}
            chain, site = tree.chain([CARRIED, gate("matrix", ["carried"], steps=[place])])
            failed, _ = chain.run()
            self.assertIsNone(failed)
            job = tree.station / f"results/runs/i06-matrix-{PLAN16}"
            self.assertEqual(sorted(str(path.relative_to(job)) for path in job.rglob("*") if path.is_file()),
                             ["demo_20mhz/fits.json", "demo_20mhz/fits/cusense_like/o3/seed-1/artifact/weights.bin",
                              "demo_20mhz/fits/cusense_like/o3/seed-1/freeze.json"])
            # Another plan on this host than the one whose fits were copied is refused before a file is placed.
            shutil.rmtree(job)
            site.matrix_plan = lambda root: "f" * 16
            chain, _ = tree.chain([CARRIED, gate("matrix", ["carried"], steps=[dict(place, label="place again")])], site)
            failed, _ = chain.run()
            self.assertEqual(failed, "matrix")
            self.assertIn("resolve the job of I-06 as the plan ffffffffffffffff, and the carry holds the fits of the plan "
                          f"{PLAN16}", chain.state["gates"]["matrix"]["attempts"][-1]["reason"])
            self.assertFalse(job.exists())

    def test_a_placed_file_is_never_replaced_and_a_missing_frozen_record_would_be_a_fit(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, out = self.ready(scratch)
            job = tree.station / f"results/runs/i06-matrix-{PLAN16}"
            write(job / "demo_20mhz/fits.json", {"fits": []})
            place = {"label": "place", "log": "place", "action": "place",
                     "with": {"job": "matrix", "trees": ["fits"], "files": ["fits.json"]}}
            chain, _ = tree.chain([CARRIED, gate("matrix", ["carried"], steps=[place])])
            failed, _ = chain.run()
            self.assertEqual(failed, "matrix")
            self.assertIn("fits.json exists with other bytes than the carry holds",
                          chain.state["gates"]["matrix"]["attempts"][0]["reason"])
            # The controls: a head whose frozen record is not in the job would be fitted by the tool of the job.
            into = "{chain}/jobs/i06-controls"
            heads = {"label": "heads", "log": "heads", "action": "place",
                     "with": {"job": "controls", "into": into, "trees": ["templates"], "files": []}}
            chain, _ = tree.chain([CARRIED, gate("controls", ["carried"], steps=[heads])])
            failed, _ = chain.run()
            self.assertEqual(failed, "controls")
            self.assertIn("1 frozen fit(s) are not whole", chain.state["gates"]["controls"]["attempts"][0]["reason"])

    def score_gate(self, tree, logits, files, tolerance=None):
        job = tree.station / f"results/runs/i06-matrix-{PLAN16}/demo_20mhz"
        carry = next((tree.station / "results/runs").glob("i12-carry-*"))
        samples = json.loads((carry / "reference" / f"i06-matrix-{PLAN16}" / "demo_20mhz" / "replay.json").read_text())["samples"]
        samples["cusense_like"]["o3"]["validation"]["files"] = files
        write(job / "replay.json", {"samples": samples})
        write(job / "scores/cusense_like/o3/seed-1.json",
              {"artifact_sha256": SHA["a"], "tested": {"o0": {"windows": ["e/0", "e/1"], "logits": [2.0, -2.0]},
                                                       "o3": {"windows": ["e/0", "e/1"], "logits": logits}}})
        step = {"label": "scores", "log": "matrix", "action": "scores", "with": {"job": "matrix"}}
        if tolerance:
            step["with"]["tolerance"] = tolerance
        chain, _ = tree.chain([CARRIED, gate("matrix", ["carried"], steps=[step])])
        failed, record = chain.run()
        scores = json.loads((tree.station / "results/runs/i12-chain-ai-ran-foundry/gates/matrix.1/matrix-host_scores.json")
                            .read_text())
        return failed, record, scores, chain

    def test_scores_are_compared_by_the_bytes_of_their_inputs_and_a_flip_is_listed(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, _ = self.ready(scratch)
            # The executed stage was formed by the receiver of this host: other bytes, the wider tolerance, one flip.
            failed, record, scores, _ = self.score_gate(tree, [0.998, -2.01], {"validation.jsonl": SHA["f"]})
            self.assertIsNone(failed)
            rows = {row["tested_on"]: row for row in scores["rows"]}
            self.assertEqual((rows["o0"]["input"], rows["o3"]["input"]), ("equal_input", "other_input"))
            self.assertEqual((rows["o0"]["comparison"]["tolerance"], rows["o3"]["comparison"]["tolerance"]), (0.001, 0.05))
            self.assertEqual(rows["o3"]["comparison"]["flips_listed"][0]["window"], "e/0")
            self.assertIsNone(rows["o0"]["comparison"]["threshold"])
            self.assertEqual(scores["counts"], {"rows": 2, "passed": 2, "windows": 4, "beyond": 0, "flips": 1,
                                                "flips_margin_largest": scores["counts"]["flips_margin_largest"],
                                                "other_stage": 0, "equal_input": 1, "other_input": 1})
            self.assertGreater(scores["counts"]["flips_margin_largest"], 0)
            self.assertEqual(record["scores"]["matrix"]["flips"], 1)
            self.assertFalse(scores["graded"])

    def test_a_score_beyond_the_tolerance_of_equal_bytes_fails_its_row(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, _ = self.ready(scratch)
            failed, _, scores, chain = self.score_gate(tree, [1.014, -2.0], {"validation.jsonl": SHA["e"]})
            self.assertEqual(failed, "matrix")
            self.assertEqual(scores["failed"], ["demo_20mhz/ws-20-cnn-o3-s1/o3"])
            self.assertIn("1 beyond the tolerance", chain.state["gates"]["matrix"]["attempts"][0]["reason"])

    def test_the_heads_and_the_templates_are_scored_beside_those_of_the_reference_host(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, out = self.ready(scratch)
            job = tree.station / f"results/runs/i06-matrix-{PLAN16}/demo_20mhz"
            reference = tree.station / "results/runs" / out.name / "reference" / f"i06-matrix-{PLAN16}/demo_20mhz"
            shutil.copy(reference / "replay.json", write(job / "replay.json", {}))
            controls = tree.station / "results/runs/i12-chain-ai-ran-foundry/jobs/i06-controls/demo_20mhz"
            write(controls / "scores/delay_doppler/p8/o3.json",
                  {"artifact_sha256": SHA["b"], "tested": {"o3": {"windows": ["e/0"], "logits": [0.5]}}})
            site = Double("ai-ran-foundry", 72)
            asked = []

            def template_scores(samples, templates, sha256):
                asked.append((str(Path(samples).relative_to(tree.station)), Path(templates).name, sha256))
                return ["e/0", "e/1"], {"template_delay": [10.001, 20.0]}, ["s0", "s0"]
            site.template_scores = template_scores
            steps = [{"label": "heads", "log": "heads", "action": "scores",
                      "with": {"job": "controls", "host_job": "{chain}/jobs/i06-controls"}},
                     {"label": "templates", "log": "templates", "action": "scores", "with": {"job": "templates"}}]
            chain, _ = tree.chain([CARRIED, gate("controls", ["carried"], steps=steps)], site)
            failed, record = chain.run()
            self.assertIsNone(failed)
            self.assertEqual(asked, [(f"results/runs/i06-matrix-{PLAN16}/demo_20mhz/samples/cusense_like/o3/validation.jsonl",
                                      "o3", SHA["c"])])
            directory = tree.station / "results/runs/i12-chain-ai-ran-foundry/gates/controls.1"
            heads = json.loads((directory / "heads-host_scores.json").read_text())
            self.assertEqual((heads["rows"][0]["id"], heads["rows"][0]["window"], heads["rows"][0]["comparison"]["threshold"]),
                             ("demo_20mhz/ws-20-dd-p8-o3/o3", "p8", 0.0))
            templates = json.loads((directory / "templates-host_scores.json").read_text())
            row = templates["rows"][0]
            self.assertEqual((row["id"], row["nearest_agree"]), ("demo_20mhz/templates/o3/template_delay",
                                                                 {"windows": 2, "agree": 1}))
            # A statistic is compared by its logarithm: 10.001 against 10.0 is one part in ten thousand.
            self.assertAlmostEqual(row["comparison"]["largest"]["difference"], 1e-4, places=6)
            self.assertEqual(set(record["scores"]), {"controls", "templates"})

    def test_a_statistic_of_the_templates_may_declare_its_own_tolerance_on_the_windows_of_this_receiver(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, out = self.ready(scratch)
            job = tree.station / f"results/runs/i06-matrix-{PLAN16}/demo_20mhz"
            reference = tree.station / "results/runs" / out.name / "reference" / f"i06-matrix-{PLAN16}/demo_20mhz"
            replay = json.loads((reference / "replay.json").read_text())
            # The receiver of this host formed the stage o3 with other bytes.
            replay["samples"]["cusense_like"]["o3"]["validation"]["files"] = {"other": SHA["e"]}
            write(job / "replay.json", replay)
            site = Double("ai-ran-foundry", 72)
            # The first run on the station: 6396.883 there and 5846.684 here, 0.090 by the logarithm.
            site.template_scores = lambda samples, templates, sha256: (
                ["e/0", "e/1"], {"template_delay": [10.0 * 5846.684 / 6396.883, 20.0]}, ["s0", "s1"])

            def steps(declared):
                return [{"label": "templates", "log": "templates", "action": "scores",
                         "with": dict({"job": "templates"}, **declared)}]
            chain, _ = tree.chain([CARRIED, gate("controls", ["carried"], steps=steps({}))], site)
            failed, _ = chain.run()
            self.assertEqual(failed, "controls")
            shutil.rmtree(tree.station / "results/runs/i12-chain-ai-ran-foundry")
            own = {"statistics": {"template_delay": {"other_input": 0.2}}}
            chain, _ = tree.chain([CARRIED, gate("controls", ["carried"], steps=steps(own))], site)
            failed, _ = chain.run()
            self.assertIsNone(failed)
            directory = tree.station / "results/runs/i12-chain-ai-ran-foundry/gates/controls.1"
            row = json.loads((directory / "templates-host_scores.json").read_text())["rows"][0]
            self.assertEqual((row["input"], row["tolerance"], row["comparison"]["tolerance"]),
                             ("other_input", "template_delay.other_input", 0.2))
            self.assertAlmostEqual(row["comparison"]["largest"]["difference"], 0.0899, places=3)
            shutil.rmtree(tree.station / "results/runs/i12-chain-ai-ran-foundry")
            tight = {"statistics": {"template_delay": {"other_input": 0.01}}}
            chain, _ = tree.chain([CARRIED, gate("controls", ["carried"], steps=steps(tight))], site)
            failed, _ = chain.run()
            self.assertEqual(failed, "controls")
            self.assertIn("no smaller than that of the list", chain.state["gates"]["controls"]["attempts"][0]["reason"])

    def test_the_engines_of_a_host_are_written_into_the_draft_and_no_other_byte_changes(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, _ = self.ready(scratch)
            job = tree.station / f"results/runs/i06-matrix-{PLAN16}/demo_20mhz"
            write(job / "runtime_parity.json", {
                "artifact": {"id": "ws-20-cnn-o3-deployed-s1", "sha256": SHA["a"]},
                "engine": {"sha256": SHA["d"], "artifact_sha256": SHA["a"], "onnx_sha256": SHA["e"], "precision": "fp32",
                           "library": {"name": "tensorrt", "version": "11.5.0.63"},
                           "device": {"name": "NVIDIA GB300", "capability": "10.3", "uuid": "GPU-1"},
                           "input": {"name": "input", "shape": [1, 4, 612]}}})
            engines = gate("engines", ["carried"], steps=[{"label": "engines", "log": "engines", "action": "engines"}])
            chain, _ = tree.chain([CARRIED, engines])
            failed, _ = chain.run()
            self.assertEqual(failed, "engines")
            self.assertIn("python scripts/host_chain.py engines --write", chain.state["gates"]["engines"]["attempts"][0]["reason"])
            before = (tree.station / tool.PROTOCOL).read_text()
            built = chain.built_engines()
            said = tool.write_engines(tree.station, "station", built)
            self.assertIn("now holds the 1 engines of this host under 'station'", said)
            after = (tree.station / tool.PROTOCOL).read_text()
            entry = ('{"artifact": "ws-20-cnn-o3-deployed-s1", "cell_profile": "demo_20mhz", "built_in": "I-06", "sha256": "'
                     + SHA["d"] + '", "artifact_sha256": "' + SHA["a"] + '", "onnx_sha256": "' + SHA["e"]
                     + '", "library": "tensorrt 11.5.0.63", "device": "NVIDIA GB300", "precision": "fp32", "input": [1, 4, 612]}')
            self.assertEqual(after, before.replace('    "station": []', '    "station": [\n      ' + entry + "\n    ]"))
            self.assertEqual(json.loads(after)["engines"]["spark"], json.loads(before)["engines"]["spark"])
            self.assertIn("already: nothing was written", tool.write_engines(tree.station, "station", built))
            with self.assertRaisesRegex(hc.HostChainError, "holds engines under 'station' that are not those of this host"):
                tool.write_engines(tree.station, "station", built + built)
            chain, _ = tree.chain([CARRIED, engines])
            failed, record = chain.run()
            self.assertIsNone(failed)
            self.assertEqual(record["engines"][0]["device"], "NVIDIA GB300")

    def test_the_packages_that_a_paired_row_rests_on_hold_one_version_on_both_hosts(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, out = self.ready(scratch)
            step = {"label": "packages", "log": "packages", "action": "packages",
                    "with": {"same": ["torch", "tensorrt-cu13"]}}
            gates = [CARRIED, gate("environment", ["carried"], steps=[step])]
            chain, _ = tree.chain(gates)
            failed, record = chain.run()
            self.assertIsNone(failed)
            self.assertEqual(record["differences"]["packages"]["differ"], [])
            site = Double("ai-ran-foundry", 72)
            site.freeze = lambda root: "torch==2.15.0\ntensorrt_cu13==11.6.0\n"
            shutil.rmtree(tree.station / "results/runs/i12-chain-ai-ran-foundry")
            chain, _ = tree.chain(gates, site)
            failed, _ = chain.run()
            self.assertEqual(failed, "environment")
            self.assertIn("tensorrt-cu13 11.6.0 here and 11.5.0.63 there",
                          chain.state["gates"]["environment"]["attempts"][0]["reason"])

    def test_a_step_runs_in_the_environment_of_the_checkout_without_a_source_path(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, out = self.ready(scratch)
            chain, _ = tree.chain([CARRIED])
            with mock.patch.dict(os.environ, {"PYTHONPATH": "src"}):
                env = chain.environment({"MARK": "1"})
            self.assertNotIn("PYTHONPATH", env)
            self.assertEqual(env["MARK"], "1")
            self.assertEqual(env["VIRTUAL_ENV"], str(chain.root / "isac"))
            self.assertTrue(env["PATH"].startswith(str(chain.root / "isac" / "bin") + os.pathsep))

    def test_the_command_line_reads_the_profile_of_this_host_and_refuses_another(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, _ = self.ready(scratch)
            write(tree.station / tool.LIST, listing([CARRIED]))
            for site, arguments, status, words in (
                    (Double("ai-ran-foundry", 72), ["status"], 1, "0 of 1 gates passed on ai-ran-foundry"),
                    (Double("ai-ran-foundry", 72), ["run"], 0, "this host may produce evidence"),
                    (Double("ai-ran-foundry", 72), ["status"], 0, "1 of 1 gates passed on ai-ran-foundry"),
                    (Double("ai-ran-foundry", 72), ["record"], 0, "host_chain.json"),
                    (Double("nobody", 8), ["run"], 2, "this host, nobody, has no profile"),
                    (Double("ai-ran-foundry", 64), ["run"], 2, "says that the host has 72 CPUs, and it has 64"),
                    (Double("nobody", 8), ["plan", "--profile", str(tree.station / "configs/hosts/ai-ran-foundry.json")], 0,
                     "the profile and the list resolve; nothing was launched or written")):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    found = tool.main(arguments, tree.station, site)
                self.assertEqual(found, status, (arguments, out.getvalue(), err.getvalue()))
                self.assertIn(words, out.getvalue() + err.getvalue())
            record = json.loads((tree.station / "results/runs/i12-chain-ai-ran-foundry/host_chain.json").read_text())
            self.assertEqual(hc.check_record(record), {"gates": 1, "passed": 1})
            self.assertEqual((record["schema"], record["host"], record["reference_host"]),
                             ("host-chain/v1", "ai-ran-foundry", "spark-ecf8"))
            with self.assertRaisesRegex(hc.HostChainError, "says that the chain passed, and a gate of it did not"):
                hc.check_record(dict(record, passed=False))

    def test_the_tool_and_its_records_are_ascii_and_name_no_host(self):
        for name in ("scripts/host_chain.py", "src/ocudu_cuda_isac/evaluation/host_chain.py",
                     "experiments/infocom_ws/hosts/chain.json", "tests/integration/host_chain.py"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), name)
            for word in ("spark-ecf8", "ai-ran-foundry", "clemson", "/home/"):
                self.assertNotIn(word, text, name)


if __name__ == "__main__":
    unittest.main()
