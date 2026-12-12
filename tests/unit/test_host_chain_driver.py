"""The driver of implementation index I-12 on two scratch hosts: python tests/unit/test_host_chain_driver.py

tests/integration/host_chain.py launches nothing: it reads what scripts/host_chain.py left. Here
the chain is run by that tool on the doubles of tests/unit/test_host_chain.py, a reference host
and a further host as two scratch checkouts, and the driver then grades what it finds:

  * --plan resolves the configuration of the tree, its profiles, its list and every overlay, and
    writes nothing;
  * on the reference host the quick check verifies the staged carry against its own record, and
    says how to stage one where there is none;
  * on the further host the gate passes on a chain whose every gate passed, with one line for
    each gate, the scores of every copied job, the engines and every difference;
  * a chain that stopped at a gate fails the gate of the step and names that gate; a list that
    changed since the record was written is not the list that passed; the reference host is
    refused as the host of a chain.
"""

import contextlib
import importlib.util
import io
import json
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


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load("host_chain_driver_under_test", ROOT / "tests/integration/host_chain.py")
unit = load("host_chain_unit_doubles", Path(__file__).with_name("test_host_chain.py"))
PLAN16, SHA, write = unit.PLAN16, unit.SHA, unit.write
PLACE = {"label": "place", "log": "place", "action": "place",
         "with": {"job": "matrix", "trees": ["fits"], "files": ["fits.json"]}}
GATES = [
    unit.CARRIED,
    unit.gate("environment", ["carried"], steps=[{"label": "packages", "log": "packages", "action": "packages",
                                                  "with": {"same": ["torch"]}}]),
    unit.gate("sense-core", ["carried"], holds_host=True, rebuilds=["the engine of Sprint 3.5"], steps=[
        {"label": "the driver", "log": "sense-core", "grade": "{gate}/sense_core/grade.json",
         "command": ["drive", "--config", "{overlay:sense_core}", "--output-dir", "{gate}/sense_core"],
         "overlay": {"of": "configs/integration/sense_core.json", "name": "sense_core",
                     "set": {"expect.cuda_architecture": "@gpu.cuda_architecture"}}},
        {"label": "the verdict", "log": "verdict", "action": "verdict",
         "with": {"sprint": "3.6", "reads": "the driver of Sprint 4.1", "reason": "its gate closes on no other GPU."}}]),
    unit.gate("matrix", ["carried"], copies=["the fits of I-06"], steps=[
        PLACE, {"label": "the job", "log": "job", "command": ["replay-and-score"]},
        {"label": "scores", "log": "matrix", "action": "scores", "with": {"job": "matrix"}}]),
    unit.gate("controls", ["matrix"], steps=[
        {"label": "heads", "log": "heads", "action": "scores", "with": {"job": "controls", "host_job": "{chain}/jobs/c"}},
        {"label": "templates", "log": "templates", "action": "scores", "with": {"job": "templates"}}]),
    unit.gate("engines", ["matrix"], steps=[{"label": "engines", "log": "engines", "action": "engines"}]),
]


def station_site(tree, carry):
    """The further host, whose commands leave what the tools of the tree would: a grade, and the records of a job."""
    reference = tree.station / "results/runs" / carry.name / "reference"
    job = tree.station / f"results/runs/i06-matrix-{PLAN16}/demo_20mhz"

    def drive(words):
        where = Path(words[words.index("--output-dir") + 1])
        write(where / "grade.json", {"judgment": "pass", "cases": 1, "cases_passed": 1, "checks": 2, "checks_failed": 0,
                                     "hardware_gate": "closed", "rehearsal": False})
        write(where / "grade.txt", "PASS  S3.6 core device: cuda\n")
        return 0

    def replay(words):
        samples = json.loads((reference / f"i06-matrix-{PLAN16}/demo_20mhz/replay.json").read_text())["samples"]
        samples["cusense_like"]["o3"]["validation"]["files"] = {"validation.jsonl": SHA["f"]}
        write(job / "replay.json", {"samples": samples})
        write(job / "scores/cusense_like/o3/seed-1.json",
              {"artifact_sha256": SHA["a"], "tested": {"o0": {"windows": ["e/0", "e/1"], "logits": [2.0, -2.0]},
                                                       "o3": {"windows": ["e/0", "e/1"], "logits": [1.01, -2.0]}}})
        write(job / "runtime_parity.json", {
            "artifact": {"id": "ws-20-cnn-o3-deployed-s1", "sha256": SHA["a"]},
            "engine": {"sha256": SHA["d"], "artifact_sha256": SHA["a"], "onnx_sha256": SHA["e"], "precision": "fp32",
                       "library": {"name": "tensorrt", "version": "11.5.0.63"}, "device": {"name": "NVIDIA GB300"},
                       "input": {"shape": [1, 4, 612]}}})
        write(tree.station / "results/runs/i12-chain-ai-ran-foundry/jobs/c/demo_20mhz/scores/delay_doppler/p8/o3.json",
              {"artifact_sha256": SHA["b"], "tested": {"o3": {"windows": ["e/0"], "logits": [0.5]}}})
        return 0

    site = unit.Double("ai-ran-foundry", 72, {"drive": drive, "replay-and-score": replay})
    site.template_scores = lambda samples, templates, sha256: (["e/0", "e/1"], {"template_delay": [10.0, 20.0]}, ["s0", "s1"])
    return site


def run_tool(tree, site, *arguments):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        status = tool.main(list(arguments), tree.station, site)
    return status, out.getvalue()


def run_driver(root, node, config, out=None, plan=False):
    said = io.StringIO()
    arguments = ["--config", str(config)] + (["--plan"] if plan else ["--output-dir", str(out)])
    with mock.patch.object(driver.platform, "node", return_value=node), contextlib.redirect_stdout(said), \
            contextlib.redirect_stderr(said):
        status = driver.main(arguments, root)
    return status, said.getvalue()


class DriverTests(unittest.TestCase):
    def ready(self, scratch, gates=GATES):
        tree = unit.Tree(scratch)
        carry, _ = tree.carry()
        self.reference_root = tree.reference
        write(tree.reference / tool.LIST, unit.listing(gates))
        self.configs = {}
        for mode in ("chain", "reference"):
            self.configs[mode] = write(Path(scratch) / f"{mode}.json", {
                "schema": driver.CONFIG_SCHEMA, "selector": "host_chain", "index": "I-12", "mode": mode, "list": tool.LIST,
                "profiles": "configs/hosts", "runs": "results/runs", "expect": {"gates": len(gates)}})
        return tree, carry

    def test_the_plan_of_the_tree_resolves_and_writes_nothing(self):
        for name in ("configs/integration/host_chain.json", "configs/integration/host_chain_check.json"):
            status, said = run_driver(ROOT, "anywhere", ROOT / name, plan=True)
            self.assertEqual(status, 0, said)
            self.assertIn("profiles: ai-ran-foundry, spark-ecf8; reference host spark-ecf8", said)
            self.assertIn("list: 16 gates", said)
            self.assertIn("the plan resolves; nothing was launched or written", said)
        gate = json.loads((ROOT / "experiments/infocom_ws/gates/i12.json").read_text())
        self.assertEqual((gate["index"], gate["selector"], gate["built"], gate["deployed"], gate["build"],
                          gate["driver"]["holds_host"]), ("I-12", "host_chain", False, False, [], False))
        for name in gate["unit"] + [gate["driver"][key] for key in ("script", "config", "check_config")]:
            self.assertTrue((ROOT / name).is_file(), name)
        with tempfile.TemporaryDirectory() as scratch:
            bad = write(Path(scratch) / "bad.json", dict(json.loads((ROOT / "configs/integration/host_chain.json").read_text()),
                                                         mode="train"))
            with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()):
                driver.main(["--config", str(bad), "--plan"])
            self.assertEqual(stopped.exception.code, 2)

    def test_the_reference_host_verifies_the_carry_that_it_staged(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, carry = self.ready(scratch)
            status, said = run_driver(tree.reference, "spark-ecf8", self.configs["reference"], Path(scratch) / "out-a")
            self.assertEqual(status, 0, said)
            self.assertIn(f"PASS  I-12 carry staged: the carry {carry.name} verifies against its record", said)
            self.assertIn("PASS  I-12 inputs reference: the profile of the reference host, spark-ecf8, states the frozen "
                          "configurations", said)
            self.assertIn("NOTE  I-12 inputs overlay of configs/integration/sense_core.json for ai-ran-foundry in the gate "
                          "sense-core: expect.cuda_architecture 121 -> 103", said)
            self.assertIn(f"rsync -aH --info=progress2 results/runs/{carry.name}/tree/ USER@HOST", said)
            grade = json.loads((Path(scratch) / "out-a/grade.json").read_text())
            self.assertEqual((grade["judgment"], grade["cases"], grade["hardware_gate"]), ("pass", 2, "closed"))
            # One byte of a staged file changes: the carry no longer verifies against its record.
            staged = carry / "tree/results/runs/s34-ref-1/presence_head/head.json"
            staged.unlink()
            staged.write_text('{"weights": [1, 3]}\n')
            status, said = run_driver(tree.reference, "spark-ecf8", self.configs["reference"], Path(scratch) / "out-b")
            self.assertEqual(status, 1)
            self.assertIn("FAIL  I-12 carry staged: 1 file(s) of the carry", said)
            # A reference host that staged none is told how, and nothing fails.
            shutil.rmtree(carry)
            status, said = run_driver(tree.reference, "spark-ecf8", self.configs["reference"], Path(scratch) / "out-c")
            self.assertEqual(status, 0, said)
            self.assertIn("python scripts/host_chain.py carry --dry-run", said)
            # Evidence is never overwritten.
            with self.assertRaises(SystemExit) as stopped:
                run_driver(tree.reference, "spark-ecf8", self.configs["reference"], Path(scratch) / "out-c")
            self.assertEqual(stopped.exception.code, 2)

    def test_the_gate_passes_on_a_chain_whose_every_gate_passed(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, carry = self.ready(scratch)
            tree.send(carry)
            tree.link()
            write(tree.station / tool.LIST, unit.listing(GATES))
            site = station_site(tree, carry)
            status, said = run_tool(tree, site, "run")
            # The chain stops at the engines, which the draft does not hold yet, and resumes there.
            self.assertEqual(status, 1, said)
            self.assertIn("the chain stops at the gate engines", said)
            status, said = run_driver(tree.station, "ai-ran-foundry", self.configs["chain"], Path(scratch) / "early")
            self.assertEqual(status, 1)
            self.assertIn("FAIL  I-12 record passed: this host produces no evidence yet: the gate engines has not passed", said)
            self.assertIn("FAIL  I-12 gates engines: S0.4: failed", said)
            status, said = run_tool(tree, site, "engines", "--write")
            self.assertEqual(status, 0, said)
            launched = len(site.launched)
            status, said = run_tool(tree, site, "run")
            self.assertEqual(status, 0, said)
            self.assertEqual(len(site.launched), launched)
            self.assertIn("resuming at the gate engines: 5 gate(s) before it passed", said)
            status, said = run_driver(tree.station, "ai-ran-foundry", self.configs["chain"], Path(scratch) / "gate")
            self.assertEqual(status, 0, said)
            for words in ("PASS  I-12 record passed: this host may produce evidence: every gate of its list has passed",
                          "PASS  I-12 gates sense-core: S0.4: passed in attempt 1 of 1",
                          "PASS  I-12 gates engines: S0.4: passed in attempt 2 of 2",
                          "PASS  I-12 copied scores matrix: 2 rows, 4 windows joined; 1 rows on equal bytes within 0.001 and "
                          "1 on windows of this host's receiver within 0.05",
                          "PASS  I-12 copied scores controls: 1 rows",
                          "PASS  I-12 copied scores templates: 1 rows",
                          "PASS  I-12 copied engines: the protocol draft holds the 1 engines that this host built",
                          "NOTE  I-12 gates rebuilt on this host: the engine of Sprint 3.5",
                          "NOTE  I-12 differences gpu: here \"NVIDIA GB300\", reference \"NVIDIA GB10\"",
                          "NOTE  I-12 differences overlay sense_core of configs/integration/sense_core.json in the gate "
                          "sense-core: expect.cuda_architecture 121 -> 103",
                          "NOTE  I-12 differences the verdict line of Sprint 3.6 in results/runs/i12-chain-ai-ran-foundry/"
                          "gates/sense-core.1/summary.txt was written by scripts/host_chain.py and by no gate script"):
                self.assertIn(words, said)
            out = Path(scratch) / "gate"
            grade = json.loads((out / "grade.json").read_text())
            self.assertEqual((grade["judgment"], grade["cases"], grade["cases_passed"], grade["checks_failed"],
                              grade["hardware_gate"]), ("pass", 5, 5, 0, "closed"))
            record = json.loads((out / "host_chain.json").read_text())
            self.assertEqual(hc.check_record(record), {"gates": 6, "passed": 6})
            self.assertEqual((record["rebuilt"], record["copied"]), (["the engine of Sprint 3.5"], ["the fits of I-06"]))
            self.assertTrue(all(line.isascii() and len(line) < 2000 for line in (out / "grade.txt").read_text().splitlines()))
            # The list gains a gate: the record is no longer that of the list, and the chain has a gate to run.
            write(tree.station / tool.LIST, unit.listing(GATES + [unit.gate("gnb", ["matrix"])]))
            grown = write(Path(scratch) / "grown.json", dict(json.loads(self.configs["chain"].read_text()),
                                                             expect={"gates": 7}))
            status, said = run_driver(tree.station, "ai-ran-foundry", grown, Path(scratch) / "grown")
            self.assertEqual(status, 1)
            self.assertIn("FAIL  I-12 record current: the list changed since the record was written", said)

    def test_the_reference_host_is_no_host_of_a_chain_and_a_host_without_a_record_is_told(self):
        with tempfile.TemporaryDirectory() as scratch:
            tree, carry = self.ready(scratch)
            status, said = run_driver(tree.reference, "spark-ecf8", self.configs["chain"], Path(scratch) / "a")
            self.assertEqual(status, 1)
            self.assertIn("FAIL  I-12 record host: this host, spark-ecf8, is the reference host: the chain is run and "
                          "accepted on a further host", said)
            write(tree.station / tool.LIST, unit.listing(GATES))
            status, said = run_driver(tree.station, "ai-ran-foundry", self.configs["chain"], Path(scratch) / "b")
            self.assertEqual(status, 1)
            self.assertIn("host_chain.json does not exist: run the chain first, python scripts/host_chain.py run", said)
            status, said = run_driver(tree.station, "ai-ran-foundry", self.configs["reference"], Path(scratch) / "c")
            self.assertEqual(status, 0, said)
            self.assertIn("a carry is staged on the reference host, spark-ecf8, and this case verifies nothing here", said)


if __name__ == "__main__":
    unittest.main()
