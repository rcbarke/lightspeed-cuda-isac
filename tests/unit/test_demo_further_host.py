"""Unit cases of the three scripts of the demonstration on a host that is no DGX Spark: python tests/unit/test_demo_further_host.py

build-demo.sh and start-demo.sh found the recorded inputs of a deployment in one place, a run of
the Sprint 3.6 gate under results/runs/s36-*. That gate closes on a DGX Spark alone: its frozen
configuration expects the CUDA architecture of that GPU, and its verdict names the host. A further
host is handed the frozen model and builds its own engine in its host chain, whose gate sense-core
leaves the same files and the same verdict line in the directory of its attempt. On such a host
the two scripts said that an input was missing and named two gates that cannot close there. This
module holds what they do instead:

  * a run of the gate is found first, as before, and nothing is added for the runner: the
    deployment of a DGX Spark has the command line it had, whatever nvidia-smi says there;
  * where a host holds no such run, the newest attempt of the gate sense-core of its chain that
    holds the files and the verdict line is the run that a deployment replays. An attempt that
    failed, one without its engine and the copy of the reference host inside a carry are passed
    over. ./build-demo.sh --inputs prints the run, and ./start-demo.sh names it to the runner;
  * where the sensing core of a host was built for another CUDA architecture than the frozen
    launch configuration expects, the deployment reads a copy of the profile whose launch
    configuration is the frozen one with that one value replaced. Both copies lie under
    build/demo beside the log of the deployment, no key is added, the order of the keys is kept
    and the frozen files keep their bytes;
  * an option that the command line gives behind -- is left as it was given;
  * a host that holds neither is told of both ways, and of no gate that it cannot close alone.

The scratch checkout and the doubles are those of tests/test_demo_scripts.py, taken as they are:
rule G9 freezes that module, so its helpers are borrowed here and its tests run where they ran.
The test of that module which held the three scripts to ASCII, to no name of the project and to
no gate as a step is deferred since 2026-12-14, for a file beside them that moved. The last class
holds those three properties for the scripts again.

Standard library only: no compiler, no NumPy, no GPU and no port. No count of the tree is held.
"""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
PROFILE, LAUNCH = "experiments/demo/profile.json", "configs/integration/mps_pacing.json"
CHAIN = "i12-chain-station"
CARRY = "i12-carry-spark-ecf8-20261212T154951Z"


def frozen_module():
    """The test module of the three scripts, loaded by its place and under a name of its own."""
    spec = importlib.util.spec_from_file_location("demo_scripts_of_the_baseline", ROOT / "tests/test_demo_scripts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BENCH = frozen_module()
SCRIPTS = BENCH.SCRIPTS
VERDICT = "Sprint 3.6: ACCEPTED on this DGX Spark\n"


@unittest.skipUnless(all(shutil.which(tool) for tool in BENCH.NEEDED), "needs " + ", ".join(BENCH.NEEDED))
class FurtherHostTests(unittest.TestCase):
    # The scratch checkout, its doubles and its helpers, as the frozen module holds them.
    end_what_runs = BENCH.DemoScriptTests.end_what_runs
    run_script = BENCH.DemoScriptTests.run_script
    calls = BENCH.DemoScriptTests.calls
    builds = BENCH.DemoScriptTests.builds
    rows = BENCH.DemoScriptTests.rows
    inputs = BENCH.DemoScriptTests.inputs
    built = BENCH.DemoScriptTests.built
    state = BENCH.DemoScriptTests.state
    wait_for = BENCH.DemoScriptTests.wait_for

    def setUp(self):
        BENCH.DemoScriptTests.setUp(self)
        # The runner of the tree takes --profile, and its double of the frozen module does not.
        runner = BENCH.RUNNER.replace('    parser.add_argument("--s36-run")\n',
                                      '    parser.add_argument("--s36-run")\n    parser.add_argument("--profile")\n')
        self.assertNotEqual(runner, BENCH.RUNNER)
        (self.root / "scripts/run_demo.py").write_text(runner)
        for name in (PROFILE, LAUNCH):
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, self.root / name)
        self.frozen = {name: (self.root / name).read_bytes() for name in (PROFILE, LAUNCH)}

    # ---- helpers
    def host(self, capability, built_for):
        """The GPU that nvidia-smi names on this host, and the architecture that the receipt of the core names."""
        double = self.root / "bin/nvidia-smi"
        double.write_text(f"#!/bin/sh\necho '{capability}'\n")
        double.chmod(0o755)
        (self.root / "build/sense-core/isac-core.json").write_text(json.dumps(
            {"device": "cuda", "backends": {"tensorrt": True, "host_reference": True}, "cuda_architectures": built_for}))

    def attempt(self, number, **given):
        """One attempt of the gate sense-core of a host chain: the files and the summary that its two steps leave."""
        name = f"{CHAIN}/gates/sense-core.{number}"
        self.inputs(name=name, **dict({"verdict": "NOTE  written by the chain of the host\n" + VERDICT}, **given))
        return f"results/runs/{name}"

    def deployed(self, *arguments):
        """Start one pass, let it end, and return what was said, the command line of the runner and its name."""
        done = self.run_script("start-demo.sh", "local", "--test", "--wait", "0", *arguments, DOUBLE_VISIT_S="0.02")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        state = self.state()
        self.wait_for("ended: the list was visited", self.root / state["log"])
        argv = json.loads((self.root / state["run"] / "argv.json").read_text())
        self.assertEqual(self.run_script("stop-demo.sh").returncode, 0)
        return done.stdout, argv, Path(state["run"]).name

    def overlays(self):
        return sorted(path.name for path in (self.root / "build/demo").glob("*.json"))

    # ---- a host that closed the gate
    def test_a_run_of_the_gate_is_found_first_and_its_deployment_has_the_command_line_it_had(self):
        self.built()
        # A chain beside the run of the gate, and a GPU that nvidia-smi names otherwise than the core was built
        # for: the frozen expectation holds for the core, so neither changes what is deployed.
        self.attempt(9)
        self.host("10.3", "121")
        done = self.run_script("build-demo.sh", "--inputs")
        self.assertEqual((done.returncode, done.stdout), (0, f"results/runs/{BENCH.S36}\n"), done.stderr)
        done = self.run_script("build-demo.sh", "--check")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn(f"{BENCH.S36}, {BENCH.S35} and the episode set {BENCH.EPISODES}", done.stdout)
        said, argv, name = self.deployed()
        self.assertEqual(argv, ["--gui", "on", "--gui-viewer", "local", "--gui-wait", "0", "--output-dir",
                                f"results/runs/{name}", "--operation", "test"])
        self.assertEqual(self.overlays(), [])
        for word in ("host chain", "CUDA architecture", "frozen"):
            self.assertNotIn(word, said)
        self.assertEqual({name: (self.root / name).read_bytes() for name in self.frozen}, self.frozen)

    # ---- a further host
    def test_a_further_host_replays_the_attempt_of_its_chain_on_an_overlay_of_one_value(self):
        self.built()
        shutil.rmtree(self.root / "results")
        # Without a run of the gate and without a chain an input is missing, and both ways are named.
        done = self.run_script("build-demo.sh", "--inputs")
        self.assertEqual((done.returncode, done.stdout), (3, ""), done.stderr)
        self.assertIn("no accepted Sprint 3.6 run with its engine under results/runs", done.stderr)
        done = self.run_script("build-demo.sh", "--check")
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        for word in ("make accept-s3.5", "make accept-s3.6", "close on a DGX Spark alone", "make host-chain",
                     "docs/interfaces/HOST_CHAIN.md", "no gate of a sprint is asked of that host"):
            self.assertIn(word, done.stdout)
        # The attempts of a chain: the newest by its number that holds the files and the verdict line. The copy
        # of the run of the reference host that a carry holds has the engine of another GPU and is never taken.
        self.attempt(2)
        newest = self.attempt(10)
        self.attempt(11, verdict="FAIL  S3.6 parity\n" + VERDICT)
        self.attempt(12, engine=False)
        self.attempt(13, verdict="PASS  S3.6 parity\n")
        self.inputs(name=f"{CARRY}/reference/{BENCH.S36}")
        done = self.run_script("build-demo.sh", "--inputs")
        self.assertEqual((done.returncode, done.stdout), (0, newest + "\n"), done.stderr)
        done = self.run_script("build-demo.sh", "--check")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.rows(done.stdout), dict.fromkeys(BENCH.ROWS, "ok"))
        self.assertIn(f"the attempt sense-core.10 of the host chain {CHAIN}, {BENCH.S35} and the episode set "
                      f"{BENCH.EPISODES}", done.stdout)
        self.assertIn("ready. Deploy: ./start-demo.sh remote", done.stdout)
        self.assertEqual(self.builds(), [])

        # The core of this host was built for the GPU that nvidia-smi names, and the frozen file expects another.
        self.host("10.3", "103")
        said, argv, name = self.deployed()
        profile, launch = f"build/demo/{name}.profile.json", f"build/demo/{name}.launch.json"
        self.assertEqual(argv, ["--gui", "on", "--gui-viewer", "local", "--gui-wait", "0", "--output-dir",
                                f"results/runs/{name}", "--operation", "test", "--s36-run", newest, "--profile", profile])
        for word in (f"that holds its engine: {newest}\n", "has the CUDA architecture 103", f"{LAUNCH} expects\n",
                     f"start-demo: 121. The deployment reads {profile}, the profile with that one\n",
                     "No frozen file was changed."):
            self.assertIn(word, said)
        self.assertEqual(self.overlays(), sorted(Path(path).name for path in (profile, launch)))
        frozen = {name: json.loads(data) for name, data in self.frozen.items()}
        made = {name: json.loads((self.root / path).read_text(encoding="ascii"))
                for name, path in ((PROFILE, profile), (LAUNCH, launch))}
        # One value of each file, no key added or lost, and the keys in the order of the frozen file.
        self.assertEqual((frozen[LAUNCH]["expect"]["cuda_architecture"], made[LAUNCH]["expect"]["cuda_architecture"]),
                         (121, 103))
        self.assertEqual(made[PROFILE]["deployment"]["launch_config"], launch)
        made[LAUNCH]["expect"]["cuda_architecture"] = 121
        made[PROFILE]["deployment"]["launch_config"] = LAUNCH
        for name in (PROFILE, LAUNCH):
            self.assertEqual(json.dumps(made[name]), json.dumps(frozen[name]), name)
        self.assertEqual({name: (self.root / name).read_bytes() for name in self.frozen}, self.frozen)

        # What the command line names behind -- is the owner's: nothing is named twice and no copy is written.
        time.sleep(1.1)
        said, argv, name = self.deployed("--", "--s36-run=/elsewhere/a-run", "--profile", "mine.json")
        self.assertEqual(argv[-3:], ["--s36-run=/elsewhere/a-run", "--profile", "mine.json"])
        self.assertEqual((argv.count("--s36-run"), argv.count("--profile")), (0, 1))
        self.assertEqual(len(self.overlays()), 2)
        self.assertNotIn("host chain", said)

    def test_an_attempt_names_the_runs_it_was_built_from_and_usage(self):
        self.built()
        shutil.rmtree(self.root / "results")
        shutil.rmtree(self.root / "data")
        self.attempt(1, s35=False, episodes=False)
        for arguments, stream in ((("--check",), "stdout"), (("--inputs",), "stderr")):
            done = self.run_script("build-demo.sh", *arguments)
            self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
            self.assertIn(f"the attempt sense-core.1 of the host chain {CHAIN} names the Sprint 3.5 run "
                          f"'{self.root}/results/runs/{BENCH.S35}', which is not on this host", getattr(done, stream))
        # A host whose tool names no capability of its GPU: no architecture is guessed. The frozen configuration
        # is read, and the preparation of the runner judges the core as it always did.
        shutil.rmtree(self.root / "results")
        newest = self.attempt(3)
        self.host("[N/A]", "103")
        said, argv, name = self.deployed()
        self.assertEqual(argv[-2:], ["--s36-run", newest])
        self.assertEqual(self.overlays(), [])
        self.assertNotIn("CUDA architecture", said)
        for arguments in (("--inputs", "--check"), ("--inputs", "--force"), ("--inputs", "--jobs", "2")):
            done = self.run_script("build-demo.sh", *arguments)
            self.assertEqual(done.returncode, 2, (arguments, done.stdout, done.stderr))
        for name, words in (("build-demo.sh", ("./build-demo.sh --inputs", "close on a DGX Spark alone",
                                               "With --inputs: 0 the run was printed")),
                            ("start-demo.sh", ("--s36-run names the attempt of the host chain",
                                               "build/demo/<that name>.profile.json", "No frozen file is changed."))):
            done = self.run_script(name, "--help")
            self.assertEqual(done.returncode, 0, name)
            for word in words:
                self.assertIn(word, done.stdout, name)


class TreeTests(unittest.TestCase):
    def test_the_scripts_are_ascii_executable_and_name_no_project_and_no_gate_as_a_step(self):
        project = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ").split(":")[0].strip()
        for relative in SCRIPTS + ("tests/unit/test_demo_further_host.py",):
            data = (ROOT / relative).read_bytes()
            self.assertTrue(data.isascii(), relative)
            if project and project.lower() != "ocudu-cuda-isac":
                self.assertNotIn(project.lower(), data.decode("ascii").lower(), relative)
        for relative in SCRIPTS:
            self.assertTrue(os.access(ROOT / relative, os.X_OK), relative)
            text = (ROOT / relative).read_text(encoding="ascii")
            self.assertTrue(text.startswith("#!/usr/bin/env bash\n"), relative)
            self.assertIn("set -euo pipefail\n", text, relative)
            # A gate is named in what a script says, and never in what it runs, and neither is the chain of a
            # host: outside the text of --help, a line that names one is a line that is said.
            head, _, rest = text.partition("    cat <<'EOF'\n")
            usage, _, tail = rest.partition("\nEOF\n")
            self.assertTrue(usage and tail, relative)
            self.assertNotIn("accept-s", usage, relative)
            for line in (head + tail).splitlines():
                if "accept-s" in line or "host-chain" in line or "host_chain" in line:
                    self.assertTrue(line.lstrip().startswith("say "), (relative, line))
            for line in text.splitlines():
                self.assertNotRegex(line, r"make native-build( |$)", relative)
                self.assertNotIn("build_ocudu.sh", line, relative)

    def test_what_the_scripts_name_is_in_the_tree(self):
        # The page and the target that a host without its inputs is sent to, and the two frozen files that a copy
        # is made of, with the key that is replaced in each.
        self.assertTrue((ROOT / "docs/interfaces/HOST_CHAIN.md").is_file())
        self.assertRegex((ROOT / "Makefile").read_text(encoding="utf-8"), r"(?m)^host-chain:")
        profile = json.loads((ROOT / PROFILE).read_text(encoding="ascii"))
        self.assertEqual(profile["deployment"]["launch_config"], LAUNCH)
        self.assertIs(type(json.loads((ROOT / LAUNCH).read_text(encoding="ascii"))["expect"]["cuda_architecture"]), int)
        # What the two scripts read of a run and of a receipt is what the runner and the builder hold.
        runner = (ROOT / "scripts/run_demo.py").read_text(encoding="ascii")
        for word in ('parser.add_argument("--profile", type=Path, default=PROFILE)', 'parser.add_argument("--s36-run"',
                     'self.gate.load_config(ROOT / self.bounds["launch_config"])'):
            self.assertIn(word, runner)
        self.assertIn('"cuda_architectures": config["cuda_architectures"] or None',
                      (ROOT / "scripts/native_core.py").read_text(encoding="ascii"))
        driver = (ROOT / "tests/integration/mps_pacing.py").read_text(encoding="ascii")
        for word in ('wanted = setup.config["expect"]["cuda_architecture"]',
                     'str(wanted) in str(core["cuda_architectures"])',
                     '"Sprint 3.6: ACCEPTED on this DGX Spark" in summary'):
            self.assertIn(word, driver)
        chain = (ROOT / "scripts/host_chain.py").read_text(encoding="ascii")
        for word in ('lines.append(f"Sprint {item[\'sprint\']}: ACCEPTED on this DGX Spark")',
                     'directory = self.directory / "gates" / f"{gate[\'id\']}.{number}"'):
            self.assertIn(word, chain)


if __name__ == "__main__":
    unittest.main()
