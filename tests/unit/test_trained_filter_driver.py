"""Unit gate of the driver of implementation index I-18 (selector trained_filter): python tests/unit/test_trained_filter_driver.py

The driver of make check-i18 and of make accept-i18 (tests/integration/trained_filter.py) and
what it takes of the tool of the step (scripts/trained_filter.py). Its configurations, the
gate file and the mode --plan are read as they are. The cases of its gate, which launch
nothing and read what the two halves of the job left, are run on a job that the case writes:
four fits with their list of files, the probes of two hosts, and a record of the run with its
proofs, its rows and its timed pair, and then on one seeded fault for each thing that the gate
holds. The cases of its quick check that decide a route or a cost are run on what a container
would have answered.

Turned off by these cases, with the case that holds it elsewhere: the container of the
Framework, which no development host holds. describe is answered by a stand-in with the answer
of each host, as the GB300 gave it on 2026-12-12 and as the Spark gives it; nothing is fitted,
lowered or replayed here, and the quick check of the step on each host is the first run of
those. The approval, the plan and the directories of the job are those of the case, so that no
case reads a result of this checkout, a GPU or the state of the host it runs on.

    python tests/unit/test_trained_filter_driver.py -v
"""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the inputs of the fits that the rehearsal hands the model of the probe are formed with NumPy"

# The hosted workflow runs the twin suite on two interpreters without NumPy. The driver and the tool of the step
# import it inside their functions, so this module loads there and every case runs but the one of the class
# Rehearsal that has the tool write the inputs of the fits.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.evaluation import trained_filter as tf  # noqa: E402
from test_trained_filter import record_of  # noqa: E402

DRIVER = ROOT / "tests/integration/trained_filter.py"
CHECK = ROOT / "configs/integration/trained_filter_check.json"
GATE = ROOT / "configs/integration/trained_filter.json"
GATE_FILE = ROOT / "experiments/infocom_ws/gates/i18.json"
spec = importlib.util.spec_from_file_location("trained_filter_driver", DRIVER)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
tool = driver.tool
SPARK = {"name": "spark-a", "protocol_host": "spark"}
STATION = {"name": "station-a", "protocol_host": "station"}
PLAN = "c" * 64


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="ascii")
    return path


def about_of(cuda=None, cpu=None):
    """What describe of the container answers of JAX: every operation ok on a platform unless one is named."""
    names = ("elementwise", "dot_eager", "dot_jit", "dense_general", "attention", "fft", "adam_step")
    found = {platform: {name: dict({"result": "ok", "largest_relative": 2e-7, "device": device, "error": None},
                                   **(changed or {}).get(name, {})) for name in names}
             for platform, device, changed in (("cuda", "cuda:0", cuda), ("cpu", "TFRT_CPU_0", cpu))}
    return {"jax": {"version": "0.5.3", "tolerance": 0.02, "operations": found,
                    "platforms": [platform for platform in found
                                  if all(item["result"] == "ok" for item in found[platform].values())],
                    "devices": {"cuda": "cuda:0", "cpu": "TFRT_CPU_0"}},
            "gpu": {"name": "NVIDIA GB300", "compute_capability": "10.3"}}


# What the GB300 answered on 2026-12-17: XLA ended the process of every matrix product, in the words of ptxas.
PTXAS = ("Status: INTERNAL: ptxas exited with non-zero error code 65280, output: ptxas /tmp/tempfile, line 34; error   : "
         "Instruction 'tcgen05.alloc' not supported on .target 'sm_101'")
DIED = {"result": "died SIGABRT", "largest_relative": None, "device": None, "error": PTXAS}
GB300 = {name: DIED for name in ("dot_eager", "dot_jit", "dense_general", "attention")}


def probe_of(host, generated, loss=(0.9, 0.5, 0.4, 0.35), route="plugin", sizes=((512, 40.0), (2048, 150.0)),
             platform="cuda"):
    """The record of the probe of one host, as run_probe of the tool writes it."""
    def size(channels, seconds, with_generator):
        return {"generator": {"channels": channels + 512, "seconds": channels / 100.0,
                              "peak_bytes": 2 * 2 ** 30 + channels * 3 * 2 ** 20} if with_generator else None,
                "trainer": {"channels": channels, "training": int(channels * 0.85), "epochs": 4,
                            "epoch_seconds": [seconds * 3, seconds, seconds, seconds], "steady_epoch_seconds": seconds,
                            "steady_epochs": 3, "peak_bytes": 4 * 2 ** 30 + channels * 2 ** 21}}
    return {"schema": tool.PROBE_SCHEMA, "label": tf.LABEL, "host": host,
            "dmrs": {"route": route, "plugin_answered": route == "plugin"}, "jax": {"platform": platform},
            "channels": {"directory": "results/runs/probe/channels", "generated_here": generated,
                         "from_host": None if generated else "station-a",
                         "files": {"train_data.safetensors": {"sha256": "1" * 64}}, "counts": {"train": 435, "val": 77}},
            "fit": {"history": {"train_loss": list(loss), "val_loss": list(loss)}, "epochs": 4, "steps": 56, "seconds": 90.0,
                    "jax": {"platform": platform, "devices": ["cuda:0" if platform == "cuda" else "TFRT_CPU_0"]},
                    "seed": 42, "best_epoch": 4, "gpu": {"name": "NVIDIA GB300" if host is STATION else "NVIDIA GB10"},
                    "model": {"files": {"model_params.flax": ("2" if host is STATION else "3") * 64,
                                        "model_config.yaml": "4" * 64}}},
            "sizes": [size(sizes[0][0], sizes[0][1], generated), size(sizes[1][0], sizes[1][1], True)]}


class Job:
    """A job of the step as its two halves leave it, below a directory of the case."""

    def __init__(self, root, host=SPARK):
        self.root = Path(root)
        self.study = tf.load_study(ROOT / "experiments/infocom_ws/addendum/filter/filter.json")
        self.ctx = {"study": self.study, "host": host, "plan": {"sha256": PLAN, "pin": {"name": "aerial-framework",
                                                                                         "commit": "ec862e6" + "0" * 33}},
                    "fits_dir": self.root / "fits", "job_dir": self.root / "job", "probe_root": self.root / "probe",
                    "protocol": {"version": 1}, "kept_dir": self.root / "kept"}
        self.entries, self.records = {}, {}
        names = []
        for fit in self.study["fits"]:
            where = self.ctx["fits_dir"] / "models" / fit["entry"]
            where.mkdir(parents=True)
            (where / "model_params.flax").write_bytes(f"weights of {fit['id']}".encode())
            (where / "model_config.yaml").write_text(f"fit: {fit['id']}\n")
            files = {name: tf.file_sha256(where / name) for name in tf.MODEL_FILES}
            record = record_of(self.study, fit["id"], model={"files": files, "best_validation_loss": 0.01},
                               seconds={"fit": 3600.0}, channels={"body": fit["recipe"], "counts": {"train": 8640, "val": 8}})
            write(where / "trained_filter.json", record)
            self.records[fit["entry"]] = record
            self.entries[fit["entry"]] = tf.entry_record(fit["entry"], record, record["sha256"])
            names += [f"models/{fit['entry']}/{name}" for name in tf.MODEL_FILES + ("trained_filter.json",)]
        write(self.ctx["fits_dir"] / tool.FILES_RECORD, tf.files_record(self.ctx["fits_dir"], "station-a", names))
        write(self.root / "approval.json", tf.approval_of(PLAN, {"schema": tool.COST_SCHEMA}, "Unit Gate",
                                                          "2026-12-17T00:00:00Z", "station", "handed_over",
                                                          jax_platform="cpu"))
        write(self.ctx["probe_root"] / "station-a" / tool.PROBE_RECORD,
              probe_of(STATION, True, route="handed_over", platform="cpu"))
        write(self.ctx["probe_root"] / "spark-a" / tool.PROBE_RECORD, probe_of(SPARK, False, (0.9, 0.5, 0.4001, 0.35)))
        write(self.ctx["job_dir"] / "job.json", {"plan": self.ctx["plan"], "commit": "f" * 40, "uncommitted": []})
        self.write_run()

    def rows(self):
        scores, labels = [0.1, 0.2, 0.3, 0.4, 0.9, 0.05], [0, 0, 0, 0, 1, 1]
        made = []
        for name, entry in self.entries.items():
            artifact = {"seed": "seed-1", "id": "ws-100-cnn-o2-s1", "sha256": "a" * 64}
            point = tf.own_point(name, artifact, scores, labels, "validation", name, 0.01)
            made.append({"schema": tf.ROW_SCHEMA, "label": tf.LABEL, "labels": [tf.LABEL, "functional", "tv_direct"],
                         "cell": tf.cell_ids()[name], "family": "F9", "channel_filter": name, "group": "validation",
                         "trained_configuration": tf.configuration_of(entry), "graded": False, "artifact": artifact,
                         "windows": 6, "at_version_1": tf.decisions(scores, labels, 0.25),
                         "at_own_point": tf.decisions(scores, labels, point["threshold"]["logit"]), "point": point,
                         "area_under_curve": tf.area_under_curve(scores, labels)})
        return made

    def pair(self, session="i18-filter-cccc"):
        def arm(name):
            engine = {"name": f"module-{name}-s07-l5", "builder_level": 5, "kind": "module", "channel_filter": name}
            calls = {"samples": 990, "calls": 1000, "crc_failed": 0, "service_ns": {"p50": 900000, "p99": 1200000}}
            return {"session": session, "rows": [{"mode": mode, "labels": ["tv_direct", "call_timed", tf.LABEL],
                                                   "engines": [engine], "calls": calls} for mode in ("stream", "graph")]}
        return {"schema": tf.PAIR_SCHEMA, "label": tf.LABEL, "status": "executed", "session": session,
                "control": "free_energy_filter", "entry": "ai_tukey_filter_site",
                "arms": {name: arm(name) for name in ("free_energy_filter", "ai_tukey_filter_site")}}

    def write_run(self, **changes):
        points = {key: {"passed": True} for key in self.study["proof"]["points"]}
        points["lowering"]["engines"] = {str(slot): {"engines": 1, "recorded": True} for slot in self.study["proof"]["slots"]}
        points["engine_and_reference"]["measured"] = {"filtered": {"largest_absolute": 0.001}}
        level = {"decoded": 10, "grids": 12, "post_eq_sinr_db_mean": 11.5}
        run = {"schema": tf.RUN_SCHEMA, "label": tf.LABEL, "index": tf.INDEX, "plan_sha256": PLAN, "host": self.ctx["host"],
               "commit": "f" * 40, "protocol_seal": tool.SEAL_OF_VERSION_1 + "0" * 48, "framework": {"commit": "ec862e6"},
               "proof": {name: {"passed": True, "points": json.loads(json.dumps(points)), "failed": []}
                         for name in self.entries},
               "entries_with_a_row": list(self.entries),
               "engines": [{"files": {"tap.bin": "5" * 64}, "gpu": {"name": "NVIDIA GB10"}, "channel_filter": name}
                           for name in self.entries],
               "rows": self.rows(), "captures": ["validation-00", "validation-01"],
               "radio": {name: {"all": dict(level), "snr_db=10": dict(level)} for name in self.entries},
               "version_1_beside": None, "timed_pair": self.pair()}
        run.update(changes)
        path = self.ctx["job_dir"] / "filter_run.json"
        path.unlink(missing_ok=True)
        write(path, tf.sealed(run))
        return run

    def grade(self, case, mode="gate"):
        """One case of the driver on this job: (did it pass, its grader)."""
        grader = driver.Grader()
        setup = {"config": {"mode": mode}, "ctx": self.ctx, "out": self.root / "out", "half": driver.half_of(self.ctx)}
        return driver.RUNNERS[case](setup, grader), grader


def lines_of(grader, kind="FAIL"):
    return [line for line in grader.lines if line.startswith(kind)]


def driver_lines(text):
    """The lines of a grader that a case kept as one text, for lines_of."""
    return type("Lines", (), {"lines": text.splitlines()})()


class Configuration(unittest.TestCase):
    def test_the_configurations_and_the_gate_file_are_read_as_they_are(self):
        check, gate = driver.load_config(CHECK), driver.load_config(GATE)
        self.assertEqual((check["mode"], gate["mode"]), ("check", "gate"))
        self.assertEqual(check["study"], "experiments/infocom_ws/addendum/filter/filter.json")
        self.assertEqual(driver.CASES[("check", "fits")], ("seal", "environment", "probe", "cost"))
        self.assertEqual(driver.CASES[("check", "rows")], ("seal", "environment", "probe", "level", "entry", "unit", "cost"))
        self.assertEqual(driver.CASES[("gate", "rows")], ("seal", "fits", "proof", "rows", "unit", "timed", "records"))
        self.assertTrue(all(case in driver.RUNNERS for cases in driver.CASES.values() for case in cases))
        gate_file = json.loads(GATE_FILE.read_text(encoding="ascii"))
        self.assertEqual((gate_file["index"], gate_file["selector"], gate_file["accepts"]),
                         ("I-18", driver.SELECTOR, "BUILD ACCEPTED"))
        self.assertEqual(gate_file["driver"], {"script": "tests/integration/trained_filter.py",
                                               "config": "configs/integration/trained_filter.json",
                                               "check_config": "configs/integration/trained_filter_check.json",
                                               "output": "trained_filter", "holds_host": True})
        self.assertIn("tests/unit/test_trained_filter_driver.py", gate_file["unit"])
        self.assertTrue(all((ROOT / module).is_file() for module in gate_file["unit"]))
        self.assertEqual((gate_file["build"], gate_file["built"], gate_file["deployed"]), ([], False, False))
        with tempfile.TemporaryDirectory() as scratch:
            path = write(Path(scratch) / "config.json", dict(gate, mode="reduced"))
            with self.assertRaisesRegex(driver.ConfigError, "with the mode check or gate"):
                driver.load_config(path)

    def test_the_plan_resolves_in_both_modes_for_both_hosts_and_launches_nothing(self):
        for config, host, cases in ((CHECK, "spark-ecf8", "seal, environment, probe, level, entry, unit, cost"),
                                    (CHECK, "ai-ran-foundry", "seal, environment, probe, cost"),
                                    (GATE, "spark-ecf8", "seal, fits, proof, rows, unit, timed, records")):
            said = io.StringIO()
            with contextlib.redirect_stdout(said), mock.patch.dict(os.environ):
                os.environ.pop("ISAC_STATION", None)
                self.assertEqual(driver.main(["--config", str(config), "--plan", "--host", host]), 0)
            text = said.getvalue()
            self.assertIn(f"cases of the mode {driver.load_config(config)['mode']} on the", text)
            self.assertIn(cases, text)
            self.assertIn("nothing was launched or written", text)
            self.assertIn("USER@STATION:CHECKOUT", text)                       # the address of a host is no value of the tree

    def test_each_host_runs_its_half(self):
        study = tf.load_study(ROOT / "experiments/infocom_ws/addendum/filter/filter.json")
        self.assertEqual(driver.half_of({"study": study, "host": SPARK}), "rows")
        self.assertEqual(driver.half_of({"study": study, "host": STATION}), "fits")


class Seal(unittest.TestCase):
    def test_no_file_that_version_1_holds_by_hash_has_other_bytes_in_this_tree(self):
        count, changed = driver.held_files()
        self.assertEqual(changed, [])
        self.assertGreaterEqual(count, 9)       # the four files of the runner, the lists, three records, the reduction
        grader = driver.Grader()
        self.assertTrue(driver.run_seal({}, grader), lines_of(grader))
        self.assertIn("bbea9c4d8c3cad00", grader.lines[0])

    def test_a_changed_file_of_version_1_is_named(self):
        import shutil
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            shutil.copytree(ROOT / "experiments/infocom_ws", root / "experiments/infocom_ws")
            reduce = driver.load_script("ws_reduce")
            for name in ("scripts/run_workshop.py", "scripts/ws_stage.py", "src/ocudu_cuda_isac/evaluation/campaign.py",
                         "src/ocudu_cuda_isac/evaluation/workshop.py") + tuple(reduce.CODE):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, root / name)
            self.assertEqual(driver.held_files(root)[1], [])
            with open(root / "scripts/ws_stage.py", "a", encoding="ascii") as stream:
                stream.write("# a line of a later step\n")
            (root / "experiments/infocom_ws/campaign/lists.json").write_text("{}\n")
            self.assertEqual(driver.held_files(root)[1], ["experiments/infocom_ws/campaign/lists.json", "scripts/ws_stage.py"])
            with open(root / "src/ocudu_cuda_isac/evaluation/reduction.py", "a", encoding="ascii") as stream:
                stream.write("# a line of a later step\n")
            self.assertIn("the reduction, one of scripts/ws_reduce.py", driver.held_files(root)[1][-1])


class Routes(unittest.TestCase):
    """The route of the DM-RS of the trainer, by what the plugin of the pin answers on a host."""

    ANSWERED = {"dmrs": {"answered": True, "call": {"slot_number": 0, "n_dmrs_id": 0}}}
    REFUSED = {"dmrs": {"answered": False, "problem": "RuntimeError: Failed to build TensorRT engine",
                        "tensorrt": ["[TRT] [E] Target GPU SM 103 is not supported by this TensorRT release."]}}

    def test_the_plugin_is_the_route_where_it_answers_and_a_handed_over_dmrs_where_it_does_not(self):
        with tempfile.TemporaryDirectory() as scratch:
            ctx = {"probe_root": Path(scratch) / "probe"}
            self.assertEqual(tool.dmrs_route(ctx, self.ANSWERED), ("plugin", None))
            self.assertEqual(tool.dmrs_route(ctx, self.REFUSED), (None, ctx["probe_root"] / "dmrs"))
            write(ctx["probe_root"] / "dmrs" / "dmrs.json", {"schema": "filter-dmrs/v1"})
            self.assertEqual(tool.dmrs_route(ctx, self.REFUSED), ("handed_over", ctx["probe_root"] / "dmrs"))
            self.assertEqual(tool.dmrs_route(ctx, self.ANSWERED), ("plugin", None))

    def test_the_platform_of_a_host_is_the_first_on_which_every_operation_of_the_trainer_passes(self):
        ctx = {"study": tf.load_study(ROOT / "experiments/infocom_ws/addendum/filter/filter.json")}
        self.assertEqual(tool.jax_platform(ctx, about_of()), "cuda")
        station = about_of(cuda=GB300)
        self.assertEqual(station["jax"]["platforms"], ["cpu"])
        self.assertEqual(tool.jax_platform(ctx, station), "cpu")
        said = tool.operations_said(station, "cuda")
        self.assertIn("dot_eager died SIGABRT (Status: INTERNAL: ptxas exited", said)
        self.assertIn("tcgen05.alloc' not supported on .target 'sm_101'", said)
        self.assertNotIn("fft", said)
        self.assertEqual(tool.operations_said(station, "cpu"), "every operation passed")
        # A product that lives and is not that of NumPy is no pass: no flag of XLA is a platform.
        wrong = about_of(cuda={"dot_eager": {"result": "wrong", "largest_relative": 0.31}})
        self.assertEqual(tool.jax_platform(ctx, wrong), "cpu")
        self.assertIn("dot_eager wrong, 0.31 from NumPy", tool.operations_said(wrong, "cuda"))
        neither = about_of(cuda=GB300, cpu={"fft": {"result": "exit 1", "error": "ImportError: no jax"}})
        self.assertIsNone(tool.jax_platform(ctx, neither))
        with self.assertRaisesRegex(tool.JobError, "pass on no platform of JAX on this host. On cuda: dot_eager died "
                                                   "SIGABRT.* On cpu: fft exit 1 .ImportError: no jax."):
            tool.need_platform(dict(ctx), neither, ROOT / "results/runs/x/describe.log")
        self.assertIsNone(tool.jax_platform(ctx, {"jax": {"computed": True}}))      # the answer of an older container tool

    def test_the_environment_case_states_what_the_gpu_refused_and_passes_on_the_platform_that_holds(self):
        study = tf.load_study(ROOT / "experiments/infocom_ws/addendum/filter/filter.json")
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            write(root / "area" / driver.fr.BUILD_RECORD, {"image": "image-of-the-pin", "parts": {
                "configure": {"status": 0}, "build-untimed": {"status": 0}}})
            write(root / "probe" / "dmrs" / "dmrs.json", {"schema": "filter-dmrs/v1"})
            answer = {"sionna": {"found": True, "version": "1.2.1"},
                      "dmrs": {"answered": False, "problem": "RuntimeError", "tensorrt": ["[TRT] [E] SM 103 is not supported"]}}
            kept = tool.describe
            self.addCleanup(lambda: setattr(tool, "describe", kept))

            def case(about):
                tool.describe = lambda ctx, log: dict(about, **answer)
                ctx = {"study": study, "host": STATION, "fw": {"area": root / "area"}, "probe_root": root / "probe",
                       "plan": {"pin": {"commit": "ec862e6" + "0" * 33, "files": {"trainer.py": "1" * 64}}}}
                grader = driver.Grader()
                passed = driver.run_environment({"ctx": ctx, "out": root / "out", "half": "fits",
                                                 "config": {"mode": "check"}}, grader)
                return passed, "\n".join(grader.lines), ctx

            passed, text, ctx = case(about_of(cuda=GB300))                  # the GB300 on 2026-12-17
            self.assertTrue(passed, text)
            self.assertEqual(ctx["platform"], "cpu")
            self.assertIn("NOTE  I-18 environment on the platform cuda of JAX, NVIDIA GB300 (compute capability 10.3), these "
                          "operations of the trainer do not pass: dot_eager died SIGABRT (Status: INTERNAL: ptxas", text)
            self.assertIn("PASS  I-18 environment jax: JAX 0.5.3 passes every operation that the trainer asks of it on the "
                          "platform cpu of this host (TFRT_CPU_0)", text)
            self.assertIn("the route handed_over", text)
            passed, text, ctx = case(about_of())                             # a GPU that JAX knows
            self.assertTrue(passed, text)
            self.assertEqual(ctx["platform"], "cuda")
            self.assertNotIn("do not pass", text)
            passed, text, ctx = case(about_of(cuda=GB300, cpu={"fft": {"result": "exit 1", "error": "no jax"}}))
            self.assertFalse(passed)
            self.assertIn("FAIL  I-18 environment jax: the operations of the trainer pass on no platform of JAX", text)
            self.assertIn("FAIL  I-18 environment jax", lines_of(driver_lines(text))[0])

    def test_a_command_that_computes_with_jax_is_given_the_platform_of_its_host_and_no_other_command_is(self):
        said = []
        kept = tool.fr.docker
        tool.fr.docker = lambda plan, script, log, timeout, mounts=(): (said.append(script), (0, ""))[1]
        self.addCleanup(lambda: setattr(tool.fr, "docker", kept))
        settings = {"mount": "/pin", "python": "venv/bin/python", "adapter_mount": "/adapter", "env_file": "env"}
        ctx = {"fw": {"study": {"framework": settings}}, "platform": "cpu"}
        for command in ("fit", "predict", "features", "generate", "describe", "dmrs", "channels"):
            tool.fit_tool(ctx, command, ["--output", "/out"], "log", 60, [])
        prefix = "RAN_ENV_PYTHON_FILE=/pin/env /pin/venv/bin/python /adapter/filter_fit.py "
        self.assertEqual(said[:4], [prefix + f"--jax-platform cpu {command} --output /out"
                                    for command in ("fit", "predict", "features", "generate")])
        self.assertEqual(said[4:], [prefix + f"{command} --output /out" for command in ("describe", "dmrs", "channels")])
        del said[:]
        tool.fit_tool({"fw": ctx["fw"]}, "fit", [], "log", 60, [])
        self.assertEqual(said, [prefix + "fit"])
        adapter = (ROOT / "adapters/aerial_framework/filter_fit.py").read_text()
        self.assertIn('parser.add_argument("--jax-platform", default="cuda", choices=PLATFORMS)', adapter)
        self.assertIn('PLATFORMS = ("cuda", "cpu")', adapter)
        self.assertEqual(tf.PLATFORMS, ("cuda", "cpu"))

    def test_the_commands_between_the_hosts_carry_the_dmrs_there_and_the_probe_and_the_fits_back(self):
        ctx = {"probe_root": ROOT / "results/runs/i18-probe-0123", "fits_dir": ROOT / "results/runs/i18-fits-4567"}
        first, second, third = tool.commands_between_hosts(ctx, "user@station:checkout/")
        self.assertEqual(first, "rsync -a --mkpath results/runs/i18-probe-0123/dmrs/ "
                                "user@station:checkout/results/runs/i18-probe-0123/dmrs/")
        self.assertTrue(second.startswith("rsync -a --mkpath --exclude=/second/ user@station:checkout/results/runs/"
                                          "i18-probe-0123/"))
        self.assertEqual(third, "python scripts/trained_filter.py take --source user@station:checkout/results/runs/"
                                "i18-fits-4567")
        words = tool.take_command("user@station:fits/", Path("/here/fits"))
        self.assertEqual((words[0], words[-2], words[-1]), ("rsync", "user@station:fits/", "/here/fits/"))
        self.assertIn("--include=/models/***", words)
        self.assertEqual(words[-3], "--exclude=*")                             # the channels of a fit stay on its host
        self.assertFalse(any("station" in text or "@" in text for text in (ROOT / "scripts/trained_filter.py").read_text()
                             .split("commands_between_hosts(ctx, station=None)")[0].splitlines()
                             if "rsync" in text and "USER@" not in text))

    def test_the_fit_of_a_probe_on_two_hosts_is_held_epoch_by_epoch(self):
        tolerance = {"absolute": 0.002, "relative": 0.05}
        mine, theirs = probe_of(SPARK, False, (0.9, 0.5, 0.4001, 0.35)), probe_of(STATION, True)
        found = tool.probe_parity(mine, theirs, tolerance)
        self.assertTrue(found["within"])
        self.assertEqual((found["epochs"], found["same_model"], found["hosts"]), (4, False, ["spark-a", "station-a"]))
        self.assertAlmostEqual(found["largest"], 0.0001, places=6)
        apart = tool.probe_parity(probe_of(SPARK, False, (0.9, 0.5, 0.48, 0.35)), theirs, tolerance)
        self.assertFalse(apart["within"])
        other = probe_of(SPARK, False)
        other["channels"]["files"]["train_data.safetensors"]["sha256"] = "9" * 64
        self.assertFalse(tool.probe_parity(other, theirs, tolerance)["within"])    # the same loss on other channels
        short = probe_of(SPARK, False, (0.9, 0.5))
        self.assertIn("hold 2 and 4 epochs", tool.probe_parity(short, theirs, tolerance)["problem"])
        self.assertFalse(tool.probe_parity(probe_of(SPARK, False, (0.9, 0.5, float("nan"), 0.35)), theirs, tolerance)["within"])


def features_of(noise_apart=0.2, levels=(10.0, 20.0), trainer_offset=-1.79):
    """What features of the container answers of two opportunities: the trainer on the stored channel of each, and the
    wrapper on its grid, whose noise lies noise_apart dB above that of the trainer."""
    trainer, wrapper = [], []
    for number, level in enumerate(levels):
        noise = 29.1 - level
        trainer.append({"key": f"opportunity-{number}", "snr_db": level, "trainer_snr_db": level + trainer_offset,
                        "noise_power": 10 ** (-level / 10), "signal_power": 0.662, "gain": 1.0, "mean_power": 0.618,
                        "noise_db": [noise] * 4, "energy_db": [62.5] * 4, "cumulative_power": [[0.0, 0.5, 1.0]] * 4})
        wrapper.append({"sequence": number, "opportunity_key": f"key-{number}", "slot": 7,
                        "noise_db": [[noise + noise_apart] * 4, [noise] * 4], "energy_db": [[62.6] * 4, [62.5] * 4],
                        "cumulative_power": [[[0.0, 0.51, 1.0]] * 4, [[0.0, 0.5, 1.0]] * 4]})
    return {"trainer": trainer, "wrapper": wrapper, "bodies": {}, "gain": 1.0, "hyperparameters": {"fft_size": 2048}}


class Level(unittest.TestCase):
    """The inputs of the model at inference against those of its fit, before a fit is approved."""

    def setUp(self):
        self.study = tf.load_study(ROOT / "experiments/infocom_ws/addendum/filter/filter.json")
        self.tolerance = self.study["proof"]["tolerance"]["inputs"]

    def test_the_two_sides_are_compared_by_the_level_of_the_set_with_the_level_of_the_trainer_beside_it(self):
        found = tool.compare_inputs(features_of(), self.tolerance)
        self.assertTrue(found["within"])
        self.assertEqual((found["compared"], sorted(found["by_noise_level"])), (2, ["10", "20"]))
        self.assertAlmostEqual(found["by_noise_level"]["10"]["trainer_snr_db"], 8.21)
        self.assertAlmostEqual(found["by_noise_level"]["10"]["largest"]["noise_db"], 0.2)
        row = found["rows"][0]
        self.assertEqual((row["snr_db"], row["noise_power"], row["signal_power"]), (10.0, 0.1, 0.662))
        self.assertAlmostEqual(row["trainer_snr_db"], 8.21)
        said = tool.inputs_said(found)
        self.assertIn("10 dB of the set, 8.21 dB by the definition of the trainer", said)
        self.assertIn("20 dB of the set, 18.21 dB by the definition of the trainer", said)
        # What the first quick check on the Spark read at 10 dB: 2.21 dB against a declared 1.5 dB.
        found = tool.compare_inputs(features_of(noise_apart=2.21), self.tolerance)
        self.assertFalse(found["within"])
        self.assertEqual([row["within"] for row in found["rows"]], [False, False])

    def test_the_study_declares_the_noise_power_that_the_trainer_is_given_and_the_tool_carries_it(self):
        noise = self.study["proof"]["inputs_noise"]
        self.assertEqual((noise["power"], tf.INPUTS_NOISE_POWER), ("grid", "grid"))
        for word in ("apply_dmrs_to_channel", "(grid_gain sigma)^2", "A fit is not touched by this"):
            self.assertIn(word, noise["rule"])
        self.assertIn("times the gain", noise["gain"])
        # No tolerance of the proof was changed by the declaration.
        self.assertEqual(self.tolerance, {"total_energy_db": 1.0, "noise_db": 1.5, "cumulative_power": 0.05})
        text = (ROOT / "scripts/trained_filter.py").read_text()
        self.assertIn('"noise_power": facts["noise_power"]', text)
        adapter = (ROOT / "adapters/aerial_framework/filter_fit.py").read_text()
        self.assertIn("made[\"trainer\"].append(stored_inputs(trainer, config, setup, channel, item, gain, mine))", adapter)
        self.assertIn("trainer.apply_dmrs_to_channel(", adapter)

    # Two grid gains of ws_pusch_100 as its hosts read them on 2026-12-17, each times the declared scale of the tap: that
    # of the first entries, which the Spark wrote, and that of the entry at which the station stopped. How many levels
    # the set holds is the figure of a case here, and the quick check states the one of the set.
    ONE = {"by": "entry", "entries": 2, "distinct": 1, "factor": {"min": 1262.5227620289716, "max": 1262.5227620289716},
           "spread_db": 0.0}
    TWO = {"by": "entry", "entries": 504, "distinct": 2, "factor": {"min": 1037.9622, "max": 1262.5227620289716},
           "spread_db": 1.7011}

    def case(self, features, set_levels=None):
        """The level case of the quick check on what a container would have answered: (passed, lines, the finding)."""
        study = self.study
        kept = (tool.inputs_check, tool.site_sample)
        self.addCleanup(lambda: (setattr(tool, "inputs_check", kept[0]), setattr(tool, "site_sample", kept[1])))
        tool.inputs_check = lambda ctx, out, log, **named: tool.compare_inputs(features, self.tolerance)
        whole = set_levels or {"found": {"set": "ws_pusch_100", "counts": {"train": 360, "val": 144}, "level": self.TWO},
                               "problem": None}
        tool.site_sample = lambda ctx, out, log: {
            "agree": True, "counts": {"train": 24, "val": 24}, "level": self.ONE, "set_levels": whole,
            "parts": {"train": {"read": {"shape": [24, 3276, 14, 4], "dtype": "complex64"}}}}
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        grader = driver.Grader()
        setup = {"ctx": {"study": study, "host": SPARK}, "out": Path(scratch.name), "config": {"mode": "check"}}
        passed = driver.run_level(setup, grader)
        return passed, grader, setup["level"]

    def test_the_level_case_grades_the_comparison(self):
        levels = tuple(self.study["noise_levels_db"])
        passed, grader, found = self.case(features_of(levels=levels))
        self.assertTrue(passed, lines_of(grader))
        self.assertTrue(found["within"])
        self.assertTrue(any(line.startswith("PASS  I-18 level inputs: the two lie within the declared tolerance")
                            for line in grader.lines), grader.lines)
        self.assertFalse(any("Nothing is graded" in line for line in grader.lines))
        passed, grader, found = self.case(features_of(noise_apart=2.21, levels=levels))
        self.assertFalse(passed)
        failed = lines_of(grader)
        self.assertEqual(len(failed), 1, failed)
        self.assertIn("FAIL  I-18 level inputs: the two lie beyond the declared tolerance", failed[0])
        self.assertIn(f"on {len(levels)} of {len(levels)} opportunities, first opportunity-0 at 10 dB", failed[0])
        self.assertIn("so no cost is approved on this run", failed[0])
        self.assertFalse(found["within"])

    def test_the_level_case_states_the_levels_of_the_whole_set_and_fails_where_an_entry_gives_none(self):
        levels = tuple(self.study["noise_levels_db"])
        passed, grader, _ = self.case(features_of(levels=levels))
        self.assertTrue(passed, lines_of(grader))
        text = "\n".join(grader.lines)
        self.assertIn("PASS  I-18 level channels of the room: the channels of the first training and the first validation "
                      "entry of ws_pusch_100, written as the fits read them (24 and 24 channels, each at the level of the "
                      "tap for its entry, one factor of 1262.52 on 2 entries)", text)
        self.assertIn("PASS  I-18 level levels of the set: every entry that a fit on ws_pusch_100 reads gives the level at "
                      "which the tap presents it, from its manifest: 360 training and 144 validation entries, 2 factors "
                      "from 1037.96 to 1262.52 on 504 entries, 1.70 dB apart. A channel is written at the level of its "
                      "own entry", text)
        refused = {"found": None, "problem": "the entry ep-55b12dba275d of episodes/ep-55b12dba275d gives no level"}
        passed, grader, _ = self.case(features_of(levels=levels), refused)
        self.assertFalse(passed)
        failed = lines_of(grader)
        self.assertEqual(len(failed), 1, failed)
        self.assertIn("FAIL  I-18 level levels of the set: an entry that a fit on ws_pusch_100 reads gives no level, and "
                      "the job of the fits would stop at it: the entry ep-55b12dba275d", failed[0])
        self.assertEqual(driver.levels_said(self.ONE), "one factor of 1262.52 on 2 entries")

    def test_the_sample_of_the_room_forms_the_levels_of_the_whole_set_beside_its_first_entries(self):
        text = (ROOT / "scripts/trained_filter.py").read_text()
        self.assertIn('whole = {"found": fc.site_levels(ctx["set_dir"], ctx["protocol"]), "problem": None}', text)
        self.assertIn('"set_levels": whole', text)

    def test_a_cost_is_approved_only_where_the_level_case_held(self):
        cost = {"schema": tool.COST_SCHEMA, "plan_sha256": PLAN, "level_within_declared_tolerance": True}
        self.assertIsNone(tool.cost_refusal(cost, PLAN))
        for value in (False, None, "true", 1):
            said = tool.cost_refusal(dict(cost, level_within_declared_tolerance=value), PLAN)
            self.assertIn("did not find the inputs of the model within the declared tolerance of the sixth point", said)
            self.assertIn("make check-i18 on the Spark with its case level passed", said)
        self.assertIn("level_within_declared_tolerance is null", tool.cost_refusal(
            dict(cost, level_within_declared_tolerance=None), PLAN))
        for other in (dict(cost, plan_sha256="d" * 64), dict(cost, schema="another/v1"), None):
            self.assertIn("the cost of a changed plan is measured again", tool.cost_refusal(other, PLAN))
        args = type("Arguments", (), {"cost": None, "fits_host": "station", "dmrs_route": None, "jax_platform": None,
                                      "by": "Unit Gate", "jobs": 1, "note": None})()
        with tempfile.TemporaryDirectory() as scratch:
            args.cost = write(Path(scratch) / "cost.json", dict(cost, level_within_declared_tolerance=False))
            with self.assertRaisesRegex(tool.JobError, "cost.json is not approved: its quick check did not find"):
                tool.command_approve({"plan": {"sha256": PLAN}}, args)


class Unfinished(unittest.TestCase):
    """A generation that did not end is started again by the tool, and a body with its record is kept."""

    def test_a_directory_of_a_generation_without_its_record_is_removed_and_generated_again(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        out = Path(scratch.name) / "channels" / "package"
        asked = []

        def container(ctx, command, arguments, log, timeout, mounts):
            asked.append(command)
            self.assertFalse(out.exists())                                  # the generator of the pin wants a new directory
            write(out / "generate.json", {"counts": {"train": 3}})
            return 0, ""
        kept = (tool.fit_tool, tool.pin_file)
        tool.fit_tool, tool.pin_file = container, lambda ctx, key: ("/pin/config.yaml", "1" * 64)
        self.addCleanup(lambda: (setattr(tool, "fit_tool", kept[0]), setattr(tool, "pin_file", kept[1])))
        out.mkdir(parents=True)
        (out / "train_data.safetensors").write_bytes(b"x" * 2 ** 20)
        with contextlib.redirect_stdout(io.StringIO()) as said:
            made = tool.generate({}, "generator_config", {}, 42, out, Path(scratch.name) / "generate.log")
        self.assertEqual((made, asked), ({"counts": {"train": 3}}, ["generate"]))
        self.assertIn("held 0.0 GiB of a generation that did not end, with no record: removed, and the generation starts "
                      "again", said.getvalue())
        self.assertFalse((out / "train_data.safetensors").exists())
        # A body with its record is read and not generated again.
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(tool.generate({}, "generator_config", {}, 42, out, Path(scratch.name) / "generate.log"), made)
        self.assertEqual((asked, said.getvalue()), (["generate"], ""))


class Rehearsal(unittest.TestCase):
    """The last stage of the fits, asked of the model of the probe before the fits are started."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.ctx = {"probe_root": self.root / "probe", "host": STATION, "platform": "cpu"}
        self.asked = []
        kept = tool.fit_tool
        self.addCleanup(lambda: setattr(tool, "fit_tool", kept))
        self.status = 0

        def container(ctx, command, arguments, log, timeout, mounts):
            self.asked.append((command, [str(word) for word in arguments]))
            if self.status == 0:
                write(arguments[arguments.index("--output") + 1],
                      {"count": 2, "tau": [80.0, 120.5], "alpha": [0.25, float("nan")], "jax": {"platform": "cpu"}})
            return self.status, "Traceback: the loader of the pin found no model"
        tool.fit_tool = container

    def test_a_host_without_a_model_of_a_probe_rehearses_nothing_and_says_so(self):
        said = []
        self.assertIsNone(tool.rehearse_predict(self.ctx, self.root / "fits", self.root / "logs", said.append))
        self.assertIn("holds no model of a probe of this host", said[0])
        self.assertEqual(self.asked, [])

    @unittest.skipIf(np is None, NEEDS)
    def test_the_window_of_the_probe_is_predicted_once_on_the_inputs_of_the_fits_and_a_failed_command_ends_the_job(self):
        model = self.root / "probe" / "station-a" / "fit" / "checkpoints"
        for name in tf.MODEL_FILES:
            write(model / name, {})
        said = []
        found = tool.rehearse_predict(self.ctx, self.root / "fits", self.root / "logs", said.append)
        self.assertEqual(found["count"], 2)
        command, arguments = self.asked[0]
        self.assertEqual(command, "predict")
        self.assertEqual(arguments[:4], ["--model", str(model), "--inputs", str(self.root / "fits/predict/inputs.npz")])
        self.assertTrue((self.root / "fits/predict/inputs.npz").is_file())           # the inputs of the fits, written once
        self.assertTrue((self.root / "fits/rehearsal/predict-probe.json").is_file())
        # What the model of the probe predicts is stated and held to nothing: one of its four values is no number.
        self.assertIn("2 windows by JAX on cpu, 3 of 4 values of them numbers", said[0])
        tool.rehearse_predict(self.ctx, self.root / "fits", self.root / "logs", said.append)
        self.assertEqual(len(self.asked), 1)                                         # read, and not made again
        self.status = 1
        (self.root / "fits/rehearsal/predict-probe.json").unlink()
        with self.assertRaisesRegex(tool.JobError, "the window of a model on the fixed inputs"):
            tool.rehearse_predict(self.ctx, self.root / "fits", self.root / "logs", said.append)


class Continued(unittest.TestCase):
    """A job that is started again on another commit says so in its record, and keeps what ended."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = write(Path(scratch.name) / "job.json", {"schema": "filter-fits-job/v1", "plan": {"sha256": PLAN},
                                                            "commit": "5670bb3" + "0" * 33, "uncommitted": []})
        self.ctx = {"plan": {"sha256": PLAN}}

    def test_a_start_on_the_same_commit_changes_nothing_and_one_on_another_is_recorded_once(self):
        before = self.path.read_text()
        with contextlib.redirect_stdout(io.StringIO()) as said:
            tool.continued(self.path, self.ctx, "5670bb3" + "0" * 33, [])
        self.assertEqual((self.path.read_text(), said.getvalue()), (before, ""))
        with contextlib.redirect_stdout(io.StringIO()) as said:
            job = tool.continued(self.path, self.ctx, "abcdef1" + "0" * 33, [])
        self.assertIn("the job began on the commit 5670bb300000 and continues on abcdef100000", said.getvalue())
        self.assertEqual(job["commit"], "5670bb3" + "0" * 33)                # where it began stays where it began
        self.assertEqual([item["commit"] for item in job["continued"]], ["abcdef1" + "0" * 33])
        with contextlib.redirect_stdout(io.StringIO()) as said:
            tool.continued(self.path, self.ctx, "abcdef1" + "0" * 33, [])
            tool.continued(self.path, self.ctx, "1234567" + "0" * 33, [" M scripts/x.py"])
        job = json.loads(self.path.read_text())
        self.assertEqual([item["commit"][:7] for item in job["continued"]], ["abcdef1", "1234567"])
        self.assertEqual(job["continued"][1]["uncommitted"], [" M scripts/x.py"])

    def test_a_record_of_another_plan_is_not_continued(self):
        with self.assertRaisesRegex(tool.JobError, "is of the plan cccccccccccccccc, and the tree holds dddddddddddddddd"):
            tool.continued(self.path, {"plan": {"sha256": "d" * 64}}, "5670bb3" + "0" * 33, [])


class Radio(unittest.TestCase):
    """The radio by noise level: the transport blocks that came back, by their payload, and what the equalizer left."""

    def test_a_decode_is_counted_by_its_payload_and_the_flags_of_the_outer_receiver_of_the_pin_by_nothing(self):
        with tempfile.TemporaryDirectory() as scratch:
            lines = []
            for number, (level, equal, sinr) in enumerate(((10.0, False, 3.0), (10.0, True, 5.0), (30.0, True, 21.0))):
                # As the pin returns them: its CRC passed and no code block in error, whatever the payload is.
                lines.append({"episode_key": f"e{level:g}", "sequence": number, "post_eq": {"sinr_db": [sinr, None]},
                              "decode": {"payload_equal": equal, "crc_ok": True, "code_block_errors": 0}})
            (Path(scratch) / "replay.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
            found = tool.replay_lines(scratch, lambda key: float(key[1:]))
        self.assertEqual(sorted(found), ["all", "snr_db=10", "snr_db=30"])
        self.assertEqual(found["snr_db=10"], {"grids": 2, "decoded": 1, "sinr_count": 2, "post_eq_sinr_db_mean": 4.0})
        self.assertEqual((found["all"]["grids"], found["all"]["decoded"]), (3, 2))
        for held in found.values():
            self.assertFalse({"crc_ok", "code_block_errors"} & set(held))
        total = tool.add_lines(tool.add_lines({}, found), found)
        self.assertEqual((total["all"]["grids"], total["all"]["decoded"], total["all"]["sinr_count"]), (6, 4, 6))
        self.assertFalse({"crc_ok", "code_block_errors"} & set(total["all"]))
        self.assertNotIn("code blocks in error, ", DRIVER.read_text().split("def run_rows")[1].split("def run_")[0])


class ProbeDecode(unittest.TestCase):
    """What the decoder returned of the unity vector through the engine of the probe and without lowering."""

    @staticmethod
    def line(engine, reference, **more):
        made = {"decode": {"payload_equal": engine, "payload_sha256": "a" * 64, "crc_ok": True, "code_block_errors": 0},
                "reference": {"decode": {"payload_equal": reference, "payload_sha256": "b" * 64, "crc_ok": True},
                              "agreement": {"filtered": {"largest_reference": 0.521484375},
                                            "matched_filter": {"largest_reference": 1.0625}}},
                "post_eq": {"sinr_db": [-16.25868034362793]}}
        made.update(more)
        return made

    def test_the_outcome_of_the_two_is_graded_and_the_bytes_of_a_failed_decode_are_compared_by_nothing(self):
        # What the Spark read on 2026-12-17: neither returned the block, each CRC flag was set, and the bytes differed.
        found = driver.decode_outcome(self.line(False, False))
        self.assertEqual((found["engine"], found["reference"], found["agree"]), (False, False, True))
        self.assertIn("neither returns the transport block under this model", found["states"])
        found = driver.decode_outcome(self.line(True, True))
        self.assertTrue(found["agree"])
        self.assertIn("both return the transport block of the unity vector", found["states"])
        for engine, reference, said in ((True, False, "the engine returns the transport block of the unity vector and the "
                                                      "function without lowering does not return it"),
                                        (False, True, "the engine does not return the transport block of the unity vector "
                                                      "and the function without lowering returns it")):
            found = driver.decode_outcome(self.line(engine, reference))
            self.assertFalse(found["agree"])
            self.assertIn(said, found["states"])
            self.assertIn("do not decode alike", found["states"])
        for line in ({}, None, {"decode": {"payload_equal": True}}, {"decode": {}, "reference": {"decode": {}}}):
            found = driver.decode_outcome(line)
            self.assertFalse(found["agree"])
            self.assertIn("left no decode", found["states"])

    def test_what_the_model_of_the_probe_leaves_of_a_unity_channel_is_stated_with_its_measure_and_graded_by_nothing(self):
        line = self.line(False, False)
        said = driver.probe_decode_note(line, driver.decode_outcome(line), {"delay_compensation_samples": 0.0})
        self.assertIn("did NOT return: the SINR behind the equalizer is -16.26 dB and the largest filtered estimate is "
                      "0.521 where that of the matched filter is 1.062", said)
        self.assertIn("flags the CRC of this block as passed, with 0 code blocks in error: its flags are no proof", said)
        self.assertIn("fitted with a delay compensation of 0 samples", said)
        self.assertIn("The recipes of the study compensate 50 samples", said)
        self.assertIn("Stated and not graded", said)
        said = driver.probe_decode_note(line, driver.decode_outcome(line), None)
        self.assertIn("with a delay compensation that the replay did not record", said)
        line = self.line(True, True)
        said = driver.probe_decode_note(line, driver.decode_outcome(line), {"delay_compensation_samples": 0.0})
        self.assertIn("the transport block of the unity vector returned", said)
        # The note says what the study holds: the file of the package compensates 50 samples, and no recipe of the
        # study is allowed to differ from that file in a key of the model.
        study = tf.load_study(ROOT / "experiments/infocom_ws/addendum/filter/filter.json")
        self.assertIn("a delay compensation of 50 samples", study["pin"]["package_recipe"]["read"])
        for recipe in study["recipes"].values():
            self.assertFalse([key for key in recipe.get("differs") or [] if key.startswith("model.")])


class Cost(unittest.TestCase):
    """What the job costs, from the probes of the two hosts."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.job = Job(scratch.name)

    def test_the_hours_of_a_fit_follow_the_line_through_two_sizes_and_its_epochs(self):
        study, probe = self.job.study, probe_of(STATION, True)
        found = tool.host_cost(study, probe)
        slope = (150.0 - 40.0) / (2048 - 512)
        self.assertAlmostEqual(found["seconds_per_channel_of_an_epoch"], slope)
        package = found["fits"]["package-a"]
        self.assertEqual((package["channels"], package["epochs"]), (65536, 10))
        self.assertAlmostEqual(package["hours"], (40.0 + slope * (65536 - 512)) * 10 / 3600)
        site = found["fits"]["site-a"]
        self.assertEqual((site["channels"], site["epochs"]), (8640 + 3456, 65))
        self.assertAlmostEqual(found["hours"]["fits_one_behind_the_other"], sum(item["hours"] for item in found["fits"].values()))
        self.assertAlmostEqual(found["hours"]["with_every_fit_made_once_more"], 3 * found["hours"]["fits_one_behind_the_other"])
        self.assertEqual(found["dmrs_route"], "plugin")
        fallen = tool.host_cost(study, probe, 16384)
        self.assertEqual((fallen["fits"]["package-b"]["channels"], fallen["fits"]["package-b"]["epochs"]), (16384, 40))

    def test_the_peak_of_a_host_is_the_larger_of_its_generator_and_its_trainer(self):
        peak = driver.peak_of(probe_of(STATION, True))
        self.assertAlmostEqual(peak(2048), max(2 * 2 ** 30 + 2048 * 3 * 2 ** 20, 4 * 2 ** 30 + 2048 * 2 ** 21), delta=2 ** 24)
        # Where the first channels were those of another host, the generator was measured at one size: a line through
        # the origin, which overstates it.
        one = driver.peak_of(probe_of(SPARK, False))
        self.assertGreaterEqual(one(16384), peak(16384))

    def test_the_cost_of_the_quick_check_binds_the_plan_names_both_hosts_and_is_what_the_approval_reads(self):
        ctx, out = self.job.ctx, self.job.root / "out"
        out.mkdir()
        kept = (tool.free_memory_bytes, tool.kept_captures)
        tool.free_memory_bytes = lambda: 100 * 2 ** 30
        tool.kept_captures = lambda ctx_: (None, [({"opportunities": 1200}, None)] * 4)
        self.addCleanup(lambda: (setattr(tool, "free_memory_bytes", kept[0]), setattr(tool, "kept_captures", kept[1])))
        grader = driver.Grader()
        setup = {"ctx": ctx, "out": out, "probe": probe_of(SPARK, False), "config": {"mode": "check"}, "half": "rows"}
        self.assertTrue(driver.run_cost(setup, grader), lines_of(grader))
        cost = json.loads((out / "cost.json").read_text())
        self.assertEqual((cost["schema"], cost["plan_sha256"], sorted(cost["hosts"])), (tool.COST_SCHEMA, PLAN, ["spark", "station"]))
        self.assertEqual(cost["hosts"]["station"]["dmrs_route"], "handed_over")
        self.assertEqual((cost["hosts"]["station"]["jax_platform"], cost["hosts"]["spark"]["jax_platform"]), ("cpu", "cuda"))
        self.assertEqual(cost["hosts"]["station"]["fits"]["package-a"]["channels"], 65536)
        self.assertIn(cost["fallback_package_channels"], (2048, 4096, 8192, 16384))
        self.assertEqual(cost["hosts"]["spark"]["fallback"]["package_channels"], cost["fallback_package_channels"])
        self.assertEqual(cost["rows"]["validation"], {"captures": 4, "opportunities": 4800})
        approval = tf.approval_of(PLAN, cost, "Unit Gate", "2026-12-17T00:00:00Z", "station",
                                  cost["hosts"]["station"]["dmrs_route"],
                                  jax_platform=cost["hosts"]["station"]["jax_platform"])
        self.assertEqual(tf.check_approval(approval, PLAN)["dmrs_route"], "handed_over")
        self.assertEqual(approval["jax_platform"], "cpu")
        self.assertEqual(tool.package_channels(dict(ctx, host=STATION), approval), 65536)
        self.assertEqual(tool.package_channels(ctx, approval), cost["fallback_package_channels"])
        with self.assertRaisesRegex(tool.JobError, "the approval names no count of the channels of the package"):
            tool.package_channels(ctx, dict(approval, cost={}))

    def test_a_job_does_not_start_without_the_approval_of_the_plan_that_the_tree_holds(self):
        ctx = self.job.ctx
        with self.assertRaisesRegex(tool.JobError, "the cost of this job is not approved"):
            tool.approval_of(ctx, self.job.root / "absent.json")
        self.assertEqual(tool.approval_of(ctx, self.job.root / "approval.json")["fits_host"], "station")
        other = dict(ctx, plan=dict(ctx["plan"], sha256="d" * 64))
        with self.assertRaisesRegex(tool.JobError, "a changed plan is reviewed and approved again"):
            tool.approval_of(other, self.job.root / "approval.json")


class Gate(unittest.TestCase):
    """The cases of the acceptance on a job that the case wrote, and one seeded fault for each thing that it holds."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.job = Job(scratch.name)
        kept = tool.APPROVAL
        tool.APPROVAL = self.job.root / "approval.json"
        self.addCleanup(lambda: setattr(tool, "APPROVAL", kept))

    def test_every_case_that_reads_the_job_passes_on_a_whole_job(self):
        for case in ("fits", "proof", "rows", "timed", "records"):
            passed, grader = self.job.grade(case)
            self.assertTrue(passed, (case, lines_of(grader)))
            self.assertEqual(lines_of(grader), [])
        _, grader = self.job.grade("fits")
        text = "\n".join(grader.lines)
        self.assertIn("4 fits of station-a", text)
        self.assertIn("the DM-RS of the trainer by the route handed_over", text)
        self.assertIn("by JAX on cpu", text)
        self.assertIn("a fit there is a fit here", text)
        _, grader = self.job.grade("rows")
        self.assertIn("4 rows on validation windows of 2 captures", "\n".join(grader.lines))
        self.assertIn("Stated and no condition", "\n".join(grader.lines))

    def test_fits_that_were_not_taken_or_not_approved_or_whose_files_changed_fail(self):
        (self.job.ctx["fits_dir"] / "models" / "ai_tukey_filter" / "model_params.flax").write_bytes(b"other weights")
        passed, grader = self.job.grade("fits")
        self.assertFalse(passed)
        self.assertIn("model_params.flax has the hash", lines_of(grader)[0])
        tool.APPROVAL = self.job.root / "absent.json"
        passed, grader = self.job.grade("fits")
        self.assertIn("the cost of this job is not approved", lines_of(grader)[0])

    def test_fits_of_another_host_without_the_probe_of_both_hosts_fail(self):
        (self.job.ctx["probe_root"] / "spark-a" / tool.PROBE_RECORD).unlink()
        passed, grader = self.job.grade("fits")
        self.assertFalse(passed)
        self.assertIn("does not hold the probe of both of ['spark-a', 'station-a']", lines_of(grader)[0])
        write(self.job.ctx["probe_root"] / "spark-a" / tool.PROBE_RECORD, probe_of(SPARK, False, (0.9, 0.5, 0.6, 0.35)))
        passed, grader = self.job.grade("fits")
        self.assertFalse(passed)
        self.assertIn("a fit there is a fit here", lines_of(grader)[0])

    def test_a_job_whose_half_on_the_spark_has_not_ended_fails_every_case_that_reads_it(self):
        (self.job.ctx["job_dir"] / "filter_run.json").unlink()
        for case in ("proof", "rows", "timed", "records"):
            passed, grader = self.job.grade(case)
            self.assertFalse(passed)
            self.assertIn("python scripts/trained_filter.py run", lines_of(grader)[0])
        self.job.write_run()
        path = self.job.ctx["job_dir"] / "filter_run.json"
        path.write_text(path.read_text().replace('"index": "I-18"', '"index": "I-19"'))
        passed, grader = self.job.grade("records")
        self.assertIn("does not have the hash it names", lines_of(grader)[0])

    def test_an_entry_without_a_whole_proof_has_no_row_and_a_job_without_one_proven_entry_fails(self):
        run = self.job.write_run()
        proof = run["proof"]
        proof["ai_tukey_filter_b"].update(passed=False, failed=["unity"])
        proof["ai_tukey_filter_b"]["points"]["unity"]["passed"] = False
        self.job.write_run(proof=proof, entries_with_a_row=[name for name in proof if name != "ai_tukey_filter_b"])
        passed, grader = self.job.grade("proof")
        self.assertTrue(passed, lines_of(grader))
        text = "\n".join(grader.lines)
        self.assertIn("ai_tukey_filter_b: ", text)
        self.assertIn("unity FAILED", text)
        self.assertIn("It has no row: unity", text)
        self.assertIn("3 of 4 entries passed every point of their proof", text)
        self.job.write_run(entries_with_a_row=[])
        passed, grader = self.job.grade("proof")
        self.assertFalse(passed)
        self.assertIn("0 of 4 entries passed", lines_of(grader)[0])
        del proof["ai_tukey_filter_site"]
        self.job.write_run(proof=proof)
        passed, grader = self.job.grade("proof")
        self.assertIn("proof every entry", lines_of(grader)[0])

    def test_a_row_without_its_label_its_configuration_or_its_own_point_fails(self):
        for change, said in ((lambda row: row.update(labels=["functional"]), "carries the label addendum"),
                             (lambda row: row.pop("trained_configuration"), "does not name its trained configuration"),
                             (lambda row: row["point"].update(channel_filter="free_energy_filter"), "the row is of"),
                             (lambda row: row["point"].update(read={"negatives": 4, "positives": 2}),
                              "formed from 2 target-present scores")):
            rows = self.job.rows()
            change(rows[1])
            self.job.write_run(rows=rows)
            passed, grader = self.job.grade("rows")
            self.assertFalse(passed)
            self.assertIn(said, lines_of(grader)[0])
        self.job.write_run(rows=[])
        self.assertFalse(self.job.grade("rows")[0])

    def test_a_blocked_pair_is_stated_and_a_pair_of_two_sessions_fails(self):
        self.job.write_run(timed_pair={"schema": tf.PAIR_SCHEMA, "label": tf.LABEL, "status": "blocked",
                                       "reason": "the part build-timed of the build of the pin is not built on this host"})
        passed, grader = self.job.grade("timed")
        self.assertTrue(passed)
        self.assertEqual(lines_of(grader, "PASS"), [])
        self.assertIn("is a blocked cell: the part build-timed", lines_of(grader, "NOTE")[0])
        pair = self.job.pair()
        pair["arms"]["ai_tukey_filter_site"]["session"] = "another-session"
        self.job.write_run(timed_pair=pair)
        passed, grader = self.job.grade("timed")
        self.assertFalse(passed)
        self.assertIn("a pair is timed in one session", lines_of(grader)[0])
        pair = self.job.pair()
        pair["arms"]["free_energy_filter"]["rows"][0]["engines"][0]["builder_level"] = 0
        self.job.write_run(timed_pair=pair)
        self.assertIn("a timed row needs level 5", lines_of(self.job.grade("timed")[1])[0])

    def test_a_record_of_another_plan_or_seal_or_with_a_row_of_no_planned_cell_fails(self):
        for change, said in ((dict(plan_sha256="d" * 64), "records record"),
                             (dict(label="primary"), "records record"),
                             (dict(protocol_seal="0" * 64), "records seal")):
            self.job.write_run(**change)
            passed, grader = self.job.grade("records")
            self.assertFalse(passed)
            self.assertIn(said, lines_of(grader)[0])
        rows = self.job.rows()
        rows[0]["cell"] = "f9-100-framework-o3-free_energy"
        self.job.write_run(rows=rows)
        self.assertIn("records cells", lines_of(self.job.grade("records")[1])[0])

    def test_the_unit_case_holds_the_lists_and_refuses_a_launch_before_the_freeze(self):
        # The tree of this case holds no frozen record of the addendum, whatever this checkout holds: I-20 freezes it.
        kept = driver.addendum.require_frozen
        driver.addendum.require_frozen = lambda: kept(self.job.root)
        self.addCleanup(lambda: setattr(driver.addendum, "require_frozen", kept))
        passed, grader = self.job.grade("unit", "check")
        self.assertTrue(passed, lines_of(grader))
        text = "\n".join(grader.lines)
        self.assertIn("passes the sealed checker of lists", text)
        self.assertIn("a launch of the unit on held-out entries is refused: the addendum is not frozen", text)
        self.assertIn("the unit framework-tukey-100 replays the entries of the study, ai_tukey_filter, ai_tukey_filter_b", text)
        driver.addendum.require_frozen = lambda: {"schema": "ws-addendum/v1"}
        passed, grader = self.job.grade("unit", "gate")
        self.assertTrue(passed, lines_of(grader))
        self.assertIn("the record of the addendum is frozen", "\n".join(lines_of(grader, "NOTE")))

    def test_a_whole_run_of_the_gate_writes_its_grade_and_fails_where_the_job_is_not_there(self):
        kept = (tool.resolve, driver.fr.Host)
        ctx = self.job.ctx
        tool.resolve = lambda study, host=None: ctx

        class Free:
            def __init__(self, *unused):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *unused):
                return False

        driver.fr.Host = Free
        self.addCleanup(lambda: (setattr(tool, "resolve", kept[0]), setattr(driver.fr, "Host", kept[1])))
        out = self.job.root / "run-a" / "trained_filter"
        out.parent.mkdir()
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            self.assertEqual(driver.main(["--config", str(GATE), "--output-dir", str(out)]), 0, said.getvalue())
        grade = json.loads((out / "grade.json").read_text())
        self.assertEqual((grade["judgment"], grade["hardware_gate"], grade["cases"], grade["cases_passed"],
                          grade["checks_failed"], grade["mode"], grade["half"]), ("pass", "closed", 7, 7, 0, "gate", "rows"))
        self.assertTrue((out / "grade.txt").read_text(encoding="ascii").splitlines()[-1].startswith("trained_filter: 7 of 7"))
        self.assertEqual(json.loads((out / "manifest.json").read_text())["launched"], "nothing")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            driver.main(["--config", str(GATE), "--output-dir", str(out)])       # evidence is never overwritten
        (ctx["job_dir"] / "filter_run.json").unlink()
        out = self.job.root / "run-b" / "trained_filter"
        out.parent.mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--config", str(GATE), "--output-dir", str(out)]), 1)
        grade = json.loads((out / "grade.json").read_text())
        self.assertEqual((grade["judgment"], grade["cases_passed"]), ("fail", 3))
        self.assertTrue(grade["hardware_gate"].startswith("open"))


if __name__ == "__main__":
    unittest.main()
