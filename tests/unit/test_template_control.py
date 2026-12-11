#!/usr/bin/env python3
"""Unit tests of the statistics on the input of the cuSense-like chain (implementation index I-06.5).

ocudu_cuda_isac.sensing.template_control on hand-checkable windows: the delay bin of the declared
bound at both cells, the energy of a window against the one template of the chain and against
the nearest of one template for each clutter state, the sign of a return that adds in phase and
of one that adds against the background, the delay statistic against its formula, and what the
module refuses: a template that was given a window of another group or a target-present window,
and a statistic that is handed the clutter state of a window it scores. The template and the
difference are those of the accepted front end, and the pooled template is held against it.

The module is of the sensing package, whose import rule (tests/unit/test_core_imports.py, of the
demonstration suite) imports every module of the package on a host without NumPy and on one
without PyTorch, and leaves out by name the modules of Sprints 3.3 to 3.6 that need either. A
host that has both, as the DGX Spark, cannot fail that test for a module of a later step. The
class HostTests holds the rule on every host: it starts an interpreter that refuses to import
the libraries and imports what the frozen test imports there.

    python tests/unit/test_template_control.py -v
"""

import importlib.util
import inspect
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
try:
    import numpy as np
except ImportError:  # the gate of the step runs where NumPy is
    np = None
try:  # the template and the difference are those of the accepted front end, which imports PyTorch
    import torch  # noqa: F401
except ImportError:
    torch = None

NEEDS = "the statistics need NumPy and the accepted front end, which needs PyTorch"
PACKAGE = "ocudu_cuda_isac.sensing"
SOURCE = ROOT / "src/ocudu_cuda_isac/sensing"
LIBRARIES = ("numpy", "torch", "onnx", "onnxruntime")
# The modules that tests/unit/test_core_imports.py leaves out by the end of their name: on a host without
# NumPy, and on a host with NumPy and without PyTorch. That module is frozen, so the two lists do not grow.
LEFT_OUT = {"without NumPy": (".features", ".presence", ".cusense", ".cusense_cnn", ".export", ".runtime"),
            "without PyTorch": (".presence", ".cusense", ".cusense_cnn", ".export")}
REFUSED = {"without NumPy": LIBRARIES, "without PyTorch": ("torch", "onnx", "onnxruntime")}
RX, POSITIONS, SYMBOLS = 2, 64, 2
SPEC = {"spec_id": "unit-control", "support": {"rx": RX, "subcarriers": POSITIONS, "dmrs_symbols": SYMBOLS}}
CALIBRATION = {"group": "training", "label": 0, "windows": 4, "sha256": "a" * 64}


def background(seed):
    """A static channel [A, K, S] of one clutter state, with a magnitude well above a return of 0.2.

    In complex64, as a window tensor and a template are stored: a window that equals a template
    equals it to the last bit.
    """
    generator = np.random.Generator(np.random.PCG64(seed))
    magnitude = 1.0 + 0.5 * generator.random((RX, POSITIONS, 1))
    phase = np.exp(2j * np.pi * generator.random((RX, POSITIONS, 1)))
    return np.repeat(magnitude * phase, SYMBOLS, axis=2).astype(np.complex64)


def rows_of(count, split="training", label=0):
    return [{"window": f"1/{index:02d}/7", "split": split, "label": label} for index in range(count)]


def stack(*windows):
    means = np.stack(windows)
    return means, np.ones(means.shape, dtype=np.uint32)


def module_names():
    """The modules of the sensing package, as the frozen test names them."""
    found = []
    for path in sorted(SOURCE.rglob("*.py")):
        parts = list(path.relative_to(SOURCE.parents[1]).with_suffix("").parts)
        found.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return found


def import_on(host):
    """Import what the frozen test imports on such a host, in an interpreter that refuses the libraries."""
    names = [name for name in module_names() if not name.endswith(LEFT_OUT[host])]
    # An entry None of sys.modules makes the import of that name an ImportError, as on a host without it.
    script = ("import importlib, json, sys\n"
              f"for name in {list(REFUSED[host])!r}:\n"
              "    sys.modules[name] = None\n"
              f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
              "failed = {}\n"
              f"for name in {names!r}:\n"
              "    try:\n"
              "        importlib.import_module(name)\n"
              "    except ImportError as error:\n"
              "        failed[name] = str(error)\n"
              "print(json.dumps(failed))\n")
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300, check=False)
    return names, result


class HostTests(unittest.TestCase):
    """The import rule of the sensing package on the hosts of the hosted checks, held on every host."""

    def test_the_package_imports_on_a_host_without_numpy_and_on_one_without_pytorch(self):
        for host in LEFT_OUT:
            if host == "without PyTorch" and importlib.util.find_spec("numpy") is None:
                continue  # this host is the first one, and has no second
            with self.subTest(host=host):
                names, result = import_on(host)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), {}, f"a module of the sensing package does not import {host}: "
                                 "import the library in the functions that use it")
                self.assertIn(f"{PACKAGE}.template_control", names)
                self.assertIn(f"{PACKAGE}.windows", names)
                self.assertIn(f"{PACKAGE}.sources.srs", names)

    def test_the_lists_are_those_of_the_frozen_test(self):
        text = (ROOT / "tests/unit/test_core_imports.py").read_text(encoding="ascii")
        for host, endings in LEFT_OUT.items():
            with self.subTest(host=host):
                self.assertIn("(" + ", ".join(f'"{ending}"' for ending in endings) + ")", " ".join(text.split()))
        self.assertIn('LIBRARIES = ("numpy", "torch", "onnx", "onnxruntime")', text)

    def test_the_module_imports_the_standard_library_alone(self):
        script = ("import sys\n"
                  f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
                  "import ocudu_cuda_isac.sensing.template_control as control\n"
                  f"held = [name for name in {list(LIBRARIES)!r} if name in sys.modules]\n"
                  "held += [name for name in sys.modules if name.startswith('ocudu_cuda_isac.sensing.')\n"
                  "         and not name.endswith('.template_control')]\n"
                  "print(control.RUNTIME, sorted(held))\n")
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "reference []")


@unittest.skipIf(np is None or torch is None, NEEDS)
class TemplateControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ocudu_cuda_isac.sensing import cusense
        from ocudu_cuda_isac.sensing import template_control as control
        cls.cusense, cls.control = cusense, control
        cls.first, cls.second = background(1), background(2)
        means, counts = stack(cls.first, cls.first, cls.second, cls.second)
        cls.means, cls.counts = means, counts
        cls.states = ["c0_empty", "c0_empty", "c1_cabinet", "c1_cabinet"]
        cls.templates = control.fit_templates(rows_of(4), means, counts, cls.states)

    def test_the_runtime_is_that_of_the_accepted_front_end(self):
        # The module writes the name out and does not import the front end for it.
        self.assertEqual(self.control.RUNTIME, self.cusense.RUNTIME)

    def test_the_delay_bound_of_200_ns_is_bin_4_at_20_mhz_and_bin_20_at_100_mhz(self):
        control = self.control
        # 306 pilots at 60 kHz and 612 subcarriers at 30 kHz span the same band: a bin is 54.47 ns wide.
        for positions, spacing, wanted, width in ((306, 60e3, 4, 54.47), (612, 30e3, 4, 54.47),
                                                  (1638, 60e3, 20, 10.18), (3276, 30e3, 20, 10.18)):
            self.assertEqual(control.delay_bin(200.0, positions, spacing), wanted, positions)
            self.assertAlmostEqual(1e9 / (positions * spacing), width, places=2)
        # The bound is rounded up to a whole bin, a bound inside the first bin reads the bins 0 and 1, and a
        # bound that is a whole count of bins is that bin.
        self.assertEqual(control.delay_bin(54.0, 306, 60e3), 1)
        self.assertEqual(control.delay_bin(55.0, 306, 60e3), 2)
        self.assertEqual(control.delay_bin(1e9 * 3 / (64 * 60e3), 64, 60e3), 3)
        for bound, positions in ((1e6, 64), (200.0, 3), (0.0, 64)):
            with self.assertRaises(control.TemplateError):
                control.delay_bin(bound, positions, 60e3)

    def test_the_pooled_template_is_the_one_template_of_the_accepted_front_end(self):
        pooled = self.cusense.fit_template(rows_of(4), self.means, self.counts)
        mine = self.templates[self.control.POOLED]
        self.assertTrue(np.array_equal(mine["values"], pooled["values"]))
        self.assertTrue(np.array_equal(mine["count"], pooled["count"]))
        self.assertEqual(mine["fitted_on"], pooled["fitted_on"])
        self.assertEqual(sorted(self.templates), ["c0_empty", "c1_cabinet", "pooled"])
        self.assertEqual(self.templates["c1_cabinet"]["fitted_on"]["windows"], 2)
        self.assertEqual(int(mine["count"].max()), 4)

    def test_a_window_that_equals_its_template_has_an_energy_of_zero(self):
        control = self.control
        one = control.fit_templates(rows_of(2), *stack(self.first, self.first), ["c0_empty", "c0_empty"])
        found, nearest = control.score_window(self.first, np.ones(self.first.shape, dtype=np.uint32), one, 4)
        self.assertEqual((found["template_energy"], found["template_energy_nearest"], nearest), (0.0, 0.0, "c0_empty"))
        self.assertEqual(found["template_delay"], 0.0)

    def test_a_window_of_another_clutter_state_has_a_nearest_energy_of_zero_and_a_pooled_energy_above_it(self):
        control = self.control
        scores, nearest = control.score(*stack(self.second, self.first), self.templates, 4)
        self.assertEqual(nearest, ["c1_cabinet", "c0_empty"])
        self.assertEqual(scores["template_energy_nearest"], [0.0, 0.0])
        for value in scores["template_energy"]:
            self.assertGreater(value, 1e-3)
        # The energy against the pooled template is that of the room between its states, and of no target.
        pooled = self.templates[control.POOLED]["values"]
        wanted = float(((np.abs(self.second.astype(np.complex128))
                         - np.abs(pooled.astype(np.complex128))).mean(axis=2) ** 2).mean())
        self.assertAlmostEqual(scores["template_energy"][0], wanted, places=12)

    def test_a_return_in_phase_and_one_against_the_background_give_opposite_signs_and_one_energy(self):
        control = self.control
        template = self.templates["c0_empty"]
        unit = self.first / np.abs(self.first)
        count = np.ones(self.first.shape, dtype=np.uint32)
        d_plus, valid = control.difference(self.first + 0.2 * unit, count, template)
        d_minus, _ = control.difference(self.first - 0.2 * unit, count, template)
        self.assertTrue(valid.all())
        self.assertTrue(np.allclose(d_plus, 0.2, atol=1e-6) and np.allclose(d_minus, -0.2, atol=1e-6))
        self.assertAlmostEqual(control.energy(d_plus, valid), control.energy(d_minus, valid), places=6)
        self.assertAlmostEqual(control.energy(d_plus, valid), 0.04, places=6)
        # A position without a valid sample is in no energy.
        some = valid.copy()
        some[:, ::2] = False
        wide = d_plus.copy()
        wide[:, ::2] = 9.0
        self.assertAlmostEqual(control.energy(wide, some), 0.04, places=6)
        self.assertEqual(control.energy(wide, np.zeros(valid.shape, dtype=bool)), 0.0)

    def test_the_delay_statistic_is_the_low_bins_over_the_median_of_the_others_summed_over_the_antennas(self):
        control = self.control
        generator = np.random.Generator(np.random.PCG64(7))
        noise = 1e-3 * generator.standard_normal((RX, POSITIONS))
        k = np.arange(POSITIONS)
        near = noise + 0.1 * np.cos(2 * np.pi * 2 * k / POSITIONS)[None, :]   # a ripple of two cycles: delay bin 2
        far = noise + 0.1 * np.cos(2 * np.pi * 20 * k / POSITIONS)[None, :]   # of twenty cycles: delay bin 20
        low = 4
        for d in (near, far):
            power = (np.abs(np.fft.rfft(d, axis=1)) ** 2).sum(axis=0)
            self.assertAlmostEqual(control.delay_ratio(d, low), power[:low + 1].mean() / np.median(power[low + 1:]))
        self.assertGreater(control.delay_ratio(near, low), 1e4)
        self.assertLess(control.delay_ratio(far, low), 10.0)
        # The power is summed over the antennas before the ratio: one antenna with the ripple is enough.
        single = noise.copy()
        single[0] += 0.1 * np.cos(2 * np.pi * 2 * k / POSITIONS)
        self.assertGreater(control.delay_ratio(single, low), 1e3)
        with self.assertRaisesRegex(control.TemplateError, "leaves no bin above it"):
            control.delay_ratio(near, POSITIONS // 2)
        # A window with a near return scores above one of the same room without it, with the template of its state.
        window = self.first * (1.0 + 0.1 * np.cos(2 * np.pi * 2 * k / POSITIONS))[None, :, None]
        found, nearest = control.score_window(window, np.ones(window.shape, dtype=np.uint32), self.templates, low)
        self.assertEqual(nearest, "c0_empty")
        self.assertGreater(found["template_delay"], 100.0)

    def test_a_template_given_a_validation_or_a_target_present_window_is_refused(self):
        control = self.control
        rows = rows_of(4)
        rows[1]["split"] = "validation"
        with self.assertRaisesRegex(control.TemplateError, "of the validation split was given to the fit of the template"):
            control.fit_templates(rows, self.means, self.counts, self.states)
        rows = rows_of(4)
        rows[2]["label"] = 1
        with self.assertRaisesRegex(control.TemplateError, "target-present window"):
            control.fit_templates(rows, self.means, self.counts, self.states)
        for states in (self.states[:3], ["pooled"] * 4, [None] * 4):
            with self.assertRaises(control.TemplateError):
                control.fit_templates(rows_of(4), self.means, self.counts, states)

    def test_a_statistic_that_reads_the_clutter_state_of_a_window_it_scores_is_refused(self):
        control = self.control
        means, counts = stack(self.first)
        with self.assertRaisesRegex(control.TemplateError, "never an input of a statistic"):
            control.score(means, counts, self.templates, 4, states=["c0_empty"])
        # The function that scores one window has no argument through which a state could be handed to it.
        self.assertEqual(list(inspect.signature(control.score_window).parameters), ["mean", "count", "templates", "low"])
        with self.assertRaisesRegex(control.TemplateError, "one template for each clutter state"):
            control.score(means, counts, {control.POOLED: self.templates[control.POOLED]}, 4)

    def test_the_templates_are_an_artifact_that_is_verified_by_its_hashes(self):
        control = self.control
        delay = {"bound_ns": 200.0, "bin": 1, "bins_read": 2}
        with tempfile.TemporaryDirectory() as temporary:
            where = Path(temporary) / "o2"
            manifest = control.write_templates(where, self.templates, SPEC, CALIBRATION, delay)
            again, opened = control.open_templates(where, manifest["sha256"])
            self.assertEqual(again, manifest)
            self.assertEqual((manifest["calibration"], manifest["delay"], sorted(manifest["statistics"])),
                             (CALIBRATION, delay, sorted(control.STATISTICS)))
            for name, template in self.templates.items():
                self.assertTrue(np.array_equal(opened[name]["values"], template["values"]))
                self.assertTrue(np.array_equal(opened[name]["count"], template["count"]))
            self.assertEqual(manifest["templates"]["c0_empty"]["state"], "c0_empty")
            self.assertIsNone(manifest["templates"][control.POOLED]["state"])
            with self.assertRaisesRegex(control.TemplateError, "never overwritten"):
                control.write_templates(where, self.templates, SPEC, CALIBRATION, delay)
            with self.assertRaisesRegex(control.TemplateError, "was asked for"):
                control.open_templates(where, "0" * 64)
            (where / "note.txt").write_text("x")
            with self.assertRaisesRegex(control.TemplateError, "does not list"):
                control.open_templates(where)
            (where / "note.txt").unlink()
            path = where / "c1_cabinet.c64"
            data = bytearray(path.read_bytes())
            data[0] ^= 1
            path.write_bytes(bytes(data))
            with self.assertRaisesRegex(control.TemplateError, "the background was altered"):
                control.open_templates(where)
            for calibration in (dict(CALIBRATION, group="validation"), dict(CALIBRATION, label=1)):
                with self.assertRaisesRegex(control.TemplateError, "target-absent windows of the training group"):
                    control.write_templates(Path(temporary) / "other", self.templates, SPEC, calibration, delay)
            other = dict(SPEC, support=dict(SPEC["support"], subcarriers=POSITIONS + 2))
            with self.assertRaisesRegex(control.TemplateError, "has the shape"):
                control.write_templates(Path(temporary) / "wide", self.templates, other, CALIBRATION, delay)


if __name__ == "__main__":
    unittest.main()
