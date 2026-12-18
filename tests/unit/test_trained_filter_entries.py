"""Unit gate of implementation index I-18, the entries of the adapter: python tests/unit/test_trained_filter_entries.py

An entry of the trained channel filter in the adapter of the pinned Aerial Framework
(adapters/aerial_framework/filter_entries.py, and what tap.py and replay.py take of it), and
the names under which the importer and the receiver comparison know it. The cases hold what
the card of the step asks of an entry: one without a model, with one file of two, or with a
file whose hash is not that of its record is refused with the name of the file; an engine that
was lowered for one model is refused for the record of another by its static hash; the three
filters of step I-10 keep the static hashes that their engines were lowered with; a model that
was supplied says by whom; and the names of the adapter are those of the records.

Turned off by these cases, with the case that holds it elsewhere: the reader of the pin for a
model directory, load_model_config_from_yaml, which is imported in the container of the
Framework alone. A stand-in answers with the hyperparameters of a file of its own format. The
quick check of the step lowers and replays an entry through the reader of the pin, on the
Spark. And jax.numpy with the trainer of the pin, where the noise level that the trainer is
asked for is formed (filter_fit.py): NumPy and a trainer of two functions stand in, and the
level case of the quick check forms the inputs by the trainer of the pin, on the Spark.

No case reads a result of this checkout, a GPU or the state of the host it runs on.

    python tests/unit/test_trained_filter_entries.py -v
"""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the gain of a grid and the noise level that the trainer is asked for are formed with NumPy"
IMPORTED = "the importer and the receiver comparison, which know an entry by its name, are NumPy where they are imported"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
# The hosted workflow runs the twin suite on two interpreters without NumPy, where this module loads: the adapter
# and the records import the standard library and take NumPy inside their functions, so the cases of the names of
# the adapter, of a model, of an engine and of the platform run there, and the cases of the importer, of the
# receiver comparison, of the gain and of the noise level skip.
if np is not None:
    from ocudu_cuda_isac.episodes import framework_pusch as importer  # noqa: E402
    from ocudu_cuda_isac.evaluation import receivers  # noqa: E402
from ocudu_cuda_isac.evaluation import framework_pusch as framework  # noqa: E402
from ocudu_cuda_isac.evaluation import trained_filter as tf  # noqa: E402

ADAPTER = ROOT / "adapters/aerial_framework"
INNER = {"slot_number": 7, "n_dmrs_id": 0, "start_prb": 0, "n_prb": 273, "qam_bits": 2, "dmrs_sym_idxs": [2, 11],
         "energy": 2.0}
# The static hashes of the three filters of step I-10 for the grant above, formed by the adapter as it was before
# this step touched it (the tree of 2026-12-16): an engine of that step is still the engine of its record.
STATIC_OF_I10 = {"free_energy_filter": "32bab46762d79a6c4cf348c5397a09448b6ea50d2d1cf209dd980cbc9c166e91",
                 "weighted_threshold_filter": "33f1ffb7e2e1befdcdc73d67f3546ecbc1ca79f4e4f8e8538fc649e4154658cb",
                 "identity_filter": "de161261ea80fa79dfbfec1a10a8bfa47cae22474c3b48504edc2f2cb502ef25"}


def load_adapter(name):
    spec = importlib.util.spec_from_file_location(f"adapter_i18_{name}", ADAPTER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


replay = load_adapter("replay")
tap = replay.tap
entries = tap.filter_entries
fit = load_adapter("filter_fit")


def read_stand_in(where):
    """What the reader of the pin returns for a model directory, as far as an engine record takes it."""
    values = json.loads((Path(where) / "model_config.yaml").read_text())
    return types.SimpleNamespace(model_dir=str(where), **{key: values.get(key) for key in entries.HYPERPARAMETERS})


def write_entry(root, name, weights=b"weights of a fit", gain=1.0, **record):
    """One entry below out/ of a copy of the pinned tree, as the tool of the step writes it."""
    where = Path(root) / entries.AREA / name
    where.mkdir(parents=True)
    (where / "model_params.flax").write_bytes(weights)
    (where / "model_config.yaml").write_text(json.dumps({key: index for index, key in enumerate(entries.HYPERPARAMETERS)}))
    made = {"schema": entries.ENTRY_SCHEMA, "entry": name, "method": entries.METHOD,
            "model": {"files": {item: entries.file_sha256(where / item) for item in entries.MODEL_FILES}},
            "gain": {"value": gain}}
    made.update(record)
    (where / entries.ENTRY_FILE).write_text(json.dumps(made))
    return where


class Names(unittest.TestCase):
    """The names of an entry are the same in the adapter, the records, the importer and the receiver comparison."""

    def test_the_entry_names_of_the_adapter_are_those_of_the_records(self):
        self.assertEqual(entries.NAMES, tf.ENTRY_NAMES)
        self.assertEqual((entries.PROBE, entries.RELEASED, entries.METHOD), (tf.PROBE, tf.RELEASED, tf.METHOD))
        self.assertEqual(entries.names(), tf.ENTRY_NAMES + (tf.PROBE,))
        self.assertEqual(tuple(entries.MODEL_FILES), tf.MODEL_FILES)
        self.assertEqual(entries.ENTRY_SCHEMA, tf.ENTRY_SCHEMA)
        self.assertEqual(set(tf.ENTRY_SHORT), set(entries.names()))

    @unittest.skipIf(np is None, IMPORTED)
    def test_the_three_filters_of_step_i10_stay_the_filters_of_its_study_and_the_entries_stand_behind_them(self):
        self.assertEqual(tap.FILTERS, framework.FILTERS)
        self.assertEqual(tap.FILTERS, importer.FILTERS)
        self.assertEqual(tap.filter_names(), tap.FILTERS + entries.names())
        self.assertEqual(importer.FILTER_NAMES, tap.filter_names())
        self.assertEqual(importer.FILTER_NAMES[:3], importer.FILTERS)          # an index of a filter of I-10 is unchanged
        for name in tap.FILTERS:
            self.assertEqual(tap.filter_method(name), name)
            self.assertFalse(entries.is_entry(name))
        for name in entries.names():
            self.assertEqual(tap.filter_method(name), "ai_tukey_filter")
        self.assertFalse(entries.is_entry("ai_tukey_filter_c"))
        with self.assertRaisesRegex(entries.EntryError, "is no entry of the trained filter"):
            entries.directory("free_energy_filter", "/tree")

    @unittest.skipIf(np is None, IMPORTED)
    def test_a_cell_of_the_receiver_comparison_names_an_entry_by_its_short_name(self):
        self.assertEqual(receivers.cell_id("aerial_framework", "o3", "free_energy_filter"), "f9-100-framework-o3-free_energy")
        for name, cell in tf.cell_ids(tuple(tf.ENTRIES)).items():
            self.assertEqual(receivers.cell_id("aerial_framework", "o3", name), cell)
        self.assertEqual(receivers.cell_id("aerial_framework", "o3", tf.RELEASED), "f9-100-framework-o3-ai_tukey_released")
        with self.assertRaisesRegex(receivers.ReceiversError, "names its channel filter, not 'no_filter'"):
            receivers.cell_id("aerial_framework", "o3", "no_filter")


class Models(unittest.TestCase):
    """An entry is one model: both of its files, with the hashes of its record."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_an_entry_is_loaded_with_both_files_held_to_its_record(self):
        where = write_entry(self.root, "ai_tukey_filter", gain=0.25)
        entry = entries.load("ai_tukey_filter", self.root)
        self.assertEqual((entry["directory"], entry["gain"]), (where, 0.25))
        self.assertEqual(entry["files"]["model_params.flax"], entries.file_sha256(where / "model_params.flax"))
        self.assertEqual(entries.gain_of("ai_tukey_filter", self.root), 0.25)
        self.assertEqual(entries.gain_of("free_energy_filter", self.root), 1.0)
        self.assertEqual(entries.config("ai_tukey_filter", self.root, read_stand_in).model_dir, str(where))

    def test_an_entry_without_a_model_is_refused(self):
        with self.assertRaisesRegex(entries.EntryError, "the entry ai_tukey_filter has no readable entry.json"):
            entries.load("ai_tukey_filter", self.root)
        with self.assertRaisesRegex(entries.EntryError, "needs a trained model"):
            entries.identity("ai_tukey_filter", self.root, read_stand_in)
        with self.assertRaisesRegex(entries.EntryError, "AERIAL_FRAMEWORK_ROOT is not set"):
            entries.area("")

    def test_an_entry_with_one_file_of_two_is_refused_with_the_name_of_the_file(self):
        for missing in entries.MODEL_FILES:
            root = self.root / missing
            where = write_entry(root, "ai_tukey_filter_site")
            (where / missing).unlink()
            with self.assertRaisesRegex(entries.EntryError, f"holds no {missing} below .*a model is both of its files"):
                entries.load("ai_tukey_filter_site", root)

    def test_an_entry_with_a_file_of_another_hash_is_refused_with_the_name_of_the_file(self):
        where = write_entry(self.root, "ai_tukey_filter_b")
        (where / "model_params.flax").write_bytes(b"weights of another fit")
        with self.assertRaisesRegex(entries.EntryError, "model_params.flax of the entry ai_tukey_filter_b has the hash "
                                                        ".*the file is not the one that was fitted"):
            entries.load("ai_tukey_filter_b", self.root)
        root = self.root / "config"
        where = write_entry(root, "ai_tukey_filter_b")
        (where / "model_config.yaml").write_text("{}")
        with self.assertRaisesRegex(entries.EntryError, "model_config.yaml of the entry ai_tukey_filter_b has the hash"):
            entries.load("ai_tukey_filter_b", root)

    def test_an_entry_names_its_gain_and_a_supplied_model_who_supplied_it(self):
        for value in (0.0, -1.0, float("inf"), None, "1"):
            root = self.root / f"gain-{value}"
            write_entry(root, "ai_tukey_filter", gain=value)
            with self.assertRaisesRegex(entries.EntryError, "names no gain of the entry"):
                entries.load("ai_tukey_filter", root)
        write_entry(self.root, entries.RELEASED)
        with self.assertRaisesRegex(entries.EntryError, "is a model that was supplied, and .* does not say by whom"):
            entries.load(entries.RELEASED, self.root)
        root = self.root / "supplied"
        write_entry(root, entries.RELEASED, supplied_by="NVIDIA, by a named release")
        self.assertEqual(entries.load(entries.RELEASED, root)["record"]["supplied_by"], "NVIDIA, by a named release")
        root = self.root / "other"
        write_entry(root, "ai_tukey_filter", entry="ai_tukey_filter_b")
        with self.assertRaisesRegex(entries.EntryError, "is no filter-entry/v1 record of the entry ai_tukey_filter"):
            entries.load("ai_tukey_filter", root)


class Engines(unittest.TestCase):
    """What an engine is lowered with: the record of step I-10 for its filters, and the model by hash for an entry."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        kept = entries.identity
        entries.identity = lambda name, root=None, read=None: kept(name, self.root, read_stand_in)
        self.addCleanup(lambda: setattr(entries, "identity", kept))

    def test_the_three_filters_of_step_i10_keep_their_static_hashes(self):
        for name, wanted in STATIC_OF_I10.items():
            record = replay.static_record(INNER, name)
            self.assertEqual(record, {"inner": INNER, "channel_filter_method": name,
                                      "channel_filter_config": tap.FILTER_CONFIGS[name]})
            self.assertEqual(replay.sha256_of(record), wanted)

    def test_the_record_of_an_entry_names_the_method_of_the_pin_and_its_model_by_hash(self):
        where = write_entry(self.root, "ai_tukey_filter_site")
        record = replay.static_record(INNER, "ai_tukey_filter_site")
        self.assertEqual(record["channel_filter_method"], "ai_tukey_filter")
        self.assertEqual(record["channel_filter_config"]["model"],
                         {item: entries.file_sha256(where / item) for item in entries.MODEL_FILES})
        self.assertEqual(sorted(record["channel_filter_config"]["hyperparameters"]), sorted(entries.HYPERPARAMETERS))
        self.assertNotIn(str(self.root), json.dumps(record))                   # no path and no name of an entry is in it

    def test_an_engine_of_one_model_is_refused_for_the_record_of_another(self):
        write_entry(self.root, "ai_tukey_filter", b"the model of the seed 42")
        lowered = replay.sha256_of(replay.static_record(INNER, "ai_tukey_filter"))
        self.assertEqual(replay.sha256_of(replay.static_record(INNER, "ai_tukey_filter")), lowered)
        write_entry(self.root, "ai_tukey_filter_b", b"the model of the seed 43")
        self.assertNotEqual(replay.sha256_of(replay.static_record(INNER, "ai_tukey_filter_b")), lowered)
        # The same model under two names is one engine identity, and another model under one name is another.
        write_entry(self.root, "ai_tukey_filter_site", b"the model of the seed 42")
        self.assertEqual(replay.sha256_of(replay.static_record(INNER, "ai_tukey_filter_site")), lowered)
        other = self.root / "second"
        write_entry(other, "ai_tukey_filter", b"another model in the directory of the first")
        entries.identity = lambda name, root=None, read=None, kept=entries.load: {
            "hyperparameters": {}, "model": dict(kept(name, other)["files"])}
        self.assertNotEqual(replay.sha256_of(replay.static_record(INNER, "ai_tukey_filter")), lowered)

    def test_the_replay_refuses_an_engine_whose_static_hash_is_not_that_of_its_grant_and_filter(self):
        # The condition of command_replay, on the record of an engine and the grant of its slot index.
        write_entry(self.root, "ai_tukey_filter", b"the model that the engine was lowered for")
        engine = {"static_sha256": replay.sha256_of(replay.static_record(INNER, "ai_tukey_filter"))}
        where = self.root / entries.AREA / "ai_tukey_filter"
        (where / "model_params.flax").write_bytes(b"the model of a later fit")
        record = json.loads((where / entries.ENTRY_FILE).read_text())
        record["model"]["files"]["model_params.flax"] = entries.file_sha256(where / "model_params.flax")
        (where / entries.ENTRY_FILE).write_text(json.dumps(record))
        self.assertNotEqual(engine["static_sha256"], replay.sha256_of(replay.static_record(INNER, "ai_tukey_filter")))
        text = (ADAPTER / "replay.py").read_text()
        self.assertIn('engine.get("static_sha256") != sha256_of(static_record(grant["receiver"]["inner"], args.filter))', text)


@unittest.skipIf(np is None, NEEDS)
class Gain(unittest.TestCase):
    """The gain of an entry: on the grid ahead of the engine, and out of the three estimates behind it."""

    def test_a_grid_under_a_gain_is_single_precision_cast_to_half_once_and_a_gain_of_one_is_no_change(self):
        grid = np.linspace(-2.0, 2.0, 64, dtype=np.float16).reshape(4, 16)
        same, made = entries.scaled(grid, 1.0)
        self.assertIs(same, grid)
        self.assertEqual(made, {"gain": 1.0, "parts": 64, "inexact": 0})
        half, made = entries.scaled(grid, 0.5)
        self.assertEqual(half.dtype, np.float16)
        self.assertTrue(np.array_equal(half, (grid.astype(np.float32) * np.float32(0.5)).astype(np.float16)))
        self.assertEqual((made["gain"], made["parts"], made["inexact"]), (0.5, 64, 0))
        _, made = entries.scaled(grid, 1.0 / 3.0)
        self.assertGreater(made["inexact"], 0)

    def test_a_gain_that_puts_a_part_beyond_half_precision_is_refused(self):
        grid = np.full((2, 2), 1000.0, dtype=np.float16)
        with self.assertRaisesRegex(entries.EntryError, "4 of 4 parts of the grid lie beyond half precision"):
            entries.scaled(grid, 100.0)

    def test_the_gain_is_taken_out_of_the_three_estimates_and_of_nothing_else(self):
        outputs = [np.full(4, 8.0, dtype=np.float16) for _ in tap.OUTPUTS]
        self.assertTrue(set(entries.SCALED_OUTPUTS) <= set(tap.OUTPUTS))
        self.assertEqual(tuple(entries.SCALED_OUTPUTS), tuple(tap.ESTIMATES))
        made = dict(zip(tap.OUTPUTS, entries.unscaled(outputs, tap.OUTPUTS, 4.0)))
        for name, value in made.items():
            self.assertEqual(value.dtype, np.float16, name)
            self.assertEqual(float(value[0]), 2.0 if name in entries.SCALED_OUTPUTS else 8.0, name)
        self.assertEqual([float(value[0]) for value in entries.unscaled(outputs, tap.OUTPUTS, 1.0)], [8.0] * len(outputs))


@unittest.skipIf(np is None, NEEDS)
class NoiseLevel(unittest.TestCase):
    """The trainer is asked for the noise level of its own definition that adds the noise of an entry."""

    ENERGY = 2.0

    def setUp(self):
        # jax.numpy is imported in the container alone: NumPy answers the four calls that are made of it here.
        kept = sys.modules.get("jax")
        sys.modules["jax"] = types.SimpleNamespace(numpy=np)
        self.addCleanup(lambda: sys.modules.__setitem__("jax", kept) if kept is not None else sys.modules.pop("jax", None))
        self.asked = []

        def apply_dmrs_to_channel(channel, x_dmrs, sc_idxs, sym_idxs, energy):
            # As the pin has it: the channel as it is, and the DM-RS times the root of its energy at its places.
            sent = np.array(channel)
            for number, symbol in enumerate(sym_idxs):
                sent[sc_idxs, symbol, :] = channel[sc_idxs, symbol, :] * (np.sqrt(energy) * x_dmrs[0, number])[:, None]
            return sent

        def compute_features(key, channel, snr_db, x_dmrs, sc_idxs, sym_idxs, ports, **named):
            self.asked.append({"snr_db": snr_db, "power": float(np.mean(np.abs(channel) ** 2)), "named": named})
            antennas = channel.shape[2]
            return np.tile(np.linspace(0.0, 1.0, 128), (antennas, 1)), np.full(antennas, 3.0), np.full(antennas, 60.0), None, None

        self.trainer = types.SimpleNamespace(apply_dmrs_to_channel=apply_dmrs_to_channel, _compute_features=compute_features)
        self.config = {"dmrs_config": {"energy": self.ENERGY, "start_prb": 0}, "channel": {"n_prb": 2},
                       "model": {"tau_max": 128, "delay_compensation_samples": 50.0, "fft_size": 256}}
        rng = np.random.default_rng(18)
        x_dmrs = np.exp(1j * np.pi / 4 * (2 * rng.integers(0, 4, size=(1, 2, 12)) + 1))          # of unit modulus
        self.setup_of_trainer = (x_dmrs, 2 * np.arange(12), np.array([2, 11]), (0,))
        self.channel = (rng.standard_normal((24, 14, 4)) + 1j * rng.standard_normal((24, 14, 4))).astype(np.complex64)

    def test_a_level_of_the_trainer_is_the_power_of_its_realization_over_the_noise_power(self):
        self.assertAlmostEqual(fit.level_of_trainer(1.0, 0.1), 10.0, places=12)
        self.assertAlmostEqual(fit.level_of_trainer(0.662, 0.1), 10.0 + 10.0 * np.log10(0.662), places=12)
        for signal, noise in ((0.0, 0.1), (1.0, 0.0), (-1.0, 0.1), (float("nan"), 0.1)):
            with self.assertRaisesRegex(ValueError, "two powers, both above zero"):
                fit.level_of_trainer(signal, noise)

    def test_the_trainer_is_asked_for_the_level_at_which_it_adds_the_noise_power_of_the_grid(self):
        item = {"key": "opportunity-1", "snr_db": 10.0, "noise_power": 0.1}
        made = fit.stored_inputs(self.trainer, self.config, self.setup_of_trainer, self.channel, item, 1.0, "key")
        # The power of the realization with its DM-RS applied: a fourteenth of its elements carry the energy of the DM-RS.
        sent = self.trainer.apply_dmrs_to_channel(self.channel, *self.setup_of_trainer[:3], self.ENERGY)
        signal = float(np.mean(np.abs(sent) ** 2))
        self.assertNotAlmostEqual(signal, float(np.mean(np.abs(self.channel) ** 2)), places=3)
        self.assertAlmostEqual(made["signal_power"], signal, places=5)
        self.assertAlmostEqual(made["trainer_snr_db"], 10.0 * np.log10(signal / 0.1), places=4)
        # What awgn of the pin then adds, signal_power / 10^(level / 10), is the noise power of the grid.
        self.assertAlmostEqual(signal / 10 ** (made["trainer_snr_db"] / 10), 0.1, places=6)
        self.assertEqual((made["snr_db"], made["noise_power"], made["gain"], made["key"]), (10.0, 0.1, 1.0, "opportunity-1"))
        self.assertEqual(len(self.asked), 1)
        self.assertAlmostEqual(self.asked[0]["snr_db"], made["trainer_snr_db"], places=12)
        self.assertEqual(self.asked[0]["named"]["delay_compensation"], 50.0)
        self.assertEqual((made["noise_db"], made["energy_db"]), ([3.0] * 4, [60.0] * 4))

    def test_both_the_channel_and_the_noise_carry_the_gain_of_the_entry_and_the_level_does_not_change_with_it(self):
        item = {"key": "opportunity-1", "snr_db": 10.0, "noise_power": 0.1}
        plain = fit.stored_inputs(self.trainer, self.config, self.setup_of_trainer, self.channel, item, 1.0, "key")
        under = fit.stored_inputs(self.trainer, self.config, self.setup_of_trainer, self.channel, item, 3.2, "key")
        self.assertAlmostEqual(under["trainer_snr_db"], plain["trainer_snr_db"], places=4)
        self.assertAlmostEqual(under["signal_power"], plain["signal_power"] * 3.2 ** 2, places=3)
        self.assertAlmostEqual(under["noise_power"], 0.1 * 3.2 ** 2, places=12)
        self.assertAlmostEqual(under["mean_power"], plain["mean_power"] * 3.2 ** 2, places=3)
        # The function of the trainer was handed the channel times the gain, as the engine of the entry is the grid.
        self.assertAlmostEqual(self.asked[1]["power"], self.asked[0]["power"] * 3.2 ** 2, places=3)
        self.assertEqual(under["gain"], 3.2)

    def test_a_stored_channel_without_the_noise_power_of_its_entry_is_refused(self):
        with self.assertRaisesRegex(ValueError, "opportunity-1 names no noise power of its entry"):
            fit.stored_inputs(self.trainer, self.config, self.setup_of_trainer, self.channel,
                              {"key": "opportunity-1", "snr_db": 10.0}, 1.0, "key")
        self.assertEqual(self.asked, [])


class Platform(unittest.TestCase):
    """JAX reads its platform when it is imported, so a command sets it before it imports JAX or the pin."""

    def test_every_command_sets_the_platform_of_jax_before_it_imports_jax_or_a_module_of_the_pin(self):
        text = (ADAPTER / "filter_fit.py").read_text()
        commands = {}
        for part in text.split("\ndef ")[1:]:
            name = part.split("(", 1)[0]
            if name.startswith("command_"):
                commands[name] = part.splitlines()
        self.assertTrue({"command_fit", "command_predict", "command_features", "command_generate"} <= set(commands))
        setters = 0
        for name, lines in commands.items():
            words = [line.strip() for line in lines]
            if not any(word.startswith("tap.configure_jax(") for word in words):
                continue
            setters += 1
            set_at = next(index for index, word in enumerate(words) if word.startswith("tap.configure_jax("))
            early = [word for word in words[:set_at]
                     if word.startswith(("import jax", "from jax", "import ran", "from ran", "import flax", "from flax",
                                         "import optax", "import replay"))]
            self.assertEqual(early, [], f"{name} imports {early} before it sets the platform of JAX")
        self.assertGreaterEqual(setters, 4)
        # The commands that the tool of the step gives a platform are commands that set it.
        for command in ("generate", "fit", "predict", "features"):
            self.assertTrue(any(line.strip().startswith("tap.configure_jax(args.jax_platform)")
                                for line in commands[f"command_{command}"]), command)

    def test_the_platform_that_jax_holds_is_read_from_the_names_of_its_devices(self):
        self.assertEqual(fit.platform_of_devices(["TFRT_CPU_0"]), "cpu")           # as the station answers on its CPU
        self.assertEqual(fit.platform_of_devices(["cuda:0"]), "cuda")              # as both hosts answer on their GPU
        self.assertEqual(fit.platform_of_devices(["cuda:0", "cuda:1"]), "cuda")
        # A name that says neither refuses nothing: the command goes on, and its record holds the names.
        self.assertIsNone(fit.platform_of_devices(["METAL:0"]))
        self.assertIsNone(fit.platform_of_devices([]))
        text = (ADAPTER / "filter_fit.py").read_text()
        self.assertIn("if held is not None and held != args.jax_platform:", text)


if __name__ == "__main__":
    unittest.main()
