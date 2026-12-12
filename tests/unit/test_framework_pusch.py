#!/usr/bin/env python3
"""Implementation index I-10 unit gate (selector framework_pusch, the Framework's receiver on the same grids):
python tests/unit/test_framework_pusch.py -v

The unit vectors of the card of the step, between a grant and a pair of rows:

  * the static arguments of the tap have the types of the fixture of the pin: the scrambling identities, the
    DM-RS symbols and the DM-RS ports are tuples of NumPy integers, on whose elements the receiver calls
    array methods. The first lowering on the Spark handed it Python integers and stopped there;
  * an engine is read in a process that imported nothing of the pin before: the adapter imports the package
    ran, which loads libtvm_ffi.so, and the plugin wrappers before the bindings of MLIR-TensorRT, and makes the
    executable by the constructor of the runtime bindings. Two replays on the Spark stopped there: one imported
    the bindings first, and one called Executable.from_bytes, which a docstring of the pin names and its
    bindings do not hold. The names that the adapter takes of the bindings are reported before a lowering;
  * the unity channel with a noise floor: independent on every antenna, at the declared level, from its seed;
  * the stimulus: the grid of the unity vector in the layout (n_rxant, n_sym, n_sc, 2) of the Framework's
    input, in half precision, with the receiver parameters of the grant, the copy of its sensing source and
    its transport block; a copy is accepted by hash and a changed grid is refused;
  * a fabricated tensor in the Framework's layout maps to the observation record with the right antenna
    order, pilot support and slot time, by the encoded-index fixture of S2.2: every value names its
    opportunity, its receive antenna, its DM-RS symbol and its pilot. A swapped axis is caught, by its shape
    where the sizes differ and by the fixture where they do not;
  * a vector whose cell differs from the cell of an engine is refused with both names, and so is one whose
    slot index has no engine, by the rule of the project and by the tool that runs in the container;
  * the engine and its reference agree on a fixed input within the declared tolerance, by the comparison of
    the adapter, and an output beyond it is reported;
  * two fabricated observation sets that differ by a known complex scale and a shift of one subcarrier are
    reported as exactly that;
  * records without common support are excluded and counted;
  * a model that was fitted again on one receiver is refused as the frozen model of the comparison;
  * the records of a run under their checkers, and a record of the replay that carries a latency refused.

NumPy on the CPU. No container, no GPU and nothing of the Framework: its estimates are fabricated here.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - the unit gate of a step skips nothing on the host that accepts it
    np = None

NEEDS = "the stimulus, the import of a replay and the parity of two receivers are formed with NumPy"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli  # noqa: E402
from ocudu_cuda_isac.episodes import grant as grants  # noqa: E402
from ocudu_cuda_isac.episodes import pilot_ls as pl  # noqa: E402
from ocudu_cuda_isac.episodes import schedule as schedules  # noqa: E402
from ocudu_cuda_isac.evaluation import framework_pusch as records  # noqa: E402
from ocudu_cuda_isac.sensing import obs  # noqa: E402
from ocudu_cuda_isac.sensing import pilot_ls as reference  # noqa: E402

# The importer and the comparison of two receivers import NumPy where they are imported. The hosted workflow
# runs the twin suite on two interpreters without it, where this module loads and their cases skip.
if np is not None:
    from ocudu_cuda_isac.episodes import framework_pusch as importer  # noqa: E402
    from ocudu_cuda_isac.evaluation import receivers  # noqa: E402

ADAPTER = ROOT / "adapters/aerial_framework"
CELL, SLOTS = "ota_100mhz", (7, 8, 9)
FILTER = "free_energy_filter"


def load_adapter(name):
    spec = importlib.util.spec_from_file_location(f"adapter_{name}", ADAPTER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encoded(o, r, m, k):
    """Indices in the value: opportunity, receive antenna and DM-RS symbol in the real part, pilot in the imaginary."""
    return complex(1000 * o + 100 * r + m + 1, k + 1)


def fabricated(sequence, shape):
    """An estimate of the tap, (real_imag, port, dmrs_symbol, rx_antenna, comb), whose values encode their indices."""
    _, _, symbols, rx, comb = shape
    parts = np.zeros(shape, dtype="<f4")
    m, r, k = np.meshgrid(np.arange(symbols), np.arange(rx), np.arange(comb), indexing="ij")
    parts[0, 0] = 1000 * sequence + 100 * r + m + 1
    parts[1, 0] = k + 1
    return parts


def write_replay(directory, stimulus, estimates, channel_filter=FILTER):
    """A replay of the tap as the container writes it, with fabricated estimates: {sequence: {name: parts}}."""
    directory = Path(directory)
    (directory / "est").mkdir(parents=True)
    lines = []
    for item in stimulus.record["opportunities"]:
        if item["sequence"] not in estimates:
            continue
        files = {}
        for name, parts in estimates[item["sequence"]].items():
            data = np.ascontiguousarray(parts, dtype="<f4").tobytes()
            path = f"est/{item['sequence']:06d}.{name}.f32"
            (directory / path).write_bytes(data)
            files[name] = {"file": path, "sha256": hashlib.sha256(data).hexdigest(), "shape": list(parts.shape),
                           "dtype": "<f4"}
        lines.append({"schema": "framework-replay-line/v1", "sequence": item["sequence"],
                      "opportunity_key": item["opportunity_key"], "episode_key": item["episode_key"],
                      "grant_id": item["grant_id"], "sfn": item["sfn"], "slot": item["slot"], "estimates": files})
    (directory / "replay.jsonl").write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines))
    summary = {"schema": importer.REPLAY_SCHEMA, "stimulus_id": stimulus.record["stimulus_id"],
               "stimulus_sha256": stimulus.record["sha256"], "cell": stimulus.record["cell"],
               "channel_filter": channel_filter, "lines_sha256": importer.file_sha256(directory / "replay.jsonl")}
    (directory / "replay.json").write_text(json.dumps(summary))
    return directory


class Fixture(unittest.TestCase):
    """One unity stimulus of the three uplink slot indices of the cell, made once from the grant of the study."""

    @classmethod
    def setUpClass(cls):
        cls.work = Path(tempfile.mkdtemp(prefix="i10-unit-"))
        base = grants.load(ROOT / "configs/grants/ota_273prb_4rx.json")
        stores = []
        for slot in SLOTS:
            grant = schedules.slot_grant(base, slot)
            x = np.zeros((grants.SYMBOLS_PER_SLOT, grant.grid_subcarriers), dtype=np.complex64)
            for (symbol, subcarrier), value in zip(grant.pilot_index, grant.pilot_reference[0]):
                x[symbol, subcarrier] = value
            for number, (symbol, subcarrier) in enumerate(grant.data_index):
                x[symbol, subcarrier] = complex(0.25 * (1 + number % 3), -0.25 * (1 + number % 5))
            store = cls.work / "stores" / f"slot-{slot}"
            grants.export(grant, store, grids={"x": {"values": [complex(value) for value in x.reshape(-1)],
                                                     "provenance": {"made_by": "the unit module of I-10"}}})
            stores.append(store)
            if slot == SLOTS[0]:
                cls.grant, cls.x = grant, x
        cls.stimulus_dir = cls.work / "unity"
        cls.record = stimuli.export_unity(stores, cls.stimulus_dir, "unit-unity", CELL)
        cls.stimulus = stimuli.open_stimulus(cls.stimulus_dir)
        cls.sources = importer.sources_of(cls.stimulus)
        first = cls.record["opportunities"][0]
        cls.inner = cls.record["grants"][first["grant_id"]]["receiver"]["inner"]
        cls.shape = (2, 1, len(cls.inner["dmrs_sym_idxs"]), 4, 6 * cls.inner["n_prb"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work, ignore_errors=True)

    def directory(self, name):
        path = self.work / f"{name}-{self.id().rsplit('.', 1)[-1]}"
        self.assertFalse(path.exists())
        return path

    def imported(self, estimates=None, scaled=False, channel_filter=FILTER):
        if estimates is None:
            estimates = {item["sequence"]: {"matched_filter": fabricated(item["sequence"], self.shape),
                                            "filtered": 2 * fabricated(item["sequence"], self.shape)}
                         for item in self.record["opportunities"]}
        replay = write_replay(self.directory("replay"), self.stimulus, estimates, channel_filter)
        out = self.directory("import")
        made = importer.import_replay(self.stimulus, replay, out, scaled=scaled)
        return made, importer.open_import(out)[1]


@unittest.skipIf(np is None, NEEDS)
class Stimulus(Fixture):
    def test_the_grid_is_the_transmit_grid_on_every_antenna_in_the_layout_of_the_framework(self):
        self.assertEqual(self.record["label"], "tv_direct")
        self.assertEqual(self.record["grid"]["shape"], [4, 14, 3276, 2])
        self.assertEqual(self.record["counts"]["slots"], list(SLOTS))
        half = self.stimulus.half(0)
        self.assertEqual((half.dtype, half.shape), (np.dtype("<f2"), (4, 14, 3276, 2)))
        grid = self.stimulus.grid(0)
        for plane in range(4):
            self.assertTrue(np.allclose(grid[plane], self.x, rtol=0, atol=2.0 ** -7))
        self.assertEqual(self.record["counts"]["cast"]["inexact"], 0)

    def test_the_receiver_parameters_are_those_of_the_grant(self):
        held = self.record["grants"][self.grant.grant_id]
        inner, outer = held["receiver"]["inner"], held["receiver"]["outer"]
        self.assertEqual((inner["slot_number"], inner["n_prb"], inner["start_prb"], inner["qam_bits"]), (7, 273, 0, 4))
        self.assertEqual((inner["dmrs_sym_idxs"], len(inner["data_sym_idxs"]), inner["energy"]), ([2, 11], 12, 2.0))
        self.assertEqual((outer["bgn"], outer["c"], outer["zc"], outer["k"], outer["f"], outer["i_ls"]),
                         (1, 7, 352, 7744, 256, 6))
        self.assertEqual(hashlib.sha256((self.stimulus_dir / held["tb_file"]).read_bytes()).hexdigest(), held["tb_sha256"])

    def test_a_copy_is_accepted_by_hash_and_a_changed_grid_is_refused(self):
        copy = self.directory("copy")
        shutil.copytree(self.stimulus_dir, copy)
        self.assertEqual(stimuli.open_stimulus(copy).record["sha256"], self.record["sha256"])
        path = copy / self.record["opportunities"][1]["file"]
        data = bytearray(path.read_bytes())
        data[100] ^= 1
        path.write_bytes(bytes(data))
        with self.assertRaises(stimuli.StimulusError) as caught:
            stimuli.open_stimulus(copy)
        self.assertIn("the copy is not the export", str(caught.exception))

    def test_the_unity_channel_with_a_noise_floor(self):
        stores = [self.work / "stores" / f"slot-{slot}" for slot in SLOTS]
        where = self.directory("floor")
        record = stimuli.export_unity(stores, where, "unit-floor", CELL, {"snr_db": 30.0, "seed": 7})
        noise = record["source"]["noise"]
        self.assertEqual((noise["snr_db"], noise["seed"], sorted(noise["variance"])), (30.0, 7, sorted(record["grants"])))
        self.assertIsNone(self.record["source"]["noise"])
        floor = stimuli.open_stimulus(where)
        grid, clean = floor.grid(0), self.stimulus.grid(0)
        # The noise is independent on every antenna, at the declared level under the power of the occupied elements.
        self.assertFalse(np.array_equal(grid[0], grid[1]))
        power = float((np.abs(self.x) ** 2)[np.abs(self.x) > 0].mean())
        measured = float((np.abs(grid - clean) ** 2).mean())
        self.assertAlmostEqual(noise["variance"][self.grant.grant_id], power * 1e-3, places=9)
        self.assertLess(abs(10 * np.log10(measured / power) + 30.0), 0.3)
        # Drawn from the seed and the position of the grant: the same export gives the same bytes, another seed others.
        again = stimuli.export_unity(stores, self.directory("again"), "unit-floor", CELL, {"snr_db": 30.0, "seed": 7})
        other = stimuli.export_unity(stores, self.directory("other"), "unit-floor", CELL, {"snr_db": 30.0, "seed": 8})
        self.assertEqual([item["sha256"] for item in again["opportunities"]], [item["sha256"] for item in record["opportunities"]])
        self.assertNotEqual(other["opportunities"][0]["sha256"], record["opportunities"][0]["sha256"])
        for bad in ({"snr_db": 30.0}, {"snr_db": 0, "seed": 1}, {"snr_db": 30.0, "seed": 1.5}):
            with self.assertRaises(stimuli.StimulusError):
                stimuli.export_unity(stores, self.directory(f"bad-{len(bad)}-{bad.get('snr_db')}"), "unit-bad", CELL, bad)

    def test_a_stimulus_is_never_overwritten(self):
        with self.assertRaises(stimuli.StimulusError):
            stimuli.export_unity([self.work / "stores" / "slot-7"], self.stimulus_dir, "unit-unity", CELL)


@unittest.skipIf(np is None, NEEDS)
class Engines(Fixture):
    def test_another_cell_is_refused_with_both_names(self):
        refusal = stimuli.engine_refusal(self.record, "demo_20mhz", SLOTS)
        self.assertIn(CELL, refusal)
        self.assertIn("demo_20mhz", refusal)

    def test_a_slot_index_without_an_engine_is_refused(self):
        refusal = stimuli.engine_refusal(self.record, CELL, (7, 9))
        self.assertIn("the slot index 8, which has no engine", refusal)
        self.assertIsNone(stimuli.engine_refusal(self.record, CELL, SLOTS))

    def replay_tool(self, engines):
        out = self.directory("out")
        return subprocess.run([sys.executable, str(ADAPTER / "replay.py"), "replay", "--stimulus", str(self.stimulus_dir),
                               "--engines", str(engines), "--filter", FILTER, "--output", str(out)],
                              capture_output=True, text=True, check=False, timeout=300)

    def test_the_tool_of_the_container_refuses_another_cell_with_both_names(self):
        engines = self.directory("engines")
        (engines / "demo_20mhz").mkdir(parents=True)
        said = self.replay_tool(engines)
        self.assertEqual(said.returncode, 2, said.stderr)
        self.assertIn(f"is of the cell {CELL}, and the engines of the cell demo_20mhz", said.stderr)

    def test_the_tool_of_the_container_refuses_a_slot_index_without_an_engine(self):
        engines = self.directory("engines")
        (engines / CELL).mkdir(parents=True)
        said = self.replay_tool(engines)
        self.assertEqual(said.returncode, 2, said.stderr)
        self.assertIn("holds the slot index 7, which has no engine", said.stderr)

    def test_engine_and_reference_within_the_declared_tolerance(self):
        tap = load_adapter("tap")
        study = records.load_study(ROOT / "experiments/infocom_ws/framework/framework.json")
        reference_outputs = [np.linspace(-8, 8, 240).reshape(12, 20) for _ in tap.OUTPUTS]
        found = [value + 1e-4 for value in reference_outputs]
        agreement = tap.agreement(found, reference_outputs)
        self.assertEqual(sorted(agreement), sorted(tap.OUTPUTS))
        self.assertTrue(tap.within(agreement, study["tolerance"]["engine"]))
        found[3] = reference_outputs[3] + 1.0
        beyond = tap.agreement(found, reference_outputs)
        self.assertFalse(tap.within(beyond, study["tolerance"]["engine"]))
        self.assertAlmostEqual(beyond["matched_filter"]["largest_absolute"], 1.0, places=6)
        found[3] = reference_outputs[3][:6]
        self.assertFalse(tap.within(tap.agreement(found, reference_outputs), study["tolerance"]["engine"]))
        # A value that is no number is in no largest difference and is beyond every tolerance.
        found[3] = reference_outputs[3] + 1e-4
        found[3][2, 5] = np.nan
        lost = tap.agreement(found, reference_outputs)
        self.assertEqual((lost["matched_filter"]["not_finite"], lost["filtered"]["not_finite"]), (1, 0))
        self.assertAlmostEqual(lost["matched_filter"]["largest_absolute"], 1e-4, places=9)
        self.assertFalse(tap.within(lost, study["tolerance"]["engine"]))
        json.dumps(lost, allow_nan=False)


@unittest.skipIf(np is None, NEEDS)
class Import(Fixture):
    def test_a_fabricated_tensor_maps_with_antenna_order_pilot_support_and_slot_time(self):
        made, archives = self.imported()
        self.assertEqual((made["host"], made["channel_filter"], made["opportunities"]["imported"]), ("aerial_framework", FILTER, 3))
        for estimate, factor, stage in (("o2", 1, "O2"), ("o3", 2, "O3")):
            self.assertEqual(len(archives[estimate].records), 3)
            for item, record in zip(self.record["opportunities"], archives[estimate].records):
                source, _ = self.sources[item["grant_id"]]
                header = record.header
                self.assertEqual(obs.STAGES[header["stage"]], stage)
                self.assertEqual(obs.LAYOUTS[header["layout"]], "ocudu_o2_comb_c64")
                self.assertEqual(f"{header['episode']:016x}", item["episode_key"])
                self.assertEqual(f"{header['opportunity']:016x}", item["opportunity_key"])
                self.assertEqual(f"{header['grant']:016x}",
                                 reference.opaque_key(self.record["grants"][item["grant_id"]]["record_sha256"]))
                self.assertEqual(list(header["antenna_map"][:header["rx_count"]]), [0, 1, 2, 3])
                self.assertEqual((header["first_subcarrier"], header["subcarrier_step"], header["subcarrier_count"]),
                                 (0, 2, 1638))
                self.assertEqual([symbol for symbol in range(14) if header["dmrs_symbols"] >> symbol & 1], [2, 11])
                absolute = item["sfn"] * 20 + item["slot"]
                self.assertEqual(header["absolute_slot"], absolute)
                self.assertEqual((header["t_first_sample"], header["t_last_sample"]), reference.sample_times(source, absolute))
                values, valid = importer.view_of(record)
                self.assertTrue(valid.all())
                r, m, k = np.meshgrid(np.arange(4), np.arange(2), np.arange(1638), indexing="ij")
                wanted = factor * ((1000 * item["sequence"] + 100 * r + m + 1) + 1j * (k + 1))
                self.assertTrue(np.array_equal(values, wanted.astype("<c8")))
                self.assertEqual(values[3, 1, 5], np.complex64(factor * encoded(item["sequence"], 3, 1, 5)))
                block = importer.read_host_block(record.host)
                self.assertEqual((block["host"], block["channel_filter"], block["slot"]), ("aerial_framework", FILTER, item["slot"]))

    def test_a_swapped_axis_of_another_size_is_refused_with_both_shapes(self):
        swapped = {0: {"matched_filter": fabricated(0, self.shape).transpose(0, 1, 3, 2, 4),
                       "filtered": fabricated(0, self.shape)}}
        replay = write_replay(self.directory("replay"), self.stimulus, swapped)
        with self.assertRaises(importer.FrameworkImportError) as caught:
            importer.import_replay(self.stimulus, replay, self.directory("import"))
        self.assertIn("[2, 1, 4, 2, 1638]", str(caught.exception))
        self.assertIn("[2, 1, 2, 4, 1638]", str(caught.exception))

    def test_a_swapped_axis_of_one_size_is_caught_by_the_encoded_fixture(self):
        # Two axes of one size cannot be told apart by a shape: the values of the fixture can. A tensor whose
        # antennas run backwards has the right shape, and no element of it but the middle is where it belongs.
        parts = fabricated(0, self.shape)[:, :, :, ::-1, :]
        _, archives = self.imported({0: {"matched_filter": parts, "filtered": parts}})
        values, _ = importer.view_of(archives["o2"].records[0])
        self.assertNotEqual(values[0, 0, 0], np.complex64(encoded(0, 0, 0, 0)))
        self.assertEqual(values[0, 0, 0], np.complex64(encoded(0, 3, 0, 0)))

    def test_the_planes_follow_the_antenna_map_of_the_record(self):
        grant_id = self.record["opportunities"][0]["grant_id"]
        source = pl.load_source(dict(self.stimulus.sensing(grant_id), antenna_map=[2, 0, 3, 1]))
        lattice = importer.views.Lattice(source)
        values = importer.comb_values(fabricated(0, self.shape), self.inner, 4)
        made, valid = importer.to_view(source, lattice, self.inner, [0, 1, 2, 3], values)
        self.assertTrue(valid.all())
        for plane, element in enumerate([2, 0, 3, 1]):
            self.assertEqual(made[plane, 1, 7], np.complex64(encoded(0, element, 1, 7)))
        with self.assertRaises(importer.FrameworkImportError):
            importer.to_view(source, lattice, self.inner, [0, 1, 2, 5], values)

    def test_the_declared_scale_is_that_of_the_two_conventions(self):
        convention = self.record["grants"][self.grant.grant_id]["receiver"]["convention"]
        scale = importer.declared_scale(convention)
        self.assertAlmostEqual(convention["dmrs_amplitude_grant"], 10 ** (3 / 20), places=12)
        self.assertAlmostEqual(convention["dmrs_amplitude_framework"], 2 ** 0.5, places=12)
        self.assertAlmostEqual(scale, 10 ** (3 / 20) / 2 ** 0.5, places=12)
        self.assertAlmostEqual(scale, 0.998815, places=6)
        made, archives = self.imported(scaled=True)
        self.assertEqual(sorted(set(made["amplitude"]["declared_scale"].values())), [scale])
        values, _ = importer.view_of(archives["o2"].records[0])
        self.assertAlmostEqual(values[1, 0, 9].real, (100 + 1) / scale, places=3)

    def test_an_import_is_never_overwritten_and_names_its_stimulus(self):
        estimates = {0: {"matched_filter": fabricated(0, self.shape), "filtered": fabricated(0, self.shape)}}
        replay = write_replay(self.directory("replay"), self.stimulus, estimates)
        out = self.directory("import")
        importer.import_replay(self.stimulus, replay, out)
        with self.assertRaises(importer.FrameworkImportError):
            importer.import_replay(self.stimulus, replay, out)
        summary = json.loads((replay / "replay.json").read_text())
        (replay / "replay.json").write_text(json.dumps(dict(summary, cell="demo_20mhz")))
        with self.assertRaises(importer.FrameworkImportError) as caught:
            importer.import_replay(self.stimulus, replay, self.directory("other"))
        self.assertIn("demo_20mhz", str(caught.exception))
        self.assertIn(CELL, str(caught.exception))


@unittest.skipIf(np is None, NEEDS)
class Parity(Fixture):
    def records_of(self, values_of, first_subcarrier=None):
        """One record per opportunity of the stimulus with given values: [rx, symbol, pilot] complex64."""
        made, clock = [], reference.SlotClock()
        for item in self.record["opportunities"]:
            source, _ = self.sources[item["grant_id"]]
            values = values_of(item["sequence"]).astype("<c8")
            absolute = clock.absolute_slot(item["realization_id"], source.scs_khz, item["sfn"], item["slot"])
            record = importer.record_of(source, values, np.ones(values.shape, dtype=bool), "matched_filter", FILTER, item,
                                        self.record["grants"][item["grant_id"]]["record_sha256"], absolute, 1, len(made))
            if first_subcarrier is not None and item["sequence"] == 1:
                record = obs.Record(dict(record.header, first_subcarrier=first_subcarrier), record.host, record.mask,
                                    record.payload)
            made.append(record)
        return made

    def base(self, sequence):
        rng = np.random.default_rng(100 + sequence)
        return (rng.standard_normal((4, 2, 1638)) + 1j * rng.standard_normal((4, 2, 1638))).astype("<c8")

    def test_equal_sets_are_bit_identical(self):
        found = receivers.parity(self.records_of(self.base), self.records_of(self.base))
        self.assertTrue(found["within"])
        self.assertEqual(found["coverage"], {"first": 3, "second": 3, "paired": 3, "other_grant": 0, "only_first": 0,
                                             "only_second": 0, "compared": 3, "no_common_support": 0,
                                             "on_part_of_a_support": 0})
        self.assertEqual(found["comparison"]["bit_identical"], 3 * 4 * 2 * 1638)
        self.assertEqual(found["relation"]["shifts"], {"0": 3})

    def test_a_known_scale_and_a_shift_of_one_subcarrier_are_reported_as_exactly_that(self):
        scale = 0.5 - 0.25j

        def shifted(sequence):
            # The first set at the pilot k is the scale times the second set at the pilot k + 1.
            return scale * np.roll(self.base(sequence), -1, axis=-1)
        found = receivers.parity(self.records_of(shifted), self.records_of(self.base), {"absolute": 1e-6, "relative": 1e-3})
        self.assertFalse(found["within"])
        self.assertEqual(found["relation"]["shifts"], {"1": 3})
        factor = complex(*found["relation"]["factor_at_best_shift"])
        self.assertAlmostEqual(factor.real, scale.real, places=6)
        self.assertAlmostEqual(factor.imag, scale.imag, places=6)
        a, b = shifted(0), self.base(0)
        ones = np.ones(a.shape, dtype=bool)
        between = receivers.relation(a, ones, b, ones, step=1)
        self.assertEqual((between["shift"], between["shift_subcarriers"]), (1, 1))
        self.assertLess(between["residual"], 1e-10)
        self.assertAlmostEqual(complex(*between["factor"]).imag, -0.25, places=6)
        on_the_comb = receivers.relation(a, ones, b, ones, step=2)
        self.assertEqual(on_the_comb["shift_subcarriers"], 2)

    def test_a_scale_alone_is_reported_without_a_shift(self):
        found = receivers.parity(self.records_of(lambda sequence: 2j * self.base(sequence)), self.records_of(self.base))
        self.assertEqual(found["relation"]["shifts"], {"0": 3})
        self.assertAlmostEqual(found["error"]["factor"][1], 2.0, places=6)
        self.assertAlmostEqual(found["error"]["factor_abs"], 2.0, places=6)
        self.assertLess(found["error"]["residual"], 1e-10)

    def test_records_without_common_support_are_excluded_and_counted(self):
        # The second set holds one record on the other comb: the odd subcarriers.
        found = receivers.parity(self.records_of(self.base), self.records_of(self.base, first_subcarrier=1))
        self.assertEqual((found["coverage"]["paired"], found["coverage"]["compared"], found["coverage"]["no_common_support"]),
                         (3, 2, 1))
        self.assertEqual(found["comparison"]["opportunities"], 2)

    def test_a_record_of_another_grant_is_no_pair_and_is_counted(self):
        second = self.records_of(self.base)
        second[2] = obs.Record(dict(second[2].header, grant=second[2].header["grant"] ^ 1), second[2].host, second[2].mask,
                               second[2].payload)
        found = receivers.parity(self.records_of(self.base), second)
        self.assertEqual((found["coverage"]["paired"], found["coverage"]["other_grant"], found["coverage"]["only_first"],
                          found["coverage"]["compared"]), (2, 1, 0, 2))

    def test_an_unpaired_record_is_counted(self):
        second = self.records_of(self.base)[:2]
        found = receivers.parity(self.records_of(self.base), second)
        self.assertEqual((found["coverage"]["first"], found["coverage"]["second"], found["coverage"]["paired"],
                          found["coverage"]["only_first"]), (3, 2, 2, 1))

    def test_fidelity_by_noise_level(self):
        mine = self.records_of(lambda sequence: 0.5 * self.base(sequence))
        grant_of = {int(reference.opaque_key(item["record_sha256"]), 16): name
                    for name, item in self.record["grants"].items()}
        lattices = {name: lattice for name, (_, lattice) in self.sources.items()}
        by_key = {item["opportunity_key"]: item["sequence"] for item in self.record["opportunities"]}

        class Stored:
            def noise(self, episode):
                return 10.0

            def reference(inner, lattice, episode, opportunity):
                values = self.base(by_key[opportunity])
                return values, np.ones(values.shape, dtype=bool)
        found = receivers.fidelity(mine, Stored(), lattices, lambda record: grant_of[record.header["grant"]])
        self.assertEqual(sorted(found["by"]), ["all", "snr_db=10"])
        self.assertAlmostEqual(found["by"]["all"]["factor"][0], 0.5, places=6)
        self.assertAlmostEqual(found["by"]["snr_db=10"]["error"], 0.25, places=6)


@unittest.skipIf(np is None, NEEDS)
class Frozen(unittest.TestCase):
    REGISTRY = {"artifact_sha256": "aa" * 32, "cell": CELL, "chain": "cusense_like", "trained_on": "o2_pilot_ls"}

    def test_the_frozen_model_is_accepted(self):
        self.assertIsNone(receivers.frozen_refusal(self.REGISTRY, dict(self.REGISTRY)))

    def test_a_model_that_was_fitted_again_is_refused_with_both_hashes(self):
        refusal = receivers.frozen_refusal(self.REGISTRY, dict(self.REGISTRY, artifact_sha256="bb" * 32,
                                                               host="aerial_framework"))
        self.assertIn("fitted again", refusal)
        self.assertIn("aaaaaaaaaaaaaaaa", refusal)
        self.assertIn("bbbbbbbbbbbbbbbb", refusal)

    def test_a_model_fitted_on_the_framework_is_refused(self):
        refusal = receivers.frozen_refusal(self.REGISTRY, dict(self.REGISTRY, host="aerial_framework"))
        self.assertIn("aerial_framework", refusal)

    def test_another_chain_or_stage_is_refused(self):
        self.assertIn("o3_executed", receivers.frozen_refusal(dict(self.REGISTRY, trained_on="o3_executed"), self.REGISTRY))
        self.assertIn("demo_20mhz", receivers.frozen_refusal(self.REGISTRY, dict(self.REGISTRY, cell="demo_20mhz")))

    def test_the_rows_name_the_cells_of_f9(self):
        cells = {json.loads(line)["id"] for line in (ROOT / "experiments/infocom_ws/cells.jsonl").read_text().splitlines()}
        for host, estimate, name, station in (("deepsig_ocudu", "o2", None, False), ("deepsig_ocudu", "o3", None, False),
                                              ("aerial_framework", "o2", None, False), ("aerial_framework", "o2", None, True)):
            self.assertIn(receivers.cell_id(host, estimate, name, station), cells)
        for name in records.FILTERS:
            for station in (False, True):
                self.assertIn(receivers.cell_id("aerial_framework", "o3", name, station), cells)
        with self.assertRaises(receivers.ReceiversError):
            receivers.cell_id("deepsig_ocudu", "o2", None, True)

    def test_a_row_at_the_threshold_of_its_stage(self):
        logits = [0.1 * value for value in range(10)] + [0.05 * value for value in range(10)]
        labels = [1] * 10 + [0] * 10
        made = receivers.row("aerial_framework", "o3", FILTER, False, self.REGISTRY, logits, labels,
                             {"alerts": 2, "of": 10}, list(range(20)), "a host")
        self.assertEqual(made["cell"], "f9-100-framework-o3-free_energy")
        self.assertEqual(made["decisions"]["target_absent"], {"of": 10, "alerts": 2})
        self.assertEqual(made["decisions"]["target_present"], {"of": 10, "detected": 6})
        with self.assertRaises(receivers.ReceiversError):
            receivers.threshold_of(logits, labels, 2, 144)


class Records(unittest.TestCase):
    def run_record(self, **changes):
        engine = {"schema": records.ENGINE_SCHEMA, "name": "tap-free_energy_filter-s07-l0", "builder_level": 0,
                  "files": {"tap.bin": "cd" * 32}, "gpu": {"name": "a GPU"}}
        made = {"schema": records.RUN_SCHEMA, "run_id": "i10-unit", "host": {"name": "a host", "gpu": {"name": "a GPU"}},
                "label": "functional", "labels": ["functional", "tv_direct"],
                "framework": {"revision": "ec862e6dc4a8", "patch": {"sha256": "ef" * 32}, "fetched": ["cuphy-src"]},
                "container": {}, "engines": [engine], "stimuli": {},
                "unity": {"slots": {str(slot): {"engine": "an engine", "payload_equal": True}
                                    for slot in (7, 8, 9, 17, 18, 19)}},
                "control": {"within": True, "coverage": {"paired": 3}}, "comparisons": [], "timed": {"rows": []},
                "timing": "the replay is untimed: this record supports no latency statement", "notes": []}
        made.update(changes)
        return records.sealed(made)

    def test_a_run_record_passes_and_closes_the_step(self):
        study = records.load_study(ROOT / "experiments/infocom_ws/framework/framework.json")
        record = records.check_run(self.run_record(), study)
        self.assertTrue(records.run_passed(record))

    def test_a_slot_index_that_did_not_decode_leaves_the_step_open(self):
        unity = {"slots": {"7": {"engine": "e", "payload_equal": True}, "8": {"engine": "e", "payload_equal": False},
                           "9": {"engine": "e", "payload_equal": True}}}
        self.assertFalse(records.run_passed(records.check_run(self.run_record(unity=unity))))

    def test_a_missing_slot_index_is_refused(self):
        study = records.load_study(ROOT / "experiments/infocom_ws/framework/framework.json")
        unity = {"slots": {"7": {"engine": "e", "payload_equal": True}}}
        with self.assertRaises(records.FrameworkRecordError):
            records.check_run(self.run_record(unity=unity), study)

    def test_a_latency_in_a_record_of_the_replay_is_refused(self):
        with self.assertRaises(records.FrameworkRecordError) as caught:
            records.check_run(self.run_record(control={"within": True, "coverage": {}, "latency_us": 4.0}))
        self.assertIn("no latency statement", str(caught.exception))
        with self.assertRaises(records.FrameworkRecordError):
            records.check_run(self.run_record(labels=["functional", "tv_direct", "timing_valid"]))

    def test_the_record_is_held_to_its_hash(self):
        record = self.run_record()
        record["run_id"] = "another"
        with self.assertRaises(records.FrameworkRecordError):
            records.check_run(record)

    def test_a_parity_record_holds_its_denominators(self):
        coverage = {"first": 3, "second": 3, "paired": 3, "only_first": 0, "only_second": 0, "compared": 2,
                    "no_common_support": 1}
        pair = {"id": "reference_pair-o2-free_energy_filter", "rows": ["f9-100-framework-o2", "f9-100-deepsig-o2"],
                "coverage": coverage, "error": {"elements": 1}}
        made = {"schema": records.PARITY_SCHEMA, "run_id": "i10-unit", "host": {}, "label": "functional",
                "labels": ["functional", "tv_direct"],
                "stacks": {"aerial_framework": {"revision": "ec862e6"}, "deepsig_ocudu": {"revision": "0123abc"}},
                "pairs": [pair], "fidelity": "", "rows": {}, "timing": "untimed"}
        records.check_parity(records.sealed(made))
        broken = dict(made, pairs=[dict(pair, coverage=dict(coverage, compared=3))])
        with self.assertRaises(records.FrameworkRecordError):
            records.check_parity(records.sealed(broken))
        with self.assertRaises(records.FrameworkRecordError):
            records.check_parity(records.sealed(dict(made, stacks={"aerial_framework": {"revision": "ec862e6"}})))

    def test_the_study_names_the_filters_the_slots_and_level_five(self):
        study = records.load_study(ROOT / "experiments/infocom_ws/framework/framework.json")
        self.assertEqual((study["slots"], study["levels"]["timed"], study["default_filter"]),
                         ([7, 8, 9, 17, 18, 19], 5, FILTER))
        self.assertEqual(study["stimuli"]["unity_floor"]["noise"], {"snr_db": 30.0, "seed": 20261211})
        with self.assertRaises(records.FrameworkRecordError):
            records.check_study(dict(study, stimuli={key: value for key, value in study["stimuli"].items()
                                                     if key != "unity_floor"}))
        with self.assertRaises(records.FrameworkRecordError):
            records.check_study(dict(study, levels={"tap": 0, "timed": 0}))
        with self.assertRaises(records.FrameworkRecordError):
            records.check_study(dict(study, labels=["functional", "timing_valid"]))


class Adapter(unittest.TestCase):
    def test_the_adapter_is_ascii_and_imports_nothing_of_this_project(self):
        sources = [path for path in sorted(ADAPTER.rglob("*"))
                   if path.is_file() and path.suffix in (".py", ".cpp", ".hpp", ".txt", ".md")]
        self.assertGreaterEqual(len(sources), 6)
        for path in sources:
            if True:
                text = path.read_text(encoding="ascii")
                self.assertNotIn("ocudu_cuda_isac", text, path.name)

    @unittest.skipIf(np is None, NEEDS)
    def test_the_static_arguments_have_the_types_of_the_fixture_of_the_pin(self):
        tap = load_adapter("tap")
        kept = tap.filter_config
        tap.filter_config = lambda method: ("the configuration of", method)
        try:
            inner = {"slot_number": 17, "n_dmrs_id": 1, "rww_regularizer_val": 1e-08, "start_prb": 0, "nl_offset": 0,
                     "scids": [0], "apply_cov_shrinkage": True, "qam_bits": 4, "dmrs_sym_idxs": [2, 11],
                     "data_sym_idxs": [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13], "dmrs_port_nums": [0], "layer2ue": [0],
                     "n_prb": 273, "n_ue": 1, "n_f": 3276, "n_t": 14, "energy": 2.0}
            made = dict(zip(tap.INNER_ORDER, tap.static_inputs(inner, FILTER)))
        finally:
            tap.filter_config = kept
        self.assertEqual(list(made), list(tap.INNER_ORDER))
        for name in ("scids", "dmrs_sym_idxs", "dmrs_port_nums"):
            self.assertIsInstance(made[name], tuple)
            self.assertTrue(all(type(element) is np.int64 for element in made[name]), name)
            # What the receiver of the pin does with a port: an array method on the element.
            self.assertEqual(((made[name][0] & 0b001) >> 0).astype(np.int32).dtype, np.dtype("int32"))
        self.assertEqual([int(element) for element in made["dmrs_sym_idxs"]], [2, 11])
        for name in ("data_sym_idxs", "layer2ue"):
            self.assertTrue(all(type(element) is int for element in made[name]), name)
        for name in ("slot_number", "n_dmrs_id", "start_prb", "nl_offset", "qam_bits", "n_prb", "n_ue", "n_f", "n_t"):
            self.assertIs(type(made[name]), int, name)
        self.assertEqual((made["energy"], made["apply_cov_shrinkage"], made["channel_filter_method"]), (2.0, True, FILTER))
        hash(tuple(made.values()))

    def test_an_engine_is_read_in_a_process_that_imported_nothing_of_the_pin(self):
        """The bindings of MLIR-TensorRT, as their wheels at the pin have them, behind stand-ins on disk.

        Two faults of replays on the Spark are held here. The bindings need the package ran imported before
        them: it loads libtvm_ffi.so, and a replay reads its engines in a new process. And an executable is
        made of the bytes of its file by the constructor of the runtime bindings: Executable.from_bytes, which
        a docstring of the pin names, is no name of them. The stand-ins have the names of the type stubs of
        mlir_tensorrt_runtime 0.4.2.dev20251112 that the adapter takes, and no other.
        """
        work = Path(tempfile.mkdtemp(prefix="i10-bindings-"))
        self.addCleanup(shutil.rmtree, work, True)
        refusal = ('import sys\nif "ran" not in sys.modules or len(sys.modules["ran"].REGISTERED) != 4:\n'
                   '    raise ImportError("libtvm_ffi.so: cannot open shared object file: No such file or directory")\n')
        plugin = ('import ran\n\n\nclass Plugin:\n    def __init__(self, name):\n        self.name = name\n'
                  '        ran.REGISTERED.append(name)\n\n    def get_config(self):\n        return {"plugin_name": self.name}\n\n\n')
        runtime = refusal + (
            "\n\nclass Executable:\n    def __init__(self, buffer):\n        self.buffer = bytes(buffer)\n\n"
            "    def serialize(self):\n        return self.buffer\n\n\n"
            "class Stream:\n    def sync(self):\n        return None\n\n\n"
            "class Device:\n    stream = Stream()\n\n\n"
            "class RuntimeClient:\n    def get_devices(self):\n        return [Device()]\n\n"
            "    def create_memref(self, array, shape=None, dtype=None, device=None, stream=None):\n        return array\n\n"
            "    def copy_to_host(self, device_memref, stream=None):\n        return device_memref\n\n\n"
            "class RuntimeSessionOptions:\n    def __init__(self, num_devices=1, device_id=0):\n        pass\n\n\n"
            "class RuntimeSession:\n    def __init__(self, client, options, executable):\n        pass\n\n"
            "    def execute_function(self, name, in_args, out_args, stream=None):\n        return None\n")
        files = {"ran/__init__.py": "REGISTERED = []\n", "ran/trt_plugins/__init__.py": "",
                 "ran/trt_plugins/dmrs.py": plugin + 'dmrs_3276 = Plugin("dmrs_3276")\n',
                 "ran/trt_plugins/fft.py": plugin + 'fft_2048, ifft_2048 = Plugin("fft_2048"), Plugin("ifft_2048")\n',
                 "ran/trt_plugins/cholesky_factor_inv.py": plugin + 'cholesky_inv_4x4 = Plugin("cholesky_inv_4x4")\n',
                 "mlir_tensorrt/__init__.py": "", "mlir_tensorrt/compiler/__init__.py": "",
                 "mlir_tensorrt/runtime/__init__.py": "",
                 # The compiler bindings of the pin hold an Executable without from_bytes, as these do.
                 "mlir_tensorrt/compiler/api.py": refusal + ("\n\nclass Executable:\n    def __init__(self, buffer):\n"
                                                             "        self.buffer = bytes(buffer)\n"),
                 "mlir_tensorrt/runtime/api.py": runtime}
        for name, text in files.items():
            (work / "stand_ins" / name).parent.mkdir(parents=True, exist_ok=True)
            (work / "stand_ins" / name).write_text(text, encoding="ascii")
        engine = work / "tap-free_energy_filter-s07-l0"
        engine.mkdir()
        (engine / "tap.bin").write_bytes(b"an executable")
        (engine / "engine.json").write_text(json.dumps({
            "executable": "tap.bin", "files": {"tap.bin": hashlib.sha256(b"an executable").hexdigest()}}), encoding="ascii")

        def process(code, stand_ins=work / "stand_ins"):
            return subprocess.run([sys.executable, "-c", code, str(stand_ins), str(ADAPTER), str(engine)],
                                  capture_output=True, text=True, timeout=120, check=False)
        head = "import json\nimport sys\nsys.path[:0] = sys.argv[1:3]\n"
        first = process(head + "import mlir_tensorrt.runtime.api\n")
        self.assertNotEqual(first.returncode, 0)
        self.assertIn("libtvm_ffi.so", first.stderr)
        read = process(head + "import tap\nexecutable, record = tap.load_engine(sys.argv[3])\n"
                              "_, runtime = tap.pin_runtime()\n"
                              "print(json.dumps([type(executable) is runtime.Executable, executable.buffer.decode('ascii'), "
                              "record['executable'], tap.bindings_report()]))\n")
        self.assertEqual(read.returncode, 0, read.stderr)
        names = sum(1 + len(members) for members in load_adapter("tap").BINDINGS.values())
        self.assertEqual(json.loads(read.stdout), [True, "an executable", "tap.bin", {"checked": names, "missing": []}])
        # Bindings of another version, without one of the names: the report names it before anything is lowered.
        other = work / "other"
        shutil.copytree(work / "stand_ins", other)
        api = other / "mlir_tensorrt/runtime/api.py"
        api.write_text(api.read_text(encoding="ascii").replace("def copy_to_host", "def copy_to_the_host")
                       .replace("class RuntimeSessionOptions", "class SessionOptions"), encoding="ascii")
        said = process(head + "import tap\nprint(json.dumps(tap.bindings_report()))\n", other)
        self.assertEqual(json.loads(said.stdout)["missing"], ["runtime.RuntimeClient.copy_to_host", "runtime.RuntimeSessionOptions"],
                         said.stderr)
        # No function of the adapter reaches the bindings by another way than the one that imports ran first,
        # and none calls the method that the bindings do not hold.
        source = (ADAPTER / "tap.py").read_text(encoding="ascii")
        body = source.split("def pin_runtime():", 1)[1].split("\ndef ", 1)[0]
        self.assertEqual(source.count("import mlir_tensorrt"), body.count("import mlir_tensorrt"))
        self.assertLess(body.index("import ran"), body.index("import mlir_tensorrt"))
        for text in (source, (ADAPTER / "replay.py").read_text(encoding="ascii")):
            self.assertNotIn("from_bytes(", text)
        self.assertNotIn("import mlir_tensorrt", (ADAPTER / "replay.py").read_text(encoding="ascii"))

    def test_what_an_interrupted_lowering_left_is_removed_and_an_engine_is_not(self):
        replay = load_adapter("replay")
        work = Path(tempfile.mkdtemp(prefix="i10-lower-"))
        self.addCleanup(shutil.rmtree, work, True)
        left = work / "tap-free_energy_filter-s07-l0"
        left.mkdir()
        (left / "tap.original.stablehlo.mlir").write_text("what an attempt wrote before it stopped")
        self.assertTrue(replay.clear_interrupted(left))
        self.assertFalse(left.exists())
        self.assertFalse(replay.clear_interrupted(left))
        left.mkdir()
        (left / "engine.json").write_text("{}")
        with self.assertRaises(replay.ReplayError):
            replay.clear_interrupted(left)
        self.assertTrue((left / "engine.json").is_file())

    @unittest.skipIf(np is None, NEEDS)
    def test_a_line_names_soft_bits_that_are_not_finite(self):
        replay = load_adapter("replay")
        found = replay.soft_bits(np.array([1.0, -3.0, np.nan, np.inf]))
        self.assertEqual((found["elements"], found["not_finite"], found["mean_magnitude"]), (4, 2, 2.0))
        self.assertEqual(replay.soft_bits(np.full(3, np.nan))["mean_magnitude"], None)
        self.assertEqual(replay.finite(np.array([1.5, np.nan])), [1.5, None])

    @unittest.skipIf(np is None, NEEDS)
    def test_the_filters_of_the_tap_are_those_of_the_study(self):
        tap = load_adapter("tap")
        self.assertEqual(tuple(tap.FILTERS), records.FILTERS)
        self.assertEqual(tuple(tap.FILTERS), importer.FILTERS)
        self.assertEqual(tap.ENGINE_SCHEMA, records.ENGINE_SCHEMA)
        self.assertEqual((tap.DEBUG_LEVEL, tap.RELEASE_LEVEL), (0, records.TIMED_LEVEL))
        self.assertEqual(tap.ESTIMATES[:2], tuple(importer.ESTIMATES))


if __name__ == "__main__":
    unittest.main()
