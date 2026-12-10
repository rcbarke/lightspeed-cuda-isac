#!/usr/bin/env python3
"""A stand-in for the receiver replay of implementation index I-06, for hosts without an OCUDU build and without a GPU.

build_cell makes what the stage replay of scripts/stage_matrix.py leaves for one cell, on a small
grid of its own: 4 resource blocks, two receive planes, DM-RS on symbols 2 and 11 with a comb of
two. Only the receiver is a model. For every opportunity of a few matched pairs:

  H, X, W     a static channel with a ripple where a target is, a unit-modulus transmit grid and
              noise, as complex64 arrays
  O2 record   the scalar reference of the accepted modules, element by element: the grid of
              ocudu_cuda_isac.episodes.grid_apply.apply and stored, then
              ocudu_cuda_isac.sensing.pilot_ls.ls on each pilot. Nothing of stage_views is used
  O3 record   that estimate held on both subcarriers of each pilot, as complex FP16: what a
              receiver that interpolates by repetition would export on every subcarrier

The records are built with the factories of tests/unit/test_cusense_frontend.py. Everything
after them is the real code: stage_views forms the other stages, the accepted streams window every
arm, the stages fit and score of the tool run as they are, and the export record is a stand-in
that names no measurement.

It is not a test module: discovery skips it.
"""

import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.episodes import domain_matrix as evaluator  # noqa: E402
from ocudu_cuda_isac.episodes import grid_apply  # noqa: E402
from ocudu_cuda_isac.episodes import stage_views as views  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.sensing import cusense  # noqa: E402
from ocudu_cuda_isac.sensing import pilot_ls as o2_reference  # noqa: E402
import stage_matrix as tool  # noqa: E402
import test_cusense_frontend as front  # noqa: E402

CELL = "demo_20mhz"
RX, BLOCKS, GRID_SYMBOLS = 2, 4, 14
SUBCARRIERS = 12 * BLOCKS
PILOTS = list(range(0, SUBCARRIERS, 2))
SLOTS, PERIODS, PERIOD_SLOTS = (7, 8, 9), 2, 10
GAIN = 1.5
GRANT = "unit-grant"
SEED = 20261213
PAIRS = {"training": 4, "validation": 3}
GRID = {"rows": 4, "cols": 3, "cell_m": [(front.AREA["y_m"][1] - front.AREA["y_m"][0]) / 4,
                                        (front.AREA["x_m"][1] - front.AREA["x_m"][0]) / 3],
        "origin_m": [front.AREA["x_m"][0], front.AREA["y_m"][0]], "area": front.AREA, "rule": "unit grid"}
PROFILE = {"carrier": {"scs_khz": 30}}
DERIVED = {"o2": {"shape": [RX, len(front.SYMBOLS), len(PILOTS)], "bytes": 8 * RX * len(front.SYMBOLS) * len(PILOTS)},
           "o3": {"bytes_fp16": 4 * RX * len(front.SYMBOLS) * SUBCARRIERS},
           "grid": {"bytes_stored": 4 * RX * GRID_SYMBOLS * SUBCARRIERS},
           "subcarriers": SUBCARRIERS, "dmrs_symbols": len(front.SYMBOLS), "tdd_period_slots": PERIOD_SLOTS}
DD = {"static": "none", "delay_bins": 16, "doppler_grid": {"bins": 5, "step_hz": 360.0}, "floor_db": 120.0}


class Source:
    """The pilot rectangle of the unit grant, with the fields that the lattice of stage_views reads."""

    def __init__(self, reference):
        self.symbols, self.subcarriers = list(front.SYMBOLS), list(PILOTS)
        self.rx_planes, self.subcarrier_step = RX, 2
        self.cells = [[row * len(PILOTS) + column for column in range(len(PILOTS))] for row in range(len(self.symbols))]
        self.reference = [complex(value) for value in reference]


class Entry:
    """The arrays of one entry, in memory: H of both cases and W, by opportunity."""

    def __init__(self, h, w):
        self._h, self._w = h, w

    def h(self, case, index):
        return self._h[case][index]

    def w(self, index):
        return self._w[index]

    def close(self):
        pass


class Context(evaluator.Replay):
    """What a capture replays, from arrays in memory instead of the plans of a tapped run."""

    def __init__(self, x, entries, where, truth):
        reference = [x[symbol, subcarrier] for symbol in front.SYMBOLS for subcarrier in PILOTS]
        self.gain, self.grids = GAIN, {GRANT: x}
        self.lattices = {GRANT: views.Lattice(Source(reference))}
        self.entries, self.where, self.truth = entries, where, truth


def reference_estimate(h, x, w):
    """The stage O2 of one opportunity by the accepted scalar references: [plane][symbol row][pilot] and its validity."""
    shape = (RX, 1, GRID_SYMBOLS, SUBCARRIERS)
    grid = grid_apply.stored(grid_apply.apply(shape, [complex(value) for value in x.ravel()],
                                              [complex(value) for value in h.ravel()],
                                              [complex(value) for value in w.ravel()], GAIN))
    values = np.zeros((RX, len(front.SYMBOLS), len(PILOTS)), dtype="<c8")
    valid = np.zeros(values.shape, dtype=bool)
    for plane in range(RX):
        for row, symbol in enumerate(front.SYMBOLS):
            for column, subcarrier in enumerate(PILOTS):
                found, ok = o2_reference.ls(grid[(plane * GRID_SYMBOLS + symbol) * SUBCARRIERS + subcarrier],
                                            complex(x[symbol, subcarrier]))
                values[plane, row, column], valid[plane, row, column] = (found if ok else 0), ok
    return values, valid


def table_of():
    """A split table of the unit set, with what a row of the matrix cites of its inputs."""
    rows = []
    for group, count in PAIRS.items():
        for pair in range(count):
            name = f"ep-{group}-{pair}"
            rows.append({"episode_id": name, "trajectory": f"walk-{group}-{pair % 2}", "group": group,
                         "directory": f"/unit/{name}", "periods": PERIODS, "opportunities": PERIODS * len(SLOTS),
                         "keys": {case: o2_reference.opaque_key(f"rz-{name}-{case}") for case in ("a", "b")},
                         "grid_gain": GAIN, "manifest_sha256": hashlib.sha256(name.encode()).hexdigest(),
                         "noise_seed": 1000 + len(rows), "snr_db": 30.0, "condition": {"index": 0},
                         "grants": {GRANT: hashlib.sha256(GRANT.encode()).hexdigest()}})
    return {"schema": "presence-split/v1", "set_id": "unit-set", "set_status": "proposed", "config_sha256": "c" * 64,
            "assignment_sha256": "a" * 64, "unit": "trajectory", "rule": "unit",
            "groups": {group: sorted({row["trajectory"] for row in rows if row["group"] == group}) for group in PAIRS},
            "labels": {"a": 0, "b": 1}, "counts": dict(PAIRS), "episodes": rows}


def capture(generator, x, rows, name, role, specs, table, directory, tolerance):
    """One capture of some pairs: the records of both stages by the references, then the real windows of every arm."""
    grid = cusense.grid_record(GRID)
    entries, where, truth, o2, o3, keys = {}, {}, {}, [], [], []
    period = 0
    for number, row in enumerate(rows):
        cell = (number % GRID["rows"], number % GRID["cols"])
        count = PERIODS * len(SLOTS)
        static = np.ones((RX, GRID_SYMBOLS, SUBCARRIERS), dtype=np.complex128)
        along, element = np.arange(SUBCARRIERS)[None, None, :], np.arange(RX)[:, None, None]
        ripple = 0.2 * np.exp(2j * np.pi * ((cell[0] + 1) * along / SUBCARRIERS + 0.25 * (cell[1] + 1) * element))
        h = {"a": np.repeat(static[None], count, axis=0).astype("<c8"),
             "b": np.repeat((static + ripple)[None], count, axis=0).astype("<c8")}
        w = (0.02 * (generator.standard_normal((count, RX, GRID_SYMBOLS, SUBCARRIERS))
                     + 1j * generator.standard_normal((count, RX, GRID_SYMBOLS, SUBCARRIERS)))).astype("<c8")
        entries[row["directory"]] = Entry(h, w)
        for case in ("a", "b"):
            key = row["keys"][case]
            keys.append(key)
            truth[key] = {"present": case == "b", "entry": row["directory"], "opportunities": {}}
            for index in range(count):
                slot = PERIOD_SLOTS * (period + index // len(SLOTS)) + SLOTS[index % len(SLOTS)]
                opportunity = o2_reference.opaque_key(f"rz-{row['episode_id']}-{case}.{index:04d}")
                where[(int(key, 16), int(opportunity, 16))] = (row["directory"], case, index, GRANT)
                truth[key]["opportunities"][opportunity] = {
                    "index": index, "cell": list(cell) if case == "b" else None,
                    "position_m": cusense.cell_centre(grid, cell) if case == "b" else None}
                values, valid = reference_estimate(h[case][index], x, w[index])
                options = {"episode": int(key, 16), "opportunity": int(opportunity, 16)}
                o2.append(front.o2_record(values.transpose(0, 2, 1), slot, len(o2), valid.transpose(0, 2, 1), **options))
                held = np.repeat(values.transpose(0, 2, 1), 2, axis=1)
                o3.append(front.o3_record(held, slot, len(o3), np.repeat(valid.transpose(0, 2, 1), 2, axis=1), **options))
            period += PERIODS
    archives = {"o2": SimpleNamespace(records=o2, by_opportunity={record.header["opportunity"]: record for record in o2}),
                "o3": SimpleNamespace(records=o3, by_opportunity={record.header["opportunity"]: record for record in o3})}
    part = evaluator.capture_windows(Context(x, entries, where, truth), archives, specs, table, role, keys, tolerance,
                                     directory)
    decodes = 2 * len(o2)
    times = {"count": len(o2) - 1, "mean_us": 900.0, "p50_us": 880.0, "p99_us": 1200.0, "max_us": 1300.0}
    part.update(name=name, episodes=[row["episode_id"] for row in rows], opportunities=len(o2),
                decodes={"decoded": decodes, "planned": decodes},
                paths={"cpu": {"host": len(o2)}, "cuda": {"cuda": len(o2)}}, fallbacks=[],
                service_us={"cpu": dict(times), "cuda": dict(times)}, tap_us={"o2_pilot_ls": None, "o3_executed": None},
                seconds={"replay": 0.5, "windows": 0.5}, plan_sha256="d" * 64)
    return part


def study_of():
    """The declared study with the budget of a unit test: a small model and a few epochs on the CPU."""
    study = json.loads((ROOT / tool.STUDY).read_text(encoding="ascii"))
    budget = study["budget"]["cusense_like"]
    budget["model"].update(stem_channels=4, block_channels=[4, 8, 8], hidden=[8, 8], dropout=[0.0, 0.0])
    budget["optimizer"].update(epochs=4, batch_size=8, learning_rate=0.02)
    budget["loss"].update(sigma_cells=0.5)
    budget.update(min_per_class=1, device="cpu")
    study["budget"]["delay_doppler"].update(min_per_class=1, max_iterations=50)
    study["chains"]["delay_doppler"].update(DD)
    return study


def build_cell(job, seed=7):
    """The directory of one cell of a job after its stage replay. Returns the cell of the tool, ready for its stage fit."""
    study = study_of()
    specs = {"cusense_like": {arm: evaluator.cnn_spec(CELL, arm, PROFILE, DERIVED, SLOTS)
                              for arm, _, _ in evaluator.arm_names()["cusense_like"]},
             "delay_doppler": {arm: evaluator.dd_spec(CELL, arm, PROFILE, DERIVED, SLOTS, DD)
                               for arm, _, _ in evaluator.arm_names()["delay_doppler"]}}
    budget = study["budget"]
    plan = {"schema": tool.JOB_SCHEMA, "index": dm.INDEX, "mode": "probe", "seeds": [SEED], "seed_of_record": SEED,
            "budget": budget, "take": None, "entries_per_run": 2,
            "budget_sha256": {chain: dm.sha256_of({"chain": chain, "budget": budget[chain]}) for chain in dm.CHAINS},
            "cells": {CELL: {"cell": CELL, "short": dm.CELL_SHORT[CELL], "set": "unit-set", "set_dir": "/unit",
                             "set_manifest_sha256": "5" * 64, "slots": list(SLOTS), "periods": PERIODS, "slot_us": 500.0,
                             "exports": dm.stage_exports(DERIVED), "specs": specs}}}
    plan["sha256"] = dm.sha256_of(plan)
    protocol = {"protocol": "W", "version": 1, "status": "draft"}
    cell = tool.Cell(plan, study, protocol, CELL, job, {}, lambda text: None)
    table = table_of()
    tool.open_replay(cell, table, GRID)
    generator = np.random.Generator(np.random.PCG64(seed))
    x = np.exp(0.5j * np.pi * generator.integers(0, 4, (GRID_SYMBOLS, SUBCARRIERS))).astype("<c8")
    rows = {group: [row for row in table["episodes"] if row["group"] == group] for group in PAIRS}
    chunks = [("training-00", "training", rows["training"][:2]), ("training-01", "training", rows["training"][2:]),
              ("validation-00", "validation", rows["validation"])]
    parts = [capture(generator, x, some, name, role, specs, table, cell.directory / "parts" / name,
                     study["tolerance"]["o1_o2"]) for name, role, some in chunks]
    tool.close_replay(cell, table, parts, {"reference_entry": "a unit stand-in", "grants": {GRANT: "e" * 64},
                                           "adapter": {"build": "none: a unit stand-in", "sources_sha256": None}},
                      time.monotonic())
    return cell


def stand_in_export(cell):
    """The record that ends the stage export, without an engine: it names the deployed entry and no measurement."""
    fits = tool.read_json(cell.record("fit"))
    replay = tool.read_json(cell.record("replay"))
    fit = next(item for item in fits["fits"] if item["support"] == dm.DEPLOYED_SUPPORT)
    engine_dir = cell.directory / "export" / "engine" / "engine"
    engine_dir.mkdir(parents=True)
    (engine_dir / "model.plan").write_bytes(b"a unit stand-in of an engine\n")
    engine = {"sha256": tool.digest(engine_dir / "model.plan"), "artifact_sha256": fit["artifact_sha256"],
              "library": {"version": "none"}, "device": {"name": "none: a unit stand-in"}, "precision": "fp32", "bytes": 29,
              "directory": str(engine_dir.relative_to(cell.directory)), "onnx_sha256": "f" * 64}
    tool.write_once(cell.record("export"), {
        "schema": tool.PARITY_SCHEMA, "index": dm.INDEX, "cell": cell.name, "mode": cell.plan["mode"],
        "plan_sha256": cell.plan["sha256"],
        "artifact": {"id": fit["id"], "sha256": fit["artifact_sha256"], "directory": fit["directory"], "seed": fit["seed"]},
        "engine": engine, "tolerance": {}, "group": "validation",
        "captures": {"validation-00": {"problems": [], "joined": 0}}, "problems": 0,
        "latency": {"problem": None, "windows": 0}, "service_us": replay["service_us"], "tap_us": replay["tap_us"],
        "graded": False})
