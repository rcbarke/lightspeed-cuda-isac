#!/usr/bin/env python3
"""A stand-in for the kept job of implementation index I-06, for the unit gate of I-06.5 on hosts without a receiver.

The half step reads what the job of scripts/stage_matrix.py kept: the archives of its replay,
its sample sets, its artifacts and its scores. build() makes such a job for one cell on a small
grid of its own, 4 resource blocks on two receive planes, and then runs the stages of
scripts/stage_controls.py on it as they are. Only the receiver is a model:

  H, X, W     for each of three clutter states a static channel of a direct path and a few
              reflections; for the target-present member of a pair one more path whose length
              changes at a walking pace; noise at two levels. Eight TDD periods per entry, so
              that a window of eight periods exists
  O2 record   the pilot least squares of the grid that H, X and W give, by the array kernels of
              ocudu_cuda_isac.episodes.stage_views, which tests/unit/test_stage_views.py holds
              against their scalar references
  O3 record   that estimate averaged over its two DM-RS symbols and smoothed over three pilots,
              held on both subcarriers of each pilot, as complex FP16

The records are built with the factories of tests/unit/test_cusense_frontend.py. Everything
after them is the code of the two steps: the windows of every arm through the accepted streams,
the fits of scripts/train_cusense.py and scripts/train_presence.py, the scoring of the matrix,
and the six stages of the half step. The fits of the job of I-06 run in this process, through
the main function of each tool, so that a unit module starts no interpreter.

The tool of the half step opens a kept capture through one seam, open_capture. Here that seam
answers with the records that this module made, and with nothing of a disk.

It is not a test module: discovery skips it.
"""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocudu_cuda_isac.episodes import domain_matrix as evaluator  # noqa: E402
from ocudu_cuda_isac.episodes import stage_views as views  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.sensing import cusense, features  # noqa: E402
from ocudu_cuda_isac.sensing import pilot_ls as o2_reference  # noqa: E402
import domain_matrix_double as base  # noqa: E402
import stage_controls as controls  # noqa: E402
import stage_matrix as tool  # noqa: E402
import test_cusense_frontend as front  # noqa: E402

CELL = base.CELL
RX, SUBCARRIERS, PILOTS, GRID_SYMBOLS = base.RX, base.SUBCARRIERS, base.PILOTS, base.GRID_SYMBOLS
SLOTS, PERIODS, PERIOD_SLOTS = base.SLOTS, 8, base.PERIOD_SLOTS
GAIN, GRANT, SEED = base.GAIN, base.GRANT, base.SEED
CLUTTER, LEVELS = ("c0_empty", "c1_cabinet", "c2_cabinet_panel"), (20.0, 30.0)
PAIRS = {"training": 2, "validation": 1}  # for each clutter state and noise level
CARRIER_HZ, SCS_HZ, LIGHT = 3.5e9, 30e3, 299792458.0
SYMBOLS = {CELL: list(front.SYMBOLS)}
_BUILT = {}


def table_of():
    """A split table of the unit set: every pair with its clutter state and its noise level."""
    rows = []
    for group, count in PAIRS.items():
        for state in CLUTTER:
            for level in LEVELS:
                for pair in range(count):
                    name = f"ep-{group}-{state}-{int(level)}-{pair}"
                    rows.append({"episode_id": name, "trajectory": f"walk-{group}-{pair}", "group": group,
                                 "directory": f"/unit/{name}", "periods": PERIODS, "opportunities": PERIODS * len(SLOTS),
                                 "keys": {case: o2_reference.opaque_key(f"rz-{name}-{case}") for case in ("a", "b")},
                                 "grid_gain": GAIN, "manifest_sha256": hashlib.sha256(name.encode()).hexdigest(),
                                 "noise_seed": 1000 + len(rows), "snr_db": level,
                                 "condition": {"clutter": state, "snr_db": level, "index": len(rows)},
                                 "grants": {GRANT: hashlib.sha256(GRANT.encode()).hexdigest()}})
    return {"schema": "presence-split/v1", "set_id": "unit-set", "set_status": "proposed", "config_sha256": "c" * 64,
            "assignment_sha256": "a" * 64, "unit": "trajectory", "rule": "unit",
            "groups": {group: sorted({row["trajectory"] for row in rows if row["group"] == group}) for group in PAIRS},
            "labels": {"a": 0, "b": 1}, "counts": {group: sum(row["group"] == group for row in rows) for group in PAIRS},
            "episodes": rows}


def background(state):
    """The static channel of one clutter state: [rx, subcarrier], a direct path and a few reflections."""
    local = np.random.Generator(np.random.PCG64(100 + state))
    frequency = (np.arange(SUBCARRIERS) - SUBCARRIERS / 2) * SCS_HZ
    h = np.zeros((RX, SUBCARRIERS), dtype=np.complex128)
    for path in range(3 + 2 * state):
        delay = 0.0 if path == 0 else local.uniform(20e-9, 400e-9)
        gain = 1.0 if path == 0 else 10 ** (-local.uniform(4, 14) / 20)
        phase = np.exp(2j * np.pi * local.uniform())
        h += gain * phase * np.exp(-2j * np.pi * frequency[None, :] * delay) \
            * np.exp(1j * np.pi * local.uniform(-1, 1) * np.arange(RX))[:, None]
    return h, frequency


def capture(generator, x, rows, name, role, specs, table, directory, tolerance, kept):
    """One capture of some pairs: the records of both stages, then the windows of every arm of the job of I-06."""
    grid = cusense.grid_record(base.GRID)
    entries, where, truth, o2, o3, keys = {}, {}, {}, [], [], []
    lattice = views.Lattice(base.Source([x[symbol, subcarrier] for symbol in front.SYMBOLS for subcarrier in PILOTS]))
    period, count = kept["periods"], PERIODS * len(SLOTS)
    for number, row in enumerate(rows):
        static, frequency = background(CLUTTER.index(row["condition"]["clutter"]))
        power = float((np.abs(static) ** 2).mean())
        amplitude = np.sqrt(power) * 10 ** (-generator.uniform(6.0, 12.0) / 20)
        delay0, rate = generator.uniform(40e-9, 300e-9), generator.uniform(1.0, 3.0) * generator.choice((-1.0, 1.0))
        angle, phase0 = generator.uniform(-1, 1), np.exp(2j * np.pi * generator.uniform())
        cell = (int(generator.integers(0, base.GRID["rows"])), int(generator.integers(0, base.GRID["cols"])))
        h = {case: np.zeros((count, RX, GRID_SYMBOLS, SUBCARRIERS), dtype="<c8") for case in ("a", "b")}
        slots = []
        for index in range(count):
            slot = PERIOD_SLOTS * (period + index // len(SLOTS)) + SLOTS[index % len(SLOTS)]
            slots.append(slot)
            h["a"][index] = static[:, None, :]
            for symbol in range(GRID_SYMBOLS):
                seconds = features.symbol_time_tc(30, slot, symbol) / features.TC_PER_SECOND
                delay = delay0 + rate * seconds / LIGHT
                target = amplitude * phase0 * np.exp(-2j * np.pi * (CARRIER_HZ + frequency[None, :]) * delay) \
                    * np.exp(1j * np.pi * angle * np.arange(RX))[:, None]
                h["b"][index, :, symbol, :] = static + target
        sigma = np.sqrt(power * 10 ** (-row["snr_db"] / 10) / 2)
        w = (sigma * (generator.standard_normal((count, RX, GRID_SYMBOLS, SUBCARRIERS))
                      + 1j * generator.standard_normal((count, RX, GRID_SYMBOLS, SUBCARRIERS)))).astype("<c8")
        entries[row["directory"]] = base.Entry(h, w)
        for case in ("a", "b"):
            key = row["keys"][case]
            keys.append(key)
            truth[key] = {"present": case == "b", "entry": row["directory"], "opportunities": {}}
            for index in range(count):
                opportunity = o2_reference.opaque_key(f"rz-{row['episode_id']}-{case}.{index:04d}")
                where[(int(key, 16), int(opportunity, 16))] = (row["directory"], case, index, GRANT)
                truth[key]["opportunities"][opportunity] = {
                    "index": index, "cell": list(cell) if case == "b" else None,
                    "position_m": cusense.cell_centre(grid, cell) if case == "b" else None}
                values, valid = views.o1_view(lattice, h[case][index], x, w[index], GAIN)
                options = {"episode": int(key, 16), "opportunity": int(opportunity, 16)}
                o2.append(front.o2_record(values.transpose(0, 2, 1), slots[index], len(o2), valid.transpose(0, 2, 1),
                                          **options))
                mean = values.mean(axis=1, keepdims=True)
                smooth = np.stack([np.convolve(mean[plane, 0], [0.25, 0.5, 0.25], mode="same")
                                   for plane in range(RX)])[:, None, :]
                held = np.repeat(np.repeat(smooth, 2, axis=1).transpose(0, 2, 1), 2, axis=1)
                o3.append(front.o3_record(held, slots[index], len(o3), np.ones(held.shape, dtype=bool), **options))
        period += PERIODS
    kept["periods"] = period
    archives = {"o2": SimpleNamespace(records=o2, by_opportunity={record.header["opportunity"]: record for record in o2}),
                "o3": SimpleNamespace(records=o3, by_opportunity={record.header["opportunity"]: record for record in o3})}
    context = base.Context(x, entries, where, truth)
    kept["captures"][name] = (context, archives, keys)
    part = evaluator.capture_windows(context, archives, specs, table, role, keys, tolerance, directory)
    decodes = 2 * len(o2)
    times = {"count": len(o2) - 1, "mean_us": 900.0, "p50_us": 880.0, "p99_us": 1200.0, "max_us": 1300.0}
    part.update(name=name, episodes=[row["episode_id"] for row in rows], opportunities=len(o2),
                decodes={"decoded": decodes, "planned": decodes},
                paths={"cpu": {"host": len(o2)}, "cuda": {"cuda": len(o2)}}, fallbacks=[],
                service_us={"cpu": dict(times), "cuda": dict(times)}, tap_us={"o2_pilot_ls": None, "o3_executed": None},
                seconds={"replay": 0.5, "windows": 0.5}, plan_sha256="d" * 64)
    return part


@contextlib.contextmanager
def in_process(module):
    """Run the fits that a tool starts as processes inside this one, through the main function of each script."""
    plain, loaded = module.run_logged, {}

    def run_logged(command, log, timeout, env=None):
        script = Path(str(command[1]))
        if script.name not in loaded:
            loaded[script.name] = module.load_script(f"unit_{script.stem}", script)
        said = io.StringIO()
        try:
            with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
                status = loaded[script.name].main([str(word) for word in command[2:]])
        except SystemExit as error:
            status = error.code if isinstance(error.code, int) else 2
        Path(log).write_text(said.getvalue())
        text = said.getvalue().strip().splitlines()
        return status, (text[-1] if text else "")

    module.run_logged = run_logged
    try:
        yield
    finally:
        module.run_logged = plain


def study_of():
    """The study of I-06 with the budget of a unit test, for windows of eight periods."""
    study = base.study_of()
    study["budget"]["cusense_like"]["optimizer"].update(epochs=6)
    return study


def build_source(job, seed=11):
    """The directory of one cell of a job of I-06, complete, and the captures it would have kept on a disk."""
    study = study_of()
    derived = dict(base.DERIVED)
    specs = {"cusense_like": {arm: evaluator.cnn_spec(CELL, arm, base.PROFILE, derived, SLOTS)
                              for arm, _, _ in evaluator.arm_names()["cusense_like"]},
             "delay_doppler": {arm: evaluator.dd_spec(CELL, arm, base.PROFILE, derived, SLOTS, base.DD)
                               for arm, _, _ in evaluator.arm_names()["delay_doppler"]}}
    budget = study["budget"]
    plan = {"schema": tool.JOB_SCHEMA, "index": dm.INDEX, "mode": "probe", "seeds": [SEED], "seed_of_record": SEED,
            "study": {"path": tool.STUDY, "sha256": tool.digest(ROOT / tool.STUDY)},
            "budget": budget, "take": None, "entries_per_run": 6,
            "budget_sha256": {chain: dm.sha256_of({"chain": chain, "budget": budget[chain]}) for chain in dm.CHAINS},
            "cells": {CELL: {"cell": CELL, "short": dm.CELL_SHORT[CELL], "set": "unit-set", "set_dir": "/unit",
                             "set_manifest_sha256": "5" * 64, "slots": list(SLOTS), "periods": PERIODS, "slot_us": 500.0,
                             "exports": dm.stage_exports(derived), "specs": specs}}}
    plan["sha256"] = dm.sha256_of(plan)
    protocol = {"protocol": "W", "version": 1, "status": "draft"}
    cell = tool.Cell(plan, study, protocol, CELL, job, {}, lambda text: None)
    table = table_of()
    tool.open_replay(cell, table, base.GRID)
    generator = np.random.Generator(np.random.PCG64(seed))
    x = np.exp(0.5j * np.pi * generator.integers(0, 4, (GRID_SYMBOLS, SUBCARRIERS))).astype("<c8")
    rows = {group: [row for row in table["episodes"] if row["group"] == group] for group in PAIRS}
    chunks = [("training-00", "training", rows["training"][:6]), ("training-01", "training", rows["training"][6:]),
              ("validation-00", "validation", rows["validation"])]
    kept = {"periods": 0, "captures": {}}
    parts = [capture(generator, x, some, name, role, specs, table, cell.directory / "parts" / name,
                     study["tolerance"]["o1_o2"], kept) for name, role, some in chunks]
    tool.close_replay(cell, table, parts, {"reference_entry": "a unit stand-in", "grants": {GRANT: "e" * 64},
                                           "adapter": {"build": "none: a unit stand-in", "sources_sha256": None}},
                      time.monotonic())
    with in_process(tool):
        tool.stage_fit(cell)
    base.stand_in_export(cell)
    tool.stage_score(cell)
    tool.write_once(Path(job) / "job.json", {"schema": tool.JOB_SCHEMA, "plan": plan, "created_utc": "unit",
                                             "host": "unit", "commit": None})
    return cell, kept["captures"]


def controls_plan(source_plan):
    """The plan of the half step for the stand-in job, with the resampling of a unit test."""
    study = controls.sc.check_study(json.loads((ROOT / controls.STUDY).read_text(encoding="ascii")))
    protocol = {"protocol": "W", "version": 1, "resampling": {"seed": 20261209, "count": 200}}
    plan = controls.plan_of(study, {"path": controls.STUDY, "sha256": controls.digest(ROOT / controls.STUDY)}, source_plan,
                            protocol, SYMBOLS)
    return plan, study


@contextlib.contextmanager
def captures_of(kept):
    """Answer the seam of the tool with the records of this module: what a capture replays, and its two archives."""
    plain = controls.open_capture

    def open_capture(cell, item):
        context, archives, keys = kept[item["name"]]
        return context, archives, keys, {"name": item["name"], "role": item["role"], "plan_sha256": item["plan_sha256"],
                                         "records": {stream: len(archive.records) for stream, archive in archives.items()},
                                         "verified": "a unit stand-in: the records are those this module made"}

    controls.open_capture = open_capture
    try:
        yield
    finally:
        controls.open_capture = plain


def build(root=None):
    """The stand-in job of I-06 and the job of the half step on it, built once in a process.

    Returns a namespace: source (the cell of the tool of I-06), cell (that of the half step),
    job, source_job, plan, study, captures and the record of each stage.
    """
    if "made" in _BUILT:
        return _BUILT["made"]
    root = Path(root or tempfile.mkdtemp(prefix="i065-unit-"))
    source, kept = build_source(root / "source")
    plan, study = controls_plan(source.plan)
    cell = controls.Cell(plan, study, CELL, root / "controls", root / "source", lambda text: None)
    records = {}
    with captures_of(kept):
        for stage in controls.STAGES:
            records[stage] = controls.RUNNERS[stage](cell)
    controls.write_once(root / "controls" / "job.json", {"schema": controls.JOB_SCHEMA, "plan": plan, "created_utc": "unit",
                                                         "host": "unit", "commit": None})
    _BUILT["made"] = SimpleNamespace(root=root, source=source, cell=cell, job=root / "controls",
                                     source_job=root / "source", plan=plan, study=study, captures=kept, records=records)
    return _BUILT["made"]
