#!/usr/bin/env python3
"""A stand-in for the adapter and the receiver of implementation index I-14, for hosts without an OCUDU build and without a GPU.

Three things stand in for what a development host does not have.

  adapter     the fixture adapter of Sprint 2.1 is a function here: it writes the transmit grid
              of a grant from the grant itself, its pilots as the reference and one value on
              every data element. Everything around it is the code of the step: the grant of
              each block range, the request, the check of the grid against the grant and the
              store entry are made by ocudu_cuda_isac.episodes.allocation as on the hardware
  receiver    the staged harness is a model: for every granted opportunity of a plan it writes
              one record of the stage O3 at the offset of the block range of its grant, a static
              channel with a ripple where a target is, and noise, with the host block of the
              harness. A slot without a grant gets no record. Everything behind the records is
              the code of the step: the history stream, the conditioning input, the samples,
              scripts/train_context.py as a process, the export and the scoring
  kept jobs   the accepted jobs of I-06 and I-06.5 are two small directories: one cuSense-like
              CNN that scripts/train_cusense.py fits here on the windows of the pattern full,
              and one row of the statistic that the step cites

build_cell makes what the stages grants, replay and function of scripts/context_matrix.py leave
for the cell demo_20mhz, on its real grant and its real block ranges: 51 blocks, four receive
planes, DM-RS on two symbols. The stages fit, export and score of the tool then run as they
are.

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
from ocudu_cuda_isac.episodes import allocation  # noqa: E402
from ocudu_cuda_isac.episodes import context_matrix as evaluator  # noqa: E402
from ocudu_cuda_isac.episodes import grant as grants  # noqa: E402
from ocudu_cuda_isac.episodes import schedule as schedules  # noqa: E402
from ocudu_cuda_isac.evaluation import context_matrix as cm  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import stage_controls as sc  # noqa: E402
from ocudu_cuda_isac.sensing import causal, cusense, features, obs  # noqa: E402
from ocudu_cuda_isac.sensing import pilot_ls as o2_reference  # noqa: E402
import context_matrix as tool  # noqa: E402

CELL = "demo_20mhz"
BASE_GRANT = ROOT / "configs/grants/demo_51prb_4rx.json"
SCS_KHZ, PERIOD_SLOTS, FRAME_SLOTS = 30, 10, 20
SLOTS, PERIODS = (7, 8, 9), 8
SEED = 20261213
TAKE = {"training": 4, "validation": 3}
DATA = complex(0.5, -0.5)
AREA = {"x_m": [0.61, 7.39], "y_m": [1.47, 11.53]}
GRID = {"rows": 4, "cols": 3, "cell_m": [(AREA["y_m"][1] - AREA["y_m"][0]) / 4, (AREA["x_m"][1] - AREA["x_m"][0]) / 3],
        "origin_m": [AREA["x_m"][0], AREA["y_m"][0]], "area": AREA, "rule": "unit grid"}
REFERENCE_SEEDS = (SEED, SEED + 1)
PLAN_SHA256 = "d" * 64


# ---------------------------------------------------------------- records
def times_of(slot, symbols):
    return (features.symbol_time_tc(SCS_KHZ, slot, symbols[0]),
            features.symbol_time_tc(SCS_KHZ, slot, symbols[-1]) + features.estimator.useful_tc(SCS_KHZ))


def host_block(slot, sequence, read_ns=0):
    """The host block that the staged harness writes: the position of the opportunity and the ticket of its grid."""
    return obs.STAGED_HOST.pack(1, sequence, sequence, (slot // FRAME_SLOTS) % 1024, 1, slot % FRAME_SLOTS, 0, read_ns)


def o3_record(values, slot, sequence, first_subcarrier=0, valid=None, symbols=(2, 11), episode=1, opportunity=None,
              host=True, ready_ns=None, steps=7, epoch=1, antenna_map=None):
    """A record of the stage O3 from values [A, K, S]: the payload is [dmrs_symbol][prb][rx_port][12] as FP16.

    K is the count of subcarriers of the allocation, a whole number of blocks, and the record
    names where it starts. With host the record carries the host block of the staged harness.
    """
    values = np.asarray(values, dtype=np.complex128)
    planes, positions, count = values.shape
    blocks = positions // 12
    ordered = values.reshape(planes, blocks, 12, count).transpose(3, 1, 0, 2)
    payload = np.stack([ordered.real, ordered.imag], axis=-1).astype("<f2").tobytes()
    bits = np.ones(values.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    bits = bits.reshape(planes, blocks, 12, count).transpose(3, 1, 0, 2).reshape(-1)
    mask = np.packbits(bits, bitorder="little").tobytes()
    marks = 0
    for symbol in symbols:
        marks |= 1 << symbol
    first, last = times_of(slot, symbols)
    block = host_block(slot, sequence) if host else b""
    ready = 1_000_000 * sequence if ready_ns is None else ready_ns
    header = obs.new_header(
        epoch=epoch, sequence=sequence, episode=episode, opportunity=1000 + sequence if opportunity is None else opportunity,
        grant=7, absolute_slot=slot, cell=1, ue=0x4601, stage=3, source=1, layout=1, dtype=2, producer_steps=steps,
        scale=1.4125375747680664, rank=4, shape=[count, blocks, planes, 12],
        strides=[blocks * planes * 12, planes * 12, 12, 1], first_subcarrier=first_subcarrier, subcarrier_step=1,
        subcarrier_count=positions, dmrs_symbols=marks, rx_count=planes, layer_count=1,
        antenna_map=list(antenna_map or range(planes)), mask_bytes=len(mask), payload_bytes=len(payload),
        host_bytes=len(block), time_unit=1, digest_kind=0, evidence=2, port=0, t_first_sample=first, t_last_sample=last,
        t_ready_ns=ready, t_publish_ns=ready + 500, valid=int(bits.sum()))
    return obs.Record(header, block, mask, payload)


def channel(generator, present, planes, first, positions, symbols=2, ripple=0.25, noise=0.02, turn=1.0):
    """One slot of a static channel on some subcarriers of a carrier, with a ripple along the carrier where a target is."""
    along = np.arange(first, first + positions)[None, :, None]
    element = np.arange(planes)[:, None, None]
    values = (1.0 + 0.3j) * np.exp(0.2j * element) * np.ones((planes, positions, symbols), dtype=np.complex128)
    if present:
        values = values + ripple * np.exp(1j * (0.11 * turn * along + 0.7 * element + generator.uniform(0, 2 * np.pi)))
    return values + noise * (generator.standard_normal(values.shape) + 1j * generator.standard_normal(values.shape))


# ---------------------------------------------------------------- the adapter
def adapter(grant, request, native):
    """The transmit grid of a grant from the grant itself: its pilots as the reference and one value on its data."""
    width = grant.grid_subcarriers
    x = [0j] * (grant.antenna_ports * grants.SYMBOLS_PER_SLOT * width)
    for (symbol, k), value in zip(grant.pilot_index, grant.pilot_reference[0]):
        x[symbol * width + k] = complex(grants.bf16(value.real), grants.bf16(value.imag))
    for symbol, k in grant.data_index:
        x[symbol * width + k] = DATA
    return x, {"double": True, "reference": "a unit stand-in of the fixture adapter"}, {"pdu_matches": True,
                                                                                         "loopback": {"double": True}}


def store_of(grant, directory):
    """A store entry of one grant with the transmit grid of the stand-in adapter. Returns what an entry binds of it."""
    values, provenance, _ = adapter(grant, None, None)
    grants.export(grant, directory, {"x": {"values": values, "provenance": provenance}})
    store = grants.open_store(directory)
    return {"x_sha256": store.manifest["files"]["x.npy"]["sha256"], "store": str(directory),
            "record_sha256": schedules.record_sha256(grant.record())}


def base_grant():
    return grants.load(BASE_GRANT)


def schedule_of(base, periods=PERIODS):
    return schedules.build({"schema": schedules.SCHEMA, "schedule_id": "unit", "tdd": {"pattern": "DDDDDDSUUU",
                                                                                       "ul_slots": list(SLOTS)},
                            "start_sfn": 0, "periods": periods, "payload": "fixed"}, base)


# ---------------------------------------------------------------- the plan of a replay and its records
def table_of(pairs=None):
    """A split table of a unit set on the grant of the cell, with what a row of the matrix cites of its inputs."""
    pairs, rows = dict(pairs or TAKE), []
    for group, count in pairs.items():
        for pair in range(count):
            name = f"ep-{group}-{pair}"
            rows.append({"episode_id": name, "trajectory": f"walk-{group}-{pair % 2}", "group": group,
                         "directory": f"/unit/{name}", "periods": PERIODS, "opportunities": PERIODS * len(SLOTS),
                         "keys": {case: o2_reference.opaque_key(f"rz-{name}-{case}") for case in ("a", "b")},
                         "grid_gain": 1.5, "manifest_sha256": hashlib.sha256(name.encode()).hexdigest(),
                         "noise_seed": 1000 + len(rows), "snr_db": 30.0 if pair % 2 else 20.0,
                         "condition": {"index": pair % 2, "snr_db": 30.0 if pair % 2 else 20.0,
                                       "clutter": "none" if pair % 2 else "boxes"},
                         "grants": {"demo-51prb-4rx": hashlib.sha256(b"demo-51prb-4rx").hexdigest()}})
    return {"schema": "presence-split/v1", "set_id": "unit-set", "set_status": "proposed", "config_sha256": "c" * 64,
            "assignment_sha256": "a" * 64, "unit": "trajectory", "rule": "unit",
            "groups": {group: sorted({row["trajectory"] for row in rows if row["group"] == group}) for group in pairs},
            "labels": {"a": 0, "b": 1}, "counts": dict(pairs), "episodes": rows}


def channel_plan(rows, pattern, placed, base, periods=PERIODS):
    """The channel plan of some entries under a pattern, by its fields alone: sources and granted opportunities.

    It names what allocation.pattern_plan names for the same entries: the grant of the range of
    each granted opportunity in its slot, and no opportunity without a grant.
    """
    schedule = schedule_of(base, periods)
    given = allocation.given(pattern, len(schedule.opportunities))
    sources, opportunities = [], []
    for row in rows:
        for case in ("a", "b"):
            realization = f"rz-{row['episode_id']}-{case}"
            sources.append({"realization_id": realization, "h": {"path": f"{row['directory']}/{case}_h.npy"}})
            for item in schedule.opportunities:
                name = given[item.index]
                if name is None:
                    continue
                grant_id = item.grant.grant_id if name == cm.SET_RANGE else placed[(name, item.slot)]["grant_id"]
                opportunities.append({"opportunity_id": f"{realization}.{item.index:04d}", "realization_id": realization,
                                      "index": item.index, "grant_id": grant_id, "sfn": item.sfn, "slot": item.slot,
                                      "absolute_slot": item.absolute_slot, "range": name})
    return {"sources": sources, "opportunities": opportunities}


def records_of(generator, plan, ranges, planes, symbols, labels, fault=None):
    """One O3 record per granted opportunity of a channel plan, at the offset of the block range of its grant.

    labels maps a realization to whether a target is there. fault, "misplaced", writes the first
    record of a partial range one block too far.
    """
    made, start = [], {}
    for item in plan["opportunities"]:
        # Every realization begins a few periods after the one before it, as the entries of a run follow one another.
        origin = start.setdefault(item["realization_id"], PERIOD_SLOTS * (PERIODS + 2) * len(start))
        place = cm.placement(ranges[item["range"]])
        first = place["first_subcarrier"]
        if fault == "misplaced" and item["range"] != cm.SET_RANGE:
            first, fault = first + 12, None
        values = channel(generator, labels[item["realization_id"]], planes, place["first_subcarrier"], place["subcarriers"],
                         len(symbols))
        made.append(o3_record(values, origin + item["absolute_slot"], len(made), first_subcarrier=first, symbols=symbols,
                              episode=int(o2_reference.opaque_key(item["realization_id"]), 16),
                              opportunity=int(o2_reference.opaque_key(item["opportunity_id"]), 16)))
    return made


def labels_of(rows):
    return {f"rz-{row['episode_id']}-{case}": case == "b" for row in rows for case in ("a", "b")}


def radio_facts(part, name, rows, granted, plan_sha256="d" * 64):
    """What a stage adds to the part of a capture from its run: here a receiver that decoded every block."""
    times = {"count": max(granted - 1, 1), "mean_us": 900.0, "p50_us": 880.0, "p99_us": 1200.0, "max_us": 1300.0}
    part.update(name=name, episodes=[row["episode_id"] for row in rows], opportunities=granted,
                decodes={"decoded": 2 * granted, "planned": 2 * granted},
                paths={"cpu": {"host": granted}, "cuda": {"resident": granted}}, fallbacks=[],
                service_us={"cpu": dict(times), "cuda": dict(times)}, records_o2=granted,
                seconds={"replay": 0.5 + granted / 1000.0, "histories": 0.25}, plan_sha256=plan_sha256)
    return part


# ---------------------------------------------------------------- the job
def study_of():
    """The declared study with the budget of a unit test: a small encoder and a few epochs on the CPU."""
    study = json.loads((ROOT / tool.STUDY).read_text(encoding="ascii"))
    study["budget"]["model"].update(stem_channels=8, block_channels=[8, 8, 8], frame_features=8, hidden=8, dropout=0.0)
    study["budget"]["optimizer"].update(batch_size=32, learning_rate=0.01)
    study["budget"].update(device="cpu")
    study["probe"].update(entries=dict(TAKE), epochs=8, min_per_class=8)
    return study


def build_cell(root, seed=7, say=None):
    """The directory of the cell demo_20mhz of a quick job after its stages grants, replay and function.

    Returns the cell of the tool, ready for its stage fit, with the stand-ins of the two kept
    jobs beside it.
    """
    root = Path(root)
    study_path = root / "context.json"
    study_path.write_text(json.dumps(study_of(), indent=2) + "\n", encoding="ascii")
    plan, study, protocol = tool.resolve(study_path, probe=True)
    job = root / "job"
    cell = tool.Cell(plan, study, protocol, CELL, job, {}, say or (lambda text: None),
                     source=(root / "i06", {"sha256": PLAN_SHA256}), controls=root / "i065")
    started = time.monotonic()
    base = base_grant()
    schedule = schedule_of(base)
    slots = sorted({item.slot for item in schedule.opportunities})
    held = tool.realize_grants(cell, base, slots, adapter, {
        "reference_entry": "a unit stand-in of the reference pair of I-02", "reference_entry_dir": "/unit/reference",
        "bindings": {grant_id: {"x_sha256": "e" * 64, "store": "/unit/stores", "record_sha256": "f" * 64}
                     for grant_id in schedule.grants},
        "adapter": {"build": "none: a unit stand-in", "sources_sha256": None, "sha256": None}}, started)
    placed, ranges = allocation.by_place(held), study["ranges"][CELL]
    spec, symbols = cell.item["spec"], tuple(base.dmrs["symbols"])
    planes = len(base.rx_ports)
    table = table_of(plan["take"])
    tool.open_replay(cell, table)
    generator = np.random.Generator(np.random.PCG64(seed))
    parts = []
    for role in tool.ROLES:
        rows = [row for row in table["episodes"] if row["group"] == role]
        chunks = [rows[:plan["entries_per_run"]], rows[plan["entries_per_run"]:]]
        for index, some in enumerate(chunk for chunk in chunks if chunk):
            for chosen in cm.SEEN:
                pattern = cell.patterns[chosen]
                name = f"{role}-{index:02d}-{chosen}"
                found = channel_plan(some, pattern, placed, base)
                records = records_of(generator, found, ranges, planes, symbols, labels_of(some))
                part = evaluator.capture_histories(found, SimpleNamespace(records=records), spec, table, role, pattern,
                                                   CELL, job / CELL / "parts" / name, protocol)
                parts.append(radio_facts(part, name, some, len(found["opportunities"])))
    tool.close_replay(cell, table, parts, {"adapter": {"build": "none: a unit stand-in", "sources_sha256": None}},
                      started)
    # The held-out patterns on a stand-in of the reference pair of I-02: no model reads these records.
    fixture = [{"episode_id": "reference-pair", "directory": "/unit/reference"}]
    made = {}
    for chosen in cm.HELD_OUT:
        pattern = cell.patterns[chosen]
        found = channel_plan(fixture, pattern, placed, base)
        records = records_of(generator, found, ranges, planes, symbols, labels_of(fixture))
        part = evaluator.function_check(found, SimpleNamespace(records=records), spec, pattern, CELL)
        granted = len(found["opportunities"])
        part.update(name=f"{cm.FIXTURE_GROUP}-{chosen}", opportunities=granted,
                    decodes={"decoded": 2 * granted, "planned": 2 * granted},
                    paths={"cpu": {"host": granted}, "cuda": {"resident": granted}}, fallbacks=[], records_o2=granted,
                    seconds=0.5, plan_sha256="d" * 64)
        made[chosen] = part
    tool.close_function(cell, made, held, started)
    kept_jobs(cell, root)
    return cell


def kept_jobs(cell, root):
    """Stand-ins of the two kept jobs: the deployed entry of I-06, fitted here, and the row that the step cites of I-06.5."""
    import train_cusense

    spec = cell.item["spec"]
    where = Path(root) / "i06" / cell.name
    grid = cusense.grid_record(GRID)
    paths = {}
    for role in tool.ROLES:
        samples = causal.read_samples(cell.samples(role, cm.SET_RANGE))
        rows, means, counts = [], [], []
        for index, row in enumerate(samples.rows):
            mean, count = evaluator.reference_window(samples.tensors["values"][index], samples.tensors["valid"][index],
                                                     row["records"])
            place = [index % GRID["rows"], index % GRID["cols"]]
            rows.append({"schema": cusense.SAMPLE_SCHEMA, "window": row["window"].split("/", 1)[1],
                         "episode": row["episode"], "split": row["split"], "scene": row["scene"], "pair": row["pair"],
                         "label": row["label"], "cell": place if row["label"] else None,
                         "position_m": cusense.cell_centre(grid, place) if row["label"] else None,
                         "spec_sha256": row["spec_sha256"], "elements": row["elements"],
                         "producer_steps": row["producer_steps"], "shape": list(mean.shape), "index": index,
                         "mean_sha256": hashlib.sha256(mean.tobytes()).hexdigest(),
                         "count_sha256": hashlib.sha256(count.tobytes()).hexdigest()})
            means.append(mean)
            counts.append(count)
        paths[role] = where / "samples" / f"{role}.jsonl"
        cusense.write_samples(paths[role], rows, np.stack(means), np.stack(counts))
    fits = []
    for seed in REFERENCE_SEEDS:
        settings = cusense.demo_settings(f"ws-20-cnn-{cm.REFERENCE_ARM}-s{seed}")
        settings["model"].update(stem_channels=4, block_channels=[4, 8, 8], hidden=[8, 8], dropout=[0.0, 0.0])
        settings["optimizer"].update(epochs=3, batch_size=16, learning_rate=0.02)
        settings["loss"].update(sigma_cells=0.5)
        settings.update(seed=seed, device="cpu", min_per_class=1, threshold={"target_false_alarm": 0.05, "min_negatives": 4})
        directory = where / "fits" / cm.REFERENCE_CHAIN / cm.REFERENCE_ARM / f"seed-{seed}"
        freeze = train_cusense.train(paths["training"], paths["validation"], spec, GRID, settings, directory)
        fits.append({"id": settings["model_id"], "cell": cell.name, "chain": cm.REFERENCE_CHAIN, "arm": cm.REFERENCE_ARM,
                     "trained_on": cm.STAGE, "support": cm.SUPPORT, "seed": seed,
                     "directory": str(directory.relative_to(where)), "artifact_sha256": freeze["artifact"]["sha256"],
                     "threshold": freeze["threshold"], "budget_sha256": "b" * 64})
    negatives = fits[0]["threshold"]["negatives"]
    tool.write_once(where / tool.matrix.RECORDS["fit"], {
        "schema": tool.matrix.FITS_SCHEMA, "index": dm.INDEX, "cell": cell.name, "mode": "matrix",
        "operating_point": {"group": dm.THRESHOLD_GROUP, "target": 0.05, "negatives": negatives, "needed": 500,
                            "expected_alerts": 5, "ranked_at_target": False, "min_negatives": 4}, "fits": fits})
    half = cell.study["controls_of"]
    tool.write_once(Path(root) / "i065" / cell.name / "stage_controls.json", {
        "schema": sc.CONTROLS_SCHEMA, "rows": [{
            "id": f"20-control-{half['statistic']}-{half['arm']}", "chain": sc.CONTROL_CHAIN,
            "predictor": {"statistic": half["statistic"]}, "tested_on": cm.STAGE, "support": cm.SUPPORT,
            "summary": {"detected": {"least": 1, "median": 1, "most": 1, "seeds": 1}, "of": 24},
            "operating_point": {"group": dm.THRESHOLD_GROUP, "target": 0.05}}]})


# ---------------------------------------------------------------- small sample sets, for the unit tests of the model
SMALL = {"full": ((0, 48), (0, 1, 2)), "inner": ((12, 24), (0, 1, 2)), "full_skip2": ((0, 48), (0, 2)),
         "narrow": ((12, 12), (0, 1, 2))}


def small_spec(subcarriers=48, rx=2):
    """The window of the unit tests of the model: the uplink slots 7, 8 and 9 of a 5 ms period, two receive planes."""
    return cusense.demo_spec("o3_fp16", subcarriers=subcarriers, rx=rx)


def member_records(generator, present, pattern, episode, periods=2, sequence=0, planes=2):
    """The records of one member of a pair under a small pattern of SMALL: (first subcarrier, count) and its slots."""
    (first, positions), granted = SMALL[pattern]
    made = []
    for period in range(periods):
        for slot in granted:
            values = channel(generator, present, planes, first, positions, ripple=0.3, turn=4.0)
            made.append(o3_record(values, PERIOD_SLOTS * period + SLOTS[slot], sequence + len(made), first_subcarrier=first,
                                  episode=episode))
    return made


def sample_set(generator, role, pattern, pairs, spec, first_key=1, periods=2, held_out=False):
    """The context-sample/v1 rows and the tensors of some pairs under a small pattern: (rows, tensors)."""
    found = []
    for pair in range(pairs):
        for label in (0, 1):
            histories, _ = causal.run_records(member_records(generator, label, pattern, first_key + 2 * pair + label,
                                                             periods), spec)
            found += [(history, label, f"{role}-pair-{pair}", f"{role}-scene-{pair % 2}") for history in histories]
    tensors = {name: np.stack([np.asarray(getattr(history, name)).astype(kind) for history, _, _, _ in found])
               for name, kind in causal.TENSORS}
    rows = []
    for index, (history, label, pair, scene) in enumerate(found):
        line = history.line
        rows.append({"schema": causal.SAMPLE_SCHEMA, "window": f"{pattern}/{line['window']['id']}",
                     "episode": line["window"]["episode"], "split": role, "scene": scene, "pair": pair, "label": label,
                     "pattern": pattern, "held_out": held_out, "period": line["window"]["period"],
                     "records": line["records"], "slots": line["slots"], "accepted": line["accepted"],
                     "spec_sha256": line["spec_sha256"], "elements": line["elements"],
                     "producer_steps": line["producer_steps"], "shape": causal.history_shape(spec),
                     "context": history.context.shape[1], "index": index, "sha256": causal.row_sha256(tensors, index)})
    return rows, tensors


def small_settings(entry, seed=5, epochs=6):
    """A training configuration of a unit test: a small encoder and a few epochs on the CPU."""
    return {"schema": causal.SETTINGS_SCHEMA, "model_id": f"unit-{entry}", "conditioning": entry,
            "model": {"stem_channels": 8, "stem_kernel": 7, "block_channels": [8, 8, 8], "block_kernel": 3,
                      "frame_features": 8, "hidden": 8, "dropout": 0.0},
            "optimizer": {"entry": "adam", "learning_rate": 0.01, "batch_size": 16, "epochs": epochs, "weight_decay": 0.0},
            "seed": seed, "device": "cpu", "min_per_class": 4, "threshold": {"target_false_alarm": 0.05, "min_negatives": 4}}


def small_sets(root, spec, seed=11, patterns=("full", "inner", "full_skip2"), pairs=None):
    """Sample sets of the small patterns on the disk: {role: [path of each pattern]}."""
    generator = np.random.Generator(np.random.PCG64(seed))
    pairs, paths = dict(pairs or {"training": 8, "validation": 6}), {}
    for role, count in pairs.items():
        paths[role] = []
        for number, pattern in enumerate(patterns):
            rows, tensors = sample_set(generator, role, pattern, count, spec,
                                       first_key=1 + (1000 if role == "validation" else 0) + 100 * number)
            path = Path(root) / role / f"{pattern}.jsonl"
            causal.write_samples(path, [(rows, tensors)])
            paths[role].append(path)
    return paths


def records_of_channel(generator, plan, held, planes, symbols, fault=None):
    """One O3 record per opportunity of a channel plan that allocation.pattern_plan made, at the offset of its grant.

    held is the grants record of the cell: it says where the grant of each opportunity lies. The
    faults: "misplaced" writes the first record of a partial range one block too far, "missing"
    leaves the last record out, and "foreign" adds a record of an opportunity that the plan does
    not hold.
    """
    where = {item["grant_id"]: item for item in held["grants"] + held["set_grants"]}
    found = allocation.opportunities_of(plan)
    made = []
    for item in plan["opportunities"]:
        place = where[item["grant_id"]]
        first = place["first_subcarrier"]
        if fault == "misplaced" and place["range"] != cm.SET_RANGE:
            first, fault = first + 12, None
        episode = int(o2_reference.opaque_key(item["realization_id"]), 16)
        opportunity = int(o2_reference.opaque_key(item["opportunity_id"]), 16)
        present = found[(episode, opportunity)]["case"] == "b"
        values = channel(generator, present, planes, place["first_subcarrier"], place["subcarriers"], len(symbols))
        made.append(o3_record(values, FRAME_SLOTS * item["sfn"] + item["slot"], len(made), first_subcarrier=first,
                              symbols=symbols, episode=episode, opportunity=opportunity))
    if fault == "missing":
        made.pop()
    if fault == "foreign":
        made.append(o3_record(channel(generator, False, planes, 0, 12, len(symbols)), 2007, len(made), symbols=symbols,
                              episode=5, opportunity=6))
    return made
