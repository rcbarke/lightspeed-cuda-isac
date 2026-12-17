#!/usr/bin/env python3
"""Lower the tap and replay a stimulus through the pinned Aerial Framework (implementation index I-10).

Run in the Framework's container, by the Python of the environment that its build made, on the
copy of the pinned tree. It reads an aerial-stimulus/v1 directory and writes files; nothing of
this repository is imported, and no file of the Framework is edited.

    python replay.py describe
    python replay.py reference --stimulus DIR --output DIR
        every grid through the NumPy reference receiver of the pin, from the grid to the CRC: the
        decode that proves a vector, with no engine and no GPU
    python replay.py lower --stimulus DIR --engines DIR --filter NAME [--kind tap|receiver|module] [--level N]
        one engine for each uplink slot index that the stimulus holds, by the route of the pin.
        An engine that exists is kept. --kind receiver lowers the Framework's own pusch_inner_rx,
        unchanged: the engine of a timed row, at builder level 5. --kind module lowers that
        receiver with its soft bits in the layout that the inner-receiver module of the pin
        declares, read from the header of the tree that --tree names: the engine of a grant of
        the study on the C++ pipeline, at builder level 5
    python replay.py lower-vector --tree DIR --engines DIR [--level N]
        the same receiver lowered for the reference vector of the fixture of the pin: the engine of
        the first workload of the timed runner
    python replay.py replay --stimulus DIR --engines DIR --filter NAME --output DIR
        every grid through the engine of its slot: the three estimates as files, the decode of the
        soft bits by the NumPy outer receiver of the pin, and how far the engine lies from the
        same function without lowering

An engine names its cell and the hash of the static arguments it was lowered with. A stimulus of
another cell is refused with both names, and so is one whose slot index has no engine.
Nothing here is timed: a run of this tool supports no latency statement.

--filter takes the three filters of step I-10 and the entries of the trained filter of step I-18
(filter_entries.py). An entry is found by its name alone, below out/ of the copy of the pinned
tree. Its model is in the static arguments of its engines by hash, and its gain is applied to
the grid ahead of the engine and taken out of the estimates behind it, outside the engine.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tap  # noqa: E402

STIMULUS_SCHEMA = "aerial-stimulus/v1"
REPLAY_SCHEMA = "framework-replay/v1"
LINE_SCHEMA = "framework-replay-line/v1"
REFERENCE_SCHEMA = "framework-reference/v1"
KINDS = ("tap", "receiver", "module")
VECTOR_CELL = "vector"


class ReplayError(RuntimeError):
    """A stimulus cannot be replayed. The message says why."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha256_of(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_stimulus(directory):
    """The record of a stimulus, held to its own hash. The grids are read one by one, each against its hash."""
    directory = Path(directory)
    try:
        record = json.loads((directory / "stimulus.json").read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise ReplayError(f"{directory} holds no readable stimulus.json: {error}") from None
    if record.get("schema") != STIMULUS_SCHEMA \
            or record.get("sha256") != sha256_of({key: value for key, value in record.items() if key != "sha256"}):
        raise ReplayError(f"{directory / 'stimulus.json'} is no {STIMULUS_SCHEMA} record with the hash it names")
    return record


def read_grid(directory, record, item):
    """One grid as the engine reads it: float16 (n_rxant, n_sym, n_sc, 2). The file is held to its hash."""
    import numpy as np

    data = (Path(directory) / item["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ReplayError(f"{item['file']} does not have the hash its record names: the copy is not the export")
    return np.frombuffer(data, dtype=record["grid"]["dtype"]).reshape(tuple(record["grid"]["shape"])).copy()


def static_record(inner, method):
    """What an engine is lowered with, as a record: the static arguments of a grant and the channel filter.

    For the three filters of step I-10 it is the record of that step, key for key. For an entry of
    the trained filter it names the method of the pin and, as its configuration, the
    hyperparameters that the pin read and the two files of the model by hash: an engine that was
    lowered for one model has another hash than the record of another.
    """
    return {"inner": inner, "channel_filter_method": tap.filter_method(method),
            "channel_filter_config": tap.filter_record(method)}


def engine_name(kind, method, slot, level):
    return f"{kind}-{method}-s{slot:02d}-l{level}"


def slots_of(record):
    """slot index -> the grant of that slot. Two grants in one slot index are refused: an engine holds one."""
    found = {}
    for name, grant in sorted(record["grants"].items()):
        if grant["slot"] in found:
            raise ReplayError(f"the stimulus holds two grants in the slot index {grant['slot']}: an engine is lowered "
                              "for one")
        found[grant["slot"]] = (name, grant)
    return found


def clear_interrupted(directory):
    """Remove what a lowering that did not end left behind. Returns whether there was something.

    An engine is its record: a directory without engine.json holds no engine, only the files of an
    attempt that stopped, and the next lowering starts from nothing. A directory with its record is
    never touched here.
    """
    import shutil

    directory = Path(directory)
    if not directory.exists():
        return False
    if (directory / "engine.json").is_file():
        raise ReplayError(f"{directory} holds an engine: an engine is never overwritten")
    shutil.rmtree(directory)
    print(f"lower: what a lowering that did not end left in {directory.name} is removed")
    return True


def decode(llr, outer, qam_bits):
    """The soft bits of the inner receiver through the NumPy outer receiver of the pin: (CRC ok, payload bytes)."""
    import numpy as np
    from ran.phy.numpy.pusch.outer_receiver import OuterRxParams, pusch_outer_rx

    made = pusch_outer_rx(llr__time_allocfreq_layer_qambit=np.asarray(llr, dtype=np.float32),
                          outer_rx_params=OuterRxParams(**outer), qam_bits=qam_bits)
    bits = (np.asarray(made.tb_est).ravel() > 0).astype(np.uint8)
    return int(made.tb_err) == 0, np.packbits(bits).tobytes(), int(np.asarray(made.cb_err).sum())


def finite(values):
    """The values of an output as numbers, with None where one is not finite: a line is strict JSON."""
    import numpy as np
    return [float(value) if np.isfinite(value) else None for value in np.ravel(np.asarray(values, dtype=np.float64))]


def soft_bits(llr):
    """How many soft bits a receiver returned and how many of them are not finite, with their mean magnitude.

    A receiver that divided by zero returns soft bits that are not numbers. The outer receiver still
    answers for them, and its CRC is no proof then: the payload is, and this count says why it differs.
    """
    import numpy as np
    values = np.asarray(llr, dtype=np.float64)
    good = np.isfinite(values)
    return {"elements": int(values.size), "not_finite": int(values.size - good.sum()),
            "mean_magnitude": float(np.abs(values[good]).mean()) if good.any() else None}


def decode_record(ok, payload, block_errors, grant):
    digest = hashlib.sha256(payload).hexdigest()
    return {"crc_ok": bool(ok), "code_block_errors": block_errors, "payload_bytes": len(payload),
            "payload_sha256": digest, "payload_equal": digest == grant["tb_sha256"] and len(payload) == grant["tb_bytes"]}


# ---------------------------------------------------------------- commands
def command_describe(args):
    made = {"python": sys.version.split()[0], "gpu": tap.gpu(), "versions": tap.versions()}
    try:
        from ran.trt_plugins.manager.trt_plugin_manager import get_ran_trt_plugin_dso_path
        made["plugin"] = {"path": get_ran_trt_plugin_dso_path()}
        made["plugin"]["sha256"] = tap.file_sha256(made["plugin"]["path"])
    except Exception as error:  # noqa: BLE001 - the answer is whatever the pin says of its plugin library
        made["plugin"] = {"problem": f"{type(error).__name__}: {error}"}
    try:
        made["bindings"] = tap.bindings_report()
    except Exception as error:  # noqa: BLE001 - bindings that do not import are a line of the environment
        made["bindings"] = {"problem": f"{type(error).__name__}: {error}"}
    print(json.dumps(made, indent=2, sort_keys=True))
    return 0


def command_reference(args):
    """Every grid through ran.phy.numpy.pusch.pusch_rx: the reference receiver of the pin, in NumPy."""
    import importlib

    import numpy as np

    receiver = importlib.import_module("ran.phy.numpy.pusch.pusch_rx")
    record = read_stimulus(args.stimulus)
    output = Path(args.output)
    output.mkdir(parents=True)
    lines = []
    chosen = record["opportunities"][:args.limit] if args.limit else record["opportunities"]
    for item in chosen:
        grant = record["grants"][item["grant_id"]]
        inner, outer = grant["receiver"]["inner"], grant["receiver"]["outer"]
        half = read_grid(args.stimulus, record, item).astype(np.float32)
        grid = (half[..., 0] + 1j * half[..., 1]).astype(np.complex128)
        inputs = dict(outer)
        inputs.update(xtf=np.ascontiguousarray(grid.transpose(2, 1, 0)), slot_number=inner["slot_number"],
                      n_f=inner["n_f"], n_dmrs_id=inner["n_dmrs_id"], sym_idx_dmrs=np.array(inner["dmrs_sym_idxs"]),
                      sym_idx_data=np.array(inner["data_sym_idxs"]), start_prb=inner["start_prb"], n_prb=inner["n_prb"],
                      nl=len(inner["layer2ue"]), port_idx=np.array(inner["dmrs_port_nums"]),
                      vec_scid=np.array(inner["scids"]), energy=inner["energy"],
                      rww_regularizer_val=inner["rww_regularizer_val"], qam_bits=inner["qam_bits"],
                      layer2ue=np.array(inner["layer2ue"]), n_ue=inner["n_ue"], n_t=inner["n_t"])
        made = receiver.pusch_rx(inputs)
        bits = (np.asarray(made["Tb_est"]).ravel() > 0).astype(np.uint8)
        lines.append({"sequence": item["sequence"], "opportunity_key": item["opportunity_key"], "slot": item["slot"],
                      "grant_id": item["grant_id"],
                      "decode": decode_record(int(made["Tb_err"]) == 0, np.packbits(bits).tobytes(),
                                              int(np.asarray(made["cb_err"]).sum()), grant)})
    summary = {"schema": REFERENCE_SCHEMA, "stimulus_sha256": record["sha256"], "stimulus_id": record["stimulus_id"],
               "receiver": "ran.phy.numpy.pusch.pusch_rx", "opportunities": len(lines),
               "decoded": sum(line["decode"]["payload_equal"] for line in lines), "lines": lines}
    (output / "reference.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"reference: {summary['decoded']} of {summary['opportunities']} grids returned the original transport block")
    return 0


def command_lower(args):
    import numpy as np

    tap.configure_jax(args.jax_platform)
    record = read_stimulus(args.stimulus)
    engines = Path(args.engines) / record["cell"]
    engines.mkdir(parents=True, exist_ok=True)
    first = {}
    for item in record["opportunities"]:
        first.setdefault(item["slot"], item)
    wanted = sorted(first) if not args.slot else [slot for slot in args.slot if slot in first]
    if args.slot and len(wanted) != len(args.slot):
        raise ReplayError(f"the stimulus holds the slot indices {sorted(first)}, and not every one of {args.slot}")
    level = args.level if args.level is not None else (tap.DEBUG_LEVEL if args.kind == "tap" else tap.RELEASE_LEVEL)
    layout = None
    if args.kind == "module":
        if args.tree is None:
            raise ReplayError("--kind module reads the layout of the soft bits from the header of the pin: name its "
                              "tree with --tree")
        layout = tap.module_layout(args.tree)
    by_slot, made = slots_of(record), []
    for slot in wanted:
        name = engine_name(args.kind, args.filter, slot, level)
        directory = engines / name
        _, grant = by_slot[slot]
        static = static_record(grant["receiver"]["inner"], args.filter)
        if (directory / "engine.json").is_file():
            kept = json.loads((directory / "engine.json").read_text(encoding="ascii"))
            if kept.get("static_sha256") != sha256_of(static):
                raise ReplayError(f"{directory} holds an engine of other static arguments: an engine is never overwritten")
            print(f"lower: {name} exists and is kept")
            made.append(name)
            continue
        clear_interrupted(directory)
        function = {"tap": lambda: tap.pusch_tap, "receiver": tap.receiver_function,
                    "module": lambda: tap.module_receiver(layout)}[args.kind]()
        grid = read_grid(args.stimulus, record, first[slot])
        # An engine of an entry is lowered on the grid as its replay hands it over: under the gain of the entry.
        grid, _ = tap.filter_entries.scaled(grid, tap.filter_entries.gain_of(args.filter))
        _, reference, engine = tap.lower(function, name, (np.ascontiguousarray(grid),),
                                         tap.static_inputs(grant["receiver"]["inner"], args.filter), directory, level,
                                         args.compile_timeout)
        engine.update(kind=args.kind, cell=record["cell"], slot=slot, channel_filter=args.filter, static=static,
                      static_sha256=sha256_of(static), grant_record_sha256=grant["record_sha256"],
                      lowered_on={"stimulus_sha256": record["sha256"], "sequence": first[slot]["sequence"]},
                      output_names=list(tap.OUTPUTS if args.kind == "tap" else tap.RECEIVER_OUTPUTS))
        if tap.filter_entries.is_entry(args.filter):
            engine["entry"] = {"name": args.filter, "method": tap.filter_entries.METHOD,
                               "gain": tap.filter_entries.gain_of(args.filter)}
        if args.kind == "module":
            engine["soft_bit_layout"] = module_proof(reference[0], grant, layout)
            try:
                engine["bindings"] = tap.engine_bindings(directory / tap.ENGINE_FILE)
            except Exception as error:  # noqa: BLE001 - what the API of TensorRT raises here is the answer
                engine["bindings"] = None
                engine["bindings_problem"] = f"{type(error).__name__}: {error}"
                print(f"lower: the tensors of {name} were not read back: {engine['bindings_problem']}")
            refusal = engine["bindings"] and tap.module_refusal(engine["bindings"], grant["receiver"]["inner"]["n_prb"],
                                                                layout)
            if refusal:
                raise ReplayError(f"{name} was lowered and is not handed to the C++ pipeline: {refusal}")
        tap.write_engine(directory, engine)
        print(f"lower: {name} at builder level {level} in {engine['seconds']} s on {engine['gpu'].get('name')}")
        made.append(name)
    print(json.dumps({"engines": made, "directory": str(engines)}))
    return 0


def module_proof(llr, grant, layout):
    """What the function of a module engine returned on the grid it was lowered on, without lowering.

    The soft bits of the grant are taken out of the declared layout and decoded by the NumPy outer
    receiver of the pin: the transport block of the grant returns where the function that the
    engine lowers is the receiver with zeros behind it. The record of the engine holds this, so
    that a block that fails its CRC on the C++ pipeline is read against it: the function was right
    on that grid, or it was not.
    """
    inner = grant["receiver"]["inner"]
    shape = (len(inner["data_sym_idxs"]), 12 * inner["n_prb"], len(inner["layer2ue"]), inner["qam_bits"])
    kept, added = tap.module_soft_bits(llr, shape)
    ok, payload, block_errors = decode(kept, grant["receiver"]["outer"], inner["qam_bits"])
    return {"declared": {key: layout[key] for key in ("data_symbols", "layers", "qam_bits")},
            "constants": layout["constants"], "source": layout["source"],
            "of_grant": {"data_symbols": shape[0], "subcarriers": shape[1], "layers": shape[2], "qam_bits": shape[3]},
            "returned": list(llr.shape), "values_added_that_are_not_zero": added, "soft_bits": soft_bits(kept),
            "reference_decode": decode_record(ok, payload, block_errors, grant)}


def command_lower_vector(args):
    """The inner receiver of the pin, unchanged, lowered for the reference vector of its own fixture.

    The static arguments are read from the vector as ran/py/tests/phy/jax/pusch/test_pusch_inner_receiver.py
    reads them, by the loader of the pin. The fixture builds at level 0; a timed engine at level 5.
    """
    import numpy as np

    tap.configure_jax(args.jax_platform)
    sys.path.insert(0, str(Path(args.tree) / "ran" / "py"))
    import test_vectors as tvs

    tv = tvs.TvLoader.load(args.tv)
    dmrs, ls = tvs.build_dmrs_kwargs(tv), tvs.build_ls_kwargs(tv)
    n_t, symbols = int(tv["Nt"][0][0]), [int(value) for value in ls["sym_idx_dmrs"]]
    inner = {"slot_number": int(dmrs["slot_number"]), "n_dmrs_id": int(dmrs["n_dmrs_id"]), "rww_regularizer_val": 1e-8,
             "start_prb": int(ls["start_prb"]), "nl_offset": 0, "scids": [int(value) for value in ls["vec_scid"]],
             "apply_cov_shrinkage": True, "qam_bits": int(tv["qam"].item()), "dmrs_sym_idxs": symbols,
             "data_sym_idxs": [symbol for symbol in range(n_t) if symbol not in symbols],
             "dmrs_port_nums": [int(value) for value in ls["port_idx"]], "layer2ue": [0] * int(ls["nl"]),
             "n_prb": int(ls["n_prb"]), "n_ue": 1, "n_f": int(dmrs["n_f"]), "n_t": n_t, "energy": 2.0}
    xtf = np.array(ls["xtf"], dtype=np.complex64, order="F")
    parts = np.ascontiguousarray(np.stack([xtf.real, xtf.imag], axis=0), dtype=np.float16)
    grid = np.ascontiguousarray(np.einsum("abcd->dcba", parts, order="C"))
    level = tap.RELEASE_LEVEL if args.level is None else args.level
    name = f"receiver-{args.filter}-{Path(args.tv).stem.lower()}-l{level}"
    directory = Path(args.engines) / VECTOR_CELL / name
    static = static_record(inner, args.filter)
    if (directory / "engine.json").is_file():
        kept = json.loads((directory / "engine.json").read_text(encoding="ascii"))
        if kept.get("static_sha256") != sha256_of(static):
            raise ReplayError(f"{directory} holds an engine of other static arguments: an engine is never overwritten")
        print(f"lower-vector: {name} exists and is kept")
    else:
        clear_interrupted(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        _, _, engine = tap.lower(tap.receiver_function(), name, (grid,), tap.static_inputs(inner, args.filter),
                                 directory, level, args.compile_timeout)
        engine.update(kind="receiver", cell=VECTOR_CELL, slot=inner["slot_number"], channel_filter=args.filter,
                      static=static, static_sha256=sha256_of(static), grant_record_sha256=None,
                      lowered_on={"vector": args.tv}, output_names=list(tap.RECEIVER_OUTPUTS))
        tap.write_engine(directory, engine)
        print(f"lower-vector: {name} at builder level {level} in {engine['seconds']} s on {engine['gpu'].get('name')}")
    print(json.dumps({"engines": [name], "directory": str(directory.parent)}))
    return 0


def command_replay(args):
    import numpy as np

    tap.configure_jax(args.jax_platform)
    record = read_stimulus(args.stimulus)
    engines = Path(args.engines) / record["cell"]
    output = Path(args.output)
    if output.exists():
        raise ReplayError(f"{output} already exists. A replay is never overwritten.")
    by_slot, level = slots_of(record), args.level
    # --slot keeps the grids of some slot indices: the quick check of step I-18 proves a probe on one of them.
    wanted = set(args.slot or [])
    if wanted - set(by_slot):
        raise ReplayError(f"the stimulus holds the slot indices {sorted(by_slot)}, and not every one of {sorted(wanted)}")
    held = {}
    for slot, (_, grant) in sorted(by_slot.items()):
        if wanted and slot not in wanted:
            continue
        directory = engines / engine_name("tap", args.filter, slot, level)
        if not (directory / "engine.json").is_file():
            cells = sorted(path.name for path in Path(args.engines).iterdir() if path.is_dir()) \
                if Path(args.engines).is_dir() else []
            if cells and record["cell"] not in cells:
                raise ReplayError(f"the stimulus {record['stimulus_id']} is of the cell {record['cell']}, and the "
                                  f"engines of the cell {', '.join(cells)}")
            raise ReplayError(f"the stimulus {record['stimulus_id']} holds the slot index {slot}, which has no engine: "
                              f"{directory.name} is not lowered")
        executable, engine = tap.load_engine(directory)
        if engine.get("cell") != record["cell"]:
            raise ReplayError(f"the stimulus {record['stimulus_id']} is of the cell {record['cell']}, and the engine "
                              f"{directory.name} of the cell {engine.get('cell')}")
        if engine.get("static_sha256") != sha256_of(static_record(grant["receiver"]["inner"], args.filter)):
            raise ReplayError(f"the engine {directory.name} was lowered with other static arguments than the grant of "
                              f"the slot index {slot} gives")
        held[slot] = {"executable": executable, "engine": engine, "session": None, "name": directory.name,
                      "static": tap.static_inputs(grant["receiver"]["inner"], args.filter)}
    # The gain of an entry of the trained filter: one for the three filters of step I-10, whose replay is unchanged.
    gain = tap.filter_entries.gain_of(args.filter)
    cast = {"gain": gain, "grids": 0, "parts": 0, "inexact": 0}
    (output / "est").mkdir(parents=True)
    chosen = record["opportunities"][:args.limit] if args.limit else record["opportunities"]
    chosen = [item for item in chosen if not wanted or item["slot"] in wanted]
    executor, fallback, lines, compared, began = args.executor, None, [], set(), time.monotonic()
    with (output / "replay.jsonl").open("w", encoding="ascii") as stream:
        for item in chosen:
            grant, slot = record["grants"][item["grant_id"]], item["slot"]
            engine = held[slot]
            grid = read_grid(args.stimulus, record, item)
            if gain != 1.0:
                grid, made = tap.filter_entries.scaled(grid, gain)
                cast.update(grids=cast["grids"] + 1, parts=cast["parts"] + made["parts"],
                            inexact=cast["inexact"] + made["inexact"])
            outputs = None
            if executor == "session":
                try:
                    if engine["session"] is None:
                        engine["session"] = tap.Session(engine["executable"], engine["engine"]["outputs"])
                    outputs = engine["session"].run((grid,))
                except Exception as error:  # noqa: BLE001 - whatever the runtime raises, the executor of the pin answers
                    fallback = f"{type(error).__name__}: {error}"[:300]
                    executor = "pin"
            if outputs is None:
                outputs = tap.execute_pin(engine["executable"], (grid,), engine["engine"]["outputs"])
            # An engine is held against its reference on what it returned, under the gain. What is written and
            # decoded is at the level of the stimulus: the gain is taken out of the estimates here.
            raw = outputs
            outputs = tap.filter_entries.unscaled(raw, tap.OUTPUTS, gain)
            found = dict(zip(tap.OUTPUTS, outputs))
            ok, payload, block_errors = decode(found["llr"], grant["receiver"]["outer"], grant["receiver"]["inner"]["qam_bits"])
            files = {}
            for name in tap.ESTIMATES:
                data = np.ascontiguousarray(found[name], dtype="<f4").tobytes()
                path = f"est/{item['sequence']:06d}.{name}.f32"
                (output / path).write_bytes(data)
                files[name] = {"file": path, "sha256": hashlib.sha256(data).hexdigest(),
                               "shape": list(np.shape(found[name])), "dtype": "<f4"}
            line = {"schema": LINE_SCHEMA, "sequence": item["sequence"], "opportunity_key": item["opportunity_key"],
                    "episode_key": item["episode_key"], "grant_id": item["grant_id"], "sfn": item["sfn"], "slot": slot,
                    "engine": engine["name"], "executor": executor, "estimates": files,
                    "decode": decode_record(ok, payload, block_errors, grant),
                    "post_eq": {"noise_var_db": finite(found["post_eq_noise_var_db"]),
                                "sinr_db": finite(found["post_eq_sinr_db"])},
                    "llr": soft_bits(found["llr"]),
                    "reference": None}
            first_of_slot = slot not in compared
            if args.reference == "every" or (args.reference == "first" and first_of_slot):
                compared.add(slot)
                reference = [np.asarray(value) for value in tap.pusch_tap(np.asarray(grid), *engine["static"])]
                ref_ok, ref_payload, ref_errors = decode(reference[0], grant["receiver"]["outer"],
                                                         grant["receiver"]["inner"]["qam_bits"])
                line["reference"] = {"agreement": tap.agreement(raw, reference),
                                     "decode": decode_record(ref_ok, ref_payload, ref_errors, grant)}
            stream.write(json.dumps(line, sort_keys=True) + "\n")
            lines.append(line)
    summary = {
        "schema": REPLAY_SCHEMA, "label": record["label"], "stimulus_id": record["stimulus_id"],
        "stimulus_sha256": record["sha256"], "cell": record["cell"], "channel_filter": args.filter,
        "channel_filter_config": tap.filter_record(args.filter), "executor": executor, "executor_fallback": fallback,
        "engines": {str(slot): {"name": item["name"], "files": item["engine"]["files"],
                                "builder_level": item["engine"]["builder_level"],
                                "static_sha256": item["engine"]["static_sha256"], "gpu": item["engine"]["gpu"]}
                    for slot, item in sorted(held.items())},
        "gpu": tap.gpu(), "versions": tap.versions(), "opportunities": len(lines),
        "decoded": sum(line["decode"]["payload_equal"] for line in lines),
        "crc_ok": sum(line["decode"]["crc_ok"] for line in lines),
        "references": sum(line["reference"] is not None for line in lines),
        "lines_sha256": tap.file_sha256(output / "replay.jsonl"), "seconds": round(time.monotonic() - began, 1),
        "timing": "nothing of this run is a latency: the replay is untimed"}
    if tap.filter_entries.is_entry(args.filter):
        entry = tap.filter_entries.load(args.filter)
        summary["entry"] = {"name": args.filter, "method": tap.filter_entries.METHOD, "model": entry["files"],
                            "gain": cast, "record_sha256": tap.file_sha256(entry["directory"] / tap.filter_entries.ENTRY_FILE),
                            "states": "the grid of every opportunity was multiplied by the gain of the entry ahead of the "
                                      "engine, in single precision and cast to half precision once, and the three "
                                      "estimates were divided by it behind the engine. An engine is held against its "
                                      "reference under the gain"}
    (output / "replay.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"replay: {summary['opportunities']} grids of {record['stimulus_id']} through {args.filter}, "
          f"{summary['decoded']} returned the original transport block, executor {executor}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="The tap of workshop step I-10, in the Framework's container.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("describe", help="the GPU, the versions and the plugin library of this environment")
    reference = commands.add_parser("reference", help="every grid through the NumPy reference receiver of the pin")
    lower = commands.add_parser("lower", help="one engine for each uplink slot index of a stimulus")
    replay = commands.add_parser("replay", help="every grid of a stimulus through the engine of its slot")
    vector = commands.add_parser("lower-vector", help="the inner receiver of the pin lowered for its reference vector")
    vector.add_argument("--tree", required=True, type=Path, help="the copy of the pinned tree")
    vector.add_argument("--tv", default="TVnr_7204_cuPhyMax.h5", help="the vector of the fixture of the pin")
    vector.add_argument("--engines", required=True, type=Path)
    vector.add_argument("--filter", default="free_energy_filter", choices=tap.FILTERS)  # the vector of the pin: I-10
    vector.add_argument("--jax-platform", default="cuda")
    vector.add_argument("--level", type=int, default=None)
    vector.add_argument("--compile-timeout", type=int, default=1800)
    for command in (reference, lower, replay):
        command.add_argument("--stimulus", required=True, type=Path)
    for command in (reference, replay):
        command.add_argument("--output", required=True, type=Path, help="a new directory")
        command.add_argument("--limit", type=int, default=0, help="the first N grids, for a quick check")
    for command in (lower, replay):
        command.add_argument("--engines", required=True, type=Path)
        command.add_argument("--filter", required=True, choices=tap.filter_names())
        command.add_argument("--jax-platform", default="cuda")
    lower.add_argument("--kind", default="tap", choices=KINDS)
    lower.add_argument("--tree", type=Path, default=None, help="the copy of the pinned tree, for --kind module")
    lower.add_argument("--level", type=int, default=None, help="TensorRT builder level: 0 for the tap, 5 for a timed engine")
    lower.add_argument("--slot", type=int, action="append", help="lower this slot index alone (repeatable)")
    lower.add_argument("--compile-timeout", type=int, default=1800)
    replay.add_argument("--level", type=int, default=tap.DEBUG_LEVEL)
    replay.add_argument("--reference", default="first", choices=("first", "every", "none"),
                        help="where the same function is run without lowering and compared")
    replay.add_argument("--executor", default="session", choices=("session", "pin"))
    replay.add_argument("--slot", type=int, action="append", help="replay the grids of this slot index alone (repeatable)")
    args = parser.parse_args(argv)
    try:
        return {"describe": command_describe, "reference": command_reference, "lower": command_lower,
                "lower-vector": command_lower_vector, "replay": command_replay}[args.command](args)
    except (ReplayError, tap.TapError, tap.filter_entries.EntryError) as error:
        print(f"replay: {error}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 - the traceback of the pin is the evidence of a run that failed
        traceback.print_exc()
        return 3


if __name__ == "__main__":
    sys.exit(main())
