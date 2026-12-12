#!/usr/bin/env python3
"""The timed runner on both workloads of the Framework's PUSCH pipeline (step I-10, followed up with I-11).

The run of the timed runner of step I-10 on the Spark, i10-timed-spark-ecf8-20261212T025252Z, left
two things that a row of the study cannot stand on:

  the grant of the study   20 of 20 calls of workload (b) ended with a failed CRC. The cause is read at the
                           pin and at the cuPHY that it builds (aerial-cuda-accelerated-ran 25.3.0). The
                           inner-receiver module of the pin declares the soft bits of its engine from
                           constants of its runtime, 13 data symbols of 8 bits, and hands that layout to
                           the derate matcher of cuPHY, whose kernel reads 8 soft bits for every resource
                           element whatever the modulation (QAM_STRIDE of cuphy.h, rate_matching.cu). The
                           receiver of the pin returns the shape of its grant, 12 data symbols of 4 bits
                           for the grant of the study, and the runtime compares neither shape. The engine
                           of the grant is therefore lowered here as the kind module: the receiver of the
                           pin, unchanged, with its soft bits filled up with zeros to the declared layout
                           inside the engine (adapters/aerial_framework/tap.py, module_receiver). No file
                           of the pin is edited and the runner is not rebuilt
  the count late           the runner counts every call that starts after its release, by any time, and a
                           call that waits for its release starts some tens of nanoseconds after it: 20 of
                           20. A row reads the lateness of each call against the threshold that this
                           configuration declares, and states the count of the runner as what it is

This driver is the accepted driver of step I-10, tests/integration/framework_pusch.py, loaded as it is,
with its timed case replaced by the one of this file. The cases environment and unity, the lock of the
host, the grade and the manifest are those of the accepted driver, in its mode timed. The timed case:

  (a) the reference vector of the pin in both execution modes, as accepted, read with the threshold
  (b) the grant of the study: one engine of the kind module for a slot index, and the decode of the unity
      vector with the noise floor through the C++ pipeline on that slot index, before the engines of the
      other slot indices are lowered; then the offered schedule over all six slot indices, one pipeline
      object for each, in both execution modes. A call whose CRC fails, or a payload that is not the
      transport block of the grant, fails the case

It writes framework_timed.json, record framework-timed-run/v1: the rows of both workloads with their
engines by hash, their calls and the threshold. Every row carries call_timed beside tv_direct. Twenty
releases are the schedule of a gate, and no figure of it is a row of the study: the cells of I-13 and the
rehearsal of I-15 run the cells. It accepts nothing of a step.

    python tests/integration/framework_timed.py --config configs/integration/framework_timed.json \\
        --output-dir results/runs/<run>/framework_pusch --host-free
    python tests/integration/framework_timed.py --config configs/integration/framework_timed.json --plan

ASCII only.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ocudu_cuda_isac.evaluation import framework_pusch as records  # noqa: E402

ACCEPTED = "tests/integration/framework_pusch.py"
CONFIG_SCHEMA = "integration-config/framework_timed/v1"
CONFIG_FIELDS = ("schema", "accepted_driver", "accepted_config", "late_ns", "grant")
GRANT_FIELDS = ("kind", "modes", "proof_mode")
RECORD_SCHEMA = "framework-timed-run/v1"
RECORD_FILE = "framework_timed.json"
SETTINGS = {}


class ConfigError(ValueError):
    """The configuration of this driver is refused."""


def load_accepted(path=ACCEPTED):
    """The accepted driver of step I-10, as it is."""
    spec = importlib.util.spec_from_file_location("framework_pusch_accepted", ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(path):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"{path} is no readable configuration: {error}") from None
    if not isinstance(config, dict) or set(config) != set(CONFIG_FIELDS) or config["schema"] != CONFIG_SCHEMA:
        raise ConfigError(f"the configuration is a {CONFIG_SCHEMA} object with exactly " + ", ".join(CONFIG_FIELDS))
    if config["accepted_driver"] != ACCEPTED:
        raise ConfigError(f"the accepted driver of the timed runner is {ACCEPTED}")
    if type(config["late_ns"]) is not int or config["late_ns"] < 0:
        raise ConfigError("late_ns is the count of nanoseconds behind its release beyond which a call is late")
    grant = config["grant"]
    if not isinstance(grant, dict) or set(grant) != set(GRANT_FIELDS) or grant["kind"] not in ("module", "receiver") \
            or not isinstance(grant["modes"], list) or not grant["modes"] \
            or any(mode not in records.MODES for mode in grant["modes"]) or grant["proof_mode"] not in records.MODES:
        raise ConfigError("grant requires exactly " + ", ".join(GRANT_FIELDS) + ": the kind of its engine, module or "
                          "receiver, and execution modes of " + " and ".join(records.MODES))
    return config


def late_said(calls):
    """The lateness of the calls of a run in words: against the declared threshold, with the count of the runner."""
    text = (f"{calls['late_beyond_threshold']} of {calls['calls']} calls started more than "
            f"{calls['late_threshold_ns'] / 1000:g} us behind their release, the largest lateness "
            f"{calls['largest_lateness_ns']} ns")
    if calls["late_beyond_threshold"]:
        text += f", the first of them the call {calls['first_late_call']}"
    return text + f" ({calls['late']} started after their release by any time, the count of the runner)"


def service_said(calls):
    service = calls["service_ns"]
    if service["p50"] is None:
        return "no sample"
    return (f"service time {service['min'] / 1000:g} to {service['max'] / 1000:g} us, {service['p50'] / 1000:g} us in the "
            f"median, over {calls['samples']} samples")


def timed_row(tool, where, schedule, workload, mode, labels, engines, extra):
    """One row of the runner from what a run left in where: its calls against the threshold, and its summary."""
    calls = records.read_calls(where / "calls.jsonl", len(schedule), late_ns=SETTINGS["late_ns"])
    said = tool.read_json(where / "timed.json")
    row = dict({"workload": workload, "mode": mode, "labels": labels, "fronthaul": {"layout": "tv_direct"},
                "engines": engines, "calls": calls, "summary": said,
                "directory": tool.shown(where)}, **extra)
    decoded = calls["crc_failed"] == 0 and bool(said["first_payload_equal"]) and bool(said["last_payload_equal"])
    return row, records.timed_row_refusal(row), decoded


def row_said(row, refusal, schedule, what):
    calls, said = row["calls"], row["summary"]
    equal = said["first_payload_equal"] and said["last_payload_equal"]
    return (f"{calls['calls']} calls in the order of {len(schedule)} releases, {calls['samples']} samples, "
            f"{calls['crc_failed']} with a failed CRC; the payload of the first and of the last call "
            f"{'equal' if equal else 'DIFFER from'} the bytes of {what}; {service_said(calls)}; {late_said(calls)}; "
            + "engine " + ", ".join(f"{engine['name']} at builder level {engine['builder_level']}"
                                    for engine in row["engines"][:2])
            + (f" and {len(row['engines']) - 2} more" if len(row["engines"]) > 2 else "")
            + (f"; refused as a timed row: {refusal}" if refusal else ""))


def lower_grant_engine(base, setup, slot):
    """The engine of the grant of the study for one slot index, of the kind of the configuration. An engine is kept."""
    tool, study, plan, out = base.tool, setup["study"], setup["plan"], setup["out"]
    settings, kind = study["framework"], SETTINGS["grant"]["kind"]
    arguments = ["--stimulus", setup["unity_dir"], "--engines", plan["engines"], "--filter", study["default_filter"],
                 "--kind", kind, "--level", study["levels"]["timed"], "--slot", slot, "--compile-timeout",
                 settings["timeouts_s"]["lower"]]
    if kind == "module":
        arguments += ["--tree", settings["mount"]]
    tool.replay_tool(plan, "lower", arguments, out / "logs" / f"lower-{kind}-s{slot:02d}.log",
                     4 * settings["timeouts_s"]["lower"], [setup["unity_dir"], plan["engines"]])
    found = [engine for engine in tool.engines_of(plan, study["cell"]) if engine["slot"] == slot
             and engine["kind"] == kind and engine["builder_level"] == study["levels"]["timed"]
             and engine["channel_filter"] == study["default_filter"]]
    if not found:
        raise tool.JobError(f"no engine of the kind {kind} for the slot index {slot} at builder level "
                            f"{study['levels']['timed']} is on this host after its lowering")
    return found[-1]


def layout_said(engine):
    """What the record of a module engine holds of its layout, in words."""
    layout = engine.get("soft_bit_layout")
    if not layout:
        return "the engine is the receiver of the pin, unchanged, and names no layout"
    grant, declared, decode = layout["of_grant"], layout["declared"], layout["reference_decode"]
    text = (f"the receiver returns {grant['data_symbols']} data symbols of {grant['qam_bits']} bits for this grant, and "
            f"the engine returns {layout['returned']}, the {declared['data_symbols']} of {declared['qam_bits']} that "
            f"{layout['source']} of the pin declares; {layout['values_added_that_are_not_zero']} values that were added "
            "are other than zero; without lowering, the soft bits of the grant inside that layout "
            + ("decode to its transport block" if decode["payload_equal"] else "DO NOT decode to its transport block")
            + " by the outer receiver of the pin")
    if engine.get("bindings"):
        text += "; tensors of the engine: " + ", ".join(f"{item['name']} {item['shape']}" for item in engine["bindings"])
    elif engine.get("bindings_problem"):
        text += f"; the tensors of the engine were not read back ({engine['bindings_problem'][:160]})"
    return text


def run_grant(base, setup, grader, schedule, made):
    """Workload (b): the grant of the study through the C++ pipeline, first on one slot index, then on all."""
    from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli

    name, tool, study, plan, out = "timed", base.tool, setup["study"], setup["plan"], setup["out"]
    timed, unity_dir, settings = study["timed"], setup["unity_dir"], SETTINGS["grant"]
    unity = stimuli.open_stimulus(unity_dir)
    by_slot = {}
    for item in unity.record["opportunities"]:
        by_slot.setdefault(item["slot"], item)
    grants = {slot: unity.record["grants"][item["grant_id"]] for slot, item in by_slot.items()}
    slots = sorted(by_slot)
    first = slots[0]
    # One transport block and one set of outer parameters for every slot index: the runner is handed one of each,
    # so a schedule over all slot indices is one run. Otherwise every slot index is a run of its own.
    shared = len({(item["tb_sha256"], json.dumps(item["receiver"]["runtime"], sort_keys=True))
                  for item in grants.values()}) == 1
    made["grant"] = {"kind": settings["kind"], "stimulus": {"id": unity.record["stimulus_id"],
                                                             "sha256": unity.record["sha256"]},
                     "open": stimuli.runtime_open(grants[first]["receiver"]), "slots": slots, "proof": None,
                     "one_transport_block": shared, "passed": False}

    def files(where, held, engines):
        """The four files of the workload grant: the grant of the first slot that is held gives the parameters."""
        grant = grants[held[0]]
        where.mkdir(parents=True)
        parameters = dict(grant["receiver"]["runtime"], n_prb=grant["receiver"]["inner"]["n_prb"])
        (where / "parameters.txt").write_text("".join(f"{key} {value}\n" for key, value in sorted(parameters.items())))
        (where / "engines.txt").write_text("".join(
            f"{slot} {ROOT / engines[slot]['directory'] / engines[slot]['tensorrt_engine']}\n" for slot in held))
        (where / "grids.txt").write_text("".join(f"{index} {unity_dir / by_slot[slot]['file']}\n"
                                                 for index, slot in enumerate(held)))
        return {"parameters": where / "parameters.txt", "engines": where / "engines.txt", "grids": where / "grids.txt",
                "payload": unity_dir / grant["tb_file"], "stimulus": unity_dir}

    def launch(label, mode, releases, held, engines):
        where = out / "timed" / label
        status, last = tool.timed(plan, "grant", mode, releases, where, out / "logs" / f"timed-{label}.log",
                                  grant=files(where, held, engines))
        if status != 0:
            return None, f"the runner ended with status {status}: {last}"
        return timed_row(tool, where, releases, "grant", mode, timed["labels"], [engines[slot] for slot in held],
                         {"grant": by_slot[held[0]]["grant_id"], "slots": list(held),
                          "grant_record_sha256": grants[held[0]]["record_sha256"]}), None

    # ---- One slot index first: an engine at builder level 5 is long to lower, and the decode shows the layout.
    engines = {first: lower_grant_engine(base, setup, first)}
    grader.note(name, f"workload (b), the engine {engines[first]['name']}: {layout_said(engines[first])}")
    proof = [dict(release, slot=first, grid=0) for release in schedule]
    found, problem = launch(f"grant-proof-s{first:02d}", settings["proof_mode"], proof, [first], engines)
    if found is None:
        made["grant"]["proof"] = {"slot": first, "problem": problem}
        return grader.check(name, f"grant slot {first}", False, f"workload (b) on the slot index {first}: {problem}")
    row, refusal, decoded = found
    made["grant"]["proof"] = {"slot": first, "decoded": decoded, "row": row}
    if not grader.check(name, f"grant slot {first}", decoded and refusal is None,
                        f"workload (b), the grant of the study through the C++ pipeline on the slot index {first} in "
                        f"the mode {settings['proof_mode']}: " + row_said(row, refusal, proof, "the transport block of "
                                                                                              "the grant")
                        + ("" if decoded else ". The engines of the other slot indices are not lowered. Read the "
                           "decode without lowering in the note above: where it holds, the function of the engine is "
                           "the receiver and the fault lies behind it, in what the runner hands the outer receiver")):
        return False
    # ---- Then every slot index of the schedule, each with the engine of its slot, in each execution mode.
    for slot in slots[1:]:
        engines[slot] = lower_grant_engine(base, setup, slot)
    order = {slot: index for index, slot in enumerate(slots)}
    if shared:
        runs = [(f"grant-{mode}", mode, [dict(release, grid=order[release["slot"]]) for release in schedule], slots,
                 f"on the slot indices {slots}, one pipeline object for each with the engine of its slot")
                for mode in settings["modes"]]
    else:
        grader.note(name, "workload (b): the slot indices of the unity vector do not hold one transport block, and the "
                          "runner is handed one: every slot index is a run of its own in each mode")
        runs = [(f"grant-{mode}-s{slot:02d}", mode, [dict(release, slot=slot, grid=0) for release in schedule], [slot],
                 f"on the slot index {slot}") for mode in settings["modes"] for slot in slots]
    passed, failed = True, []
    for label, mode, releases, held, where in runs:
        found, problem = launch(label, mode, releases, held, engines)
        if found is None:
            failed.append(f"{label}: {problem}")
            continue
        row, refusal, decoded = found
        made["rows"].append(row)
        if not (decoded and refusal is None):
            failed.append(f"{label}: " + row_said(row, refusal, releases, "the transport block of the grant"))
    for mode in settings["modes"]:
        mine = [row for row in made["rows"] if row["workload"] == "grant" and row["mode"] == mode]
        bad = [item for item in failed if item.startswith(f"grant-{mode}")]
        said = "; ".join(f"slots {row['slots']}: " + row_said(row, None, [None] * row["calls"]["calls"],
                                                             "the transport block of the grant") for row in mine[:2])
        passed = grader.check(name, f"grant {mode}", bool(mine) and not bad,
                              f"workload (b) in the mode {mode}, {len(mine)} run(s), {runs[0][4] if shared else 'one for each slot index'}: "
                              + (said + (f" and {len(mine) - 2} more run(s) alike" if len(mine) > 2 else "") if not bad
                                 else f"{len(bad)} run(s) did not hold, first: {bad[0]}")) and passed
    made["grant"]["passed"] = passed
    return passed


def make_run_timed(base):
    """The timed case of this driver, for the accepted driver that is given."""
    tool = base.tool

    def run_timed(setup, grader):
        name, study, plan, out = "timed", setup["study"], setup["plan"], setup["out"]
        timed = study["timed"]
        made = {"built": False, "rows": [], "grant": None, "late_threshold_ns": SETTINGS["late_ns"],
                "beside_sensor": timed["beside_sensor"]["states"]}
        setup["timed"] = made
        part = setup["build"]["parts"].get("build-timed")
        runner = setup["build"]["parts"].get("build-runner")
        if not part or part.get("status") != 0 or not runner or runner.get("status") != 0:
            lacking = part if not part or part.get("status") != 0 else runner
            made["problem"] = " / ".join((lacking or {}).get("excerpt") or [])[:600] or (lacking or {}).get("last") \
                or "not built: make framework-env"
            return grader.check(name, "runner", False,
                                f"the PUSCH pipeline of the pin and the runner of step I-10 are not both built on this "
                                f"host: {made['problem']} ({(lacking or {}).get('log')}). Run make framework-env")
        made["built"] = True
        own = tool.own_tests(plan, timed=True, say=lambda text: None, untimed=False)[
            plan["study"]["framework"]["own_tests"]["timed"]]
        made["own_tests"] = own
        if not grader.check(name, "tests of the pin", own["status"] == 0,
                            f"{plan['study']['framework']['own_tests']['timed']} of the pin: "
                            f"{own.get('states', 'status ' + str(own['status']))[:600]} ({own['log']})"):
            return False
        # ---- (a) The reference vector of the pin, as accepted.
        tool.lower_vector(plan, out / "logs" / "lower-vector.log")
        engines = [engine for engine in tool.engines_of(plan, "vector")
                   if engine["builder_level"] == study["levels"]["timed"]]
        if not engines:
            return grader.check(name, "engine", False, "no engine of the reference vector at builder level 5 was lowered")
        engine = engines[-1]
        schedule = records.offered(study["slots"], timed["tdd"]["frame_slots"], timed["tdd"]["slot_ns"], timed["releases"])
        for mode in timed["modes"]:
            where = out / "timed" / f"vector-{mode}"
            status, last = tool.timed(plan, "vector", mode, schedule, where, out / "logs" / f"timed-vector-{mode}.log",
                                      engine=str(ROOT / engine["directory"] / engine["tensorrt_engine"]))
            if status != 0:
                grader.check(name, f"vector {mode}", False, f"the runner ended with status {status}: {last}")
                continue
            row, refusal, decoded = timed_row(tool, where, schedule, "vector", mode, timed["labels"], [engine],
                                              {"vector": timed["vector"]})
            made["rows"].append(row)
            grader.check(name, f"vector {mode}", decoded and refusal is None,
                         "workload (a), the reference vector of the pin: " + row_said(row, refusal, schedule, "the vector"))
        grader.note(name, f"beside the sensor under MPS: not run by this gate. {timed['beside_sensor']['states']}")
        # ---- (b) The grant of the study.
        try:
            run_grant(base, setup, grader, schedule, made)
        except Exception as error:  # noqa: BLE001 - whatever stops (b) fails its check, and the record is still written
            (out / "driver-error-grant.txt").write_text(traceback.format_exc())
            made["grant"] = dict(made["grant"] or {}, passed=False, problem=f"{type(error).__name__}: {error}")
            grader.check(name, "grant", False, f"workload (b) did not run to its end: {type(error).__name__}: "
                                               f"{tool.printable(error, 900)} (driver-error-grant.txt)")
        tool.write_json(out / RECORD_FILE, {
            "schema": RECORD_SCHEMA, "run_id": out.parent.name, "accepts": "nothing of a step",
            "labels": timed["labels"], "late_threshold_ns": SETTINGS["late_ns"],
            "late_rule": "a call is late where its start lies more than the threshold behind its release; the count "
                         "late of the runner counts every start behind a release and is in no row",
            "schedule": {"releases": len(schedule), "slots": study["slots"], "tdd": timed["tdd"],
                         "what": "the smallest schedule of a gate: no figure of it is a row of the study"},
            "boundary": "execute and the synchronization of its stream, from the grid on the device to the CRC and "
                        "the payload on the device, after configure_io and the warm-up calls",
            "rows": made["rows"], "grant": made["grant"], "beside_sensor": made["beside_sensor"],
            "config": SETTINGS})
        return not grader.failed(name)

    return run_timed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="a new directory for the evidence of the run")
    parser.add_argument("--plan", action="store_true", help="resolve the configuration and the inputs, launch nothing")
    parser.add_argument("--stimuli", type=Path, help="where the stimuli are kept (default: that of the study)")
    parser.add_argument("--host-free", action="store_true",
                        help="outside a gate: take the host by rule G5 here instead of expecting it held")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        base = load_accepted(config["accepted_driver"])
        accepted = base.load_config(ROOT / config["accepted_config"])
        if accepted["mode"] != "timed" or not accepted["timed"]:
            raise ConfigError(f"{config['accepted_config']} is the configuration of the accepted driver in its mode timed")
    except (ConfigError, ValueError, OSError) as error:
        parser.exit(2, f"framework_timed: {error}\n")
    SETTINGS.clear()
    SETTINGS.update(late_ns=config["late_ns"], grant=config["grant"])
    base.run_timed = make_run_timed(base)
    words = ["--config", str(ROOT / config["accepted_config"])]
    if args.plan:
        status = base.main(words + ["--plan"])
        if status == 0:
            print(f"framework_timed: the timed case is the one of {Path(__file__).name}: workload (a) as accepted, "
                  f"workload (b) with engines of the kind {config['grant']['kind']} in the modes "
                  f"{', '.join(config['grant']['modes'])}, and a call late beyond {config['late_ns']} ns")
        return status
    if args.output_dir is None:
        parser.exit(2, "framework_timed: name a new directory with --output-dir, or ask for --plan\n")
    words += ["--output-dir", str(args.output_dir)]
    if args.stimuli:
        words += ["--stimuli", str(args.stimuli)]
    if args.host_free:
        words.append("--host-free")
    return base.main(words)


if __name__ == "__main__":
    sys.exit(main())
