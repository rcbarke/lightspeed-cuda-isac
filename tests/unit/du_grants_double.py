#!/usr/bin/env python3
"""Doubles of the native tools of Sprint 5.1 (selector du_grants), for hosts without an OCUDU build.

    du_grants_double.py fixture --grant FILE --tb FILE --output-dir DIR --dmrs-reference crb0
    du_grants_double.py du -c FILE            with ISAC_DU_PLAN naming a du-plan/v1 file
    du_grants_double.py du --version
    du_grants_double.py symbols

fixture stands in for the fixture adapter of Sprint 2.1: it writes the transmit grid of one grant,
with the reference symbols of the grant on its pilots and a QPSK symbol of the transport block on
every data element, and the report of the adapter.

du stands in for du_gnb. It reads the plan the way the DU does and the gNB configuration the driver
wrote, and plays a scheduler, a radio unit and a receiver: every uplink slot of every frame the
scheduler issues one grant of the blocks the configuration leaves it, the grant is admitted
against the declared set, the stored grid of its stimulus is read, and the receiver's answer is
taken from that grid: an estimate of the channel on the pilots, and a decode that succeeds where
the equalized data elements are those of the transmit grid. It writes what the DU writes:
grants.jsonl, radio.jsonl, du_run.json, decoded/ and, with the tap on, estimates/ and
estimates.jsonl. The estimate of a grant is the matched estimator on the stage O2 of its grid.

The blocks of a grant are those the scheduler of the pin gives a UE with a full buffer under the
limits of the configuration: start_rb, end_rb, min_rb_size and max_rb_size, read by
du_grants.scheduled_blocks. Where that scheduler issues no grant, the double issues none either:
it runs until it is asked to stop, as the DU of the pin did on the second run of the gate, and
then writes its records, without a grant, and ends with status 0.

DU_DOUBLE_FAULT names one fault to inject, so that each check of the driver can be shown to fail:

    split            the binary names itself as another split at startup
    duplicate-key    a second line carries the key of the first
    lost-line        radio.jsonl lacks its last line
    wrap-reset       the absolute slot starts again at the wrap of the frame number
    admit-outside    a grant outside the declared set is listed as admitted
    wrong-stimulus   every grant is given the first stimulus class
    crc-forced       the CRC failure fixture is reported as decoded
    corrupt-bytes    the kept bytes of the first decode differ from the transport block
    tap-changes      with the tap on, the first known payload fails its CRC
    unsmoothed       the estimates are written without the smoothing step
    no-estimates     with the tap on, no estimate is captured
    no-seam          the ingress seam is never entered
    no-correction    the binary holds the scheduler of the pin without the correction of the attach order
    other-allocation the scheduler issues the blocks 0 to 24
    hang             the run does not close at its declared number of grants
    exit             the binary exits with status 3 before it writes anything
    abort            the binary names itself, says what the pinned source says to a second connection
                     of the results of an upper PHY, and is ended by an abort before it writes anything

It is not a test module: discovery skips it.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ocudu_cuda_isac.episodes import du_grants as dg  # noqa: E402
from ocudu_cuda_isac.episodes import grant as grants  # noqa: E402
from ocudu_cuda_isac.sensing import native_estimate as reference  # noqa: E402
from ocudu_cuda_isac.sensing import pilot_ls as pilots  # noqa: E402

START_SFN = 1000  # the frame the double starts in, so that a short run passes frame 1023
UPLINK_SLOTS = (7, 8, 9, 17, 18, 19)
UCI_EVERY = 41  # every such grant carries control information and is a grant outside the set
PUSCH_LIMITS = ("start_rb", "end_rb", "min_rb_size", "max_rb_size")
IDLE_RESULTS = 60  # the uplink results the scheduler notifies, each without a PUSCH, where it issues no grant


def fixture(argv):
    options = dict(zip(argv[0::2], argv[1::2]))
    fault = os.environ.get("DU_FIXTURE_FAULT", "")
    grant = grants.load(options["--grant"])
    if Path(options["--tb"]).read_bytes() != grant.tb:
        sys.exit("grant_fixture: input error: the transport block differs from the grant")
    width = grant.grid_subcarriers
    x = [0j] * (grants.SYMBOLS_PER_SLOT * width)
    for (symbol, subcarrier), value in zip(grant.pilot_index, grant.pilot_reference[0]):
        x[symbol * width + subcarrier] = complex(grants.bf16(value.real), grants.bf16(value.imag))
    bits = grant.tb_bits()
    for number, (symbol, subcarrier) in enumerate(grant.data_index):
        value = complex(1 - 2 * bits[2 * number % len(bits)], 1 - 2 * bits[(2 * number + 1) % len(bits)]) / 2 ** 0.5
        x[symbol * width + subcarrier] = complex(grants.bf16(value.real), grants.bf16(value.imag))
    derived = grant.derived()
    decoded = fault != "crc"
    report = {
        "schema": "grant-fixture-native/v1", "grant_id": grant.grant_id, "dmrs_reference": options["--dmrs-reference"],
        "built_with_cuda": True,
        "pdu": {"scs_khz": grant.scs_khz, "sfn": grant.sfn, "slot": grant.slot, "rnti": grant.rnti, "n_id": grant.n_id,
                "bwp_start_rb": grant.bwp_start_rb, "bwp_size_rb": grant.bwp_size_rb, "prb_start": grant.prb_start,
                "prb_count": grant.prb_count, "symbol_start": grant.symbol_start, "symbol_count": grant.symbol_count,
                "layers": 1, "rv": 0, "dmrs_config_type": 1, "dmrs_symbols": grant.dmrs["symbols"],
                "dmrs_scrambling_id": grant.dmrs["scrambling_id"], "dmrs_n_scid": grant.dmrs["n_scid"],
                "cdm_groups_without_data": 2, "rx_ports": grant.rx_ports},
        "derived": {"tbs_bits": derived["tbs_bits"], "modulation": derived["modulation"],
                    "ldpc_base_graph": derived["ldpc_base_graph"], "codeblocks": derived["codeblocks"],
                    "target_code_rate_x1024": derived["target_code_rate_x1024"]},
        "grid": {"storage": "complex bf16", "nonzero_outside_carrier": 0},
        "loopback": {"executed": True, "tb_crc_ok": decoded, "bytes_equal": decoded, "bytes_compared": len(grant.tb)},
    }
    output = Path(options["--output-dir"])
    (output / "x_native.c64").write_bytes(struct.pack(f"<{2 * len(x)}f", *[part for value in x
                                                                           for part in (value.real, value.imag)]))
    (output / "native.json").write_text(json.dumps(report))
    return 0


# ---------------------------------------------------------------- the DU
def configured(text, key, default=None):
    """One scalar of the gNB configuration the driver wrote, by its key."""
    match = re.search(r"^\s*" + re.escape(key) + r":\s*\"?([^\"\n]+)\"?\s*$", text, re.M)
    return match[1] if match else default


class Receiver:
    """What the receiver makes of the stored grid of one stimulus entry and member. Each pair is read once."""

    def __init__(self, plan, fault):
        self.plan, self.fault, self.cache, self.stores = plan, fault, {}, {}

    def store(self, index):
        if index not in self.stores:
            self.stores[index] = grants.open_store(Path(self.plan["members"][index]["tb"]["path"]).parent)
        return self.stores[index]

    def answer(self, stimulus, index):
        """(decoded, O3 payload bytes, shape, holes) of the grid of one stimulus entry and member."""
        if (stimulus, index) in self.cache:
            return self.cache[(stimulus, index)]
        cell, store = self.plan["cell"], self.store(index)
        grant = store.grant
        entry = self.plan["stimuli"][stimulus]
        data = Path(entry["grids"][index]["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["grids"][index]["sha256"]:
            sys.exit(f"du_gnb: the grid of {entry['stimulus_id']} and member {index} is not bound by its hash")
        grid = pilots.stored_grid(data, cell["rx_ports"], cell["symbols"], cell["subcarriers"])
        source = pilots.Source(grant.source, list(range(cell["rx_ports"])))
        made = pilots.estimate(source, grid)
        shape = [source.rx_planes, len(source.symbols), len(source.subcarriers)]
        values, o3_shape = reference.matched(list(made.values), shape, smoothing=self.fault != "unsmoothed")
        # The decode: on port 0, the data elements beside a pilot of the first reference symbol,
        # equalized by the estimate of that pilot, are those of the transmit grid or they are not.
        width, symbol, error, power = grant.grid_subcarriers, source.symbols[0], 0.0, 0.0
        for column in range(0, len(source.subcarriers), 7):
            subcarrier = source.subcarriers[column]
            h = made.values[column]
            if h == 0:
                continue
            for other in range(grants.SYMBOLS_PER_SLOT):
                if other in source.symbols:
                    continue
                sent = store.x[other * width + subcarrier]
                error += abs(grid(0, other, subcarrier) / h - sent) ** 2
                power += abs(sent) ** 2
        decoded = power > 0 and error / power < 0.05
        self.cache[(stimulus, index)] = (decoded, reference.payload_bytes(values), o3_shape, made.holes)
        return self.cache[(stimulus, index)]


def quoted(value):
    return json.dumps(value)


def du(argv):
    fault = os.environ.get("DU_DOUBLE_FAULT", "")
    plan_path = os.environ.get(dg.PLAN_VARIABLE)
    if "--version" in argv or not plan_path:
        print("du_gnb: split monolithic, no plan (ISAC_DU_PLAN is not set): the gNB of the pinned source, nothing of the "
              "adapter between its parts, and its scheduler with the one correction of the DU build")
        print("OCUDU 5G gNB version double (0000000)")
        return 0
    try:
        plan = json.loads(Path(plan_path).read_text())
    except (OSError, ValueError):
        print(f"du_gnb: cannot read the plan {plan_path}", file=sys.stderr)
        return 2
    if fault == "exit":
        print("du_gnb: the double was asked to exit")
        return 3
    text = Path(argv[argv.index("-c") + 1]).read_text()
    print(f"du_gnb: split {'split_8' if fault == 'split' else 'monolithic'}, ingress upper_phy_grid at ru_uplink_symbols, "
          f"plan {plan['run_id']}, arm {plan['arm']}, tap {plan['tap']['mode']}", flush=True)
    issued = dg.scheduled_blocks({key: int(configured(text, key)) for key in PUSCH_LIMITS
                                  if configured(text, key) is not None}, plan["members"][0]["bwp_size"])
    if configured(text, "filename"):
        # The log of the application, with the lines the test mode of the pin writes at the level info of the DU.
        Path(configured(text, "filename")).write_text(
            "[GNB     ] [I] Built in Release mode using commit 0000000 on branch HEAD\n"
            "[DU      ] [I] TEST_MODE: Injected F1 Setup Response\n"
            f"[DU      ] [I] TEST_MODE rnti={plan['members'][0]['rnti']:#x}: Injected DL RRC Message (rrcSetup)\n"
            "[DU      ] [I] TEST_MODE cell=0: All 1 UE(s) established.\n[GNB     ] [I] ==== gNB started ===\n",
            encoding="ascii")
    if fault == "abort":
        # What the first run on the DU of the pin left: its fatal error, and no record.
        print("\n".join(f"du_gnb: line {number} of the double before its end" for number in range(1, 9)))
        print("OCUDU FATAL ERROR: Results notifier already configured.", flush=True)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.abort()
    if fault == "other-allocation":
        issued = (0, 25)
    start, count = issued or (0, 0)
    index_of = int(configured(text, "min_ue_mcs"))
    table = configured(text, "mcs_table")
    members = [(item, Path(item["tb"]["path"]).stat().st_size) for item in plan["members"]]
    blocks = [Path(item["tb"]["path"]).read_bytes() for item in plan["members"]]
    stimuli = [item["stimulus_id"] for item in plan["stimuli"]]
    order = [stimuli.index(name) for name in plan["order"]]
    limits, tap = plan["limits"], plan["tap"]
    receiver = Receiver(plan, fault)
    numerology = plan["cell"]["numerology"]
    clock, epoch = dg.SlotClock(numerology), 1
    lines, radio, estimates, kept_blocks = [], [], [], []
    admitted = results = 0
    tapping = {"expected": 0, "captured": 0, "absent": 0, "refused": 0, "failed": 0, "skipped": 0, "unexpected": 0, "kept": 0}
    sfn, tap_changed, outside_admitted = START_SFN, False, False
    if fault == "hang":
        time.sleep(3600)
    if issued is None:
        # The scheduler has no grant it may issue. The DU runs, its scheduler notifies results
        # without a PUSCH, and nothing closes the run: it ends when it is asked to.
        signal.signal(signal.SIGINT, lambda number, frame: None)
        signal.pause()
        print("Stopping...", flush=True)
        results = IDLE_RESULTS
    while issued is not None and len(lines) < limits["stop_after_grants"]:
        for slot in UPLINK_SLOTS:
            if len(lines) >= limits["stop_after_grants"]:
                break
            results += 1
            sequence = len(lines)
            bits, rate = grants.MCS[table][index_of]
            found = {"cell": 0, "rnti": members[0][0]["rnti"], "slot": slot, "bwp_start": members[0][0]["bwp_start"],
                     "bwp_size": members[0][0]["bwp_size"], "prb_start": start, "prb_count": count,
                     "contiguous": True, "symbol_start": 0, "symbol_count": 14, "mcs_table": table, "mcs_index": index_of,
                     "rv": 0, "new_data": True, "layers": 1, "dmrs_type": 1, "dmrs_symbol_mask": (1 << 2) | (1 << 11),
                     "dmrs_cdm_groups": 2, "dmrs_scrambling_id": members[0][0]["dmrs_scrambling_id"], "n_scid": 0,
                     "n_id": members[0][0]["n_id"],
                     "tbs_bytes": grants.transport_block_size(count, 14, 24, bits, rate, 1) // 8,
                     "uci": sequence % UCI_EVERY == UCI_EVERY - 1, "transform_precoding": False,
                     "frequency_hopping": False}
            absolute = clock.advance(sfn, slot)
            if fault == "wrap-reset":
                absolute %= clock.period
            index, reason = dg.admit(members, found)
            if fault == "admit-outside" and index is None and not outside_admitted:
                index, reason, outside_admitted = 0, None, True
            key = f"du.{epoch}.{absolute}.0.{found['rnti']}"
            if fault == "duplicate-key" and sequence == 1:
                key = lines[0]["key"]
            line = {"schema": dg.GRANT_SCHEMA, "run_id": plan["run_id"], "key": key, "sequence": sequence, "epoch": epoch,
                    "absolute_slot": absolute, "cell": 0, "rnti": found["rnti"], "ue_index": 0, "numerology": numerology,
                    "sfn": sfn, "slot": slot, "harq_id": sequence % 16, "new_data": True, "rv": 0,
                    "mcs": {"table": table, "index": index_of}, "bwp": {"start_rb": found["bwp_start"],
                                                                         "size_rb": found["bwp_size"]},
                    "allocation": {"prb_start": start, "prb_count": count, "contiguous": True, "symbol_start": 0,
                                   "symbol_count": 14},
                    "dmrs": {"config_type": 1, "symbol_mask": found["dmrs_symbol_mask"], "symbols": [2, 11],
                             "cdm_groups_without_data": 2, "scrambling_id": found["dmrs_scrambling_id"], "n_scid": 0},
                    "n_id": found["n_id"], "layers": 1, "tbs_bytes": found["tbs_bytes"], "uci": found["uci"],
                    "transform_precoding": False, "frequency_hopping": False, "k2": 4, "nof_retxs": 0,
                    "t_offer_ns": 1000 * sequence}
            result = {"schema": dg.RADIO_SCHEMA, "run_id": plan["run_id"], "key": key, "sequence": sequence}
            if index is None:
                line.update(admission="no_stimulus", reason=reason, member=None, member_id=None, grant_id=None,
                            record_sha256=None, stimulus=None, admitted_ordinal=None)
                result.update(outcome="no_stimulus", reason=reason, stage="offered", grid_generation=None, completed=False,
                              crc_ok=None, bytes=0, bytes_equal=None, first_differing_byte=-1, sinr_db=None, resident=None,
                              codeblocks=0, kept=None)
            else:
                stimulus = 0 if fault == "wrong-stimulus" else order[admitted % len(order)]
                item = members[index][0]
                line.update(admission="admitted", reason="", member=index, member_id=item["member_id"],
                            grant_id=item["grant_id"], record_sha256=item["record_sha256"], stimulus=stimulus,
                            admitted_ordinal=admitted)
                admitted += 1
                decoded, payload, shape, holes = receiver.answer(stimulus, index)
                expects_failure = plan["stimuli"][stimulus]["expect"] != "decoded"
                if fault == "crc-forced" and expects_failure:
                    decoded = True
                if fault == "tap-changes" and tap["mode"] == "o3" and decoded and not tap_changed:
                    decoded, tap_changed = False, True
                kept = None
                if decoded and len(kept_blocks) < limits["keep_blocks"]:
                    kept = len(kept_blocks)
                    block = blocks[index]
                    if fault == "corrupt-bytes" and kept == 0:
                        block = bytes([block[0] ^ 1]) + block[1:]
                    kept_blocks.append(block)
                result.update(outcome="decoded" if decoded else "crc_fail", reason="", stage="dispatched",
                              grid_generation=sequence + 1, completed=True, crc_ok=decoded,
                              bytes=len(blocks[index]) if decoded else 0, bytes_equal=decoded,
                              first_differing_byte=-1, sinr_db=30.0 if decoded else -20.0, resident=True, codeblocks=1,
                              kept=kept)
                if tap["mode"] == "o3":
                    tapping["expected"] += 1
                    if fault != "no-estimates":
                        tapping["captured"] += 1
                        if len(estimates) < tap["keep"]:
                            estimates.append((line, payload, shape, holes))
            result.update(t_offer_ns=line["t_offer_ns"], t_deliver_ns=line["t_offer_ns"] + 100,
                          t_dispatch_ns=line["t_offer_ns"] + 200, t_complete_ns=line["t_offer_ns"] + 900)
            lines.append(line)
            radio.append(result)
        sfn = (sfn + 1) % dg.SFN_PERIOD
    output = Path(plan["output_dir"])
    (output / "grants.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="ascii")
    (output / "radio.jsonl").write_text("".join(json.dumps(item) + "\n" for item in (radio[:-1] if fault == "lost-line"
                                                                                       else radio)), encoding="ascii")
    if kept_blocks:
        (output / "decoded").mkdir()
        for number, block in enumerate(kept_blocks):
            (output / "decoded" / f"{number:04d}.bin").write_bytes(block)
    if estimates:
        (output / "estimates").mkdir()
        records = []
        for number, (line, payload, shape, holes) in enumerate(estimates):
            name = f"estimates/{number:04d}"
            (output / f"{name}.cfp16").write_bytes(payload)
            (output / f"{name}.mask").write_bytes(b"\xff" * ((len(payload) // 4 + 7) // 8))
            records.append({"schema": dg.ESTIMATE_SCHEMA, "key": line["key"], "sequence": line["sequence"],
                            "file": f"{name}.cfp16", "mask_file": f"{name}.mask",
                            "sha256": hashlib.sha256(payload).hexdigest(), "stage": "O3", "layout": "ocudu_o3_fp16",
                            "dtype": "cfp16", "shape": shape,
                            "first_subcarrier": 12 * line["allocation"]["prb_start"],
                            "dmrs_symbol_mask": line["dmrs"]["symbol_mask"], "valid": len(payload) // 4, "holes": holes,
                            "nonzero": len(payload) // 4, "launch": number + 1, "dmrs_scaling": 1.0,
                            "frequency_smoothing": True, "resident": True, "copy_stream": tap["copy_stream"],
                            "landing": "slot", "grid_generation": line["sequence"] + 1, "submit_us": 20, "resolve_us": 60,
                            "polls": 1})
        (output / "estimates.jsonl").write_text("".join(json.dumps(item) + "\n" for item in records), encoding="ascii")
        tapping["kept"] = len(records)
    outcomes = {name: sum(item["outcome"] == name for item in radio) for name in dg.OUTCOMES}
    seams = [{"name": "scheduler", "symbol": "ocudu::odu::make_du_high", "installed": True, "calls": results},
             {"name": "receiver", "symbol": "ocudu::odu::make_du_low", "installed": True,
              "calls": sum(item["completed"] for item in radio)},
             {"name": "ingress", "symbol": "ocudu::flexible_o_du_factory::create_radio_unit",
              "installed": fault != "no-seam", "calls": 0 if fault == "no-seam" else 14 * results}]
    if tap["mode"] == "o3":
        seams.append({"name": "estimate_tap", "symbol": "ocudu::set_pusch_resident_estimate_tap", "installed": True,
                      "calls": tapping["captured"]})
    # The correction of the attach order. Of two launches the test mode confirms the configuration of
    # its UE first in one: here in the launches of the first allocation of the plan's members.
    seams.append({"name": "scheduler_attach", "symbol": "ocudu::ue_cell_event_manager::handle_harq_ind",
                  "installed": fault != "no-correction", "calls": int(plan["arm"].startswith("inner"))})
    report = {
        "schema": dg.RUN_SCHEMA, "run_id": plan["run_id"], "arm": plan["arm"], "plan_schema": dg.PLAN_SCHEMA,
        "numerology": numerology, "cells": 1, "carrier": {key: plan["cell"][key] for key in ("rx_ports", "symbols",
                                                                                              "subcarriers")},
        "limits": limits, "closed": issued is not None,
        "scheduler": {"results": results, "empty_results": 0 if lines else results, "offered": len(lines), "after_close": 0,
                      "duplicate_offers": 0, "overflow": 0, "sfn_wraps": clock.wraps, "epochs": 1},
        "ledger": {"lines": len(lines), "admitted": admitted, "delivered": admitted, "dispatched": admitted,
                   "completions": admitted, "stale_completions": 0, "unknown_completions": 0, "duplicate_completions": 0,
                   "stale_reads": 0, "slot_overruns": 0, "kept_blocks": len(kept_blocks)},
        "outcomes": outcomes,
        "ingress": {"adapter": "upper_phy_grid", "seam": "ru_uplink_symbols", "generations": results,
                    "sectors": [{"cell": 0, "slots": results, "stimulated": admitted, "zero_slots": results - admitted,
                                 "grids": admitted, "dispatched": admitted, "symbols": 14 * results, "repeated": 0,
                                 "invalid": 0}]},
        "members": [{"member_id": item["member_id"], "grant_id": item["grant_id"], "record_sha256": item["record_sha256"],
                     "tb_sha256": item["tb"]["sha256"], "tb_bytes": size, "slot": item["slot"],
                     "prb_start": item["prb_start"], "prb_count": item["prb_count"]} for item, size in members],
        "stimuli": [{"stimulus_id": item["stimulus_id"], "kind": item["kind"], "expect": item["expect"],
                     "grids": len(item["grids"])} for item in plan["stimuli"]],
        "order": plan["order"], "seams": seams, "scheduler_symbols": [{"symbol": "ocudu::ul_sched_info",
                                                                      "file": "include/ocudu/scheduler/result/pusch_info.h"}],
        "tap": dict(tapping, mode=tap["mode"], copy_stream=tap["copy_stream"] if tap["mode"] == "o3" else "", note=""),
    }
    (output / "du_run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(f"du_gnb: records written to {output}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "symbols":
        print(json.dumps({"symbol": "ocudu::ul_sched_info", "file": "include/ocudu/scheduler/result/pusch_info.h"}))
        return 0
    if not argv or argv[0] not in ("fixture", "du"):
        print(__doc__)
        return 2
    return fixture(argv[1:]) if argv[0] == "fixture" else du(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
