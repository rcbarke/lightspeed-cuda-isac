#!/usr/bin/env python3
"""What the kept launches of the scheduled gNB hold of a grant without a result (workshop step I-11).

The first acceptance of step I-11 on the Spark, run i11-spark-ecf8-20261212T043326Z, failed on one
admitted grant of one launch at ota_100mhz that ended as missing: grant 666 of the member wide-s17
in sharing/mps_default/third-x1/capture_only, of about 63,000 admitted grants at that cell. The
summary of a gate holds the outcome of that grant and not its cause. The cause is read from what
the launch kept, and this tool reads it: it launches nothing, writes nothing unless --json names
a file, and needs no GPU.

    python scripts/du_real_time.py results/runs/i11-spark-ecf8-20261212T043326Z
    python scripts/du_real_time.py <a launch directory> --context 4 --json events.json

It finds every launch under the directories it is given, a directory that holds du_run.json or a
du/ directory with one, and prints for each launch that holds a grant which did not end as its
stimulus class says:

  the counters of the ledger of the DU   delivered, dispatched, results, and the stale, unknown and
                                         duplicate results: a result that the ledger could not give
                                         to its grant is counted there
  each such grant                        its class and member, its frame, slot and HARQ process,
                                         its reason and the stage it reached, the time between its
                                         marks, the decodes that were in flight when its grid was
                                         handed over, and the grant before it on its HARQ process
                                         with the time between that result and this grid
  its neighbours                         the admitted grants before and behind it, with their
                                         outcome and their service time
  the log of the pin                     every warning and every error that names a slot from one
                                         before to four behind the slot of the grant

The reading is the one of the gate: episodes/split_profiles.py, grant_events. A decode that
contradicts its class is a fault. A grant without a result is an event of real time, and the
lines above say which of the refusals of the upper PHY of the pin it was, where the pin logged
one: a HARQ buffer that was still in use, an exhausted pool of code block buffers, a discarded
uplink slot or a full PUSCH queue (lib/phy/upper/rx_buffer_pool_impl.cpp,
uplink_processor_impl.cpp and channel_processors/pusch/pusch_processor_pool.h of the pin).

Standard library only. ASCII only.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocudu_cuda_isac.episodes import du_grants as dg  # noqa: E402
from ocudu_cuda_isac.episodes import split_profiles as sp  # noqa: E402

TAIL_GRANTS = 64    # tail_grants of configs/integration/du_grants.json and du_grants_100.json
LEDGER = ("lines", "admitted", "delivered", "dispatched", "completions", "stale_completions", "unknown_completions",
          "duplicate_completions", "stale_reads", "slot_overruns")


def launches_under(directory):
    """(launch directory, records directory) of every launch under a directory, in the order of their paths."""
    directory = Path(directory)
    found = []
    for report in sorted(directory.rglob("du_run.json")) if directory.is_dir() else []:
        records = report.parent
        found.append((records.parent if records.name == "du" else records, records))
    return found


def order_of(launch, fallback):
    """The stimulus classes of a launch in the order of its plan, or the order that was named on the command line."""
    for path in (launch / "plan.json", launch / "du" / "plan.json"):
        if path.is_file():
            try:
                return list(json.loads(path.read_text())["order"]), str(path)
            except (ValueError, KeyError, OSError):
                continue
    return list(fallback), "the order of the command line: this launch kept no plan"


def read_launch(launch, records, order, tail):
    """What one launch holds: its run, its events and the lines around each. A dict, or a line that says why not."""
    try:
        run = dg.Run(records)
    except dg.DuGrantsError as error:
        return str(error)
    log = launch / "gnb.log"
    log_text = log.read_text(errors="replace") if log.is_file() else ""
    order, where = order_of(launch, order)
    if any(name not in dg.STIMULI for name in order) or not order:
        return f"{where} names a stimulus class that is none of {', '.join(dg.STIMULI)}"
    found = sp.grant_events(run.grants, run.radio, order, tail, log_text, limit=10 ** 9)
    return {"launch": str(launch), "run": run, "order": order, "order_from": where, "found": found,
            "log": str(log) if log.is_file() else None, "log_levels": sp.log_levels(log_text, keep=6),
            "ledger": {name: run.report.get("ledger", {}).get(name) for name in LEDGER},
            "scheduler": run.report.get("scheduler", {})}


def neighbours(run, order, sequence, context):
    """The admitted grants around one grant, each in one line."""
    lines = []
    admitted = [(line, result) for line, result in zip(run.grants, run.radio) if line["admission"] == "admitted"]
    place = next(index for index, (line, _) in enumerate(admitted) if line["sequence"] == sequence)
    for line, result in admitted[max(0, place - context):place + context + 1]:
        service = sp._us(result["t_complete_ns"], result["t_deliver_ns"])
        lines.append(f"    {'>' if line['sequence'] == sequence else ' '} grant {line['sequence']:5d} {line['sfn']:4d}."
                     f"{line['slot']:<2d} HARQ {line.get('harq_id')} {str(line['member_id']):12s} "
                     f"{order[line['admitted_ordinal'] % len(order)]:12s} {result['outcome']:9s} "
                     f"{result['reason'] or '-':14s} stage {result['stage']:10s} "
                     + ("no result" if service is None else f"grid to result {service:g} us"))
    return lines


def say(made, context):
    """The lines of one launch that holds an event or a fault."""
    found, run = made["found"], made["run"]
    lines = [f"{made['launch']}",
             f"  {found['admitted']} admitted grants, {found['fault_count']} with a decode against its class, "
             f"{found['unanswered_count']} without a result, {found['open_tail']} open at the close; the order of the "
             f"classes is read from {made['order_from']}",
             "  ledger of the DU: " + ", ".join(f"{name} {value}" for name, value in made["ledger"].items()),
             f"  log of the pin: {made['log_levels']['warnings']} warning(s) and {made['log_levels']['errors']} error(s)"
             + (", first: " + " | ".join(made["log_levels"]["first"]) if made["log_levels"]["first"] else "")
             + ("" if made["log"] else " (this launch kept no gnb.log)")]
    for item in found["faults"]:
        lines.append(f"  FAULT: grant {item['sequence']} of {item['member_id']} with the class {item['class']} ended as "
                     f"{item['outcome']}: a decode that contradicts its class")
        lines += neighbours(run, made["order"], item["sequence"], context)
    for item in found["unanswered"]:
        lines.append("  EVENT: " + sp.event_said(item))
        lines.append(f"    marks, us: {json.dumps(item.get('marks_us'))}")
        lines += neighbours(run, made["order"], item["sequence"], context)
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directories", nargs="+", type=Path, help="a kept run, a cell of it, or one launch")
    parser.add_argument("--context", type=int, default=3, help="the admitted grants shown before and behind an event")
    parser.add_argument("--tail", type=int, default=TAIL_GRANTS, help="the grants at the close that may stand open")
    parser.add_argument("--order", nargs="+", default=["flat", "varying", "noisy", "flat", "crc_failure", "varying", "noisy"],
                        help="the stimulus classes in the order of the plan, for a launch that kept no plan")
    parser.add_argument("--share", type=float, default=0.001, help="the declared share of the gate, for its judgment")
    parser.add_argument("--json", type=Path, help="write every event of every launch to this new file")
    args = parser.parse_args(argv)
    launches = [item for directory in args.directories for item in launches_under(directory)]
    if not launches:
        print("du_real_time: no launch of the DU under " + ", ".join(str(path) for path in args.directories)
              + ": a launch keeps du_run.json", file=sys.stderr)
        return 2
    if args.json and args.json.exists():
        print(f"du_real_time: {args.json} already exists. Evidence is never overwritten.", file=sys.stderr)
        return 2
    kept, read, admitted, events, faults, unread = [], 0, 0, 0, 0, []
    for launch, records in launches:
        made = read_launch(launch, records, args.order, args.tail)
        if isinstance(made, str):
            unread.append(f"{launch}: {made}")
            continue
        read += 1
        found = made["found"]
        admitted += found["admitted"]
        events += found["unanswered_count"]
        faults += found["fault_count"]
        if not (found["unanswered_count"] or found["fault_count"]):
            continue
        problems = sp.judge_events(found, made["ledger"], args.share)
        print("\n".join(say(made, args.context)))
        print("  the gate, under the share " + f"{args.share:g}: "
              + ("this launch holds, and its event is recorded with its row" if not problems else
                 "THIS LAUNCH DOES NOT HOLD: " + "; ".join(problems)))
        print()
        kept.append({"launch": made["launch"], "ledger": made["ledger"], "scheduler": made["scheduler"],
                     "log": made["log_levels"], "admitted": found["admitted"], "faults": found["faults"],
                     "unanswered": found["unanswered"], "problems_under_the_share": problems})
    for line in unread:
        print(f"not read: {line}")
    print(f"du_real_time: {read} launch(es) read, {admitted} admitted grants, {events} without a result"
          + (f" ({events / admitted:.2e} of the admitted grants)" if admitted and events else "")
          + f", {faults} with a decode against its class, in {len(kept)} launch(es)")
    if args.json:
        args.json.write_text(json.dumps({"schema": "du-real-time/v1", "share": args.share, "launches_read": read,
                                         "admitted": admitted, "launches": kept}, indent=2, sort_keys=True) + "\n",
                             encoding="ascii")
        print(f"du_real_time: every event is in {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
