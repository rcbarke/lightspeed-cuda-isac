#!/usr/bin/env python3
"""Export the stimulus of the Framework's receiver, aerial-stimulus/v1 (implementation index I-10).

For each opportunity of a replay at a cell, the received grid of the channel application, Y = g (H X + W)
as the receiver of DeepSig-OCUDU stores it, in the layout of the Framework's input, (n_rxant, n_sym, n_sc, 2)
in IEEE half precision, with the parameters that the Framework's receiver takes from the grant. The label
of a stimulus is tv_direct: the pipeline is fed at its input tensor, and no fronthaul is exercised.

    python scripts/export_aerial_stimulus.py plan --plan channel-plan.json --output DIR --id NAME [--limit N]
        the opportunities of a channel plan (grid-apply-plan/v1): the plan that a replay of DeepSig-OCUDU
        read, so that both receivers are handed one grid
    python scripts/export_aerial_stimulus.py entries --entry DIR [--entry DIR ...] --grant-store ROOT ...
        the opportunities of episode entries, with the transmit grids of the stores under ROOT/<grant>/store
    python scripts/export_aerial_stimulus.py unity --store DIR [--store DIR ...] --output DIR --id NAME
        the unity vector of one or more grant stores: the transmit grid on every receive antenna. With
        --snr-db and --seed the unity channel has a noise floor, independent on every antenna
    python scripts/export_aerial_stimulus.py verify DIR
        a stimulus, or a copy of one on another host, held to the hash of every file it names
    python scripts/export_aerial_stimulus.py show DIR

A stimulus is exported once, on the host that holds the set, and is never overwritten. The station reads a
copy that verify accepts: both containers are handed the same bytes.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ocudu_cuda_isac.episodes import aerial_stimulus as stimuli  # noqa: E402

CELL = "ota_100mhz"


def said(record, where):
    counts = record["counts"]
    print(f"{record['stimulus_id']} ({record['sha256'][:16]}) at {where}: {counts['opportunities']} opportunities of "
          f"{counts['grants']} grant(s) on the slot indices {counts['slots']} of {record['cell']}, {counts['bytes']} bytes "
          f"of grids {record['grid']['shape']} in half precision; {counts['cast']['inexact']} of "
          f"{counts['cast']['parts']} parts changed by the cast; label {record['label']}")
    for name, grant in sorted(record["grants"].items()):
        for line in stimuli.runtime_refusals(grant["receiver"]):
            print(f"  {name}, refused by the C++ runtime of the pin: {line}")
        for line in stimuli.runtime_open(grant["receiver"]):
            print(f"  {name}, open for the C++ runtime of the pin: {line}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="the opportunities of a channel plan")
    plan.add_argument("--plan", required=True, type=Path)
    entries = commands.add_parser("entries", help="the opportunities of episode entries")
    entries.add_argument("--entry", required=True, action="append", type=Path)
    entries.add_argument("--grant-store", required=True, action="append", type=Path)
    unity = commands.add_parser("unity", help="the unity vector of grant stores")
    unity.add_argument("--store", required=True, action="append", type=Path)
    unity.add_argument("--snr-db", type=float, default=None, help="a noise floor at this level, with --seed")
    unity.add_argument("--seed", type=int, default=None)
    for command in (plan, entries, unity):
        command.add_argument("--output", required=True, type=Path, help="a new directory")
        command.add_argument("--id", required=True, help="the name of the stimulus")
        command.add_argument("--cell", default=CELL)
    for command in (plan, entries):
        command.add_argument("--limit", type=int, default=0, help="the first N opportunities")
    for name in ("verify", "show"):
        commands.add_parser(name).add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "unity":
            if (args.snr_db is None) != (args.seed is None):
                raise stimuli.StimulusError("a noise floor names both --snr-db and --seed")
            noise = None if args.snr_db is None else {"snr_db": args.snr_db, "seed": args.seed}
            return said(stimuli.export_unity(args.store, args.output, args.id, args.cell, noise), args.output)
        if args.command in ("plan", "entries"):
            from ocudu_cuda_isac.episodes import grid_apply
            if args.command == "plan":
                channel = grid_apply.load_plan(args.plan)
            else:
                channel = grid_apply.entry_plan(f"aerial-stimulus-{args.id}", [str(path) for path in args.entry],
                                                stores=[str(path) for path in args.grant_store])
            return said(stimuli.export(channel, args.output, args.id, args.cell, args.limit or None), args.output)
        stimulus = stimuli.open_stimulus(args.directory, verify=args.command == "verify")
        if args.command == "verify":
            print(f"verified: every grid, every sensing source and every transport block of {args.directory} has the "
                  "hash that its record names")
        return said(stimulus.record, args.directory)
    except (stimuli.StimulusError, ValueError, OSError) as error:
        print(f"export_aerial_stimulus: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
