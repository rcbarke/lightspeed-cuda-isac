"""Keep the tuning ledger: what a build acceptance saw of performance, and how it was closed (Sprint 5.6, first pass).

    python scripts/tuning_ledger.py append --ticket S5.1 --run RUN --placement one_spark --cell demo_20mhz \\
        --quantity "completion after dispatch, p99" --owner ran --value 412.0 --unit us --against "the staged harness, 380 us"
    python scripts/tuning_ledger.py close TL-0001 --tuned --patch COMMIT --gate accept-s5.3 --deployment RUN \\
        --entries ENTRY_SET --before 177.5,178.1,177.8 --after 171.0,171.4,171.2
    python scripts/tuning_ledger.py close TL-0002 --kept --reason "inside the budget of the slot"
    python scripts/tuning_ledger.py close TL-0003 --not-reproduced --run RUN_A --run RUN_B
    python scripts/tuning_ledger.py list [--open] [--placement one_spark] [--json]
    python scripts/tuning_ledger.py check

Performance is tuned once, in the stage T8, and not while the system is built. A build acceptance
of the stages T1 to T7 that sees a latency, a tail, a gap or a cost it did not expect appends one
line here and goes on. The ledger is experiments/conference/tuning_ledger.jsonl, one tuning-ledger/v1
record per line of the file. It is only ever appended to: a line of the ledger is closed by a second
record and never removed, and every record names the hash of the one before it, so a removed or
edited record is seen by `check` and by every later command.

A closure is one of three. `tuned` names the patch, the gates that were run again, and a before and
an after that were measured in one deployment, loop by loop, on equal entries: two sessions of one
build differ by 10 to 14 us in the median, so a before and an after from two deployments are
refused. `kept` names the reason. `not_reproduced` names the runs that looked for it.

open_lines() is what S4.6 asks before a rule file is declared on a placement: the lines of that
placement that are still open. The refusal itself is wired in by S4.6.

Standard library only.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tuning-ledger/v1"
DEFAULT = ROOT / "experiments/conference/tuning_ledger.jsonl"
# The owner of a quantity, by the split of S4.6.
OWNERS = ("air_time", "ran", "transport", "isac", "surroundings", "host")
CLOSURES = ("tuned", "kept", "not_reproduced")
FIRST = "0" * 64
LINE_FIELDS = ("schema", "kind", "sequence", "previous_sha256", "line_id", "opened_utc", "ticket", "run", "placement",
               "cell", "quantity", "owner", "value", "unit", "read_against", "note")
CLOSURE_FIELDS = {"tuned": ("patch", "gates", "deployment", "entries", "before", "after", "gain"),
                  "kept": ("reason",), "not_reproduced": ("runs",)}
CLOSURE_COMMON = ("schema", "kind", "sequence", "previous_sha256", "line_id", "closed_utc", "closure")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/+-]{0,127}")
MIN_LOOPS = 2


class LedgerError(ValueError):
    """A record is refused, or the ledger cannot be trusted. The message says why."""


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or not value.isascii() or "\n" in value or "\r" in value:
        raise LedgerError(f"{name} must be one nonempty line of ASCII text")
    return value.strip()


def _name(value, name):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise LedgerError(f"{name} must be a name of letters, digits and . _ : / + -")
    return value


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise LedgerError(f"{name} must be a finite number")
    return float(value)


def _stamp(now=None):
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")


def encode(record):
    """The one line of the file that holds a record."""
    return json.dumps(record, sort_keys=True, separators=(", ", ": "), ensure_ascii=True)


def gain(before, after):
    """The gain of a tuning from the loops of one deployment: the means, their difference and its spread.

    before and after hold one value per loop, in the order of the loops, on equal entries. The gain of
    a loop is its before less its after, and the spread is over those gains.
    """
    before = [_number(value, "a loop of before") for value in before]
    after = [_number(value, "a loop of after") for value in after]
    if len(before) != len(after):
        raise LedgerError(f"before holds {len(before)} loops and after {len(after)}: the two are compared loop by loop")
    if len(before) < MIN_LOOPS:
        raise LedgerError(f"a before and an after need at least {MIN_LOOPS} loops each: one loop yields no spread and "
                          "cannot support a comparison")
    gains = [first - second for first, second in zip(before, after)]
    mean = sum(gains) / len(gains)
    deviation = math.sqrt(sum((value - mean) ** 2 for value in gains) / (len(gains) - 1))
    return {"loops": len(gains), "before_mean": round(sum(before) / len(before), 6),
            "after_mean": round(sum(after) / len(after), 6), "gain": round(mean, 6),
            "spread": {"min": round(min(gains), 6), "max": round(max(gains), 6), "range": round(max(gains) - min(gains), 6),
                       "stdev": round(deviation, 6)}}


def check_record(record, sequence, previous):
    """Validate one record of the file at its place. Returns it."""
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise LedgerError(f"record {sequence} is no {SCHEMA} record")
    if record.get("sequence") != sequence or record.get("previous_sha256") != previous:
        raise LedgerError(f"record {sequence} does not follow the record before it: a record was removed, moved or edited")
    kind = record.get("kind")
    if kind == "line":
        if set(record) != set(LINE_FIELDS):
            raise LedgerError(f"record {sequence}: a line holds exactly {', '.join(LINE_FIELDS)}")
        for key in ("ticket", "run", "placement", "cell"):
            _name(record[key], key)
        for key in ("quantity", "unit", "read_against"):
            _text(record[key], key)
        if record["owner"] not in OWNERS:
            raise LedgerError(f"record {sequence}: the owner must be one of {', '.join(OWNERS)}")
        _number(record["value"], "value")
        if record["note"] is not None:
            _text(record["note"], "note")
    elif kind == "closure":
        closure = record.get("closure")
        if closure not in CLOSURES:
            raise LedgerError(f"record {sequence}: a closure is one of {', '.join(CLOSURES)}")
        if set(record) != set(CLOSURE_COMMON + CLOSURE_FIELDS[closure]):
            raise LedgerError(f"record {sequence}: a closure {closure} holds exactly "
                              f"{', '.join(CLOSURE_COMMON + CLOSURE_FIELDS[closure])}")
        if closure == "tuned":
            _name(record["patch"], "patch")
            if not isinstance(record["gates"], list) or not record["gates"]:
                raise LedgerError("a closure tuned names the gates that were run again")
            for item in record["gates"]:
                _name(item, "a gate")
            _name(record["deployment"], "deployment")
            _name(record["entries"], "entries")
            if record["gain"] != gain(record["before"], record["after"]):
                raise LedgerError(f"record {sequence}: the gain is not the one its before and its after give")
        elif closure == "kept":
            _text(record["reason"], "reason")
        else:
            if not isinstance(record["runs"], list) or not record["runs"]:
                raise LedgerError("a closure not_reproduced names the runs that looked for it")
            for item in record["runs"]:
                _name(item, "a run")
    else:
        raise LedgerError(f"record {sequence}: kind must be line or closure")
    if not re.fullmatch(r"TL-\d{4,}", str(record.get("line_id"))):
        raise LedgerError(f"record {sequence}: line_id must be TL- and a number")
    return record


def read(path=DEFAULT):
    """Every record of the ledger, validated in order. A ledger that does not exist yet holds none."""
    path = Path(path)
    if not path.exists():
        return []
    records, previous, known, closed = [], FIRST, set(), set()
    for sequence, text in enumerate(path.read_text(encoding="ascii").splitlines()):
        try:
            record = json.loads(text)
        except ValueError:
            raise LedgerError(f"{path}: record {sequence} is no JSON object") from None
        check_record(record, sequence, previous)
        if text != encode(record):
            raise LedgerError(f"{path}: record {sequence} is not written as this tool writes it")
        identifier = record["line_id"]
        if record["kind"] == "line":
            if identifier != f"TL-{len(known) + 1:04d}":
                raise LedgerError(f"{path}: record {sequence} opens {identifier}, and the next line is TL-{len(known) + 1:04d}")
            known.add(identifier)
        else:
            if identifier not in known:
                raise LedgerError(f"{path}: record {sequence} closes {identifier}, which was never opened")
            if identifier in closed:
                raise LedgerError(f"{path}: record {sequence} closes {identifier} a second time")
            closed.add(identifier)
        records.append(record)
        previous = hashlib.sha256(text.encode("ascii")).hexdigest()
    return records


def lines(records):
    """The lines of the ledger in order, each with its closure or None."""
    found = {}
    for record in records:
        if record["kind"] == "line":
            found[record["line_id"]] = {"line": record, "closure": None}
        else:
            found[record["line_id"]]["closure"] = record
    return found


def open_lines(path=DEFAULT, placement=None):
    """The lines that no record closes yet, of one placement or of all."""
    return [item["line"] for item in lines(read(path)).values()
            if item["closure"] is None and (placement is None or item["line"]["placement"] == placement)]


def _append(path, record, records):
    path = Path(path)
    record = dict(record, schema=SCHEMA, sequence=len(records),
                  previous_sha256=hashlib.sha256(encode(records[-1]).encode("ascii")).hexdigest() if records else FIRST)
    check_record(record, record["sequence"], record["previous_sha256"])
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(descriptor, (encode(record) + "\n").encode("ascii"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return record


def append_line(path, ticket, run, placement, cell, quantity, owner, value, unit, read_against, note=None, now=None):
    """Append one line: what was seen, where, by which run, and what it was read against."""
    if run is None or (isinstance(run, str) and not run.strip()):
        raise LedgerError("a line without a run is refused: name the run that saw the quantity")
    records = read(path)
    number = sum(record["kind"] == "line" for record in records) + 1
    return _append(path, {"kind": "line", "line_id": f"TL-{number:04d}", "opened_utc": _stamp(now), "ticket": ticket,
                          "run": run, "placement": placement, "cell": cell, "quantity": quantity, "owner": owner,
                          "value": value, "unit": unit, "read_against": read_against, "note": note}, records)


def close_line(path, line_id, closure, now=None, **facts):
    """Append the closure of one open line. The line itself stays in the file as it was written."""
    if closure not in CLOSURES:
        raise LedgerError(f"a closure is one of {', '.join(CLOSURES)}")
    records = read(path)
    found = lines(records)
    if line_id not in found:
        raise LedgerError(f"the ledger holds no line {line_id}")
    if found[line_id]["closure"] is not None:
        raise LedgerError(f"{line_id} is closed already, as {found[line_id]['closure']['closure']}. A line is closed once.")
    record = {"kind": "closure", "line_id": line_id, "closed_utc": _stamp(now), "closure": closure}
    if closure == "tuned":
        before, after = facts.get("before"), facts.get("after")
        for name, side in (("before", before), ("after", after)):
            if not isinstance(side, dict) or set(side) != {"deployment", "entries", "loops"}:
                raise LedgerError(f"{name} holds exactly deployment, entries and loops")
        if before["deployment"] != after["deployment"]:
            raise LedgerError(f"the before comes from the deployment {before['deployment']} and the after from "
                              f"{after['deployment']}: a closure tuned needs both from one deployment, because two sessions "
                              "of one build differ by 10 to 14 us in the median")
        if before["entries"] != after["entries"]:
            raise LedgerError(f"the before was measured on the entries {before['entries']} and the after on "
                              f"{after['entries']}: the two are compared on equal entries")
        record.update(patch=facts.get("patch"), gates=list(facts.get("gates") or []), deployment=before["deployment"],
                      entries=before["entries"], before=[float(value) for value in before["loops"]],
                      after=[float(value) for value in after["loops"]], gain=gain(before["loops"], after["loops"]))
    elif closure == "kept":
        record.update(reason=facts.get("reason"))
    else:
        record.update(runs=list(facts.get("runs") or []))
    unknown = set(facts) - {"before", "after", "patch", "gates", "reason", "runs"}
    if unknown:
        raise LedgerError(f"unknown fields of a closure: {', '.join(sorted(unknown))}")
    return _append(path, record, records)


def describe(item):
    line, closure = item["line"], item["closure"]
    text = (f"{line['line_id']}  {line['ticket']} {line['run']}  {line['placement']}/{line['cell']}  {line['owner']}: "
            f"{line['quantity']} = {line['value']:g} {line['unit']}, read against {line['read_against']}")
    if closure is None:
        return text + "  [open]"
    if closure["closure"] == "tuned":
        found = closure["gain"]
        return (text + f"  [tuned by {closure['patch']}: {found['before_mean']:g} to {found['after_mean']:g}, a gain of "
                f"{found['gain']:g} {line['unit']} over {found['loops']} loops of {closure['deployment']}, spread "
                f"{found['spread']['min']:g} to {found['spread']['max']:g}]")
    if closure["closure"] == "kept":
        return text + f"  [kept: {closure['reason']}]"
    return text + f"  [not reproduced by {', '.join(closure['runs'])}]"


def _loops(text):
    try:
        return [float(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise LedgerError(f"{text!r} is no list of numbers separated by commas") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ledger", type=Path, default=DEFAULT, help="the ledger file (default: %(default)s)")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("append", help="append one line")
    for name in ("ticket", "run", "placement", "cell", "quantity", "owner", "unit", "against"):
        add.add_argument(f"--{name}", required=name != "run")
    add.add_argument("--value", required=True, type=float)
    add.add_argument("--note")
    close = commands.add_parser("close", help="close one line")
    close.add_argument("line_id")
    kind = close.add_mutually_exclusive_group(required=True)
    kind.add_argument("--tuned", action="store_true")
    kind.add_argument("--kept", action="store_true")
    kind.add_argument("--not-reproduced", action="store_true")
    close.add_argument("--patch")
    close.add_argument("--gate", action="append", default=[])
    close.add_argument("--deployment", help="the deployment that measured the before and the after")
    close.add_argument("--after-deployment", help="the deployment of the after, where it is another one (refused)")
    close.add_argument("--entries", help="the entries both were measured on")
    close.add_argument("--before", help="one value per loop, separated by commas")
    close.add_argument("--after", help="one value per loop, separated by commas")
    close.add_argument("--reason")
    close.add_argument("--run", action="append", default=[])
    show = commands.add_parser("list", help="print the lines with their closures")
    show.add_argument("--open", action="store_true", help="only the lines that are not closed; status 1 when there is one")
    show.add_argument("--placement")
    show.add_argument("--json", action="store_true")
    commands.add_parser("check", help="read the whole ledger and say what it holds")
    args = parser.parse_args(argv)
    try:
        if args.command == "append":
            record = append_line(args.ledger, args.ticket, args.run, args.placement, args.cell, args.quantity, args.owner,
                                 args.value, args.unit, args.against, args.note)
            print(f"tuning_ledger: appended {record['line_id']} to {args.ledger}")
            return 0
        if args.command == "close":
            if args.tuned:
                missing = [name for name in ("patch", "deployment", "entries", "before", "after")
                           if getattr(args, name) is None]
                if missing or not args.gate:
                    raise LedgerError("a closure tuned needs --patch, --gate, --deployment, --entries, --before and --after")
                record = close_line(args.ledger, args.line_id, "tuned", patch=args.patch, gates=args.gate,
                                    before={"deployment": args.deployment, "entries": args.entries,
                                            "loops": _loops(args.before)},
                                    after={"deployment": args.after_deployment or args.deployment, "entries": args.entries,
                                           "loops": _loops(args.after)})
            elif args.kept:
                record = close_line(args.ledger, args.line_id, "kept", reason=args.reason)
            else:
                record = close_line(args.ledger, args.line_id, "not_reproduced", runs=args.run)
            print(f"tuning_ledger: closed {record['line_id']} as {record['closure']}")
            return 0
        found = lines(read(args.ledger))
        if args.command == "check":
            still = sum(item["closure"] is None for item in found.values())
            print(f"tuning_ledger: {args.ledger} holds {len(found)} line(s) of {SCHEMA}, {still} open, "
                  f"{len(found) - still} closed, and no record was removed or edited")
            return 0
        chosen = [item for item in found.values()
                  if (not args.open or item["closure"] is None)
                  and (args.placement is None or item["line"]["placement"] == args.placement)]
        if args.json:
            print(json.dumps(chosen, indent=2, sort_keys=True))
        else:
            for item in chosen:
                print(describe(item))
            if not chosen:
                print("tuning_ledger: no " + ("open " if args.open else "") + "line"
                      + (f" of the placement {args.placement}" if args.placement else ""))
        return 1 if args.open and chosen else 0
    except LedgerError as error:
        print(f"tuning_ledger: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
