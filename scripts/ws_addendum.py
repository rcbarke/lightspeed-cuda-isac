#!/usr/bin/env python3
"""The tool of the addendum to protocol W version 1 (implementation index I-18, extended by I-20).

The review of 2026-12-16 asked two learned stages of the present study, and the plan of the
addendum, docs/dev/DEVELOPMENT_PEER_REVIEW.md, builds them as records that stand behind the seal
of version 1 and change nothing of it. This tool holds what the addendum adds to the campaign:
its lists, experiments/infocom_ws/addendum/lists.json, and the cells of its steps.

    python scripts/ws_addendum.py plan
        hold the lists to the sealed checker of lists, the cells of each step to the sealed checker of
        a cell, resolve every step of every unit against the stage tool and the kept jobs, and say what
        a launch would read. Launch nothing
    python scripts/ws_addendum.py status
        the same, with what the hosts hold of the addendum

This step, I-18, builds these two commands, which launch nothing. A unit of the addendum is run
once, by I-20, behind the freeze of the addendum: on the entries held_out under the seal of
version 1, by the sealed stage tool scripts/ws_stage.py as it is, with --lists. A launch on
held-out entries without the frozen record of the addendum is refused here (require_frozen).

Nothing of protocol W is edited: the protocol, its cell list, its lists and the four files of
its runner are read. ASCII only.
"""

import argparse
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import framework_pusch as framework  # noqa: E402
from ocudu_cuda_isac.evaluation import trained_filter as records  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

RECORDS = "experiments/infocom_ws"
ADDENDUM = f"{RECORDS}/addendum"
LISTS_FILE = f"{ADDENDUM}/lists.json"
RECORD_FILE = f"{ADDENDUM}/addendum.json"
RECORD_SCHEMA = "ws-addendum/v1"
CELL_FILES = {"I-18": f"{ADDENDUM}/filter/cells.jsonl", "I-19": f"{ADDENDUM}/suppressor/cells.jsonl"}
LABEL = records.LABEL
SEAL_OF_VERSION_1 = "bbea9c4d8c3cad00"
# Everything that a unit of the addendum collects lies below this stage of the results root, beside w1.
STAGE = "a1"
ENTRIES = "held_out"


class AddendumError(ValueError):
    """The addendum cannot be planned or launched as asked. The message says why, with the rule."""


def load_lists(path):
    """The lists of the addendum, under the sealed checker of lists. A file that it refuses is refused here with the
    rule that it named."""
    try:
        lists = cp.load_json(path)
        counts = cp.check_lists(lists)
    except cp.CampaignError as error:
        raise AddendumError(f"the sealed checker of lists refuses {path}: {error}") from None
    return lists, counts


def load_cells(path, families):
    """The cells of one step of the addendum: ws-addendum-cell/v1 lines, each under the label addendum.

    A line has the fields of ws-cell/v1. One that names only what the sealed checker of a cell
    knows is checked by it, as a cell of protocol W is.
    """
    cells = []
    for number, text in enumerate(Path(path).read_text(encoding="ascii").splitlines(), 1):
        if not text.strip():
            continue
        cell = json.loads(text)
        if cell.get("schema") != records.CELL_SCHEMA:
            raise AddendumError(f"line {number} of {path} is no {records.CELL_SCHEMA} object")
        if LABEL not in (cell.get("labels") or []):
            raise AddendumError(f"the cell {cell.get('id')} of {path} does not carry the label {LABEL}: no row of the "
                                "addendum is set into a table of version 1 without it (rule 5)")
        try:
            ws.check_cell(dict(cell, schema=ws.CELL_SCHEMA), families)
        except ws.WorkshopError as error:
            raise AddendumError(f"the sealed checker of a cell refuses a line of {path}: {error}") from None
        cells.append(cell)
    if len({cell["id"] for cell in cells}) != len(cells):
        raise AddendumError(f"{path} names a cell twice")
    return cells


def seal_of(root=ROOT):
    """The seal of the protocol, formed again from the records of the tree by the function of the campaign."""
    directory = Path(root) / RECORDS
    try:
        return cp.check_frozen(ws.Records(directory).protocol, (directory / ws.CELLS_FILE).read_bytes())
    except cp.CampaignError as error:
        raise AddendumError(f"the protocol of this tree is not that of version 1: {error}") from None


def require_frozen(root=ROOT):
    """The frozen record of the addendum, or a refusal. A unit of the addendum is started on held-out entries only
    behind it: nothing of the addendum is read on a held-out entry before the addendum is frozen by hash (rule 3)."""
    path = Path(root) / RECORD_FILE
    if not path.is_file():
        raise AddendumError(f"the addendum is not frozen: {RECORD_FILE} is absent. A unit of the addendum is run once, by "
                            "I-20, on the entries held_out, behind python scripts/ws_addendum.py freeze, and by nothing "
                            "before")
    record = cp.load_json(path)
    seal = (record.get("seal") or {}).get("sha256")
    body = {key: value for key, value in record.items() if key != "seal"}
    if record.get("schema") != RECORD_SCHEMA or seal != cp.sha256_of(body):
        raise AddendumError(f"{RECORD_FILE} is no {RECORD_SCHEMA} record with the seal that it names")
    if not str(record.get("protocol_seal", "")).startswith(SEAL_OF_VERSION_1):
        raise AddendumError(f"{RECORD_FILE} stands behind the seal {str(record.get('protocol_seal'))[:16]}, and not behind "
                            f"that of version 1, {SEAL_OF_VERSION_1}")
    return record


def stage_tables():
    """The adapters that the sealed stage tool holds, by the kind of a step."""
    import ws_stage

    return {"stage": set(ws_stage.STAGES), "decide": set(ws_stage.DECIDERS)}


def resolve_unit(unit, lists, cells, campaign_lists, tables, root=ROOT):
    """One unit against the stage tool, the kept jobs and the cells: what a launch would read, as lines.

    A unit that names an adapter that the stage tool does not hold, a kept job that the lists of
    the campaign do not hold under the same directory, a filter that is no entry of the adapter,
    or a cell that no step of the addendum planned, is refused.
    """
    root, said = Path(root), []
    ids = {cell["id"] for cell in cells}
    for selector in unit["covers"]:
        if set(selector) != {"ids"}:
            raise AddendumError(f"the unit {unit['id']} selects cells otherwise than by identifier: a selector by an axis "
                                "is held to the sealed registry, which the addendum does not extend")
        unknown = [name for name in selector["ids"] if name not in ids]
        if unknown:
            raise AddendumError(f"the unit {unit['id']} covers the cell {unknown[0]}, which no step of the addendum planned")
    if unit["needs"]:
        raise AddendumError(f"the unit {unit['id']} needs {unit['needs'][0]}: a need must stand in the same file, and a "
                            "unit of the addendum reads a unit of the collection by a link, and needs none")
    for name in unit["inputs"].get("kept") or []:
        job, theirs = lists["kept"][name], (campaign_lists.get("kept") or {}).get(name)
        if theirs is None or theirs["directory"] != job["directory"]:
            raise AddendumError(f"the unit {unit['id']} reads the kept job {name} at {job['directory']}, and the lists of "
                                "the campaign do not hold it there: a kept job is named by the directory that those lists "
                                "hold (rule 59)")
        present = (root / job["directory"] / job["record"]).is_file()
        said.append(f"kept job of {job['index']}: {job['directory']} " + ("present" if present else "absent on this host"))
    for name in unit["inputs"].get("files") or []:
        if not (root / name).is_file():
            raise AddendumError(f"the unit {unit['id']} reads {name}, which this tree does not hold")
    for number, step in enumerate(unit["steps"], 1):
        table = tables.get(step["kind"])
        if table is None or step.get("adapter") not in table:
            raise AddendumError(f"step {number} of the unit {unit['id']} names the {step['kind']} adapter "
                                f"{step.get('adapter')!r}, which the stage tool does not hold: a step of the addendum is "
                                "run by the sealed stage tool as it is, or by the tool of the addendum through the "
                                "functions of its job")
        if step["kind"] == "decide" and step.get("samples_of") not in {item["id"] for item in lists["units"]}:
            raise AddendumError(f"step {number} of the unit {unit['id']} decides on the samples of the unit "
                                f"{step.get('samples_of')!r}, which these lists do not hold: a decider of the addendum "
                                "reads what a stage of the addendum left, and no sample of the collection of version 1")
        if step.get("kept") is not None and step["kept"] not in lists["kept"]:
            raise AddendumError(f"step {number} of the unit {unit['id']} reads the kept job {step['kept']!r}, which the "
                                "lists do not name")
        if step["kind"] == "stage" and step["adapter"] == "framework_replay":
            for name in step.get("filters") or []:
                if name not in framework.FILTERS and name not in records.ENTRY_NAMES:
                    raise AddendumError(f"step {number} of the unit {unit['id']} names the channel filter {name!r}, which "
                                        "is no entry of the adapter: " + ", ".join(records.ENTRY_NAMES))
            said.append(f"step {number}, stage {step['adapter']} at {step['cell']}: the captures of the unit "
                        f"{step['source_of']} of the collection under " + ", ".join(step["filters"]))
        else:
            said.append(f"step {number}, {step['kind']} {step['adapter']}"
                        + (f" on {step['below']}" if step.get("below") else "") + f", kept job {step.get('kept')}")
    return said


def launch_words(unit, step, host_dir, seal):
    """The command of one step of a unit as a launch would give it to the sealed stage tool, as words."""
    return ["python", "scripts/ws_stage.py", "--lists", LISTS_FILE, "--unit", unit["id"], "--step", str(step), "--job",
            str(host_dir / "units" / unit["id"] / "job"), "--units", str(host_dir / "units"), "--entries", ENTRIES,
            "--protocol", seal[:16]]


def plan(root=ROOT, say=print, host=None):
    """Hold the lists and the cells to the sealed checkers and resolve every unit. Returns the counts."""
    root = Path(root)
    seal = seal_of(root)
    if not seal.startswith(SEAL_OF_VERSION_1):
        raise AddendumError(f"the seal of the protocol is {seal[:16]}, and that of version 1 is {SEAL_OF_VERSION_1}: a file "
                            "that version 1 holds by hash changed")
    say(f"  seal: the protocol of this tree has the seal of version 1, {seal[:16]}, formed again from its records")
    lists, counts = load_lists(root / LISTS_FILE)
    say(f"  lists: {LISTS_FILE} passes the sealed checker of lists: {counts['units']} unit(s), "
        f"{counts['by_list']['dataset']['built']} built of the dataset list")
    families = ws.families_of(ws.Records(root / RECORDS).protocol)
    cells = []
    for index, path in sorted(CELL_FILES.items()):
        if (root / path).is_file():
            found = load_cells(root / path, families)
            cells += found
            say(f"  cells of {index}: {len(found)} lines of {path}, each under the label {LABEL} and under the sealed "
                "checker of a cell")
        else:
            say(f"  cells of {index}: {path} is not in this tree yet")
    campaign_lists = cp.load_json(root / RECORDS / cp.LISTS_FILE)
    tables = stage_tables()
    host = host or platform.node().split(".")[0]
    host_dir = Path(cp.RESULTS_ROOT) / STAGE / "hosts" / host
    frozen = (root / RECORD_FILE).is_file()
    for unit in lists["units"]:
        lines = resolve_unit(unit, lists, cells, campaign_lists, tables, root)
        say(f"  unit {unit['id']}: {len(unit['steps'])} steps, {sum(len(s['ids']) for s in unit['covers'])} cells")
        for line in lines:
            say(f"    {line}")
        sources = sorted({step["source_of"] for step in unit["steps"] if step.get("source_of")})
        for name in sources:
            link = host_dir / "units" / name
            target = Path(cp.RESULTS_ROOT) / f"w{ws.Records(root / RECORDS).protocol['version']}" / "hosts" / host \
                / "units" / name
            say(f"    the unit {name} of the collection is reached by a link, {link} -> {target} ("
                + ("present" if (root / target / "job").is_dir() else "absent on this host") + "): nothing is written "
                "below it")
        say("    a launch would start, once: " + " ".join(launch_words(unit, 1, host_dir, seal)))
    say("  the frozen record of the addendum: " + (f"{RECORD_FILE} is there" if frozen else
                                                   f"{RECORD_FILE} is absent, and no unit is launched before I-20 "
                                                   "freezes it"))
    return {"units": counts["units"], "cells": len(cells), "frozen": frozen, "seal": seal}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", help="the name of the host whose directories are named (default: this host)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("status")
    args = parser.parse_args(argv)
    try:
        found = plan(host=args.host)
        if args.command == "status":
            host = args.host or platform.node().split(".")[0]
            where = ROOT / cp.RESULTS_ROOT / STAGE / "hosts" / host
            units = sorted(path.name for path in (where / "units").iterdir()) if (where / "units").is_dir() else []
            print(f"  collected on this host: {where.relative_to(ROOT)} holds " + (", ".join(units) or "no unit yet"))
        print(f"ws_addendum: the plan resolves: {found['units']} unit(s) on {found['cells']} cells; nothing was launched or "
              "written")
        return 0
    except (AddendumError, cp.CampaignError, ws.WorkshopError, OSError, ValueError) as error:
        print(f"ws_addendum: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
