#!/usr/bin/env python3
"""The tool of the addendum to protocol W version 1 (implementation index I-18, extended by I-20).

The review of 2026-12-16 asked two learned stages of the present study, and the plan of the
addendum, docs/dev/DEVELOPMENT_PEER_REVIEW.md, builds them as records that stand behind the seal
of version 1 and change nothing of it. This tool holds what the addendum adds to the campaign:
its lists, experiments/infocom_ws/addendum/lists.json, the cells of its steps, its declared
study, its frozen record and the collection of its two units.

    python scripts/ws_addendum.py plan
        hold the lists to the sealed checker of lists, the cells of each step to the checker of its
        family, the declared study to its checker, resolve every step of every unit against the
        stage tool, the tool of the addendum and the kept jobs, and say what a launch would read.
        Launch nothing
    python scripts/ws_addendum.py status
        the same, with what the hosts hold of the addendum
    python scripts/ws_addendum.py probe
        before the freeze, on validation entries: the measured application of the pinned SDK on
        the kept traces of I-19, with an observer on the map behind the network and on the
        detector of the pin (baselines/aerial_isac_sdk/map_probe.py, in isac-sdk). A diagnostic:
        no arm, no row and no result
    python scripts/ws_addendum.py freeze --by NAME
        write experiments/infocom_ws/addendum/addendum.json, once: everything that the two steps
        of stage R1 are, by hash, the frozen operating points, the comparisons, the blocked cells
        and the tools, under a seal of its own behind the seal of version 1. Refused where a step
        of R1 is not accepted, where the seal of the protocol is not that of version 1, and behind
        a held-out read
    python scripts/ws_addendum.py run
        the two units of the addendum, each once, on the entries held_out, behind the frozen
        record: framework-tukey-100 by the sealed stage tool as it is, with --lists, and
        neuralmti-100 by this tool through the functions of the job of I-19. It starts and
        resumes, and an executed attempt is never run again. Everything lies below
        results/infocom_ws/a1
    python scripts/ws_addendum.py block --unit UNIT --reason TEXT
        record a unit as blocked, with what a run showed

Nothing is searched, fitted or thresholded behind the freeze. Nothing of protocol W is edited:
the protocol, its cell list, its lists and the four files of its runner are read. The reduction
is another tool, scripts/ws_addendum_reduce.py, which launches nothing. ASCII only.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import addendum as ad  # noqa: E402
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import framework_pusch as framework  # noqa: E402
from ocudu_cuda_isac.evaluation import srs_suppressor as sp  # noqa: E402
from ocudu_cuda_isac.evaluation import trained_filter as records  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

RECORDS = "experiments/infocom_ws"
ADDENDUM = f"{RECORDS}/addendum"
LISTS_FILE = f"{ADDENDUM}/lists.json"
RECORD_FILE = f"{ADDENDUM}/addendum.json"
STUDY_FILE = f"{ADDENDUM}/study.json"
RECORD_SCHEMA = "ws-addendum/v1"
CELL_FILES = {"I-18": f"{ADDENDUM}/filter/cells.jsonl", "I-19": f"{ADDENDUM}/suppressor/cells.jsonl"}
LABEL = records.LABEL
SEAL_OF_VERSION_1 = "bbea9c4d8c3cad00"
# Everything that a unit of the addendum collects lies below this stage of the results root, beside w1.
STAGE = "a1"
ENTRIES = "held_out"
# The stage adapters that this tool holds itself: the sealed stage tool holds none for the arms of the suppressor.
OWN_ADAPTERS = ("neuralmti",)
RUNS = "results/runs"
DATA_ROOT = "data/episodes"
PROBE_RECORD = "probe.json"
PARITY_FILE = "parity.json"
SUMMARY_FILE = "summary.json"
ROWS_FILE = "rows.json"
ACCEPTING = ("ACCEPTED", "BUILD ACCEPTED")
# The stages of the job of I-19 that a stage of the held-out unit calls as they are, and the two that it holds itself.
COPIED_STAGE, ROWS_STAGE = "points", "rows"
# A stage of the held-out unit that the job of I-19 does not have: the probe of the map behind the network, on the
# held-out traces of the unit, behind the freeze.
MAP_STAGE, MAP_FILE = "map", "map.json"


class AddendumError(ValueError):
    """The addendum cannot be planned, frozen or launched as asked. The message says why, with the rule."""


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="ascii")
    return path


def write_once(path, value):
    if Path(path).exists():
        raise AddendumError(f"{path} already exists. Evidence is never overwritten.")
    return write_json(path, value)


def shown(path, root=ROOT):
    try:
        return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def load_lists(path):
    """The lists of the addendum, under the sealed checker of lists. A file that it refuses is refused here with the
    rule that it named."""
    try:
        lists = cp.load_json(path)
        counts = cp.check_lists(lists)
    except cp.CampaignError as error:
        raise AddendumError(f"the sealed checker of lists refuses {path}: {error}") from None
    return lists, counts


def load_cells(path, families, suppressor=None):
    """The cells of one step of the addendum: ws-addendum-cell/v1 lines, each under the label addendum.

    A line has the fields of ws-cell/v1. One that names only what the sealed checker of a cell
    knows is checked by it, as a cell of protocol W is. A cell of F15 is at the third cell
    profile, which the sealed registry does not hold, and is checked by the module of I-19 with
    the study of that step, which suppressor gives.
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
        if cell.get("family") == sp.FAMILY:
            if suppressor is None:
                raise AddendumError(f"line {number} of {path} is a cell of {sp.FAMILY}, which is held to the study of "
                                    f"{sp.INDEX}: the call names none")
            try:
                sp.check_cell_line(cell, suppressor)
            except sp.SuppressorError as error:
                raise AddendumError(f"the checker of {sp.FAMILY} refuses a line of {path}: {error}") from None
        else:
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


def seal_of_version_1(root=ROOT):
    seal = seal_of(root)
    if not seal.startswith(SEAL_OF_VERSION_1):
        raise AddendumError(f"the seal of the protocol is {seal[:16]}, and that of version 1 is {SEAL_OF_VERSION_1}: a file "
                            "that version 1 holds by hash changed")
    return seal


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


def load_study(root=ROOT):
    """The declared study of I-20, under its checker."""
    path = Path(root) / STUDY_FILE
    try:
        return ad.check_study(cp.load_json(path))
    except (ad.AddendumRecordError, cp.CampaignError) as error:
        raise AddendumError(f"the declared study {STUDY_FILE} is refused: {error}") from None


def suppressor_study(root, study):
    path = Path(root) / study["steps"]["I-19"]["study"]
    try:
        return sp.check_study(cp.load_json(path))
    except (sp.SuppressorError, cp.CampaignError) as error:
        raise AddendumError(f"the study of {sp.INDEX}, {shown(path, root)}, is refused: {error}") from None


def all_cells(root, study=None):
    """The cells of both steps as the tree holds them: {index: [cells]}. A file that is absent has no cells."""
    root = Path(root)
    families = ws.families_of(ws.Records(root / RECORDS).protocol)
    suppressor = None if study is None else suppressor_study(root, study)
    return {index: load_cells(root / path, families, suppressor) if (root / path).is_file() else None
            for index, path in sorted(CELL_FILES.items())}


def frozen_record(root=ROOT):
    """The frozen record under its own checker, with every file that it holds by hash as it holds it.

    A record whose seal is not the one it names is no freeze, and a study, a cell file or the
    lists with another hash than the freeze holds would be a second addendum behind the first:
    both are refused. A changed tool is said by bound_tools and refuses nothing here, since a
    fault that a run shows is repaired where the freeze stands.
    """
    root, record = Path(root), require_frozen(root)
    try:
        ad.check_record(record)
    except ad.AddendumRecordError as error:
        raise AddendumError(f"{RECORD_FILE} is refused: {error}") from None
    held = [(record["study"]["path"], record["study"]["sha256"]), (record["lists"]["path"], record["lists"]["sha256"])] \
        + [(item["path"], item["sha256"]) for item in record["cells"].values()]
    for name, sha256 in held:
        if not (root / name).is_file() or cp.file_sha256(root / name) != sha256:
            raise AddendumError(f"{name} does not have the hash that the frozen record of the addendum holds, "
                                f"{sha256[:16]}: nothing enters the addendum behind its freeze (rule 3 of the plan)")
    return record


def bound_tools(root, record):
    """The tools of the step whose hash is no longer the one that the freeze holds, by name."""
    return sorted(name for name, sha256 in record["tools"].items()
                  if not (Path(root) / name).is_file() or cp.file_sha256(Path(root) / name) != sha256)


def tree_commit(root):
    """The commit of the tree, or None where it holds no Git metadata."""
    import subprocess

    try:
        found = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False,
                               timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return found.stdout.strip() or None


def stage_tables():
    """The adapters that the sealed stage tool holds, by the kind of a step."""
    import ws_stage

    return {"stage": set(ws_stage.STAGES), "decide": set(ws_stage.DECIDERS)}


def resolve_unit(unit, lists, cells, campaign_lists, tables, root=ROOT):
    """One unit against the stage tool, the kept jobs and the cells: what a launch would read, as lines.

    A unit that names an adapter that neither the stage tool nor this tool holds, a kept job of
    the campaign that its lists do not hold under the same directory, a filter that is no entry
    of the adapter, or a cell that no step of the addendum planned, is refused. A kept job of
    a step of the addendum itself is named by these lists alone.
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
        own = theirs is None and job.get("index") in ad.STEPS
        if not own and (theirs is None or theirs["directory"] != job["directory"]):
            raise AddendumError(f"the unit {unit['id']} reads the kept job {name} at {job['directory']}, and the lists of "
                                "the campaign do not hold it there: a kept job is named by the directory that those lists "
                                "hold (rule 59)")
        present = (root / job["directory"] / job["record"]).is_file()
        said.append(f"kept job of {job['index']}: {job['directory']} " + ("present" if present else "absent on this host")
                    + (", a kept job of the addendum itself" if own else ""))
    for name in unit["inputs"].get("files") or []:
        if not (root / name).is_file():
            raise AddendumError(f"the unit {unit['id']} reads {name}, which this tree does not hold")
    for number, step in enumerate(unit["steps"], 1):
        table = tables.get(step["kind"])
        own = step["kind"] == "stage" and step.get("adapter") in OWN_ADAPTERS
        if table is None or (step.get("adapter") not in table and not own):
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
        if own:
            import run_srs_suppressor as tool

            unknown = [name for name in step.get("stages") or [] if name not in tool.RUNNERS and name != MAP_STAGE]
            if unknown or not step.get("stages"):
                raise AddendumError(f"step {number} of the unit {unit['id']} names the stage {(unknown or [None])[0]!r}, "
                                    f"which is no stage of the job of {sp.INDEX}")
            said.append(f"step {number}, stage {step['adapter']} at {step['cell']}: " + ", ".join(step["stages"])
                        + (f", by the probe of the map, with its declared runs, on the traces of the group {ENTRIES}"
                           if step["stages"] == [MAP_STAGE] else
                           f", by the functions of the job of {sp.INDEX} on the group {ENTRIES}"))
        elif step["kind"] == "stage" and step["adapter"] == "framework_replay":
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


def launch_words(unit, step, host_dir, seal, python="python", lists=LISTS_FILE, host_held=False):
    """The command of one step of a unit as a launch gives it, as words: to the sealed stage tool, or to this tool
    where the step names an adapter of its own."""
    job, described = str(Path(host_dir) / "units" / unit["id"] / "job"), unit["steps"][step - 1]
    if described["kind"] == "stage" and described.get("adapter") in OWN_ADAPTERS:
        return [python, "scripts/ws_addendum.py", "stage", "--unit", unit["id"], "--step", str(step), "--job", job] \
            + (["--host-held"] if host_held else []) + ["--entries", ENTRIES, "--protocol", seal[:16]]
    return [python, "scripts/ws_stage.py", "--lists", str(lists), "--unit", unit["id"], "--step", str(step), "--job", job,
            "--units", str(Path(host_dir) / "units"), "--entries", ENTRIES, "--protocol", seal[:16]]


def plan(root=ROOT, say=print, host=None):
    """Hold the lists, the cells and the declared study to their checkers and resolve every unit. Returns the counts."""
    root = Path(root)
    seal = seal_of_version_1(root)
    say(f"  seal: the protocol of this tree has the seal of version 1, {seal[:16]}, formed again from its records")
    lists, counts = load_lists(root / LISTS_FILE)
    say(f"  lists: {LISTS_FILE} passes the sealed checker of lists: {counts['units']} unit(s), "
        f"{counts['by_list']['dataset']['built']} built of the dataset list")
    study = load_study(root) if (root / STUDY_FILE).is_file() else None
    if study is not None:
        say(f"  study: {STUDY_FILE} passes its checker: {len(study['expectations'])} expectations, each with the "
            f"criterion that a held-out row is read against, and the question that is handed on, on the axes "
            + " and ".join(study["question"]["axes"]))
    cells = []
    for index, found in all_cells(root, study).items():
        if found is None:
            say(f"  cells of {index}: {CELL_FILES[index]} is not in this tree yet")
            continue
        cells += found
        say(f"  cells of {index}: {len(found)} lines of {CELL_FILES[index]}, each under the label {LABEL} and under the "
            + ("sealed checker of a cell" if index == "I-18" else f"checker of {sp.FAMILY} with the study of {index}"))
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
    return {"units": counts["units"], "cells": len(cells), "frozen": frozen, "seal": seal,
            "expectations": 0 if study is None else len(study["expectations"])}


# ---------------------------------------------------------------- what the freeze reads
def started(root, results=None):
    """What a unit of the addendum left on this host before a freeze: (lines of its campaign, its job directories)."""
    stage = (Path(results) if results else Path(root) / cp.RESULTS_ROOT) / STAGE
    lines = sum(len(cp.read_lines(path)) for path in sorted(stage.glob(f"hosts/*/{cp.CAMPAIGN_FILE}")))
    jobs = sorted(shown(path, root) for path in stage.glob("hosts/*/units/*/job") if not path.is_symlink())
    return lines, jobs


def sealed_ok(record):
    return isinstance(record, dict) and record.get("sha256") == cp.sha256_of(
        {key: value for key, value in record.items() if key != "sha256"})


def accepted_of(root, study, lists, runs=None):
    """The run that accepted each step of stage R1 and the kept job that it left, or a refusal.

    A step is accepted where a gate of it ended with its verdict and no failed line, and where
    the record of its job is on this host. The gate of a quick check accepts nothing.
    """
    root, made = Path(root), {}
    runs = Path(runs) if runs else root / RUNS
    for index, step in study["steps"].items():
        found = []
        for path in sorted(runs.glob(f"{step['gate']}-*/gate.json")):
            gate = cp.load_json(path)
            # The gate names its step by its index, I-18, and its run by the short form of it, i18.
            if gate.get("step") in (index, step["gate"]) and gate.get("mode") == "accept" \
                    and gate.get("verdict") in ACCEPTING \
                    and not (gate.get("counts") or {}).get("FAIL"):
                found.append((str(gate.get("began_utc")), path, gate))
        if not found:
            raise AddendumError(f"the step {index} is not accepted on this host: {shown(runs, root)} holds no gate of "
                                f"{step['gate']} that ended with " + " or ".join(ACCEPTING) + ". The freeze is refused "
                                f"where a step of R1 is not accepted: make accept-{step['gate']}")
        _, path, gate = found[-1]
        kept = lists["kept"][step["kept"]]
        record = root / kept["directory"] / step["record"]
        if not record.is_file():
            raise AddendumError(f"the kept job of {index}, {kept['directory']}, holds no {step['record']} on this host: "
                                "the addendum is frozen on the host that holds both jobs")
        made[index] = {"gate": gate["run_id"], "verdict": gate["verdict"], "began_utc": gate.get("began_utc"),
                       "counts": gate.get("counts"), "gate_record_sha256": cp.file_sha256(path),
                       "job": kept["directory"], "record": step["record"], "record_sha256": cp.file_sha256(record),
                       "plan_sha256_16": kept["plan_sha256_16"]}
    return made


def model_hashes(files):
    return {name: (value if isinstance(value, str) else value["sha256"]) for name, value in files.items()}


def version_1_points(root, study, places, carried_by_seed):
    """The point of each filter of version 1 of its own, from its validation scores in the dataset of version 1.

    The rule and the frozen artifact are those of I-18: the CNN that was fitted on the pilot
    least squares, read on the filtered estimate, and the threshold of the rule of the study on
    the validation negatives of the same filter. No held-out score is read. Returns (the
    points, the thresholds that the paper's rows of the second receiver are read at).
    """
    import ws_records as rec

    held, target = study["filter"], study["filter"]["points"]["target"]
    try:
        site = rec.Site(root, places.get("results"), places.get("runs"), places.get("data"))
        site.lists = dict(site.lists, units=[unit for unit in site.lists["units"]
                                             if unit["id"] == held["version_1"]["unit"]])
        rows = rec.Rows(site, groups=(ad.POINT_GROUP,))
    except rec.RecordError as error:
        raise AddendumError(f"the dataset of version 1 cannot be read on this host: {error}") from None
    own, paper = held["artifacts"]["own_point"], held["artifacts"]["version_1"]
    points, of_the_paper = {}, {}
    for name in held["version_1"]["filters"]:
        found = rows.find(unit=held["version_1"]["unit"], adapter="cnn", label=name, arm=own["arm"],
                          group=ad.POINT_GROUP, trained_on=own["trained_on"], support="pilot_support")
        if not found:
            raise AddendumError(f"the dataset of version 1 holds no validation scores of {name} on this host, under "
                                f"{shown(site.stage, root)}: the point of a filter of version 1 is formed from them "
                                "before the freeze, on the host that holds the collection. "
                                + "; ".join(rows.problems[:2]))
        for row in found:
            seed = f"seed-{row.get('seed')}"
            scored = [(score, label) for score, label in zip(row.scores, row.labels) if score is not None]
            artifact = {"seed": seed, "id": row.id, "sha256": row.artifact.get("sha256")}
            if seed in carried_by_seed and carried_by_seed[seed]["artifact"] != row.id:
                raise AddendumError(f"the frozen artifact of {seed} is {row.id} in the dataset of version 1 and "
                                    f"{carried_by_seed[seed]['artifact']} in the job of I-18: the points of the filters "
                                    "are those of one artifact")
            points.setdefault(name, {})[seed] = records.check_point(records.own_point(
                name, artifact, [score for score, _ in scored], [label for _, label in scored], ad.POINT_GROUP, name,
                target), name)
    for row in rows.find(unit=held["version_1"]["unit"], adapter="cnn", label=held["default"], arm=paper["arm"],
                         group=ad.POINT_GROUP, trained_on=paper["trained_on"], support="pilot_support"):
        of_the_paper[f"seed-{row.get('seed')}"] = {"logit": row.threshold, "artifact": row.id,
                                                   "sha256": row.artifact.get("sha256")}
    if not of_the_paper:
        raise AddendumError("the dataset of version 1 holds no validation row of the artifact that the paper reads on "
                            "the filtered estimate: " + "; ".join(rows.problems[:2]))
    return points, of_the_paper


def filter_part(root, study, lists, places):
    """What the freeze holds of I-18: the entries with their fits and engines, the points, and the timed pair."""
    root, held = Path(root), study["filter"]
    kept = lists["kept"][study["steps"]["I-18"]["kept"]]
    path = root / kept["directory"] / study["steps"]["I-18"]["record"]
    run = cp.load_json(path)
    if run.get("schema") != records.RUN_SCHEMA or not sealed_ok(run):
        raise AddendumError(f"{shown(path, root)} is no {records.RUN_SCHEMA} record with the hash that it names")
    passed = [name for name in run["entries_with_a_row"]]
    if not passed:
        raise AddendumError(f"{shown(path, root)} holds no entry with a row: there is nothing of I-18 to freeze")
    entries, by_filter = {}, {}
    for engine in run.get("engines") or []:
        by_filter.setdefault(engine.get("channel_filter"), []).append(engine)
    for name in passed:
        fit = run["fits"].get(name)
        recipe, seed_of_fit = records.ENTRIES.get(name, ("released", "nvidia"))
        if fit is None:
            raise AddendumError(f"{shown(path, root)} holds a row of {name} and no fit of it")
        entries[name] = {"recipe": recipe, "fit": seed_of_fit, "model": model_hashes(fit["model"]),
                         "record_sha256": fit["record_sha256"], "gain": fit["gain"], "host": fit["host"],
                         "epochs": fit["epochs"], "steps": fit["steps"], "model_epoch": fit["model_epoch"],
                         "converged": fit["converged"], "dmrs_route": fit["dmrs_route"],
                         "channels": fit["channels"], "engines": by_filter.get(name, []),
                         "proof_passed": bool((run["proof"].get(name) or {}).get("passed"))}
        if not entries[name]["proof_passed"]:
            raise AddendumError(f"the entry {name} has a row and did not pass its proof: no run of a product counts "
                                "before its proof")
    points, carried, validation, by_seed = {}, {}, {}, {}
    for name in passed:
        points[name] = {seed: records.check_point(point, name) for seed, point in sorted(run["points"][name].items())}
    for row in run["rows"]:
        name, seed = row["channel_filter"], row["artifact"]["seed"]
        if name not in entries or row["at_version_1"] is None:
            continue
        item = {"logit": float(row["at_version_1"]["threshold"]), "artifact": row["artifact"]["id"],
                "sha256": row["artifact"]["sha256"]}
        carried.setdefault(name, {})[seed] = item
        by_seed[seed] = item
        validation.setdefault(name, {})[seed] = {"windows": row["windows"], "at_the_carried_threshold": row["at_version_1"],
                                                 "at_own_point": row["at_own_point"],
                                                 "area_under_curve": row["area_under_curve"]}
    of_version_1, of_the_paper = version_1_points(root, study, places, by_seed)
    try:
        pair = ad.timed_summary(run.get("timed_pair"))
    except (KeyError, TypeError, StopIteration) as error:
        pair = {"status": "unreadable", "reason": f"the timed pair of the record is not read: {error!r}"}
    return {"cell": held["cell"], "default": held["default"], "entries": entries, "points": points,
            "points_of_version_1": of_version_1, "carried": carried,
            "carried_of_version_1": {name: dict(sorted(by_seed.items())) for name in held["version_1"]["filters"]},
            "thresholds_of_the_paper": of_the_paper, "artifacts": held["artifacts"], "points_rule": held["points"],
            "validation": validation, "radio_on_validation": run.get("radio"), "timed_pair": pair,
            "captures": run.get("captures"), "framework_commit": (run.get("framework") or {}).get("commit"),
            "job": {"directory": kept["directory"], "record": study["steps"]["I-18"]["record"],
                    "sha256": run["sha256"], "file_sha256": cp.file_sha256(path), "plan_sha256": run["plan_sha256"]},
            "parity": dict(held["parity"], tolerances=lists["tolerances"])}, entries


def suppressor_part(root, study, lists, cells_sha256):
    """What the freeze holds of I-19: the checkpoint, the profile, the set, the study and the frozen points."""
    root = Path(root)
    step = study["steps"]["I-19"]
    kept = lists["kept"][step["kept"]]
    job = root / kept["directory"]
    record = cp.load_json(job / step["record"])
    try:
        sp.check_record(record)
        points = sp.check_points(cp.load_json(job / "points.json"), record["checkpoint"]["weights"]["sha256"])
    except (sp.SuppressorError, cp.CampaignError) as error:
        raise AddendumError(f"the kept job of {sp.INDEX}, {kept['directory']}, is refused: {error}") from None
    if points["sha256"] != record["points"]["sha256"]:
        raise AddendumError(f"points.json of {kept['directory']} is not the record of the points that "
                            f"{step['record']} holds")
    if record["planned_cells"]["sha256"] != cells_sha256:
        raise AddendumError(f"the cells of {sp.FAMILY} in the tree are not those that the job of {sp.INDEX} planned: "
                            f"{cells_sha256[:16]} and {record['planned_cells']['sha256'][:16]}")
    sup_study = suppressor_study(root, study)
    weights = record["checkpoint"]["weights"]
    rows = {row["id"]: {"state": row["state"], "reason": row["reason"], "role": row["role"], "group": row["group"],
                        "detection": row["detection"], "operating_point": row["operating_point"]}
            for row in record["rows"]}
    return {"cell": record["cell"]["name"], "short": record["cell"]["short"],
            "profile_sha256": record["cell"]["profile_sha256"],
            "checkpoint": {"sha256": weights["sha256"], "revision": weights["revision"], "file": weights["file"],
                           "early_access": True, "trained_on": record["checkpoint"]["trained_on"],
                           "record": sup_study["checkpoint"]["record"],
                           "record_sha256": cp.file_sha256(root / sup_study["checkpoint"]["record"])},
            "set": {"id": record["set"]["set_id"], "manifest_sha256": record["set"]["manifest_sha256"],
                    "config_sha256": record["set"]["config_sha256"], "entries": record["set"]["entries"]},
            "study": {"path": step["study"], "sha256": cp.file_sha256(root / step["study"])},
            "impairments": {"function": sup_study["impairments"]["function"], "seed": sup_study["impairments"]["seed"]},
            "sdk": {"commit": record["sdk"]["commit"], "version": record["sdk"]["version"]},
            "points": points, "validation_rows": rows, "pair_of_record": record["pair_of_record"],
            "example": {"state": record["example"]["state"], "reason": record["example"]["reason"]},
            "adapted": record.get("adapted"), "plan_sha256": record["plan_sha256"],
            "job": {"directory": kept["directory"], "record": step["record"],
                    "file_sha256": cp.file_sha256(job / step["record"])}}


def find_probe(root, named=None, runs=None):
    """The record of the probe of the map that a freeze binds: the one that is named, or the last that a host wrote."""
    root = Path(root)
    runs = Path(runs) if runs else root / RUNS
    if named:
        path = Path(named) / PROBE_RECORD if Path(named).is_dir() else Path(named)
        found = [path] if path.is_file() else []
    else:
        found = sorted(runs.glob(f"i20-probe-*/{PROBE_RECORD}"), key=lambda item: item.stat().st_mtime)
    if not found:
        return None, None
    return found[-1], cp.load_json(found[-1])


def blocked_of(study, comparisons, filter_held, suppressor):
    """Every blocked cell of the addendum at its freeze, each with what a run showed."""
    made = [{"id": item["id"], "of": "comparison", "reason": item["reason"]} for item in comparisons
            if item["state"] == "blocked"]
    made += [{"id": name, "of": "row of F15", "reason": row["reason"]}
             for name, row in sorted(suppressor["validation_rows"].items()) if row["state"] == "blocked"]
    if filter_held["timed_pair"].get("status") != "executed":
        made.append({"id": "timed-pair", "of": "the timed pair of I-18",
                     "reason": str(filter_held["timed_pair"].get("reason") or filter_held["timed_pair"].get("status"))})
    if suppressor["example"]["state"] != "decided" and suppressor["example"]["reason"]:
        made.append({"id": "release-example", "of": "the release on its own example",
                     "reason": suppressor["example"]["reason"]})
    if records.RELEASED not in filter_held["entries"]:
        made.append({"id": records.RELEASED, "of": "a model of NVIDIA for the fourth filter",
                     "reason": "no model was supplied and proven before the freeze: it is out of the addendum"})
    adapted = (suppressor.get("adapted") or {}).get("arm") or "svd_neural_mti_adapted"
    if not any(adapted in name for name in suppressor["validation_rows"]):
        made.append({"id": adapted, "of": "a checkpoint adapted by the tools of the pin",
                     "reason": f"the kept job of {sp.INDEX} holds no row of an adapted checkpoint, so none passed its "
                               "preflight before the freeze: it is out of the addendum"})
    return made


def freeze(root=ROOT, by=None, say=print, probe=None, without_probe=False, places=None, utc=None, commit=None,
           dry=False):
    """Freeze the addendum: write its record once. Returns the record.

    places gives the results, the runs and the data where they are not those of the tree. A
    freeze reads validation rows and records of build steps alone. With dry the record is
    formed, checked and not written: the quick check of the step says what a freeze would hold.
    """
    root, places = Path(root), dict(places or {})
    seal = seal_of_version_1(root)
    study = load_study(root)
    lists, _ = load_lists(root / study["lists"])
    lines, jobs = started(root, places.get("results"))
    refusal = ad.freeze_refusal((root / RECORD_FILE).exists(), lines, jobs)
    if refusal:
        raise AddendumError(refusal)
    cells = all_cells(root, study)
    missing = [index for index, found in cells.items() if found is None]
    if missing:
        raise AddendumError(f"the cells of {missing[0]}, {CELL_FILES[missing[0]]}, are not in this tree")
    campaign_lists = cp.load_json(root / RECORDS / cp.LISTS_FILE)
    every = [cell for found in cells.values() for cell in found]
    for unit in lists["units"]:
        resolve_unit(unit, lists, every, campaign_lists, stage_tables(), root)
    accepted = accepted_of(root, study, lists, places.get("runs"))
    held, entries = filter_part(root, study, lists, places)
    suppressor = suppressor_part(root, study, lists, cp.file_sha256(root / CELL_FILES["I-19"]))
    try:
        comparisons = ad.comparisons_of(study, {name: (item["recipe"], item["fit"]) for name, item in entries.items()},
                                        suppressor["points"])
    except (ad.AddendumRecordError, KeyError) as error:
        raise AddendumError(f"the comparisons of the addendum cannot be formed: {error}") from None
    path, found = find_probe(root, probe, places.get("runs"))
    if found is None and not without_probe:
        raise AddendumError("the probe of the map behind the network was not run on this host: python "
                            "scripts/ws_addendum.py probe, before the freeze. A freeze --without-probe leaves the cause "
                            "of the null of the suppressor not established, and the record says so: the probe cannot be "
                            "run behind the freeze")
    bound = None
    if found is not None and not without_probe:
        try:
            ad.check_probe(found, suppressor["checkpoint"]["sha256"])
        except ad.AddendumRecordError as error:
            raise AddendumError(f"the probe {shown(path, root)} is refused: {error}") from None
        if found["points_sha256"] != suppressor["points"]["sha256"]:
            raise AddendumError(f"the probe {shown(path, root)} read the traces of another job than the kept one")
        declared = study["suppressor"]["probe"]
        if sorted(found["runs"]) != sorted(item["id"] for item in declared["runs"]) \
                or found.get("blank_below_db") != declared["blank_below_db"]:
            raise AddendumError(f"the probe {shown(path, root)} is not the probe that the study declares: its runs are "
                                + ", ".join(sorted(found["runs"])) + ". Run it again: python scripts/ws_addendum.py probe")
        bound = {"record": shown(path, root), "sha256": found["sha256"], "file_sha256": cp.file_sha256(path),
                 # The study may gain an expectation between the probe and the freeze, from what the probe showed: the
                 # probe says which study it was run under, and the freeze holds the one that it is frozen under.
                 "study_sha256_at_the_probe": found.get("study_sha256"),
                 "map_probe_sha256": found.get("map_probe_sha256"),
                 "group": found["group"], "region": found["region"], "separation": found["separation"],
                 "not_varied": found["not_varied"],
                 "runs": {name: {key: run.get(key) for key in ("state", "reason", "flags", "readings", "intervals",
                                                               "skipped_by_the_application", "detector",
                                                               "strongest_cell", "network", "separation")}
                          for name, run in found["runs"].items()}}
    tools = {}
    for name in study["tools"]:
        if not (root / name).is_file():
            raise AddendumError(f"the tool {name} of the declared study is not in this tree")
        tools[name] = cp.file_sha256(root / name)
    protocol = ws.Records(root / RECORDS).protocol
    if bound is not None:
        bound["separation_with_intervals"] = probe_intervals(path, found, dict(protocol["resampling"]), root)
    body = {
        "protocol": {"protocol": protocol["protocol"], "version": protocol["version"]}, "protocol_seal": seal,
        "grading_group": study["grading_group"],
        "study": {"path": STUDY_FILE, "sha256": cp.file_sha256(root / STUDY_FILE),
                  "expectations": [item["id"] for item in study["expectations"]]},
        "steps": list(ad.STEPS), "accepted": accepted,
        "cells": {index: {"path": CELL_FILES[index], "sha256": cp.file_sha256(root / CELL_FILES[index]),
                          "lines": len(found_)} for index, found_ in cells.items()},
        "lists": {"path": study["lists"], "sha256": cp.file_sha256(root / study["lists"]),
                  "units": [unit["id"] for unit in lists["units"]]},
        "filter": held, "suppressor": suppressor, "comparisons": comparisons,
        "decision": dict(study["decision"], resampling_of_the_protocol=dict(protocol["resampling"])),
        "blocked": blocked_of(study, comparisons, held, suppressor),
        "probe": bound, "tools": tools, "not_in": list(study["not_in"])}
    try:
        record = ad.record_of(body, by or "", utc or utc_now(), commit)
    except ad.AddendumRecordError as error:
        raise AddendumError(str(error)) from None
    if dry:
        return record
    write_once(root / RECORD_FILE, record)
    say(f"  frozen: {RECORD_FILE} with the seal {record['seal']['sha256'][:16]}, behind the seal {seal[:16]} of version 1, "
        f"by {record['frozen_by']}")
    say(f"  the trained filter: {len(entries)} entries, " + ", ".join(sorted(entries)) + "; a point of its own for each "
        f"and for {len(held['points_of_version_1'])} filters of version 1, each on validation negatives; the timed pair "
        f"is {held['timed_pair'].get('status')}")
    said = []
    for condition in sp.CONDITIONS:
        for arm in sp.ARMS:
            item = suppressor["points"]["conditions"][condition][arm]
            said.append(f"{condition} {arm}: " + (f"cfar.pfa {item['pfa']}" if item["state"] == "decided" else "blocked"))
    say("  the suppressor: checkpoint " + suppressor["checkpoint"]["sha256"][:16] + "; " + "; ".join(said))
    say(f"  {len(comparisons)} comparisons, {sum(item['state'] == 'blocked' for item in comparisons)} of them blocked; "
        f"{len(body['blocked'])} blocked cells; {len(tools)} tools by hash; the probe of the map is "
        + ("bound by hash" if bound else "not in the addendum"))
    return record


# ---------------------------------------------------------------- the probe of the map behind the network
def probe_intervals(path, found, sampling, root):
    """The separation that the probe states, with its intervals: formed by the freeze from the lines that the probe
    left beside its record, by the rule and the resampling that the reduction uses on the held-out lines.

    A run whose lines are not on this host is left out, and None is returned where no run has
    them: the record of the probe then stands with its areas alone. Lines that do not form the
    areas of the record are those of another probe, and the freeze stops.
    """
    made = {}
    for name, run in sorted(found["runs"].items()):
        file = Path(path).parent / f"{name}.lines.jsonl"
        if run["state"] != "ran" or not file.is_file():
            continue
        lines = [json.loads(line) for line in file.read_text(encoding="ascii").splitlines() if line.strip()]
        formed = {condition: ad.map_separation([line for line in lines if line["condition"] == condition], sampling)
                  for condition in sorted({line["condition"] for line in lines})}
        for condition, part in formed.items():
            for key in ("before_the_network", "behind_the_network"):
                stated = ((run.get("separation") or {}).get(condition) or {}).get(key) or {}
                if len(lines) != run["intervals"] or stated.get("area_under_curve") != part[key]["area_under_curve"]:
                    raise AddendumError(f"{shown(file, root)} holds other lines than the record of the probe was formed "
                                        f"from: {len(lines)} lines for {run['intervals']} decided intervals, or another "
                                        f"area under {condition}, {key}")
        made[name] = {"lines": shown(file, root), "lines_sha256": cp.file_sha256(file), "separation": formed}
    return made or None


def region_of(sup_study, carrier_hz):
    """The search region of the study of I-19 on the axes of the SDK: path lengths from zero to the path of its delay
    bound, and range rates within its Doppler bound."""
    return {"path_m": [0.0, sp.SPEED_OF_LIGHT_M_S * sup_study["search_region"]["delay_bound_ns"] * 1e-9],
            "range_rate_mps": sp.SPEED_OF_LIGHT_M_S * sup_study["search_region"]["doppler_bound_hz"] / carrier_hz}


def probe_parts(tool, work, sup_study, declared, region, out, root, say, named="probe"):
    """The launches of the probe on the traces of one job, and what each run found: (runs, the lines of each run).

    work is the job whose traces are read: the kept job of I-19 before the freeze, on validation
    entries, and the job of the held-out unit behind it. A launch that has its record is read and
    never made twice. The caller holds the host.
    """
    baseline_tool, arm, runs, levels = tool.baseline_tool, sp.ARMS[1], {}, {}
    for item in declared["runs"]:
        flags = [str(word) for word in tool.flags_of(work, arm)] + list(item["flags"])
        parts, reason = {}, None
        for condition in declared["conditions"]:
            for case in declared["cases"]:
                name = f"{item['id']}/{condition}/{case}"
                where = out / item["id"] / condition / case
                if not (where / "run.json").is_file():
                    if where.exists():
                        shutil.rmtree(where)
                    where.mkdir(parents=True)
                    argv = [str(word) for word in tool.common_arguments(work, tool.trace_name(condition, case))] \
                        + flags + ["--device", sup_study["run"]["device"], "-o", str(where / "out")]
                    write_json(where / "request.json", {"schema": "suppressor-map-probe-request/v1", "name": name,
                                                        "argv": argv, "region": region})
                    command = [work.sdk.python, "-I", work.sdk.adapter / "map_probe.py", "--request",
                               where / "request.json", "--output", where / "run.partial.json"]
                    status, last = tool.launch(command, where / "probe.log", work.sdk.study["timeout_s"],
                                               baseline_tool.sdk_env(), cwd=where)
                    if status != 0 or not (where / "run.partial.json").is_file():
                        reason = (f"the probe ended with status {status} on {name}: {last} "
                                  f"({shown(where / 'probe.log', root)})")
                        break
                    (where / "run.partial.json").rename(where / "run.json")
                made = cp.load_json(where / "run.json")
                if made.get("observer_faults"):
                    reason = f"an observer of the probe met a fault on {name}: {made['observer_faults'][0]}"
                    break
                try:
                    parts[(condition, case)] = ad.probe_run(made["intervals"], work.members(case), work.cadence,
                                                            declared["blank_below_db"])
                except ad.AddendumRecordError as error:
                    reason = f"{name}: {error}"
                    break
                parts[(condition, case)]["results"] = made.get("results")
                parts[(condition, case)]["software"] = made.get("software")
            if reason:
                break
        if reason:
            runs[item["id"]] = {"state": "blocked", "reason": reason, "flags": flags, "what": item["what"]}
            say(f"  {named} {item['id']}: blocked: {cp.printable(reason, 300)}")
            continue
        readings = {name: sum(part["readings"][name] for part in parts.values()) for name in ad.PROBE_READINGS}
        lines = [dict(line, condition=condition) for (condition, _), part in sorted(parts.items())
                 for line in part["lines"]]
        first = next(iter(parts.values()))
        separation = {}
        for condition in declared["conditions"]:
            mine = [line for line in lines if line["condition"] == condition]
            separation[condition] = {
                key: ad.probe_separation([line[field] for line in mine if line["label"]],
                                         [line[field] for line in mine if not line["label"]])
                for key, field in (("before_the_network", "region_before_db"), ("behind_the_network", "region_after_db"))}
        paths = [line["strongest_cell_of_the_detector"]["path_m"] for line in lines
                 if line["strongest_cell_of_the_detector"]]
        runs[item["id"]] = {
            "state": "ran", "reason": None, "flags": flags, "what": item["what"],
            "intervals": sum(part["intervals"] for part in parts.values()), "readings": readings,
            "skipped_by_the_application": sum(part["skipped_by_the_application"] for part in parts.values()),
            "detector": dict(first["detector"], same_in_every_interval=all(
                part["detector"]["same_in_every_interval"] and part["detector"]["evaluated_range_bins"]
                == first["detector"]["evaluated_range_bins"] for part in parts.values())),
            "strongest_cell": {"evaluated": sum(part["strongest_cell"]["evaluated"] for part in parts.values()),
                               "of": sum(part["strongest_cell"]["of"] for part in parts.values()),
                               "path_m": [min(paths), sorted(paths)[len(paths) // 2], max(paths)] if paths else None},
            "network": {f"{condition}/{case}": part["network"] for (condition, case), part in sorted(parts.items())},
            "separation": separation,
            "by_part": {f"{condition}/{case}": {"intervals": part["intervals"], "readings": part["readings"],
                                                "results": part["results"]}
                        for (condition, case), part in sorted(parts.items())},
            "software": first["software"]}
        levels[item["id"]] = lines
        say(f"  {named} {item['id']}: " + ", ".join(f"{count} {name}" for name, count in readings.items() if count)
            + f" of {runs[item['id']]['intervals']} decided intervals; the detector evaluates "
            + ("no cell" if first["detector"]["evaluated_path_m"] is None else
               "path lengths of {:.1f} to {:.1f} m".format(*first["detector"]["evaluated_path_m"])))
    return runs, levels


def probe(root=ROOT, say=print, host_held=False, out=None, tool=None, quick=False, study_path=None, kept_dir=None):
    """The probe of the map on the validation traces of the kept job of I-19. Returns the record.

    The traces, the detection file and the checkpoint are those of the kept job, read and never
    written: the probe writes below a directory of its own. It is run before the freeze, and
    refused behind it.
    """
    root = Path(root)
    if (root / RECORD_FILE).exists():
        raise AddendumError("the addendum is frozen: the probe is a diagnostic of validation entries that is run before "
                            "the freeze and bound by it, and nothing enters the addendum behind it")
    study = load_study(root)
    declared = study["suppressor"]["probe"]
    if tool is None:
        import run_srs_suppressor as tool
    plan_, sup_study, protocol = tool.resolve(study_path, probe=quick)
    lists, _ = load_lists(root / study["lists"])
    kept = lists["kept"][study["steps"]["I-19"]["kept"]]
    job = Path(kept_dir) if kept_dir else root / kept["directory"]
    if not (job / "traces.json").is_file() or not (job / "points.json").is_file():
        raise AddendumError(f"the kept job of {sp.INDEX}, {shown(job, root)}, holds no traces on this host")
    known = cp.load_json(job / "job.json")["plan"]
    if known["sha256"] != plan_["sha256"]:
        raise AddendumError(f"{shown(job, root)} holds the job of the plan {known['sha256'][:16]}, and the study of the "
                            f"tree resolves to {plan_['sha256'][:16]}")
    work = tool.Job(plan_, sup_study, protocol, job, say)
    record, weights = work.checkpoint()
    points = sp.check_points(work.read("points"), record["weights"]["sha256"])
    region = region_of(sup_study, work.resource["carrier"]["carrier_hz"])
    request_of = {"plan_sha256": plan_["sha256"], "points_sha256": points["sha256"],
                  "checkpoint_sha256": record["weights"]["sha256"], "declared": declared, "region": region,
                  "map_probe_sha256": cp.file_sha256(work.sdk.adapter / "map_probe.py"),
                  "study_sha256": cp.file_sha256(root / STUDY_FILE)}
    out = Path(out) if out else root / RUNS / f"i20-probe-{cp.sha256_of(request_of)[:16]}"
    if (out / PROBE_RECORD).is_file():
        say(f"  probe: done ({shown(out / PROBE_RECORD, root)})")
        return cp.load_json(out / PROBE_RECORD)
    out.mkdir(parents=True, exist_ok=True)
    with tool.Host(out.name, host_held, out / f"lock-{utc_now().replace(':', '')}.log"):
        runs, levels = probe_parts(tool, work, sup_study, declared, region, out, root, say)
    for name, lines in levels.items():
        (out / f"{name}.lines.jsonl").write_text("".join(json.dumps(line, sort_keys=True) + "\n" for line in lines),
                                                 encoding="ascii")
    ran = [run for run in runs.values() if run["state"] == "ran"]
    made = {"schema": ad.PROBE_SCHEMA, "index": ad.INDEX, "label": LABEL, "graded": False, "group": ad.POINT_GROUP,
            "mode": plan_["mode"], "plan_sha256": plan_["sha256"], "points_sha256": points["sha256"],
            "checkpoint_sha256": record["weights"]["sha256"], "study_sha256": request_of["study_sha256"],
            "map_probe_sha256": request_of["map_probe_sha256"], "job": shown(job, root), "arm": sp.ARMS[1],
            "detection_file": points["detection_file"], "region": region, "cadence": work.cadence,
            "blank_below_db": declared["blank_below_db"], "runs": runs,
            "separation": ran[0]["separation"] if ran else None, "not_varied": declared["not_varied"],
            "read_at_the_pin": declared["read_at_the_pin"], "host": platform.node(), "utc": utc_now(),
            "what": "a diagnostic on validation entries, run before the freeze: no arm, no row and no result"}
    made["sha256"] = ad.sha256_of(made)
    ad.check_probe(made, record["weights"]["sha256"])
    write_once(out / PROBE_RECORD, made)
    say(f"  probe: {shown(out / PROBE_RECORD, root)} ({made['sha256'][:16]})")
    return made


# ---------------------------------------------------------------- the unit of the suppressor, on held-out entries
def held_out_plan(tool, study_path=None, quick=False, seal=None, unit=None):
    """The plan of the job of I-19 for the group held_out: its own plan, with the group, what it stands behind and a
    hash of its own. Returns (the plan, the plan of the validation job, the study, the protocol)."""
    plan_, study, protocol = tool.resolve(study_path, probe=quick)
    made = {key: value for key, value in plan_.items() if key != "sha256"}
    made.update(group=ENTRIES, campaign={"index": ad.INDEX, "unit": unit, "entries": ENTRIES, "protocol_seal": seal,
                                         "of_the_validation_plan": plan_["sha256"]})
    made["sha256"] = sp.sha256_of(made)
    return made, plan_, study, protocol


def facts_of(tool, work, validation, kept_rows):
    """What the rows of F15 are formed from, as ad.suppressor_rows reads it: the records that the stages left."""
    job, plan_ = work.directory, work.plan
    held = {stage: work.read(stage) for stage in ("set", "export", "traces", "shipped", "points", "detect", "oracle")}
    record, weights = work.checkpoint()
    return {"study": work.study, "cell": work.cell, "short": work.short, "set": held["set"]["set_id"],
            "cadence": work.cadence, "region": work.region, "antennas": work.resource["antennas"],
            "occasion_period_ns": plan_["cell"]["occasion_period_ns"], "export": held["export"],
            "traces": held["traces"], "shipped": held["shipped"], "points": held["points"], "detect": held["detect"],
            "oracle": held["oracle"], "checkpoint": record, "validation_rows": kept_rows,
            "sdk_commit": plan_["sdk"]["commit"],
            "flags": {arm: [str(word) for word in tool.flags_of(work, arm)] for arm in sp.ARMS},
            "records": {stage: {"file": tool.RECORDS[stage], "sha256": cp.file_sha256(job / tool.RECORDS[stage])}
                        for stage in ("shipped", "points", "detect", "oracle")},
            "validation": validation}


def stage_unit(root, args, say=print, tool=None, record=None):
    """One step of the unit of the suppressor, on the held-out entries: the stages that its step names.

    The stages are those of the job of I-19, called as they are with the group held_out. Two are
    held here: points, which copies the frozen record of the validation job byte for byte and
    searches nothing, and rows, which forms the rows from the decisions at the operating point
    of each validation row.
    """
    root = Path(root)
    if tool is None:
        import run_srs_suppressor as tool
    lists, _ = load_lists(Path(args.lists) if getattr(args, "lists", None) else root / LISTS_FILE)
    units = {unit["id"]: unit for unit in lists["units"]}
    if args.unit not in units or not 1 <= args.step <= len(units[args.unit]["steps"]):
        raise AddendumError(f"{args.unit!r} has no step {args.step} in the lists of the addendum")
    unit, step = units[args.unit], units[args.unit]["steps"][args.step - 1]
    if step["kind"] != "stage" or step.get("adapter") not in OWN_ADAPTERS:
        raise AddendumError(f"step {args.step} of {args.unit} is run by the sealed stage tool, and not by this one")
    if args.entries != ENTRIES:
        raise AddendumError(f"a unit of the addendum is run on the entries {ENTRIES}: its validation half is the kept job "
                            f"of {sp.INDEX}")
    seal = seal_of_version_1(root)
    if not args.protocol or len(args.protocol) < 16 or not seal.startswith(args.protocol.lower()):
        raise AddendumError("a step on held-out entries names the frozen protocol by its seal: --protocol")
    record = record if record is not None else frozen_record(root)
    protocol = ws.Records(root / RECORDS).protocol
    try:
        ws.name_protocol(seal)
        cp.check_entries(ENTRIES, protocol, seal)
        sp.check_group(ENTRIES, record)
    except (cp.CampaignError, sp.SuppressorError, ws.WorkshopError) as error:
        raise AddendumError(f"the unit {args.unit} is refused on held-out entries: {error}") from None
    quick = bool(getattr(args, "quick", False))
    held, validation_plan, study, _ = held_out_plan(tool, getattr(args, "study", None), quick, seal, unit["id"])
    kept = lists["kept"][step["kept"]]
    kept_dir = Path(args.kept) if getattr(args, "kept", None) else root / kept["directory"]
    validated = cp.load_json(kept_dir / kept["record"])
    frozen = record["suppressor"]
    if validated["plan_sha256"] != validation_plan["sha256"] or validated["points"]["sha256"] != frozen["points"]["sha256"]:
        raise AddendumError(f"{shown(kept_dir, root)} is not the job whose points the addendum froze, or the study of the "
                            f"tree resolves to another plan than its own: {validated['plan_sha256'][:16]} and "
                            f"{validation_plan['sha256'][:16]}, points {validated['points']['sha256'][:16]} and "
                            f"{frozen['points']['sha256'][:16]}")
    job = Path(args.job)
    job.mkdir(parents=True, exist_ok=True)
    if (job / "job.json").is_file():
        known = cp.load_json(job / "job.json").get("plan") or {}
        if known.get("sha256") != held["sha256"]:
            raise AddendumError(f"{shown(job, root)} holds the job of the plan {str(known.get('sha256'))[:16]}, and this "
                                f"plan is {held['sha256'][:16]}: what a unit collected is never written again")
    else:
        commit, changes = tool.tree_state()
        write_once(job / "job.json", {"schema": tool.JOB_SCHEMA, "plan": held, "created_utc": utc_now(),
                                      "host": platform.node(), "commit": commit, "tree_committed": not changes,
                                      "addendum_seal": record["seal"]["sha256"], "label": LABEL})
    work = tool.Job(held, study, protocol, job, say)
    checkpoint, _ = work.checkpoint()
    if checkpoint["weights"]["sha256"] != frozen["checkpoint"]["sha256"]:
        raise AddendumError("the checkpoint on this host is not the one that the addendum froze: a run with another file "
                            "is no arm")

    def record_of(stage):
        return job / {ROWS_STAGE: ROWS_FILE, MAP_STAGE: MAP_FILE}.get(stage, tool.RECORDS.get(stage, f"{stage}.json"))

    def one(stage):
        target = record_of(stage)
        if target.is_file():
            say(f"ws_addendum: {stage}: done ({shown(target, root)})")
            return
        earlier = [before for before in stages_before(unit, stage) if not record_of(before).is_file()]
        if earlier:
            raise AddendumError(f"the stage {stage} needs the record of the stage {earlier[0]} first")
        say(f"ws_addendum: {stage}: started {utc_now()}")
        if stage == COPIED_STAGE:
            source = kept_dir / tool.RECORDS[stage]
            if cp.load_json(source)["sha256"] != frozen["points"]["sha256"]:
                raise AddendumError(f"{shown(source, root)} is not the frozen record of the points")
            shutil.copyfile(source, target)
            say(f"  points: the frozen record {frozen['points']['sha256'][:16]} of the validation job, byte for byte: "
                "nothing is searched on a held-out entry")
        elif stage == ROWS_STAGE:
            rows_stage(tool, work, validated, record, target, say)
        elif stage == MAP_STAGE:
            map_stage(tool, work, study, record, target, root, say)
        else:
            tool.RUNNERS[stage](work)

    locked = [stage for stage in step["stages"] if stage not in tool.UNLOCKED and stage not in (COPIED_STAGE, ROWS_STAGE)]
    for stage in step["stages"]:
        if stage in tool.UNLOCKED:
            one(stage)
    with tool.Host(f"{STAGE}-{unit['id']}", bool(getattr(args, "host_held", False)) or not locked,
                   job / f"lock-{utc_now().replace(':', '')}.log"):
        if locked and any(not record_of(stage).is_file() for stage in locked):
            if not (job / tool.VERIFY_FILE).is_file() and (kept_dir / tool.VERIFY_FILE).is_file():
                # The environment was proven by the validation job: its proof is held here, and the environment of
                # this start is held against it. The tests of the SDK are not run a second time.
                shutil.copyfile(kept_dir / tool.VERIFY_FILE, job / tool.VERIFY_FILE)
            (job / "verify").mkdir(exist_ok=True)
            tool.baseline_tool.ensure_verified(study, job, say)
        for stage in step["stages"]:
            if stage not in tool.UNLOCKED:
                one(stage)
    return 0


def stages_before(unit, stage):
    """The stages of a unit of this tool that come before one of them, over all of its steps, in their order."""
    order = [name for step in unit["steps"] for name in step.get("stages") or []]
    return order[:order.index(stage)]


def map_stage(tool, work, sup_study, record, target, root, say):
    """The map behind the network on the held-out traces of the unit: every decided interval with one reading.

    The launches, the observers and the readings are those of the probe that was run on the
    validation traces before the freeze, by the same functions, with the runs that the frozen
    study declares. It states what the detector of the pin evaluates on the graded group and,
    with no detector, what the network leaves of a mover. No arm and no row of F15.
    """
    declared = load_study(root)["suppressor"]["probe"]
    region = region_of(sup_study, work.resource["carrier"]["carrier_hz"])
    checkpoint, _ = work.checkpoint()
    runs, levels = probe_parts(tool, work, sup_study, declared, region, work.directory / MAP_STAGE, root, say, MAP_STAGE)
    for name, run in runs.items():
        if run["state"] == "ran":
            run["lines"] = levels[name]
    made = {"schema": ad.MAP_SCHEMA, "index": ad.INDEX, "label": LABEL, "graded": False, "group": ENTRIES,
            "unit": work.plan["campaign"]["unit"], "plan_sha256": work.plan["sha256"],
            "addendum_seal": record["seal"]["sha256"], "protocol_seal": record["protocol_seal"],
            "checkpoint_sha256": checkpoint["weights"]["sha256"],
            "points_record_sha256": record["suppressor"]["points"]["sha256"], "arm": sp.ARMS[1],
            "map_probe_sha256": cp.file_sha256(work.sdk.adapter / "map_probe.py"), "region": region,
            "cadence": work.cadence, "blank_below_db": declared["blank_below_db"], "runs": runs,
            "not_varied": declared["not_varied"],
            "of_the_validation_probe": None if not record.get("probe") else record["probe"]["sha256"],
            "what": "the readings of the probe of the map on the held-out entries of the unit, behind the freeze: no arm, "
                    "no row of F15, and nothing is searched or thresholded",
            "host": platform.node(), "utc": utc_now()}
    made["sha256"] = ad.sha256_of(made)
    try:
        ad.check_map(made, record["suppressor"]["checkpoint"]["sha256"])
    except ad.AddendumRecordError as error:
        raise AddendumError(f"the record of the map on held-out entries is refused: {error}") from None
    blocked = [f"{name}: {run['reason']}" for name, run in runs.items() if run["state"] != "ran"]
    if blocked:
        raise AddendumError("a run of the map on held-out entries did not end, and its launches are kept for the next "
                            "start: " + "; ".join(blocked))
    write_once(target, made)
    say(f"  map: {shown(target, root)} ({made['sha256'][:16]})")


def rows_stage(tool, work, validated, record, target, say):
    """The rows of F15 on the held-out entries, the pairs and the record of the unit."""
    kept_rows = {row["id"]: row for row in validated["rows"]}
    facts = facts_of(tool, work, {"plan_sha256": validated["plan_sha256"]}, kept_rows)
    try:
        rows, pairs, refused = ad.suppressor_rows(facts, lambda name: tool.read_lines(work.directory / name))
        frozen = {item["id"]: item for item in record["comparisons"] if item["family"] == sp.FAMILY}
        by_rows = {(pair["first"], pair["second"]): pair for pair in pairs}
        findings = []
        sampling = record["decision"]["resampling_of_the_protocol"]
        for item in frozen.values():
            pair = by_rows.get((item["row"], item["control"]))
            if item["state"] == "blocked" or pair is None:
                findings.append({"id": item["id"], "kind": item["kind"], "family": item["family"], "row": item["row"],
                                 "control": item["control"], "point": item["point"], "decision": "blocked",
                                 "why": item["reason"] or "the pair of its rows was not formed: "
                                 + "; ".join(found["reason"] for found in refused if found["first"] == item["row"]),
                                 "label": LABEL})
            else:
                findings.append(ad.pair_finding(item, pair, sampling))
    except (ad.AddendumRecordError, sp.SuppressorError, KeyError) as error:
        raise AddendumError(f"the rows of {sp.FAMILY} on held-out entries are refused: {error}") from None
    timing = work.read("timing") if work.record("timing").is_file() else None
    made = {"schema": ad.UNIT_SCHEMA, "index": ad.INDEX, "label": LABEL, "unit": work.plan["campaign"]["unit"],
            "family": sp.FAMILY, "group": ENTRIES, "graded": False, "plan_sha256": work.plan["sha256"],
            "of_the_validation_plan": validated["plan_sha256"], "addendum_seal": record["seal"]["sha256"],
            "protocol_seal": record["protocol_seal"], "points_record_sha256": facts["points"]["sha256"],
            "checkpoint_sha256": facts["checkpoint"]["weights"]["sha256"], "set": facts["set"], "cell": work.cell,
            "cadence": work.cadence, "search_region": work.region,
            "entries": work.read("occasions")["entries"], "occasions": work.read("occasions")["occasions"],
            "rows": rows, "pairs": pairs, "not_paired": refused, "findings": findings,
            "floor": {"detection": facts["oracle"]["detection"], "truth": facts["oracle"]["truth"]},
            "time_per_interval": None if timing is None else {arm: entry["time_per_interval"]
                                                              for arm, entry in timing["arms"].items()},
            "searched": "nothing: every operating point is that of the frozen record of the addendum",
            "host": platform.node(), "utc": utc_now()}
    made["sha256"] = ad.sha256_of(made)
    write_once(target, made)
    say(f"  rows: {len(rows)} rows of {sp.FAMILY} on {ENTRIES} entries, {sum(row['state'] == 'blocked' for row in rows)} "
        f"blocked, {len(pairs)} pair(s), {len(refused)} refused; "
        + "; ".join(f"{row['id']}: {row['detection']['target_present']['detected']} of "
                    f"{row['detection']['target_present']['of']} detected, {row['detection']['target_absent']['alerts']} "
                    f"of {row['detection']['target_absent']['of']} alerts"
                    for row in rows if row["state"] == "decided" and row["role"] == sp.FAMILY))


# ---------------------------------------------------------------- the collection
def parity_of_unit(root, record, lists, job, say=print):
    """The validation scores of the unit of the trained filter against those of the job of I-18, entry by entry.

    Both replay the same grids through the same engines. The scores are joined by the names of
    their windows, on the windows that both hold, for the frozen artifact of the point of each
    entry on the filtered estimate, and held to the parity rule and the tolerances of the
    lists. Returns the record that the reduction reads: an entry with a problem has no row at a
    point of its own.
    """
    root, held = Path(root), record["filter"]
    kept, cell = root / held["job"]["directory"], held["cell"]
    theirs = {}
    for name in held.get("captures") or []:
        path = kept / "rows" / "captures" / name / "scores.json"
        if not path.is_file():
            continue
        for seed, arms in cp.load_json(path)["scores"].items():
            for label, item in arms.items():
                theirs.setdefault((seed, label), {}).update(zip(item["windows"], item["logits"]))
    made = {}
    for entry in held["entries"]:
        summary_path = job / cell / "decide" / f"cnn-{entry}" / "summary.json"
        rows, alone = [], {}
        if summary_path.is_file():
            for line in cp.load_json(summary_path)["artifacts"]:
                seed = next((seed for seed, point in held["points"][entry].items()
                             if point["artifact"]["id"] == line["id"]), None)
                if seed is None or line["arm"] != held["artifacts"]["own_point"]["arm"] or line["role"] != ad.POINT_GROUP:
                    continue
                mine = cp.load_json(job / line["file"])
                kept_scores = theirs.get((seed, f"aerial_framework-o3-{entry}"), {})
                both = [name for name in mine["windows"] if name in kept_scores]
                scores = dict(zip(mine["windows"], mine["scores"]))
                threshold = held["points"][entry][seed]["threshold"]["logit"]
                rows.append(cp.parity_of(line["id"], line["arm"], both, [scores[name] for name in both], both,
                                         [kept_scores[name] for name in both], cp.tolerance_of(lists, "cnn"), threshold))
                alone[seed] = {"of_the_unit": len(mine["windows"]), "of_the_job": len(kept_scores), "joined": len(both)}
        if not rows or any(not row["joined"] for row in rows):
            problem = (f"the unit holds no validation scores of {entry} that join those of the job of I-18 by the names of "
                       f"their windows: {alone or 'no score file of its frozen artifact'}")
            entry_record = None
        else:
            entry_record = cp.parity_entry(job.parent.name, {"parity": {"rows": rows}, "cell": cell, "adapter": "cnn"})
            problem = cp.parity_problem(entry_record, lists)
        made[entry] = {"rows": rows, "windows": alone, "entry": entry_record, "problem": problem,
                       "of_record": problem is None}
        say(f"  parity {entry}: " + ("of record: the validation scores are those of the job of I-18 within "
                                     f"{cp.tolerance_of(lists, 'cnn'):g}, the largest difference "
                                     f"{entry_record['largest_difference']:.3g}" if problem is None else
                                     f"NOT of record: {cp.printable(problem, 300)}"))
    return {"schema": "ws-addendum-parity/v1", "index": ad.INDEX, "label": LABEL, "unit": job.parent.name,
            "group": ad.POINT_GROUP, "tolerances": lists["tolerances"], "against": held["job"], "entries": made,
            "what": held["parity"]["what"]}


def unit_summary(root, unit, job, line):
    """The summary of one unit with its denominators, from the records that its steps left."""
    made = {"schema": ad.UNIT_SCHEMA, "index": ad.INDEX, "label": LABEL, "unit": unit["id"], "group": ENTRIES,
            "graded": False, "outcome": line["outcome"], "attempt": line["attempt"], "directory": line["directory"]}
    cells = sorted({step["cell"] for step in unit["steps"] if step.get("cell")})
    if any(step.get("adapter") in OWN_ADAPTERS for step in unit["steps"]):
        rows = cp.load_json(job / ROWS_FILE)
        made.update(family=sp.FAMILY, entries=rows["entries"], occasions=rows["occasions"],
                    rows={row["id"]: {"state": row["state"], "detection": row["detection"]} for row in rows["rows"]},
                    pairs=len(rows["pairs"]), rows_record_sha256=rows["sha256"])
        if (job / MAP_FILE).is_file():
            found = cp.load_json(job / MAP_FILE)
            made.update(map={name: {key: run.get(key) for key in ("state", "intervals", "readings")}
                             for name, run in found["runs"].items()}, map_record_sha256=found["sha256"])
        return made
    for cell in cells:
        replayed = cp.load_json(job / cell / "framework.json")
        decided = {}
        for step in unit["steps"]:
            if step["kind"] != "decide":
                continue
            summary = cp.load_json(job / cell / "decide" / f"{step['adapter']}-{step['label']}" / "summary.json")
            by_group = {}
            for item in summary["artifacts"]:
                held = by_group.setdefault(item["role"], {"rows": 0, "windows": 0, "target_present": 0, "target_absent": 0})
                held["rows"] += 1
                for key in ("windows", "target_present", "target_absent"):
                    held[key] = max(held[key], item[key])
            decided[f"{step['adapter']}-{step['label']}"] = by_group
        made[cell] = {"filters": replayed["filters"], "groups": replayed["groups"],
                      "captures": [{key: item[key] for key in ("name", "role", "episodes", "opportunities")}
                                   for item in replayed["captures"]],
                      "decided": decided}
    return made


def link_source(root, host_dir, name, version, host, results):
    """The unit of the collection of version 1 that a unit of the addendum reads, reached by a link. Nothing is
    written below it."""
    link = host_dir / "units" / name
    target = results / f"w{version}" / "hosts" / host / "units" / name
    if not (target / "job").is_dir():
        raise AddendumError(f"the unit {name} of the collection of version 1 is not on this host ({shown(target, root)}): "
                            "the addendum is collected on the host that holds it")
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise AddendumError(f"{shown(link, root)} is a link to another place than {shown(target, root)}")
        return link
    if link.exists():
        raise AddendumError(f"{shown(link, root)} exists and is no link to the unit of the collection")
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.relpath(target, link.parent), link)
    return link


def run(root=ROOT, say=print, site=None, only=None, host_held=False):
    """The units of the addendum that the record of this host does not hold as executed. Returns the status.

    0 where every unit of the lists is executed or blocked on this host and the pass of the
    trained filter is of record, 1 otherwise.
    """
    import run_workshop as runner

    root = Path(root)
    seal = seal_of_version_1(root)
    record = frozen_record(root)
    lists, _ = load_lists(root / record["lists"]["path"])
    ctx = runner.Context(root, site, say)
    site = ctx.site
    changed = bound_tools(root, record)
    host_dir = ctx.results / STAGE / "hosts" / ctx.host
    record_path = host_dir / cp.CAMPAIGN_FILE
    found = cp.check_entries(ENTRIES, ctx.protocol, seal)
    dirty = site.changed(root)
    if dirty:
        raise AddendumError(f"the tree holds {len(dirty)} changed or untracked file(s), {dirty[0].strip()} among them: a "
                            "run that will be cited starts on a committed tree (rules 27 and 34)")
    units = [unit for unit in lists["units"] if unit["built"] and (only is None or unit["id"] in only)]
    if only and len(units) != len(set(only)):
        raise AddendumError("--unit names a built unit of the lists of the addendum: "
                            + ", ".join(unit["id"] for unit in lists["units"]))
    lines = cp.read_lines(record_path) if record_path.is_file() else []
    number = 1 + len(list((host_dir / "sessions").iterdir())) if (host_dir / "sessions").is_dir() else 1
    session_dir = host_dir / "sessions" / str(number)
    state = site.state(ctx.protocol_host, lists)
    session = {"schema": cp.SESSION_SCHEMA, "session": f"{STAGE}-{ctx.host}-{state}-{number}", "host": ctx.host,
               "protocol_host": ctx.protocol_host, "state": state, "commit": site.commit(root),
               "committed": None if dirty is None else not dirty, "entries": ENTRIES, "stage": STAGE,
               "protocol": found["protocol"], "addendum_seal": record["seal"]["sha256"], "label": LABEL,
               "tools_changed_since_the_freeze": changed, "only": only, "began_utc": site.now()}
    session_dir.mkdir(parents=True)
    phy = (ctx.profile.get("cpus") or {}).get("phy")
    recorded, quiet, said = site.host_state(root, session_dir / "start", phy)
    session["host_state_at_the_start"] = {"recorded": recorded, "quiet": quiet, "said": said}
    say(f"ws_addendum: session {session['session']} on {ctx.host}, behind the seal {record['seal']['sha256'][:16]} of the "
        f"addendum and {seal[:16]} of version 1; the state of the host is recorded and is no condition: {said}")
    if changed:
        say("  NOTE: changed since the freeze, which holds them by hash: " + ", ".join(changed)
            + ". A fault that a run showed is repaired where the freeze stands, and the record of the session says so")
    by_id, status = {cell: unit["id"] for unit in units for selector in unit["covers"] for cell in selector["ids"]}, 0
    try:
        for order, unit in enumerate(units, 1):
            cells = sorted(cell for cell, name in by_id.items() if name == unit["id"])
            done = [line for line in lines if line["unit"] == unit["id"] and line["outcome"] in ("executed", "blocked")]
            job = host_dir / "units" / unit["id"] / "job"
            if done:
                say(f"  unit {unit['id']}: {done[-1]['outcome']} in {done[-1]['directory']}: an executed attempt is never "
                    "run again")
            else:
                item = {"repetition": 1, "order": order, "sample": False, "unit": unit["id"]}
                attempt_number = cp.next_attempt(lines, unit["id"], 1)
                attempt = host_dir / "units" / unit["id"] / "attempts" / f"r1-a{attempt_number}"
                began, clock = site.now(), site.clock()
                if attempt.exists():
                    raise AddendumError(f"{shown(attempt, root)} already exists. Evidence is never overwritten.")

                def line_of(outcome, reason, inputs=None, steps=None):
                    made = cp.line_of(found, session, item, unit, cells, attempt_number, outcome, reason, began, site.now(),
                                      round(site.clock() - clock, 3), shown(attempt, root), inputs, steps)
                    made["note"] = ("a unit of the addendum of 2026-12-16, behind the seal "
                                    f"{record['seal']['sha256'][:16]} of its frozen record: its rows are stated under "
                                    "the label addendum and grade no claim of version 1")
                    lines.append(cp.append_line(record_path, made))
                    return made

                try:
                    inputs = cp.inputs_of(unit, lists, ctx.protocol, root, DATA_ROOT)
                    for name in sorted({step["source_of"] for step in unit["steps"] if step.get("source_of")}):
                        link_source(root, host_dir, name, ctx.protocol["version"], ctx.host, ctx.results)
                except (cp.CampaignError, AddendumError) as error:
                    made = line_of("refused", str(error))
                    say(f"  unit {unit['id']}: refused: {made['reason']}")
                    status = 1
                    continue
                attempt.mkdir(parents=True)
                job.mkdir(parents=True, exist_ok=True)
                held, steps, outcome, reason = False, [], "executed", None
                try:
                    if unit["lock"] == "runner" and not host_held:
                        held = site.hold(root, f"{session['session']}-{unit['id']}", attempt / "lock.log")
                        if not held:
                            made = line_of("refused", "the host is not free: a deployment of the demonstration, an MPS "
                                                      "client or another run of the study holds it "
                                                      f"({shown(attempt / 'lock.log', root)})", inputs)
                            say(f"  unit {unit['id']}: refused: {made['reason']}")
                            status = 1
                            continue
                    for index, step in enumerate(unit["steps"], 1):
                        command = launch_words(unit, index, host_dir, seal, site.python(root), root / LISTS_FILE,
                                               host_held=True)
                        log = attempt / f"step-{index}.log"
                        started_at = site.clock()
                        say(f"  unit {unit['id']} step {index} of {len(unit['steps'])} ({step.get('adapter')}): started "
                            f"{site.now()}")
                        code, last = site.run(command, log, unit["timeout_s"], root)
                        steps.append({"step": index, "kind": step["kind"], "adapter": step.get("adapter"),
                                      "status": code, "seconds": round(site.clock() - started_at, 3),
                                      "log": shown(log, root)})
                        if code != 0:
                            outcome = "failed"
                            text, more = cp.failed_lines(log.read_text(errors="replace") if log.is_file() else "")
                            steps[-1]["failed_lines"] = text
                            reason = (f"step {index} ({step.get('adapter')}) ended with status {code}: "
                                      + (" | ".join(text) + (f" | and {more} more" if more else "") if text else last)
                                      + f" ({shown(log, root)})")
                            break
                except KeyboardInterrupt:
                    line_of("interrupted", "the attempt was stopped by hand", inputs, steps)
                    raise
                finally:
                    if held:
                        site.release(root, attempt / "lock.log")
                made = line_of(outcome, reason, inputs, steps)
                say(f"  unit {unit['id']}: {outcome}" + (f": {reason}" if reason else ""))
                if outcome != "executed":
                    status = 1
                    continue
            last = [line for line in lines if line["unit"] == unit["id"]][-1]
            summary = host_dir / "units" / unit["id"] / SUMMARY_FILE
            if last["outcome"] == "executed" and not summary.is_file():
                # The summary is formed from the records that the steps left, so a start that was stopped behind the
                # line of its unit forms it at the next one.
                try:
                    write_json(summary, unit_summary(root, unit, job, last))
                except (OSError, KeyError, TypeError, ValueError, cp.CampaignError) as error:
                    status = 1
                    say(f"  NOTE: the summary of the unit {unit['id']} was not formed from the records that its steps "
                        f"left: {type(error).__name__}: {error}")
            if last["outcome"] == "executed" and any(step.get("adapter") == "framework_replay" for step in unit["steps"]):
                path = host_dir / "units" / unit["id"] / PARITY_FILE
                if not path.is_file():
                    write_json(path, parity_of_unit(root, record, lists, job, say))
                parity = cp.load_json(path)
                apart = {name: item["problem"] for name, item in parity["entries"].items() if item["problem"]}
                if apart:
                    status = 1
                    say(f"  unit {unit['id']}: the pass of {len(apart)} entr{'y' if len(apart) == 1 else 'ies'} is not of "
                        f"record ({shown(path, root)}): " + "; ".join(f"{name}: {cp.printable(text, 240)}"
                                                                     for name, text in sorted(apart.items())))
                    say("  no row of such an entry is formed at a point of its own, and the cause is established before "
                        "anything else is run: the session stops here. python scripts/ws_addendum.py run --unit UNIT "
                        "runs another unit once the cause is known")
                    break
    finally:
        recorded, quiet, said = site.host_state(root, session_dir / "end", phy)
        session.update(host_state_at_the_end={"recorded": recorded, "quiet": quiet, "said": said}, ended_utc=site.now(),
                       units={unit["id"]: next((line["outcome"] for line in reversed(lines) if line["unit"] == unit["id"]),
                                               None) for unit in units})
        write_json(session_dir / "session.json", session)
    open_ = [unit["id"] for unit in lists["units"] if unit["built"] and not any(
        line["unit"] == unit["id"] and line["outcome"] in ("executed", "blocked") for line in lines)]
    apart = []
    for path in sorted(host_dir.glob(f"units/*/{PARITY_FILE}")):
        apart += [name for name, item in cp.load_json(path)["entries"].items() if item["problem"]]
    say(f"ws_addendum: {shown(record_path, root)}: "
        + ("every unit of the addendum is executed or blocked on this host" if not open_ else
           "open: " + ", ".join(open_))
        + ("" if not apart else "; the pass of " + ", ".join(apart) + " is not of record, and no row of it is formed at a "
           "point of its own"))
    return 1 if status or open_ or apart else 0


def block(root, unit_id, reason, say=print, site=None):
    """Record a unit as blocked, with what a run showed. A blocked unit is not run again."""
    import run_workshop as runner

    root = Path(root)
    seal = seal_of_version_1(root)
    record = frozen_record(root)
    lists, _ = load_lists(root / record["lists"]["path"])
    unit = next((unit for unit in lists["units"] if unit["id"] == unit_id), None)
    if unit is None or not reason or not reason.strip() or not reason.isascii():
        raise AddendumError("block names a unit of the lists of the addendum and what a run showed, in ASCII: lack of "
                            "time is no reason for a blocked cell")
    ctx = runner.Context(root, site, say)
    host_dir = ctx.results / STAGE / "hosts" / ctx.host
    record_path = host_dir / cp.CAMPAIGN_FILE
    lines = cp.read_lines(record_path) if record_path.is_file() else []
    if any(line["unit"] == unit_id and line["outcome"] in ("executed", "blocked") for line in lines):
        raise AddendumError(f"the unit {unit_id} is executed or blocked already on this host")
    found = cp.check_entries(ENTRIES, ctx.protocol, seal)
    state = ctx.site.state(ctx.protocol_host, lists)
    session = {"session": f"{STAGE}-{ctx.host}-{state}-block", "host": ctx.host, "protocol_host": ctx.protocol_host,
               "state": state, "commit": ctx.site.commit(root), "committed": not ctx.site.changed(root)}
    cells = sorted(cell for selector in unit["covers"] for cell in selector["ids"])
    now = ctx.site.now()
    made = cp.line_of(found, session, {"repetition": 1, "order": 0, "sample": False}, unit, cells,
                      cp.next_attempt(lines, unit_id, 1), "blocked", reason.strip(), now, now, 0.0,
                      shown(host_dir / "units" / unit_id, root), {}, [])
    cp.append_line(record_path, made)
    say(f"ws_addendum: the unit {unit_id} is blocked on this host: {made['reason']}")
    return made


def main(argv=None, root=ROOT, site=None, say=print):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", help="the name of the host whose directories are named (default: this host)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("status")
    one = commands.add_parser("probe")
    one.add_argument("--host-held", action="store_true", help="inside a gate that holds the host")
    one.add_argument("--output-dir", type=Path)
    one = commands.add_parser("freeze")
    one.add_argument("--by", required=True, help="who freezes the addendum")
    one.add_argument("--probe", help="the directory or the record of the probe that the freeze binds (default: the last)")
    one.add_argument("--without-probe", action="store_true",
                     help="freeze without the probe of the map: the cause of the null stays not established")
    one = commands.add_parser("run")
    one.add_argument("--unit", action="append", help="one unit of the lists of the addendum (default: both, in order)")
    one.add_argument("--host-held", action="store_true", help="inside a gate that holds the host")
    one = commands.add_parser("block")
    one.add_argument("--unit", required=True)
    one.add_argument("--reason", required=True)
    one = commands.add_parser("stage", help="one step of a unit that this tool holds the adapter of: started by run")
    one.add_argument("--unit", required=True)
    one.add_argument("--step", required=True, type=int)
    one.add_argument("--job", required=True, type=Path)
    one.add_argument("--entries", required=True)
    one.add_argument("--protocol", required=True)
    one.add_argument("--host-held", action="store_true")
    args = parser.parse_args(argv)
    root = Path(root)
    try:
        if args.command in ("plan", "status"):
            found = plan(root, say, args.host)
            if args.command == "status":
                host = args.host or platform.node().split(".")[0]
                where = root / cp.RESULTS_ROOT / STAGE / "hosts" / host
                units = sorted(path.name for path in (where / "units").iterdir()) if (where / "units").is_dir() else []
                say(f"  collected on this host: {shown(where, root)} holds " + (", ".join(units) or "no unit yet"))
                record_path = where / cp.CAMPAIGN_FILE
                for line in cp.read_lines(record_path) if record_path.is_file() else []:
                    say(f"    {line['unit']} attempt {line['attempt']}: {line['outcome']}"
                        + (f": {line['reason']}" if line["reason"] else ""))
            say(f"ws_addendum: the plan resolves: {found['units']} unit(s) on {found['cells']} cells; nothing was launched "
                "or written")
            return 0
        if args.command == "probe":
            seal_of_version_1(root)
            probe(root, say, args.host_held, args.output_dir)
            return 0
        if args.command == "freeze":
            freeze(root, args.by, say, args.probe, args.without_probe, commit=tree_commit(root))
            say(f"ws_addendum: the addendum is frozen. Commit {RECORD_FILE} before a unit is started: python "
                "scripts/ws_addendum.py run")
            return 0
        if args.command == "run":
            return run(root, say, site, args.unit, args.host_held)
        if args.command == "block":
            block(root, args.unit, args.reason, say, site)
            return 0
        return stage_unit(root, args, say)
    except (AddendumError, ad.AddendumRecordError, cp.CampaignError, ws.WorkshopError, sp.SuppressorError, OSError,
            ValueError) as error:
        print(f"ws_addendum: {error}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001 - a job tool of another step says its own error by its own class
        if type(error).__name__ != "JobError":
            raise
        print(f"ws_addendum: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
