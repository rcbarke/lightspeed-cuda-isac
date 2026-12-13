#!/usr/bin/env python3
"""What the collection of protocol W holds, and the state of a host at the end of a session (workshop step I-16, selector study_campaign).

The collection is sessions of scripts/run_workshop.py under the seal of the frozen protocol, and
this tool starts none of them. It stands beside the runner for the two things that the card of
I-16 asks for and that no command of the runner writes, and it changes no file that the freeze
holds by hash:

    python scripts/ws_collection.py status              what the record of the collection holds, on every host whose
                                                        directory lies here, and what this host still runs
    python scripts/ws_collection.py end [--session N]   the state of this host at the end of its last session, its
                                                        temperatures among it, beside the one the runner recorded at
                                                        its start: sessions/<n>/host_state_end.json. It reads the host
                                                        and changes nothing of it
    python scripts/ws_collection.py summary [--write]   campaign_summary.json, record ws-campaign-summary/v1, from
                                                        campaign.jsonl and from what the units left

A session of the collection, with the state of its host at its end written behind it whatever
its status:

    python scripts/run_workshop.py run --entries held_out --protocol SEAL --list dataset; python scripts/ws_collection.py end

The summary states what was collected: every planned cell with its declared repetitions, every
blocked and withdrawn cell with its reason, the coverage of each family with its denominator,
every session with the state of its host at its start and at its end, what each unit left with
its denominators, the parity of the open groups with the kept jobs, the ties, and the index of
the dataset. It states no count of decisions on a held-out entry: the reduction of I-17 is the
first to form one. --write keeps it under results/infocom_ws/w1 and, once every planned cell
is complete, in the tree beside dataset_index.jsonl, where it is committed. A summary of a
part is not written into the tree: an untracked file there stops the session that would
complete the collection.

--entries validation reads the rehearsal of this host in place of the collection. It writes
nothing: the quick check of the step runs every reader on the records that a host already
holds, before the collection is started.

This is a tool of the study and no shared tool of the demonstration. It launches no unit, no
receiver and no GPU client, and takes no lock. Standard library only. ASCII only.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from ocudu_cuda_isac.evaluation import campaign as cp  # noqa: E402
from ocudu_cuda_isac.evaluation import collection as col  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
from ocudu_cuda_isac.evaluation.campaign import CampaignError  # noqa: E402
from ocudu_cuda_isac.evaluation.collection import CollectionError  # noqa: E402
import host_state as hs  # noqa: E402
import run_workshop as runner  # noqa: E402

PATTERN_STUDY = "experiments/infocom_ws/allocation/context.json"
END_LOG, END_CHECK_LOG = "host-state-end.log", "host-quiet-end.log"


def load(path):
    """A record as JSON, or None where the file is not there or is no JSON."""
    try:
        return json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None


def stage_dir(ctx, entries):
    return ctx.results / cp.stage_name(entries, ctx.protocol)


def seal_of(ctx):
    """The seal of the frozen protocol of the tree, held against the cell list beside it."""
    return cp.check_frozen(ctx.protocol, (ctx.records_dir / ws.CELLS_FILE).read_bytes())


def session_number(name):
    """The number of a session in the name that the runner gave it: <stage>-<host>-<state>-<number>."""
    try:
        return int(str(name).rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return None


def state_of(path):
    """The facts of one host-state/v1 record: None where it is not there, {"problem": text} where it does not read."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return col.state_facts(hs.load(path))
    except (hs.HostStateError, CollectionError) as error:
        return {"problem": str(error)}


def patterns_of(ctx, entries):
    """The allocation patterns that each group of a run is replayed under, by the study of I-14: {group: [pattern]}."""
    study = load(ctx.root / PATTERN_STUDY)
    if not isinstance(study, dict) or not isinstance(study.get("patterns"), dict):
        return None
    seen = [name for name, item in study["patterns"].items() if not item.get("held_out")]
    return {role: list(seen if role in ws.OPEN_GROUPS else study["patterns"]) for role in cp.entries_of(entries)["roles"]}


# ---------------------------------------------------------------- what the units left
def stage_records(adapter, base, step):
    """The records that one stage left below the directory it wrote into: {name: the record, or None}."""
    base, cell = Path(base), step.get("cell") or ""
    if adapter in ("stage_matrix", "source_stage", "context_matrix"):
        return {"replay": load(base / cell / "replay.json")}
    if adapter == "stage_controls":
        return {"scan": load(base / cell / "scan.json")}
    if adapter == "further_stage":
        found = {path.parts[-3]: load(path) for path in sorted((base / cell).glob("*/campaign/windows.json"))}
        return {"windows": found or None}
    if adapter == "framework_replay":
        return {"framework": load(base / cell / "framework.json")}
    if adapter == "baseline":
        found = {path.parts[-3]: load(path) for path in sorted(base.glob(f"*/{cell}/baseline.json"))}
        return {"by_group": found or None}
    if adapter == "runtime":
        return {"runtime": load(base / cell / "runtime.json")}
    if adapter == "m3_session":
        return {"session": load(base / "session.json")}
    return {}


def time_marks(ctx, line):
    """The time marks below one timed attempt, by the readers of the lists: {receiver:cell:level: {files, samples}}.

    The readers and the attribution to a cell are those of the command derive of the runner.
    Nothing is derived here: a level is derived from the validation runs of a rehearsal alone.
    """
    out, made = ctx.root / line["directory"] / "out", {}
    for reader in ctx.lists["levels"]:
        if line["unit"] not in reader["units"]:
            continue
        for path in sorted(out.glob(reader["glob"])):
            relative = path.relative_to(out)
            if not cp.reads(reader, relative):
                continue
            samples, _, _ = cp.samples_of(reader, [path.read_text(encoding="ascii", errors="replace")])
            key = f"{reader['receiver']}:{runner.cell_of_path(relative)}:{reader['level']}"
            entry = made.setdefault(key, {"files": 0, "samples": 0})
            entry["files"] += 1
            entry["samples"] += len(samples)
    return dict(sorted(made.items()))


def evidence_of(ctx, line):
    """Does the directory that a line names hold the record of that attempt, with the line itself?"""
    kept = load(ctx.root / line["directory"] / col.ATTEMPT_FILE)
    return isinstance(kept, dict) and kept.get("line") == line


def unit_details(ctx, unit, held, lines):
    """What the executed attempts of one unit left: the records of its stages, its decide steps and its time marks."""
    records, decided, marks, evidence = {}, {}, {}, {}
    by_repetition = {}
    for line in lines:
        if line["unit"] == unit["id"] and line["outcome"] == "executed" and line["sample"] \
                and line["repetition"] in held["repetitions"]["executed"]:
            by_repetition[line["repetition"]] = line
    for number, line in sorted(by_repetition.items()):
        attempt = ctx.root / line["directory"]
        evidence[str(number)] = evidence_of(ctx, line)
        timed = unit["list"] == "timed"
        base = attempt / "out" if timed else attempt.parents[1] / "job"
        for index, step in enumerate(unit["steps"], 1):
            if step["kind"] == "stage":
                key = f"step:{index}:{step['adapter']}" + (f":{step['cell']}" if step.get("cell") else "") \
                    + (f":r{number}" if timed else "")
                records[key] = col.facts_of(step["adapter"], stage_records(step["adapter"], base, step), step)
            elif step["kind"] == "decide":
                path = base / step["cell"] / "decide" / col.decide_name(step) / "summary.json"
                summary = load(path)
                try:
                    # A summary from before a parity row held its spread is read with its files of scores, by the
                    # function with which the command record of the runner read it for the freeze.
                    spreads = runner.spreads_of(path, summary) if col.rows_without_a_spread(summary) else None
                    found = col.decide_facts(summary, spreads) if isinstance(summary, dict) else \
                        {"problem": f"{ctx.shown(path)} is not there"}
                except (KeyError, TypeError, AttributeError, ValueError) as error:
                    found = {"problem": f"{ctx.shown(path)} is no summary of a decide step: {type(error).__name__}: {error}"}
                decided[f"{step['cell']}/{col.decide_name(step)}"] = found
        if timed and unit.get("levels"):
            marks[str(number)] = time_marks(ctx, line)
    return {"records": records, "decided": decided, "time_marks": marks, "evidence": evidence}


# ---------------------------------------------------------------- the sessions and the index
def sessions_of(stage, lines):
    """Every session of every host whose directory lies under a stage, in the order of the hosts and of their numbers."""
    made = []
    hosts = stage / "hosts"
    for host_dir in sorted(path for path in hosts.iterdir() if path.is_dir()) if hosts.is_dir() else []:
        directory = host_dir / "sessions"
        numbers = sorted(int(path.name) for path in directory.iterdir() if path.is_dir() and path.name.isdigit()) \
            if directory.is_dir() else []
        for number in numbers:
            where = directory / str(number)
            mine = [line for line in lines if line["host"] == host_dir.name and session_number(line["session"]) == number]
            made.append(col.session_entry(host_dir.name, number, load(where / col.SESSION_FILE),
                                          state_of(where / col.START_STATE_FILE), state_of(where / col.END_STATE_FILE),
                                          mine, relaxed=relaxed_of(where)))
    return made


def relaxed_of(directory):
    """What the record of a relaxed quiet host beside a session says, or None where the session holds none."""
    path = Path(directory) / col.RELAXED_FILE
    return col.relaxed_facts(load(path) or {}) if path.is_file() else None


def host_changes_of(stage):
    """Every change of the state of a host that the collection made, by host, in the order they were made."""
    made = {}
    for path in sorted(stage.glob(f"hosts/*/{col.HOST_CHANGES_DIR}/*.json")):
        made.setdefault(path.parts[-3], []).append(dict(col.host_change_facts(load(path)), record=path.name))
    return made


def index_lines(path):
    """The lines of a ws-dataset/v1 index, or None where the file is not there."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return [json.loads(text) for text in path.read_text(encoding="ascii").splitlines() if text.strip()]
    except ValueError as error:
        raise CollectionError(f"{path} holds a line that is no JSON object: {error}") from None


def index_of(ctx, stage, entries):
    """The index of the dataset under a stage, with whether the tree holds the same bytes."""
    path = stage / cp.DATASET_FILE
    lines = index_lines(path)
    if lines is None:
        return {"present": False, "path": ctx.shown(path)}
    made = dict(col.index_facts(lines), present=True, path=ctx.shown(path), sha256=cp.file_sha256(path))
    if entries == "held_out":
        tree = ctx.records_dir / cp.DATASET_FILE
        made["in_the_tree"] = {"path": ctx.shown(tree), "present": tree.is_file(),
                               "same": tree.is_file() and cp.file_sha256(tree) == made["sha256"]}
    return made


# ---------------------------------------------------------------- the collection, read once
def collect(ctx, entries="held_out"):
    """Everything that the summary states of one stage, read from its records. Returns (content, the lines of the stage).

    The lines are those of every host whose directory lies under the stage, merged as the
    command take of the runner merges them. Nothing is written.
    """
    found = cp.entries_of(entries)
    stage = stage_dir(ctx, entries)
    seal = seal_of(ctx) if found["stage"] == "campaign" else None
    files = sorted(stage.glob("hosts/*/" + cp.CAMPAIGN_FILE))
    merged = cp.merged(files)
    lines, other = col.stage_lines(merged, found["stage"], seal)
    whole = col.completeness(ctx.lists, ctx.cells, lines, found["stage"])
    by_id = {unit["id"]: unit for unit in ctx.lists["units"]}
    for name, held in whole["units"].items():
        held.update(unit_details(ctx, by_id[name], held, lines))
        held["cells"] = len(ctx.cells_of.get(name, []))
    kept = stage / cp.CAMPAIGN_FILE
    kept_lines = cp.read_lines(kept) if kept.is_file() else None
    frozen = (ctx.protocol.get("seal") or {}).get("utc")
    hosts = {}
    for path in files:
        mine = [line for line in merged if line["host"] == path.parent.name]
        hosts[path.parent.name] = {"lines": len(mine), "sha256": cp.file_sha256(path),
                                   "protocol_host": sorted({line["protocol_host"] for line in mine}),
                                   "states": sorted({line["state"] for line in mine}),
                                   "files_recorded": (path.parent / cp.FILES_FILE).is_file()}
    content = {
        "protocol": {"protocol": ctx.protocol.get("protocol"), "version": ctx.protocol.get("version"),
                     "status": ctx.protocol.get("status"), "seal": seal, "frozen_utc": frozen,
                     "tag": (ctx.protocol.get("seal") or {}).get("tag")},
        "stage": found["stage"], "entries": entries, "groups": list(found["roles"]),
        "results": ctx.shown(stage),
        "record": {"lines": len(lines), "of_another_protocol": other,
                   "began_before_the_freeze": len(col.began_before(lines, frozen)) if seal and frozen else 0,
                   "samples_that_are_not_graded": sum(1 for line in lines if line["sample"] and not line["graded"])
                   if seal else 0,
                   "hosts": hosts,
                   "merged": {"path": ctx.shown(kept), "present": kept_lines is not None,
                              "lines": None if kept_lines is None else len(kept_lines),
                              "same": kept_lines is not None
                              and [cp.sha256_of(line) for line in kept_lines] == [cp.sha256_of(line) for line in merged]}},
        "complete": whole["complete"], "cells": whole["cells"], "units_that_remain": whole["units_that_remain"],
        "families": whole["families"], "units": whole["units"], "by_cell": whole["by_cell"],
        "sessions": sessions_of(stage, lines), "host_changes": host_changes_of(stage),
        "dataset": index_of(ctx, stage, entries),
        "ties": None, "patterns": patterns_of(ctx, entries)}
    content["ties"] = col.ties_of(content["units"])
    return col.strip_counts(content), lines


def problems_of(ctx, content):
    """Everything that stands between what was read and an accepted collection: (problems, notes), each a list of texts."""
    seal = content["protocol"]["seal"]
    problems, notes = [], []
    for name in content["units_that_remain"]:
        held = content["units"].get(name) or {}
        problems.append(f"the unit {name} has {len((held.get('repetitions') or {}).get('executed', []))} of "
                        f"{(held.get('repetitions') or {}).get('declared')} repetition(s) executed"
                        + (f": {held['last_reason']}" if held.get("last_reason") else ""))
    for name in content["cells"]["without_a_reason"]:
        problems.append(f"the cell {name} is not collected and carries no reason")
    record = content["record"]
    if record["of_another_protocol"]:
        problems.append(f"{record['of_another_protocol']} line(s) of the record name another protocol than {str(seal)[:16]}")
    if record["began_before_the_freeze"]:
        problems.append(f"{record['began_before_the_freeze']} line(s) began before the freeze at "
                        f"{content['protocol']['frozen_utc']}")
    if record["samples_that_are_not_graded"]:
        problems.append(f"{record['samples_that_are_not_graded']} sample line(s) of the collection are not graded")
    for name, held in sorted(content["units"].items()):
        gone = [number for number, there in sorted(held.get("evidence", {}).items()) if not there]
        if gone:
            problems.append(f"{name}: the directory of r{', r'.join(gone)} does not hold the record of that attempt: a "
                            "directory of the station is copied whole, and no run outside the record is cited")
        if held["repetitions"]["executed"] and not held["committed"]:
            problems.append(f"{name}: an executed attempt ran on a tree with uncommitted changes")
        if held["executed_on_another_host_or_state"]:
            problems.append(f"{name}: {held['executed_on_another_host_or_state']} executed attempt(s) ran on another host "
                            "or state than the lists give the unit")
    found, said = col.session_problems(content["sessions"])
    problems += found
    notes += said
    found, said = col.unit_problems(content["units"], ctx.lists, content["entries"], seal, content["patterns"])
    problems += found + col.mark_problems(content["units"], ctx.lists)
    notes += said
    return problems, notes


# ---------------------------------------------------------------- commands
def cmd_status(ctx, args):
    content, _ = collect(ctx, args.entries)
    say = ctx.say
    say(f"ws_collection: {content['stage']} of protocol {content['protocol']['protocol']} version "
        f"{content['protocol']['version']}"
        + (f", seal {content['protocol']['seal'][:16]}" if content["protocol"]["seal"] else "")
        + f", under {content['results']}: {content['record']['lines']} line(s) of "
        + (", ".join(f"{name} ({item['lines']})" for name, item in content["record"]["hosts"].items()) or "no host"))
    for name, held in content["units"].items():
        done, declared = len(held["repetitions"]["executed"]), held["repetitions"]["declared"]
        say(f"  {held['list']:8s} {name:20s} {held['host']:8s} {done} of {declared} repetition(s), "
            f"{held['attempts']} attempt(s)"
            + (f", {sum(held['seconds'].values()):.0f} s" if held["seconds"] else "")
            + (f", {len(held['adverse'])} adverse result(s) kept" if held["adverse"] else "")
            + (f"; last not executed: {held['last_reason']}" if held["last_reason"] else ""))
    cells = content["cells"]
    say(f"  {cells['complete']} of {cells['planned']} planned cells are complete, {cells['blocked']} are blocked and "
        f"{cells['withdrawn']} withdrawn; by family: {col.said_of_families(content['families'])}")
    for entry in content["sessions"]:
        start, end = entry["host_state"]["start"], entry["host_state"]["end"]
        say(f"  session {entry['number']} of {entry['host']} ({entry['state']}, list {entry['list'] or 'both'}): "
            f"{entry['executed']} of {entry['attempts']} attempt(s) executed"
            + (f", refused: {entry['refused'][0][:160]}" if entry["refused"] else "")
            + ("; host at its start: " + ("not recorded" if not isinstance(start, dict) or "problem" in start else
                                           ("quiet" if start["quiet"] else "not quiet")
                                           + f", GPU {start['gpu_temperature']}, hottest zone {start['hottest_zone_celsius']} C"))
            + ("; at its end: " + ("not recorded" if not isinstance(end, dict) or "problem" in end else
                                   f"GPU {end['gpu_temperature']}, hottest zone {end['hottest_zone_celsius']} C"))
            + ("" if not isinstance(entry.get("quiet_relaxed"), dict) else
               f"; run as the host was, by the decision of {entry['quiet_relaxed'].get('by')}"))
    for name, changes in sorted(content["host_changes"].items()):
        say(f"  {name}: {len(changes)} change(s) of the state of MIG by the collection: "
            + ", ".join(f"{item.get('from')} to {item.get('to')}" + ("" if item.get("reached") else " (NOT REACHED)")
                        for item in changes))
    if content["stage"] == "campaign":
        state = args.state or ctx.site.state(ctx.protocol_host, ctx.lists)
        here = [unit["id"] for unit in cp.session_units(ctx.lists, ctx.protocol_host, state)
                if not content["units"][unit["id"]]["complete"]]
        seal = content["protocol"]["seal"][:16]
        if here:
            lists = sorted({content["units"][name]["list"] for name in here}, key=cp.LISTS.index)
            say(f"ws_collection: this host, {ctx.host} in the state {state}, still runs {', '.join(here)}. One command "
                "runs every session of this host from where the record stands and is left to run: make collect. A session "
                "by hand, with the state of the host written at its end:")
            for which in lists:
                say(f"    python scripts/run_workshop.py run --entries held_out --protocol {seal} --list {which}; "
                    "python scripts/ws_collection.py end")
        else:
            say(f"ws_collection: every unit of this host, {ctx.host} in the state {state}, is collected")
    return 0


def end_state(ctx, entries, number=None):
    """Record the state of this host at the end of one of its sessions. Returns (the path, its facts, the session).

    The record is that of the preflight of a session, taken a second time: the same command of
    scripts/host_state.py with the CPU set of the profile, so that the two have one hash where
    nothing of the host changed. It is written once and never over another.
    """
    directory = ctx.host_dir(entries) / "sessions"
    numbers = sorted(int(path.name) for path in directory.iterdir() if path.is_dir() and path.name.isdigit()) \
        if directory.is_dir() else []
    if not numbers:
        raise CollectionError(f"this host holds no session under {ctx.shown(directory)}")
    named = number is not None
    number = numbers[-1] if number is None else number
    if number not in numbers:
        raise CollectionError(f"this host holds no session {number} under {ctx.shown(directory)}: " + ", ".join(
            str(value) for value in numbers))
    where = directory / str(number)
    session = load(where / col.SESSION_FILE)
    if session is None and not named:
        raise CollectionError(f"session {number} has no {col.SESSION_FILE} yet: it has not ended, or it was killed before "
                              "it wrote one. The state at the end of a session is recorded behind it; a session that left "
                              f"no record is named: --session {number}")
    target = where / col.END_STATE_FILE
    if target.exists():
        raise CollectionError(f"{ctx.shown(target)} already exists. A record of the host state is never overwritten.")
    site, python = ctx.site, ctx.site.python(ctx.root)
    phy = (ctx.profile.get("cpus") or {}).get("phy")
    command = [python, "scripts/host_state.py", "record", "--output", str(target)] + (["--phy-cpus", phy] if phy else [])
    status, last = site.run(command, where / END_LOG, 300, ctx.root)
    if status != 0 or not target.is_file():
        raise CollectionError(f"scripts/host_state.py record ended with status {status}: {last} "
                              f"({ctx.shown(where / END_LOG)})")
    site.run([python, "scripts/host_state.py", "check", str(target)], where / END_CHECK_LOG, 300, ctx.root)
    return target, state_of(target), session


def cmd_end(ctx, args):
    target, facts, session = end_state(ctx, args.entries, args.session)
    ended = (session or {}).get("ended_utc")
    behind = col.seconds_between(ended, facts.get("recorded_utc")) if ended and "problem" not in facts else None
    if "problem" in facts:
        ctx.say(f"ws_collection: {ctx.shown(target)} was written and does not read back: {facts['problem']}")
        return 1
    ctx.say(f"ws_collection: the state of {ctx.host} at the end of session {target.parent.name}: "
            + ("a quiet host" if facts["quiet"] else "no quiet host (" + "; ".join(facts["causes"]) + ")")
            + f", GPU {facts['gpu_temperature']}, {facts['thermal_zones']} thermal zone(s) with the hottest at "
            f"{facts['hottest_zone_celsius']} C, recorded {facts['recorded_utc']}"
            + ("" if behind is None else f", {behind:.0f} s behind the end of the session")
            + f" ({ctx.shown(target)})")
    if behind is not None and not 0 <= behind <= col.END_STATE_WINDOW_S:
        ctx.say("ws_collection: that is no reading at the end of the session any more: the summary states it with its time")
    return 0


def cmd_summary(ctx, args):
    content, _ = collect(ctx, args.entries)
    problems, notes = problems_of(ctx, content)
    if content["stage"] == "campaign":
        problems += col.index_problems(content["dataset"], content["units"], ctx.lists, args.entries)
        if not content["record"]["merged"]["same"] and len(content["record"]["hosts"]) > 1:
            problems.append(f"{content['record']['merged']['path']} does not hold the lines of every host as they are now: "
                            "python scripts/run_workshop.py take --host NAME, behind the copy of the station")
    record = col.summary_record(content, ctx.site.now(), ctx.host, ctx.site.commit(ctx.root))
    cells = content["cells"]
    ctx.say(f"ws_collection: {content['stage']}: {content['record']['lines']} line(s); {cells['complete']} of "
            f"{cells['planned']} planned cells complete, {cells['blocked']} blocked, {cells['withdrawn']} withdrawn; "
            f"by family: {col.said_of_families(content['families'])}")
    for text in notes:
        ctx.say(f"NOTE  {col.INDEX} {text}")
    for text in problems:
        ctx.say(f"FAIL  {col.INDEX} {text}")
    for group, item in sorted((content["ties"] or {}).items()):
        ctx.say(f"NOTE  {col.INDEX} {item['rows']} row(s) of {group} were decided; {item['by_area_under_curve']} depend on the "
                "reading of a tie by more than the windows that the lists allow and are reported by their area under the "
                "curve")
    if content["stage"] != "campaign":
        ctx.say("ws_collection: the readers of the summary on the rehearsal of this host: nothing is written of a "
                "rehearsal, whose record is in the tree since the freeze")
        return 1 if problems else 0
    if not args.write:
        ctx.say(f"ws_collection: nothing was written: --write keeps the summary, {record['sha256'][:16]}")
        return 1 if problems else 0
    stage = stage_dir(ctx, args.entries)
    path = runner.write_json(stage / col.SUMMARY_FILE, record)
    ctx.say(f"ws_collection: {ctx.shown(path)} written, {record['sha256'][:16]}")
    if not content["complete"]:
        ctx.say(f"ws_collection: nothing was written into the tree: {len(cells['incomplete'])} planned cell(s) are not "
                "complete, and a summary of a part there is an untracked file that stops the session which would "
                "complete it")
        return 1
    tree = runner.write_json(ctx.records_dir / col.SUMMARY_FILE, record)
    ctx.say(f"ws_collection: and in the tree, {ctx.shown(tree)}: commit it with {ctx.shown(ctx.records_dir / cp.DATASET_FILE)}"
            + ("" if not problems else f". {len(problems)} thing(s) above stand before the acceptance of the step"))
    return 1 if problems else 0


COMMANDS = {"status": cmd_status, "end": cmd_end, "summary": cmd_summary}


def parser_of():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=tuple(COMMANDS))
    parser.add_argument("--entries", choices=tuple(cp.ENTRIES), default="held_out",
                        help="held_out: the collection (default). validation: the rehearsal that this host holds, read "
                             "and never written")
    parser.add_argument("--session", type=int, help="end: the number of the session (default: the last one of this host)")
    parser.add_argument("--state", help="status: the state of the GPU, where it is not read from the host")
    parser.add_argument("--write", action="store_true", help="summary: keep the record")
    return parser


def main(argv=None, site=None, root=ROOT, say=None):
    args = parser_of().parse_args(argv)
    say = say or (lambda text: print(text, flush=True))
    try:
        if args.command == "end" and args.entries != "held_out":
            raise CollectionError("the state at the end of a session is recorded for a session of the collection")
        if args.write and args.entries != "held_out":
            raise CollectionError("a summary is written of the collection: the record of a rehearsal is in the tree")
        ctx = runner.Context(root, site, say)
        return COMMANDS[args.command](ctx, args)
    except (CampaignError, CollectionError, ws.WorkshopError) as error:
        print(f"ws_collection: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
