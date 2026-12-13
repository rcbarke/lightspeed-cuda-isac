"""The collection of protocol W: what its record holds, and whether it is whole (workshop step I-16, selector study_campaign).

A lean pass of the Integrate and Accept fields of Sprint 9.4. The plan is
docs/dev/DEVELOPMENT_INFOCOM_WS.md. scripts/run_workshop.py collects: it runs the units of the
frozen lists and keeps the record campaign/v1, one line per attempt. This module holds what is
said of that record afterwards, without a process: scripts/ws_collection.py reads the files and
calls it, and the gate of the step reads what it returns.

  completeness             every planned cell of the frozen cell list has its declared
                           repetitions executed, or it is blocked with the reason that a run
                           showed, or withdrawn by a dated decision. A cell that was executed
                           and gave an adverse result is complete. The coverage of each family
                           is stated with its denominator.
  ws-campaign-summary/v1   campaign_summary.json: the record by hash, every cell and unit with
                           what was executed, every session with the state of its host at its
                           start and at its end, what each unit of the dataset left with its
                           denominators, the parity of the open groups with the kept jobs, and
                           the index of the dataset. It states denominators, ties and parity.
                           It states no count of decisions on a held-out entry: the reduction
                           of I-17 is the first to form one.
  ws-campaign-decisions/v1 campaign/decisions.json, which the tree holds only where the owner
                           decided something behind the freeze: a file of the runner that was
                           repaired, with its new hash, the day and the reason. The freeze
                           holds the four files of the runner by hash, and no session compares
                           them: the gate of this step does, against the freeze and this record.
  ws-quiet-relaxed/v1      quiet_relaxed.json in the directory of a session: a timed session
                           that ran on a host which could not be made quiet, by a decision of
                           the owner that the card of the step records (2026-12-13). It names
                           who decided, what kept the host from being quiet and what was tried.
                           The rows of such a session are stated with it.
  ws-host-change/v1        host_changes/<n>-<state>.json of a host: a change of the state of
                           MIG that the collection made between two sessions of the station,
                           with every command and what it answered (rule G7).
  the order of a host      which sessions a host runs, and in which order, where one command
                           collects everything: scripts/ws_collect.py.

Nothing here starts a process, reads a clock or changes a record of the campaign. It adds no
rule to the study: every rule that it applies is one of the frozen protocol or of its lists.
Standard library only. ASCII only.
"""

from datetime import datetime, timezone
import re

from . import campaign as cp
from . import workshop as ws

INDEX = "I-16"
SELECTOR = "study_campaign"
SUMMARY_SCHEMA = "ws-campaign-summary/v1"
SUMMARY_FILE = "campaign_summary.json"
DECISIONS_SCHEMA = "ws-campaign-decisions/v1"
DECISIONS_FILE = "campaign/decisions.json"
START_STATE_FILE = "host_state.json"
END_STATE_FILE = "host_state_end.json"
SESSION_FILE = "session.json"
ATTEMPT_FILE = "unit.json"
STAGES = ("campaign", "rehearsal")
RELAXED_SCHEMA, RELAXED_FILE = "ws-quiet-relaxed/v1", "quiet_relaxed.json"
HOST_CHANGE_SCHEMA, HOST_CHANGES_DIR = "ws-host-change/v1", "host_changes"
# How a call that collects everything treats the quiet host of rule 6 before a timed session. relax: every effort,
# and a host that still is not quiet runs its timed list as it is, recorded. strict: every effort, and no timed
# session on a host that is not quiet. leave: nothing of the host is changed, and the timed list runs as the host is.
QUIET_MODES = ("relax", "strict", "leave")
# The order of the sessions of a host. timed_early: the units of the dataset that a timed unit reads, then the
# timed list, then the rest of the dataset. listed: the dataset list, then the timed one.
ORDERS = ("timed_early", "listed")
# What a count of decisions is called in a ws-decide/v1 line. None of them is copied into a summary.
DECISION_COUNTS = ("detected", "false_alarms", "strict", "inclusive")
# Behind this many seconds a state of the host is no longer one at the end of its session, and the summary says so.
END_STATE_WINDOW_S = 600
_UTC = "%Y-%m-%dT%H:%M:%SZ"


class CollectionError(ValueError):
    """A record of the collection cannot be read as what it is. The message says why."""


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def seconds_between(first, second):
    """The seconds from one UTC stamp of a record to another, or None where one is no stamp."""
    try:
        began = datetime.strptime(str(first), _UTC).replace(tzinfo=timezone.utc)
        ended = datetime.strptime(str(second), _UTC).replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return (ended - began).total_seconds()


def count_by(items, key):
    made = {}
    for item in items or []:
        name = item.get(key) if isinstance(item, dict) else None
        made[str(name)] = made.get(str(name), 0) + 1
    return dict(sorted(made.items()))


# ---------------------------------------------------------------- the lines of one stage and one protocol
def stage_lines(lines, stage, seal=None):
    """The lines of a record that are of one stage: (those of this protocol, how many name another one).

    A line of the campaign is of this collection where it names the frozen protocol by the seal.
    A rehearsal names the draft, whose hash is none that a later tree holds, so every line of
    its stage is taken.
    """
    if stage not in STAGES:
        raise CollectionError(f"{stage!r} is no stage of the campaign: " + " or ".join(STAGES))
    mine = [line for line in lines if line.get("stage") == stage]
    if stage != "campaign" or seal is None:
        return mine, 0
    held = [line for line in mine if (line.get("protocol") or {}).get("sha256") == seal]
    return held, len(mine) - len(held)


def began_before(lines, utc):
    """The lines that began before a stamp, as the collection may not before the freeze."""
    return [line for line in lines if line.get("began_utc") and str(line["began_utc"]) < str(utc)]


# ---------------------------------------------------------------- completeness
def declared_repetitions(unit, stage):
    """How often a unit is executed as a sample in one stage: once in a rehearsal, as declared in the campaign."""
    return 1 if stage == "rehearsal" or unit["list"] == "dataset" else int(unit["repetitions"])


def adverse_of(line):
    """The adverse results that the steps of one line carry: [{"step", "case", "check", "detail"}]."""
    made = []
    for step in line.get("steps") or []:
        for found in step.get("adverse") or []:
            made.append({"step": step.get("step"), "case": found.get("case"), "check": found.get("check"),
                         "detail": cp.printable(found.get("detail"), 300)})
    return made


def units_of(lists, lines, stage):
    """What a record holds of every unit of the lists: {unit: its entry}.

    A repetition is executed where a line of it is: a sample, with the outcome executed, on the
    host of the unit and in one of its states. A rehearsal may hold a further executed attempt
    of one repetition (--again), and the last one is read, as its record reads it. A unit of the
    collection is collected once.
    """
    made = {}
    for unit in lists["units"]:
        declared = declared_repetitions(unit, stage)
        mine = [line for line in lines if line["unit"] == unit["id"]]
        good = [line for line in mine if line["outcome"] == "executed" and line["sample"]
                and line["protocol_host"] == unit["host"] and line["state"] in unit["states"]]
        elsewhere = [line for line in mine if line["outcome"] == "executed" and line["sample"] and line not in good]
        by_repetition = {}
        for line in good:
            by_repetition[line["repetition"]] = line
        executed = sorted(number for number in by_repetition if 1 <= number <= declared)
        left = [line for line in mine if line["outcome"] != "executed"]
        adverse = [dict(found, repetition=number) for number, line in sorted(by_repetition.items())
                   for found in adverse_of(line)]
        made[unit["id"]] = {
            "list": unit["list"], "host": unit["host"], "states": list(unit["states"]), "built": bool(unit["built"]),
            "repetitions": {"declared": declared, "executed": executed},
            "complete": bool(unit["built"]) and len(executed) == declared,
            "attempts": len(mine), "outcomes": {name: sum(line["outcome"] == name for line in mine) for name in cp.OUTCOMES},
            "warmups": sum(1 for line in mine if line["outcome"] == "executed" and not line["sample"]),
            "seconds": {str(number): by_repetition[number]["seconds"] for number in executed},
            "directories": {str(number): by_repetition[number]["directory"] for number in executed},
            "sessions": sorted({by_repetition[number]["session"] for number in executed}),
            "hosts": sorted({by_repetition[number]["host"] for number in executed}),
            "commits": sorted({str(by_repetition[number]["commit"]) for number in executed}),
            "committed": all(by_repetition[number]["committed"] is True for number in executed),
            "graded": all(bool(by_repetition[number]["graded"]) for number in executed) if executed else False,
            "adverse": adverse,
            "executed_on_another_host_or_state": len(elsewhere),
            "last_reason": left[-1]["reason"] if left and len(executed) < declared else None}
    return made


def cells_of(cells, lists, units, stage):
    """What a record holds of every cell of the cell list: {cell: its entry}.

    A planned cell is complete where the unit that realizes it executed the repetitions that
    the cell declares. A blocked and a withdrawn cell carry their reason and are not collected.
    """
    found = cp.coverage(lists, cells)
    made = {}
    for cell in cells:
        item = found[cell["id"]]
        entry = {"family": cell["family"], "claim": cell["claim"], "status": cell["status"], "unit": item["unit"],
                 "via": item["via"], "reason": cell.get("reason")}
        if cell["status"] == "planned":
            declared = 1 if stage == "rehearsal" else int(cell["repetitions"])
            unit = units.get(item["unit"]) if item["unit"] is not None else None
            executed = [number for number in (unit or {"repetitions": {"executed": []}})["repetitions"]["executed"]
                        if number <= declared]
            entry.update(repetitions={"declared": declared, "executed": len(executed)},
                         complete=unit is not None and len(executed) == declared,
                         adverse=bool(unit and unit["adverse"]))
        else:
            entry.update(repetitions=None, complete=None, adverse=False)
        made[cell["id"]] = entry
    return made


def families_of(table):
    """The coverage of each family with its denominators: {family: counts}, in the order of the families."""
    made = {}
    for entry in table.values():
        item = made.setdefault(entry["family"], {"cells": 0, "planned": 0, "complete": 0, "blocked": 0, "withdrawn": 0,
                                                 "repetitions": {"declared": 0, "executed": 0}})
        item["cells"] += 1
        item[entry["status"]] += 1
        if entry["status"] == "planned":
            item["complete"] += bool(entry["complete"])
            item["repetitions"]["declared"] += entry["repetitions"]["declared"]
            item["repetitions"]["executed"] += entry["repetitions"]["executed"]
    return dict(sorted(made.items(), key=lambda pair: int(pair[0][1:])))


def completeness(lists, cells, lines, stage):
    """Whether the lines of one stage hold every planned cell: the units, the cells, the families and what remains."""
    units = units_of(lists, lines, stage)
    table = cells_of(cells, lists, units, stage)
    planned = [name for name, entry in table.items() if entry["status"] == "planned"]
    incomplete = sorted(name for name in planned if not table[name]["complete"])
    unreasoned = sorted(name for name, entry in table.items()
                        if entry["status"] != "planned" and not str(entry["reason"] or "").strip())
    remaining = sorted({table[name]["unit"] or "no unit" for name in incomplete})
    return {"complete": not incomplete and not unreasoned and bool(planned),
            "cells": {"cells": len(table), "planned": len(planned), "complete": len(planned) - len(incomplete),
                      "incomplete": incomplete, "blocked": sum(entry["status"] == "blocked" for entry in table.values()),
                      "withdrawn": sum(entry["status"] == "withdrawn" for entry in table.values()),
                      "without_a_reason": unreasoned,
                      "complete_with_an_adverse_result": sorted(name for name in planned if table[name]["complete"]
                                                                and table[name]["adverse"])},
            "units_that_remain": remaining, "families": families_of(table), "units": units, "by_cell": table}


def said_of_families(families):
    return ", ".join(f"{name} {item['complete']} of {item['planned']}"
                     + (f" ({item['blocked']} blocked)" if item["blocked"] else "")
                     + (f" ({item['withdrawn']} withdrawn)" if item["withdrawn"] else "")
                     for name, item in families.items())


# ---------------------------------------------------------------- a session and the state of its host
def state_facts(report):
    """What a host-state/v1 record says that a session is read by: its hash, its check and its temperatures."""
    if not isinstance(report, dict) or not isinstance(report.get("settings"), dict):
        raise CollectionError("the record of a host state holds no settings")
    readings, quiet = report.get("readings") or {}, report.get("quiet_host") or {}
    zones = [zone["celsius"] for zone in readings.get("thermal_zones") or []
             if isinstance(zone, dict) and _number(zone.get("celsius"))]
    return {"recorded_utc": report.get("recorded_utc"), "state_sha256": report.get("state_sha256"),
            "quiet": quiet.get("quiet"),
            "causes": [f"{item.get('cause')}: {cp.printable(item.get('detail'), 240)}" for item in quiet.get("causes") or []],
            "gpu_temperature": readings.get("gpu_temperature"), "thermal_zones": len(zones),
            "hottest_zone_celsius": max(zones) if zones else None,
            "temperature_recorded": bool(zones) or readings.get("gpu_temperature") is not None}


def relaxed_record(by, mode, utc, host, said, causes, effort):
    """The record of a timed session that starts on a host which is not quiet, by a decision of the owner."""
    if not str(by or "").strip():
        raise CollectionError("a timed session on a host that is not quiet names who decided it")
    if mode not in QUIET_MODES or mode == "strict":
        raise CollectionError(f"the mode {mode!r} runs no timed session on a host that is not quiet")
    return {"schema": RELAXED_SCHEMA, "index": INDEX, "by": cp.printable(by, 120), "mode": mode, "utc": utc, "host": host,
            "said": cp.printable(said, 600), "causes": [cp.printable(text, 300) for text in causes],
            "effort": [cp.printable(text, 300) for text in effort],
            "rule": "A timed session of the campaign runs on a quiet host (rule 6). This session ran on the host as it "
                    "was, by a decision of the owner that the card of I-16 records (2026-12-13): the state of the host "
                    "is recorded at its start and at its end, and a row of this session is stated with these causes"}


def relaxed_facts(record):
    """What a ws-quiet-relaxed/v1 record says: None where a session holds none, {"problem": text} where it does not read."""
    if record is None:
        return None
    if not isinstance(record, dict) or record.get("schema") != RELAXED_SCHEMA or not str(record.get("by") or "").strip() \
            or record.get("mode") not in QUIET_MODES or not isinstance(record.get("causes"), list):
        return {"problem": f"the record is no {RELAXED_SCHEMA} record that names who decided, the mode and the causes"}
    return {"by": record["by"], "mode": record["mode"], "utc": record.get("utc"),
            "causes": [str(text) for text in record["causes"]], "effort": [str(text) for text in record.get("effort") or []]}


def host_change_facts(record):
    """What a ws-host-change/v1 record says of one change of the state of a host, or {"problem": text}."""
    if not isinstance(record, dict) or record.get("schema") != HOST_CHANGE_SCHEMA or not isinstance(record.get("commands"), list):
        return {"problem": f"the record is no {HOST_CHANGE_SCHEMA} record with its commands"}
    return {"from": record.get("from"), "to": record.get("to"), "reached": record.get("reached"), "utc": record.get("utc"),
            "by": record.get("by"), "commands": [{"command": item.get("command"), "status": item.get("status")}
                                                 for item in record["commands"] if isinstance(item, dict)]}


def session_entry(host, number, record, start, end, lines, window_s=END_STATE_WINDOW_S, relaxed=None):
    """One session of one host as the summary holds it.

    record is its session.json or None where the runner did not end it, start and end the facts
    of the state of its host at its start and at its end, each None or {"problem": text} where
    the record is not there or cannot be read, and lines the lines of the record that name the
    session. A session is timed where it executed a timed attempt that is a sample. relaxed is
    what relaxed_facts read beside the session, where it started on a host that was not quiet.
    """
    record = record or {}
    executed = [line for line in lines if line["outcome"] == "executed"]
    timed = [line for line in executed if line["list"] == "timed" and line["sample"]]
    ended = record.get("ended_utc") or max((line["ended_utc"] for line in lines if line.get("ended_utc")), default=None)
    behind = None
    if isinstance(end, dict) and end.get("recorded_utc") and ended:
        behind = seconds_between(ended, end["recorded_utc"])
    same = None
    if isinstance(start, dict) and isinstance(end, dict) and start.get("state_sha256") and end.get("state_sha256"):
        same = start["state_sha256"] == end["state_sha256"]
    return {"host": host, "number": number, "session": record.get("session") or (lines[0]["session"] if lines else None),
            "state": record.get("state") or (lines[0]["state"] if lines else None),
            "list": record.get("list"), "entries": record.get("entries"), "recorded": bool(record),
            "began_utc": record.get("began_utc"), "ended_utc": ended, "commit": record.get("commit"),
            "committed": record.get("committed"), "refused": list(record.get("refused") or []),
            "attempts": len(lines), "executed": len(executed), "timed_samples": len(timed),
            "units": sorted({line["unit"] for line in executed}), "quiet_relaxed": relaxed,
            "host_state": {"start": start, "end": end, "end_seconds_behind_the_session": behind,
                           "end_within_the_window": None if behind is None else 0 <= behind <= window_s,
                           "settings_unchanged": same}}


def session_problems(sessions):
    """Why the timed sessions of a collection are not recorded as rule 6 and the card of the step ask.

    A session that executed a timed sample ran on a quiet host with its state recorded, and the
    temperature of its host is recorded at its start and at its end. Returns (problems, notes).

    A session on a host that was not quiet is one of two things. With the record of a decision
    beside it, which only the call that collects everything writes, it is what the owner decided
    (2026-12-13): it is said with its causes and fails nothing. Without one it is a session that
    no tool of the step starts, and it fails.
    """
    problems, notes = [], []
    for entry in sessions:
        if not entry["timed_samples"]:
            continue
        where = f"session {entry['number']} of {entry['host']} ({entry['session']})"
        start, end = entry["host_state"]["start"], entry["host_state"]["end"]
        if not isinstance(start, dict) or "problem" in start:
            problems.append(f"{where}: the state of the host at its start is not recorded"
                            + (f": {start['problem']}" if isinstance(start, dict) else ""))
        else:
            relaxed = entry.get("quiet_relaxed")
            if start["quiet"] is not True and isinstance(relaxed, dict) and "problem" not in relaxed:
                notes.append(f"{where} executed {entry['timed_samples']} timed sample(s) on a host that was NOT QUIET, as "
                             f"the host was, by the decision of {relaxed['by']} ({relaxed['mode']}): "
                             f"{'; '.join(start['causes']) or 'no cause is named'}. Its rows are stated with that")
            elif start["quiet"] is not True:
                problems.append(f"{where} executed {entry['timed_samples']} timed sample(s) on a host that was not quiet at "
                                f"its start: {'; '.join(start['causes']) or 'no cause is named'}"
                                + ("" if relaxed is None else f", and the record of a decision beside it does not read: "
                                                              f"{relaxed['problem']}"))
            if not start["temperature_recorded"]:
                problems.append(f"{where}: the state of the host at its start holds no temperature")
        if not isinstance(end, dict) or "problem" in end:
            problems.append(f"{where}: the state of the host at its end is not recorded"
                            + (f": {end['problem']}" if isinstance(end, dict) else "")
                            + f". It is written behind a session, late if need be, with its time: python "
                              f"scripts/ws_collection.py end --session {entry['number']}, on {entry['host']}")
            continue
        if not end["temperature_recorded"]:
            problems.append(f"{where}: the state of the host at its end holds no temperature")
        behind = entry["host_state"]["end_seconds_behind_the_session"]
        if behind is None or not entry["host_state"]["end_within_the_window"]:
            notes.append(f"{where}: the state at its end was recorded "
                         + ("at a time that cannot be set beside the end of the session" if behind is None else
                            f"{behind:.0f} s behind the end of the session")
                         + ": its temperature is that of the host then, and is stated with that time")
        if end["quiet"] is not True:
            notes.append(f"{where}: the host was not quiet when the state at its end was recorded: "
                         + ("; ".join(end["causes"]) or "no cause is named"))
        elif entry["host_state"]["settings_unchanged"] is False:
            notes.append(f"{where}: the settings of the host at its end have another hash than at its start, "
                         f"{str(end['state_sha256'])[:16]} and {str(start.get('state_sha256'))[:16]}")
    return problems, notes


# ---------------------------------------------------------------- the sessions of a host, where one call runs them all
def attempts_left(lists, seed, protocol_host, state, lines, which=None, only=None):
    """The attempts that a session of these units would still run: those of its order that the record did not execute.

    It is the question that the runner asks at the end of a session, on the same order. lines
    are those of the record of this host.
    """
    units = cp.session_units(lists, protocol_host, state, which, only)
    return cp.remaining(cp.attempts_of(units, seed), lines)


def legs_of(lists, protocol_host, state, order="timed_early"):
    """The sessions of one host in one state, in their order: [{"list", "units", "why"}]. units None is the whole list.

    listed is the order of the card of the step: the dataset list, then the timed one.
    timed_early runs first the units of the dataset that a timed unit reads, then the timed
    list, then the dataset list, which runs what is left of it. The timed list is the part of
    a collection that asks something of the host, a quiet one, and it is an hour where the
    dataset list is a night: it is run while the person who started the call may still watch,
    and the desktop of a shared host is put back behind it. No unit is run twice and no order
    inside a list changes: the order of the timed attempts depends on the seed, the unit and
    the repetition alone.
    """
    if order not in ORDERS:
        raise CollectionError(f"the order of the sessions of a host is one of {', '.join(ORDERS)}, and not {order!r}")
    units = cp.session_units(lists, protocol_host, state)
    by_id = {unit["id"]: unit for unit in units}
    dataset = [unit["id"] for unit in units if unit["list"] == "dataset"]
    timed = [unit["id"] for unit in units if unit["list"] == "timed"]
    whole = {"dataset": {"list": "dataset", "units": None, "why": "the dataset list"},
             "timed": {"list": "timed", "units": None, "why": "the timed list"}}
    if not dataset or not timed:
        return [whole[name] for name, held in (("dataset", dataset), ("timed", timed)) if held]
    if order == "listed":
        return [whole["dataset"], whole["timed"]]
    read, queue = set(), [name for unit in timed for name in by_id[unit]["needs"]]
    while queue:
        name = queue.pop()
        if name in by_id and name not in read:
            read.add(name)
            queue += list(by_id[name]["needs"])
    first = [name for name in dataset if name in read]
    made = [] if not first or len(first) == len(dataset) else [
        {"list": "dataset", "units": first, "why": "the units of the dataset that a timed unit reads"}]
    if len(first) == len(dataset):
        return [whole["dataset"], whole["timed"]]
    return made + [whole["timed"], dict(whole["dataset"], why="the dataset list, which runs what the record does not hold")]


# ---------------------------------------------------------------- what a decide step left
def rows_without_a_spread(summary, spreads=None):
    """The parity rows of a summary that compared a score and hold no spread of the scores of their row, by their place.

    A decide step writes the spread of a row since the rule of the executed estimate was
    written (I-15, between the first and the second session of the rehearsal of the Spark). A
    summary from before it holds none, and the command record of the runner reads the spread
    of such a row from its file of scores. spreads is what was read so, in the order of the
    rows: a row that it answers is no row without a spread.
    """
    parity = summary.get("parity") if isinstance(summary, dict) else None
    rows = parity.get("rows") if isinstance(parity, dict) else None
    return [number for number, row in enumerate(rows or [])
            if row.get("largest_difference") is not None and row.get("spread") is None
            and (spreads is None or number >= len(spreads) or spreads[number] is None)]


def decide_facts(summary, spreads=None):
    """What one ws-decide/v1 summary says of its rows, by group and arm, without a count of decisions.

    The denominators of a row, its ties and how it is reported are stated. The detections and
    the alerts of a row are in its file of scores and in the summary of its step, and the
    reduction of I-17 is the first to state them.

    spreads is the spread of the scores of each parity row, in the order of the rows, read
    from the files of scores for a summary whose rows hold none: the parity of the step is
    formed by the function of the runner with what its command record hands it, so that a
    step is read here as the freeze read it.
    """
    rows = {}
    for line in summary.get("artifacts") or []:
        key = (str(line.get("role")), str(line.get("arm")))
        entry = rows.setdefault(key, {"role": key[0], "arm": key[1], "rows": 0, "windows": set(), "target_present": set(),
                                      "target_absent": set(), "without_a_score": 0, "ties": 0,
                                      "reported_by": {"count": 0, "area_under_curve": 0}})
        entry["rows"] += 1
        for name in ("windows", "target_present", "target_absent"):
            entry[name].add(line.get(name))
        entry["without_a_score"] += int(line.get("without_a_score") or 0)
        entry["ties"] += int(line.get("ties") or 0)
        told = line.get("reported_by")
        entry["reported_by"][told if told in entry["reported_by"] else "count"] += 1
    made = []
    for key in sorted(rows):
        entry = rows[key]
        for name in ("windows", "target_present", "target_absent"):
            entry[name] = sorted(value for value in entry[name] if _number(value))
        made.append(entry)
    parity = cp.parity_entry(summary.get("unit"), summary, spreads) if isinstance(summary.get("parity"), dict) else None
    own = rows_without_a_spread(summary)
    return {"adapter": summary.get("adapter"), "label": summary.get("label"), "cell": summary.get("cell"),
            "tags": dict(summary.get("tags") or {}), "entries": summary.get("entries"),
            "protocol_seal": summary.get("protocol_seal"), "groups": list(summary.get("groups") or []),
            "roles": sorted({entry["role"] for entry in made}), "rows": made, "parity": parity,
            "parity_spread": {"read_from_the_files_of_scores": len(own) - len(rows_without_a_spread(summary, spreads)),
                              "not_known": len(rows_without_a_spread(summary, spreads))},
            "patterns": summary.get("patterns"), "blocked": summary.get("blocked") or {}}


def decide_name(step):
    """The directory of a decide step below the cell of its unit, as scripts/ws_stage.py names it."""
    return step["adapter"] + (f"-{step['label']}" if step.get("label") else "")


# ---------------------------------------------------------------- what a stage left, by its adapter
def _groups(found):
    return sorted(name for name in found if name in ws.GROUPS)


def facts_stage_matrix(found, step):
    record = found["replay"]
    captures = count_by(record["captures"], "role")
    return {"entries": dict(record["set"]["entries"]), "captures": captures, "decodes": dict(record["decodes"]),
            "windows": {role: {"expected": item["expected"], "complete": item["complete"]}
                        for role, item in record["windows"].items()},
            "groups": _groups(captures)}


def facts_stage_controls(found, step):
    record = found["scan"]
    captures = count_by(record["captures"], "role")
    return {"captures": captures,
            "windows": {tag: {role: {"expected": item["expected"], "closed": item["closed"]} for role, item in by.items()}
                        for tag, by in record["windows"].items()},
            "groups": _groups(captures)}


def facts_source_stage(found, step):
    record = found["replay"]
    aside = (record.get("launches") or {}).get("set_aside") or []
    return {"entries": dict(record["entries"]),
            "occasions": {role: {"of": item["of"], "replayed": item["replayed"]} for role, item in record["occasions"].items()},
            "backends": {name: {"estimated": item["estimated"], "dropped": item["dropped"]}
                         for name, item in record["backends"].items()},
            "parts": len(record["parts"]),
            "parts_with_a_dropped_estimate": sorted(part["name"] for part in record["parts"]
                                                    if any(item["dropped"] for item in part["backends"].values())),
            "launches_set_aside": [{"part": item.get("part"), "directory": item.get("directory")} for item in aside],
            "not_replayed": len(record.get("not_replayed") or []), "groups": list(record["groups"])}


def facts_further_stage(found, step):
    made = {}
    for source, windows in sorted(found["windows"].items()):
        made[source] = {"state": windows.get("state"), "reason": windows.get("reason"),
                        "windows": {role: item.get("windows") for role, item in (windows.get("samples") or {}).items()}}
    return {"sources": made, "groups": _groups({role for item in made.values() for role in item["windows"]})}


def facts_context_matrix(found, step):
    record = found["replay"]
    samples = {role: {pattern: {key: item[key] for key in ("histories", "eligible", "target_present", "target_absent")}
                      for pattern, item in by.items()} for role, by in record["samples"].items()}
    return {"entries": dict(record["set"]["entries"]), "decodes": dict(record["decodes"]),
            "placement": {key: record["placement"][key] for key in ("records", "at_offset", "faults")},
            "samples": samples, "patterns": {role: list(by) for role, by in samples.items()}, "groups": _groups(samples)}


def facts_framework_replay(found, step):
    record = found["framework"]
    captures = count_by(record["captures"], "role")
    return {"filters": list(record["filters"]), "arms": list(record["arms"]), "captures": captures,
            "opportunities": {role: sum(item["opportunities"] for item in record["captures"] if item["role"] == role)
                              for role in captures},
            "label": record.get("label"), "groups": _groups(captures)}


def facts_baseline(found, step):
    made = {}
    for role, record in sorted(found["by_group"].items()):
        filled = (record.get("time_of_arrival") or {}).get("from_the_other_backend") or {}
        made[role] = {
            "arms": {name: arm.get("state") for name, arm in record["arms"].items()},
            "controls": {name: item.get("state") for name, item in (record.get("controls") or {}).items()},
            "intervals": {tag: {"state": entry.get("state"), "occasions": entry.get("occasions"),
                                "targets": {name: None if target is None else "decided"
                                            for name, target in (entry.get("targets") or {}).items()}}
                          for tag, entry in (record.get("intervals") or {}).items()},
            "chain_windows": {tag: item.get("windows") for tag, item in (record.get("chain") or {}).items()},
            "filled_from_the_other_backend": {"occasions": filled.get("occasions", 0), "of": filled.get("of")},
            "counts_that_differ_from_the_kept_job": list(record.get("counts_that_differ_from_the_kept_job") or []),
            "searched": record.get("searched"), "graded": record.get("graded")}
    return {"by_group": made, "groups": _groups(made)}


def facts_runtime(found, step):
    record = found["runtime"]
    captures = count_by(record["captures"], "role")
    return {"captures": captures, "offered": sum(item["offered"] for item in record["captures"]),
            "problems": [cp.printable(text, 240) for text in record.get("problems") or []], "groups": _groups(captures)}


def facts_m3_session(found, step):
    record = found["session"]
    return {"session": record.get("session"), "state": record.get("state"), "kind": record.get("kind")}


STAGE_FACTS = {"stage_matrix": facts_stage_matrix, "stage_controls": facts_stage_controls,
               "source_stage": facts_source_stage, "further_stage": facts_further_stage,
               "context_matrix": facts_context_matrix, "framework_replay": facts_framework_replay,
               "baseline": facts_baseline, "runtime": facts_runtime, "m3_session": facts_m3_session}
# The adapters whose records name the groups that they hold. A session of the station names none.
GROUPED = tuple(name for name in STAGE_FACTS if name != "m3_session")


def facts_of(adapter, found, step):
    """What the record of one stage says, or {"read": False, "problem": text} where it is not the record that was read.

    A record of a stage is written by a tool of a build step, on a host. Where a field that this
    reader takes is not there, the reader says which, and nothing of the record is assumed.
    """
    if adapter not in STAGE_FACTS:
        return {"read": False, "problem": f"{adapter!r} is no adapter that this step reads"}
    missing = sorted(name for name, value in found.items() if value is None)
    if missing:
        return {"read": False, "problem": f"the record {missing[0]} of the stage is not there"}
    try:
        return dict(STAGE_FACTS[adapter](found, step), read=True)
    except (KeyError, TypeError, AttributeError, ValueError, IndexError) as error:
        return {"read": False, "problem": f"the record of the stage is not the one that was read at the pin of this step: "
                                          f"{type(error).__name__}: {error}"}


def groups_expected(adapter, kind, entries):
    """The groups that the record of one step holds in a run of these entries, or None where it names none."""
    found = cp.entries_of(entries)
    if kind == "decide" or adapter in ("framework_replay", "baseline", "runtime"):
        return [role for role in found["roles"] if role != "training"]
    if adapter in GROUPED:
        return list(found["roles"])
    return None


# ---------------------------------------------------------------- the index of the dataset
def index_facts(lines):
    """What a ws-dataset/v1 index holds, by unit: its files, its bytes, its groups and its kinds."""
    by_unit = {}
    for line in lines:
        if not isinstance(line, dict) or line.get("schema") != cp.DATASET_SCHEMA:
            raise CollectionError(f"a line of the index is no {cp.DATASET_SCHEMA} object")
        item = by_unit.setdefault(line["unit"], {"files": 0, "bytes": 0, "groups": {}, "kinds": {}})
        item["files"] += 1
        item["bytes"] += int(line["bytes"])
        group = str(line.get("group"))
        item["groups"][group] = item["groups"].get(group, 0) + 1
        kind = str(line.get("kind"))
        entry = item["kinds"].setdefault(kind, {"files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += int(line["bytes"])
    for item in by_unit.values():
        item["groups"], item["kinds"] = dict(sorted(item["groups"].items())), dict(sorted(item["kinds"].items()))
    return {"lines": len(lines), "bytes": sum(item["bytes"] for item in by_unit.values()),
            "units": dict(sorted(by_unit.items()))}


def index_problems(index, units, lists, entries):
    """Why the index of the dataset is not that of the collection: a unit that it lacks, or a group that it lacks.

    A unit of the dataset is indexed by the patterns that it declares under records in the
    lists. A unit that declares none leaves no file of its own in the index.
    """
    if not index or not index.get("present"):
        return ["the index of the dataset is not written: python scripts/run_workshop.py index, behind the last session "
                "of the dataset list"]
    problems = []
    wanted = cp.entries_of(entries)["roles"][-1]
    declares = {unit["id"] for unit in lists["units"] if unit.get("records")}
    for name, unit in sorted(units.items()):
        if unit["list"] != "dataset" or not unit["repetitions"]["executed"] or name not in declares:
            continue
        held = index["units"].get(name)
        if held is None:
            problems.append(f"the index holds no file of the executed unit {name}: it was written before that unit ran. "
                            "Write it again: python scripts/run_workshop.py index")
            continue
        named = {group for group in held["groups"] if group in ws.GROUPS}
        if named and wanted not in named:
            problems.append(f"the index of {name} holds files of {', '.join(sorted(named))} and none of {wanted}")
    return problems


# ---------------------------------------------------------------- a decision of the owner behind the freeze
def check_decisions(record):
    """campaign/decisions.json, where the tree holds one. Returns the files it names: {path: {sha256}}."""
    if record is None:
        return {}
    if not isinstance(record, dict) or record.get("schema") != DECISIONS_SCHEMA or not isinstance(record.get("decisions"), list):
        raise CollectionError(f"{DECISIONS_FILE} is a {DECISIONS_SCHEMA} object with a list of decisions")
    made = {}
    for item in record["decisions"]:
        if not isinstance(item, dict) or not re.match(r"^\d{4}-\d\d-\d\d$", str(item.get("decided"))) \
                or not str(item.get("by") or "").strip() or not str(item.get("what") or "").strip() \
                or not isinstance(item.get("files"), dict):
            raise CollectionError(f"a decision of {DECISIONS_FILE} names its day, who decided, what was decided and the "
                                  "files it changed by hash")
        for path, sha256 in item["files"].items():
            if not ws.SHA256.match(str(sha256)):
                raise CollectionError(f"the decision of {item['decided']} names {path} by no SHA-256")
            made.setdefault(path, set()).add(sha256)
    return made


def runner_problems(found, frozen, decided=None):
    """The files of the runner whose bytes are neither those of the freeze nor those of a recorded decision.

    found and frozen are {path: sha256}: what a tree or a commit holds, and what the freeze
    recorded. Returns [(path, the hash that was found, the hash of the freeze)].
    """
    decided = decided or {}
    return [(path, found.get(path), sha256) for path, sha256 in sorted(frozen.items())
            if found.get(path) != sha256 and found.get(path) not in decided.get(path, ())]


# ---------------------------------------------------------------- what stops the acceptance of a collection
def unit_problems(units, lists, entries, seal=None, patterns=None):
    """Why what the executed units left is not what a run of these entries leaves. Returns (problems, notes).

    A record of a stage that a reader could not read, a record that lacks a group of the run, a
    decide step without rows of every group that is decided on or under another protocol, a
    validation score beyond the tolerance of the lists, and an allocation pattern of F12 that a
    group was not replayed under. patterns is {group: [pattern]} as the study of I-14 declares it.
    """
    problems, notes, from_files = [], [], {}
    by_id = {unit["id"]: unit for unit in lists["units"]}
    for name, held in sorted(units.items()):
        if not held["repetitions"]["executed"]:
            continue
        unit = by_id[name]
        for key, facts in sorted((held.get("records") or {}).items()):
            number, adapter = int(key.split(":")[1]), key.split(":")[2]
            if not facts.get("read"):
                problems.append(f"{name} {key}: {facts.get('problem')}")
                continue
            wanted = groups_expected(adapter, "stage", entries)
            lacking = [group for group in wanted or [] if group not in facts.get("groups", [])]
            if lacking:
                problems.append(f"{name} step {number} ({adapter}): its record holds nothing of the group "
                                f"{', '.join(lacking)}, which a run on {entries} entries replays")
            if adapter == "context_matrix" and patterns:
                for group, names in sorted(patterns.items()):
                    absent = [pattern for pattern in names if pattern not in (facts.get("patterns") or {}).get(group, [])]
                    if group in (wanted or []) and absent:
                        problems.append(f"{name}: the entries of {group} were not replayed under the pattern(s) "
                                        f"{', '.join(absent)}")
            if adapter == "source_stage":
                dropped = {backend: item["dropped"] for backend, item in facts["backends"].items() if item["dropped"]}
                if facts["launches_set_aside"] or dropped:
                    notes.append(f"{name}: {len(facts['launches_set_aside'])} launch(es) of the SRS replay were set aside "
                                 "and made again (rule 33)"
                                 + (f"; dropped estimates that its parts state: {dropped}" if dropped else
                                    "; no estimate is dropped in what it kept"))
            if adapter == "baseline":
                for group, item in sorted(facts["by_group"].items()):
                    if item["filled_from_the_other_backend"]["occasions"]:
                        notes.append(f"{name} {group}: the time of arrival of "
                                     f"{item['filled_from_the_other_backend']['occasions']} of "
                                     f"{item['filled_from_the_other_backend']['of']} occasions is that of the other backend")
                    if item["counts_that_differ_from_the_kept_job"]:
                        notes.append(f"{name} {group}: the counts of the released chain differ from its kept job at "
                                     + ", ".join(item["counts_that_differ_from_the_kept_job"])
                                     + ": recorded, and it stops nothing")
        for number, step in enumerate(unit["steps"], 1):
            if step["kind"] != "decide":
                continue
            key = f"{step['cell']}/{decide_name(step)}"
            facts = (held.get("decided") or {}).get(key)
            if facts is None or "problem" in facts:
                problems.append(f"{name} step {number} ({key}): its summary is not there"
                                + (f": {facts['problem']}" if facts else ""))
                continue
            wanted = groups_expected(step["adapter"], "decide", entries)
            lacking = [group for group in wanted if group not in facts["roles"]]
            if lacking:
                problems.append(f"{name} step {number} ({key}): it decided on no row of {', '.join(lacking)}")
            if seal is not None and facts["protocol_seal"] != seal:
                problems.append(f"{name} step {number} ({key}): its summary names the protocol "
                                f"{str(facts['protocol_seal'])[:16]}, and the seal is {seal[:16]}")
            spread = facts.get("parity_spread") or {}
            if spread.get("read_from_the_files_of_scores"):
                from_files[name] = from_files.get(name, 0) + spread["read_from_the_files_of_scores"]
            if facts["parity"] is not None:
                beyond = cp.parity_problem(facts["parity"], lists)
                if beyond and spread.get("not_known"):
                    # The rule of the freeze cannot be read here, and its own message would send to a command of the
                    # rehearsal: what is missing is a file of this step, which is said.
                    problems.append(f"{name} step {number} ({key}): {spread['not_known']} row(s) of its parity hold no "
                                    "spread of their scores, and the files of scores of those rows were not read below "
                                    "its directory: the difference of an arm of the executed estimate, up to "
                                    f"{facts['parity']['largest_difference']:.3g}, cannot be held against the lists")
                elif beyond:
                    problems.append(beyond + ". A difference is resolved before a held-out record is reduced "
                                             "(the rule of the collection)")
            if step["adapter"] == "context" and patterns and isinstance(facts.get("patterns"), dict):
                for group, names in sorted(patterns.items()):
                    absent = [pattern for pattern in names if pattern not in facts["patterns"].get(group, [])]
                    if group in wanted and absent:
                        problems.append(f"{name} step {number}: the frozen fits decided on no history of {group} under "
                                        f"the pattern(s) {', '.join(absent)}")
    if from_files:
        notes.append(f"{sum(from_files.values())} parity row(s) of {', '.join(sorted(from_files))} were written before a "
                     "row held the spread of its scores: it is read from their files of scores, as the command record of "
                     "the runner reads it")
    return problems, notes


def mark_problems(units, lists):
    """The timed repetitions of a unit that reports a level below which no reader of the levels finds a time mark."""
    reports = {unit["id"] for unit in lists["units"] if unit["list"] == "timed" and unit.get("levels")}
    problems = []
    for name, held in sorted(units.items()):
        if name not in reports:
            continue
        for number in held["repetitions"]["executed"]:
            marks = (held.get("time_marks") or {}).get(str(number)) or {}
            if not sum(item["samples"] for item in marks.values()):
                problems.append(f"{name} r{number}: no reader of the levels finds a time mark below its attempt: a "
                                "session keeps every raw record, and a directory of the station is copied whole")
    return problems


def ties_of(units):
    """The rows of every decide step by how they are reported: {group: {"rows", "by_area_under_curve": [..]}}."""
    made = {}
    for name, held in sorted(units.items()):
        for key, facts in sorted((held.get("decided") or {}).items()):
            for row in facts.get("rows") or []:
                item = made.setdefault(row["role"], {"rows": 0, "by_area_under_curve": 0, "where": []})
                item["rows"] += row["rows"]
                if row["reported_by"]["area_under_curve"]:
                    item["by_area_under_curve"] += row["reported_by"]["area_under_curve"]
                    item["where"].append(f"{name} {key} {row['arm']}: {row['reported_by']['area_under_curve']}")
    return made


# ---------------------------------------------------------------- the summary
def strip_counts(value):
    """A copy of a record without any count of decisions, at any depth. A summary of this step holds none."""
    if isinstance(value, dict):
        return {key: strip_counts(item) for key, item in value.items() if key not in DECISION_COUNTS}
    if isinstance(value, list):
        return [strip_counts(item) for item in value]
    return value


def holds_counts(value):
    """Does a record hold a count of decisions under one of its names, at any depth?"""
    if isinstance(value, dict):
        return any(key in DECISION_COUNTS or holds_counts(item) for key, item in value.items())
    if isinstance(value, list):
        return any(holds_counts(item) for item in value)
    return False


def summary_record(content, utc, host, commit):
    """The ws-campaign-summary/v1 record of what a collection holds. Its hash is that of its content."""
    if holds_counts(content):
        raise CollectionError("a summary of the collection states denominators and no count of decisions: the "
                              "reduction of I-17 is the first to state one")
    return {"schema": SUMMARY_SCHEMA, "index": INDEX, "selector": SELECTOR, "written_utc": utc, "written_on": host,
            "written_at_commit": commit, "sha256": cp.sha256_of(content), "content": content,
            "note": "Written from the records of the collection by a tool that launches nothing. It states what was "
                    "collected, with denominators, ties and the parity of the open groups, and no count of decisions on "
                    "a held-out entry. No run outside the record that it names is cited."}


def check_summary(record):
    """A campaign summary as a file holds it. Returns its content. Raises CollectionError."""
    if not isinstance(record, dict) or record.get("schema") != SUMMARY_SCHEMA or record.get("index") != INDEX \
            or not isinstance(record.get("content"), dict):
        raise CollectionError(f"the summary is no {SUMMARY_SCHEMA} object of {INDEX}")
    if record.get("sha256") != cp.sha256_of(record["content"]):
        raise CollectionError("the summary does not have the hash it names: it is written by the tool and not by hand")
    if holds_counts(record["content"]):
        raise CollectionError("the summary holds a count of decisions, which a summary of this step does not state")
    return record["content"]
