#!/usr/bin/env python3
"""A summary of the evidence of ocudu-cuda-isac runs that is small enough to send.

    isac/bin/python summarize_demo_results.py [--output FILE] [--pictures N] [RUN ...]

Run it from the root of the checkout. RUN is a gate run (results/runs/s45-..., s44-..., s43-...),
the output directory of a driver (.../live_gui, .../kpi_stream, .../advisor_demo) or one
deployment (a directory with deployment.json, such as results/runs/demo-...). Without RUN it
takes the newest results/runs/s45-* run. A RUN that does not exist is noted and skipped.

It opens every file for reading and writes one file, ~/results-summary.zip unless --output names
another, and prints a short digest. The file holds summary.json and, beside it, the pages of the
screens of a gate (each one HTML file) and N of their pictures (2 unless --pictures says
otherwise; 0 leaves them out). Per run, summary.json keeps:

  * the names, sizes and times of the files directly in the run, and the small text files
    among them as they are (summary.txt, verify.txt, the logs of the gate);
  * the records of every driver in the run (the directories with a grade.json: grade.json,
    live_gui.json, gui_impact.json, ...), as they are, and screens.json of every set of screens;
  * per deployment its start record, its manifest without the list of visits, and its page: what
    the runner recorded of the page server, and every line that the server printed (gui.log:
    its start, every viewer that attached, was refused or went away, and its last word);
  * per deployment one compact entry per visit from visits.jsonl: the verdict, the checks, the
    figures of the scorecard, the transition and the phases;
  * per visit and sensing branch, from the decision lines and the release lines: the latency of
    every scored window against its deadline; the time of a window by the part of the system
    that owns it (air time, RAN, transport, ISAC), each with its steps; how long the last record
    of a window waited for the consumer of the ring, with the windows that waited more than
    100 us; and the late windows and the three slowest ones with every stage and the radio job
    of their last slot;
  * per visit the radio jobs: lateness, service and release to done, and the slowest ones;
  * per stream (kpi.jsonl) its last record without the counts, the tick time of the aggregator
    and the host samples by phase, and one short row per record, so that any event above can be
    laid beside what the aggregator did in that half second;
  * of the checkout, the last commits with their author and committer, and whether the tree is
    clean (git is asked, nothing is changed).

Standard library only. It imports nothing of the checkout.
"""

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

SCHEMA = "results-summary/v1"
START_FILE, VISITS_FILE, MANIFEST_FILE, STREAM_FILE = "deployment.json", "visits.jsonl", "manifest.json", "kpi.jsonl"
GRADE_FILE, PAGE_LOG, SCREENS_FILE = "grade.json", "gui.log", "screens.json"
REQUEST_FILE = "recount.request.json"
RELEASES = Path("native") / "pacing" / "releases.jsonl"
TC_PER_MS = 480 * 4096
LIVE_MAPS = ("release_is_slot_end", "release_is_slot_start")
EMBED_LIMIT = 512 * 1024
TEXT_LIMIT = 256 * 1024
REPORT_LIMIT = 48 * 1024
LATE_LIMIT, SLOWEST = 12, 3
GAP_US, LONG_WAIT_US = 100.0, 1000.0
LOG_LINES = 600
PAGES_PER_SET = 40
PICTURE_ORDER = (("continuous", "concurrent"), ("test", "verdicts"), ("continuous", "wrap"), ("continuous", "ended"))
TICK_COLUMNS = ["seq", "t_host_ns", "phase", "visit", "tick_ms", "gpu_age_s", "gpu_utilization_pct", "gpu_power_w",
                "mps_age_s", "mps_clients", "phy_cpu_load", "phy_cpu_busiest", "stale"]
# The time of a window by owner. A step is (name, from, to); a time is the name of a mark of the
# decision line or of the radio job of the last slot of the window.
OWNER_STEPS = (
    ("air.last_sample_to_release", "last_sample", "release"),
    ("ran.release_to_decode_start", "release", "decode_start"),
    ("ran.pusch_service", "decode_start", "decode_callback"),
    ("transport.callback_to_ready", "decode_callback", "ready"),
    ("transport.ready_to_publish", "ready", "publish"),
    ("transport.publish_to_notify", "publish", "notify"),
    ("transport.notify_to_submit", "notify", "submit"),
    ("isac.submit_to_ingest", "submit", "ingest"),
    ("isac.ingest_to_kernels", "ingest", "kernels"),
    ("isac.kernels_to_engine", "kernels", "engine"),
    ("isac.engine_to_decision", "engine", "decision"),
    ("ran", "release", "decode_callback"),
    ("transport", "decode_callback", "submit"),
    ("transport_from_ready", "ready", "submit"),
    ("isac", "submit", "decision"),
    ("last_sample_to_decision", "last_sample", "decision"),
)
OWNER_LINE = (("air", "air.first_to_last_sample"), ("to release", "air.last_sample_to_release"),
              ("RAN wait", "ran.release_to_decode_start"), ("PUSCH", "ran.pusch_service"),
              ("transport", "transport"), ("ISAC", "isac"))


# ---------------------------------------------------------------- files
def read_json(path):
    with open(path, encoding="utf-8", errors="replace") as handle:
        return json.load(handle)


def lines_of(path):
    """The objects of a .jsonl file. A last line that is not finished is left out."""
    made = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for text in handle:
            text = text.strip()
            if not text:
                continue
            try:
                made.append(json.loads(text))
            except ValueError:
                continue
    return made


def digits(value, places=1):
    return None if value is None else round(float(value), places)


def rank(ordered, permille):
    """Nearest rank in integers, as the scorecard takes it."""
    return ordered[max(0, (permille * len(ordered) + 999) // 1000 - 1)]


def summary(values, places=1):
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        return None
    return {"n": len(ordered), "p50": digits(rank(ordered, 500), places), "p99": digits(rank(ordered, 990), places),
            "max": digits(ordered[-1], places), "min": digits(ordered[0], places)}


def median(values):
    ordered = sorted(value for value in values if value is not None)
    return rank(ordered, 500) if ordered else None


def stamp(seconds):
    return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- radio clock (TS 38.211 5.3.1), as the stream has it
def slot_start_tc(scs_khz, absolute_slot):
    mu = (15, 30, 60, 120).index(scs_khz)
    per_subframe = 1 << mu
    whole, inside = absolute_slot // per_subframe, absolute_slot % per_subframe
    symbols = 14 * inside
    half = 7 * per_subframe
    long_prefixes = (symbols + half - 1) // half
    return whole * TC_PER_MS + symbols * ((2192 * 64) >> mu) + long_prefixes * 1024


def tc_to_ns(tc):
    return (tc * 3125 + 3072) // 6144


def sample_ns(clock_map, scs_khz, release_ns, absolute_slot, t_tc):
    if clock_map == "release_is_slot_end":
        return release_ns - tc_to_ns(slot_start_tc(scs_khz, absolute_slot + 1) - t_tc)
    return release_ns + tc_to_ns(t_tc - slot_start_tc(scs_khz, absolute_slot))


def opaque_key(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


# ---------------------------------------------------------------- where things are
def deployments_of(path):
    """The deployment directories under a path, at most three levels down, in the order of their names."""
    if (path / START_FILE).is_file():
        return [path]
    found = []
    for pattern in ("*/" + START_FILE, "*/*/" + START_FILE, "*/*/*/" + START_FILE):
        found += [item.parent for item in path.glob(pattern)]
    return sorted(set(found))


def drivers_of(path):
    """The output directories of drivers in a run: the run itself or a directory in it that holds a grade."""
    found = [path] if (path / GRADE_FILE).is_file() else []
    found += sorted(item for item in path.iterdir() if item.is_dir() and (item / GRADE_FILE).is_file())
    return found


def relocated(text, visit_dir, marker):
    """A path of a request, under the directory in which the visit lies now."""
    if not text:
        return None
    path = Path(text)
    if path.exists():
        return path
    if marker in text:
        moved = visit_dir / text.split(marker, 1)[1]
        if moved.exists():
            return moved
    return None


# ---------------------------------------------------------------- one visit
def visit_entry(record):
    """What visits.jsonl says of a visit, without its counts."""
    facts = record.get("facts") or {}
    made = {key: record.get(key) for key in ("visit", "scenario", "loop", "position", "warmup", "graded_loop", "state",
                                             "verdict", "first_failed", "problem", "phases", "figures", "times",
                                             "t_started_ns", "t_ended_ns", "retention")}
    made["checks"] = {item.get("check"): item.get("state") for item in record.get("checks") or []}
    made["duration_s"] = (record.get("duration") or {}).get("s")
    transition = record.get("transition") or {}
    made["transition"] = {key: transition.get(key) for key in ("ms", "from", "wrap", "basis")} if transition else None
    made["processes"] = {role: {key: found.get(key) for key in ("kind", "cpus", "ended_by", "status", "pid")}
                         for role, found in (facts.get("processes") or {}).items() if isinstance(found, dict)}
    made["runtime"], made["sharing"], made["fault"] = facts.get("runtime"), facts.get("sharing"), facts.get("fault")
    made["live_lines"] = facts.get("live_lines")
    return made


def radio_of(visit_dir):
    """The jobs of the paced schedule of a visit: ({opaque key: release line}, summary) or ({}, None)."""
    path = visit_dir / RELEASES
    if not path.is_file():
        return {}, None
    lines = lines_of(path)
    by_key, rows = {}, []
    first = min((line["t_release_ns"] for line in lines if line.get("t_release_ns") is not None), default=None)
    for line in lines:
        if line.get("opportunity_id"):
            by_key[opaque_key(line["opportunity_id"])] = line
        release, start, done = line.get("t_release_ns"), line.get("t_start_ns"), line.get("t_done_ns")
        decodes = line.get("decodes") or []
        rows.append({"sequence": line.get("sequence"), "outcome": line.get("outcome"),
                     "t_in_schedule_s": digits((release - first) / 1e9, 4) if release is not None else None,
                     "t_release_ns": release, "t_done_ns": done,
                     "lateness_us": digits((start - release) / 1e3) if None not in (start, release) else None,
                     "service_us": digits(decodes[0].get("service_us")) if decodes else None,
                     "release_to_done_us": digits((done - release) / 1e3) if None not in (done, release) else None,
                     "fill_us": digits(line.get("fill_us"))})
    whole = [row for row in rows if row["release_to_done_us"] is not None]
    slowest = sorted(whole, key=lambda row: -row["release_to_done_us"])
    return by_key, {
        "releases": len(rows), "outcomes": {name: sum(row["outcome"] == name for row in rows)
                                            for name in sorted({str(row["outcome"]) for row in rows})},
        "lateness_us": summary(row["lateness_us"] for row in rows),
        "service_us": summary(row["service_us"] for row in rows),
        "release_to_done_us": summary(row["release_to_done_us"] for row in rows),
        "beyond_500_us": [row for row in slowest if row["release_to_done_us"] > 500.0][:LATE_LIMIT],
        "beyond_500_us_count": sum(row["release_to_done_us"] > 500.0 for row in whole),
        "slowest": slowest[:SLOWEST]}


def owners_of(moments, first):
    """The time of one window by owner in us, from its moments in ns; a step without both of its marks is left out."""
    made = {}
    if first is not None and moments.get("last_sample") is not None:
        made["air.first_to_last_sample"] = digits((moments["last_sample"] - first) / 1e3, 2)
    for name, start, end in OWNER_STEPS:
        if moments.get(start) is not None and moments.get(end) is not None:
            made[name] = digits((moments[end] - moments[start]) / 1e3, 2)
    return made


def window_of(line, spec, releases):
    """One scored window: its times in us after its last sample, or None when a line cannot be placed."""
    contributing, time = line["contributing"], line["time"]
    clock_map, scs = spec["clock_map"], spec["scs_khz"]
    radio, moments = None, {}
    if clock_map in LIVE_MAPS:
        head, tail = releases[contributing[0]["opportunity"]], releases[contributing[-1]["opportunity"]]
        first = sample_ns(clock_map, scs, head["t_release_ns"], contributing[0]["absolute_slot"], time["t_first_sample"])
        final = sample_ns(clock_map, scs, tail["t_release_ns"], contributing[-1]["absolute_slot"], time["t_last_sample"])
        decodes = tail.get("decodes") or [{}]
        radio = {"release": tail.get("t_release_ns"), "job_start": tail.get("t_start_ns"),
                 "decode_start": decodes[0].get("t_start_ns"), "decode_callback": decodes[0].get("t_callback_ns"),
                 "job_done": tail.get("t_done_ns")}
        moments.update({name: value for name, value in radio.items() if value is not None})
        radio = {name: digits((value - final) / 1e3) for name, value in radio.items() if value is not None}
        radio["service_us"] = digits(decodes[0].get("service_us"))
        radio["outcomes"] = [releases[item["opportunity"]].get("outcome") for item in contributing]
    elif clock_map == "ready_is_last_sample":
        final = line["t_ready_ns"]
        first = final - tc_to_ns(time["t_last_sample"] - time["t_first_sample"])
    else:
        return None
    at = {"last_sample": final, "ready": line.get("t_ready_ns"), "publish": line.get("t_publish_ns"),
          "window": line.get("t_window_ns")}
    for name, value in (line.get("marks") or {}).items():
        at[name[2:-3] if name.startswith("t_") and name.endswith("_ns") else name] = value
    at["decision"] = line["t_decision_ns"]
    moments.update({name: value for name, value in at.items() if value is not None})
    wait = None
    if moments.get("notify") is not None and moments.get("publish") is not None:
        wait = digits((moments["notify"] - moments["publish"]) / 1e3, 2)
    window = line.get("window") or {}
    return {"episode": window.get("episode"), "period": window.get("period", window.get("last_period")),
            "line": line.get("line"), "sequence": (line.get("trigger") or {}).get("sequence"),
            "t_first_sample_ns": first, "t_last_sample_ns": final, "t_decision_ns": line["t_decision_ns"],
            "latency_us": digits((line["t_decision_ns"] - first) / 1e3),
            "at_us": {name: digits((value - final) / 1e3) for name, value in at.items() if value is not None},
            "radio_us": radio, "frontend_us": digits(line["frontend_ns"] / 1e3) if line.get("frontend_ns") is not None else None,
            "infer_us": digits(line["infer_ns"] / 1e3) if line.get("infer_ns") is not None else None,
            "present": (line.get("decision") or {}).get("present"),
            "wait_us": wait, "owners_us": owners_of(moments, first)}


def waits_of(lines):
    """How long the last record of every window with a decision waited for the consumer, as the S4.5 driver counts it."""
    waits = []
    for line in lines:
        seen, published = (line.get("marks") or {}).get("t_notify_ns"), line.get("t_publish_ns")
        if line.get("t_decision_ns") is not None and seen is not None and published is not None:
            waits.append((seen - published) / 1000.0)
    if not waits:
        return None
    ordered = sorted(waits)
    return {"windows": len(waits), "over_100_us": sum(wait > GAP_US for wait in waits),
            "over_1_ms": sum(wait > LONG_WAIT_US for wait in waits),
            "median_us": digits(ordered[(len(ordered) - 1) // 2], 2), "p99_us": digits(rank(ordered, 990), 2),
            "largest_us": digits(ordered[-1], 2)}


def branch_of(spec, visit_dir, marker, releases, figures):
    """The scored windows of one sensing branch of a visit, from its decision lines."""
    made = {"branch": spec.get("branch"), "clock_map": spec.get("clock_map"), "deadline_us": spec.get("deadline_us")}
    path = relocated(spec.get("decisions"), visit_dir, marker)
    if path is None:
        made["problem"] = "the decision lines of the branch are not in the visit"
        return made
    lines = lines_of(path)
    made["lines"] = len(lines)
    made["statuses"] = {name: sum(str(line.get("status")) == name for line in lines)
                        for name in sorted({str(line.get("status")) for line in lines})}
    try:
        made["waits"] = waits_of(lines)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        made["waits"] = {"problem": repr(error)}
    windows, unplaced = [], 0
    for line in lines:
        if line.get("status") != "ok" or not line.get("contributing") or not line.get("time"):
            continue
        try:
            found = window_of(line, spec, releases)
        except (KeyError, TypeError, ValueError, IndexError):
            found = None
        if found is None:
            unplaced += 1
        else:
            windows.append(found)
    made["runtime"] = next((line.get("runtime") for line in lines if line.get("runtime")), None)
    made["device"] = next((line.get("device") for line in lines if line.get("device")), None)
    made["engine"] = next(((line.get("engine") or {}).get("backend") for line in lines if line.get("engine")), None)
    made["scored"], made["unplaced"] = len(windows), unplaced
    if not windows:
        return made
    deadline = spec.get("deadline_us")
    if deadline is None:
        deadline = ((figures or {}).get("sensing") or {}).get(spec.get("branch"), {}).get("deadline_us")
    names = sorted({name for window in windows for name in window["at_us"]},
                   key=lambda name: median([window["at_us"][name] for window in windows if name in window["at_us"]]))
    middle = {(a, b): median([window["at_us"][b] - window["at_us"][a] for window in windows
                              if a in window["at_us"] and b in window["at_us"]]) for a, b in zip(names, names[1:])}
    start = min(window["t_first_sample_ns"] for window in windows)
    for window in windows:
        window["t_in_schedule_s"] = digits((window["t_first_sample_ns"] - start) / 1e9, 4)
        steps = [[a, b, digits(window["at_us"][b] - window["at_us"][a]), digits(middle[(a, b)])]
                 for a, b in zip(names, names[1:]) if a in window["at_us"] and b in window["at_us"]]
        window["steps_us"] = steps  # [from, to, this window, the median of the visit]
        window["largest_excess"] = max(steps, key=lambda step: step[2] - step[3], default=None)
    made["order"] = names
    made["latency_us"] = summary(window["latency_us"] for window in windows)
    made["acquisition_us"] = summary((window["t_last_sample_ns"] - window["t_first_sample_ns"]) / 1e3 for window in windows)
    made["stages_after_last_sample_us"] = {name: summary(window["at_us"].get(name) for window in windows) for name in names}
    made["steps_us"] = {f"{a}>{b}": summary(window["at_us"][b] - window["at_us"][a] for window in windows
                                             if a in window["at_us"] and b in window["at_us"])
                        for a, b in zip(names, names[1:])}
    made["infer_us"] = summary(window["infer_us"] for window in windows)
    made["frontend_us"] = summary(window["frontend_us"] for window in windows)
    owners = sorted({name for window in windows for name in window["owners_us"]})
    made["owners_us"] = {name: summary((window["owners_us"].get(name) for window in windows), 2) for name in owners}
    if windows[0]["radio_us"] is not None:
        made["radio_after_last_sample_us"] = {
            name: summary((window["radio_us"] or {}).get(name) for window in windows)
            for name in ("release", "job_start", "decode_start", "decode_callback", "job_done", "service_us")}
    late = [window for window in windows if deadline is not None and window["latency_us"] > deadline]
    made["late"] = len(late)
    made["late_windows"] = sorted(late, key=lambda window: window["t_decision_ns"])[:LATE_LIMIT]
    made["slowest"] = [window for window in sorted(windows, key=lambda window: -window["latency_us"])
                       if window not in late][:SLOWEST]
    gaps = [window for window in windows if window["wait_us"] is not None and window["wait_us"] > GAP_US]
    made["gaps"] = len(gaps)
    made["gap_windows"] = sorted(gaps, key=lambda window: window["t_decision_ns"])[:LATE_LIMIT]
    # Every latency in units of 0.1 ms, counted: the shape of the tail without the windows themselves.
    spread = {}
    for window in windows:
        key = int(window["latency_us"] // 100)
        spread[key] = spread.get(key, 0) + 1
    made["latency_histogram_100us"] = [[key, spread[key]] for key in sorted(spread)]
    return made


def visit_of(deployment, record):
    made = visit_entry(record)
    visit_dir = deployment / (record.get("directory") or f"loops/{record.get('visit')}")
    marker = "/" + (record.get("directory") or f"loops/{record.get('visit')}") + "/"
    if not visit_dir.is_dir():
        made["problem_here"] = "the directory of the visit is not there"
        return made
    try:
        releases, made["radio_jobs"] = radio_of(visit_dir)
    except (OSError, KeyError, TypeError, ValueError) as error:
        releases, made["radio_jobs"] = {}, {"problem": repr(error)}
    request = visit_dir / REQUEST_FILE
    made["branches"] = []
    if request.is_file():
        try:
            for spec in read_json(request).get("branches") or []:
                try:
                    made["branches"].append(branch_of(spec, visit_dir, marker, releases, record.get("figures")))
                except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
                    made["branches"].append({"branch": spec.get("branch"), "problem": repr(error)})
        except (OSError, ValueError) as error:
            made["problem_here"] = f"request: {error!r}"
    ring = visit_dir / "native" / "estimate" / "ring.json"
    if ring.is_file():
        try:
            made["estimate_ring"] = read_json(ring).get("counts")
        except (OSError, ValueError):
            pass
    return made


# ---------------------------------------------------------------- one stream
def held(record, name):
    return ((record.get("system") or {}).get(name) or {}).get("value") or {}


def stream_of(path):
    records = lines_of(path)
    if not records:
        return {"records": 0}
    rows, by_phase = [], {}
    for index, record in enumerate(records):
        after = records[index + 1] if index + 1 < len(records) else None
        gpu, mps, cpu = held(record, "gpu"), held(record, "mps"), held(record, "cpu")
        # A record carries the duration of the tick before it: the tick of this record is in the next one.
        tick = held(after, "aggregator").get("tick_ms") if after is not None else None
        row = [record.get("seq"), record.get("t_host_ns"), record.get("phase"), record.get("visit"), digits(tick, 3),
               gpu.get("age_s"), gpu.get("utilization_pct"), gpu.get("power_w"), mps.get("age_s"), mps.get("client_count"),
               digits(cpu.get("load"), 4), digits(cpu.get("busiest"), 4), 1 if record.get("state") == "stale" else 0]
        rows.append(row)
        found = by_phase.setdefault(record.get("phase"), {"tick_ms": [], "gpu_utilization_pct": [], "gpu_power_w": [],
                                                           "phy_cpu_load": [], "phy_cpu_busiest": []})
        for name, value in (("tick_ms", tick), ("gpu_utilization_pct", gpu.get("utilization_pct")),
                            ("gpu_power_w", gpu.get("power_w")), ("phy_cpu_load", cpu.get("load")),
                            ("phy_cpu_busiest", cpu.get("busiest"))):
            if value is not None:
                found[name].append(value)
    last = records[-1]
    ended = dict(last.get("ended") or {})
    for bulky in ("counts", "labeled"):
        ended.pop(bulky, None)
    first_gpu = next((held(record, "gpu") for record in records if held(record, "gpu")), {})
    return {"records": len(records), "source": records[0].get("source"), "run_id": records[0].get("run_id"),
            "stale_records": sum(record.get("state") == "stale" for record in records),
            "phases": {str(phase): sum(record.get("phase") == phase for record in records)
                       for phase in sorted({str(record.get("phase")) for record in records})},
            "by_phase": {str(phase): {name: summary(values, 3) for name, values in found.items()}
                         for phase, found in by_phase.items()},
            "samplers": {name: {"with_value": sum(bool(held(record, name)) for record in records),
                                "reasons": sorted({str(((record.get("system") or {}).get(name) or {}).get("reason"))
                                                   for record in records if not held(record, name)})[:3]}
                         for name in ("gpu", "mps", "cpu", "memory", "thermal")},
            "gpu_not_reported": first_gpu.get("not_reported"),
            "gpu_restarts": max((held(record, "gpu").get("restarts") or 0 for record in records), default=0),
            "thermal_max_c": max((held(record, "thermal").get("max_c") or 0 for record in records), default=None),
            "t_first_ns": records[0].get("t_host_ns"), "t_last_ns": last.get("t_host_ns"),
            "ended": ended or None, "tick_columns": TICK_COLUMNS, "ticks": rows}


def ticks_near(stream, t_from_ns, t_to_ns, margin_ns=600_000_000):
    """The rows of a stream whose tick lies near an interval, each with its distance to the end of the interval in ms."""
    if not stream or not stream.get("ticks"):
        return None
    return [{"seq": row[0], "ms_before_decision": digits((t_to_ns - row[1]) / 1e6, 2), "tick_ms": row[4],
             "gpu_age_s": row[5], "mps_age_s": row[8], "phase": row[2],
             "tick_overlaps_window": row[4] is not None and row[1] <= t_to_ns and row[1] + row[4] * 1e6 >= t_from_ns}
            for row in stream["ticks"] if row[1] is not None and t_from_ns - margin_ns <= row[1] <= t_to_ns + margin_ns]


# ---------------------------------------------------------------- the page of a deployment
def page_of(path, start, manifest):
    """What a deployment recorded of its page server, and every line that the server printed."""
    made = {"prepared": (start.get("prepared") or {}).get("page") if isinstance(start, dict) else None,
            "bench": ((manifest.get("bench") or {}).get("page")) if isinstance(manifest, dict) else None}
    log = path / PAGE_LOG
    if not log.is_file():
        made["log"] = None
        return made
    text = log.read_text(encoding="utf-8", errors="replace")
    spoken, other = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            found = json.loads(line)
        except ValueError:
            found = None
        if isinstance(found, dict):
            spoken.append(found)
        else:
            other.append(line[:300])
    events = {}
    for found in spoken:
        events[str(found.get("event"))] = events.get(str(found.get("event")), 0) + 1
    kept = spoken if len(spoken) <= LOG_LINES else spoken[:LOG_LINES // 2] + spoken[-LOG_LINES // 2:]
    made["log"] = {"bytes": log.stat().st_size, "lines": len(spoken), "events": events, "kept": len(kept),
                   "not_json": other[:20], "said": kept}
    return made


# ---------------------------------------------------------------- one deployment, one run
def deployment_of(path, name):
    made = {"name": name}
    start, manifest = None, None
    try:
        start = read_json(path / START_FILE)
        made["start"] = {"operation": start.get("operation"), "run_id": start.get("run_id"),
                         "scenarios": [entry.get("name") for entry in (start.get("scenarios") or {}).get("list") or []],
                         "loops": start.get("loops"), "warmup_loops": start.get("warmup_loops"),
                         "t_start_ns": start.get("t_start_ns"), "levels_status": start.get("levels_status"),
                         "prepared": {key: value for key, value in (start.get("prepared") or {}).items()
                                      if key not in ("lines", "code", "page")},
                         "context": start.get("context")}
    except (OSError, ValueError, AttributeError) as error:
        made["start"] = {"problem": repr(error)}
    if (path / MANIFEST_FILE).is_file():
        try:
            manifest = read_json(path / MANIFEST_FILE)
            kept = {key: value for key, value in manifest.items() if key not in ("visits", "scenarios")}
            visits = manifest.get("visits")
            kept["visits"] = ({key: value for key, value in visits.items() if key != "list"}
                              if isinstance(visits, dict) else visits)
            made["manifest"] = kept
        except (OSError, ValueError, AttributeError) as error:
            made["manifest"] = {"problem": repr(error)}
    try:
        made["page"] = page_of(path, start, manifest)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        made["page"] = {"problem": repr(error)}
    stream = None
    if (path / STREAM_FILE).is_file():
        try:
            stream = stream_of(path / STREAM_FILE)
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
            stream = {"problem": repr(error)}
    made["stream"] = stream
    for word, limit in (("kpi.log", 8192), ("report.txt", REPORT_LIMIT)):
        if (path / word).is_file() and (path / word).stat().st_size <= limit:
            made[word] = (path / word).read_text(errors="replace")
    made["visits"] = []
    visits = path / VISITS_FILE
    for record in lines_of(visits) if visits.is_file() else []:
        if record.get("state") != "ended":
            continue
        entry = visit_of(path, record)
        for branch in entry.get("branches") or []:
            for window in (branch.get("late_windows") or []) + (branch.get("gap_windows") or []):
                if "ticks_near" not in window:
                    window["ticks_near"] = ticks_near(stream, window["t_first_sample_ns"], window["t_decision_ns"])
        made["visits"].append(entry)
    return made


def embedded(directory):
    """The small files directly in a directory: {name: object or text}."""
    made = {}
    for item in sorted(directory.iterdir()):
        if not item.is_file() or item.suffix not in (".json", ".txt") or item.stat().st_size > EMBED_LIMIT:
            continue
        try:
            made[item.name] = read_json(item) if item.suffix == ".json" else item.read_text(errors="replace")
        except (OSError, ValueError) as error:
            made[item.name] = {"problem": repr(error)}
    return made


def top_of(path):
    """The files directly in a run: their names, sizes and times, and the small text files among them."""
    listing, texts = [], {}
    for item in sorted(path.iterdir()):
        if not item.is_file():
            continue
        found = item.stat()
        listing.append([item.name, found.st_size, stamp(found.st_mtime)])
        if item.suffix in (".txt", ".log", ".json") and found.st_size <= TEXT_LIMIT:
            try:
                texts[item.name] = item.read_text(errors="replace")
            except OSError as error:
                texts[item.name] = f"problem: {error!r}"
    return listing, texts


def screens_of(driver, prefix, attach):
    """The sets of screens of a driver: screens.json of each, its pages for the file, and its pictures by name."""
    made = []
    for record in sorted(driver.glob("screens/*/" + SCREENS_FILE)):
        where = record.parent
        found = {"name": where.name, "pages": [], "pictures": []}
        try:
            found[SCREENS_FILE] = read_json(record)
        except (OSError, ValueError) as error:
            found[SCREENS_FILE] = {"problem": repr(error)}
        for page in sorted(where.glob("*.html"))[:PAGES_PER_SET]:
            inside = f"{prefix}/screens/{where.name}/{page.name}"
            attach["pages"].append((page, inside))
            found["pages"].append({"file": inside, "bytes": page.stat().st_size})
        for picture in sorted(where.glob("*.png")):
            inside = f"{prefix}/screens/{where.name}/{picture.name}"
            attach["pictures"].append((picture, inside, where.name, picture.stem))
            found["pictures"].append({"name": picture.name, "bytes": picture.stat().st_size})
        made.append(found)
    return made


def run_of(path, attach):
    made = {"path": str(path), "name": path.name}
    if not path.is_dir():
        made["problem"] = "no such directory"
        return made
    if not (path / START_FILE).is_file():
        try:
            made["files"], made["texts"] = top_of(path)
        except OSError as error:
            made["files"], made["texts"] = None, {"problem": repr(error)}
        if (path / GRADE_FILE).is_file():
            # The run is the output of a driver: its small files are kept once, as the records of the driver.
            made["texts"] = {name: text for name, text in (made["texts"] or {}).items() if not name.endswith(".json")
                             and name != "grade.txt"}
    made["drivers"] = []
    for found in drivers_of(path):
        name = found.name if found != path else "."
        entry = {"name": name}
        try:
            entry["records"] = embedded(found)
            entry["screens"] = screens_of(found, path.name if found == path else f"{path.name}/{name}", attach)
        except (OSError, ValueError) as error:
            entry["problem"] = repr(error)
        made["drivers"].append(entry)
    made["deployments"] = []
    for found in deployments_of(path):
        name = str(found.relative_to(path)) if found != path else found.name
        print(f"summarize_results: {path.name}: {name}", flush=True)
        made["deployments"].append(deployment_of(found, name))
    return made


def checkout_of():
    """What git says of the checkout in which this runs. Nothing is changed."""
    made = {}
    for name, command in (("head", ["git", "rev-parse", "HEAD"]),
                          ("log", ["git", "log", "-8", "--format=%H|%an <%ae>|%cn <%ce>|%cI|%s"]),
                          ("status", ["git", "status", "--short"])):
        try:
            found = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
            made[name] = found.stdout.strip().splitlines()[:40] if found.returncode == 0 else f"status {found.returncode}"
        except (OSError, subprocess.SubprocessError) as error:
            made[name] = repr(error)
    return made


# ---------------------------------------------------------------- what the terminal shows
def middle_of(branches, name, field="p50"):
    return median([((branch.get("owners_us") or {}).get(name) or {}).get(field) for branch in branches])


def owners_said(branches):
    parts = []
    for label, name in OWNER_LINE:
        value = middle_of(branches, name)
        if value is None and name == "transport":
            # A branch that is fed without the receiver has no callback: its transport starts at the record.
            label, value = "transport from the record", middle_of(branches, "transport_from_ready")
        if value is not None:
            parts.append(f"{label} {value:g}")
    latency = [branch.get("latency_us") or {} for branch in branches]
    whole = median([found.get("p50") for found in latency])
    worst = max((found.get("max") for found in latency if found.get("max") is not None), default=None)
    tail = max((found.get("p99") for found in latency if found.get("p99") is not None), default=None)
    return " | ".join(parts) + (f" | first sample to decision {whole:g} (largest p99 {tail:g}, max {worst:g})"
                               if whole is not None else "")


def page_said(page):
    bench = (page or {}).get("bench")
    if not isinstance(bench, dict) or not bench.get("server"):
        return "page: no server"
    items = bench.get("attachments") or []
    process, records, frames = bench.get("process") or {}, bench.get("records") or {}, bench.get("frames") or {}
    events = ((page.get("log") or {}).get("events")) or {}
    waited = (((page.get("prepared") or {}).get("waited")) or {})
    return (f"page: took {bench.get('expect')}, waited {digits(waited.get('s'))} s, {len(items)} attachment(s) "
            f"({', '.join(str(item.get('declared')) + ' ' + str((item.get('observed') or {}).get('kind')) for item in items)}); "
            f"refused {bench.get('refused') or {}}; log events {events}; {frames.get('emitted')} frames, "
            f"{records.get('coalesced')} unsent, {bench.get('dropped')} lost; "
            f"{process.get('cpu_s')} s of CPU in {digits(process.get('wall_s'))} s")


def digest(runs):
    lines = []
    for run in runs:
        if run.get("problem"):
            lines.append(f"{run['name']}: {run['problem']}")
            continue
        last = [line for line in ((run.get("texts") or {}).get("summary.txt") or "").splitlines()
                if line.startswith("Sprint ")]
        lines.append(f"{run['name']}: {len(run['deployments'])} deployment(s), {len(run['drivers'])} driver record(s)"
                     + (f"; {last[-1][:90]}" if last else ""))
        for driver in run["drivers"]:
            grade = (driver.get("records") or {}).get(GRADE_FILE) or {}
            sets = driver.get("screens") or []
            lines.append(f"  driver {driver['name']}: {grade.get('selector')} judgment {grade.get('judgment')}, "
                         f"{grade.get('cases_passed')} case(s) and {grade.get('checks_passed')} check(s) passed, "
                         f"hardware gate {str(grade.get('hardware_gate'))[:40]}; "
                         f"{sum(len(found['pages']) for found in sets)} page(s) and "
                         f"{sum(len(found['pictures']) for found in sets)} picture(s) of screens")
        for deployment in run["deployments"]:
            stream = deployment.get("stream") or {}
            visits = deployment["visits"]
            late, waits, native = {}, [0, 0, 0, 0, 0.0], {}
            for visit in visits:
                for branch in visit.get("branches") or []:
                    found = branch.get("waits")
                    if isinstance(found, dict) and found.get("windows"):
                        waits[0] += found["windows"]
                        waits[1] += found["over_100_us"]
                        waits[2] += found["over_1_ms"]
                        waits[3] += bool(found["over_100_us"])
                        waits[4] = max(waits[4], found["largest_us"] or 0.0)
                    if not branch.get("scored"):
                        continue
                    key = f"{branch.get('branch')}/{branch.get('runtime')}"
                    found = late.setdefault(key, [0, 0, 0])
                    found[0] += branch.get("scored") or 0
                    found[1] += branch.get("late") or 0
                    found[2] += bool(branch.get("late"))
                    if branch.get("runtime") == "native" and branch.get("owners_us"):
                        native.setdefault((visit.get("scenario"), branch.get("branch")), []).append(
                            (bool(visit.get("warmup")), branch))
            running = ((stream.get("by_phase") or {}).get("running") or {}).get("tick_ms") or {}
            lines.append(f"  {deployment['name']}: {len(visits)} visit(s), "
                         f"{sum(visit.get('verdict') == 'functions' for visit in visits)} function; stream "
                         + (f"{stream.get('records')} records, tick while running {running.get('p50')} / "
                            f"{running.get('p99')} / {running.get('max')} ms (p50 / p99 / max)"
                            if stream.get("records") else "none")
                         + "; " + "; ".join(f"{key}: {found[1]} late of {found[0]} scored in {found[2]} visit(s)"
                                            for key, found in sorted(late.items())))
            lines.append(f"    {page_said(deployment.get('page'))}")
            if waits[0]:
                lines.append(f"    waits of the last record for the consumer: {waits[1]} of {waits[0]} windows over "
                             f"{GAP_US:g} us in {waits[3]} visit(s), {waits[2]} over 1 ms, largest {waits[4]:g} us")
            for (scenario, branch_name), found in sorted(native.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
                counted = [branch for warmup, branch in found if not warmup] or [branch for _, branch in found]
                lines.append(f"    {scenario} {branch_name}, median of {len(counted)} visit(s) in us: {owners_said(counted)}")
            for visit in visits:
                for branch in visit.get("branches") or []:
                    if branch.get("runtime") != "native":
                        continue
                    for window in branch.get("late_windows") or []:
                        step = window.get("largest_excess")
                        near = [tick for tick in window.get("ticks_near") or [] if tick["tick_overlaps_window"]]
                        lines.append(f"    LATE {visit['visit']} {branch['branch']} line {window['line']} at "
                                     f"{window['t_in_schedule_s']} s: {window['latency_us']} us against "
                                     f"{branch['deadline_us']} us"
                                     + (f"; most of it {step[0]} > {step[1]}: {step[2]} us where the median is {step[3]} us"
                                        if step else "")
                                     + (f"; a tick of the aggregator overlaps it (seq {near[0]['seq']}, {near[0]['tick_ms']} "
                                        f"ms, MPS query {'in' if near[0]['mps_age_s'] == 0 else 'not in'} that tick)"
                                        if near else "; no tick of the aggregator overlaps it"
                                        if window.get("ticks_near") is not None else "; no stream beside it"))
                    for window in branch.get("gap_windows") or []:
                        lines.append(f"    GAP  {visit['visit']} {branch['branch']} line {window['line']} at "
                                     f"{window['t_in_schedule_s']} s: its last record waited {window['wait_us']} us; "
                                     f"latency {window['latency_us']} us against {branch['deadline_us']} us")
    return lines


def picture_rank(found):
    _, _, where, stem = found
    for index, (name, ending) in enumerate(PICTURE_ORDER):
        if where == name and stem.endswith(ending):
            return index
    return len(PICTURE_ORDER)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path, help="gate runs, driver outputs or deployments")
    parser.add_argument("--output", type=Path, default=Path.home() / "results-summary.zip")
    parser.add_argument("--pictures", type=int, default=2,
                        help="how many pictures of the screens go into the file (default 2; 0 for none)")
    args = parser.parse_args(argv)
    runs = args.runs
    if not runs:
        found = sorted(item for item in Path("results/runs").glob("s45-*") if (item / "live_gui").is_dir())
        if not found:
            parser.exit(2, "summarize_results: no results/runs/s45-* with a live_gui here: name a run\n")
        runs = [found[-1]]
    attach = {"pages": [], "pictures": []}
    made = {"schema": SCHEMA, "made_utc": stamp(datetime.datetime.now(datetime.timezone.utc).timestamp()),
            "host": platform.node(), "python": platform.python_version(), "machine": platform.machine(),
            "kernel": platform.release(), "checkout": checkout_of(), "runs": [run_of(path, attach) for path in runs]}
    chosen = sorted(attach["pictures"], key=lambda found: (picture_rank(found), found[1]))[:max(0, args.pictures)]
    made["attached"] = {"pages": [inside for _, inside in attach["pages"]],
                        "pictures": [inside for _, inside, _, _ in chosen]}
    made["digest"] = digest(made["runs"])
    data = json.dumps(made, sort_keys=True, separators=(",", ":")).encode("ascii")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("summary.json", data)
        for path, inside in attach["pages"]:
            archive.write(path, inside)
        for path, inside, _, _ in chosen:
            archive.write(path, inside, compress_type=zipfile.ZIP_STORED)
    print("\n".join(made["digest"]))
    print(f"summarize_results: {args.output}: {args.output.stat().st_size} bytes; summary.json {len(data)} bytes before "
          f"compression, {len(attach['pages'])} page(s), {len(chosen)} picture(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
