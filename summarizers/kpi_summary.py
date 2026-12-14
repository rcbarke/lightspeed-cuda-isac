#!/usr/bin/env python3
"""A summary of the KPI stream evidence of ocudu-cuda-isac runs that is small enough to send.

    isac/bin/python ~/kpi_summary.py [--output FILE] [RUN ...]

Run it from the root of the checkout, and keep this file outside the checkout. RUN is a gate
run (results/runs/s44-...), the output directory of a driver (.../kpi_stream, .../advisor_demo)
or one deployment (a directory with deployment.json). Without RUN it takes the newest
results/runs/s44-* run. A RUN that does not exist is noted and skipped.

It opens every file for reading and writes one file, ~/kpi-summary.json.gz unless --output
names another, and prints a short digest. Per run it keeps:

  * the small records of the gate (summary.txt, and every .json and .txt directly under
    kpi_stream), as they are;
  * per deployment its manifest facts and one compact entry per visit from visits.jsonl: the
    verdict, the checks, the figures of the scorecard, the transition and the phases;
  * per visit and sensing branch, from the decision lines and the release lines: the latency of
    every scored window against its deadline, the time of each stage of a window after its last
    sample (median, 99th percentile, largest), and the late windows and the three slowest ones
    with every stage and the radio job of their last slot;
  * per visit the radio jobs: lateness, service and release to done, and the slowest ones;
  * per stream (kpi.jsonl) its last record without the counts, the tick time of the aggregator
    and the host samples by phase, and one short row per record, so that any event above can be
    laid beside what the aggregator did in that half second.

Standard library only. It imports nothing of the checkout.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

SCHEMA = "kpi-summary/v1"
START_FILE, VISITS_FILE, MANIFEST_FILE, STREAM_FILE = "deployment.json", "visits.jsonl", "manifest.json", "kpi.jsonl"
REQUEST_FILE = "recount.request.json"
RELEASES = Path("native") / "pacing" / "releases.jsonl"
TC_PER_MS = 480 * 4096
LIVE_MAPS = ("release_is_slot_end", "release_is_slot_start")
EMBED_LIMIT = 512 * 1024
LATE_LIMIT, SLOWEST = 12, 3
TICK_COLUMNS = ["seq", "t_host_ns", "phase", "visit", "tick_ms", "gpu_age_s", "gpu_utilization_pct", "gpu_power_w",
                "mps_age_s", "mps_clients", "phy_cpu_load", "phy_cpu_busiest", "stale"]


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
    ordered = sorted(values)
    return rank(ordered, 500) if ordered else None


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


def window_of(line, spec, releases):
    """One scored window: its times in us after its last sample, or None when a line cannot be placed."""
    contributing, time = line["contributing"], line["time"]
    clock_map, scs = spec["clock_map"], spec["scs_khz"]
    radio = None
    if clock_map in LIVE_MAPS:
        head, tail = releases[contributing[0]["opportunity"]], releases[contributing[-1]["opportunity"]]
        first = sample_ns(clock_map, scs, head["t_release_ns"], contributing[0]["absolute_slot"], time["t_first_sample"])
        final = sample_ns(clock_map, scs, tail["t_release_ns"], contributing[-1]["absolute_slot"], time["t_last_sample"])
        decodes = tail.get("decodes") or [{}]
        radio = {"release": tail.get("t_release_ns"), "job_start": tail.get("t_start_ns"),
                 "decode_start": decodes[0].get("t_start_ns"), "decode_callback": decodes[0].get("t_callback_ns"),
                 "job_done": tail.get("t_done_ns")}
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
    window = line.get("window") or {}
    return {"episode": window.get("episode"), "period": window.get("period", window.get("last_period")),
            "line": line.get("line"), "sequence": (line.get("trigger") or {}).get("sequence"),
            "t_first_sample_ns": first, "t_last_sample_ns": final, "t_decision_ns": line["t_decision_ns"],
            "latency_us": digits((line["t_decision_ns"] - first) / 1e3),
            "at_us": {name: digits((value - final) / 1e3) for name, value in at.items() if value is not None},
            "radio_us": radio, "frontend_us": digits(line["frontend_ns"] / 1e3) if line.get("frontend_ns") is not None else None,
            "infer_us": digits(line["infer_ns"] / 1e3) if line.get("infer_ns") is not None else None,
            "present": (line.get("decision") or {}).get("present")}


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
    if windows[0]["radio_us"] is not None:
        made["radio_after_last_sample_us"] = {
            name: summary((window["radio_us"] or {}).get(name) for window in windows)
            for name in ("release", "job_start", "decode_start", "decode_callback", "job_done", "service_us")}
    late = [window for window in windows if deadline is not None and window["latency_us"] > deadline]
    made["late"] = len(late)
    made["late_windows"] = sorted(late, key=lambda window: window["t_decision_ns"])[:LATE_LIMIT]
    made["slowest"] = [window for window in sorted(windows, key=lambda window: -window["latency_us"])
                       if window not in late][:SLOWEST]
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
                except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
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
            "ended": ended or None, "tick_columns": TICK_COLUMNS, "ticks": rows}


def ticks_near(stream, t_from_ns, t_to_ns, margin_ns=600_000_000):
    """The rows of a stream whose tick lies near an interval, each with its distance to the end of the interval in ms."""
    if not stream or not stream.get("ticks"):
        return None
    return [{"seq": row[0], "ms_before_decision": digits((t_to_ns - row[1]) / 1e6, 2), "tick_ms": row[4],
             "gpu_age_s": row[5], "mps_age_s": row[8], "phase": row[2],
             "tick_overlaps_window": row[4] is not None and row[1] <= t_to_ns and row[1] + row[4] * 1e6 >= t_from_ns}
            for row in stream["ticks"] if row[1] is not None and t_from_ns - margin_ns <= row[1] <= t_to_ns + margin_ns]


# ---------------------------------------------------------------- one deployment, one run
def deployment_of(path, name):
    made = {"name": name}
    try:
        start = read_json(path / START_FILE)
        made["start"] = {"operation": start.get("operation"), "run_id": start.get("run_id"),
                         "scenarios": [entry.get("name") for entry in (start.get("scenarios") or {}).get("list") or []],
                         "prepared": {key: value for key, value in (start.get("prepared") or {}).items()
                                      if key in ("kpi", "live_decisions", "axes")},
                         "command": (start.get("context") or {}).get("command")}
    except (OSError, ValueError) as error:
        made["start"] = {"problem": repr(error)}
    manifest = path / MANIFEST_FILE
    if manifest.is_file():
        try:
            found = read_json(manifest)
            made["manifest"] = {key: found.get(key) for key in ("operation", "ended_because", "exit_status", "stop_reason",
                                                                "loops", "visits", "visited", "unvisited", "durations",
                                                                "t_start_ns", "t_end_ns", "transitions", "open")}
        except (OSError, ValueError) as error:
            made["manifest"] = {"problem": repr(error)}
    stream = None
    if (path / STREAM_FILE).is_file():
        try:
            stream = stream_of(path / STREAM_FILE)
        except (OSError, KeyError, TypeError, ValueError) as error:
            stream = {"problem": repr(error)}
    made["stream"] = stream
    log = path / "kpi.log"
    if log.is_file() and log.stat().st_size <= 8192:
        made["kpi_log"] = log.read_text(errors="replace")
    made["visits"] = []
    visits = path / VISITS_FILE
    for record in lines_of(visits) if visits.is_file() else []:
        if record.get("state") != "ended":
            continue
        entry = visit_of(path, record)
        for branch in entry.get("branches") or []:
            for window in branch.get("late_windows") or []:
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


def run_of(path):
    made = {"path": str(path), "name": path.name}
    if not path.is_dir():
        made["problem"] = "no such directory"
        return made
    if (path / "summary.txt").is_file():
        made["summary.txt"] = (path / "summary.txt").read_text(errors="replace")
    records = path / "kpi_stream" if (path / "kpi_stream").is_dir() else path if path.name == "kpi_stream" else None
    if records is not None:
        made["kpi_stream"] = embedded(records)
    made["deployments"] = []
    for found in deployments_of(path):
        name = str(found.relative_to(path)) if found != path else found.name
        print(f"kpi_summary: {path.name}: {name}", flush=True)
        made["deployments"].append(deployment_of(found, name))
    return made


# ---------------------------------------------------------------- what the terminal shows
def digest(runs):
    lines = []
    for run in runs:
        if run.get("problem"):
            lines.append(f"{run['name']}: {run['problem']}")
            continue
        last = [line for line in (run.get("summary.txt") or "").splitlines() if line.startswith("Sprint ")]
        lines.append(f"{run['name']}: {len(run['deployments'])} deployment(s)" + (f"; {last[-1][:90]}" if last else ""))
        for deployment in run["deployments"]:
            stream = deployment.get("stream") or {}
            visits = deployment["visits"]
            late = {}
            for visit in visits:
                for branch in visit.get("branches") or []:
                    if not branch.get("scored"):
                        continue
                    key = f"{branch.get('branch')}/{branch.get('runtime')}"
                    found = late.setdefault(key, [0, 0, 0])
                    found[0] += branch.get("scored") or 0
                    found[1] += branch.get("late") or 0
                    found[2] += bool(branch.get("late"))
            running = ((stream.get("by_phase") or {}).get("running") or {}).get("tick_ms") or {}
            lines.append(f"  {deployment['name']}: {len(visits)} visit(s), "
                         f"{sum(visit.get('verdict') == 'functions' for visit in visits)} function; stream "
                         + (f"{stream.get('records')} records, tick while running {running.get('p50')} / "
                            f"{running.get('p99')} / {running.get('max')} ms (p50 / p99 / max)"
                            if stream.get("records") else "none")
                         + "; " + "; ".join(f"{key}: {found[1]} late of {found[0]} scored in {found[2]} visit(s)"
                                            for key, found in sorted(late.items())))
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
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path, help="gate runs, driver outputs or deployments")
    parser.add_argument("--output", type=Path, default=Path.home() / "kpi-summary.json.gz")
    args = parser.parse_args(argv)
    runs = args.runs
    if not runs:
        found = sorted(item for item in Path("results/runs").glob("s44-*") if (item / "kpi_stream").is_dir())
        if not found:
            parser.exit(2, "kpi_summary: no results/runs/s44-* with a kpi_stream here: name a run\n")
        runs = [found[-1]]
    made = {"schema": SCHEMA, "runs": [run_of(path) for path in runs]}
    made["digest"] = digest(made["runs"])
    data = json.dumps(made, sort_keys=True, separators=(",", ":")).encode("ascii")
    with gzip.open(args.output, "wb", compresslevel=9) as handle:
        handle.write(data)
    print("\n".join(made["digest"]))
    print(f"kpi_summary: {args.output}: {args.output.stat().st_size} bytes ({len(data)} before compression)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
