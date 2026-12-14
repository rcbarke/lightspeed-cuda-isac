#!/usr/bin/env python3
"""One summary of every accepted sprint and of every demonstration of ocudu-cuda-isac, small enough to send.

    isac/bin/python summarizers/summarize_all_results.py [--root DIR] [--runs DIR] [--data DIR] [--output FILE] [--demos N]

It lies in summarizers/ of the checkout since 2026-12-14, beside summarize_demo_results.py, and
the top of the checkout is the directory above. A copy that lies alone at the top of a checkout,
where the file was kept before, takes its own directory as that top. Run it on the host that
holds results/runs/. It takes no run as an argument: it finds them.

  * A gate run is a directory results/runs/sNN-HOST-TIME with a summary.txt (s0, s11, s12, s21 to
    s24, s2, s31 to s36, s52, s41 to s45, and any later prefix). Of the runs of one prefix one is
    read, the run of record: the newest that ended ACCEPTED without a FAIL line and that the
    documents of the checkout name, else the newest that ended ACCEPTED, else the newest. Every
    other run of the prefix is listed with its verdict and is not read further.
  * A demonstration is a directory under results/runs/ with a deployment.json (demo-HOST-TIME).
    Every one is read (--demos N keeps the newest N), and so is every deployment inside the gate
    runs of record: test, continuous and the impact arms of advisor_demo, kpi_stream and live_gui.
  * An episode set or pair is a directory under data/episodes/ with a manifest.json.

It opens every file for reading and writes one file, ~/all-results-summary.zip unless --output
names another, with two members, and prints the first three sections of the digest:

  digest.md     for a person. 1, the ledger of the sprints: run of record, commit, verdict, gate
                lines, cases, checks, unit tests. 2, the receiver against the DeepSig Table II row
                (Sprint 1.2), with the stages of the resident GPU pipeline. 3, the sensing runtime
                alone on the device (Sprint 3.6) and the arms of two clients of one GPU (Sprint
                4.1). 4, per deployment its scenarios in five tables: the radio side, the sensing
                branches, the time of a window by owner (air time, RAN, transport, ISAC), the GPU
                and the PHY CPUs while it ran, and what a scenario launches; per demonstration
                also its preparation, its plans and its commands. 5, per sprint every PASS, FAIL,
                NOTE and SKIP line of its gate: they state what was measured. 6, the episode sets:
                scene, solver, trajectories and what the tracer recorded.
  summary.json  for a program: the same, with the records behind it and a legend. Per sprint the
                lines of the gate, the grade and the checks of its driver, the small text records
                and the measurement records of the run (comparison.json, table-ii.json,
                runtime_latency.json, mps_pacing.json, model.json, fit.json, ...), each shortened: a
                list of more than 64 items keeps 16 at even distances and its count, a list of more
                than 32 numbers its least, mean and largest, a SHA-256 its first 16 digits. Per
                deployment its start record, its manifest, what it froze before its first visit
                (the lines of its preparation, the plans of its receiver), one row per visit and
                one entry per scenario over the visits that count (the warm-up loop is left out
                where there are others): sums of the counts and, of a latency, the median of the
                visit medians with the largest 99th percentile and the largest value; and what one
                visit of the scenario launched: the sharing of the GPU with its proof, the
                processes with their commands and CPUs, and the runtime that its sensor reports
                (device, engine, captured CUDA graph or not, the stages of the plan of the core).

The time of a window by owner comes from summarize_demo_results.py, which is loaded from the
directory of this file: its figures are the ones that the documents of Sprint 4.4 and 4.5 print.
Without it the deployments keep their counts and lose those times. A problem with one run, one
record or one deployment is written where the entry would be, and the rest is still made.

Standard library only. It writes nothing under the checkout and is evidence of nothing by
itself: a figure that is read from it names the run directory that holds its raw records.
"""

import argparse
import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import zipfile

SCHEMA = "all-results-summary/v1"
DEMO_TOOL = "summarize_demo_results.py"
HOME = "summarizers"  # the directory of the checkout that holds this file and DEMO_TOOL
RUN_NAME = re.compile(r"^(s\d+|demo)-(.+)-(\d{8}T\d{6}Z)$")
NAMED_RUN = re.compile(r"\b(?:s\d+|demo)-[A-Za-z0-9_.-]+?-\d{8}T\d{6}Z\b")
FIRST_LINE = re.compile(r"^Sprint (\S+) acceptance on (\S+), (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)")
VERDICT_LINE = re.compile(r"^Sprint (\d+(?:\.\d+)?): (.+)$")
COMMIT_LINE = re.compile(r"^commit ([0-9a-f]{7,40})\b")
UNIT_LINE = re.compile(r"unit tests \((\d+) ran, (\d+) skipped\)")
HEX_TEXT = re.compile(r"^[0-9a-f]{40,}$")
GATE_KINDS = ("PASS", "FAIL", "NOTE", "SKIP", "HAND")
START_FILE, GRADE_FILE, SUMMARY_FILE = "deployment.json", "grade.json", "summary.txt"

# Prefix of a run directory, sprint, selector of its driver and what the gate shows, in build order.
SPRINTS = (
    ("s0", "0", None, "a fresh host: environment, pinned sources, Sionna PHY and RT probe, replay fixture"),
    ("s11", "1.1", None, "the pinned OCUDU receiver built as a Release with CUDA"),
    ("s12", "1.2", None, "the DeepSig Table II row and the four-RX smoke on that build"),
    ("s21", "2.1", "grant_fixture", "one legal uplink grant and its transmit reference"),
    ("s22", "2.2", "episode_pair", "a matched target-present/absent channel pair traced with Sionna RT"),
    ("s23", "2.3", "grid_apply", "native channel application Y = g (H X + W) on the receiver grid"),
    ("s24", "2.4", "replay_pusch", "paired decodes through the host and the CUDA PUSCH processor"),
    ("s2", "2", "chain", "the four Sprint 2 runs audited as one chain"),
    ("s31", "3.1", "pilot_ls", "single-port DM-RS least squares on the sparse grid (stage O2)"),
    ("s32", "3.2", "snapshot_ring", "observations published on a bounded ring, audited and timed"),
    ("s33", "3.3", "pilot_features", "radar cube, delay-Doppler view, causal features, a known return"),
    ("s34", "3.4", "presence_head", "one linear presence head trained on receiver-derived records"),
    ("s52", "5.2", "native_estimate", "the receiver's own CUDA channel estimate exported by one patch (stage O3)"),
    ("s35", "3.5", "cusense_frontend", "the cuSense-like front end and location model on that estimate"),
    ("s36", "3.6", "sense_core", "the sensing pipeline in the native core: CUDA kernels and a TensorRT engine"),
    ("s41", "4.1", "mps_pacing", "receiver and sensor paced as two MPS clients of one GPU"),
    ("s42", "4.2", "demo_scorecard", "radio and sensing outcomes reconciled into one scorecard"),
    ("s43", "4.3", "advisor_demo", "the demonstration deployed in two operations on one scenario list"),
    ("s44", "4.4", "kpi_stream", "a live KPI stream derived from the run records"),
    ("s45", "4.5", "live_gui", "the KPIs on a lightweight page"),
)
ORDER = {prefix: index for index, (prefix, _, _, _) in enumerate(SPRINTS)}

# What is read of a run, and how much of it is kept.
SUMMARY_LIMIT = 256 * 1024
TEXT_LIMIT = 24 * 1024
RECORD_LIMIT = 4 * 1024 * 1024
RECORDS_PER_RUN, BYTES_PER_RUN = 90, 1400 * 1024
WALK_DEPTH, WALK_FANOUT = 6, 96
LIST_ITEMS, LIST_KEPT, NUMBERS, DICT_KEYS, DICT_HEAD, TEXT_CHARS, NEST = 64, 16, 32, 72, 36, 6000, 14
TEXTS = re.compile(r"^(verify|s\d+-verify|show-demo|recovered|sources?(-\w+)?|gnb-version|native-tools|smoke-sha256|"
                   r"[a-z0-9]+-grade)\.txt$")
# Records that state a measurement, wherever they lie in a run.
HEADLINE = {
    "comparison.json", "table-ii.json", "smoke.json", "timing_summary.json", "sense-probe.json",
    "known_return.json", "held_out_evaluation.json", "o3_parity.json", "cusense_eval.json", "cusense_reference.json",
    "runtime_parity.json", "runtime_latency.json", "mps_pacing.json", "demo_scorecard.json", "advisor_demo.json",
    "kpi_stream.json", "kpi_parity.json", "live_gui.json", "gui_impact.json", "model.json", "fit.json", "freeze.json",
    "split.json", "training.json", "engine.json", "head.json", "discrepancies.json", "second-reader.json", "payload.json",
    "sionna.json", "core-env.json", "native-env.json", "isac-native.json", "isac-core.json",
    "environment.json", "device.json", "patch-series.json", "recovered.json", "recovered-artifact.json",
    "recovered-account.json", "mps-before.json", "native-build.json", "platform.json", "measurement-conditions.json",
    "reference-environment.json", "receiver-patch.json"}
HEADLINE_PATTERN = re.compile(r"^(simulation-\w+|training-\w+)\.json$")
# Records that only repeat a request, a receipt of hashes or the state of a process.
NOISE = re.compile(r"^(grade|config|launch|grant|native|truth|recover|consumer|mps-after|compile_commands)\b"
                   r"[-\w.]*\.json$|(^|[-_])(plan|spec)([-_.]|$)|receipt|request|ready\.json$|_manifest\.json$")
SAME_NAME = 4  # of a record that lies deeper than the output directory of a driver, per name
SKIP_DIRS = {"loops", "store", "native", "records", "blocks", "episodes", "screens", "fixture-screens", "samples", "windows",
             "refusals", "rows", "recount", "rerun-s2", "CMakeFiles", "__pycache__"}
VISIT_ROWS = 120  # of the rows of a deployment, the newest
PACKAGES = re.compile(r"^(torch|numpy|scipy|sionna|sionna-rt|mitsuba|drjit|tensorrt[-\w]*|onnx|onnxruntime|pybind11|"
                      r"tensorflow|cuda-toolkit|nvidia-cudnn[-\w]*|ocudu-cuda-isac)(==| @ )(.+)$", re.IGNORECASE)

# The stages of the resident GPU pipeline in the order in which the pinned test prints them (scripts/verify_pusch_log.py).
GPU_STAGES = ("Ch estimate", "Setup", "Grid staging", "Demod sync", "Deinterleave", "Rate dematch", "LDPC decode",
              "CRC check", "D2H transfer", "Extract bits", "Join/notify", "SINR readback", "Decoder cfg", "RM cfg",
              "Completion wait*", "TB host copy", "Avg iters query")
# The steps of a window that the tool of Sprint 4.5 names, in the order in which time passes.
OWNER_STEPS = (
    ("air.first_to_last_sample", "air: first to last sample"),
    ("air.last_sample_to_release", "air: last sample to release"),
    ("ran.release_to_decode_start", "RAN: release to decode start"),
    ("ran.pusch_service", "RAN: PUSCH service of the last slot"),
    ("transport.callback_to_ready", "transport: callback to record ready"),
    ("transport.ready_to_publish", "transport: ready to publish"),
    ("transport.publish_to_notify", "transport: publish to notify"),
    ("transport.notify_to_submit", "transport: notify to submit"),
    ("isac.submit_to_ingest", "ISAC: submit to ingest"),
    ("isac.ingest_to_kernels", "ISAC: kernels"),
    ("isac.kernels_to_engine", "ISAC: engine"),
    ("isac.engine_to_decision", "ISAC: detector and decision"),
    ("ran", "RAN"), ("transport", "transport"), ("transport_from_ready", "transport from the record"), ("isac", "ISAC"),
    ("last_sample_to_decision", "last sample to decision"),
)


# ---------------------------------------------------------------- small things
def say(text):
    print(f"summarize_all_results: {text}", file=sys.stderr, flush=True)


def stamp(seconds):
    return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_text(path, limit):
    """The text of a file, or None. A file beyond the limit keeps its head and its tail."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as handle:
            if size <= limit:
                return handle.read().decode("utf-8", "replace")
            first = handle.read(limit // 2)
            handle.seek(size - limit // 2)
            return (first.decode("utf-8", "replace") + f"\n... ({size - limit} bytes left out) ...\n"
                    + handle.read().decode("utf-8", "replace"))
    except OSError:
        return None


def read_json(path):
    with open(path, encoding="utf-8", errors="replace") as handle:
        return json.load(handle)


def ascii_text(text):
    return text.encode("ascii", "backslashreplace").decode("ascii")


def dig(value, *keys, default=None):
    """value[k1][k2]..., or the default where a level is missing."""
    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and isinstance(key, int) and -len(value) <= key < len(value):
            value = value[key]
        else:
            return default
    return default if value is None else value


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def digits(value, places=1):
    return round(float(value), places) if number(value) else None


def rank(ordered, permille):
    """Nearest rank in integers, as the scorecard takes it."""
    return ordered[max(0, (permille * len(ordered) + 999) // 1000 - 1)]


def middle(values):
    ordered = sorted(value for value in values if number(value))
    return rank(ordered, 500) if ordered else None


def largest(values):
    found = [value for value in values if number(value)]
    return max(found) if found else None


def least(values):
    found = [value for value in values if number(value)]
    return min(found) if found else None


def total(values):
    found = [value for value in values if number(value)]
    return sum(found) if found else None


def pooled(items, places=1):
    """Of latency entries with p50, p99 and max: the median of the medians, the largest p99 and the largest value."""
    items = [item for item in items if isinstance(item, dict)]
    if not items:
        return None
    return {"p50": digits(middle(item.get("p50") for item in items), places),
            "p99": digits(largest(item.get("p99") for item in items), places),
            "max": digits(largest(item.get("max") for item in items), places)}


def spread(values, places=2):
    """Count, least, median and largest of some numbers."""
    ordered = sorted(value for value in values if number(value))
    if not ordered:
        return None
    return {"n": len(ordered), "min": digits(ordered[0], places), "p50": digits(rank(ordered, 500), places),
            "max": digits(ordered[-1], places)}


def compact(value, depth=0):
    """A record short enough to send: see the text at the top for what is kept of a list, a text and a hash."""
    if isinstance(value, dict):
        if depth >= NEST:
            return f"({len(value)} keys left out)"
        items = list(value.items())
        kept = items if len(items) <= DICT_KEYS else items[:DICT_HEAD]
        made = {str(key): compact(item, depth + 1) for key, item in kept}
        if len(kept) < len(items):
            made["_more_keys"] = len(items) - len(kept)
        return made
    if isinstance(value, (list, tuple)):
        if depth >= NEST:
            return f"({len(value)} items left out)"
        if len(value) > NUMBERS and all(number(item) for item in value):
            return {"_numbers": len(value), "min": min(value), "mean": sum(value) / len(value), "max": max(value),
                    "head": list(value[:8])}
        if len(value) <= LIST_ITEMS:
            return [compact(item, depth + 1) for item in value]
        # A long list keeps items at even distances, the first and the last among them: a history keeps its shape.
        picked = sorted({round(index * (len(value) - 1) / (LIST_KEPT - 1)) for index in range(LIST_KEPT)})
        return [compact(value[index], depth + 1) for index in picked] + [{"_kept": len(picked), "_of": len(value),
                                                                         "_positions": picked}]
    if isinstance(value, str):
        if HEX_TEXT.match(value):
            return value[:16]
        return value if len(value) <= TEXT_CHARS else value[:TEXT_CHARS] + f"... (+{len(value) - TEXT_CHARS} chars)"
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return value


# ---------------------------------------------------------------- the gate of a run
def gate_of(path):
    """What summary.txt of a run says: sprint, host, start, commit, the lines of the gate and its verdict."""
    made = {"name": path.name, "sprint": None, "accepted": False, "verdict": None}
    text = read_text(path / SUMMARY_FILE, SUMMARY_LIMIT)
    if text is None:
        made["verdict"] = "no summary.txt: the gate did not start, or this is not a gate run"
        return made
    lines = [line.rstrip() for line in text.splitlines()]
    first = FIRST_LINE.match(lines[0]) if lines else None
    if first:
        made["sprint"], made["host"], made["started_utc"] = first.groups()
    counts = {kind: 0 for kind in GATE_KINDS}
    gate, verdicts = [], []
    for line in lines:
        if line[:4] in GATE_KINDS and line[4:6] == "  ":
            counts[line[:4]] += 1
            gate.append(line)
        found = COMMIT_LINE.match(line)
        if found and "commit" not in made:
            made["commit"] = found.group(1)
        found = UNIT_LINE.search(line)
        if found and line.startswith("PASS") and "unit_tests" not in made:
            made["unit_tests"] = {"ran": int(found.group(1)), "skipped": int(found.group(2))}
        if VERDICT_LINE.match(line):
            verdicts.append(line)
    own = [line for line in verdicts if made["sprint"] is None or VERDICT_LINE.match(line).group(1) == made["sprint"]]
    made["accepted"] = bool(own) and VERDICT_LINE.match(own[-1]).group(2).startswith("ACCEPTED") and counts["FAIL"] == 0
    made["verdict"] = verdicts[-1] if verdicts else "no verdict line: the gate did not end"
    made["verdicts"], made["counts"], made["lines"], made["text"] = verdicts, counts, gate, text
    try:
        ended = (path / SUMMARY_FILE).stat().st_mtime
        made["ended_utc"] = stamp(ended)
        if first:
            began = datetime.datetime.strptime(first.group(3), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
            minutes = (ended - began.timestamp()) / 60.0
            made["minutes"] = digits(minutes, 1) if 0 <= minutes <= 24 * 60 else None  # a copied run has another time
    except (OSError, ValueError):
        pass
    return made


def runs_of(root):
    """The directories under results/runs by prefix: ({prefix: [path, ...] oldest first}, [demonstrations], [others])."""
    by_prefix, demos, others = {}, [], []
    if not root.is_dir():
        return by_prefix, demos, others
    for item in sorted(root.iterdir()):
        if not item.is_dir():
            continue
        found = RUN_NAME.match(item.name)
        if (item / START_FILE).is_file():
            demos.append(item)
        elif found and found.group(1) != "demo":
            by_prefix.setdefault(found.group(1), []).append(item)
        else:
            others.append(item.name)
    for paths in by_prefix.values():
        paths.sort(key=lambda path: RUN_NAME.match(path.name).group(3))
    return by_prefix, sorted(demos, key=lambda path: path.name[-16:]), others


def named_in_documents(root):
    """The run names that the documents of the checkout print: the runs of record are among them."""
    names = set()
    for path in [root / "README.md"] + sorted((root / "docs").glob("*/*.md")):
        text = read_text(path, 8 * 1024 * 1024)
        if text:
            names.update(NAMED_RUN.findall(text))
    return names


def of_record(gates, named):
    """The index of the run of record among the gates of one prefix, oldest first, and why it is the one."""
    accepted = [index for index, gate in enumerate(gates) if gate["accepted"]]
    documented = [index for index in accepted if gates[index]["name"] in named]
    if documented:
        return documented[-1], "the newest ACCEPTED run that the documents name"
    if accepted:
        return accepted[-1], "the newest ACCEPTED run; the documents name none of them"
    return len(gates) - 1, "no run of this prefix ended ACCEPTED: the newest is read"


# ---------------------------------------------------------------- the records of a run
def records_of(run, selector):
    """The measurement records of a run, shortened.

    Returns ({relative path: record}, [[path, bytes] left out], [directories not entered]). A record that states a
    measurement is taken wherever it lies; any other JSON file only directly in the run or in the output directory
    of a driver, and not where its name says that it repeats a request.
    """
    found, closed = [], []
    queue = [(run, 0)]
    while queue:
        where, depth = queue.pop(0)
        try:
            items = sorted(where.iterdir())
        except OSError:
            continue
        folders = [item for item in items if item.is_dir() and not item.is_symlink()]
        for item in items:
            if item.suffix != ".json" or not item.is_file():
                continue
            name = item.name
            headline = name in HEADLINE or bool(HEADLINE_PATTERN.match(name)) or name == f"{selector}.json"
            if not headline and (NOISE.search(name) or depth > 2):
                continue
            try:
                size = item.stat().st_size
            except OSError:
                continue
            found.append((0 if headline else 1, depth, str(item.relative_to(run)), item, size))
        if depth >= WALK_DEPTH:
            continue
        if len(folders) > WALK_FANOUT:
            closed.append(f"{where.relative_to(run)}/ ({len(folders)} directories)")
            continue
        for item in folders:
            # Not entered: bulk data, a build tree (the evidence of a build has no CMakeFiles) and a deployment,
            # which is read on its own.
            if item.name in SKIP_DIRS or (item / "CMakeFiles").is_dir() or (item / START_FILE).is_file():
                continue
            queue.append((item, depth + 1))
    kept, left, spent, same = {}, [], 0, {}
    for _, depth, name, item, size in sorted(found, key=lambda entry: entry[:3]):
        if depth > 2:
            same[item.name] = same.get(item.name, 0) + 1
        if size > RECORD_LIMIT or len(kept) >= RECORDS_PER_RUN or spent >= BYTES_PER_RUN \
                or (depth > 2 and same[item.name] > SAME_NAME):
            left.append([name, size])
            continue
        try:
            record = compact(read_json(item))
        except (OSError, ValueError, RecursionError) as error:
            record = {"problem": repr(error)}
        spent += len(json.dumps(record, separators=(",", ":")))
        kept[name] = record
    return kept, left, closed


def drivers_of(run, gate_text):
    """The grade of every driver of a run: its header, and each check with its detail where the gate does not print it."""
    made = []
    candidates = [run] + sorted(item for item in run.iterdir() if item.is_dir())
    for where in candidates:
        if not (where / GRADE_FILE).is_file():
            continue
        entry = {"name": where.name if where != run else "."}
        try:
            grade = read_json(where / GRADE_FILE)
        except (OSError, ValueError) as error:
            entry["problem"] = repr(error)
            made.append(entry)
            continue
        entry["grade"] = {key: compact(value) for key, value in grade.items() if key != "results"}
        checks = []
        for item in grade.get("results") or []:
            if not isinstance(item, dict):
                continue
            check = {key: item.get(key) for key in ("case", "check", "passed")}
            detail = item.get("detail")
            if isinstance(detail, str) and detail not in (gate_text or ""):
                check["detail"] = detail
            checks.append(check)
        entry["checks"] = checks
        made.append(entry)
    return made


def texts_of(run):
    """The small text records directly in a run, and the versions of the packages that matter."""
    texts, packages = {}, None
    for item in sorted(run.iterdir()):
        if not item.is_file():
            continue
        if TEXTS.match(item.name):
            text = read_text(item, TEXT_LIMIT)
            if text and text.strip():
                texts[item.name] = text
        elif item.name == "python-packages.txt":
            packages = {}
            for line in (read_text(item, 512 * 1024) or "").splitlines():
                found = PACKAGES.match(line.strip())
                if found:
                    packages[found.group(1)] = found.group(3)[:80]
        elif item.name == "nvidia-smi-before.txt":
            texts[item.name] = "\n".join((read_text(item, 64 * 1024) or "").splitlines()[:60])
    return texts, packages


def inventory_of(run):
    """How much a run holds: [name, files, bytes] of every entry directly in it, and the totals."""
    entries, files, size = [], 0, 0
    try:
        items = sorted(run.iterdir())
    except OSError:
        return None
    for item in items:
        count, weight_of = 0, 0
        if item.is_dir() and not item.is_symlink():
            for folder, _, names in os.walk(item):
                for name in names:
                    try:
                        weight_of += os.lstat(os.path.join(folder, name)).st_size
                        count += 1
                    except OSError:
                        pass
        else:
            try:
                count, weight_of = 1, item.lstat().st_size
            except OSError:
                continue
        entries.append([item.name + ("/" if item.is_dir() else ""), count, weight_of])
        files, size = files + count, size + weight_of
    return {"files": files, "bytes": size, "entries": entries}


def run_of(run, gate, selector, demo, weigh):
    """Everything that is kept of the run of record of one sprint."""
    made = {key: value for key, value in gate.items() if key != "text"}
    made["selector"] = selector
    try:
        made["drivers"] = drivers_of(run, gate.get("text"))
        made["records"], made["records_left_out"], made["directories_not_entered"] = records_of(run, selector)
        made["texts"], made["packages"] = texts_of(run)
        if weigh:
            made["inventory"] = inventory_of(run)
    except OSError as error:
        made["problem"] = repr(error)
    made["deployments"] = deployments_of(run, demo)
    return made


# ---------------------------------------------------------------- deployments of the demonstration
def checkout_top(here=None):
    """The top of the checkout of this file: the directory above summarizers/, or its own directory where it lies alone."""
    here = Path(here or Path(__file__).resolve().parent)
    return here.parent if here.name == HOME else here


def load_demo_tool(root):
    """summarize_demo_results.py as a module, or (None, why not)."""
    for where in (Path(__file__).resolve().parent, root / HOME, root):
        path = where / DEMO_TOOL
        if not path.is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location("summarize_demo_results", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for name in ("deployment_of", "deployments_of"):
                getattr(module, name)
            return module, None
        except Exception as error:  # the tool is another file: whatever it raises, the rest is still made
            return None, f"{path}: {error!r}"
    return None, f"{DEMO_TOOL} is not beside this file, not in {HOME}/ of the checkout and not at its top"


def lines_of(path):
    made = []
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for text in handle:
                try:
                    made.append(json.loads(text))
                except ValueError:
                    continue
    except OSError:
        pass
    return made


def plain_deployment(path, name):
    """A deployment without the tool of Sprint 4.5: its start record, its manifest and its visits with their figures."""
    made = {"name": name, "visits": [], "stream": None}
    for key, word in (("start", START_FILE), ("manifest", "manifest.json")):
        try:
            made[key] = read_json(path / word)
        except (OSError, ValueError) as error:
            made[key] = {"problem": repr(error)} if (path / word).exists() else None
    if isinstance(made.get("manifest"), dict):
        made["manifest"].pop("scenarios", None)
    for record in lines_of(path / "visits.jsonl"):
        if isinstance(record, dict) and record.get("state") == "ended":
            facts = record.get("facts") or {}
            entry = {key: record.get(key) for key in ("visit", "scenario", "loop", "warmup", "verdict", "first_failed",
                                                      "figures", "times", "transition")}
            entry["duration_s"] = (record.get("duration") or {}).get("s")
            entry.update({key: facts.get(key) for key in ("runtime", "sharing", "fault")})
            entry["processes"] = {role: {key: found.get(key) for key in ("kind", "cpus", "ended_by", "status")}
                                  for role, found in (facts.get("processes") or {}).items() if isinstance(found, dict)}
            made["visits"].append(entry)
    return made


def sums(visits, *keys):
    """The sum of a count over visits, key by key: {name: sum} of the dictionaries at figures[k1][k2]..."""
    made = {}
    for visit in visits:
        found = dig(visit, "figures", *keys)
        if isinstance(found, dict):
            for name, value in found.items():
                if number(value) and name != "allowance_us":
                    made[name] = made.get(name, 0) + value
    return made or None


def latency_of(visits, *keys):
    """Of a latency of the scorecard over visits: the median of the visit medians, the largest p99, the largest value."""
    found = [dig(visit, "figures", *keys) for visit in visits]
    found = [item for item in found if isinstance(item, dict) and item.get("count")]
    if not found:
        return None
    return {"visits": len(found), "count": total(item.get("count") for item in found),
            "p50": digits(middle(item.get("p50") for item in found), 1),
            "p95": digits(largest(item.get("p95") for item in found), 1),
            "p99": digits(largest(item.get("p99") for item in found), 1),
            "max": digits(largest(item.get("max") for item in found), 1),
            "p50_least": digits(least(item.get("p50") for item in found), 1),
            "p50_most": digits(largest(item.get("p50") for item in found), 1)}


def ratio(visits, *keys):
    """[numerator, denominator] summed over visits."""
    found = [dig(visit, "figures", *keys) for visit in visits]
    found = [item for item in found if isinstance(item, list) and len(item) == 2 and all(number(v) for v in item)]
    return [sum(item[0] for item in found), sum(item[1] for item in found)] if found else None


def branch_entry(visits, name):
    """One sensing branch of a scenario, over its visits: the scorecard figures and the decision lines."""
    made = {"deadline_us": middle(dig(visit, "figures", "sensing", name, "deadline_us") for visit in visits),
            "windows": total(dig(visit, "figures", "sensing", name, "windows") for visit in visits),
            "states": sums(visits, "sensing", name, "states"),
            "latency_us": latency_of(visits, "sensing", name, "latency_us"),
            "boundary_us": latency_of(visits, "sensing", name, "boundary_us"),
            "in_band": total(dig(visit, "figures", "sensing", name, "in_band") for visit in visits),
            "position_mean_m": digits(middle(dig(visit, "figures", "sensing", name, "position_mean_m")
                                             for visit in visits), 3)}
    for scope in ("windows", "episodes"):
        made[f"presence_{scope}"] = {word: ratio(visits, "sensing", name, "presence", scope, word)
                                     for word in ("timely_presence", "false_alert", "false_alert_bounds")}
    lines = [branch for visit in visits for branch in visit.get("branches") or []
             if isinstance(branch, dict) and branch.get("branch") == name]
    scored = [branch for branch in lines if branch.get("scored")]
    if not lines:
        return made
    made["decision_lines"] = {
        "visits": len(lines), "visits_scored": len(scored),
        "problems": sorted({str(branch.get("problem")) for branch in lines if branch.get("problem")}) or None,
        **{word: sorted({str(branch[word]) for branch in (lines if word == "clock_map" else scored)
                         if branch.get(word) is not None}) for word in ("runtime", "device", "engine", "clock_map")},
        "scored": total(branch.get("scored") for branch in scored), "late": total(branch.get("late") for branch in scored),
        "waited_over_100_us": total(dig(branch, "waits", "over_100_us") for branch in scored),
        "waited_over_1_ms": total(dig(branch, "waits", "over_1_ms") for branch in scored),
        "longest_wait_us": largest(dig(branch, "waits", "largest_us") for branch in scored)}
    for word in ("latency_us", "acquisition_us", "infer_us", "frontend_us"):
        found = pooled(branch.get(word) for branch in scored)
        if found:
            made["decision_lines"][word] = found
    owners = {step: pooled((dig(branch, "owners_us", step) for branch in scored), 2) for step, _ in OWNER_STEPS}
    owners = {step: found for step, found in owners.items() if found}
    if owners:
        made["owners_us"] = owners
    return made


def gpu_of(ticks, columns, visits):
    """The host while the visits of a scenario ran, from the rows of the stream: GPU, MPS clients and PHY CPUs."""
    if not ticks or not columns:
        return None
    at = {name: index for index, name in enumerate(columns)}
    needed = ("t_host_ns", "phase", "visit", "gpu_utilization_pct", "gpu_power_w", "mps_clients", "phy_cpu_load",
              "phy_cpu_busiest")
    if any(name not in at for name in needed):
        return None
    names = {visit.get("visit") for visit in visits}
    spans = [(dig(visit, "times", "t_first_ns"), dig(visit, "times", "t_last_ns")) for visit in visits]
    spans = [span for span in spans if number(span[0]) and number(span[1])]
    # The stream calls a record "starting" until the first visit of a deployment has ended with a verdict.
    launched = [row for row in ticks if row[at["visit"]] in names and row[at["phase"]] in ("running", "starting")]
    paced = [row for row in ticks if number(row[at["t_host_ns"]])
             and any(first <= row[at["t_host_ns"]] <= last for first, last in spans)]
    made = {"definition": "launched: the records of the stream while the launch of one of these visits was in flight "
                          "(phase running, or starting in the first visit of a deployment); in_schedule: the records "
                          "between the first and the last release of a schedule of these visits. The GPU is sampled "
                          "once a second",
            "schedule_s": spread([(last - first) / 1e9 for first, last in spans], 3)}
    for label, rows in (("launched", launched), ("in_schedule", paced)):
        made[label] = {"records": len(rows),
                       "gpu_power_w": spread(row[at["gpu_power_w"]] for row in rows),
                       "gpu_utilization_pct": spread(row[at["gpu_utilization_pct"]] for row in rows),
                       "mps_clients": spread((row[at["mps_clients"]] for row in rows), 0),
                       "phy_cpu_load": spread((row[at["phy_cpu_load"]] for row in rows), 4),
                       "phy_cpu_busiest": spread((row[at["phy_cpu_busiest"]] for row in rows), 4)}
    return made


def short_path(text):
    """An absolute path as its last two parts: a command of a launch names files of its own visit."""
    parts = text.split("/")
    return text if not text.startswith("/") or len(parts) <= 4 else ".../" + "/".join(parts[-2:])


def launch_of(where):
    """What one visit launched and what its sensors say of themselves, from launch.json and the reports of the sensors.

    The sharing of the GPU with its proof, the order in which the processes started, each process with its command and
    its CPUs, and per sensor its runtime: device, engine, whether the engine is launched as a captured CUDA graph, the
    build of the core and the stages of its plan.
    """
    made = {}
    try:
        launch = read_json(where / "launch.json")
        made["sharing"] = compact(launch.get("sharing"))
        made["order"] = [f"{event.get('role')} {event.get('event')}" for event in launch.get("order") or []
                         if isinstance(event, dict)]
        made["processes"] = [
            {"role": found.get("role"), "kind": found.get("kind"), "cpus": dig(found, "cpus", "applied"),
             "cpus_requested": dig(found, "cpus", "requested"), "env": compact(found.get("env")),
             "cuda": found.get("cuda"), "maps_python": found.get("maps_python"), "ended_by": found.get("ended_by"),
             "status": found.get("status"),
             "command": " ".join(short_path(str(compact(word))) for word in found.get("command") or [])[:TEXT_CHARS]}
            for found in launch.get("processes") or [] if isinstance(found, dict)]
        made["inventories"] = len(launch.get("inventories") or [])
        made["problems"] = compact(launch.get("problems"))
        made["host"] = compact(launch.get("host"))
    except (OSError, ValueError, AttributeError, TypeError) as error:
        made["problem"] = f"launch.json: {error!r}"
    for name, report in (("sensor", "sensor/cusense.json"), ("delay_doppler", "delay-doppler/presence.json")):
        if not (where / report).is_file():
            continue
        try:
            found = read_json(where / report)
            made[name] = compact({key: found.get(key) for key in ("runtime", "counts", "source", "budget_us", "loads")})
        except (OSError, ValueError, AttributeError) as error:
            made[name] = {"problem": repr(error)}
    return made


def scenario_entry(name, visits, stream, deployment=None):
    """One scenario of a deployment over the visits that count."""
    counted = [visit for visit in visits if not visit.get("warmup")] or visits
    first = counted[0]
    made = {"scenario": name, "visits": len(visits), "visits_counted": len(counted),
            "warmup_left_out": len(visits) - len(counted),
            "verdicts": {word: sum(visit.get("verdict") == word for visit in counted)
                         for word in sorted({str(visit.get("verdict")) for visit in counted})},
            "first_failed": sorted({str(visit["first_failed"]) for visit in counted if visit.get("first_failed")}) or None,
            "arm": dig(first, "figures", "arm"), "acquisition": dig(first, "figures", "acquisition"),
            "levels_status": dig(first, "figures", "levels_status"),
            "sharing": first.get("sharing"), "runtime": first.get("runtime"),
            "fault": {key: dig(first, "fault", key) for key in ("kind", "role", "after_ms", "clock", "producer_alive_after")}
            if isinstance(first.get("fault"), dict) else None,
            "takeover": dig(first, "fault", "restarted", "role"),
            "processes": {role: {"kind": found.get("kind"), "cpus": found.get("cpus"), "ended_by": found.get("ended_by")}
                          for role, found in (first.get("processes") or {}).items() if isinstance(found, dict)},
            "duration_s": spread((visit.get("duration_s") for visit in counted), 2),
            "transition_ms": spread((dig(visit, "transition", "ms") for visit in counted), 1),
            "jobs": sums(counted, "jobs"), "allowance_us": dig(first, "figures", "jobs", "allowance_us"),
            "blocks": sums(counted, "blocks"),
            "observations": {stage: sums(counted, "observations", stage)
                             for stage in sorted({stage for visit in counted
                                                  for stage in (dig(visit, "figures", "observations") or {})})} or None,
            "pusch_service_us": latency_of(counted, "service_us"),
            "cold_start_us": spread((dig(visit, "figures", "cold_start_us") for visit in counted), 1)}
    jobs = [visit.get("radio_jobs") for visit in counted if isinstance(visit.get("radio_jobs"), dict)]
    if jobs:
        made["radio_jobs"] = {
            "releases": total(item.get("releases") for item in jobs),
            "outcomes": {word: total(dig(item, "outcomes", word) for item in jobs)
                         for word in sorted({word for item in jobs for word in (item.get("outcomes") or {})})},
            "beyond_500_us": total(item.get("beyond_500_us_count") for item in jobs)}
        for word in ("lateness_us", "service_us", "release_to_done_us"):
            made["radio_jobs"][word] = pooled(item.get(word) for item in jobs)
    rings = [visit.get("estimate_ring") for visit in counted if isinstance(visit.get("estimate_ring"), dict)]
    if rings:
        made["estimate_ring"] = {word: (largest if word == "max_depth" else total)(item.get(word) for item in rings)
                                 for word in sorted({word for item in rings for word in item})}
    branches = sorted({branch for visit in counted for branch in (dig(visit, "figures", "sensing") or {})})
    made["sensing"] = {branch: branch_entry(counted, branch) for branch in branches} or None
    if isinstance(stream, dict):
        made["host"] = gpu_of(stream.get("ticks"), stream.get("tick_columns"), counted)
    if deployment is not None:
        # The first visit that counts and still has its directory stands for the launches of the scenario.
        where = next((deployment / "loops" / str(visit.get("visit")) for visit in counted
                      if (deployment / "loops" / str(visit.get("visit")) / "launch.json").is_file()), None)
        made["launch"] = dict(launch_of(where), visit=where.parent.name + "/" + where.name) if where is not None else None
    return made


def visit_row(visit):
    """One short row of a visit."""
    row = {"visit": visit.get("visit"), "scenario": visit.get("scenario"), "loop": visit.get("loop"),
           "warmup": bool(visit.get("warmup")), "verdict": visit.get("verdict"), "first_failed": visit.get("first_failed"),
           "duration_s": digits(visit.get("duration_s"), 2), "transition_ms": digits(dig(visit, "transition", "ms"), 1),
           "jobs": [dig(visit, "figures", "jobs", "within_allowance"), dig(visit, "figures", "jobs", "offered")],
           "skipped": dig(visit, "figures", "jobs", "skipped"), "overrun": dig(visit, "figures", "jobs", "overrun"),
           "blocks": [dig(visit, "figures", "blocks", "decoded"), dig(visit, "figures", "blocks", "scheduled")],
           "pusch_us": [digits(dig(visit, "figures", "service_us", word), 1) for word in ("p50", "p99", "max")],
           "o3_dropped": dig(visit, "figures", "observations", "o3", "dropped")}
    for name, found in (dig(visit, "figures", "sensing") or {}).items():
        if isinstance(found, dict):
            row[name] = {"latency_us": [digits(dig(found, "latency_us", word), 1) for word in ("p50", "p99", "max")],
                         "states": found.get("states"),
                         "timely_presence": dig(found, "presence", "windows", "timely_presence"),
                         "false_alert": dig(found, "presence", "windows", "false_alert")}
    for branch in visit.get("branches") or []:
        if isinstance(branch, dict) and branch.get("owners_us") and branch.get("branch") in row:
            row[branch["branch"]]["runtime"] = branch.get("runtime")
            row[branch["branch"]]["owners_p50_us"] = {step: dig(branch, "owners_us", step, "p50")
                                                      for step, _ in OWNER_STEPS if dig(branch, "owners_us", step)}
    return row


def frozen_of(path):
    """What a deployment froze before its first visit.

    The scenario list of its start record with the rules beside it (each scenario with its arm, its role, its axes,
    its controls and the streams it produces), the lines of its preparation and the plans of its receiver.
    """
    made = {"prepare": read_text(path / "prepare.txt", TEXT_LIMIT), "plans": {}}
    try:
        start = read_json(path / START_FILE)
        made["start"] = compact({key: start.get(key) for key in ("scenarios", "bounds", "checks", "gates", "layout",
                                                                 "selection", "operation_rule", "default_operation")})
    except (OSError, ValueError, AttributeError) as error:
        made["start"] = {"problem": repr(error)}
    for item in sorted((path / "plans").glob("*.json")) + [path / "evaluation" / "specs.json"]:
        if not item.is_file():
            continue
        try:
            size = item.stat().st_size
            made["plans"][item.name] = compact(read_json(item)) if size <= RECORD_LIMIT else {"left_out_bytes": size}
        except (OSError, ValueError) as error:
            made["plans"][item.name] = {"problem": repr(error)}
    return made


def deployment_entry(path, name, demo):
    """One deployment, read with the tool of Sprint 4.5 where it is there, and reduced."""
    try:
        full = demo.deployment_of(path, name) if demo is not None else plain_deployment(path, name)
    except Exception as error:  # the reduction of the other tool failed on this deployment: its counts are still kept
        try:
            full = plain_deployment(path, name)
            full["problem"] = f"{DEMO_TOOL}: {error!r}; the times by owner are missing"
        except Exception as second:
            return {"name": name, "path": str(path), "problem": f"{error!r}; {second!r}"}
    made = reduce_deployment(full, name, path)
    if "/impact/" not in f"/{name}/":  # the arms of an impact case repeat the plans of the pass before them
        try:
            made["frozen"] = frozen_of(path)
        except OSError as error:
            made["frozen"] = {"problem": repr(error)}
    return made


def reduce_deployment(full, name, path):
    """What is kept of a deployment: what was frozen before its first visit, how it ended, its scenarios, its visits."""
    start, manifest = full.get("start") or {}, full.get("manifest") or {}
    prepared = start.get("prepared") or {}
    stream, page = full.get("stream"), full.get("page") or {}
    problems = [full.get("problem")] + [f"{word}: {found['problem']}" for word, found in
                                        (("deployment.json", start), ("manifest.json", manifest), ("kpi.jsonl", stream))
                                        if isinstance(found, dict) and found.get("problem")]
    made = {"name": name, "path": str(path), "problem": "; ".join(item for item in problems if item) or None,
            "start": {"operation": start.get("operation"), "run_id": start.get("run_id"), "loops": start.get("loops"),
                      "warmup_loops": start.get("warmup_loops"), "levels_status": start.get("levels_status"),
                      "scenarios": start.get("scenarios") if isinstance(start.get("scenarios"), list)
                      else [dig(entry, "name") for entry in dig(start, "scenarios", "list", default=[])],
                      "command": dig(start, "context", "command"), "t_start_ns": start.get("t_start_ns"),
                      "prepared": compact({key: value for key, value in prepared.items()
                                           if key not in ("lines", "code", "page", "controls")})},
            "manifest": compact({key: value for key, value in manifest.items() if key not in ("visits", "scenarios")}),
            "page": compact({"bench": page.get("bench"), "waited": dig(page, "prepared", "waited"),
                             "log_events": dig(page, "log", "events")}) if page else None}
    if isinstance(stream, dict):
        made["stream"] = compact({key: value for key, value in stream.items() if key not in ("ticks", "tick_columns")})
    visits = [visit for visit in full.get("visits") or [] if isinstance(visit, dict)]
    order = []
    for visit in visits:
        if visit.get("scenario") not in order:
            order.append(visit.get("scenario"))
    made["scenarios"] = []
    for scenario in order:
        try:
            own = [visit for visit in visits if visit.get("scenario") == scenario]
            made["scenarios"].append(scenario_entry(scenario, own, stream, path if isinstance(path, Path) else None))
        except Exception as error:  # one scenario with a record this reader does not know
            made["scenarios"].append({"scenario": scenario, "problem": repr(error)})
    made["visits"] = [visit_row(visit) for visit in visits[-VISIT_ROWS:]]
    made["visit_rows_left_out"] = max(0, len(visits) - VISIT_ROWS)
    made["visits_ended"] = len(visits)
    made["visits_function"] = sum(visit.get("verdict") == "functions" for visit in visits)
    return made


def deployments_of(run, demo):
    """The deployments inside a run, or the run itself when it is one."""
    if (run / START_FILE).is_file():
        found = [run]
    else:
        found = sorted({item.parent for pattern in ("*/", "*/*/", "*/*/*/") for item in run.glob(pattern + START_FILE)})
    made = []
    for path in found:
        name = str(path.relative_to(run)) if path != run else path.name
        say(f"deployment {run.name}: {name}")
        made.append(deployment_entry(path, name, demo))
    return made


# ---------------------------------------------------------------- episode sets
def episode_sets(data):
    """The episode sets and pairs under data/episodes: configuration, counts and what the tracer measured."""
    made = []
    if not data.is_dir():
        return made
    for path in sorted(data.glob("*/manifest.json")):
        where = path.parent
        entry = {"name": where.name, "path": str(where)}
        try:
            manifest = read_json(path)
            entry["schema"] = manifest.get("schema")
            if isinstance(manifest.get("episodes"), list):
                entry.update(set_entry(where, manifest))
            else:
                entry["episode"] = episode_facts(manifest)
                entry["example"] = episode_example(manifest)
        except (OSError, ValueError, AttributeError, TypeError, KeyError) as error:
            entry["problem"] = repr(error)
        made.append(entry)
    return made


def episode_facts(manifest):
    """What the tracer measured in one episode."""
    absent, present = dig(manifest, "cases", 0, "measured", default={}), dig(manifest, "cases", 1, "measured", default={})
    truth = dig(manifest, "cases", 1, "truth", default=[])
    return {"opportunities": len(manifest.get("opportunities") or []),
            "background_paths_absent": absent.get("paths"), "background_paths": present.get("background_paths"),
            "scattered_paths": present.get("scattered_paths"),
            "scattered_to_direct_db": {word: dig(present, "scattered_to_direct_db", word)
                                       for word in ("min", "p05", "median", "p95", "max", "mean_power")},
            "solve_seconds": present.get("solve_seconds"), "solve_seconds_absent": absent.get("solve_seconds"),
            "solver_cfr_max_relative_error": present.get("solver_cfr_max_relative_error"),
            "path_validity_max_relative_error": dig(present, "path_validity", "max_relative_error"),
            "direct_delay_ns": dig(absent, "direct_path", "delay_ns"),
            "excess_delay_ns": [dig(item, "bistatic", "excess_delay_ns") for item in truth if isinstance(item, dict)],
            "doppler_hz": [dig(item, "bistatic", "doppler_hz") for item in truth if isinstance(item, dict)],
            "speed_m_s": [math.sqrt(sum(v * v for v in item["velocity_m_s"])) for item in truth
                          if isinstance(item, dict) and isinstance(item.get("velocity_m_s"), list)
                          and all(number(v) for v in item["velocity_m_s"])],
            "snr_db": dig(manifest, "noise", "snr_db"), "grid_gain": dig(manifest, "calibration", "grid_gain")}


def episode_example(manifest):
    """The parts of an episode manifest that describe every episode of its set."""
    return compact({key: manifest.get(key) for key in ("schema", "access", "grant", "schedule", "axes", "files", "mask",
                                                       "geometry", "array", "scene", "target", "solver", "software",
                                                       "noise", "calibration", "time_evolution")})


def set_entry(where, manifest):
    config = manifest.get("config") or {}
    made = {"set_id": manifest.get("set_id"), "status": manifest.get("status"), "counts": manifest.get("counts"),
            "coverage": manifest.get("coverage"), "groups": manifest.get("groups"),
            "position_grid": compact(manifest.get("position_grid")),
            "assignment_rule": manifest.get("assignment_rule"), "calibration_episodes": manifest.get("calibration_episodes"),
            "config": compact({key: value for key, value in config.items() if key != "trajectories"}),
            "trajectories": [{key: value for key, value in item.items() if key != "points_m"}
                             for item in config.get("trajectories") or [] if isinstance(item, dict)]}
    facts, groups, example, unread = [], {}, None, 0
    for row in manifest.get("episodes") or []:
        try:
            episode = read_json(where / row["directory"] / "manifest.json")
        except (OSError, ValueError, KeyError, TypeError):
            unread += 1
            continue
        found = episode_facts(episode)
        facts.append(found)
        groups.setdefault(row.get("group"), []).append(found)
        if example is None:
            example = episode_example(episode)

    def over(items):
        flat = lambda word: [value for item in items for value in (item.get(word) or [])]  # noqa: E731
        return {"episodes": len(items), "opportunities": total(item["opportunities"] for item in items),
                "background_paths": spread(flat("background_paths"), 0),
                "scattered_paths": spread(flat("scattered_paths"), 0),
                "scattered_to_direct_db_median_of_an_episode": spread(dig(item, "scattered_to_direct_db", "median")
                                                                      for item in items),
                "scattered_to_direct_db_mean_power_of_an_episode": spread(dig(item, "scattered_to_direct_db", "mean_power")
                                                                          for item in items),
                "scattered_to_direct_db_least": least(dig(item, "scattered_to_direct_db", "min") for item in items),
                "scattered_to_direct_db_most": largest(dig(item, "scattered_to_direct_db", "max") for item in items),
                "excess_delay_ns": spread(flat("excess_delay_ns")), "doppler_hz": spread(flat("doppler_hz")),
                "speed_m_s": spread(flat("speed_m_s"), 3),
                "direct_delay_ns": spread((item.get("direct_delay_ns") for item in items), 3),
                "solve_seconds_total": digits(total(dig(item, "solve_seconds", "total") for item in items), 1),
                "solve_seconds_of_an_episode": spread(dig(item, "solve_seconds", "total") for item in items),
                "solver_cfr_max_relative_error": largest(item.get("solver_cfr_max_relative_error") for item in items),
                "path_validity_max_relative_error": largest(item.get("path_validity_max_relative_error") for item in items),
                "snr_db": sorted({item.get("snr_db") for item in items if number(item.get("snr_db"))}),
                "grid_gain": spread((item.get("grid_gain") for item in items), 4)}

    if facts:
        made["traced"] = over(facts)
        made["traced_by_group"] = {str(group): over(items) for group, items in groups.items()}
    made["episode_manifests_not_read"] = unread
    made["example_episode"] = example
    return made


# ---------------------------------------------------------------- the checkout
def checkout_of(root):
    """What git says of the checkout. Nothing is changed."""
    made = {}
    for name, command in (("head", ["git", "rev-parse", "HEAD"]),
                          ("log", ["git", "log", "-12", "--format=%h|%cI|%s"]),
                          ("commits", ["git", "rev-list", "--count", "HEAD"]),
                          ("status", ["git", "status", "--short"])):
        try:
            found = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False, cwd=root)
            made[name] = found.stdout.strip().splitlines()[:40] if found.returncode == 0 else f"status {found.returncode}"
        except (OSError, subprocess.SubprocessError) as error:
            made[name] = repr(error)
    return made


# ---------------------------------------------------------------- the digest
def shown(value, places=1, absent="-"):
    if value is None:
        return absent
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:,.{places}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def said(value):
    """A small record as it is, on one line."""
    return json.dumps(value, sort_keys=True)


def without(record, *keys):
    return {key: value for key, value in (record or {}).items() if key not in keys} if isinstance(record, dict) else record


def of(pair):
    """'n of d' of a [numerator, denominator]."""
    return f"{pair[0]:,} of {pair[1]:,}" if isinstance(pair, list) and len(pair) == 2 else "-"


def joined(values):
    return ", ".join(sorted({str(value) for value in values if value is not None})) or "-"


def table(header, rows):
    made = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    made += ["| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |" for row in rows]
    return made


def three(found, words=("p50", "p99", "max"), places=1):
    """'p50 / p99 / max' of a latency entry."""
    if not isinstance(found, dict) or all(found.get(word) is None for word in words):
        return "-"
    return " / ".join(shown(found.get(word), places) for word in words)


def tail_us(found):
    """'p50 / p99 / max (count)' of a latency entry whose fields end in _us."""
    if not isinstance(found, dict) or found.get("p50_us") is None:
        return "-"
    return three(found, ("p50_us", "p99_us", "max_us")) + f" ({shown(found.get('count'))})"


def record_of(sprints, prefix, name):
    """One record of the run of record of a sprint, by the end of its path, or {}."""
    records = dig(next((entry for entry in sprints if entry["prefix"] == prefix), {}), "run", "records", default={})
    return next((record for path, record in sorted(records.items())
                 if path.endswith(name) and isinstance(record, dict) and set(record) != {"problem"}), {})


def ledger_lines(sprints):
    rows = []
    for entry in sprints:
        run = entry.get("run") or {}
        counts, unit = run.get("counts") or {}, run.get("unit_tests") or {}
        grades = [driver.get("grade") or {} for driver in run.get("drivers") or []]
        grade = next((item for item in grades if item.get("selector") == entry.get("selector")), grades[0] if grades else {})
        passed = lambda word: (f"{grade.get(word + '_passed')} of {grade.get(word)}"  # noqa: E731
                               if grade.get(word) is not None else "-")
        rows.append([entry["sprint"], entry.get("selector") or "-", run.get("name", "none"), run.get("started_utc", "-"),
                     (run.get("commit") or "-")[:7], "ACCEPTED" if run.get("accepted") else "not accepted",
                     f"{counts.get('PASS', 0)} / {counts.get('FAIL', 0)} / {counts.get('NOTE', 0)}", passed("cases"),
                     passed("checks"), grade.get("hardware_gate", "-"), shown(unit.get("ran")), shown(run.get("minutes")),
                     f"{sum(item['accepted'] for item in entry['runs'])} of {len(entry['runs'])}"])
    return table(["Sprint", "Driver", "Run of record", "Started (UTC)", "Commit", "Verdict", "PASS / FAIL / NOTE", "Cases",
                  "Checks", "Hardware gate", "Unit tests", "Minutes", "Runs accepted"], rows)


def table_ii_lines(sprints):
    """The receiver against the DeepSig Table II row, from the records of Sprint 1.2."""
    run = next((entry.get("run") for entry in sprints if entry["prefix"] == "s12"), None) or {}
    paper, smoke = record_of(sprints, "s12", "table-ii.json"), record_of(sprints, "s12", "smoke.json")
    if not paper:
        return ["No table-ii.json that can be read in the run of record of Sprint 1.2."]
    work, reference = paper.get("workload") or {}, paper.get("reference") or {}
    lines = [f"Run `{run.get('name')}`. Workload: {work.get('config', '-')}; TBS {shown(work.get('tbs_bits'))} bits, "
             f"{work.get('base_graph', '-')}, {shown(work.get('codeblocks'))} code blocks, {work.get('modulation', '-')}; "
             f"{shown(work.get('measured'))} measured after {shown(work.get('warmup'))} warm-up.",
             f"Reference: {reference.get('comparison', '-')} ({reference.get('revision', '-')}). Settings the table does "
             f"not state: {paper.get('local_settings', '-')}. Timing is recorded, not graded.", ""]
    rows = []
    for name in ("cpu", "gpu"):
        here = dig(paper, "service_time_us", name, default={})
        rows.append([name.upper(), shown(here.get("mean")), shown(here.get("min")), shown(here.get("max")),
                     shown(reference.get(f"{name}_mean_us")),
                     shown(dig(paper, "performance", f"{name}_mean_delta_percent"), 1),
                     f"{shown(dig(paper, 'decodes', f'{name}_crc_pass'))} of {shown(work.get('measured'))}",
                     shown(dig(paper, "ldpc_iterations", name), 2)])
    lines += table(["Path", "Mean us here", "Min", "Max", "Mean us in the paper", "Difference %", "CRC passes",
                    "LDPC iterations"], rows)
    lines += ["", f"Speedup {shown(paper.get('reported_speedup'), 2)}x here against {shown(reference.get('speedup'), 2)}x "
                  f"in the paper; byte mismatches {shown(dig(paper, 'decodes', 'cpu_gpu_byte_mismatches'))}; resident GPU "
                  f"timing in {shown(dig(paper, 'decodes', 'resident_gpu_timing'))} decodes; SINR "
                  f"{said(paper.get('sinr_db'))}.", ""]
    stages = paper.get("gpu_stages_us")
    if isinstance(stages, dict) and stages:
        names = [name for name in GPU_STAGES if name in stages] + sorted(name for name in stages if name not in GPU_STAGES)
        lines += ["Stages of the resident GPU pipeline as the pinned test prints them (us):", ""]
        lines += table(["Stage", "Min", "Mean", "Max", "Share %"],
                       [[name, *[shown(stages[name].get(word)) for word in ("min", "mean", "max", "percent")]]
                        for name in names if isinstance(stages[name], dict)])
        lines.append("")
    if smoke:
        lines.append(f"Four-RX smoke ({dig(smoke, 'workload', 'config', default='-')}): CPU "
                     f"{shown(dig(smoke, 'service_time_us', 'cpu', 'mean'))} us, GPU "
                     f"{shown(dig(smoke, 'service_time_us', 'gpu', 'mean'))} us in the mean, speedup "
                     f"{shown(smoke.get('reported_speedup'), 2)}x, {shown(dig(smoke, 'decodes', 'cpu_crc_pass'))} and "
                     f"{shown(dig(smoke, 'decodes', 'gpu_crc_pass'))} CRC passes of "
                     f"{shown(dig(smoke, 'workload', 'measured'))}.")
    return lines


SENSOR_STAGES = ("notify_to_submit", "collect", "ingest", "kernels", "engine")
SENSOR_HEADER = ["Notify to submit", "Collect", "Ingest", "Kernels", "Engine us"]


def sensor_cells(found):
    """Device, engine, the cuSense boundary and the stage medians of one latency entry of the native core."""
    return [found.get("device", "-"), found.get("engine", "-"), tail_us(found.get("cusense_boundary")),
            *[shown(dig(found, "stages", stage, "p50_us"), 1) for stage in SENSOR_STAGES]]


def sense_core_lines(sprints):
    """The sensor alone on the device, from the records of Sprint 3.6."""
    latency, beside = record_of(sprints, "s36", "runtime_latency.json"), record_of(sprints, "s36", "cusense_reference.json")
    lines = []
    if latency:
        rows = [[name, *sensor_cells(latency[name]), tail_us(latency[name].get("post_window")),
                 shown(latency[name].get("late")), shown(latency[name].get("timing_valid"))]
                for name in ("native", "reference") if isinstance(latency.get(name), dict)]
        lines += ["Sprint 3.6, the sensor alone on the device (`runtime_latency.json`; recorded, not graded). The cuSense "
                  "boundary runs from the notification of the last record of a window to the decision: p50 / p99 / max "
                  "(windows), then the stage medians, in us.", ""]
        lines += table(["Runtime", "Device", "Engine", "cuSense boundary", *SENSOR_HEADER, "Post-window", "Late",
                        "Timing valid"], rows)
        lines += ["", f"Offered: {said(latency.get('offered'))}. Native against reference: "
                      f"{said(latency.get('comparison'))}."]
    if beside:
        lines += [f"Beside the published figure (`cusense_reference.json`, graded {beside.get('graded')}): published "
                  f"{said(beside.get('published'))}; measured {said(beside.get('measured'))}.",
                  "Differences that the record lists: " + "; ".join(str(item) for item in beside.get("differences") or [])
                  + "."]
    return lines + [""] if lines else []


def pacing_lines(sprints):
    """The arms of the paced schedule, from the record of Sprint 4.1."""
    pacing = record_of(sprints, "s41", "mps_pacing.json")
    if not pacing:
        return []
    groups = {}
    for arm, launches in (pacing.get("arms") or {}).items():
        for item in launches or []:
            if isinstance(item, dict) and not item.get("warmup"):
                fault = dig(item, "fault", "kind") if isinstance(item.get("fault"), dict) else item.get("fault")
                groups.setdefault((arm, str(dig(item, "sharing", "label")), fault), []).append(item)
    rows = []
    for (arm, sharing, fault), found in groups.items():
        services = [dig(item, "radio", "service") for item in found]
        rows.append([arm, sharing, fault or "-", shown(len(found)), joined(item.get("control") for item in found),
                     tail_us(dig(pacing, "contention", "service", arm)) if sharing == "mps" and not fault else "-",
                     " ; ".join(tail_us(item) for item in services if isinstance(item, dict)) or "-",
                     shown(total(dig(item, "radio", "decoded") for item in found)),
                     shown(total(dig(item, "sensor", "counts", "scored") for item in found)),
                     shown(total(dig(item, "sensor", "counts", "late") for item in found)),
                     joined(dig(item, "sensor", "runtime", "entry") for item in found)])
    lines = ["Sprint 4.1, the arms of the paced schedule (`mps_pacing.json`; recorded, not graded). PUSCH service is "
             "p50 / p99 / max (decodes) in us; pooled is over the repetitions of an arm, where the record pools it.", ""]
    lines += table(["Arm", "Sharing", "Fault", "Launches", "Control", "PUSCH service, pooled", "PUSCH service per launch",
                    "Blocks decoded", "Windows scored", "Windows late", "Sensor runtime"], rows)
    rows = [[label, index, *sensor_cells(found), shown(found.get("scored")), shown(found.get("late"))]
            for label in ("native_alone", "native_beside_receiver")
            for index, found in enumerate(dig(pacing, "runtime", label, default=[])) if isinstance(found, dict)]
    sliced = pacing.get("time_slicing") if isinstance(pacing.get("time_slicing"), dict) else {}
    if sliced.get("cusense_boundary"):
        rows.append([f"concurrent, {sliced.get('label')}", "-", "-", "-", tail_us(sliced["cusense_boundary"]),
                     *["-" for _ in SENSOR_STAGES], shown(sliced.get("scored")), "-"])
    if rows:
        lines += ["", "The native sensor by the cuSense boundary, alone under MPS and beside the receiver, per repetition:",
                  ""]
        lines += table(["Arm", "Repetition", "Device", "Engine", "cuSense boundary", *SENSOR_HEADER, "Scored", "Late"], rows)
    whole = [tail_us(found.get("end_to_end")) for found in dig(pacing, "runtime", "end_to_end", default=[])
             if isinstance(found, dict)]
    cold = pacing.get("cold_start") or {}
    lines += ["", f"First sample to decision per repetition: {' ; '.join(whole) or '-'}. Under time slicing, PUSCH service "
                  f"{tail_us(sliced.get('service'))}.",
              f"Control in effect: `{dig(pacing, 'contention', 'control_in_effect')}` "
              f"({dig(pacing, 'contention', 'reason')}); tail rule {said(dig(pacing, 'contention', 'rule'))}.",
              f"MPS: {said(pacing.get('mps'))}.",
              f"Cold start: first decode {tail_us(dig(cold, 'by_decode_us', 0))}, second "
              f"{tail_us(dig(cold, 'by_decode_us', 1))}; lead-in {said(cold.get('lead_in'))}; without a lead-in "
              f"{said(cold.get('measured_without_lead_in'))}.",
              "Scores of two decodes: "
              f"{said(without(pacing.get('decisions'), 'repetitions', 'rule', 'flips', 'problems'))}.",
              f"Load: {said(pacing.get('load'))}.",
              f"Frozen: CPUs {said(dig(pacing, 'frozen', 'cpus'))}; rings {said(dig(pacing, 'frozen', 'rings'))}; pacing "
              f"{said(without(dig(pacing, 'frozen', 'pacing'), 'cold_start_without_lead_in'))}.", ""]
    return lines


def runtime_lines(sprints):
    return (sense_core_lines(sprints) + pacing_lines(sprints)
            or ["No runtime_latency.json of Sprint 3.6 and no mps_pacing.json of Sprint 4.1 among the records.", ""])


def sprint_lines(entry):
    run = entry.get("run") or {}
    lines = [f"### Sprint {entry['sprint']}" + (f" `{entry['selector']}`" if entry.get("selector") else "")
             + f": {entry['shows']}", ""]
    if not run:
        return lines + ["No run of this sprint under the runs directory.", ""]
    others = ", ".join(f"`{item['name']}` {'ACCEPTED' if item['accepted'] else 'not accepted'}" for item in entry["runs"])
    lines += [f"Run `{run.get('name')}` ({entry.get('why')}), started {run.get('started_utc', '-')}, commit "
              f"`{(run.get('commit') or '-')[:12]}`, {shown(run.get('minutes'))} min. Runs of this gate on the host: "
              f"{others}.", ""]
    lines += [f"- {line[:4]} {line[6:]}" for line in run.get("lines") or [] if not line.startswith("HAND")]
    lines += [f"- VERDICT {word}" for word in run.get("verdicts") or []]
    extra = [check for driver in run.get("drivers") or [] for check in driver.get("checks") or [] if check.get("detail")]
    if extra:
        lines += ["", "Checks of the driver that the gate does not print:", ""]
        lines += [f"- {'PASS' if check.get('passed') else 'FAIL'} {check.get('case')} {check.get('check')}: "
                  f"{check['detail']}" for check in extra]
    names = sorted(run.get("records") or {})
    if names:
        lines += ["", "Records in summary.json: " + ", ".join(f"`{name}`" for name in names) + "."]
    return lines + [""]


def radio_rows(scenarios):
    rows = []
    for item in scenarios:
        jobs, blocks, stages = item.get("jobs") or {}, item.get("blocks") or {}, item.get("observations") or {}
        kinds = sorted((role, found.get("kind")) for role, found in (item.get("processes") or {}).items())
        rows.append([item["scenario"], f"{item['visits_counted']} ({item['warmup_left_out']} warm-up left out)",
                     ", ".join(f"{count} {word}" for word, count in (item.get("verdicts") or {}).items()),
                     item.get("sharing") or "-", dig(item, "runtime", "entry", default="-"),
                     dig(item, "fault", "kind", default="-"),
                     ", ".join(f"{role}={kind}" for role, kind in kinds) or "-",
                     f"{shown(jobs.get('within_allowance'))} of {shown(jobs.get('offered'))}",
                     f"{shown(jobs.get('skipped'))} / {shown(jobs.get('overrun'))}",
                     f"{shown(blocks.get('decoded'))} of {shown(blocks.get('scheduled'))}",
                     three(item.get("pusch_service_us")),
                     " ; ".join(f"{stage} {shown(dig(stages, stage, 'published'))} pub "
                                f"{shown(dig(stages, stage, 'dropped'))} drop" for stage in stages) or "-"])
    return rows


def sensing_rows(scenarios):
    rows = []
    for item in scenarios:
        for branch, found in (item.get("sensing") or {}).items():
            states, read = found.get("states") or {}, found.get("decision_lines") or {}
            lost = sum(states.get(word) or 0 for word in ("missing", "dropped", "invalid"))
            rows.append([item["scenario"], branch, joined(read.get("runtime") or []), joined(read.get("engine") or []),
                         shown(found.get("windows")),
                         f"{shown(states.get('timely'))} / {shown(states.get('late'))} / {lost}",
                         three(found.get("latency_us")), shown(found.get("deadline_us"), 0),
                         three(found.get("boundary_us"), ("p50", "p99")),
                         of(dig(found, "presence_windows", "timely_presence")),
                         of(dig(found, "presence_windows", "false_alert")),
                         of(dig(found, "presence_episodes", "timely_presence")),
                         of(dig(found, "presence_episodes", "false_alert")), shown(found.get("position_mean_m"), 2)])
    return rows


def owner_rows(scenarios):
    rows = []
    for item in scenarios:
        for branch, found in (item.get("sensing") or {}).items():
            owners, read = found.get("owners_us"), found.get("decision_lines") or {}
            if not owners:
                continue
            cell = lambda step: shown(dig(owners, step, "p50"), 1)  # noqa: E731
            transport = cell("transport")
            if not owners.get("transport") and owners.get("transport_from_ready"):
                transport = cell("transport_from_ready") + " (from the record)"
            waits = read.get("waited_over_100_us")
            rows.append([item["scenario"], branch, cell("air.first_to_last_sample"), cell("air.last_sample_to_release"),
                         cell("ran.release_to_decode_start"), cell("ran.pusch_service"), transport,
                         cell("isac.submit_to_ingest"), cell("isac.ingest_to_kernels"), cell("isac.kernels_to_engine"),
                         cell("isac.engine_to_decision"), cell("isac"), cell("last_sample_to_decision"),
                         three(read.get("latency_us")), f"{shown(read.get('late'))} of {shown(read.get('scored'))}",
                         "-" if waits is None else f"{shown(waits)} (longest {shown(read.get('longest_wait_us'))} us)"])
    return rows


def host_rows(scenarios):
    rows = []
    for item in scenarios:
        host = item.get("host")
        if isinstance(host, dict):
            launched, paced = host.get("launched") or {}, host.get("in_schedule") or {}
            rows.append([item["scenario"], shown(launched.get("records")),
                         *[three(launched.get(word), ("p50", "max")) for word in ("gpu_power_w", "gpu_utilization_pct",
                                                                                  "mps_clients", "phy_cpu_busiest")],
                         shown(paced.get("records")),
                         *[three(paced.get(word), ("p50", "max")) for word in ("gpu_power_w", "gpu_utilization_pct")],
                         shown(dig(host, "schedule_s", "p50"), 3)])
    return rows


def launch_rows(scenarios):
    rows = []
    for item in scenarios:
        launch = item.get("launch")
        if not isinstance(launch, dict):
            continue
        sharing, proof = launch.get("sharing") or {}, dig(launch, "sharing", "proof", default={})
        sensor = dig(launch, "sensor", "runtime", default={})
        rows.append([item["scenario"], launch.get("visit", "-"),
                     f"{sharing.get('label')} (asked {sharing.get('requested')}, verified {shown(sharing.get('verified'))})",
                     f"server {shown(proof.get('server'))}, clients {said(proof.get('roles'))}" if proof else "-",
                     shown(sharing.get("context_before_receiver")),
                     " ; ".join(f"{found.get('role')}={found.get('kind')} on CPUs {found.get('cpus_requested')}"
                                for found in launch.get("processes") or []) or "-",
                     " > ".join(launch.get("order") or []) or "-",
                     f"{sensor.get('entry')} on {sensor.get('device')} ({sensor.get('device_name', '-')})"
                     if sensor else "-",
                     f"{sensor['engine_backend']}, captured CUDA graph {shown(sensor.get('engine_graph'))}"
                     if sensor.get("engine_backend") else "-",
                     shown(dig(launch, "sensor", "counts", "submissions")),
                     shown(dig(launch, "sensor", "counts", "device_calls_in_an_open_window"))])
    return rows


def deployment_lines(entry, title, commands=False):
    start, manifest = entry.get("start") or {}, entry.get("manifest") or {}
    prepared, loops = start.get("prepared") or {}, manifest.get("loops") or {}
    lines = [f"### {title}", ""]
    if entry.get("problem"):
        lines += [f"Problem: {entry['problem']}", ""]
    lines += [f"Operation `{start.get('operation')}`, {shown(entry.get('visits_ended'))} visits "
              f"({shown(entry.get('visits_function'))} function), loops {shown(loops.get('complete'))} complete with "
              f"{shown(loops.get('warmup'))} warm-up and {shown(loops.get('wraps'))} wraps; ended because: "
              f"{manifest.get('ended_because', '-')}; exit status {shown(manifest.get('exit_status'))}; service levels "
              f"`{start.get('levels_status')}`.",
              f"Command: `{start.get('command')}`.",
              f"Axes: {said(prepared.get('axes'))}.",
              f"Model {said(prepared.get('model'))}; engine {said(prepared.get('engine'))}; episodes "
              f"{said(without(prepared.get('episodes'), 'entries'))}; CPUs {said(dig(prepared, 'launch_config', 'cpus'))}; "
              f"levels {said(prepared.get('levels'))}."]
    page, stream = dig(entry, "page", "bench"), entry.get("stream")
    if isinstance(page, dict) and page.get("server"):
        lines.append(f"Page: viewers {page.get('viewers')}, {len(page.get('attachments') or [])} attachment(s), "
                     f"{shown(dig(page, 'frames', 'emitted'))} frames, {shown(page.get('dropped'))} lost, server CPU share "
                     f"{shown(dig(page, 'process', 'cpu_share'), 4)}.")
    if isinstance(stream, dict) and stream.get("records"):
        lines.append(f"Stream: {shown(stream.get('records'))} records, {shown(stream.get('stale_records'))} stale, hottest "
                     f"zone {shown(stream.get('thermal_max_c'))} C, aggregator CPU share "
                     f"{shown(dig(stream, 'ended', 'cost', 'cpu_share'), 4)}, GPU fields not reported: "
                     f"{stream.get('gpu_not_reported')}.")
    scenarios = [item for item in entry.get("scenarios") or [] if not item.get("problem")]
    lines += ["", "Radio side per scenario. PUSCH service is the median of the visit medians / the largest p99 / the "
                  "largest value, in us.", ""]
    lines += table(["Scenario", "Visits counted", "Verdicts", "Sharing", "Runtime", "Fault", "Processes",
                    "Jobs in allowance", "Skipped / overrun", "Blocks decoded", "PUSCH service us", "Observations"],
                   radio_rows(scenarios))
    rows = sensing_rows(scenarios)
    if rows:
        lines += ["", "Sensing per scenario and branch, from the scorecards. Latency runs from the first contributing "
                      "sample to the decision; boundary is the cuSense boundary of the sensor (p50 / largest p99).", ""]
        lines += table(["Scenario", "Branch", "Runtime", "Engine", "Windows", "Timely / late / lost", "Latency us",
                        "Deadline us", "Boundary us", "Timely presence (windows)", "False alerts (windows)",
                        "Timely presence (episodes)", "False alerts (episodes)", "Position error m"], rows)
    rows = owner_rows(scenarios)
    if rows:
        lines += ["", "Time of a window by owner, from the decision lines and the release lines: the median over the "
                      "visits of the visit medians, in us.", ""]
        lines += table(["Scenario", "Branch", "Air: first to last sample", "Air: to release", "RAN: wait", "RAN: PUSCH",
                        "Transport", "ISAC: ingest", "ISAC: kernels", "ISAC: engine", "ISAC: detector", "ISAC",
                        "Last sample to decision", "First sample to decision (p50 / p99 / max)", "Late of scored",
                        "Waits over 100 us"], rows)
    rows = host_rows(scenarios)
    if rows:
        lines += ["", "Host while a scenario ran, from the KPI stream (median / largest). The GPU is sampled once a "
                      "second, so a schedule of a few seconds holds few samples.", ""]
        lines += table(["Scenario", "Records while launched", "GPU power W", "GPU utilization %", "MPS clients",
                        "Busiest PHY CPU", "Records in a schedule", "GPU power W in a schedule",
                        "GPU utilization % in a schedule", "Schedule s"], rows)
    rows = launch_rows(scenarios)
    if rows:
        lines += ["", "What a scenario launches, from launch.json and the report of the sensor of one visit: the sharing "
                      "of the GPU with its proof, the processes with their CPUs, the order of their start, and the "
                      "runtime of the cuSense-like sensor.", ""]
        lines += table(["Scenario", "Visit read", "GPU sharing", "Proof", "Sensor context before the receiver",
                        "Processes", "Order", "Sensor runtime", "Engine", "GPU submissions",
                        "Device calls in an open window"], rows)
    if commands:
        plan = next((dig(item, "launch", "sensor", "runtime", "plan") for item in scenarios
                     if dig(item, "launch", "sensor", "runtime", "plan", "stages")), None)
        if plan:
            stages = " > ".join(
                f"{stage.get('stage')} {stage.get('entry')} ({stage.get('runs_on')}, {stage.get('precision')})"
                for stage in plan.get("stages") or [] if isinstance(stage, dict))
            lines += ["", f"Plan of the native core as its sensor reports it: {stages}. Submission: "
                          f"{plan.get('submission')}. Device: {said(plan.get('device'))}."]
        detail = next((dig(item, "launch", "sensor", "runtime") for item in scenarios
                       if dig(item, "launch", "sensor", "runtime", "engine_detail")), None)
        if detail:
            lines.append(f"Engine: {detail.get('engine_detail')}. Core: "
                         f"{said(without(detail.get('core'), 'engine_sources'))}.")
        frozen = entry.get("frozen") or {}
        listed = [item for item in dig(frozen, "start", "scenarios", "list", default=[]) if isinstance(item, dict)]
        if listed:
            lines += ["", "The scenario list as the deployment froze it (deployment.json):", ""]
            lines += table(["Scenario", "Arm", "Role", "Axes", "Controls", "Replays", "Streams", "Episodes"],
                           [[item.get("name"), item.get("arm"), item.get("role"), said(item.get("axes")),
                             joined(item.get("controls") or []), item.get("replays") or "-", said(item.get("streams")),
                             said(item.get("episodes"))] for item in listed])
            lines.append("")
        for name in ("plan-tap.json", "plan-dsp.json"):
            plan = dig(frozen, "plans", name)
            if isinstance(plan, dict):
                kept = {key: plan.get(key) for key in ("schema", "evidence", "observer", "ring", "estimate") if key in plan}
                kept["pacing"] = without(plan.get("pacing"), "release_us")
                lines.append(f"Receiver plan `{name}`: {said(kept)}.")
        if frozen.get("prepare"):
            lines += ["", "Before the first visit (prepare.txt):", ""]
            lines += [f"- {line[:4]} {line[6:]}" for line in frozen["prepare"].splitlines() if line[:4] in GATE_KINDS]
        lines += ["", "Commands of one visit per scenario (absolute paths keep their last two parts):", ""]
        for item in scenarios:
            for found in dig(item, "launch", "processes", default=[]):
                lines.append(f"- {item['scenario']} / {found.get('role')} ({found.get('kind')}, CPUs "
                             f"{found.get('cpus_requested')}, env {said(found.get('env'))}): `{found.get('command')}`")
    lines += [f"Scenario {item.get('scenario')}: problem {item['problem']}"
              for item in entry.get("scenarios") or [] if item.get("problem")]
    return lines + [""]


def episode_lines(sets):
    lines = []
    for entry in sets:
        lines += [f"### `{entry['name']}` ({entry.get('schema')})", ""]
        if entry.get("problem"):
            lines += [f"Problem: {entry['problem']}", ""]
            continue
        if "set_id" not in entry:
            lines += [f"One episode: {said(compact(entry.get('episode')))}", ""]
            continue
        config = entry.get("config") or {}
        lines.append(f"Set `{entry.get('set_id')}` ({entry.get('status')}): counts {said(entry.get('counts'))}; coverage "
                     f"{said(entry.get('coverage'))}.")
        lines += [f"- {word}: {said(config[word])}" for word in ("scene", "endpoints", "array", "target", "solver", "noise",
                                                                  "schedule", "area", "position_grid") if word in config]
        named = ("id", "group", "kind", "episodes", "periods", "speed_m_s", "stride_s")
        rows = [[item.get("id"), item.get("group"), item.get("kind"), shown(item.get("episodes")),
                 shown(item.get("periods")), shown(item.get("speed_m_s"), 2), shown(item.get("stride_s"), 2),
                 said(without(item, *named))] for item in entry.get("trajectories") or []]
        if rows:
            lines += ["", *table(["Trajectory", "Group", "Kind", "Episodes", "Periods", "Speed m/s", "Stride s", "Other"],
                                 rows)]
        traced = dict(entry.get("traced_by_group") or {})
        if entry.get("traced"):
            traced["all"] = entry["traced"]
        rows = []
        for group, found in traced.items():
            cell = lambda word, places=1: three(found.get(word), ("min", "p50", "max"), places)  # noqa: E731
            rows.append([group, shown(found.get("episodes")), shown(found.get("opportunities")), cell("background_paths", 0),
                         cell("scattered_paths", 0), cell("scattered_to_direct_db_median_of_an_episode"),
                         cell("excess_delay_ns"), cell("doppler_hz"), cell("speed_m_s", 2),
                         shown(found.get("solve_seconds_total")), str(found.get("snr_db"))])
        if rows:
            lines += ["", "What the tracer recorded in the episode manifests (least / median / largest):", ""]
            lines += table(["Group", "Episodes", "Opportunities", "Background paths", "Scattered paths",
                            "Scattered to direct dB (episode median)", "Excess delay ns", "Doppler Hz", "Target speed m/s",
                            "Solve s in total", "SNR dB"], rows)
        if entry.get("episode_manifests_not_read"):
            lines.append(f"{entry['episode_manifests_not_read']} episode manifests could not be read.")
        lines.append("")
    return lines


def digest_of(made):
    """digest.md as a list of lines, and the short part of it that the terminal shows."""
    sprints, demos = made["sprints"], made["demonstrations"]
    accepted = [entry["run"] for entry in sprints if dig(entry, "run", "accepted")]
    dirty = bool(dig(made, "checkout", "status")) and isinstance(dig(made, "checkout", "status"), list)
    head = [f"# Results of ocudu-cuda-isac on {made['host']}", "",
            f"Made {made['made_utc']} by summarize_all_results.py from `{made['runs_root']}`: "
            f"{sum(len(entry['runs']) for entry in sprints)} gate runs of {sum(bool(entry['runs']) for entry in sprints)} "
            f"sprints, {len(accepted)} of them with an ACCEPTED run of record; {len(demos)} demonstration(s); "
            f"{len(made['episode_sets'])} episode set(s) or pair(s). Host {made['machine']}, kernel {made['kernel']}; "
            f"checkout at `{dig(made, 'checkout', 'head', 0, default='?')}`"
            f"{' with uncommitted or untracked files' if dirty else ''}.",
            "Every figure names its run directory: the raw records stay on the host. Latencies are in microseconds "
            "unless a unit is given.", ""]
    checks = sum(dig(driver, "grade", "checks_passed", default=0) for run in accepted for driver in run.get("drivers") or [])
    ledger = ["## 1. Ledger of the sprints", "", *ledger_lines(sprints), "",
              f"Totals over the runs of record: {sum(dig(run, 'counts', 'PASS', default=0) for run in accepted):,} PASS "
              f"lines and {sum(dig(run, 'counts', 'FAIL', default=0) for run in accepted)} FAIL lines; {checks:,} driver "
              f"checks passed; the largest unit suite ran "
              f"{max([dig(run, 'unit_tests', 'ran', default=0) for run in accepted] or [0]):,} tests."]
    if made.get("other_directories"):
        ledger.append(f"Other directories under the runs directory, not read: {', '.join(made['other_directories'][:20])}.")
    packages = next((run["packages"] for run in reversed(accepted) if run.get("packages")), None)
    if packages:
        ledger += ["", "Packages of the newest run of record: "
                   + ", ".join(f"{name} {version}" for name, version in sorted(packages.items())) + "."]
    ledger.append("")
    baseline = ["## 2. The receiver against the DeepSig Table II row (Sprint 1.2)", "", *table_ii_lines(sprints), ""]
    runtime = ["## 3. The sensing runtime and two clients of one GPU (Sprints 3.6 and 4.1)", "", *runtime_lines(sprints)]
    shows = ["## 4. Deployments of the demonstration", ""]
    if made.get("demo_tool_problem"):
        shows += [f"The times by owner are missing: {made['demo_tool_problem']}", ""]
    for entry in demos:
        shows += deployment_lines(entry, f"Demonstration `{entry['name']}`", commands=True)
    for sprint in sprints:
        for entry in dig(sprint, "run", "deployments", default=[]):
            shows += deployment_lines(entry, f"Sprint {sprint['sprint']} gate, run `{sprint['run']['name']}`: "
                                             f"`{entry['name']}`")
    gates = ["## 5. What every gate measured", "",
             "Every PASS, FAIL, NOTE and SKIP line of the run of record of each sprint, as its gate printed it.", ""]
    for entry in sprints:
        gates += sprint_lines(entry)
    episodes = ["## 6. Episode sets", "", *(episode_lines(made["episode_sets"]) or ["None under the data directory.", ""])]
    return head + ledger + baseline + runtime + shows + gates + episodes, head + ledger + baseline + runtime


# ---------------------------------------------------------------- main
LEGEND = {
    "run_of_record": "per prefix of a run directory: the newest run that ended ACCEPTED without a FAIL line and that the "
                     "documents of the checkout name, else the newest ACCEPTED one, else the newest",
    "records": "JSON files of the run, shortened: a list of more than 64 items keeps 16 at even distances (the last entry "
               "says which), a list of more than 32 numbers its count, least, mean, largest and head, a SHA-256 its "
               "first 16 digits",
    "scenario": "one entry per scenario of a deployment over the visits that count: every visit that is not of the warm-up "
                "loop, or every visit where there is no other. Counts are sums. A latency is the median of the visit "
                "medians (p50), the largest 99th percentile (p99) and the largest value (max), in microseconds",
    "latency_us": "of the scorecard of a visit: from the first contributing sample of a window to its decision",
    "boundary_us": "the cuSense boundary: from the notification of the last record of a window at the sensor to its "
                   "decision",
    "owners_us": {"meaning": "the time of a window by the part of the system that owns it, from the marks of its "
                             "decision line and the release line of its last slot",
                  "steps": dict(OWNER_STEPS)},
    "host": "the KPI stream of a deployment while the visits of the scenario ran; the GPU is sampled once a second",
    "frozen": "of a deployment that is no impact arm: the scenario list and the rules of its start record, the lines of "
              "its preparation (prepare.txt) and its plans, shortened: plan-tap.json and plan-dsp.json of the receiver, "
              "the replay plan, the channel plan and the evaluation specifications. The evaluator-only truth is not read",
    "launch": "of the first visit of a scenario that counts: launch.json (GPU sharing with its proof, the processes with "
              "their commands and CPUs, the order of their start) and the reports of its sensors (runtime, engine, "
              "whether the engine is launched as a captured CUDA graph, the build of the core, the stages of its plan)",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, help="the top of the checkout (default: the directory above summarizers/)")
    parser.add_argument("--runs", type=Path, help="the directory of the runs (default: ROOT/results/runs)")
    parser.add_argument("--data", type=Path, help="the directory of the episode sets (default: ROOT/data/episodes)")
    parser.add_argument("--output", type=Path, default=Path.home() / "all-results-summary.zip",
                        help="the file to write (default: ~/all-results-summary.zip)")
    parser.add_argument("--demos", type=int, default=0, help="keep the newest N demonstrations (default: every one)")
    parser.add_argument("--no-inventory", action="store_true", help="do not count the files and bytes of each run")
    args = parser.parse_args(argv)
    root = (args.root or checkout_top()).resolve()
    runs = (args.runs or root / "results" / "runs").resolve()
    data = (args.data or root / "data" / "episodes").resolve()
    if not runs.is_dir():
        parser.exit(2, f"summarize_all_results: {runs} is not a directory: name the runs with --runs or the checkout "
                       "with --root\n")
    demo, problem = load_demo_tool(root)
    if problem:
        say(f"{problem}: the deployments are read without the times by owner")
    by_prefix, demo_dirs, others = runs_of(runs)
    named = named_in_documents(root)
    known = {prefix: (sprint, selector, shows) for prefix, sprint, selector, shows in SPRINTS}
    sprints = []
    for prefix in sorted(set(by_prefix) | set(known), key=lambda word: (ORDER.get(word, len(ORDER)), word)):
        paths = by_prefix.get(prefix, [])
        gates = [gate_of(path) for path in paths]
        sprint, selector, shows = known.get(prefix, (None, None, "a gate this reader has no row for"))
        entry = {"prefix": prefix, "sprint": sprint or next((gate["sprint"] for gate in gates if gate["sprint"]), prefix),
                 "selector": selector, "shows": shows, "run": None, "why": None,
                 "runs": [{key: gate.get(key) for key in ("name", "accepted", "verdict", "started_utc", "commit", "counts")}
                          for gate in gates]}
        if gates:
            index, entry["why"] = of_record(gates, named)
            say(f"sprint {entry['sprint']}: {paths[index].name}")
            try:
                entry["run"] = run_of(paths[index], gates[index], selector, demo, not args.no_inventory)
            except Exception as error:  # one run this reader cannot take: the others are still read
                entry["run"] = dict(without(gates[index], "text"), problem=repr(error))
        sprints.append(entry)
    kept = demo_dirs[-args.demos:] if args.demos > 0 else demo_dirs
    demonstrations = [found for path in kept for found in deployments_of(path, demo)]
    say(f"episode sets under {data}")
    made = {"schema": SCHEMA, "made_utc": stamp(datetime.datetime.now(datetime.timezone.utc).timestamp()),
            "host": platform.node(), "machine": platform.machine(), "kernel": platform.release(),
            "python": platform.python_version(), "root": str(root), "runs_root": str(runs), "data_root": str(data),
            "checkout": checkout_of(root), "demo_tool_problem": problem, "legend": LEGEND, "sprints": sprints,
            "demonstrations": demonstrations,
            "demonstrations_left_out": [path.name for path in demo_dirs if path not in kept],
            "other_directories": others, "episode_sets": episode_sets(data)}
    whole, short = digest_of(made)
    text = ascii_text("\n".join(whole) + "\n")
    blob = json.dumps(made, sort_keys=True, separators=(",", ":")).encode("ascii")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.writestr("digest.md", text)
        archive.writestr("summary.json", blob)
    print(ascii_text("\n".join(short)))
    for entry in demonstrations:
        print(f"demonstration {entry['name']}: operation {dig(entry, 'start', 'operation')}, "
              f"{shown(entry.get('visits_ended'))} visits, {shown(entry.get('visits_function'))} function"
              + (f"; problem: {entry['problem']}" if entry.get("problem") else ""))
    print(f"summarize_all_results: {args.output}: {args.output.stat().st_size:,} bytes; digest.md {len(text):,} bytes, "
          f"summary.json {len(blob):,} bytes before compression")
    return 0


if __name__ == "__main__":
    sys.exit(main())
