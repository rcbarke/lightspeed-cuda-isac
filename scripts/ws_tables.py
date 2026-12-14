#!/usr/bin/env python3
"""The tables of the accepted environment, read from the runs of record (implementation index I-01, selector ws_protocol).

    python scripts/ws_tables.py --output-dir DIR [--config FILE] [--runs DIR]     write tables.json and tables.md
    python scripts/ws_tables.py --plan [--config FILE] [--runs DIR]               name every input, and write nothing

The workshop paper opens with a validation of its environment: the receiver reproduces the
published benchmark row, and the eight scenarios of the demonstration function. Those figures
need no new measurement. They are in the runs that the gates of Sprints 1.2, 3.2, 3.5, 3.6, 4.3
and 4.4 accepted on the DGX Spark, and this tool reads them there and nowhere else:

  table_ii             the receiver against the DeepSig Table II row of Sprint 1.2
  scenarios            the eight scenarios of Sprint 4.3: what each launches and whether it functions
  window_by_owner      the time of a window by owner, air time, RAN, transport and ISAC (Sprint 4.4)
  sensing_runtime      the native core against the Python reference, the sensor alone (Sprint 3.6)
  tap_and_ring         the tap and the ring of Sprint 3.2
  cusense_differences  what the cuSense-like implementation changes against the published design,
                       each line with its contract and the run that shows it

experiments/infocom_ws/tables.json names the run of record of each sprint and the files a table
reads in it. A run is read only where its summary.txt ends ACCEPTED without a FAIL line. Every
number of a table carries its run, the file it was read from, the SHA-256 of that file and the
place in it, and a number without them is refused by the validator of the study
(ocudu_cuda_isac.evaluation.workshop.check_tables). A table whose run, file or field is not on
this host is blocked with that reason and is never made from another run (rule 9): the other
tables are still made, and the exit status is 1.

A table carries the label "accepted demonstration, build acceptance": it validates the
environment and grades nothing. The time of a window by owner is reduced by
summarizers/summarize_demo_results.py of the checkout, whose figures are those that the documents
of Sprints 4.4 and 4.5 print: it is loaded from there, and no second reduction is written here.
The tool lay at the top of the checkout until 2026-12-14. It is loaded from one place, the one
that the tree holds, and a checkout without it there blocks the one table that it reduces.

This tool opens every file of a run for reading and writes only into its own new output
directory. Standard library only. ASCII only.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import re
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

CONFIG_SCHEMA = "ws-tables-config/v1"
DEFAULT_CONFIG = "experiments/infocom_ws/tables.json"
DEFAULT_RUNS = "results/runs"
TABLES_FILE, PAGE_FILE = "tables.json", "tables.md"
OWNER_TOOL, OWNER_TOOL_DIR = "summarize_demo_results.py", "summarizers"
VERDICT = re.compile(r"^Sprint (\d+(?:\.\d+)?): ACCEPTED\b")
SCENARIOS = 8
# The steps of a window in the order in which time passes, with the owner of each: the names are those of the
# tool of Sprint 4.5.
STEPS = (
    ("air.first_to_last_sample", "Air time", "First to last sample of the window, three uplink slots"),
    ("air.last_sample_to_release", "Air time", "Last sample to the end of its slot, where the job is released"),
    ("ran.release_to_decode_start", "RAN", "Release to the start of the decode"),
    ("ran.pusch_service", "RAN", "PUSCH service: the CUDA PUSCH processor, start of the decode to its callback"),
    ("transport.callback_to_ready", "Transport", "Callback to the estimate record ready"),
    ("transport.ready_to_publish", "Transport", "Publication of the record on the ring"),
    ("transport.publish_to_notify", "Transport", "The consumer sees the record"),
    ("transport.notify_to_submit", "Transport", "The window is complete and is submitted"),
    ("isac.submit_to_ingest", "ISAC", "Ingest of the window on the device"),
    ("isac.ingest_to_kernels", "ISAC", "The kernels of the window: mean, clutter, normalizer"),
    ("isac.kernels_to_engine", "ISAC", "The model on the TensorRT engine"),
    ("isac.engine_to_decision", "ISAC", "Detector and publication of the decision"),
)
OWNERS = (("ran", "RAN, the PUSCH chain"), ("transport", "Transport between the two"), ("isac", "ISAC, the sensing chain"))


class TableError(ValueError):
    """A table cannot be made from its run of record. The message names the run, the file and the field."""


ABSENT = object()


# ---------------------------------------------------------------- reading a run
def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def lines_of(path):
    """The objects of a .jsonl file. A last line that is not finished is left out, as its writers leave it."""
    made = []
    with open(path, encoding="utf-8", errors="replace") as stream:
        for text in stream:
            text = text.strip()
            if text:
                try:
                    made.append(json.loads(text))
                except ValueError:
                    continue
    return made


def accepted(run_dir, ticket):
    """Why a run is not a run of record of its ticket, or None: its summary ends ACCEPTED without a FAIL line."""
    summary = run_dir / "summary.txt"
    if not run_dir.is_dir():
        return f"the run {run_dir.name} is not on this host"
    try:
        lines = summary.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return f"the run {run_dir.name} holds no summary.txt: it is no gate run"
    number = ticket.lstrip("S")
    said = [line for line in lines if VERDICT.match(line) and VERDICT.match(line).group(1) == number]
    failed = [line for line in lines if line.startswith("FAIL  ")]
    if not said:
        return f"the summary of {run_dir.name} holds no line 'Sprint {number}: ACCEPTED'"
    if failed:
        return f"the summary of {run_dir.name} holds {len(failed)} FAIL line(s)"
    return None


def held(value, limit=24):
    """What a record holds where a reader looked for a key: its keys, its length or its type. For a refusal."""
    if isinstance(value, dict):
        names = sorted(str(key) for key in value)
        return "it holds the keys " + ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit
                                                                  else "") if names else "it holds an empty object"
    if isinstance(value, list):
        return f"it holds a list of {len(value)}"
    return f"it holds a value of the type {type(value).__name__}"


class Source:
    """One file of a run of record: read once, hashed once, and the origin of every number taken from it."""

    def __init__(self, runs, run, relative, kind="json"):
        self.run, self.relative, self.path = run, relative, Path(runs) / run / relative
        if not self.path.is_file():
            raise TableError(f"{run}/{relative} is not on this host")
        self.sha256 = file_sha256(self.path)
        try:
            self.value = lines_of(self.path) if kind == "lines" else json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise TableError(f"{run}/{relative} cannot be read: {error}") from None

    def pick(self, *keys, optional=False):
        """The value at a path of keys. A missing key is named with its file, or gives None where it is optional."""
        value = self.value
        for depth, key in enumerate(keys):
            try:
                value = value[key]
            except (KeyError, IndexError, TypeError):
                if optional:
                    return None
                raise TableError(f"{self.run}/{self.relative} holds no {'/'.join(str(k) for k in keys[:depth + 1])}; "
                                 f"{held(value)} at /{'/'.join(str(k) for k in keys[:depth])}") from None
        if value is None and not optional:
            raise TableError(f"{self.run}/{self.relative} holds null at {'/'.join(str(k) for k in keys)}")
        return value

    def number(self, name, unit, *keys, value=ABSENT, pointer=None, note=None, optional=False):
        """One number of a table, with its run, its file, the hash of the file and its place in it.

        The value is read at the keys, or it is the one given: a count or a sum that this tool
        formed from the file, with the place it was formed from as its pointer.
        """
        found = self.pick(*keys, optional=optional) if value is ABSENT else value
        if found is None:
            if value is ABSENT or optional:
                return None
            raise TableError(f"{self.run}/{self.relative} gives no value for {name} ({pointer})")
        made = {"name": name, "value": found, "unit": unit, "run": self.run, "file": self.relative,
                "sha256": self.sha256, "pointer": pointer or "/" + "/".join(str(key) for key in keys)}
        if note:
            made["note"] = note
        return made


class Table:
    def __init__(self, spec):
        self.spec, self.numbers, self.rows, self.columns, self.notes, self.runs = spec, [], [], [], [], []

    def add(self, number):
        if number is not None:
            self.numbers.append(number)
            if number["run"] not in self.runs:
                self.runs.append(number["run"])
        return None if number is None else number["value"]

    def record(self, status="made", reason=None):
        made = {"id": self.spec["id"], "title": self.spec["title"], "ticket": self.spec["ticket"], "status": status,
                "reason": reason, "label": ws.TABLE_LABEL, "runs": list(self.runs) if status == "made" else [],
                "numbers": self.numbers if status == "made" else [], "columns": self.columns if status == "made" else [],
                "rows": self.rows if status == "made" else [], "notes": self.notes if status == "made" else []}
        if self.spec.get("says"):
            made["says"] = self.spec["says"]
        return made


def shown(value, places=1):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.{places}f}"
    return str(value)


def run_of(config, key):
    try:
        return config["runs"][key]["run"]
    except (KeyError, TypeError):
        raise TableError(f"the configuration names no run of record {key!r}") from None


# ---------------------------------------------------------------- Sprint 1.2
def table_ii(config, spec, runs, root):
    table, run = Table(spec), run_of(config, "s12")
    source = Source(runs, run, spec["files"]["paper"])
    if source.pick("schema") != "isac-pusch-grade/v1" or source.pick("profile") != "paper":
        raise TableError(f"{run}/{source.relative} is no isac-pusch-grade/v1 record of the profile paper")
    if source.pick("performance", "graded") is not False:
        raise TableError(f"{run}/{source.relative} grades its timing: the comparison with the paper is a record")
    measured = table.add(source.number("measured_frames", "frames", "workload", "measured"))
    table.add(source.number("tbs_bits", "bits", "workload", "tbs_bits"))
    table.add(source.number("warmup_frames", "frames", "workload", "warmup"))
    table.columns = ["Path", "Mean here, us", "Min, us", "Max, us", "Mean in the paper, us", "Difference, percent",
                     "CRC passes", "LDPC iterations"]
    for path in ("cpu", "gpu"):
        mean = table.add(source.number(f"{path}_mean_us", "us", "service_time_us", path, "mean"))
        least = table.add(source.number(f"{path}_min_us", "us", "service_time_us", path, "min"))
        most = table.add(source.number(f"{path}_max_us", "us", "service_time_us", path, "max"))
        paper = table.add(source.number(f"paper_{path}_mean_us", "us", "reference", f"{path}_mean_us"))
        delta = table.add(source.number(f"{path}_mean_delta_percent", "percent", "performance",
                                        f"{path}_mean_delta_percent"))
        passes = table.add(source.number(f"{path}_crc_pass", "frames", "decodes", f"{path}_crc_pass"))
        iterations = table.add(source.number(f"{path}_ldpc_iterations", "iterations", "ldpc_iterations", path,
                                             optional=True))
        table.rows.append([path.upper(), shown(mean), shown(least), shown(most), shown(paper), f"{delta:+.1f}",
                           f"{shown(passes)} of {shown(measured)}", shown(iterations, 2)])
    speedup = table.add(source.number("speedup", "ratio", "reported_speedup"))
    paper = table.add(source.number("paper_speedup", "ratio", "reference", "speedup"))
    mismatches = table.add(source.number("cpu_gpu_byte_mismatches", "bytes", "decodes", "cpu_gpu_byte_mismatches"))
    table.add(source.number("crc_disagreements", "frames", "decodes", "crc_disagreements", optional=True))
    table.add(source.number("resident_gpu_timing", "frames", "decodes", "resident_gpu_timing", optional=True))
    stage = table.add(source.number("gpu_ldpc_decode_mean_us", "us", "gpu_stages_us", "LDPC decode", "mean", optional=True))
    table.notes = [
        f"Speedup {shown(speedup, 2)}x here against {shown(paper, 2)}x in the paper. Byte mismatches between the two "
        f"paths: {shown(mismatches)}." + (f" LDPC decode on the device: {shown(stage)} us in the mean by CUDA events."
                                          if stage is not None else ""),
        f"Reference: {source.pick('reference', 'comparison')} ({source.pick('reference', 'revision')}). Settings that "
        f"the table of the paper does not state: {source.pick('local_settings')}.",
        "Correctness is graded by the gate of Sprint 1.2. The timing is recorded beside the paper and is not graded."]
    return table


# ---------------------------------------------------------------- Sprint 4.3
def _visits(source):
    """Scenario -> its ended visit of a pass, where every scenario is visited once."""
    found = {}
    for line in source.value:
        if isinstance(line, dict) and line.get("state") == "ended" and line.get("scenario") is not None:
            if line["scenario"] in found:
                raise TableError(f"{source.run}/{source.relative} holds two visits of {line['scenario']}: it is no pass of "
                                 "the operation test")
            found[line["scenario"]] = line
    return found


def _checks(visit):
    """(passed, built, the states by name) of the checks of one visit."""
    states = {item.get("check"): item.get("state") for item in visit.get("checks") or [] if isinstance(item, dict)}
    built = [name for name, state in states.items() if state != "not_built"]
    return sum(states[name] == "passed" for name in built), len(built), states


def _branch(axes, name):
    runtime, stage = (axes.get("runtime") or {}).get(name), (axes.get("input_stage") or {}).get(name)
    return "off" if runtime in (None, "off") else f"{runtime} on {stage}"


def scenarios(config, spec, runs, root):
    table, first, second = Table(spec), run_of(config, "s43"), run_of(config, "s44")
    start = Source(runs, first, spec["files"]["s43_start"])
    passed = Source(runs, first, spec["files"]["s43_visits"], "lines")
    later = Source(runs, second, spec["files"]["s44_visits"], "lines")
    listed = start.pick("scenarios", "list")
    mine, theirs = _visits(passed), _visits(later)
    table.columns = ["Scenario", "Role", "Launches", "GPU sharing", "cuSense-like branch", "Delay-Doppler branch", "Fault",
                     "Streams", "Blocks decoded of released", "Pass of S4.3", "Pass of S4.4"]
    functions = {first: 0, second: 0}
    released_total = decoded_total = 0
    for place, entry in enumerate(listed):
        name, axes = entry["name"], entry.get("axes") or {}
        row = [name, entry.get("role", "-")]
        if name not in mine:
            raise TableError(f"{first}/{passed.relative} holds no ended visit of the scenario {name}")
        visit, facts = mine[name], mine[name].get("facts") or {}
        processes = facts.get("processes") or {}
        row.append(", ".join(f"{role}: {found.get('kind')}" for role, found in sorted(processes.items())) or "-")
        row.append(f"{axes.get('gpu_sharing')}; label {facts.get('sharing')}"
                   + ("" if facts.get("verified") is None else f", verified {shown(facts.get('verified'))}"))
        row += [_branch(axes, "cusense_like"), _branch(axes, "delay_doppler"), str(axes.get("fault", "-")),
                ", ".join((entry.get("streams") or {}).get("produces") or []) or "-"]
        counts = visit.get("counts") or {}
        if "radio.releases.released" in counts:
            released = table.add(passed.number(f"{name}.released_blocks", "blocks", value=counts["radio.releases.released"],
                                               pointer=f"scenario={name}/counts/radio.releases.released"))
            decoded = table.add(passed.number(f"{name}.decoded_blocks", "blocks", value=counts.get("radio.tb.cuda.decoded"),
                                              pointer=f"scenario={name}/counts/radio.tb.cuda.decoded"))
            released_total, decoded_total = released_total + released, decoded_total + (decoded or 0)
            row.append(f"{shown(decoded)} of {shown(released)}")
        else:
            row.append("no receiver")
        for source, visits, run in ((passed, mine, first), (later, theirs, second)):
            if name not in visits:
                raise TableError(f"{run}/{source.relative} holds no ended visit of the scenario {name}")
            good, built, states = _checks(visits[name])
            verdict = visits[name].get("verdict")
            tag = "s43" if run == first else "s44"
            table.add(source.number(f"{name}.functions_{tag}", "verdict", value=verdict == "functions",
                                    pointer=f"scenario={name}/verdict"))
            table.add(source.number(f"{name}.checks_passed_{tag}", "checks", value=good, pointer=f"scenario={name}/checks"))
            table.add(source.number(f"{name}.checks_built_{tag}", "checks", value=built, pointer=f"scenario={name}/checks"))
            functions[run] += verdict == "functions"
            missing = sorted(check for check, state in states.items() if state == "not_built")
            row.append(f"{verdict}, {good} of {built} checks" + (f" ({', '.join(missing)} not built then)" if missing else ""))
        table.rows.append(row)
        table.add(start.number(f"{name}.position", "place", value=place, pointer=f"/scenarios/list/{place}/name"))
    table.add(start.number("scenarios", "scenarios", value=len(listed), pointer="/scenarios/list"))
    table.add(passed.number("functioning_s43", "scenarios", value=functions[first], pointer="verdict of every ended visit"))
    table.add(later.number("functioning_s44", "scenarios", value=functions[second], pointer="verdict of every ended visit"))
    table.add(passed.number("released_blocks", "blocks", value=released_total,
                            pointer="sum of counts/radio.releases.released"))
    table.add(passed.number("decoded_blocks", "blocks", value=decoded_total, pointer="sum of counts/radio.tb.cuda.decoded"))
    if len(listed) != SCENARIOS:
        raise TableError(f"{first}/{start.relative} lists {len(listed)} scenarios, and the demonstration has {SCENARIOS}")
    table.notes = [
        f"{functions[first]} of {len(listed)} scenarios function in the pass of the operation test of Sprint 4.3 and "
        f"{functions[second]} of {len(listed)} in that of Sprint 4.4, which added the check kpi. {shown(decoded_total)} of "
        f"{shown(released_total)} released blocks of the scenarios with a receiver decoded in the pass of Sprint 4.3.",
        "A verdict says that a scenario launched as its entry names, produced its streams, reconciles and is counted "
        "alike twice. It grades no service level: the levels of the demonstration are proposed."]
    return table


# ---------------------------------------------------------------- Sprint 4.4
def load_owner_tool(root):
    path = Path(root) / OWNER_TOOL_DIR / OWNER_TOOL
    if not path.is_file():
        raise TableError(f"{OWNER_TOOL_DIR}/{OWNER_TOOL} is not in the checkout: the time of a window by owner is its reduction")
    try:
        spec = importlib.util.spec_from_file_location("summarize_demo_results", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in ("visit_of", "relocated", "median"):
            getattr(module, name)
    except Exception as error:  # the tool is another file: whatever it raises blocks this table and no other
        raise TableError(f"{OWNER_TOOL} cannot be loaded: {error!r}") from None
    return module, file_sha256(path)


def window_by_owner(config, spec, runs, root):
    table, run = Table(spec), run_of(config, "s44")
    tool, tool_sha256 = load_owner_tool(root)
    deployment = Path(runs) / run / spec["files"]["deployment"]
    listing = Source(runs, run, spec["files"]["deployment"] + "/visits.jsonl", "lines")
    visits = [line for line in listing.value if isinstance(line, dict) and line.get("state") == "ended"
              and line.get("scenario") == spec["scenario"] and line.get("graded_loop")]
    if not visits:
        raise TableError(f"{run}/{listing.relative} holds no ended visit of {spec['scenario']} in a graded loop")
    branches, inputs = [], [(listing.relative, listing.sha256)]
    for record in visits:
        directory = record.get("directory") or f"loops/{record.get('visit')}"
        visit_dir, marker = deployment / directory, "/" + directory + "/"
        try:
            entry = tool.visit_of(deployment, record)
        except Exception as error:
            raise TableError(f"{OWNER_TOOL} cannot reduce the visit {directory} of {run}: {error!r}") from None
        found = next((item for item in entry.get("branches") or [] if item.get("branch") == spec["branch"]), None)
        if found is None or not found.get("owners_us") or not found.get("latency_us"):
            why = (found or {}).get("problem") or entry.get("problem_here") or "it scored no window with its marks"
            raise TableError(f"the visit {directory} of {run} has no time by owner for the branch {spec['branch']}: {why}")
        branches.append((directory, found))
        # What the reduction read of this visit: the request, the decision lines of the branch and the release lines.
        request = visit_dir / "recount.request.json"
        raw = [request, visit_dir / "native" / "pacing" / "releases.jsonl"]
        try:
            specs = json.loads(request.read_text(encoding="utf-8")).get("branches") or []
        except (OSError, ValueError) as error:
            raise TableError(f"{run}/{directory}/recount.request.json cannot be read: {error}") from None
        lines = next((tool.relocated(item.get("decisions"), visit_dir, marker) for item in specs
                      if item.get("branch") == spec["branch"]), None)
        raw.append(lines)
        for path in raw:
            if path is None or not Path(path).is_file():
                raise TableError(f"a raw file of the visit {directory} of {run} is not on this host: {path}")
            try:
                name = Path(path).resolve().relative_to((Path(runs) / run).resolve()).as_posix()
            except ValueError:
                name = str(path)
            inputs.append((name, file_sha256(path)))
    digest = hashlib.sha256(json.dumps(sorted(inputs), separators=(",", ":")).encode("ascii")).hexdigest()
    place = f"{spec['files']['deployment']}: {len(inputs)} raw files of {len(visits)} visits, hashed together"

    def pooled(name, field, key="owners_us"):
        values = [found.get(key, {}).get(name) if key == "owners_us" else found.get(key) for _, found in branches]
        values = [value.get(field) for value in values if isinstance(value, dict) and value.get(field) is not None]
        if len(values) != len(branches):
            raise TableError(f"a visit of {run} has no {field} of {name or key} for the branch {spec['branch']}")
        return tool.median(values) if field == "p50" else max(values)

    def number(name, unit, value, how):
        return table.add({"name": name, "value": value, "unit": unit, "run": run, "file": place, "sha256": digest,
                          "pointer": how})

    middle = "the median of the visit medians, by " + OWNER_TOOL
    largest = "the largest 99th percentile of a visit, by " + OWNER_TOOL
    table.columns = ["Owner", "Step", "Median, us", "99th percentile, us"]
    steps = {}
    for name, owner, said in STEPS:
        steps[name] = number(f"{name}.p50_us", "us", pooled(name, "p50"), middle)
        table.rows.append([owner, said, shown(steps[name]), shown(number(f"{name}.p99_us", "us", pooled(name, "p99"), largest))])
    latency = number("first_sample_to_decision.p50_us", "us", pooled(None, "p50", "latency_us"), middle)
    tail = number("first_sample_to_decision.p99_us", "us", pooled(None, "p99", "latency_us"), largest)
    most = number("first_sample_to_decision.max_us", "us", pooled(None, "max", "latency_us"),
                  "the largest window of a visit, by " + OWNER_TOOL)
    table.rows.append(["", "First sample to decision", shown(latency), shown(tail)])
    after = number("last_sample_to_decision.p50_us", "us", pooled("last_sample_to_decision", "p50"), middle)
    air = round(steps["air.first_to_last_sample"] + steps["air.last_sample_to_release"], 2)
    owners = [("Air time, set by the frame structure", number("air.p50_us", "us", air, "the sum of the medians of its two "
                                                                                    "steps"), None)]
    for name, said in OWNERS:
        owners.append((said, number(f"{name}.p50_us", "us", pooled(name, "p50"), middle), None))
    windows = number("windows", "windows", sum(found.get("scored") or 0 for _, found in branches),
                     "the scored windows of the visits")
    late = number("late_windows", "windows", sum(found.get("late") or 0 for _, found in branches),
                  "the windows beyond the deadline of the demonstration, which is proposed")
    number("visits", "visits", len(branches), "the ended visits of the scenario in graded loops")
    for said, value, _ in owners:
        share = number(f"share_of_latency.{said.split(',')[0].split()[0].lower()}", "percent",
                       round(100.0 * value / latency, 1), "its median over the median of the latency")
        behind = None
        if not said.startswith("Air"):
            behind = number(f"share_after_last_sample.{said.split(',')[0].split()[0].lower()}", "percent",
                            round(100.0 * value / after, 1), "its median over the median from the last sample")
        table.rows.append([said, "Owner: median, share of the latency" + (", share after the last sample" if behind else ""),
                           shown(value), f"{shown(share)} percent" + (f", {shown(behind)} percent" if behind else "")])
    table.notes = [
        f"The cuSense-like branch on the native runtime beside the receiver, scenario {spec['scenario']}: "
        f"{shown(windows)} windows in {len(branches)} visits of the graded loops, {shown(late)} late; the largest took "
        f"{shown(most)} us. After the last sample a window needs {shown(after)} us in the median.",
        "A step is a median of its own, so the steps do not add up exactly to the median of the latency. The PUSCH "
        "service is one figure: the tap delivers the estimate when the processor has returned.",
        f"Reduced by {OWNER_TOOL} ({tool_sha256[:16]}) from the decision lines and the release lines of each visit."]
    return table


# ---------------------------------------------------------------- Sprint 3.6
def sensing_runtime(config, spec, runs, root):
    table, run = Table(spec), run_of(config, "s36")
    latency = Source(runs, run, spec["files"]["latency"])
    parity = Source(runs, run, spec["files"]["parity"])
    if latency.pick("graded") is not False:
        raise TableError(f"{run}/{latency.relative} grades its latency: it is a record")
    table.columns = ["Runtime", "Device", "Engine", "Windows", "Median, us", "99th percentile, us", "Largest, us"]
    for name in ("native", "reference"):
        count = table.add(latency.number(f"{name}.windows", "windows", name, "cusense_boundary", "count"))
        middle = table.add(latency.number(f"{name}.boundary_p50_us", "us", name, "cusense_boundary", "p50_us"))
        tail = table.add(latency.number(f"{name}.boundary_p99_us", "us", name, "cusense_boundary", "p99_us"))
        most = table.add(latency.number(f"{name}.boundary_max_us", "us", name, "cusense_boundary", "max_us"))
        table.rows.append([name, str(latency.pick(name, "device")), str(latency.pick(name, "engine")), shown(count),
                           shown(middle), shown(tail), shown(most)])
    stages = []
    for stage in ("collect", "ingest", "kernels", "engine"):
        value = table.add(latency.number(f"native.{stage}_p50_us", "us", "native", "stages", stage, "p50_us", optional=True))
        if value is not None:
            stages.append(f"{stage} {shown(value)} us")
    ratio = table.add(latency.number("reference_over_native_p50", "ratio", "comparison", "cusense_boundary", "p50_us",
                                     "reference_over_native"))
    table.add(latency.number("reference_over_native_p99", "ratio", "comparison", "cusense_boundary", "p99_us",
                             "reference_over_native", optional=True))
    whole = table.add(latency.number("native.end_to_end_p50_us", "us", "native", "end_to_end", "p50_us", optional=True))
    windows = table.add(parity.number("parity.windows", "windows", "totals", "windows"))
    agree = table.add(parity.number("parity.decisions_agree", "windows", "totals", "decisions_agree"))
    flips = parity.pick("totals", "flips")
    flips = table.add(parity.number("parity.flips", "windows", value=len(flips) if isinstance(flips, list) else flips,
                                    pointer="/totals/flips"))
    logit = table.add(parity.number("parity.largest_logit_difference", "logit", "totals", "largest_logit_difference"))
    table.notes = [
        "The sensor alone on the device, from the notification of the last record of a window to its decision, which "
        f"is the boundary of the published figure. The reference takes {shown(ratio, 1)} times the native median."
        + (f" Native stages in the median: {', '.join(stages)}." if stages else "")
        + (f" First sample to decision: {shown(whole)} us, most of it the acquisition of the window." if whole else ""),
        f"Parity on held-out windows: {shown(agree)} of {shown(windows)} decisions agree, {shown(flips)} flip(s), the "
        f"largest logit difference {logit:.2e}.",
        "Recorded and not graded: no receiver runs beside the sensor in this arm."]
    return table


# ---------------------------------------------------------------- Sprint 3.2
def tap_and_ring(config, spec, runs, root):
    table, run = Table(spec), run_of(config, "s32")
    measured = Source(runs, run, spec["files"]["comparison"])
    grade = Source(runs, run, spec["files"]["grade"])
    table.columns = ["Measured", "Observations", "Mean, us", "Largest, us"]
    said = (("service_us", "The tap in the mode timed: read of the grid to the publication store"),
            ("estimate_us", "Of it, the estimate"), ("publish_us", "Of it, the admission, the header and the publication"))
    for name, text in said:
        count = table.add(measured.number(f"tap.{name}.count", "observations", "timed", "tap_us", name, "count"))
        mean = table.add(measured.number(f"tap.{name}.mean", "us", "timed", "tap_us", name, "mean"))
        most = table.add(measured.number(f"tap.{name}.max", "us", "timed", "tap_us", name, "max"))
        table.rows.append([text, shown(count), shown(mean), shown(most)])
    for part, text in (("grid_digest_us", "The mode audit: the digest of the grid"),
                       ("payload_digest_us", "The mode audit: the digest of the payload")):
        mean = table.add(measured.number(f"audit.{part}.mean", "us", "audit", "parts_us", part, "mean", optional=True))
        if mean is not None:
            count = measured.pick("audit", "parts_us", part, "count", optional=True)
            table.rows.append([text, shown(count), shown(mean), "-"])
    for mode, text in (("timed", "Delay of a spinning consumer, publication store to its read"),
                       ("wait", "Delay of a consumer asleep on its eventfd")):
        middle = table.add(measured.number(f"consumer.{mode}.p50", "us", mode, "consumer_delay_us", "p50", optional=True))
        most = table.add(measured.number(f"consumer.{mode}.max", "us", mode, "consumer_delay_us", "max", optional=True))
        if middle is not None:
            count = measured.pick(mode, "consumer_delay_us", "count", optional=True)
            table.rows.append([text + " (median, largest)", shown(count), shown(middle), shown(most)])
    published = table.add(measured.number("publications", "records", "timed", "account", "published"))
    digests = table.add(measured.number("digests_in_window", "digests", "timed", "hash_in_window", "digests"))
    checks = [item for item in grade.pick("results") if isinstance(item, dict) and item.get("case") == "timed"
              and item.get("check") == "no system call"]
    if len(checks) != 1:
        raise TableError(f"{run}/{grade.relative} holds {len(checks)} checks 'no system call' of the case timed")
    quiet = table.add(grade.number("no_system_call_check_passed", "check", value=bool(checks[0].get("passed")),
                                   pointer="/results[case=timed,check=no system call]/passed"))
    table.notes = [
        f"The producer makes no system call between an admission and its publication, by the count of the library's own "
        f"shim: the check of the gate {'passed' if quiet else 'FAILED'} over {shown(published)} publications. SHA-256 "
        f"between the first fill and the drain of a timed run: {shown(digests)} digests.",
        "The first observation of a run is excluded. These are a few dozen values on a host that is not tuned and not "
        "paced: they bound the cost of the tap and are no tail statement."]
    return table


# ---------------------------------------------------------------- Sprints 3.5 and 3.6
def cusense_differences(config, spec, runs, root):
    table = Table(spec)
    table.columns = ["Sprint", "This implementation against the published design", "Contract", "Run"]
    sources = {}
    for key, ticket in (("s35", "S3.5"), ("s36", "S3.6")):
        run = run_of(config, key)
        source = sources[key] = Source(runs, run, spec["files"][key])
        if source.pick("graded") is not False:
            raise TableError(f"{run}/{source.relative} is graded: the published figures are a reference and no target")
        contract = spec["contracts"][key]
        if not (Path(root) / contract).is_file():
            raise TableError(f"the contract {contract} is not in this checkout")
        lines = source.pick("differences")
        if not isinstance(lines, list) or not lines:
            raise TableError(f"{run}/{source.relative} lists no difference")
        for place, text in enumerate(lines):
            table.add(source.number(f"{key}.difference.{place + 1:02d}", "text", value=str(text),
                                    pointer=f"/differences/{place}", note=contract))
            table.rows.append([ticket, str(text), contract, run])
        table.add(source.number(f"{key}.differences", "lines", value=len(lines), pointer="/differences"))
    early, late = sources["s35"], sources["s36"]
    published = table.add(late.number("published_live_inference_us", "us", "published", "live_inference_us", "value"))
    error = table.add(late.number("published_position_error_mean_cm", "cm", "published", "position_error_cm", "mean"))
    native = table.add(late.number("native_boundary_p50_us", "us", "measured", "latency", "native", "cusense_boundary",
                                   "p50_us"))
    position = table.add(early.number("position_error_kalman_mean_cm", "cm", "measured", "position_error", "kalman",
                                      "mean_cm", optional=True))
    table.notes = [
        f"Published: {shown(published)} us for one live inference and a mean position error of {shown(error)} cm "
        f"({late.pick('published', 'source')}). Recorded here beside them and not graded: {shown(native)} us in the "
        "median by the same boundary, with the sensor alone on the device"
        + (f", and a mean position error of {shown(position)} cm on held-out windows after the Kalman filter"
           if position is not None else "") + ".",
        "A published figure of another system is recorded beside a measured one and is no target: the lines above say "
        "why the two are not like for like."]
    return table


BUILDERS = {"table_ii": table_ii, "scenarios": scenarios, "window_by_owner": window_by_owner,
            "sensing_runtime": sensing_runtime, "tap_and_ring": tap_and_ring, "cusense_differences": cusense_differences}


# ---------------------------------------------------------------- all of them
def load_config(path):
    try:
        config = json.loads(Path(path).read_text(encoding="ascii"))
    except (OSError, ValueError) as error:
        raise TableError(f"cannot read the configuration {path}: {error}") from None
    if not isinstance(config, dict) or config.get("schema") != CONFIG_SCHEMA or config.get("label") != ws.TABLE_LABEL:
        raise TableError(f"{path} is no {CONFIG_SCHEMA} object under the label {ws.TABLE_LABEL!r}")
    names = [spec.get("id") for spec in config.get("tables") or []]
    if sorted(names) != sorted(BUILDERS) or len(set(names)) != len(names):
        raise TableError(f"{path} names the tables {', '.join(str(name) for name in names)}, and this tool makes: "
                         + ", ".join(BUILDERS))
    for key, entry in (config.get("runs") or {}).items():
        if not isinstance(entry, dict) or not entry.get("run") or not re.fullmatch(r"S\d+\.\d+", str(entry.get("ticket"))):
            raise TableError(f"{path}: the run of record {key} names its run and its ticket")
    for spec in config["tables"]:
        missing = [key for key in spec.get("reads") or [] if key not in config["runs"]]
        if missing or not spec.get("reads") or not spec.get("title") or not spec.get("ticket") or not spec.get("files"):
            raise TableError(f"{path}: the table {spec.get('id')} names its title, its ticket, its files and the runs of "
                             "record it reads")
    return config


def build(config, runs, root=ROOT):
    """Every table of the configuration, made or blocked. Returns the ws-tables/v1 record."""
    runs, tables = Path(runs), []
    for spec in config["tables"]:
        table = Table(spec)
        try:
            for key in spec["reads"]:
                entry = config["runs"][key]
                why = accepted(runs / entry["run"], entry["ticket"])
                if why:
                    raise TableError(why)
            tables.append(BUILDERS[spec["id"]](config, spec, runs, root).record())
        except TableError as error:
            tables.append(table.record("blocked", str(error)))
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
            last = traceback.extract_tb(error.__traceback__)[-1]
            tables.append(table.record("blocked", f"a record of its run has another shape than its writer gives it: "
                                                  f"{type(error).__name__}: {error}, at {Path(last.filename).name}:"
                                                  f"{last.lineno} in {last.name}: {(last.line or '').strip()[:160]}"))
    return {"schema": ws.TABLES_SCHEMA, "label": ws.TABLE_LABEL, "graded": False,
            "grades": "nothing: the tables validate the environment from runs that their own gates accepted",
            "host": platform.node(), "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "runs_directory": str(runs), "tables": tables}


def inputs(config, runs):
    """What a plan names: every file that the configuration lists, with its hash or the word absent."""
    runs, found = Path(runs), []
    for spec in config["tables"]:
        for key in spec["reads"]:
            entry = config["runs"][key]
            found.append({"table": spec["id"], "run": entry["run"], "file": "summary.txt",
                          "state": accepted(runs / entry["run"], entry["ticket"]) or "ACCEPTED"})
        for name, relative in sorted(spec["files"].items()):
            key = name[:3] if name[:3] in spec["reads"] else spec["reads"][0]
            path = runs / config["runs"][key]["run"] / relative
            state = "a directory" if path.is_dir() else file_sha256(path) if path.is_file() else "absent"
            found.append({"table": spec["id"], "run": config["runs"][key]["run"], "file": relative, "state": state})
    return found


def page(record):
    """The tables as one Markdown page, each with the runs and the files its numbers were read from."""
    lines = ["# Tables of the accepted environment", "",
             f"Label: **{record['label']}**. They validate the environment and grade nothing. Written on "
             f"{record.get('host')} at {record.get('utc')} from the runs of record under `{record.get('runs_directory')}`.",
             ""]
    for table in record["tables"]:
        lines += [f"## {table['title']}", "", f"`{table['id']}`, {table['ticket']}, {table['label']}.", ""]
        if table["status"] == "blocked":
            lines += [f"**Blocked:** {table['reason']}", ""]
            continue
        lines.append("| " + " | ".join(table["columns"]) + " |")
        lines.append("|" + "---|" * len(table["columns"]))
        lines += ["| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |" for row in table["rows"]]
        lines += [""] + [note for note in table["notes"]] + [""]
        files = sorted({(number["run"], number["file"], number["sha256"]) for number in table["numbers"]})
        lines += ["Read from:", ""] + [f"- `{run}`, `{name}`, SHA-256 `{digest[:16]}`" for run, name, digest in files] + [""]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / DEFAULT_CONFIG)
    parser.add_argument("--runs", type=Path, default=ROOT / DEFAULT_RUNS, help="the directory of the runs of record")
    parser.add_argument("--output-dir", type=Path, help="a new directory for tables.json and tables.md")
    parser.add_argument("--plan", action="store_true", help="name every input by hash and write nothing")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except TableError as error:
        parser.exit(2, f"ws_tables: {error}\n")
    if args.plan:
        for item in inputs(config, args.runs):
            print(f"PLAN  {item['table']}: {item['run']}/{item['file']}: {item['state']}")
        return 0
    if args.output_dir is None:
        parser.exit(2, "ws_tables: name a new directory with --output-dir, or ask for --plan\n")
    if args.output_dir.exists():
        parser.exit(2, f"ws_tables: {args.output_dir} already exists. Evidence is never overwritten.\n")
    record = build(config, args.runs)
    record["config_sha256"] = file_sha256(args.config)
    counts = ws.check_tables(record)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / TABLES_FILE).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="ascii")
    (args.output_dir / PAGE_FILE).write_bytes(page(record).encode("ascii", "backslashreplace"))
    for table in record["tables"]:
        if table["status"] == "made":
            print(f"PASS  table {table['id']}: {len(table['numbers'])} numbers from {', '.join(table['runs'])}")
        else:
            print(f"FAIL  table {table['id']}: blocked: {table['reason']}")
    print(f"ws_tables: {counts['made']} of {counts['tables']} tables made, {counts['numbers']} numbers, each with its run "
          f"and the hash of its file ({args.output_dir / TABLES_FILE})")
    return 0 if counts["blocked"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
