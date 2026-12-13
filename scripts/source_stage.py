#!/usr/bin/env python3
"""The job of workshop step I-07: SRS as a sensing source, staged at both cells (selector channel_sources).

A lean pass of Sprint 6.9. The job replays the training and the validation entries of the SRS
sets, ws_srs_20 and ws_srs_100, through the native tool srs_stage of the adapter, which forms the
received grid of every occasion with the channel application of Sprint 2.3 and executes the SRS
estimator of the pinned receiver on it. Three stages for each cell, each of which ends with one
record, is never run twice and overwrites nothing:

  fixture   srs_stage --fixture writes the transmit grid of one occasion with the sequence
            generator of the pin and proves it on the unity channel, on the host and on the
            device. The grid is bound by hash and compared with the source module.   fixture.json
  replay    the entries of both open groups in runs of one grid gain. For every run: the channel
            plan and the plan of the tool, the run of srs_stage, every hash again, and the
            offline control of O1 and O2 on every occasion.                           replay.json
  row       the windows and the intervals of what was replayed, the evidence of the estimator,
            and the row srs of the cell.                                          source_row.json

When both cells have their row the job writes source_matrix.json.

    python scripts/source_stage.py plan                      what the job would run; launches nothing
    python scripts/source_stage.py run --cost FILE           run or resume the job
    python scripts/source_stage.py status
    python scripts/source_stage.py approve --cost FILE --by NAME

The quick check of the step, make check-i07, runs the smallest instance of this job with --probe
inside its run directory and writes cost.json: what the job costs on this host, from runs of two
sizes. The job starts with that record. Where the cost lies above the bound that the study
declares, it asks for a recorded approval as well (rule 8 of docs/dev/TESTING.md); below it, it
asks for none, as the job of I-06.5 did.

The job reads training and validation entries only. It holds the host by rule G5 of the guard
while it launches, and it is in no gate: make accept-i07 reads what it left.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import channel_sources as cs  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

STUDY = "experiments/infocom_ws/sources/sources.json"
APPROVAL = "experiments/infocom_ws/sources/approval.json"
APPROVAL_SCHEMA = "ws-source-job-approval/v1"
COST_SCHEMA = "source-stage-cost/v1"
JOB_SCHEMA = "ws-source-job/v1"
FIXTURE_RECORD_SCHEMA = "source-fixture-stage/v1"
REPLAY_SCHEMA = "source-replay/v1"
STAGES = ("fixture", "replay", "row")
RECORDS = {"fixture": "fixture.json", "replay": "replay.json", "row": "source_row.json"}
MATRIX_FILE = "source_matrix.json"
ENTRIES_FILE = "entries.json"
ROLES = ws.OPEN_GROUPS
TOOL = "srs/srs_stage"
# The job of this step launches the tool once for a part, and a launch that dropped an estimate is an outcome that
# its row states: the kept job of I-07 dropped none. A unit of the campaign (I-15) sets LAUNCHES above one. A launch
# that dropped an estimate is then no record of the unit (rule 33 of the testing page: the error of a device is no
# answer of the estimator). It is kept below LAUNCHES_DIR, apart from the parts, and the part is launched again, at
# most LAUNCHES times at one start. A part of which a backend estimated nothing in the last of them stops the stage.
LAUNCHES = 1
LAUNCHES_DIR = "launches"
KERNEL_WORDS = ("nvrm", "xid", "nvgpu", "nvidia", "out of memory", "oom")
# What a job may cost without a recorded approval: the job of I-06.5, about nine minutes, asked for none.
APPROVAL_ABOVE = {"hours": 1.0, "bytes": 50 * 10 ** 9}


class JobError(RuntimeError):
    """The job cannot go on. The message says what to look at."""


def digest(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def write_once(path, value):
    """Write a record that ends a stage: whole or not at all, and never over another."""
    path = Path(path)
    if path.exists():
        raise JobError(f"{path} already exists. A record of the job is never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii")
    os.replace(partial, path)
    return path


def set_aside(path):
    """Rename what an interrupted stage left. It stays beside the new attempt."""
    path = Path(path)
    if not path.exists():
        return None
    number = 1
    while path.with_name(f"{path.name}.interrupted-{number}").exists():
        number += 1
    moved = path.with_name(f"{path.name}.interrupted-{number}")
    path.rename(moved)
    return moved


def shown(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def printable(text, limit=300):
    """What a tool printed, as one line of printable ASCII (rule 14 of the testing page)."""
    return "".join(letter if 32 <= ord(letter) < 127 else " " for letter in " ".join(str(text).split()))[:limit]


def host_snapshot():
    """What the host shows when a launch has ended with a dropped estimate: its memory, the clients of the GPU and
    what the driver last wrote to the kernel log.

    It is read behind the launch and proves no cause: it is what a reader of the failure starts from. A command
    that the host does not have leaves its field empty, and nothing here stops a stage.
    """
    made = {"utc": utc_now(), "meminfo_kb": None}
    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            found = dict(line.split(":", 1) for line in stream if ":" in line)
        made["meminfo_kb"] = {name: int(found[name].split()[0]) for name in
                              ("MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached", "SwapTotal", "SwapFree")
                              if name in found}
    except (OSError, ValueError):
        pass
    commands = {"gpu": ["nvidia-smi", "--query-gpu=name,compute_mode,memory.used,memory.total,utilization.gpu",
                        "--format=csv,noheader"],
                "compute_apps": ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                 "--format=csv,noheader"],
                "kernel": ["journalctl", "-k", "-n", "400", "--no-pager", "-o", "short-iso"]}
    for name, command in commands.items():
        try:
            done = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=20, check=False)
        except (OSError, subprocess.SubprocessError):
            made[name] = None
            continue
        lines = [printable(line) for line in done.stdout.splitlines() if line.strip()]
        if name == "kernel":
            lines = [line for line in lines if any(word in line.lower() for word in KERNEL_WORDS)][-20:]
        made[name] = lines[:40]
    return made


def launch_counts(found, backends):
    """What one launch of the tool estimated and dropped, by backend, from its report or from the record of its part."""
    return {name: {key: found["backends"][name][key] for key in ("estimated", "dropped")} for name in backends}


def said_of(counts):
    return ", ".join(f"{name} {found['estimated']} estimated and {found['dropped']} dropped"
                     for name, found in counts.items())


def launch_aside(cell, name, snapshot=False):
    """Move what a launch that dropped an estimate left below LAUNCHES_DIR, apart from the parts. Returns its place.

    It stays, with its log, its plans and what it wrote. A launch of this start takes a snapshot of the host with it.
    """
    where = cell.directory / "replay" / name
    if snapshot:
        try:
            (where / "host.json").write_text(json.dumps(host_snapshot(), indent=2, sort_keys=True) + "\n",
                                             encoding="ascii", errors="replace")
        except Exception:  # noqa: BLE001 - the snapshot lies beside the evidence and is never the reason a stage stops
            pass
    number = 1
    while (cell.directory / LAUNCHES_DIR / f"{name}.launch-{number}").exists():
        number += 1
    moved = cell.directory / LAUNCHES_DIR / f"{name}.launch-{number}"
    moved.parent.mkdir(parents=True, exist_ok=True)
    where.rename(moved)
    return moved


def launches_aside(cell, name, report_file):
    """The launches of one part that were set aside, in their order: where each lies and what its report counted."""
    found = sorted((cell.directory / LAUNCHES_DIR).glob(f"{name}.launch-*"),
                   key=lambda path: int(path.name.rsplit("-", 1)[1]))
    return [{"directory": f"{LAUNCHES_DIR}/{path.name}",
             "backends": launch_counts(read_json(path / "out" / report_file), cell.backends)} for path in found]


# ---------------------------------------------------------------- the two questions the job asks of a host
def launch(command, log, timeout, env=None):
    """One command with its output in a log. Returns (status, its last line as printable text)."""
    command = [str(word) for word in command]
    with open(log, "wb") as stream:
        stream.write((shlex.join(command) + "\n").encode())
        stream.flush()
        try:
            status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, env=env,
                                    check=False).returncode
        except subprocess.TimeoutExpired:
            status = 124
        except OSError as error:
            stream.write(f"{type(error).__name__}: {error}\n".encode())
            status = 127
    text = Path(log).read_text(errors="replace").strip().splitlines()
    return status, printable(text[-1] if len(text) > 1 else "")


def find_tool(build):
    """srs_stage of a verified adapter build: (path, facts of the build).

    The receipt of the adapter binds every source of its tree, the directory srs/ among them, and
    is verified by the accepted builder. The tool itself is no executable of the demonstration,
    so the receipt does not list it: its hash is taken here and recorded with every stage.
    """
    import native_adapter

    build = Path(build)
    try:
        receipt = native_adapter.verified_receipt(build)
    except native_adapter.AdapterError as error:
        raise JobError(f"the adapter build {shown(build)} is not usable: {error} Rebuild it: make adapter-build") from None
    tool = build / TOOL
    if not tool.is_file():
        raise JobError(f"the adapter build holds no {TOOL}: it was built before the step added native/ocudu_adapter/srs. "
                       "Rebuild it: make adapter-build")
    return tool, {"build": shown(build), "receipt_completed_utc": receipt.get("completed_utc"),
                  "ocudu_build": receipt.get("ocudu_build"), "tests_run": receipt.get("tests_run"),
                  "srs_sources": {name: value for name, value in sorted(receipt["sources"].items())
                                  if name.startswith("native/ocudu_adapter/srs/")}}


def tool_env():
    """The environment of the tool, without a variable that changes which path of the estimator executes."""
    return {name: value for name, value in os.environ.items() if not name.startswith("OCUDU_SRS_ACCELERATION")}


# ---------------------------------------------------------------- the plan
def resolve(study_path=None, probe=False):
    """Everything the job is made of, resolved and hashed, before anything is launched."""
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.sensing.sources import srs

    study_path = Path(study_path or ROOT / STUDY)
    study = cs.check_study(read_json(study_path))
    replay = study["replay"]
    protocol = ws.load_json(ROOT / replay["records"] / ws.PROTOCOL_FILE)
    made = {}
    for cell, chosen in study["cells"].items():
        profile = cells.load(cell)
        config = read_json(ROOT / chosen["config"])
        if config["set_id"] != chosen["set"] or config["cell"] != cell or config["kind"] != "srs" \
                or config["sources"] != [cs.SOURCE]:
            raise JobError(f"{chosen['config']} is not the SRS set {chosen['set']} of the cell {cell}")
        entry = profile["sources"][cs.SOURCE]
        if config["trace"]["slots"] != [entry["slot"]]:
            raise JobError(f"the set {chosen['set']} is traced on the slots {config['trace']['slots']}, and the SRS "
                           f"occasion of {cell} lies in slot {entry['slot']}")
        if config["windows"]["periods"] != study["window"]["occasions"]:
            raise JobError(f"the set {chosen['set']} cuts windows of {config['windows']['periods']} occasions, and the "
                           f"study declares {study['window']['occasions']}")
        if srs.baseline_refusal(entry) is not None:
            raise JobError(f"the default SRS entry of {cell} is no input of the baseline: {srs.baseline_refusal(entry)}")
        directory = ROOT / replay["data_root"] / chosen["set"]
        traced = (directory / "manifest.json").is_file()
        made[cell] = {
            "cell": cell, "short": cs.CELL_SHORT[cell], "set": chosen["set"], "set_dir": shown(directory),
            "set_manifest_sha256": digest(directory / "manifest.json") if traced else None,
            "set_config_sha256": digest(ROOT / chosen["config"]), "profile_sha256": cells.profile_sha256(profile),
            "slot": entry["slot"], "periods": config["trace"]["periods"],
            "mask_sha256": cells.mask_sha256(entry), "band": cs.band_of(profile, entry),
            "cadence": cs.cadence_of(profile, entry, study["window"]["occasions"], study["interval"]["occasions"]),
            "evidence": cs.evidence_of(profile, entry),
            "entries": cs.registered(entry, profile["carrier"]["grid_size_rb"], len(profile["tdd"]["pattern"]),
                                     study["entries"])}
    plan = {"schema": JOB_SCHEMA, "index": cs.INDEX, "mode": "probe" if probe else "job", "source": cs.SOURCE,
            "study": {"path": shown(study_path), "sha256": digest(study_path)},
            "protocol": {"protocol": protocol["protocol"], "version": protocol["version"], "status": protocol["status"]},
            "backends": list(replay["backends"]), "executing_backend": replay["executing_backend"],
            "take": study["probe"]["entries"] if probe else None,
            "entries_per_run": study["probe"]["entries_per_run"] if probe else replay["entries_per_run"],
            "cells": made}
    plan["sha256"] = cs.sha256_of(plan)
    return plan, study, protocol


def default_job(plan):
    return ROOT / "results" / "runs" / f"i07-sources-{plan['sha256'][:16]}"


def binding_of(plan):
    """What a cost and an approval bind of a plan: the study and its sets by their configurations.

    It binds nothing that a host measured or holds: neither a time nor the state of a set on a
    disk. The quick job and the job of one study have one binding.
    """
    return cs.sha256_of({"index": plan["index"], "study_sha256": plan["study"]["sha256"],
                         "cells": {name: {key: item[key] for key in ("set", "set_config_sha256", "profile_sha256")}
                                   for name, item in plan["cells"].items()}})


def describe(plan, job, say=print):
    """What the job would run, as lines. Returns the number of sets that are not traced on this host."""
    say(f"source_stage: plan {plan['sha256'][:16]}, mode {plan['mode']}, source {plan['source']}, study "
        f"{plan['study']['path']} {plan['study']['sha256'][:16]}, protocol {plan['protocol']['protocol']} version "
        f"{plan['protocol']['version']} ({plan['protocol']['status']})")
    absent = 0
    for cell, item in plan["cells"].items():
        absent += item["set_manifest_sha256"] is None
        band, cadence, evidence = item["band"], item["cadence"], item["evidence"]
        say(f"  {cell}: set {item['set']} "
            + (f"{item['set_manifest_sha256'][:16]} at {item['set_dir']}" if item["set_manifest_sha256"] else
               f"is not traced on this host ({item['set_dir']})")
            + f"; {band['sounding_blocks']} of {band['grid_blocks']} blocks, {band['pilots_per_occasion']} pilots on comb "
              f"{band['comb_size']}, Zadoff-Chu length {band['zadoff_chu_length']}, {band['occupied_hz'] / 1e6:.2f} MHz, "
              f"delay bin {band['delay_bin_ns']:.1f} ns, unambiguous delay {band['unambiguous_delay_us']:.2f} us")
        say(f"    one occasion per {1e3 * cadence['occasion_period_s']:g} ms: {cadence['occasions_per_second']:g} per "
            f"second, path rate unambiguous within {cadence['unambiguous_path_rate_m_s']:.2f} m/s; a window of "
            f"{cadence['window']['occasions']} occasions spans {1e3 * cadence['window']['span_s']:g} ms, an interval of "
            f"{cadence['interval']['occasions']} spans {1e3 * cadence['interval']['span_s']:g} ms with a Doppler bin of "
            f"{cadence['interval']['doppler_bin_hz']:g} Hz")
        say(f"    per occasion the grid of the SRS symbol is {evidence['o1_grid']['bytes_per_occasion_stored']} bytes as "
            f"stored, the comb {evidence['o2_pilot_ls']['bytes_per_occasion']}, and the executed result "
            f"{evidence['o3_executed']['values']} wideband coefficients; mask {item['mask_sha256'][:16]}")
        say("    entries beside the default: " + "; ".join(
            f"{entry['name']} (" + ("executed by the pin" if entry["executed_by_the_pin"] else "not executed by the pin")
            + ", " + ("an input of the baseline" if entry["baseline_input"] else "refused as the input of the baseline")
            + ")" for entry in item["entries"]))
    say(f"  backends: {', '.join(plan['backends'])}, executing processor {plan['executing_backend']}; runs of "
        f"{plan['entries_per_run']} entries"
        + ("" if plan["take"] is None else f"; a quick job on {plan['take']['training']} training and "
                                           f"{plan['take']['validation']} validation entries of each set"))
    say(f"  job directory: {shown(job)}" + (" (exists)" if Path(job).exists() else " (new)"))
    return absent


# ---------------------------------------------------------------- the cost
def check_cost(plan, cost):
    """The cost record of the quick check, for this study. Raises JobError with the reason where it is not."""
    if not isinstance(cost, dict) or cost.get("schema") != COST_SCHEMA:
        raise JobError(f"the cost is no {COST_SCHEMA} record: it is cost.json of make check-i07")
    if (cost.get("job") or {}).get("binding_sha256") != binding_of(plan):
        raise JobError(f"the cost was written for the study {str((cost.get('job') or {}).get('binding_sha256'))[:16]}, and "
                       f"the tree holds {binding_of(plan)[:16]}: write the cost of this tree first, with make check-i07")
    return cost


def over_bound(cost):
    return cost["hours"] > APPROVAL_ABOVE["hours"] or cost["bytes"] > APPROVAL_ABOVE["bytes"]


def read_approval(root=ROOT):
    path = Path(root) / APPROVAL
    return read_json(path) if path.is_file() else None


def approval_of(plan, cost, approved_by, note=None):
    """The ws-source-job-approval/v1 record of one reviewed cost. It binds the study and nothing of a host."""
    check_cost(plan, cost)
    if not isinstance(approved_by, str) or not approved_by.strip() or not approved_by.isascii():
        raise JobError("an approval names who approved, in ASCII")
    return {"schema": APPROVAL_SCHEMA, "index": plan["index"], "approved_by": approved_by.strip(), "utc": utc_now(),
            "binding_sha256": binding_of(plan), "study": dict(plan["study"]),
            "cost": {"hours": cost["hours"], "bytes": cost["bytes"], "rule": cost["rule"], "measured_on": cost.get("host")},
            "note": note}


def check_start(plan, cost, root=ROOT, say=print):
    """May the job start? It names the cost of the quick check, and above the bound a recorded approval of it."""
    check_cost(plan, cost)
    say(f"source_stage: the quick check wrote about {60 * cost['hours']:.0f} min and {cost['bytes'] / 1e9:.1f} GB for this "
        f"job on {cost.get('host')} ({cost['rule']})")
    if not over_bound(cost):
        say(f"  below {APPROVAL_ABOVE['hours']:g} h and {APPROVAL_ABOVE['bytes'] / 1e9:g} GB: the job asks for no recorded "
            "approval")
        return None
    approval = read_approval(root)
    if approval is None or approval.get("schema") != APPROVAL_SCHEMA or approval.get("binding_sha256") != binding_of(plan):
        raise JobError(f"the cost of this job lies above {APPROVAL_ABOVE['hours']:g} h or {APPROVAL_ABOVE['bytes'] / 1e9:g} "
                       f"GB, and {APPROVAL} holds no approval of this study. Review the cost, then: python "
                       "scripts/source_stage.py approve --cost FILE --by NAME")
    say(f"  approved by {approval['approved_by']} at {approval['utc']} ({APPROVAL})")
    return approval


def line_fit(points):
    """Seconds of a run as a line in its occasions, by least squares: (seconds per run, seconds per occasion, how).

    With runs of one size the two cannot be separated: the whole time is then scaled by the
    occasions, which is an upper estimate, and the rule says so.
    """
    sizes = sorted({occasions for occasions, _ in points})
    if len(sizes) < 2:
        occasions, seconds = sum(point[0] for point in points), sum(point[1] for point in points)
        return 0.0, seconds / max(occasions, 1), "proportional_upper: the runs of the quick job are of one size"
    n = len(points)
    mean_x, mean_y = sum(point[0] for point in points) / n, sum(point[1] for point in points) / n
    slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / sum((x - mean_x) ** 2 for x, _ in points)
    slope = max(slope, 0.0)
    return max(mean_y - slope * mean_x, 0.0), slope, f"a line through {n} runs of {len(sizes)} sizes"


def cost_of(probe_plan, probe_job, plan, protocol, study):
    """What the job costs on this host, from the runs of a finished quick job: the source-stage-cost/v1 record.

    A run costs its start and its occasions (rule 23 of the testing page): the quick job holds
    runs of two sizes, and a line through them separates the two. The offline control and the
    archive grow with the occasions alone. The entries of the job are counted from the sets, of
    which no array is opened.
    """
    from ocudu_cuda_isac.episodes import channel_sources as evaluator

    cells, hours, total = {}, 0.0, 0
    for name, item in plan["cells"].items():
        replay = read_json(Path(probe_job) / name / RECORDS["replay"])
        points = [(part["occasions"], part["seconds"]["tool"]) for part in replay["parts"]]
        start, rate, how = line_fit(points)
        occasions = sum(part["occasions"] for part in replay["parts"])
        offline = sum(part["seconds"]["offline"] for part in replay["parts"]) / max(occasions, 1)
        per_occasion = sum(replay["bytes"].values()) / max(occasions, 1)
        if item["set_manifest_sha256"] is None:
            raise JobError(f"the set {item['set']} is not traced on this host: its entries cannot be counted")
        rows, _ = evaluator.table_of(ROOT / item["set_dir"], protocol)
        runs = sum(len(evaluator.chunks(rows, role, plan["entries_per_run"])) for role in ROLES)
        planned = 2 * sum(row["opportunities"] for row in rows)
        seconds = runs * start + planned * (rate + offline)
        cells[name] = {"entries": len(rows), "runs": runs, "occasions": planned, "hours": seconds / 3600.0,
                       "bytes": int(per_occasion * planned),
                       "measured": {"runs": [{"occasions": x, "seconds": y} for x, y in points],
                                    "seconds_per_run": start, "seconds_per_occasion": rate,
                                    "offline_seconds_per_occasion": offline, "bytes_per_occasion": per_occasion,
                                    "fit": how}}
        hours += seconds / 3600.0
        total += cells[name]["bytes"]
    return {"schema": COST_SCHEMA, "index": plan["index"], "host": platform.node(), "utc": utc_now(),
            "job": {"plan_sha256": plan["sha256"], "binding_sha256": binding_of(plan)},
            "measured_by": {"plan_sha256": probe_plan["sha256"], "job": shown(probe_job), "processes": 1},
            "hours": hours, "bytes": total, "cells": cells,
            "approval_above": dict(APPROVAL_ABOVE), "needs_approval": hours > APPROVAL_ABOVE["hours"] or total > APPROVAL_ABOVE["bytes"],
            "rule": "for each cell: the runs of the job times the start of a run, plus its occasions times the time of an "
                    "occasion in the tool and in the offline control, each measured by the quick job of this tree as one "
                    "process on this host; an estimate, and no expectation of a gate"}


# ---------------------------------------------------------------- the host
class Host:
    """Rule G5 of the guard: one run of the study launches on this host at a time."""

    def __init__(self, run_id, held, log):
        self.run_id, self.held, self.log, self.mine = run_id, held, log, False

    def __enter__(self):
        if self.held:
            return self
        command = [sys.executable, str(ROOT / "scripts/demo_guard.py"), "lock", "--hold", self.run_id, "--pid",
                   str(os.getpid())]
        status, last = launch(command, self.log, 600)
        if status != 0:
            raise JobError(f"the host is not free for a run of the study: {last} ({shown(self.log)}). Inside a gate that "
                           "holds the host, pass --host-held")
        self.mine = True
        return self

    def __exit__(self, *unused):
        if self.mine:
            launch([sys.executable, str(ROOT / "scripts/demo_guard.py"), "lock", "--release", "--pid", str(os.getpid())],
                   Path(str(self.log) + ".release"), 600)
        return False


# ---------------------------------------------------------------- one cell of a job
class Cell:
    """What the stages of one cell share."""

    def __init__(self, plan, study, protocol, name, job, say):
        from ocudu_cuda_isac.episodes import cell as cells

        self.plan, self.study, self.protocol, self.name = plan, study, protocol, name
        self.item, self.directory, self.say = plan["cells"][name], Path(job) / name, say
        self.short = self.item["short"]
        self.profile = cells.load(name)
        self.entry = self.profile["sources"][cs.SOURCE]
        self.backends = list(plan["backends"])

    def record(self, stage):
        return self.directory / RECORDS[stage]

    def tool(self):
        return find_tool(ROOT / self.study["replay"]["adapter_build"])


def stage_fixture(cell):
    from ocudu_cuda_isac.episodes import channel_sources as evaluator

    tool, build = cell.tool()
    where = cell.directory / "fixture"
    moved = set_aside(where)
    if moved:
        cell.say(f"  {cell.name} fixture: an interrupted attempt was set aside as {moved.name}")
    where.mkdir(parents=True)
    evaluator.write_json(where / "config.json", evaluator.fixture_config(cell.profile, cell.entry))
    command = [tool, "--fixture", "--config", where / "config.json", "--output-dir", where]
    if "cuda" in cell.backends:
        command.append("--cuda")
    status, last = launch(command, where / "tool.log", cell.study["replay"]["timeout_s"], tool_env())
    if status != 0:
        raise JobError(f"{cell.name}: srs_stage --fixture ended with status {status}: {last} ({shown(where / 'tool.log')})")
    try:
        fixture = evaluator.bind_fixture(where, cell.profile, cell.entry, cell.study["tolerance"]["sequence"],
                                         cell.backends)
    except evaluator.SourceStageError as error:
        raise JobError(f"{cell.name}: the fixture is refused: {error}") from None
    write_once(cell.record("fixture"), {"schema": FIXTURE_RECORD_SCHEMA, "cell": cell.name, "fixture": fixture,
                                        "tool": {"path": shown(tool), "sha256": digest(tool)}, "adapter": build,
                                        "utc": utc_now()})
    unity = fixture["unity"]
    cell.say(f"  {cell.name} fixture: {fixture['mask']['elements']} pilots, mask {fixture['mask']['sha256'][:16]}, the "
             f"sequence within {fixture['sequence']['largest_difference_to_the_source_module']:.2g} of the source module, "
             "unity passed on " + ", ".join(unity))


def reference_of(fixture):
    import numpy as np

    record = read_json(fixture["source_record"]["path"])
    return np.array([complex(*pair) for pair in record["reference"]["values"][0]]).astype("<c8")


def stage_replay(cell):
    from ocudu_cuda_isac.episodes import channel_sources as evaluator
    from ocudu_cuda_isac.episodes import grid_apply

    study, item, out = cell.study, cell.item, cell.directory
    settings, tolerance = study["replay"], study["tolerance"]
    started = time.monotonic()
    stage = read_json(cell.record("fixture"))
    fixture = stage["fixture"]
    tool, build = cell.tool()
    if digest(tool) != stage["tool"]["sha256"]:
        raise JobError(f"{cell.name}: srs_stage was rebuilt after the fixture of this job was written: the transmit grid "
                       "is that of another build. A changed tool runs in a job directory of its own")
    if item["set_manifest_sha256"] is None:
        raise JobError(f"the set {item['set']} is not traced on this host ({item['set_dir']})")
    rows, manifest = evaluator.table_of(ROOT / item["set_dir"], cell.protocol, cell.plan["take"])
    if not (out / ENTRIES_FILE).exists():
        write_once(out / ENTRIES_FILE, {"set_id": manifest["set_id"], "set_manifest_sha256": item["set_manifest_sha256"],
                                        "take": cell.plan["take"], "entries": rows})
    elif read_json(out / ENTRIES_FILE)["entries"] != rows:
        raise JobError(f"{cell.name}: the set gives other entries than an earlier start of this job wrote to "
                       f"{shown(out / ENTRIES_FILE)}")
    information, reference = fixture["information"], reference_of(fixture)
    by_episode = {row["episode_id"]: row for row in rows}
    scs_hz = 1000.0 * cell.profile["carrier"]["scs_khz"]
    parts = []
    for role in ROLES:
        for index, chunk in enumerate(evaluator.chunks(rows, role, cell.plan["entries_per_run"])):
            name = f"{role}-{index:03d}"
            where = out / "replay" / name
            if (where / "part.json").is_file():
                held = read_json(where / "part.json")
                if LAUNCHES <= 1 or held["tool_status"] == 0:
                    parts.append(held)
                    continue
                # A unit of the campaign that is started again: a part of which the launch dropped an estimate is no
                # record of the unit. What that launch left is kept apart, and the part is replayed again.
                moved = launch_aside(cell, name)
                cell.say(f"  {cell.name} {name}: the launch that an earlier start kept, "
                         f"{said_of(launch_counts(held, cell.backends))}, was set aside as {LAUNCHES_DIR}/{moved.name}, "
                         "and the part is replayed again")
            else:
                moved = set_aside(where)
                if moved:
                    cell.say(f"  {cell.name} {name}: an interrupted attempt was set aside as {moved.name}")
            run_id = f"i07-{cell.short}-{name}"
            launched = 0
            while True:
                (where / "out").mkdir(parents=True)
                try:
                    channel = evaluator.channel_plan(run_id, chunk, cell.profile, fixture)
                    grid_apply.write_plan(channel, where / evaluator.CHANNEL_PLAN)
                    evaluator.write_json(where / evaluator.STAGE_PLAN, evaluator.stage_plan(
                        run_id, grid_apply.file_ref(where / evaluator.CHANNEL_PLAN), cell.profile, fixture, cell.backends,
                        tolerance["sequence"]))
                except (evaluator.SourceStageError, grid_apply.GridApplyError) as error:
                    raise JobError(f"{cell.name} {name}: {error}") from None
                begun = time.monotonic()
                status, last = launch([tool, "--plan", where / evaluator.STAGE_PLAN, "--output-dir", where / "out"],
                                      where / "tool.log", settings["timeout_s"], tool_env())
                ran = time.monotonic() - begun
                launched += 1
                # Status 1 with a report is a run in which a backend dropped an estimate. In the job of this step it is
                # an outcome that the row states. In a unit of the campaign such a launch is set aside and made again.
                if status not in (0, 1) or not (where / "out" / evaluator.NATIVE_REPORT).is_file():
                    raise JobError(f"{cell.name} {name}: srs_stage ended with status {status}: {last} "
                                   f"({shown(where / 'tool.log')})")
                if status == 0 or LAUNCHES <= 1:
                    break
                counts = launch_counts(read_json(where / "out" / evaluator.NATIVE_REPORT), cell.backends)
                dead = [backend for backend in cell.backends if not counts[backend]["estimated"]]
                if launched >= LAUNCHES and not dead:
                    break    # the last launch estimated on every backend: its drops are an outcome that the part states
                moved = launch_aside(cell, name, snapshot=True)
                if launched >= LAUNCHES:
                    raise JobError(f"{cell.name} {name}: the backend {dead[0]} estimated no occasion in the last of "
                                   f"{LAUNCHES} launches of this part ({said_of(counts)}): its estimator was not made in "
                                   "that process, which is an error of the device and no outcome of an estimate. "
                                   "Nothing of the part is recorded, and every launch is kept with a snapshot of the "
                                   f"host: {shown(cell.directory / LAUNCHES_DIR)}")
                cell.say(f"  {cell.name} {name}: launch {launched} of at most {LAUNCHES} ended with {said_of(counts)}: it was "
                         f"set aside as {LAUNCHES_DIR}/{moved.name}, and the part is launched again")
            begun = time.monotonic()
            try:
                part = evaluator.Part(where)
                counted = evaluator.control(part, information, reference)
                made, pair = evaluator.evidence(part, information, scs_hz, tolerance["wideband"])
                truth = evaluator.fidelity(part, information, by_episode)
                available = evaluator.replayed(part, by_episode)
            except evaluator.SourceStageError as error:
                raise JobError(f"{cell.name} {name}: {error}") from None
            for entry in made.values():
                entry["resolution_s"] = sorted(entry["resolution_s"])
            evaluator.write_json(where / "evidence.json", {"backends": made, "between_backends": pair})
            planned = {(row["episode_id"], occasion) for row in chunk for occasion in range(row["opportunities"])}
            report = part.report
            record = {
                "schema": evaluator.PART_SCHEMA, "name": name, "role": role, "run_id": run_id,
                "episodes": [row["episode_id"] for row in chunk], "grid_gain": chunk[0]["grid_gain"],
                "occasions": part.count, "tool_status": status, "complete": report["complete"],
                "backends": {backend: {key: report["backends"][backend][key]
                                       for key in ("acceleration_mode", "estimated", "dropped", "first_call_us", "call_us")}
                             for backend in cell.backends},
                "fill_us": report["fill_us"], "acceleration_available": report["acceleration_available"],
                "reference_difference": report["reference"]["largest_difference_to_the_generator_of_the_pin"],
                "x_differs": report["transmit_grid"]["pilots_that_differ_from_the_generator_of_the_pin"],
                "mask_sha256": report["mask"]["sha256"], "o2": report["o2"], "control": counted, "fidelity": truth,
                "not_replayed": sorted([episode, occasion] for episode, occasion in planned - available),
                "plans": {"channel": report["channel_plan_sha256"], "stage": report["plan_sha256"]},
                "files": {key: {"sha256": report["files"][key]["sha256"], "bytes": report["files"][key]["bytes"]}
                          for key in evaluator.OUTPUTS},
                "seconds": {"tool": ran, "offline": time.monotonic() - begun}}
            if LAUNCHES > 1:
                record["launches"] = {"allowed": LAUNCHES, "made": launched,
                                      "set_aside": launches_aside(cell, name, evaluator.NATIVE_REPORT)}
            part.close()
            write_once(where / "part.json", record)
            parts.append(record)
            cell.say(f"  {cell.name} {name}: {len(chunk)} entries, {record['occasions']} occasions, "
                     + ", ".join(f"{backend} {record['backends'][backend]['estimated']} estimated and "
                                 f"{record['backends'][backend]['dropped']} dropped" for backend in cell.backends)
                     + f"; O1 differs on {counted['o1']['differ']} of {counted['o1']['elements']} elements and O2 on "
                       f"{counted['o2']['differ']} of {counted['o2']['elements']}; {ran:.0f} s in the tool and "
                       f"{record['seconds']['offline']:.0f} s offline")
    close_replay(cell, rows, parts, fixture, tool, build, started)


def close_replay(cell, rows, parts, fixture, tool, build, started):
    """The record that ends the stage replay: every part with its counts, and the cell as one replay."""
    from ocudu_cuda_isac.episodes import channel_sources as evaluator

    out, tolerance = cell.directory, cell.study["tolerance"]
    kept = [(read_json(out / "replay" / part["name"] / "evidence.json")) for part in parts]
    for found in kept:
        for entry in found["backends"].values():
            entry["resolution_s"] = set(entry["resolution_s"])
    merged = evaluator.merge_evidence([(found["backends"], found["between_backends"]) for found in kept], cell.backends,
                                      tolerance["wideband"])
    missing = {tuple(key) for part in parts for key in part["not_replayed"]}
    occasions = {}
    for role in ROLES:
        planned = [(row["episode_id"], index) for row in rows if row["group"] == role for index in range(row["opportunities"])]
        # Both members of a pair are one key here: an occasion counts where both were estimated by every backend.
        occasions[role] = {"of": 2 * len(planned), "replayed": 2 * sum(key not in missing for key in planned)}
    control = {stage: {key: sum(part["control"][stage][key] for part in parts) for key in parts[0]["control"][stage]}
               for stage in ("o1", "o2")}
    control["occasions"] = sum(part["control"]["occasions"] for part in parts)
    backends = {}
    for name in cell.backends:
        calls = [part["backends"][name]["call_us"] for part in parts if part["backends"][name]["call_us"]["count"]]
        count = sum(call["count"] for call in calls)
        backends[name] = {
            "acceleration_mode": cs.ACCELERATION_MODES[name],
            "estimated": sum(part["backends"][name]["estimated"] for part in parts),
            "dropped": sum(part["backends"][name]["dropped"] for part in parts),
            "call_us": {"count": count, "runs": len(calls),
                        "mean": sum(call["mean"] * call["count"] for call in calls) / count if count else None,
                        "p50_of_runs": sorted(call["p50"] for call in calls)[len(calls) // 2] if calls else None,
                        "largest_p99_of_runs": max((call["p99"] for call in calls), default=None),
                        "max": max((call["max"] for call in calls), default=None),
                        "boundary": "the call of srs_estimator::estimate on a grid in host memory, staged: one process, "
                                    "no schedule and no second client. The first call of a run is no sample. It is "
                                    "recorded and grades nothing, and it is no latency of a deployment"},
            "first_call_us": [part["backends"][name]["first_call_us"] for part in parts][:8]}
    record = {
        "schema": REPLAY_SCHEMA, "index": cs.INDEX, "cell": cell.name, "set": cell.item["set"],
        "set_manifest_sha256": cell.item["set_manifest_sha256"], "mode": cell.plan["mode"],
        "protocol": cell.plan["protocol"], "groups": list(ROLES),
        "entries": {role: sum(row["group"] == role for row in rows) for role in ROLES},
        "conditions": {role: sorted({row["condition"]["index"] for row in rows if row["group"] == role}) for role in ROLES},
        "occasions": occasions, "parts": parts, "control": control, "evidence": merged,
        "fidelity": evaluator.merge_fidelity([part["fidelity"] for part in parts]),
        "backends": backends, "not_replayed": sorted(list(key) for key in missing),
        "acceleration_available": all(part["acceleration_available"] for part in parts),
        "fixture_sha256": digest(cell.record("fixture")), "mask_sha256": fixture["mask"]["sha256"],
        "tool": {"path": shown(tool), "sha256": digest(tool)}, "adapter": build,
        "bytes": {key: sum(part["files"][key]["bytes"] for part in parts) for key in evaluator.OUTPUTS},
        "seconds": {"tool": sum(part["seconds"]["tool"] for part in parts),
                    "offline": sum(part["seconds"]["offline"] for part in parts),
                    "this_start": time.monotonic() - started, "processes": 1},
        "host": platform.node(), "utc": utc_now()}
    if any("launches" in part for part in parts):
        record["launches"] = {"allowed": LAUNCHES,
                              "set_aside": [dict(entry, part=part["name"]) for part in parts
                                            for entry in (part.get("launches") or {}).get("set_aside") or []]}
    write_once(cell.record("replay"), record)
    return record


def stage_row(cell):
    from ocudu_cuda_isac.episodes import research_set as research
    from ocudu_cuda_isac.sensing import windows

    item, study = cell.item, cell.study
    fixture = read_json(cell.record("fixture"))["fixture"]
    replay = read_json(cell.record("replay"))
    rows = read_json(cell.directory / ENTRIES_FILE)["entries"]
    taken = {row["episode_id"]: row for row in rows}
    manifest = research.load_manifest(ROOT / item["set_dir"])
    listed = [row for row in manifest["episodes"] if row["episode_id"] in taken]
    cache = {}

    def opportunities_of(row):
        if row["episode_id"] not in cache:
            cache[row["episode_id"]] = read_json(Path(taken[row["episode_id"]]["directory"]) / "manifest.json")["opportunities"]
        return cache[row["episode_id"]]

    missing = {tuple(key) for key in replay["not_replayed"]}
    available = {(row["episode_id"], index) for row in rows for index in range(row["opportunities"])} - missing
    try:
        cut, _ = windows.cut(manifest, listed, opportunities_of, available)
    except windows.WindowError as error:
        raise JobError(f"{cell.name}: the windows cannot be cut: {error}") from None
    span = study["interval"]["occasions"]

    def counted(units):
        made = {role: {"complete": 0, "incomplete": 0, "target_absent": 0, "target_present": 0} for role in ROLES}
        for role, complete, present in units:
            made[role]["complete" if complete else "incomplete"] += 1
            if complete:
                made[role]["target_present" if present else "target_absent"] += 1
        return made

    width, stride = study["window"]["occasions"], manifest["config"]["windows"]["stride_periods"]
    planned_windows = {role: 2 * sum(len(range(0, row["periods"] + 1 - width, stride)) for row in rows if row["group"] == role)
                       for role in ROLES}
    window_counts = counted([(window["group"], True, window["target_present"]) for window in cut])
    for role in ROLES:
        window_counts[role]["incomplete"] = planned_windows[role] - window_counts[role]["complete"]
    intervals = []
    for row in rows:
        for start in range(0, row["opportunities"] - span + 1, span):
            complete = all((row["episode_id"], index) in available for index in range(start, start + span))
            intervals += [(row["group"], complete, present) for present in (False, True)]
    executing = cell.plan["executing_backend"]
    done = replay["backends"][executing]
    total = sum(replay["occasions"][role]["of"] for role in ROLES)
    beside = {name: {"estimated": replay["backends"][name]["estimated"], "dropped": replay["backends"][name]["dropped"]}
              for name in cell.backends if name != executing}
    segment = cell.entry["segments"][0]
    row = {
        "schema": cs.ROW_SCHEMA, "index": cs.INDEX, "source": cs.SOURCE, "cell": cell.name, "set": item["set"],
        "entry": "default", "link_direction": cell.entry["link_direction"], "observed_at": cell.entry["observed_at"],
        "mask": {"sha256": fixture["mask"]["sha256"], "elements": fixture["mask"]["elements"],
                 "symbols": list(segment["symbols"]), "first_subcarrier": segment["first_subcarrier"],
                 "step": segment["step"], "written_by": fixture["mask"]["written_by"],
                 "agree": {"pin": replay["mask_sha256"], "source_module": fixture["mask"]["sha256"],
                           "cell_profile": item["mask_sha256"]}},
        "band": item["band"], "cadence": item["cadence"],
        "processor": {"name": cell.entry["processor"], "backend": executing,
                      "acceleration_mode": cs.ACCELERATION_MODES[executing],
                      "how_named": "the estimator that the factory of the pin creates with this acceleration mode. With "
                                   "the mode enabled it is the forced device path, which hands no estimate to the host: "
                                   "an estimate that the device did not produce is returned empty and counted as dropped",
                      "estimated": done["estimated"], "dropped": done["dropped"], "occasions": total,
                      "beside": beside, "tool": replay["tool"]},
        "evidence": item["evidence"],
        "eligible": cs.eligible_of(replay["occasions"], window_counts, counted(intervals)),
        "entries": item["entries"],
        "controls": {"o1_offline": replay["control"]["o1"], "o2_offline": replay["control"]["o2"],
                     "occasions": replay["control"]["occasions"], "executed": replay["evidence"],
                     "o2_against_the_stored_channel": replay["fidelity"],
                     "sequence_against_the_source_module": fixture["sequence"],
                     "unity": {name: {"passed": found["passed"],
                                      "time_alignment_s": found["estimate"].get("time_alignment_s"),
                                      "resolution_s": found["estimate"].get("resolution_s"),
                                      "largest_coefficient_difference": found["largest_coefficient_difference"]}
                               for name, found in fixture["unity"].items()},
                     "staged_call_us": {name: replay["backends"][name]["call_us"] for name in cell.backends}},
        "inputs": {"set_manifest_sha256": item["set_manifest_sha256"], "profile_sha256": item["profile_sha256"],
                   "protocol": cell.plan["protocol"], "mode": cell.plan["mode"], "entries": replay["entries"],
                   "conditions": replay["conditions"], "fixture_sha256": replay["fixture_sha256"],
                   "replay_sha256": digest(cell.record("replay")), "x_sha256": fixture["x"]["sha256"],
                   "source_record_sha256": fixture["source_record"]["sha256"], "adapter": replay["adapter"]},
        "label": cs.LABEL}
    try:
        cs.check_row(row)
    except cs.SourceMatrixError as error:
        raise JobError(f"{cell.name}: the row is refused: {error}") from None
    write_once(cell.record("row"), row)
    cell.say(f"  {cell.name} row: " + ", ".join(
        f"{replay['occasions'][role]['replayed']} of {replay['occasions'][role]['of']} occasions of {role}"
        for role in ROLES) + f"; windows: {cs.finest_target(row, 'window')}; intervals: "
        f"{cs.finest_target(row, 'interval')}")


RUNNERS = {"fixture": stage_fixture, "replay": stage_replay, "row": stage_row}


def write_matrix(plan, job):
    """source_matrix.json of a job whose cells all have their row. It is written once."""
    job = Path(job)
    if (job / MATRIX_FILE).is_file():
        return read_json(job / MATRIX_FILE)
    matrix = {"schema": cs.MATRIX_SCHEMA, "index": cs.INDEX, "selector": cs.SELECTOR, "study": dict(plan["study"]),
              "job": {"plan_sha256": plan["sha256"], "mode": plan["mode"]}, "protocol": plan["protocol"],
              "rows": [read_json(job / name / RECORDS["row"]) for name in plan["cells"]], "label": cs.LABEL}
    cs.check_matrix(matrix)
    write_once(job / MATRIX_FILE, matrix)
    return matrix


def run(plan, study, protocol, job, host_held=False, only_cells=None, only_stages=None, cost=None, say=print):
    """Run or resume a job. Returns 0 when every stage of every cell has its record and the matrix is written."""
    job = Path(job)
    stages = [stage for stage in STAGES if only_stages is None or stage in only_stages]
    names = [name for name in plan["cells"] if only_cells is None or name in only_cells]
    if plan["mode"] == "job" and any(not (job / name / RECORDS[stage]).is_file() for name in names for stage in stages):
        if cost is None:
            raise JobError("the job starts with the cost that the quick check of this tree wrote: run --cost FILE, with "
                           "cost.json of make check-i07")
        check_start(plan, cost, say=say)
    job.mkdir(parents=True, exist_ok=True)
    if (job / "job.json").is_file():
        known = read_json(job / "job.json")
        if known.get("plan", {}).get("sha256") != plan["sha256"]:
            raise JobError(f"{shown(job)} holds the job of the plan {str(known.get('plan', {}).get('sha256'))[:16]}, and "
                           f"this plan is {plan['sha256'][:16]}: a changed study runs in a directory of its own")
    else:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=False).stdout.strip() or None
        write_once(job / "job.json", {"schema": JOB_SCHEMA, "plan": plan, "created_utc": utc_now(),
                                      "host": platform.node(), "commit": commit, "python": platform.python_version(),
                                      "cost": cost})
    with Host(job.name, host_held, job / f"lock-{utc_now().replace(':', '')}.log"):
        for name in names:
            cell = Cell(plan, study, protocol, name, job, say)
            for stage in stages:
                if cell.record(stage).is_file():
                    say(f"source_stage: {name} {stage}: done ({shown(cell.record(stage))})")
                    continue
                earlier = [before for before in STAGES[:STAGES.index(stage)] if not cell.record(before).is_file()]
                if earlier:
                    raise JobError(f"{name}: the stage {stage} needs the record of the stage {earlier[0]} first")
                say(f"source_stage: {name} {stage}: started {utc_now()}")
                begun = time.monotonic()
                RUNNERS[stage](cell)
                say(f"source_stage: {name} {stage}: finished in {time.monotonic() - begun:.0f} s")
    if all(all(found.values()) for found in state(plan, job).values()):
        write_matrix(plan, job)
    return 0 if complete(plan, job) else 1


def state(plan, job):
    """What a job directory holds: {cell: {stage: the file of its record or None}}."""
    job = Path(job)
    return {name: {stage: (shown(job / name / RECORDS[stage]) if (job / name / RECORDS[stage]).is_file() else None)
                   for stage in STAGES} for name in plan["cells"]}


def complete(plan, job):
    return all(all(found.values()) for found in state(plan, job).values()) and (Path(job) / MATRIX_FILE).is_file()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("plan", "approve", "run", "status"))
    parser.add_argument("--study", type=Path, help=f"the declared study (default: {STUDY})")
    parser.add_argument("--job", type=Path, help="the job directory (default: results/runs/i07-sources-<plan hash>)")
    parser.add_argument("--probe", action="store_true", help="the smallest instance: a few entries, in runs of two sizes")
    parser.add_argument("--cell", action="append", choices=tuple(cs.CELL_SHORT), help="only this cell (repeatable)")
    parser.add_argument("--stage", action="append", choices=STAGES, help="only this stage (repeatable)")
    parser.add_argument("--host-held", action="store_true", help="the caller holds the host by rule G5 already")
    parser.add_argument("--cost", type=Path, help="run, approve: cost.json of make check-i07, written on this host")
    parser.add_argument("--by", help="approve: who approves")
    parser.add_argument("--note", help="approve: a note to keep with the approval")
    args = parser.parse_args(argv)
    try:
        plan, study, protocol = resolve(args.study, args.probe)
        job = args.job or default_job(plan)
        if args.command == "plan":
            absent = describe(plan, job)
            print(f"source_stage: the plan resolves; {absent} set(s) are not traced on this host; nothing was launched "
                  "or written")
            return 0
        if args.command == "approve":
            if args.probe or args.cost is None or not args.by:
                raise JobError("approve takes the cost of the job and who approves it: --cost FILE --by NAME, without "
                               "--probe")
            approval = approval_of(plan, read_json(args.cost), args.by, args.note)
            path = ROOT / APPROVAL
            path.write_text(json.dumps(approval, indent=2, sort_keys=True) + "\n", encoding="ascii")
            print(f"approved by {approval['approved_by']} at {approval['utc']}: study {approval['binding_sha256'][:16]}, "
                  f"about {approval['cost']['hours']:.2f} h and {approval['cost']['bytes'] / 1e9:.1f} GB")
            print(f"recorded in {shown(path)}: commit it with the step, then run the job")
            return 0
        if args.command == "status":
            describe(plan, job)
            for name, found in state(plan, job).items():
                print(f"  {name}: " + ", ".join(f"{stage} {'done' if found[stage] else 'open'}" for stage in STAGES))
            print("source_stage: the job is " + ("complete" if complete(plan, job) else "not complete"))
            return 0 if complete(plan, job) else 1
        cost = read_json(args.cost) if args.cost else None
        status = run(plan, study, protocol, job, args.host_held, args.cell, args.stage, cost)
        print(f"source_stage: the job in {shown(job)} is " + ("complete" if status == 0 else "not complete: stages remain"))
        return status
    except (JobError, cs.SourceMatrixError, ws.WorkshopError, ValueError, OSError) as error:
        print(f"source_stage: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
