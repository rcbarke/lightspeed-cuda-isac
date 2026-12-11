#!/usr/bin/env python3
"""The job of the stage matrix: replay, fit, export and score at both cells (implementation index I-06).

The long job of the step runs outside its gate, through this tool, and the gate reads what it
left. The job has four stages per cell, and each ends with one record:

  replay   the training and the validation entries of the PUSCH set of the cell through the
           staged harness with the patched receiver, both estimates on rings; the two other
           stages formed offline on the same pilot support; every arm through the accepted
           streams of both chains; the sample sets of every arm                     replay.json
  fit      the cuSense-like CNN on each arm with the three seeds, by scripts/train_cusense.py,
           and the linear head of the delay-Doppler branch on each stage, by
           scripts/train_presence.py: one budget, each threshold frozen on the validation
           negatives of its own arm                                                 fits.json
  export   the deployed entry of the seed of record by the route of Sprint 3.6: ONNX, a
           TensorRT engine built on this GPU, the native core against the reference on the
           validation archives, and the latency of the sensor alone       runtime_parity.json
  score    every artifact on the validation windows of every stage of its support: the whole
           matrix of trained stage by tested stage         domain_matrix.json, model_registry.json

    python scripts/stage_matrix.py plan                      what the job would run; launches nothing
    python scripts/stage_matrix.py approve --cost FILE --by NAME
                                                             record the approval of a reviewed cost
    python scripts/stage_matrix.py run                       run or resume the job
    python scripts/stage_matrix.py status                    what a job directory holds

The cost of the job is reviewed before it is spent (rule 8 of docs/dev/TESTING.md, added with
implementation index I-06.5): `run` launches no stage of the job without the recorded approval
of the study that the tree holds, experiments/infocom_ws/matrix/approval.json, and a changed
study is approved again. The cost that is approved is cost.json of `make check-i06`, written on
this host from what the quick job measured. A quick job, --probe, is what measures the cost and
asks for none, and a job whose every stage has its record launches nothing and asks for none.

A stage whose record exists is not run again, and nothing is overwritten: a directory that an
interrupted stage left is renamed, with the suffix .interrupted-N, and stays. The job directory
is results/runs/i06-matrix-<the first 16 digits of the plan hash> unless --job names another:
a changed study is another plan and another directory. The tool holds the host by rule G5 of
the guard while it launches; --host-held says that the caller holds it already.

The tool reads training and validation entries (rule 1) and launches the accepted tools as they
are. It needs NumPy and PyTorch, the adapter build against the patched receiver and, for the
stage export, the build of the sensing core with its TensorRT backend.
"""

import argparse
from datetime import datetime, timezone
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402

STUDY = "experiments/infocom_ws/matrix/matrix.json"
APPROVAL = "experiments/infocom_ws/matrix/approval.json"
APPROVAL_SCHEMA = "ws-stage-job-approval/v1"
COST_SCHEMA = "domain-matrix-cost/v2"
JOB_SCHEMA = "ws-stage-job/v1"
REPLAY_SCHEMA = "domain-replay/v1"
FITS_SCHEMA = "domain-fits/v1"
PARITY_SCHEMA = "ws-runtime-parity/v1"
STAGES = ("replay", "fit", "export", "score")
RECORDS = {"replay": "replay.json", "fit": "fits.json", "export": "runtime_parity.json", "score": "domain_matrix.json"}
REGISTRY_FILE = "model_registry.json"
ROLES = ws.OPEN_GROUPS
TOOLS = ("pilot_ls", "obs_tail")
CORE_TOOLS = ("sense_host", "sense_feed")
TRAIN_TIMEOUT_S = 12 * 3600
SENSOR_TIMEOUT_S = 3600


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


def run_logged(command, log, timeout, env=None):
    """One command with its output in a log. Returns (status, its last line)."""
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
    return status, (text[-1] if len(text) > 1 else "")


def python_env():
    return dict(os.environ, PYTHONPATH=str(ROOT / "src"))


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- the plan
def resolve(study_path=None, probe=False):
    """Everything the job is made of, resolved and hashed, before anything is launched.

    Returns the plan: the study, the mode, and for each cell its profile, its set with the state
    of the set on this host, the specification of every arm and the settings of every fit that
    do not depend on what a replay finds.
    """
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import domain_matrix as evaluator

    study_path = Path(study_path or ROOT / STUDY)
    study = dm.check_study(read_json(study_path))
    replay = study["replay"]
    protocol = ws.load_json(ROOT / replay["records"] / ws.PROTOCOL_FILE)
    made = {}
    for cell, chosen in study["cells"].items():
        profile = cells.load(cell)
        derived = cells.derived(profile)
        config = read_json(ROOT / chosen["config"])
        if config["set_id"] != chosen["set"] or config["cell"] != cell or config["kind"] != "pusch":
            raise JobError(f"{chosen['config']} is not the PUSCH set {chosen['set']} of the cell {cell}")
        slots = list(config["trace"]["slots"])
        specs = evaluator.specs_of(cell, profile, derived, slots, study["chains"]["delay_doppler"])
        directory = ROOT / replay["data_root"] / chosen["set"]
        traced = (directory / "manifest.json").is_file()
        made[cell] = {
            "cell": cell, "short": dm.CELL_SHORT[cell], "set": chosen["set"], "set_dir": shown(directory),
            "set_manifest_sha256": digest(directory / "manifest.json") if traced else None,
            "set_config_sha256": digest(ROOT / chosen["config"]), "profile_sha256": cells.profile_sha256(profile),
            "slots": slots, "periods": config["trace"]["periods"], "slot_us": derived["slot_us"],
            "exports": dm.stage_exports(derived),
            "specs": specs,
            "spec_sha256": {"cusense_like": {arm: evaluator.cusense.spec_sha256(spec)
                                             for arm, spec in specs["cusense_like"].items()},
                            "delay_doppler": {arm: evaluator.features.spec_sha256(spec)
                                              for arm, spec in specs["delay_doppler"].items()}}}
    seeds = [study["seed_of_record"]] if probe else list(study["seeds"])
    budget = json.loads(json.dumps(study["budget"]))
    if probe:
        budget["cusense_like"]["optimizer"]["epochs"] = study["probe"]["epochs"]
        for chain in budget:
            budget[chain]["min_per_class"] = study["probe"]["min_per_class"]
    plan = {"schema": JOB_SCHEMA, "index": dm.INDEX, "mode": "probe" if probe else "matrix",
            "study": {"path": shown(study_path), "sha256": digest(study_path)},
            "protocol": {"protocol": protocol["protocol"], "version": protocol["version"], "status": protocol["status"]},
            "seeds": seeds, "seed_of_record": study["seed_of_record"], "budget": budget,
            "budget_sha256": {chain: dm.sha256_of({"chain": chain, "budget": budget[chain],
                                                   "seeds": seeds if dm.CHAINS[chain]["seeded"] else None})
                              for chain in dm.CHAINS},
            "take": study["probe"]["entries"] if probe else None,
            "entries_per_run": study["probe"]["entries_per_run"] if probe else replay["entries_per_run"],
            "cells": made}
    plan["sha256"] = dm.sha256_of(plan)
    return plan, study, protocol


def default_job(plan):
    return ROOT / "results" / "runs" / f"i06-matrix-{plan['sha256'][:16]}"


# ---------------------------------------------------------------- the approval of a cost
def binding_of(plan):
    """What an approval binds of a plan: the study, its budget and its sets by their configurations.

    It binds nothing that a host measured or holds: neither a time nor the state of a set on a
    disk. A time that is measured again changes no approval, and a changed study is another one.
    """
    return dm.sha256_of({
        "index": plan["index"], "mode": plan["mode"], "study_sha256": plan["study"]["sha256"], "seeds": plan["seeds"],
        "budget_sha256": plan["budget_sha256"], "entries_per_run": plan["entries_per_run"],
        "cells": {name: {key: item[key] for key in ("set", "set_config_sha256", "profile_sha256", "slots", "periods")}
                  for name, item in plan["cells"].items()}})


def approval_of(plan, cost, approved_by, note=None):
    """The ws-stage-job-approval/v1 record of one reviewed cost. It binds the study and nothing of a host."""
    if plan["mode"] != "matrix":
        raise JobError("a quick job measures the cost and is not approved: the approval is of the job itself")
    if not isinstance(cost, dict) or cost.get("schema") != COST_SCHEMA:
        raise JobError(f"an approval names a {COST_SCHEMA} record: cost.json of make check-i06")
    if (cost.get("job") or {}).get("binding_sha256") != binding_of(plan):
        raise JobError(f"the cost was written for the study {str((cost.get('job') or {}).get('binding_sha256'))[:16]}, and "
                       f"the tree holds {binding_of(plan)[:16]}: write the cost of this tree first, with make check-i06")
    if not isinstance(approved_by, str) or not approved_by.strip() or not approved_by.isascii():
        raise JobError("an approval names who approved, in ASCII")
    return {"schema": APPROVAL_SCHEMA, "index": plan["index"], "approved_by": approved_by.strip(), "utc": utc_now(),
            "binding_sha256": binding_of(plan), "study": dict(plan["study"]),
            "cost": {"hours": cost["hours"], "bytes": cost["bytes"], "rule": cost["rule"], "measured_on": cost.get("host"),
                     "cells": {name: {"hours": item["hours"], "bytes": item["bytes"]} for name, item in cost["cells"].items()}},
            "note": note}


def read_approval(root=ROOT):
    """The recorded approval, or None where the tree holds none."""
    path = Path(root) / APPROVAL
    if not path.is_file():
        return None
    return read_json(path)


def check_approval(plan, root=ROOT):
    """Does the recorded approval bind this plan? Raises JobError with the reason where it does not."""
    approval = read_approval(root)
    if approval is None:
        raise JobError(f"the cost of this job is not approved: {APPROVAL} does not exist. Review cost.json of make "
                       "check-i06, then: python scripts/stage_matrix.py approve --cost FILE --by NAME")
    if not isinstance(approval, dict) or approval.get("schema") != APPROVAL_SCHEMA:
        raise JobError(f"{APPROVAL} is no {APPROVAL_SCHEMA} record")
    if approval.get("binding_sha256") != binding_of(plan):
        raise JobError(f"the approval binds the study {str(approval.get('binding_sha256'))[:16]} and the tree holds "
                       f"{binding_of(plan)[:16]}: the study, a set configuration or a cell profile changed since. A "
                       "changed job is reviewed and approved again")
    return approval


def describe(plan, job, say=print):
    """What the job would run, as lines. Returns the number of sets that are not traced on this host."""
    say(f"stage_matrix: plan {plan['sha256'][:16]}, mode {plan['mode']}, study {plan['study']['path']} "
        f"{plan['study']['sha256'][:16]}, protocol {plan['protocol']['protocol']} version {plan['protocol']['version']} "
        f"({plan['protocol']['status']})")
    absent = 0
    for cell, item in plan["cells"].items():
        absent += item["set_manifest_sha256"] is None
        exports = item["exports"]
        say(f"  {cell}: set {item['set']} "
            + (f"{item['set_manifest_sha256'][:16]} at {item['set_dir']}" if item["set_manifest_sha256"] else
               f"is not traced on this host ({item['set_dir']})")
            + f", slots {item['slots']} of {item['periods']} periods; per opportunity the grid at ingress is "
              f"{exports['o1_grid']['bytes_per_opportunity']} bytes, the comb of the observer "
              f"{exports['o2_pilot_ls']['bytes_per_opportunity']} and the receiver's estimate "
              f"{exports['o3_executed']['bytes_per_opportunity']}: {exports['grid_over_comb']:g} to 1 at ingress")
        for chain in dm.CHAINS:
            say(f"    {chain}: " + ", ".join(f"{arm} {value[:12]}" for arm, value in item["spec_sha256"][chain].items()))
    fits = len(plan["seeds"]) * 5 + 4
    say(f"  per cell: {fits} fits ({len(plan['seeds'])} seed(s) on five arms of the cuSense-like chain, one linear head "
        f"on each of four stages), one engine, {len(plan['seeds']) * 17 + 16} scorings; at most "
        f"{plan['entries_per_run']} entries per replay run"
        + ("" if plan["take"] is None else f"; a quick check on {plan['take']['training']} training and "
                                           f"{plan['take']['validation']} validation entries"))
    say(f"  job directory: {shown(job)}" + (" (exists)" if Path(job).exists() else " (new)"))
    return absent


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
        status, last = run_logged(command, self.log, 600)
        if status != 0:
            raise JobError(f"the host is not free for a run of the study: {last} ({shown(self.log)}). Inside a gate that "
                           "holds the host, pass --host-held")
        self.mine = True
        return self

    def __exit__(self, *unused):
        if self.mine:
            run_logged([sys.executable, str(ROOT / "scripts/demo_guard.py"), "lock", "--release", "--pid",
                        str(os.getpid())], Path(str(self.log) + ".release"), 600)
        return False


# ---------------------------------------------------------------- one cell of a job
class Cell:
    """What the stages of one cell share."""

    def __init__(self, plan, study, protocol, name, job, references, say):
        self.plan, self.study, self.protocol, self.name = plan, study, protocol, name
        self.item, self.directory, self.say = plan["cells"][name], Path(job) / name, say
        self.references = references or {}
        self.short = self.item["short"]

    def record(self, stage):
        return self.directory / RECORDS[stage]

    def spec_path(self, chain, arm):
        return self.directory / "specs" / f"{chain}-{arm}.json"

    def samples(self, chain, arm, role):
        return self.directory / "samples" / chain / arm / f"{role}.jsonl"


def find_bindings(cell, table):
    """The transmit grid of every grant that the entries of a set schedule, from an accepted reference entry.

    The entries of a research set record no transmit grid. An accepted reference pair of the
    cell does, in the grant store that its gate verified, and it is taken here when its grant
    records are those of the set.
    """
    from ocudu_cuda_isac.episodes import grant as grants
    from ocudu_cuda_isac.episodes import presence_head

    needed = {}
    for row in table["episodes"]:
        for name, value in row["grants"].items():
            if needed.setdefault(name, value) != value:
                raise JobError(f"the entries of the set bind two records to the grant {name}")
    named = cell.references.get(cell.name)
    candidates = [Path(named)] if named else []
    if not named:
        for pattern in cell.study["replay"]["reference_entries"][cell.name]:
            candidates += [Path(found) for found in glob.glob(str(ROOT / pattern))]
        candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    said = []
    for candidate in candidates:
        try:
            bound = presence_head.bindings_of(candidate)
            if any(bound.get(name, {}).get("record_sha256") != value for name, value in needed.items()):
                said.append(f"{shown(candidate)} binds other grant records")
                continue
            for name in needed:
                store = grants.open_store(bound[name]["store"])
                if store.manifest["files"].get("x.npy", {}).get("sha256") != bound[name]["x_sha256"]:
                    raise JobError(f"the store of the grant {name} holds another transmit grid than the entry binds")
            return {name: bound[name] for name in needed}, candidate
        except (presence_head.PresenceHeadError, grants.GrantError, JobError, OSError, KeyError) as error:
            said.append(f"{shown(candidate)}: {error}")
    raise JobError(f"no accepted reference entry binds the transmit grids of the grants {sorted(needed)} of the cell "
                   f"{cell.name}. Name one with --reference-entry {cell.name}=DIR, the directory "
                   "episode_pair/reference_pair/store of an accepted run. Looked at: " + ("; ".join(said) or "nothing"))


def spread_of(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    rank = lambda share: values[min(len(values) - 1, max(0, int(-(-share * len(values) // 1)) - 1))]  # noqa: E731
    return {"count": len(values), "mean": sum(values) / len(values), "p50": rank(0.5), "p99": rank(0.99),
            "max": values[-1]}


def tap_times(output):
    """What the tap cost in one run, in microseconds: the pilot stage, and the capture of the receiver's estimate."""
    made = {"o2_pilot_ls": None, "o3_executed": None}
    try:
        lines = output.base.published[1:]
        made["o2_pilot_ls"] = {name: spread_of([line[name] for line in lines])
                               for name in ("service_us", "estimate_us", "publish_us")}
    except (AttributeError, KeyError, TypeError):
        pass
    try:
        lines = output.published[1:]
        made["o3_executed"] = {"tap_to_publish_us": spread_of([(line["t_publish_ns"] - line["t_tap_ns"]) / 1e3
                                                              for line in lines]),
                               "expect_to_done_us": spread_of([(line["t_done_ns"] - line["t_expect_ns"]) / 1e3
                                                              for line in lines])}
    except (AttributeError, KeyError, TypeError):
        pass
    return made


def merge_spreads(parts):
    """Several spreads of one quantity as one statement: counts added, means weighted, the largest tail kept."""
    parts = [part for part in parts if part and part.get("count")]
    if not parts:
        return None
    count = sum(part["count"] for part in parts)
    return {"count": count, "mean": sum(part["mean"] * part["count"] for part in parts) / count,
            "p50_median_of_runs": sorted(part["p50"] for part in parts)[len(parts) // 2],
            "p99_largest_of_runs": max(part["p99"] for part in parts), "max": max(part["max"] for part in parts)}


def stage_replay(cell):
    from ocudu_cuda_isac.episodes import cusense_frontend, presence_head
    from ocudu_cuda_isac.episodes import domain_matrix as evaluator
    from ocudu_cuda_isac.episodes import replay_pusch as rp
    import native_adapter

    study, item, out = cell.study, cell.item, cell.directory
    settings = study["replay"]
    started = time.monotonic()
    receipt = native_adapter.verified_receipt(ROOT / settings["adapter_build"])
    missing = [name for name in TOOLS if name not in receipt["executables"]]
    if missing:
        raise JobError(f"the adapter build holds no {missing[0]}. Rebuild it: make adapter-build-o3")
    tools = {name: Path(receipt["executables"][name]["path"]) for name in TOOLS}
    driver = load_script("i06_cusense_frontend_driver", ROOT / "tests/integration/cusense_frontend.py")
    plain = driver._tail_command

    def widened(*arguments):
        # A record of the cell ota_100mhz is larger than the default of the consumer.
        return plain(*arguments) + ["--record-bytes", str(settings["record_bytes"])]
    driver._tail_command = widened

    if item["set_manifest_sha256"] is None:
        raise JobError(f"the set {item['set']} is not traced on this host ({item['set_dir']})")
    table, manifest = evaluator.table_of(ROOT / item["set_dir"], cell.protocol, cell.plan["take"])
    bindings, reference = find_bindings(cell, table)
    open_replay(cell, table, manifest["position_grid"])
    backends, tolerance = list(rp.BACKENDS), study["tolerance"]["o1_o2"]
    parts = []
    for role in ROLES:
        for index, rows in enumerate(presence_head.chunks(table, role, cell.plan["entries_per_run"])):
            name = f"{role}-{index:02d}"
            where, parts_dir = out / "records" / name, out / "parts" / name
            if (where / "capture.json").is_file():
                parts.append(read_json(where / "capture.json"))
                continue
            for stale in (where, parts_dir):
                moved = set_aside(stale)
                if moved:
                    cell.say(f"  {cell.name} {name}: an interrupted attempt was set aside as {moved.name}")
            capture = driver.Capture(role, name, rows, where)
            begun = time.monotonic()
            capture.channel, capture.run.plan = cusense_frontend.write_plans(
                f"i06-{cell.short}-{name}", rows, bindings, where, settings["rings"], settings["estimate"],
                epoch=settings["observer"]["epoch"], source=settings["observer"]["source"])
            capture.keys = presence_head.keys_of(capture.channel)
            names = {stream: where / f"consumer-{stream}" for stream in ("o2", "o3")}
            run = capture.run
            run.status, run.report, capture.statuses = driver.run_capture(
                tools, where / cusense_frontend.PLAN, run.native, where, names, settings["rings"]["o3"]["wait"],
                capture.opportunities() + 64, settings["keep_grids"])
            driver.verify_capture(capture)
            if not driver.clean(capture, backends):
                raise JobError(f"{cell.name} {name}: the replay did not finish clean: {run.said()} ({shown(where)})")
            good, planned = driver.decoded([capture])
            problem = driver.open_archives(capture, names)
            if problem:
                raise JobError(f"{cell.name} {problem}")
            replayed = time.monotonic() - begun
            context = evaluator.Replay(capture.channel, run.plan)
            try:
                part = evaluator.capture_windows(context, capture.archives, item["specs"], table, role, capture.keys,
                                                 tolerance, parts_dir)
            finally:
                context.close()
            paths, fallbacks = evaluator.executed_paths(run.output.records)
            part.update(name=name, episodes=[row["episode_id"] for row in rows], opportunities=capture.opportunities(),
                        decodes={"decoded": good, "planned": planned}, paths=paths, fallbacks=fallbacks,
                        service_us=evaluator.service_times(run.output.records), tap_us=tap_times(run.output),
                        seconds={"replay": replayed, "windows": time.monotonic() - begun - replayed},
                        plan_sha256=digest(where / cusense_frontend.PLAN))
            write_once(where / "capture.json", part)
            parts.append(part)
            cell.say(f"  {cell.name} {name}: {len(rows)} entries, {good} of {planned} decodes, "
                     f"{len(part['windows'])} windows, {replayed:.0f} s of replay and {part['seconds']['windows']:.0f} s "
                     "of windows")
    return close_replay(cell, table, parts, {
        "reference_entry": shown(reference), "grants": {name: value["x_sha256"] for name, value in bindings.items()},
        "adapter": {"build": settings["adapter_build"], "sources_sha256": receipt.get("sources_sha256")}}, started)


def open_replay(cell, table, grid):
    """Write what every stage of a cell reads: the split, the position grid and the specification of every arm."""
    out = cell.directory
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (("split.json", table), ("grid.json", grid)):
        if not (out / name).exists():
            write_once(out / name, value)
    for chain, specs in cell.item["specs"].items():
        for arm, spec in specs.items():
            if not cell.spec_path(chain, arm).exists():
                write_once(cell.spec_path(chain, arm), spec)


def close_replay(cell, table, parts, facts, started):
    """The sample sets of every arm from the parts of the captures, and the record that ends the stage."""
    from ocudu_cuda_isac.episodes import domain_matrix as evaluator
    from ocudu_cuda_isac.sensing import cusense, presence

    study, item, out = cell.study, cell.item, cell.directory
    tolerance = study["tolerance"]["o1_o2"]
    # The samples of every arm, over the captures of each role.
    moved = set_aside(out / "samples")
    if moved:
        cell.say(f"  {cell.name}: interrupted sample sets were set aside as {moved.name}")
    samples, windows = {}, {}
    for part in parts:
        for identifier, known in part["windows"].items():
            windows[identifier] = dict(known, role=part["role"])
    names = evaluator.arm_names()
    for chain in dm.CHAINS:
        samples[chain] = {}
        for arm, _, _ in names[chain]:
            samples[chain][arm] = {}
            for role in ROLES:
                directories = [out / "parts" / part["name"] for part in parts if part["role"] == role]
                rows, means, counts = evaluator.merge_parts(directories, chain, arm)
                path = cell.samples(chain, arm, role)
                if chain == "cusense_like":
                    cusense.write_samples(path, rows, means, counts)
                    files = cusense.sample_files(path)
                else:
                    presence.write_samples(path, rows)
                    files = (path,)
                samples[chain][arm][role] = {
                    "file": str(path.relative_to(out)), "files": {name.name: digest(name) for name in files},
                    "windows": len(rows), "target_present": sum(row["label"] for row in rows),
                    "target_absent": sum(1 - row["label"] for row in rows)}
                del rows, means, counts
    write_once(out / "windows.json", {"schema": evaluator.WINDOWS_SCHEMA, "set": table["set_id"], "windows": windows})
    seconds = {name: sum(part["seconds"][name] for part in parts) for name in ("replay", "windows")}
    record = {
        "schema": REPLAY_SCHEMA, "index": dm.INDEX, "cell": cell.name, "mode": cell.plan["mode"],
        "plan_sha256": cell.plan["sha256"],
        "set": {"set_id": table["set_id"], "manifest_sha256": item["set_manifest_sha256"],
                "assignment_sha256": table["assignment_sha256"], "entries": table["counts"]},
        "reference_entry": facts["reference_entry"], "grants": facts["grants"],
        "inputs": {role: evaluator.inputs_of(table, item["set_manifest_sha256"], role) for role in ROLES},
        "captures": [{key: part[key] for key in ("name", "role", "episodes", "opportunities", "decodes", "records",
                                                 "same_windows", "plan_sha256", "seconds")} for part in parts],
        "decodes": {"decoded": sum(part["decodes"]["decoded"] for part in parts),
                    "planned": sum(part["decodes"]["planned"] for part in parts)},
        "paths": parts[0]["paths"], "fallbacks": sorted({reason for part in parts for reason in part["fallbacks"]}),
        "control": {"what": "the least squares of the grid at ingress, formed offline, against the record of the "
                            "observer, on the pilot support of every opportunity", "tolerance": tolerance,
                    "found": merge_comparisons([part["control"] for part in parts])},
        "windows": {role: {"expected": len(evaluator.expected_windows(table, role)),
                           "complete": sum(known["role"] == role for known in windows.values())} for role in ROLES},
        "same_windows": all(part["same_windows"] for part in parts),
        "accounts": {part["name"]: part["accounts"] for part in parts},
        "producer_steps": parts[0]["producer_steps"], "samples": samples,
        "exports": dict(item["exports"], measured_payload_bytes=parts[0]["payload_bytes"]),
        "service_us": evaluator.merge_times([part["service_us"] for part in parts]),
        "tap_us": {stage: None if not parts[0]["tap_us"][stage] else
                   {name: merge_spreads([part["tap_us"][stage][name] for part in parts if part["tap_us"][stage]])
                    for name in parts[0]["tap_us"][stage]} for stage in ("o2_pilot_ls", "o3_executed")},
        "adapter": facts["adapter"],
        "seconds": dict(seconds, stage=time.monotonic() - started), "host": platform.node(), "utc": utc_now(),
        "graded": False}
    write_once(cell.record("replay"), record)
    shutil.rmtree(out / "parts")  # the parts are in the sample sets now, which were hashed above
    return record


def merge_comparisons(found):
    made = {"opportunities": 0, "elements": 0, "valid_in_both": 0, "validity_differs": 0, "bit_identical": 0,
            "beyond_tolerance": 0, "largest_absolute": 0.0, "largest_relative": 0.0}
    for item in found:
        for name in ("opportunities", "elements", "valid_in_both", "validity_differs", "bit_identical", "beyond_tolerance"):
            made[name] += item[name]
        for name in ("largest_absolute", "largest_relative"):
            made[name] = max(made[name], item[name])
    return made


def operating_point(cell, replay):
    """The false-alarm target that the validation negatives of the cell resolve by rule 2."""
    negatives = replay["samples"]["cusense_like"]["o2"]["validation"]["target_absent"]
    point = dm.target_of(negatives)
    return {"group": dm.THRESHOLD_GROUP, "target": float(point["resolved_target"]), "negatives": negatives,
            "needed": point["needed"], "expected_alerts": point["expected_alerts"],
            "ranked_at_target": point["ranked_at_target"],
            "min_negatives": point["needed"] if point["meets"] else point["expected_alerts"]}


def stage_fit(cell):
    from ocudu_cuda_isac.episodes import domain_matrix as evaluator

    out, plan = cell.directory, cell.plan
    replay = read_json(cell.record("replay"))
    point = operating_point(cell, replay)
    threshold = {"target_false_alarm": point["target"], "min_negatives": point["min_negatives"]}
    names = evaluator.arm_names()
    jobs = []
    for arm, stage, support in names["cusense_like"]:
        for seed in plan["seeds"]:
            jobs.append(("cusense_like", arm, stage, support, seed, f"seed-{seed}", dict(
                plan["budget"]["cusense_like"], schema="cusense-train-config/v1",
                model_id=f"ws-{cell.short}-cnn-{arm}-s{seed}", seed=seed, threshold=threshold)))
    for arm, stage, support in names["delay_doppler"]:
        jobs.append(("delay_doppler", arm, stage, support, None, "head", dict(
            plan["budget"]["delay_doppler"], schema="presence-train-config/v1", head_id=f"ws-{cell.short}-dd-{arm}",
            threshold=threshold)))
    fits = []
    for chain, arm, stage, support, seed, label, settings in jobs:
        where = out / "fits" / chain / arm
        directory, log, config = where / label, where / f"{label}.log", where / f"{label}.settings.json"
        begun = time.monotonic()
        if not (directory / "freeze.json").is_file():
            for stale in (directory, config):
                moved = set_aside(stale)
                if moved and stale is directory:
                    cell.say(f"  {cell.name} {chain} {arm} {label}: an interrupted fit was set aside as {moved.name}")
            write_once(config, settings)
            tool = "train_cusense.py" if chain == "cusense_like" else "train_presence.py"
            command = [sys.executable, ROOT / "scripts" / tool, "--training", cell.samples(chain, arm, "training"),
                       "--validation", cell.samples(chain, arm, "validation"), "--spec", cell.spec_path(chain, arm)]
            if chain == "cusense_like":
                command += ["--grid", out / "grid.json"]
            command += ["--config", config, "--output-dir", directory]
            status, last = run_logged(command, log, TRAIN_TIMEOUT_S, python_env())
            if status != 0 or not (directory / "freeze.json").is_file():
                raise JobError(f"{cell.name}: scripts/{tool} on the arm {arm} ended with status {status}: {last} "
                               f"({shown(log)})")
            cell.say(f"  {cell.name} {chain} {arm} {label}: fitted in {time.monotonic() - begun:.0f} s")
        freeze = read_json(directory / "freeze.json")
        fits.append({
            "id": settings.get("model_id") or settings["head_id"], "cell": cell.name, "chain": chain, "arm": arm,
            "trained_on": stage, "support": support, "seed": seed, "directory": str(directory.relative_to(out)),
            "artifact_sha256": freeze["artifact"]["sha256"], "threshold": freeze["threshold"],
            "settings_sha256": freeze["settings_sha256"], "budget_sha256": plan["budget_sha256"][chain],
            "spec_sha256": freeze["input"]["spec_sha256"],
            "samples": {role: freeze["manifests"][role]["samples_sha256"] for role in ROLES},
            "fit": freeze["fit"], "reload": freeze["reload"], "frozen_utc": freeze["frozen_utc"],
            "seconds": time.monotonic() - begun})
    record = {"schema": FITS_SCHEMA, "index": dm.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"], "operating_point": point, "seeds": plan["seeds"],
              "budget": plan["budget"], "budget_sha256": plan["budget_sha256"], "fits": fits, "utc": utc_now(),
              "graded": False}
    write_once(cell.record("fit"), record)
    return record


def stage_export(cell):
    from ocudu_cuda_isac.episodes import sense_core as core_evaluator
    from ocudu_cuda_isac.sensing import cusense, obs, runtime
    import native_core

    out, plan, settings = cell.directory, cell.plan, cell.study["export"]
    replay, fits = read_json(cell.record("replay")), read_json(cell.record("fit"))
    chosen = [fit for fit in fits["fits"] if fit["support"] == dm.DEPLOYED_SUPPORT and fit["seed"] == plan["seed_of_record"]]
    if len(chosen) != 1:
        raise JobError(f"{cell.name}: the fits hold no deployed entry of the seed of record {plan['seed_of_record']}")
    fit = chosen[0]
    artifact_dir = out / fit["directory"] / "artifact"
    artifact = cusense.open_artifact(artifact_dir, fit["artifact_sha256"])
    receipt = native_core.verified_receipt(ROOT / settings["core_build"])
    missing = [name for name in CORE_TOOLS if name not in receipt["executables"]]
    if missing or not receipt.get("tensorrt"):
        raise JobError("the build of the sensing core holds no TensorRT backend or no " + (missing or ["sense_engine"])[0]
                       + ". Build it: python scripts/native_core.py build --tensorrt on")
    tools = {name: Path(receipt["executables"][name]["path"]) for name in CORE_TOOLS}
    moved = set_aside(out / "export")
    if moved:
        cell.say(f"  {cell.name}: an interrupted export was set aside as {moved.name}")
    where = out / "export"
    (where / "engine").mkdir(parents=True)
    begun = time.monotonic()
    status, last = run_logged([sys.executable, ROOT / "scripts/native_core.py", "engine", "--artifact", artifact_dir,
                               "--output-dir", where / "engine", "--build-dir", ROOT / settings["core_build"],
                               "--precision", settings["precision"]], where / "engine.log", SENSOR_TIMEOUT_S, python_env())
    engine_dir = where / "engine" / "engine"
    if status != 0 or not (engine_dir / "engine.json").is_file():
        raise JobError(f"{cell.name}: the engine was not built, status {status}: {last} ({shown(where / 'engine.log')})")
    engine = read_json(engine_dir / "engine.json")
    onnx = sorted((where / "engine" / "onnx").glob("*.onnx"))
    cell.say(f"  {cell.name}: engine {engine['sha256'][:16]} built in {time.monotonic() - begun:.0f} s")
    sensor = [tools["sense_host"], "--artifact", artifact_dir, "--device", "cuda", "--engine", "tensorrt",
              "--engine-dir", engine_dir, "--expect-sha256", artifact.sha256]
    tolerance = runtime.tolerance(runtime.load(receipt["build_dir"]))
    captures, problems_total = {}, 0
    for item in [capture for capture in replay["captures"] if capture["role"] == "validation"]:
        name = item["name"]
        archive = out / "records" / name / "consumer-o3"
        records = item["records"]["o3"]
        for side in ("native", "reference"):
            (where / "parity" / f"{name}-{side}").mkdir(parents=True)
        status, last = run_logged(sensor + ["--archive", archive, "--output-dir", where / "parity" / f"{name}-native",
                                            "--evidence", "audit", "--lines", 2 * records + 1024, "--windows",
                                            records + 64], where / "parity" / f"{name}-native.log", SENSOR_TIMEOUT_S)
        if status != 0:
            raise JobError(f"{cell.name}: sense_host on the archive of {name} ended with status {status}: {last} "
                           f"({shown(where / 'parity' / (name + '-native.log'))})")
        native = cusense.open_output(where / "parity" / f"{name}-native")
        cusense.replay(archive, artifact_dir, where / "parity" / f"{name}-reference", "cpu")
        reference = cusense.open_output(where / "parity" / f"{name}-reference")
        problems, facts = core_evaluator.parity(native, reference, artifact, tolerance["fp32"])
        captures[name] = dict(facts, problems=problems)
        problems_total += len(problems)
    # The sensor alone on the device, at the pace of the slots of the cell: recorded, never graded.
    latency = {"problem": None}
    try:
        name = sorted(captures)[0]
        archive = out / "records" / name / "consumer-o3"
        offered = len(obs.open_archive(archive).records) * settings["live"]["repeat"]
        (where / "live").mkdir()
        socket, ready = where / "live" / "obs.sock", where / "live" / "ready.json"
        (where / "live" / "native").mkdir()
        command = sensor + ["--socket", socket, "--output-dir", where / "live" / "native", "--evidence", "timed",
                            "--wait", settings["live"]["wait"], "--ready-file", ready, "--budget-us",
                            ",".join(str(value) for value in settings["live"]["budget_us"]), "--capacity", offered + 64,
                            "--lines", 2 * offered + 1024, "--windows", offered + 64]
        feed = [tools["sense_feed"], "--archive", archive, "--socket", socket, "--slots", settings["live"]["ring_slots"],
                "--slot-us", int(cell.item["slot_us"]), "--repeat", settings["live"]["repeat"], "--pace", "slots"]
        with open(where / "live" / "native.log", "wb") as stream:
            process = subprocess.Popen([str(word) for word in command], stdout=stream, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + settings["live"]["ready_timeout_ms"] / 1000.0
            while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            if not ready.exists():
                process.kill()
                process.wait()
                raise JobError("the sensor was not warm in time (export/live/native.log)")
            fed, said = run_logged(feed, where / "live" / "feed.log", SENSOR_TIMEOUT_S)
            try:
                status = process.wait(timeout=SENSOR_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                process.kill()
                status = 124
        if status != 0 or fed != 0:
            raise JobError(f"sense_host ended with status {status} and sense_feed with {fed}: {said}")
        live = cusense.open_output(where / "live" / "native")
        latency.update(core_evaluator.latency(live, None, "ready_is_last_sample"), archive=name, offered=offered,
                       windows=len(live.scored), counts=live.report["counts"], feed=said)
    except (JobError, cusense.CuSenseError, obs.ObsError, core_evaluator.SenseCoreError, OSError, KeyError,
            ValueError) as error:
        latency["problem"] = f"{type(error).__name__}: {error}"
        cell.say(f"  {cell.name}: the latency of the sensor was not recorded: {latency['problem']}")
    record = {
        "schema": PARITY_SCHEMA, "index": dm.INDEX, "cell": cell.name, "mode": plan["mode"], "plan_sha256": plan["sha256"],
        "artifact": {"id": fit["id"], "sha256": artifact.sha256, "directory": fit["directory"], "seed": fit["seed"],
                     "spec_id": artifact.spec["spec_id"], "entry": artifact.spec["input"]["entry"]},
        "engine": dict(engine, directory=str(engine_dir.relative_to(out)),
                       onnx_sha256=(engine.get("onnx") or {}).get("sha256") or (digest(onnx[0]) if onnx else None)),
        "core": {"build": settings["core_build"], "sources_sha256": receipt.get("sources_sha256")},
        "tolerance": tolerance, "group": "validation", "captures": captures, "problems": problems_total,
        "latency": latency, "service_us": replay["service_us"], "tap_us": replay["tap_us"], "utc": utc_now(),
        "graded": False,
        "note": "parity is read on validation archives, and the latency is that of the sensor alone beside no "
                "receiver: both are recorded for I-15 and neither is graded"}
    write_once(cell.record("export"), record)
    return record


def stage_score(cell):
    from ocudu_cuda_isac.episodes import domain_matrix as evaluator
    from ocudu_cuda_isac.episodes import native_estimate as ne
    from ocudu_cuda_isac.sensing import cusense, presence

    out, plan, study = cell.directory, cell.plan, cell.study
    replay, fits, parity = (read_json(cell.record(stage)) for stage in ("replay", "fit", "export"))
    table, windows = read_json(out / "split.json"), read_json(out / "windows.json")["windows"]
    point = fits["operating_point"]
    target, device = point["target"], study["export"]["score_device"]
    periods = sum(row["periods"] for row in table["episodes"] if row["group"] == "validation")
    expected = {"present": periods, "absent": periods}
    names = evaluator.arm_names()
    moved = set_aside(out / "scores")
    if moved:
        cell.say(f"  {cell.name}: interrupted scores were set aside as {moved.name}")
    inputs = {role: replay["inputs"][role]["sha256"] for role in ROLES}
    produced = sorted(replay["paths"].get(ne.BACKEND, {}))
    producer = {"backend": ne.BACKEND, "path": "+".join(produced), "steps": replay["producer_steps"].get("o3", [])}
    runs = [capture["name"] for capture in replay["captures"]]
    rows, lines, registry, begun = [], {}, [], time.monotonic()

    def row_of(chain, trained, tested, support, seeds, deployed=False):
        short = dm.CHAINS[chain]["short"]
        fields = [("normalizer", trained), ("weights", trained), ("threshold", tested)]
        if chain == "cusense_like":
            fields.insert(0, ("template", trained))
        return {"schema": dm.ROW_SCHEMA,
                "id": f"{cell.short}-{short}-{dm.arm_name(trained, support)}-on-{dm.arm_name(tested, support)}",
                "role": dm.role_of(trained, tested, support, chain), "cell": cell.name, "set": table["set_id"],
                "group": "validation", "chain": chain, "support": support, "trained_on": trained, "tested_on": tested,
                "training_domain": dm.TRAINING_DOMAINS.get(trained), "inputs": inputs,
                "budget": {"sha256": plan["budget_sha256"][chain]},
                "operating_point": {key: point[key] for key in ("group", "target", "negatives", "needed",
                                                                "ranked_at_target")},
                "producer": producer if dm.EXECUTED_STAGE in (trained, tested) else None,
                "predictor": dm.predictor_record(trained, tested, fields, deployed), "seeds": seeds,
                "summary": dm.summary_of(seeds), "cells": dm.cell_ids(cell.name, chain, trained, tested, support),
                "runs": runs}

    for chain in dm.CHAINS:
        by_arm = {arm: (stage, support) for arm, stage, support in names[chain]}
        held = {}
        for arm in by_arm:
            path = cell.samples(chain, arm, "validation")
            held[arm] = cusense.read_samples(path) if chain == "cusense_like" else presence.read_samples(path)
            found = held[arm].rows if chain == "cusense_like" else held[arm]
            lines[(chain, arm)] = evaluator.window_lines(found, windows, table["set_id"])
        cells_of = {}
        for fit in [fit for fit in fits["fits"] if fit["chain"] == chain]:
            trained_arm, trained = fit["arm"], fit["trained_on"]
            directory = out / fit["directory"] / "artifact"
            if chain == "cusense_like":
                model = cusense.Model(cusense.open_artifact(directory, fit["artifact_sha256"]), device)
            else:
                head = presence.open_artifact(directory, fit["artifact_sha256"])
            tested_arms = [arm for arm, (_, support) in by_arm.items() if support == fit["support"]]
            kept = {}
            for arm in tested_arms:
                if chain == "cusense_like":
                    logits, errors = evaluator.score_cnn(model, held[arm])
                else:
                    logits, errors = evaluator.score_dd(head, held[arm]), None
                frozen = fit["threshold"]["logit"] if arm == trained_arm else None
                entry = evaluator.seed_entry(fit["seed"], fit["artifact_sha256"], frozen, logits, errors,
                                             lines[(chain, arm)], target, expected)
                cells_of.setdefault((trained_arm, arm), []).append(entry)
                kept[arm] = {"windows": [line["window"] for line in lines[(chain, arm)]], "logits": logits,
                             "errors_m": errors, "threshold": entry["threshold"]["logit"]}
            label = "head" if fit["seed"] is None else f"seed-{fit['seed']}"
            write_once(out / "scores" / chain / trained_arm / f"{label}.json",
                       {"schema": evaluator.SCORES_SCHEMA, "cell": cell.name, "chain": chain, "trained_on": trained,
                        "support": fit["support"], "seed": fit["seed"], "artifact_sha256": fit["artifact_sha256"],
                        "group": "validation", "tested": kept})
            item = {key: fit[key] for key in ("id", "cell", "chain", "trained_on", "support", "seed", "artifact_sha256",
                                              "threshold", "budget_sha256", "samples", "settings_sha256", "directory",
                                              "spec_sha256", "frozen_utc")}
            if fit["artifact_sha256"] == parity["artifact"]["sha256"]:
                engine = parity["engine"]
                item["engine"] = {key: engine.get(key) for key in ("sha256", "onnx_sha256", "library", "device",
                                                                   "precision", "artifact_sha256", "bytes", "directory")}
            registry.append(item)
        for (trained_arm, arm), seeds in sorted(cells_of.items()):
            support = by_arm[trained_arm][1]
            rows.append(row_of(chain, by_arm[trained_arm][0], by_arm[arm][0], support, seeds,
                               deployed=support == dm.DEPLOYED_SUPPORT))
        del held
    records = {replay["inputs"][role]["sha256"]: replay["inputs"][role] for role in ROLES}
    wanted = evaluator.expected_windows(table, "validation")
    by_id = {row["id"]: row for row in rows}
    arm_of = {row["id"]: (row["chain"], dm.arm_name(row["tested_on"], row["support"])) for row in rows}
    pairs = [{"family": family, "row": first, "control": second, "varies": key,
              "cells": by_id[first]["cells"], "coverage": dm.coverage(lines[arm_of[first]], lines[arm_of[second]], wanted)}
             for family, first, second, key in dm.pairs_of(rows, records)]
    matrix = {
        "schema": dm.MATRIX_SCHEMA, "index": dm.INDEX, "selector": dm.SELECTOR, "cell": cell.name, "mode": plan["mode"],
        "plan_sha256": plan["sha256"], "set": replay["set"], "group": "validation", "graded": False,
        "operating_point": point, "inputs": records, "exports": replay["exports"], "control": replay["control"],
        "service_us": replay["service_us"], "tap_us": replay["tap_us"], "rows": rows, "pairs": pairs,
        "seconds": {"score": time.monotonic() - begun, "replay": replay["seconds"]["stage"]},
        "note": "every count is that of the validation windows on which the thresholds of this matrix were frozen: "
                "the matrix describes the build and is no result. The held-out entries are read under the frozen "
                "protocol"}
    matrix["counts"] = dm.check_matrix(matrix)
    listing = {"schema": dm.REGISTRY_SCHEMA, "index": dm.INDEX, "cell": cell.name, "mode": plan["mode"],
               "plan_sha256": plan["sha256"], "seed_of_record": plan["seed_of_record"], "artifacts": registry}
    listing["counts"] = dm.check_registry(listing)
    write_once(out / REGISTRY_FILE, listing)
    write_once(cell.record("score"), matrix)
    return matrix


RUNNERS = {"replay": stage_replay, "fit": stage_fit, "export": stage_export, "score": stage_score}


def run(plan, study, protocol, job, host_held=False, references=None, only_cells=None, only_stages=None, say=print):
    """Run or resume a job. Returns 0 when every stage of every cell asked for has its record.

    A stage of the job itself is launched under the recorded approval of its cost (rule 8 of the
    testing page). The approval is read before anything is written: a start that it does not
    cover leaves no directory behind. A quick job measures the cost and asks for none, and a
    job whose every stage asked for has its record launches nothing and asks for none.
    """
    job = Path(job)
    stages = [stage for stage in STAGES if only_stages is None or stage in only_stages]
    names = [name for name in plan["cells"] if only_cells is None or name in only_cells]
    if plan["mode"] == "matrix" and any(not (job / name / RECORDS[stage]).is_file() for name in names for stage in stages):
        approval = check_approval(plan)
        say(f"stage_matrix: the cost of this job was approved by {approval['approved_by']} at {approval['utc']}: about "
            f"{approval['cost']['hours']:.1f} h ({APPROVAL})")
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
                                      "host": platform.node(), "commit": commit, "python": platform.python_version()})
    with Host(job.name, host_held, job / f"lock-{utc_now().replace(':', '')}.log"):
        for name in plan["cells"]:
            if only_cells is not None and name not in only_cells:
                continue
            cell = Cell(plan, study, protocol, name, job, references, say)
            for stage in stages:
                if cell.record(stage).is_file():
                    say(f"stage_matrix: {name} {stage}: done ({shown(cell.record(stage))})")
                    continue
                earlier = [before for before in STAGES[:STAGES.index(stage)] if not cell.record(before).is_file()]
                if earlier:
                    raise JobError(f"{name}: the stage {stage} needs the record of the stage {earlier[0]} first")
                say(f"stage_matrix: {name} {stage}: started {utc_now()}")
                begun = time.monotonic()
                RUNNERS[stage](cell)
                say(f"stage_matrix: {name} {stage}: finished in {time.monotonic() - begun:.0f} s")
    return 0 if complete(plan, job) else 1


def state(plan, job):
    """What a job directory holds: {cell: {stage: the file of its record or None}}."""
    job = Path(job)
    return {name: {stage: (shown(job / name / RECORDS[stage]) if (job / name / RECORDS[stage]).is_file() else None)
                   for stage in STAGES} for name in plan["cells"]}


def complete(plan, job):
    return all(all(found.values()) for found in state(plan, job).values()) \
        and all((Path(job) / name / REGISTRY_FILE).is_file() for name in plan["cells"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("plan", "approve", "run", "status"))
    parser.add_argument("--study", type=Path, help=f"the declared study (default: {STUDY})")
    parser.add_argument("--job", type=Path, help="the job directory (default: results/runs/i06-matrix-<plan hash>)")
    parser.add_argument("--probe", action="store_true", help="the smallest instance: a few entries, a few epochs, one seed")
    parser.add_argument("--cell", action="append", choices=tuple(dm.CELL_SHORT), help="only this cell (repeatable)")
    parser.add_argument("--stage", action="append", choices=STAGES, help="only this stage (repeatable)")
    parser.add_argument("--reference-entry", action="append", default=[], metavar="CELL=DIR",
                        help="the accepted reference entry that binds the transmit grids of a cell")
    parser.add_argument("--host-held", action="store_true", help="the caller holds the host by rule G5 already")
    parser.add_argument("--cost", type=Path, help="approve: cost.json of make check-i06, written on this host")
    parser.add_argument("--by", help="approve: who approves")
    parser.add_argument("--note", help="approve: a note to keep with the approval")
    args = parser.parse_args(argv)
    try:
        references = dict(item.split("=", 1) for item in args.reference_entry)
        plan, study, protocol = resolve(args.study, args.probe)
        job = args.job or default_job(plan)
        if args.command == "plan":
            absent = describe(plan, job)
            approval = read_approval()
            bound = approval is not None and approval.get("binding_sha256") == binding_of(plan)
            print("  approval: " + ("a quick job asks for none" if args.probe else
                                    f"by {approval['approved_by']} at {approval['utc']}" if bound else
                                    f"none that binds this study ({APPROVAL}): run needs one unless every stage has its "
                                    "record"))
            print(f"stage_matrix: the plan resolves; {absent} set(s) are not traced on this host; nothing was launched "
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
                  f"about {approval['cost']['hours']:.1f} h and {approval['cost']['bytes'] / 1e9:.1f} GB")
            print(f"recorded in {shown(path)}: commit it with the step, then run the job")
            return 0
        if args.command == "status":
            describe(plan, job)
            for name, found in state(plan, job).items():
                print(f"  {name}: " + ", ".join(f"{stage} {'done' if found[stage] else 'open'}" for stage in STAGES))
            print("stage_matrix: the job is " + ("complete" if complete(plan, job) else "not complete"))
            return 0 if complete(plan, job) else 1
        status = run(plan, study, protocol, job, args.host_held, references, args.cell, args.stage)
        print(f"stage_matrix: the job in {shown(job)} is " + ("complete" if status == 0 else "not complete: stages remain"))
        return status
    except (JobError, dm.DomainError, ws.WorkshopError, ValueError, OSError) as error:
        print(f"stage_matrix: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
