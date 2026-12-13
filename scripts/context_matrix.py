#!/usr/bin/env python3
"""The job of the receiver's context: grants, replay, fit, export and score at both cells (implementation index I-14).

The long job of the step runs outside its gate, through this tool, and the gate reads what it
left. The job has six stages per cell, and each ends with one record:

  grants    the grant of every block range in every slot of the frame, each with the transmit
            grid that the fixture adapter of Sprint 2.1 writes for it                 grants.json
  replay    the training and the validation entries of the PUSCH set of the cell under each of
            the four seen allocation patterns, through the staged harness with the patched
            receiver as I-06 ran it: every granted opportunity decoded, both estimates kept,
            every record at the offset of its block range, the histories of every window and
            the sample sets of every pattern                                          replay.json
  function  the reference pair of I-02 under each of the four held-out patterns: every granted
            opportunity decodes and its record lies at its offset. No model reads it, and no
            held-out entry of a research set is opened                              function.json
  fit       the entry gru on the histories of the seen patterns, once without the conditioning
            input and once with it, on the three seeds of I-06, by scripts/train_context.py: one
            budget, each threshold frozen on the validation negatives of its own arm. One arm is
            fitted a second time on its first seed, for the spread of a fit            fits.json
  export    both arms of the seed of record as ONNX graphs, each offered once to the engine tool
            of Sprint 3.6 and, where the TensorRT binding is installed, to its builder. A failure
            is listed with what refused, and the arm reports accuracy alone          export.json
  score     both arms and the reference entry, the cuSense-like CNN of I-06 as it was fitted, on
            the validation windows of every seen pattern: the rows of family F12, their pairs
            and their floors                          context_matrix.json, model_registry.json

    python scripts/context_matrix.py plan                    what the job would run; launches nothing
    python scripts/context_matrix.py patterns [--check]      write the pattern records of the study, or compare them
    python scripts/context_matrix.py approve --cost FILE --by NAME
                                                             record the approval of a reviewed cost
    python scripts/context_matrix.py run                     run or resume the job
    python scripts/context_matrix.py status                  what a job directory holds

The cost of the job is reviewed before it is spent (rule 8 of docs/dev/TESTING.md): `run`
launches no stage of the job without the recorded approval of the study that the tree holds,
experiments/infocom_ws/allocation/approval.json, and a changed study is approved again. The cost
that is approved is cost.json of `make check-i14`, written on this host from what the quick job
measured. A quick job, --probe, measures the cost and asks for none.

A stage whose record exists is not run again, and nothing is overwritten: what an interrupted
stage left is renamed, with the suffix .interrupted-N, and stays. The job directory is
results/runs/i14-context-<the first 16 digits of the plan hash> unless --job names another. The
tool holds the host by rule G5 of the guard while it launches; --host-held says that the caller
holds it already.

The tool reads training and validation entries (rule 1), and the accepted job of I-06 for the
reference entry. It needs NumPy and PyTorch and the adapter build against the patched receiver.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import context_matrix as cm  # noqa: E402
from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import stage_controls as sc  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import stage_matrix as matrix  # noqa: E402

STUDY = "experiments/infocom_ws/allocation/context.json"
PATTERNS_DIR = "experiments/infocom_ws/allocation/patterns"
APPROVAL = "experiments/infocom_ws/allocation/approval.json"
APPROVAL_SCHEMA = "ws-context-job-approval/v1"
COST_SCHEMA = "context-matrix-cost/v1"
JOB_SCHEMA = "ws-context-job/v1"
GRANTS_SCHEMA = "context-grants/v1"
REPLAY_SCHEMA = "context-replay/v1"
FUNCTION_SCHEMA = "context-function-record/v1"
FITS_SCHEMA = "context-fits/v1"
EXPORT_SCHEMA = "context-export/v1"
STAGES = ("grants", "replay", "function", "fit", "export", "score")
RECORDS = {"grants": "grants.json", "replay": "replay.json", "function": "function.json", "fit": "fits.json",
           "export": "export.json", "score": "context_matrix.json"}
REGISTRY_FILE = "model_registry.json"
ROLES = ws.OPEN_GROUPS
# The patterns that the entries of a group are replayed under. A job of this step replays every group under the
# seen patterns, and holds nothing here. The campaign of I-15 names all eight for the group held_out and for no
# other: cm.check_use holds every pattern against its group, and against the frozen protocol, before an entry is read.
PATTERNS_OF = {}
TOOLS = ("pilot_ls", "obs_tail", "grant_fixture")
ENGINE_TIMEOUT_S = 1800
ENGINE_WORKSPACE = 1 << 30
PARITY_ROWS = 16
ALONE_ROWS, ALONE_WARM = 256, 16
DIAGONAL_TOLERANCE = 1e-4

JobError = matrix.JobError
digest, read_json, write_once, set_aside, shown, utc_now = (matrix.digest, matrix.read_json, matrix.write_once,
                                                           matrix.set_aside, matrix.shown, matrix.utc_now)
run_logged, python_env, load_script, Host = matrix.run_logged, matrix.python_env, matrix.load_script, matrix.Host


# ---------------------------------------------------------------- the patterns of the study
def patterns_for(role):
    """The patterns that the entries of one group are replayed under, in the order of the study."""
    named = PATTERNS_OF.get(role, cm.SEEN)
    unknown = [name for name in named if name not in cm.PATTERNS]
    if unknown:
        raise JobError(f"{unknown[0]!r} is no pattern of the study: " + ", ".join(cm.PATTERNS))
    return tuple(name for name in cm.PATTERNS if name in named)


def pattern_path(name, root=ROOT):
    return Path(root) / PATTERNS_DIR / f"{name}.json"


def write_patterns(study, root=ROOT, check=False):
    """Write the allocation-pattern/v1 record of every pattern of the study, or compare the files with them.

    Returns [(name, state)]: written, unchanged or differs. A record that exists with other
    bytes is not overwritten: a changed pattern is another record, and the file is removed by
    hand first.
    """
    made = []
    for name, record in cm.patterns_of(study).items():
        path = pattern_path(name, root)
        text = json.dumps(record, indent=2, sort_keys=True) + "\n"
        if path.is_file():
            made.append((name, "unchanged" if path.read_text(encoding="ascii") == text else "differs"))
        elif check:
            made.append((name, "missing"))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="ascii")
            made.append((name, "written"))
    return made


def patterns_of(study, root=ROOT):
    """The pattern records of the study as the tree holds them, each compared with what the study declares."""
    made = cm.patterns_of(study)
    for name, record in made.items():
        path = pattern_path(name, root)
        if not path.is_file():
            raise JobError(f"{PATTERNS_DIR}/{name}.json does not exist: the tree holds the record of every pattern of "
                           "its study. Write them: python scripts/context_matrix.py patterns")
        if cm.check_pattern(read_json(path)) != record:
            raise JobError(f"{PATTERNS_DIR}/{name}.json holds another record than the study declares for the pattern "
                           f"{name}: a changed pattern is another record")
    return made


# ---------------------------------------------------------------- the plan
def source_of(study, source=None):
    """The accepted job of I-06 that the reference row is read from: (its directory, its plan or None).

    The plan is the one that the kept job records, and it must be the plan that the study names
    by the first 16 digits of its hash. Where the directory holds no job, None: a plan can be
    shown on a host without it, and the stage score needs it.
    """
    job_of = study["job_of"]
    if digest(ROOT / job_of["study"]) != job_of["study_sha256"]:
        raise JobError(f"{job_of['study']} has another hash than {job_of['study_sha256'][:16]}, which the study of this "
                       f"step names: the accepted job of {cm.SOURCE_INDEX} was run on that file, and it is not edited")
    directory = Path(source) if source else ROOT / "results" / "runs" / f"i06-matrix-{job_of['plan_sha256_16']}"
    if not (directory / "job.json").is_file():
        return directory, None
    kept = read_json(directory / "job.json").get("plan") or {}
    if kept.get("sha256") != dm.sha256_of({key: value for key, value in kept.items() if key != "sha256"}) \
            or kept.get("mode") != "matrix" or kept["sha256"][:16] != job_of["plan_sha256_16"]:
        raise JobError(f"{shown(directory)} does not hold the accepted job of {cm.SOURCE_INDEX} of the plan "
                       f"{job_of['plan_sha256_16']}, which the study of this step names")
    return directory, kept


def controls_dir(study, source=None):
    return Path(source) if source else ROOT / "results" / "runs" / f"i06-controls-{study['controls_of']['plan_sha256_16']}"


def resolve(study_path=None, probe=False):
    """Everything the job is made of, resolved and hashed, before anything is launched. Returns (plan, study, protocol)."""
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import context_matrix as evaluator
    from ocudu_cuda_isac.episodes import research_set as research
    from ocudu_cuda_isac.sensing import conditioning, cusense

    study_path = Path(study_path or ROOT / STUDY)
    study = cm.check_study(read_json(study_path))
    replay = study["replay"]
    protocol = ws.load_json(ROOT / replay["records"] / ws.PROTOCOL_FILE)
    patterns = patterns_of(study)
    source_of(study)
    reference, _, _ = matrix.resolve(ROOT / study["job_of"]["study"])
    made = {}
    for cell, chosen in study["cells"].items():
        profile = cells.load(cell)
        derived = cells.derived(profile)
        config = read_json(ROOT / chosen["config"])
        if config["set_id"] != chosen["set"] or config["cell"] != cell or config["kind"] != "pusch":
            raise JobError(f"{chosen['config']} is not the PUSCH set {chosen['set']} of the cell {cell}")
        slots, periods = list(config["trace"]["slots"]), config["trace"]["periods"]
        if study["episode"] != {"periods": periods, "burst_slots": len(slots)}:
            raise JobError(f"the study states an episode of {study['episode']['periods']} periods of "
                           f"{study['episode']['burst_slots']} uplink slots, and the set {chosen['set']} traces {periods} "
                           f"periods of the slots {slots}")
        if chosen["blocks"] != derived["blocks"]:
            raise JobError(f"the study states {chosen['blocks']} blocks for the cell {cell}, and its profile "
                           f"{derived['blocks']}")
        region = read_json(ROOT / replay["regions"][cell])
        inner = [item for item in region["grant_set"]["allocations"] if item["name"] == "inner"]
        if len(inner) != 1 or study["ranges"][cell]["inner"] != {"first_block": inner[0]["prb_start"],
                                                                  "blocks": inner[0]["prb_count"]}:
            raise JobError(f"the range inner of the cell {cell} is not the region inner of {replay['regions'][cell]}, "
                           "which Sprint 5.1 states")
        spec = evaluator.spec_of(cell, profile, derived, slots)
        sha256 = cusense.spec_sha256(spec)
        if reference["cells"][cell]["spec_sha256"]["cusense_like"][cm.REFERENCE_ARM] != sha256:
            raise JobError(f"the window of this step at {cell} is not that of the deployed entry of {cm.SOURCE_INDEX}: the "
                           "reference row and the arms would not read one history")
        groups = [item["group"] for item in research.plan(research.load_set(ROOT / chosen["config"]))]
        directory = ROOT / replay["data_root"] / chosen["set"]
        traced = (directory / "manifest.json").is_file()
        made[cell] = {
            "cell": cell, "short": cm.CELL_SHORT[cell], "set": chosen["set"], "set_dir": shown(directory),
            "set_manifest_sha256": digest(directory / "manifest.json") if traced else None,
            "set_config_sha256": digest(ROOT / chosen["config"]), "profile_sha256": cells.profile_sha256(profile),
            "slots": slots, "periods": periods, "slot_us": derived["slot_us"], "blocks": derived["blocks"],
            "subcarriers": derived["subcarriers"], "pairs": {group: groups.count(group) for group in ws.GROUPS},
            "ranges": {name: cm.placement(item) for name, item in study["ranges"][cell].items()},
            "spec": spec, "spec_sha256": sha256, "history": len(slots),
            "conditioning": {"sha256": conditioning.definition_sha256(spec), "names": conditioning.context_names(spec)}}
    seeds = [study["spread"]["seed"]] if probe else list(study["seeds"])
    budget = json.loads(json.dumps(study["budget"]))
    if probe:
        budget["optimizer"]["epochs"] = study["probe"]["epochs"]
        budget["min_per_class"] = study["probe"]["min_per_class"]
    plan = {"schema": JOB_SCHEMA, "index": cm.INDEX, "mode": "probe" if probe else "context",
            "study": {"path": shown(study_path), "sha256": digest(study_path)},
            "protocol": {"protocol": protocol["protocol"], "version": protocol["version"],
                         "resampling": {"seed": protocol["resampling"]["seed"], "count": protocol["resampling"]["count"]}},
            "source": {"index": cm.SOURCE_INDEX, "plan_sha256_16": study["job_of"]["plan_sha256_16"],
                       "study_sha256": study["job_of"]["study_sha256"]},
            "controls": {"index": cm.CONTROLS_INDEX, "plan_sha256_16": study["controls_of"]["plan_sha256_16"]},
            "seeds": seeds, "seed_of_record": seeds[0] if probe else study["seed_of_record"],
            "spread": dict(study["spread"]), "budget": budget,
            "budget_sha256": dm.sha256_of({"model": cm.MODEL, "budget": budget, "seeds": seeds}),
            "take": study["probe"]["entries"] if probe else None,
            "entries_per_run": study["probe"]["entries_per_run"] if probe else replay["entries_per_run"],
            "patterns": {name: record["sha256"] for name, record in patterns.items()}, "cells": made}
    plan["sha256"] = dm.sha256_of(plan)
    return plan, study, protocol


def default_job(plan):
    return ROOT / "results" / "runs" / f"i14-context-{plan['sha256'][:16]}"


# ---------------------------------------------------------------- the approval of a cost
def binding_of(plan):
    """What an approval binds of a plan: the study, its budget, its patterns and its sets by their configurations."""
    return dm.sha256_of({
        "index": plan["index"], "mode": plan["mode"], "study_sha256": plan["study"]["sha256"], "seeds": plan["seeds"],
        "budget_sha256": plan["budget_sha256"], "entries_per_run": plan["entries_per_run"], "patterns": plan["patterns"],
        "cells": {name: {key: item[key] for key in ("set", "set_config_sha256", "profile_sha256", "slots", "periods")}
                  for name, item in plan["cells"].items()}})


def approval_of(plan, cost, approved_by, note=None):
    """The ws-context-job-approval/v1 record of one reviewed cost. It binds the study and nothing of a host."""
    if plan["mode"] != "context":
        raise JobError("a quick job measures the cost and is not approved: the approval is of the job itself")
    if not isinstance(cost, dict) or cost.get("schema") != COST_SCHEMA:
        raise JobError(f"an approval names a {COST_SCHEMA} record: cost.json of make check-i14")
    if (cost.get("job") or {}).get("binding_sha256") != binding_of(plan):
        raise JobError(f"the cost was written for the study {str((cost.get('job') or {}).get('binding_sha256'))[:16]}, and "
                       f"the tree holds {binding_of(plan)[:16]}: write the cost of this tree first, with make check-i14")
    if not isinstance(approved_by, str) or not approved_by.strip() or not approved_by.isascii():
        raise JobError("an approval names who approved, in ASCII")
    return {"schema": APPROVAL_SCHEMA, "index": plan["index"], "approved_by": approved_by.strip(), "utc": utc_now(),
            "binding_sha256": binding_of(plan), "study": dict(plan["study"]),
            "cost": {"hours": cost["hours"], "bytes": cost["bytes"], "rule": cost["rule"], "measured_on": cost.get("host"),
                     "cells": {name: {"hours": item["hours"], "bytes": item["bytes"]} for name, item in cost["cells"].items()}},
            "note": note}


def read_approval(root=ROOT):
    path = Path(root) / APPROVAL
    return read_json(path) if path.is_file() else None


def check_approval(plan, root=ROOT):
    """Does the recorded approval bind this plan? Raises JobError with the reason where it does not."""
    approval = read_approval(root)
    if approval is None:
        raise JobError(f"the cost of this job is not approved: {APPROVAL} does not exist. Review cost.json of make "
                       "check-i14, then: python scripts/context_matrix.py approve --cost FILE --by NAME")
    if not isinstance(approval, dict) or approval.get("schema") != APPROVAL_SCHEMA:
        raise JobError(f"{APPROVAL} is no {APPROVAL_SCHEMA} record")
    if approval.get("binding_sha256") != binding_of(plan):
        raise JobError(f"the approval binds the study {str(approval.get('binding_sha256'))[:16]} and the tree holds "
                       f"{binding_of(plan)[:16]}: the study, a pattern, a set configuration or a cell profile changed "
                       "since. A changed job is reviewed and approved again")
    return approval


def opportunities_of(plan, cell, pairs):
    """The granted opportunities of some pairs of a cell under the seen patterns: both members, every pattern."""
    study = read_json(ROOT / plan["study"]["path"])
    held = cm.patterns_of(study)
    return sum(2 * pairs * held[name]["counts"]["granted"] for name in cm.SEEN)


def describe(plan, job, say=print):
    """What the job would run, as lines. Returns the number of sets that are not traced on this host."""
    say(f"context_matrix: plan {plan['sha256'][:16]}, mode {plan['mode']}, study {plan['study']['path']} "
        f"{plan['study']['sha256'][:16]}, protocol {plan['protocol']['protocol']} version {plan['protocol']['version']}; "
        f"the reference entry is read from the job of {plan['source']['index']} of the plan "
        f"{plan['source']['plan_sha256_16']}")
    say("  patterns: " + ", ".join(f"{name} {value[:12]}" for name, value in plan["patterns"].items())
        + f"; seen: {', '.join(cm.SEEN)}; held out: {', '.join(cm.HELD_OUT)}")
    absent = 0
    for cell, item in plan["cells"].items():
        absent += item["set_manifest_sha256"] is None
        take = plan["take"] or {role: item["pairs"][role] for role in ROLES}
        say(f"  {cell}: set {item['set']} "
            + (f"{item['set_manifest_sha256'][:16]} at {item['set_dir']}" if item["set_manifest_sha256"] else
               f"is not traced on this host ({item['set_dir']})")
            + f", slots {item['slots']} of {item['periods']} periods; window {item['spec_sha256'][:12]} of "
              f"{item['history']} places on {item['subcarriers']} subcarriers, conditioning input "
              f"{item['conditioning']['sha256'][:12]} of {len(item['conditioning']['names'])} scalars and one mask row")
        say("    ranges: " + "; ".join(f"{name} blocks {place['first_block']} to "
                                       f"{place['first_block'] + place['blocks'] - 1}, {place['subcarriers']} "
                                       f"subcarriers from {place['first_subcarrier']}, "
                                       f"{place['pilots_per_dmrs_symbol']} pilots per DM-RS symbol"
                                       for name, place in item["ranges"].items()))
        say(f"    replay: {take['training']} training and {take['validation']} validation pairs under "
            f"{len(cm.SEEN)} patterns, {sum(opportunities_of(plan, cell, take[role]) for role in ROLES)} granted "
            f"opportunities, at most {plan['entries_per_run']} entries per run")
    say(f"  per cell: {len(cm.ENTRIES) * len(plan['seeds']) + 1} fits of the entry {cm.MODEL} ({len(plan['seeds'])} "
        f"seed(s) on {len(cm.ENTRIES)} arms and the arm {plan['spread']['arm']} a second time on the seed "
        f"{plan['spread']['seed']}), budget {plan['budget_sha256'][:12]}, two exports, and the rows of {cm.FAMILY} under "
        f"{len(cm.SEEN) + 1} scopes")
    say(f"  job directory: {shown(job)}" + (" (exists)" if Path(job).exists() else " (new)"))
    return absent


# ---------------------------------------------------------------- one cell of a job
class Cell:
    """What the stages of one cell share."""

    def __init__(self, plan, study, protocol, name, job, references, say, source=None, controls=None):
        self.plan, self.study, self.protocol, self.name = plan, study, protocol, name
        self.item, self.directory, self.say = plan["cells"][name], Path(job) / name, say
        self.references = references or {}
        self.short = self.item["short"]
        self.source, self.controls = source, controls
        self.patterns = cm.patterns_of(study)

    def record(self, stage):
        return self.directory / RECORDS[stage]

    def samples(self, role, pattern):
        return self.directory / "samples" / role / f"{pattern}.jsonl"

    def table(self):
        from ocudu_cuda_isac.episodes import context_matrix as evaluator
        if self.item["set_manifest_sha256"] is None:
            raise JobError(f"the set {self.item['set']} is not traced on this host ({self.item['set_dir']})")
        return evaluator.table_of(ROOT / self.item["set_dir"], self.protocol, self.plan["take"])


def tools_of(study):
    import native_adapter

    receipt = native_adapter.verified_receipt(ROOT / study["replay"]["adapter_build"])
    missing = [name for name in TOOLS if name not in receipt["executables"]]
    if missing:
        raise JobError(f"the adapter build holds no {missing[0]}. Rebuild it: make adapter-build-o3")
    return {name: Path(receipt["executables"][name]["path"]) for name in TOOLS}, receipt


def adapter_of(executable, receipt):
    """The fixture adapter of Sprint 2.1 as allocation.realize_stores calls it: one grant in, its transmit grid out."""
    from ocudu_cuda_isac.episodes import grant as grants

    fixture = load_script("i14_grant_fixture_driver", ROOT / "tests/integration/grant_fixture.py")

    def adapter(grant, request, native):
        log = native.parent / "native.log"
        status, report = fixture.run_adapter(executable, request, native, "crb0", log)
        if status != 0 or not report or report.get("schema") != fixture.NATIVE_SCHEMA:
            raise JobError(f"the fixture adapter exited with status {status} on the grant {grant.grant_id} ({shown(log)})")
        values = fixture.read_grid(native / "x_native.c64",
                                   grant.antenna_ports * grants.SYMBOLS_PER_SLOT * grant.grid_subcarriers)
        loop = report.get("loopback", {})
        decoded = bool(loop.get("executed") and loop.get("tb_crc_ok") and loop.get("bytes_equal")
                       and loop.get("bytes_compared") == len(grant.tb))
        if not fixture.pdu_matches(grant, report) or not decoded:
            raise JobError(f"the fixture adapter did not echo the PDU of the grant {grant.grant_id}, or its host receiver "
                           f"did not return the transport block ({shown(log)})")
        provenance = {"reference": "pinned OCUDU transmit chain at the Sprint 1 native boundary, read back from the "
                                   "resource grid", "dmrs_reference": "crb0", "allocation": "a block range of I-14",
                      "adapter_sha256": receipt["executables"]["grant_fixture"]["sha256"],
                      "ocudu_build": receipt.get("ocudu_build"), "built_with_cuda": report.get("built_with_cuda"),
                      "storage": report["grid"]["storage"]}
        return values, provenance, {"pdu_matches": True, "loopback": loop}
    return adapter


def stage_grants(cell):
    from ocudu_cuda_isac.episodes import episode as episodes

    started = time.monotonic()
    tools, receipt = tools_of(cell.study)
    table, _ = cell.table()
    bindings, reference = matrix.find_bindings(cell, table)
    try:
        schedule = episodes.open_episode(table["episodes"][0]["directory"]).schedule
    except episodes.EpisodeError as error:
        raise JobError(f"{cell.name}: the first entry of the set gives no schedule: {error}") from None
    slots = sorted({item.slot for item in schedule.opportunities})
    return realize_grants(cell, schedule.base, slots, adapter_of(tools["grant_fixture"], receipt), {
        "reference_entry": shown(reference), "reference_entry_dir": str(reference), "bindings": bindings,
        "adapter": {"build": cell.study["replay"]["adapter_build"], "sources_sha256": receipt.get("sources_sha256"),
                    "sha256": receipt["executables"]["grant_fixture"]["sha256"]}}, started)


def realize_grants(cell, base, slots, adapter, facts, started):
    """The store entry of every grant of a block range through an adapter, and the record that ends the stage."""
    from ocudu_cuda_isac.episodes import allocation

    ranges = cell.study["ranges"][cell.name]
    try:
        stores = allocation.realize_stores(base, ranges, slots, cell.directory / "grants", adapter,
                                           lambda text: cell.say(f"  {cell.name} grant {text}"))
        record = allocation.grants_record(cell.name, base, ranges, slots, stores)
    except allocation.AllocationError as error:
        raise JobError(f"{cell.name}: {error}") from None
    record.update(schema=GRANTS_SCHEMA, index=cm.INDEX, mode=cell.plan["mode"], plan_sha256=cell.plan["sha256"],
                  realized=record.pop("schema"), seconds=time.monotonic() - started, host=platform.node(),
                  utc=utc_now(), graded=False, **facts)
    write_once(cell.record("grants"), record)
    return record


def capture_of(cell, driver, tools, name, role, rows, entries, pattern, placed, bindings, backends):
    """One tapped replay of some entries under a pattern, verified: the capture with its archives open."""
    from ocudu_cuda_isac.episodes import allocation, presence_head

    settings = cell.study["replay"]
    where = cell.directory / "records" / name
    capture = driver.Capture(role, name, rows, where)
    try:
        capture.channel, capture.run.plan = allocation.write_plans(
            f"i14-{cell.short}-{name}", entries, pattern, cell.name, placed, where, settings["rings"],
            settings["estimate"], bindings=bindings, epoch=settings["observer"]["epoch"],
            source=settings["observer"]["source"])
    except allocation.AllocationError as error:
        raise JobError(f"{cell.name} {name}: {error}") from None
    capture.keys = presence_head.keys_of(capture.channel)
    names = {stream: where / f"consumer-{stream}" for stream in ("o2", "o3")}
    run, granted = capture.run, len(capture.channel["opportunities"])
    run.status, run.report, capture.statuses = driver.run_capture(
        tools, where / allocation.PLAN, run.native, where, names, settings["rings"]["o3"]["wait"], granted + 64,
        settings["keep_grids"])
    driver.verify_capture(capture)
    if not driver.clean(capture, backends):
        raise JobError(f"{cell.name} {name}: the replay did not finish clean: {run.said()} ({shown(where)})")
    problem = driver.open_archives(capture, names)
    if problem:
        raise JobError(f"{cell.name} {problem}")
    if len(capture.archives["o3"].records) != granted or len(capture.archives["o2"].records) != granted:
        raise JobError(f"{cell.name} {name}: the plan grants {granted} opportunities, and the rings kept "
                       f"{len(capture.archives['o2'].records)} records of O2 and {len(capture.archives['o3'].records)} of "
                       "O3: a granted opportunity has one record of each stage, and a slot without a grant has none")
    return capture, granted


def widened(driver, settings):
    """The consumer of the S3.5 driver with the record size of the study: a record of ota_100mhz is a large one."""
    plain = driver._tail_command

    def tail(*arguments):
        return plain(*arguments) + ["--record-bytes", str(settings["record_bytes"])]
    driver._tail_command = tail


def stage_replay(cell):
    from ocudu_cuda_isac.episodes import allocation, presence_head
    from ocudu_cuda_isac.episodes import context_matrix as evaluator
    from ocudu_cuda_isac.episodes import replay_pusch as rp
    from ocudu_cuda_isac.sensing import causal

    study, item, out = cell.study, cell.item, cell.directory
    settings = study["replay"]
    started = time.monotonic()
    tools, receipt = tools_of(study)
    driver = load_script("i14_cusense_frontend_driver", ROOT / "tests/integration/cusense_frontend.py")
    widened(driver, settings)
    grants = read_json(cell.record("grants"))
    placed, bindings = allocation.by_place(grants), grants["bindings"]
    table, _ = cell.table()
    open_replay(cell, table)
    backends, parts = list(rp.BACKENDS), []
    for role in ROLES:
        for index, rows in enumerate(presence_head.chunks(table, role, cell.plan["entries_per_run"])):
            for chosen in patterns_for(role):
                pattern = cell.patterns[chosen]
                # A held-out pattern is in no training and no validation entry: refused here with its name.
                cm.check_use(pattern, role, cell.protocol)
                name = f"{role}-{index:02d}-{chosen}"
                where, parts_dir = out / "records" / name, out / "parts" / name
                if (where / "capture.json").is_file():
                    parts.append(read_json(where / "capture.json"))
                    continue
                for stale in (where, parts_dir):
                    moved = set_aside(stale)
                    if moved:
                        cell.say(f"  {cell.name} {name}: an interrupted attempt was set aside as {moved.name}")
                begun = time.monotonic()
                capture, granted = capture_of(cell, driver, tools, name, role, rows, [row["directory"] for row in rows],
                                              pattern, placed, bindings, backends)
                good, planned = driver.decoded([capture])
                replayed = time.monotonic() - begun
                try:
                    part = evaluator.capture_histories(capture.channel, capture.archives["o3"], item["spec"], table, role,
                                                       pattern, cell.name, parts_dir, cell.protocol)
                except evaluator.ContextMatrixError as error:
                    raise JobError(f"{cell.name} {name}: {error}") from None
                if part["placement"]["faults"]:
                    raise JobError(f"{cell.name} {name}: {part['placement']['problems'][0]}: a record of the pattern "
                                   f"{chosen} does not lie at the offset of its block range ({shown(where)})")
                paths, fallbacks = evaluator.executed_paths(capture.run.output.records)
                part.update(name=name, episodes=[row["episode_id"] for row in rows], opportunities=granted,
                            decodes={"decoded": good, "planned": planned}, paths=paths, fallbacks=fallbacks,
                            service_us=evaluator.service_times(capture.run.output.records),
                            records_o2=len(capture.archives["o2"].records),
                            seconds={"replay": replayed, "histories": time.monotonic() - begun - replayed},
                            plan_sha256=digest(where / allocation.PLAN))
                write_once(where / "capture.json", part)
                parts.append(part)
                cell.say(f"  {cell.name} {name}: {len(rows)} entries, {good} of {planned} decodes, {part['histories']} "
                         f"histories, {replayed:.0f} s of replay and {part['seconds']['histories']:.0f} s of histories")
    return close_replay(cell, table, parts, {"adapter": {"build": settings["adapter_build"],
                                                         "sources_sha256": receipt.get("sources_sha256")}}, started)


def open_replay(cell, table):
    """Write what every later stage of a cell reads: the split and the window specification."""
    out = cell.directory
    out.mkdir(parents=True, exist_ok=True)
    for name, value in (("split.json", table), ("spec.json", cell.item["spec"])):
        if not (out / name).exists():
            write_once(out / name, value)


def close_replay(cell, table, parts, facts, started):
    """The sample sets of every seen pattern from the parts of the captures, and the record that ends the stage."""
    from ocudu_cuda_isac.episodes import context_matrix as evaluator
    from ocudu_cuda_isac.sensing import causal

    item, out = cell.item, cell.directory
    # The sample sets of every pattern, over the captures of each role.
    moved = set_aside(out / "samples")
    if moved:
        cell.say(f"  {cell.name}: interrupted sample sets were set aside as {moved.name}")
    samples, windows = {}, {}
    for part in parts:
        for identifier, known in part["windows"].items():
            windows[identifier] = dict(known, role=part["role"])
    for role in ROLES:
        samples[role] = {}
        for chosen in patterns_for(role):
            held = [part for part in parts if part["role"] == role and part["pattern"] == chosen]
            path = cell.samples(role, chosen)
            try:
                causal.write_samples(path, evaluator.merged_parts([out / "parts" / part["name"] for part in held]))
            except (causal.CausalError, evaluator.ContextMatrixError) as error:
                raise JobError(f"{cell.name}: the samples of {role} under {chosen} cannot be written: {error}") from None
            samples[role][chosen] = {
                "file": str(path.relative_to(out)), "files": {name.name: digest(name) for name in causal.sample_files(path)},
                "histories": sum(part["histories"] for part in held), "eligible": sum(part["eligible"] for part in held),
                "by_records": {key: sum(part["by_records"][key] for part in held) for key in held[0]["by_records"]},
                "accepted": {key: sum(part["accepted"][key] for part in held) for key in held[0]["accepted"]},
                "target_present": sum(part["target_present"] for part in held),
                "target_absent": sum(part["target_absent"] for part in held),
                "gaps_ms": sorted({value for part in held for value in part["gaps_ms"]})}
    write_once(out / "windows.json", {"schema": evaluator.WINDOWS_SCHEMA, "set": table["set_id"], "windows": windows})
    seconds = {name: sum(part["seconds"][name] for part in parts) for name in ("replay", "histories")}
    record = {
        "schema": REPLAY_SCHEMA, "index": cm.INDEX, "cell": cell.name, "mode": cell.plan["mode"],
        "plan_sha256": cell.plan["sha256"],
        "set": {"set_id": table["set_id"], "manifest_sha256": item["set_manifest_sha256"],
                "assignment_sha256": table["assignment_sha256"], "entries": table["counts"]},
        "patterns": {name: cell.plan["patterns"][name] for name in cm.PATTERNS
                     if any(name in patterns_for(role) for role in ROLES)},
        "inputs": {role: evaluator.inputs_of(table, item["set_manifest_sha256"], role) for role in ROLES},
        "captures": [{key: part[key] for key in ("name", "role", "pattern", "episodes", "opportunities", "decodes",
                                                 "records", "records_o2", "histories", "eligible", "placement",
                                                 "plan_sha256", "seconds")} for part in parts],
        "decodes": {"decoded": sum(part["decodes"]["decoded"] for part in parts),
                    "planned": sum(part["decodes"]["planned"] for part in parts)},
        "placement": {"records": sum(part["placement"]["records"] for part in parts),
                      "at_offset": sum(part["placement"]["at_offset"] for part in parts),
                      "faults": sum(part["placement"]["faults"] for part in parts)},
        "paths": parts[0]["paths"], "fallbacks": sorted({reason for part in parts for reason in part["fallbacks"]}),
        "counts": {part["name"]: part["counts"] for part in parts},
        "rejected": [dict(found, capture=part["name"]) for part in parts for found in part["rejected"]][:16],
        "producer_steps": parts[0]["producer_steps"], "payload_bytes": sorted({value for part in parts
                                                                                for value in part["payload_bytes"]}),
        "samples": samples, "service_us": evaluator.merge_times([part["service_us"] for part in parts]),
        "adapter": facts["adapter"],
        "seconds": dict(seconds, stage=time.monotonic() - started), "host": platform.node(), "utc": utc_now(),
        "graded": False}
    write_once(cell.record("replay"), record)
    shutil.rmtree(out / "parts")  # the parts are in the sample sets now, which were hashed above
    return record


def stage_function(cell):
    from ocudu_cuda_isac.episodes import allocation
    from ocudu_cuda_isac.episodes import context_matrix as evaluator
    from ocudu_cuda_isac.episodes import replay_pusch as rp

    study, item, out = cell.study, cell.item, cell.directory
    started = time.monotonic()
    tools, _ = tools_of(study)
    driver = load_script("i14_cusense_frontend_driver", ROOT / "tests/integration/cusense_frontend.py")
    widened(driver, study["replay"])
    grants = read_json(cell.record("grants"))
    placed, reference = allocation.by_place(grants), grants["reference_entry_dir"]
    backends, made = list(rp.BACKENDS), {}
    for chosen in cm.HELD_OUT:
        pattern = cell.patterns[chosen]
        # The reference pair of I-02 is read by no model: it is the one place where a held-out pattern is replayed.
        cm.check_use(pattern, cm.FIXTURE_GROUP, cell.protocol)
        name = f"{cm.FIXTURE_GROUP}-{chosen}"
        where = out / "records" / name
        if (where / "capture.json").is_file():
            made[chosen] = read_json(where / "capture.json")
            continue
        moved = set_aside(where)
        if moved:
            cell.say(f"  {cell.name} {name}: an interrupted attempt was set aside as {moved.name}")
        begun = time.monotonic()
        capture, granted = capture_of(cell, driver, tools, name, cm.FIXTURE_GROUP, [], [reference], pattern, placed, None,
                                      backends)
        good, planned = driver.decoded([capture])
        try:
            part = evaluator.function_check(capture.channel, capture.archives["o3"], item["spec"], pattern, cell.name)
        except evaluator.ContextMatrixError as error:
            raise JobError(f"{cell.name} {name}: {error}") from None
        paths, fallbacks = evaluator.executed_paths(capture.run.output.records)
        part.update(name=name, opportunities=granted, decodes={"decoded": good, "planned": planned}, paths=paths,
                    fallbacks=fallbacks, records_o2=len(capture.archives["o2"].records),
                    seconds=time.monotonic() - begun, plan_sha256=digest(where / allocation.PLAN))
        write_once(where / "capture.json", part)
        made[chosen] = part
        cell.say(f"  {cell.name} {name}: {good} of {planned} decodes, {part['placement']['at_offset']} of "
                 f"{part['records']} records at their offset, {part['histories']} histories")
    return close_function(cell, made, grants, started)


def close_function(cell, made, grants, started):
    """The record that ends the stage function, from the part of each held-out pattern."""
    record = {"schema": FUNCTION_SCHEMA, "index": cm.INDEX, "cell": cell.name, "mode": cell.plan["mode"],
              "plan_sha256": cell.plan["sha256"], "group": cm.FIXTURE_GROUP, "reference_entry": grants["reference_entry"],
              "what": "the reference pair of I-02 under the held-out patterns: the replay is shown to function, and no "
                      "model reads a record of it",
              "held_out_entries_of_a_research_set": 0, "patterns": made,
              "decodes": {"decoded": sum(part["decodes"]["decoded"] for part in made.values()),
                          "planned": sum(part["decodes"]["planned"] for part in made.values())},
              "placement": {"records": sum(part["placement"]["records"] for part in made.values()),
                            "at_offset": sum(part["placement"]["at_offset"] for part in made.values()),
                            "faults": sum(part["placement"]["faults"] for part in made.values())},
              "seconds": time.monotonic() - started, "host": platform.node(), "utc": utc_now(), "graded": False}
    write_once(cell.record("function"), record)
    return record


def operating_point(cell, replay):
    """The false-alarm target that the validation negatives of the seen patterns resolve by rule 2."""
    negatives = sum(item["target_absent"] for item in replay["samples"][dm.THRESHOLD_GROUP].values())
    point = sc.rule_point(negatives, quick=cell.plan["mode"] == "probe")
    return dict(point, expected_alerts=ws.EXPECTED_ALERTS,
                min_negatives=1 if not point["resolved"] else point["needed"] if negatives >= point["needed"]
                else ws.EXPECTED_ALERTS)


def fit_jobs(plan, short):
    """Every fit of a cell: (label, entry, seed, role, model id). The arm of the spread is fitted twice on its seed."""
    jobs = [(f"seed-{seed}", entry, seed, "arm", f"ws-{short}-gru-{entry}-s{seed}")
            for entry in cm.ENTRIES for seed in plan["seeds"]]
    spread = plan["spread"]
    jobs.append((f"seed-{spread['seed']}-again", spread["arm"], spread["seed"], "spread",
                 f"ws-{short}-gru-{spread['arm']}-s{spread['seed']}-again"))
    return jobs


def stage_fit(cell):
    from ocudu_cuda_isac.sensing import causal

    out, plan = cell.directory, cell.plan
    replay = read_json(cell.record("replay"))
    point = operating_point(cell, replay)
    threshold = {"target_false_alarm": point["target"], "min_negatives": point["min_negatives"]}
    budget, fits = plan["budget"], []
    for label, entry, seed, role, identifier in fit_jobs(plan, cell.short):
        where = out / "fits" / entry
        directory, log, config = where / label, where / f"{label}.log", where / f"{label}.settings.json"
        settings = {"schema": causal.SETTINGS_SCHEMA, "model_id": identifier, "conditioning": entry,
                    "model": budget["model"], "optimizer": budget["optimizer"], "seed": seed, "device": budget["device"],
                    "min_per_class": budget["min_per_class"], "threshold": threshold}
        begun = time.monotonic()
        if not (directory / "freeze.json").is_file():
            for stale in (directory, config):
                moved = set_aside(stale)
                if moved and stale is directory:
                    cell.say(f"  {cell.name} {entry} {label}: an interrupted fit was set aside as {moved.name}")
            write_once(config, settings)
            command = [sys.executable, ROOT / "scripts" / "train_context.py"]
            for group in ROLES:
                for chosen in cm.SEEN:
                    command += [f"--{group}", cell.samples(group, chosen)]
            command += ["--spec", out / "spec.json", "--config", config, "--output-dir", directory]
            status, last = run_logged(command, log, matrix.TRAIN_TIMEOUT_S, python_env())
            if status != 0 or not (directory / "freeze.json").is_file():
                raise JobError(f"{cell.name}: scripts/train_context.py on the arm {entry} ended with status {status}: "
                               f"{last} ({shown(log)})")
            cell.say(f"  {cell.name} {entry} {label}: fitted in {time.monotonic() - begun:.0f} s")
        freeze = read_json(directory / "freeze.json")
        fits.append({
            "id": identifier, "cell": cell.name, "chain": cm.CHAIN, "model": cm.MODEL, "conditioning": entry, "role": role,
            "trained_on": cm.STAGE, "support": cm.SUPPORT, "seed": seed, "label": label,
            "directory": str(directory.relative_to(out)), "artifact_sha256": freeze["artifact"]["sha256"],
            "weights_sha256": freeze["artifact"]["weights_sha256"],
            "threshold": freeze["threshold"], "settings_sha256": freeze["settings_sha256"],
            "budget_sha256": plan["budget_sha256"], "spec_sha256": freeze["input"]["spec_sha256"],
            "conditioning_sha256": freeze["artifact"]["conditioning_sha256"], "patterns": freeze["patterns"]["training"],
            "samples": {group: freeze["manifests"][group]["samples_sha256"] for group in ROLES},
            "windows": {group: freeze["manifests"][group]["windows"] for group in ROLES},
            "fit": freeze["fit"], "phases": freeze.get("phases"), "reload": freeze["reload"],
            "frozen_utc": freeze["frozen_utc"], "seconds": time.monotonic() - begun})
    record = {"schema": FITS_SCHEMA, "index": cm.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"], "operating_point": point, "seeds": plan["seeds"], "spread": plan["spread"],
              "budget": budget, "budget_sha256": plan["budget_sha256"], "fits": fits, "utc": utc_now(), "graded": False}
    write_once(cell.record("fit"), record)
    return record


def reference_fits(cell):
    """The deployed entry of the accepted job of I-06 at this cell, one fit per seed, with the directory of each artifact."""
    directory, kept = cell.source
    if kept is None:
        raise JobError(f"the accepted job of {cm.SOURCE_INDEX} is not on this host ({shown(directory)}): the reference "
                       "entry is the cuSense-like CNN that it fitted. Name its directory with --source")
    try:
        fits = read_json(directory / cell.name / matrix.RECORDS["fit"])
    except (OSError, ValueError) as error:
        raise JobError(f"the accepted job of {cm.SOURCE_INDEX} holds no fits of the cell {cell.name}: {error}") from None
    chosen = sorted((fit for fit in fits["fits"] if fit["chain"] == cm.REFERENCE_CHAIN and fit["arm"] == cm.REFERENCE_ARM),
                    key=lambda fit: fit["seed"])
    if not chosen:
        raise JobError(f"the accepted job of {cm.SOURCE_INDEX} holds no deployed entry of the cell {cell.name}")
    return fits, chosen, directory / cell.name


def spread_us(times_ns):
    """Some durations in ns as a statement in microseconds: count, mean and nearest-rank percentiles."""
    values = sorted(value / 1000.0 for value in times_ns)
    if not values:
        return {"count": 0}
    rank = lambda share: values[min(len(values) - 1, max(0, int(-(-share * len(values) // 1)) - 1))]  # noqa: E731
    return {"count": len(values), "mean": sum(values) / len(values), "p50": rank(0.5), "p99": rank(0.99), "max": values[-1]}


def timed_alone(artifact, samples):
    """One arm alone on the reference runtime of this host: the time from the tensors of a history to its logit.

    The model runs by itself, beside no receiver and behind no ring, on the device that PyTorch
    reaches. What the two arms differ by is what the conditioning input costs on this runtime.
    It is no latency of the native core, and its label says so. Never raised: a fault is a fact.
    """
    import numpy as np
    import torch

    from ocudu_cuda_isac.sensing import causal

    facts = {"runtime": "reference", "label": ws.REFERENCE_LABEL, "problem": None,
             "what": "the model alone, one history at a time, on the Python reference: no receiver beside it and no ring "
                     "before it"}
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = causal.Model(artifact, device)
        count = min(ALONE_ROWS, len(samples.rows))
        frontend, infer = [], []
        for index in list(range(min(ALONE_WARM, count))) + list(range(count)):
            scored = model.score(samples.tensors["values"][index], np.asarray(samples.tensors["valid"][index]).astype(bool),
                                 samples.tensors["mask"][index], samples.tensors["context"][index],
                                 samples.tensors["present"][index])
            frontend.append(scored["frontend_ns"])
            infer.append(scored["infer_ns"])
        warm = min(ALONE_WARM, count)
        facts.update(device=str(model.device), device_name=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                     histories=count, warm_up=warm, frontend_us=spread_us(frontend[warm:]), infer_us=spread_us(infer[warm:]))
    except Exception as error:  # a host without the device of the fit still exports: the timing is a fact or a reason
        facts["problem"] = f"{type(error).__name__}: {error}"[:600]
    return facts


def engine_alone(trt, logger, data, shapes):
    """A built engine alone on the device: the time of one execution on tensors that lie there. Returns its facts."""
    import torch

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(data)
    context = engine.create_execution_context()
    buffers = {name: torch.zeros(tuple(shape), dtype=torch.float32, device="cuda") for name, shape in shapes.items()}
    for name, held in buffers.items():
        context.set_tensor_address(name, held.data_ptr())
    stream = torch.cuda.current_stream().cuda_stream
    times = []
    for index in range(ALONE_WARM + ALONE_ROWS):
        begun = time.perf_counter_ns()
        context.execute_async_v3(stream)
        torch.cuda.synchronize()
        if index >= ALONE_WARM:
            times.append(time.perf_counter_ns() - begun)
    return {"executions": len(times), "warm_up": ALONE_WARM, "execute_us": spread_us(times),
            "what": "one execution of the engine on tensors that lie on the device, with the wait for it: no transfer, "
                    "no front end, no ring and no receiver beside it"}


def python_engine(onnx_path, where, shapes=None):
    """One build of an engine from an ONNX graph through the TensorRT binding of this interpreter. Returns its facts.

    Tried once, and never raised: a host without the binding, a parser that refuses an operator
    and a builder that gives no engine are each a fact with the words of what refused. Where an
    engine is built and shapes names its tensors, the engine is timed alone on the device.
    """
    import importlib.util

    facts = {"route": "tensorrt python binding", "importable": False, "built": False, "problem": None, "alone": None}
    if importlib.util.find_spec("tensorrt") is None:
        facts["problem"] = "the tensorrt package is not installed in this interpreter"
        return facts
    begun = time.monotonic()
    try:
        import tensorrt as trt

        facts.update(importable=True, library=f"tensorrt {trt.__version__}")
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx_path)):
            said = "; ".join(str(parser.get_error(index)) for index in range(parser.num_errors))
            facts["problem"] = f"the ONNX parser refused the graph: {said}"[:2000]
            return facts
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ENGINE_WORKSPACE)
        engine = builder.build_serialized_network(network, config)
        if engine is None:
            facts["problem"] = "the builder gave no engine for the graph"
            return facts
        data = bytes(engine)
        where.mkdir(parents=True, exist_ok=True)
        (where / "model.plan").write_bytes(data)
        facts.update(built=True, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), file="model.plan",
                     precision="fp32", seconds=time.monotonic() - begun)
    except Exception as error:  # the binding of another release may refuse a call: the attempt is a fact, not a fault
        facts["problem"] = f"{type(error).__name__}: {error}"[:2000]
        return facts
    if shapes:
        try:
            facts["alone"] = engine_alone(trt, logger, data, shapes)
        except Exception as error:  # an engine that was built and could not be run here is still a built engine
            facts["alone"] = {"problem": f"{type(error).__name__}: {error}"[:600]}
    return facts


def stage_export(cell):
    import numpy as np

    from ocudu_cuda_isac.sensing import causal
    from ocudu_cuda_isac.sensing.models import gru

    out, plan, settings = cell.directory, cell.plan, cell.study["export"]
    fits = read_json(cell.record("fit"))
    moved = set_aside(out / "export")
    if moved:
        cell.say(f"  {cell.name}: an interrupted export was set aside as {moved.name}")
    samples = causal.read_samples(cell.samples(dm.THRESHOLD_GROUP, cm.SEEN[0]))
    engine_tool, core_problem, artifact_of_reference = None, None, None
    try:
        import native_core

        receipt = native_core.verified_receipt(ROOT / settings["core_build"])
        if not receipt.get("tensorrt") or "sense_engine" not in receipt["executables"]:
            core_problem = "the build of the sensing core holds no TensorRT backend and no sense_engine"
        else:
            engine_tool = Path(receipt["executables"]["sense_engine"]["path"])
            _, chosen, base = reference_fits(cell)
            artifact_of_reference = base / chosen[0]["directory"] / "artifact"
    except Exception as error:  # the core is not built on every host: the attempt is recorded and the stage goes on
        core_problem = f"{type(error).__name__}: {error}"[:600]
    arms = {}
    for entry in cm.ENTRIES:
        fit = [item for item in fits["fits"] if item["conditioning"] == entry and item["role"] == "arm"
               and item["seed"] == plan["seed_of_record"]]
        if len(fit) != 1:
            raise JobError(f"{cell.name}: the fits hold no arm {entry} of the seed of record {plan['seed_of_record']}")
        fit = fit[0]
        artifact = causal.open_artifact(out / fit["directory"] / "artifact", fit["artifact_sha256"])
        manifest = artifact.manifest
        where = out / "export" / entry
        where.mkdir(parents=True)
        facts = {"id": fit["id"], "artifact_sha256": artifact.sha256, "seed": fit["seed"], "conditioning": entry,
                 "directory": str(where.relative_to(out))}
        try:
            import onnx

            graph = gru.onnx_model(manifest["model"]["config"], artifact.weights, manifest["weights"]["tensors"],
                                   cell.item["subcarriers"], name=fit["id"])
            onnx.save(graph, str(where / "model.onnx"))
            facts["onnx"] = {"file": "model.onnx", "sha256": digest(where / "model.onnx"),
                             "bytes": (where / "model.onnx").stat().st_size, "opset": gru.OPSET,
                             "inputs": manifest["input"]["shapes"], "output": {gru.LOGIT: [1]},
                             "operators": sorted({node.op_type for node in graph.graph.node})}
        except Exception as error:
            facts["onnx"] = {"problem": f"{type(error).__name__}: {error}"[:2000]}
            facts["accuracy_alone"] = True
            arms[entry] = facts
            cell.say(f"  {cell.name} {entry}: no ONNX graph: {facts['onnx']['problem'][:200]}")
            continue
        # The graph against the reference arithmetic, on a few validation histories: recorded, and no engine.
        try:
            model = causal.Model(artifact, "cpu")
            worst, count = 0.0, min(PARITY_ROWS, len(samples.rows))
            for index in range(count):
                tensors = {name: samples.tensors[name][index] for name, _ in causal.TENSORS}
                wanted = model.score(tensors["values"], np.asarray(tensors["valid"]).astype(bool), tensors["mask"],
                                     tensors["context"], tensors["present"])["logit"]
                mask, context = causal.conditioned(entry, tensors["mask"], tensors["context"])
                found = gru.run_onnx(where / "model.onnx", model.prepare(tensors["values"],
                                                                         np.asarray(tensors["valid"]).astype(bool)),
                                     mask[None], context[None], np.asarray(tensors["present"], dtype=np.float32)[None])
                worst = max(worst, abs(found - wanted))
            facts["onnx_runtime"] = {"histories": count, "largest_logit_difference": worst, "provider": "cpu",
                                     "problem": None}
        except Exception as error:
            facts["onnx_runtime"] = {"problem": f"{type(error).__name__}: {error}"[:2000]}
        # The route of Sprint 3.6, once: the engine tool of the native core on this graph.
        route = {"route": "sense_engine of Sprint 3.6", "built": False, "status": None, "said": core_problem}
        if engine_tool is not None:
            (where / "engine").mkdir()
            status, last = run_logged([engine_tool, "--onnx", where / "model.onnx", "--artifact", artifact_of_reference,
                                       "--output-dir", where / "engine", "--precision", settings["precision"]],
                                      where / "engine.log", ENGINE_TIMEOUT_S)
            built = status == 0 and (where / "engine" / "engine.json").is_file()
            route.update(status=status, said=last[:2000], built=built, log="engine.log",
                         refused_by="nothing" if built else "the ONNX parser of TensorRT" if "parser refused" in last
                         else "the interface of the native core" if "not the export of this artifact" in last
                         else "the engine tool")
        facts["native_core"] = route
        facts["tensorrt"] = python_engine(where / "model.onnx", where / "python",
                                          dict(manifest["input"]["shapes"], **{gru.LOGIT: [1]}))
        facts["engine_built"] = bool(route["built"] or facts["tensorrt"]["built"])
        facts["accuracy_alone"] = not route["built"]
        # The arm alone on the reference runtime of this host, so that what the conditioning costs there is a number.
        facts["alone"] = timed_alone(artifact, samples)
        arms[entry] = facts
        cell.say(f"  {cell.name} {entry}: ONNX {facts['onnx']['sha256'][:12]}; the engine tool of Sprint 3.6 "
                 + ("built an engine" if route["built"] else f"built none ({str(route['said'])[:160]})")
                 + "; the TensorRT binding " + ("built an engine" if facts["tensorrt"]["built"]
                                                else f"built none ({str(facts['tensorrt']['problem'])[:160]})"))
    record = {"schema": EXPORT_SCHEMA, "index": cm.INDEX, "cell": cell.name, "mode": plan["mode"],
              "plan_sha256": plan["sha256"], "seed_of_record": plan["seed_of_record"], "arms": arms,
              "core": {"build": settings["core_build"], "problem": core_problem},
              "note": "each arm was offered once to the engine tool of Sprint 3.6. That tool builds the engine of a "
                      "cusense-artifact/v1 with one input [1, A, K] and the outputs map and presence_logit, and the "
                      "native core has no unit for a history of records: an arm without an engine of the native core "
                      "reports accuracy alone, and no latency of the native core is stated for it. Each arm was timed "
                      "alone on the Python reference, under the label reference_runtime, and an engine that the "
                      "TensorRT binding built was timed alone on the device: what the two arms differ by is what the "
                      "conditioning input costs there",
              "utc": utc_now(), "graded": False}
    write_once(cell.record("export"), record)
    return record


def background_alone(cell):
    """The row of I-06.5 that says what the background alone detects on the allocation full: cited, not scored again."""
    half = cell.study["controls_of"]
    directory = cell.controls
    path = directory / cell.name / "stage_controls.json"
    if not path.is_file():
        raise JobError(f"the accepted job of {cm.CONTROLS_INDEX} is not on this host ({shown(directory)}): its row of the "
                       f"statistic {half['statistic']} is the background-alone row of this step. Name its directory with "
                       "--controls")
    found = [row for row in read_json(path)["rows"]
             if row.get("chain") == sc.CONTROL_CHAIN and (row.get("predictor") or {}).get("statistic") == half["statistic"]
             and dm.arm_name(row["tested_on"], row["support"]) == half["arm"]]
    if len(found) != 1:
        raise JobError(f"{shown(path)} holds {len(found)} rows of the statistic {half['statistic']} on the arm "
                       f"{half['arm']}, and one was expected")
    row = found[0]
    return {"index": cm.CONTROLS_INDEX, "job": shown(directory), "record_sha256": digest(path), "row": row["id"],
            "statistic": half["statistic"], "pattern": cm.SET_RANGE, "summary": row["summary"],
            "operating_point": row["operating_point"],
            "what": "a statistic on the input of the cuSense-like chain that fits no model: what the stored background "
                    "alone detects on the allocation of the sets"}


def stage_score(cell):
    from ocudu_cuda_isac.episodes import context_matrix as evaluator
    from ocudu_cuda_isac.episodes import native_estimate as ne
    from ocudu_cuda_isac.sensing import causal, cusense

    out, plan, study = cell.directory, cell.plan, cell.study
    replay, function, fits, export = (read_json(cell.record(stage)) for stage in ("replay", "function", "fit", "export"))
    table, windows = read_json(out / "split.json"), read_json(out / "windows.json")["windows"]
    point, device, quick = fits["operating_point"], study["score"]["device"], plan["mode"] == "probe"
    conditions = sc.conditions_of(table)
    source_fits, reference, source_dir = reference_fits(cell)
    alone = background_alone(cell)
    moved = set_aside(out / "scores")
    if moved:
        cell.say(f"  {cell.name}: interrupted scores were set aside as {moved.name}")
    begun = time.monotonic()
    group = dm.THRESHOLD_GROUP
    held = {name: causal.read_samples(cell.samples(group, name)) for name in cm.SEEN}
    lines = {name: evaluator.window_lines(held[name].rows, windows, table["set_id"]) for name in cm.SEEN}
    lines[cm.SEEN_SCOPE] = [line for name in cm.SEEN for line in lines[name]]
    scopes = (cm.SEEN_SCOPE,) + cm.SEEN
    wanted = {name: evaluator.expected_windows(table, group, cell.patterns[name]) for name in cm.SEEN}
    wanted[cm.SEEN_SCOPE] = [key for name in cm.SEEN for key in wanted[name]]
    expected = {scope: {"present": len(wanted[scope]) // 2, "absent": len(wanted[scope]) // 2} for scope in scopes}
    inputs = {role: replay["inputs"][role]["sha256"] for role in ROLES}
    produced = sorted(replay["paths"].get(ne.BACKEND, {}))
    producer = {"backend": ne.BACKEND, "path": "+".join(produced), "steps": replay["producer_steps"]}
    runs = [capture["name"] for capture in replay["captures"]]
    history = {"entry": "cusense_window", "spec_sha256": cell.item["spec_sha256"], "slots": cell.item["history"],
               "least": 1}
    shown_point = {key: point[key] for key in ("group", "target", "negatives", "needed", "ranked_at_target")}
    fields = [("template", cm.STAGE), ("normalizer", cm.STAGE), ("weights", cm.STAGE), ("threshold", cm.STAGE)]

    def row_of(arm, scope, seeds, role, budget, operating, labels, note=None):
        names = list(cm.SEEN) if scope == cm.SEEN_SCOPE else [scope]
        row = {"schema": cm.ROW_SCHEMA, "id": cm.row_id(cell.short, arm, scope), "role": role, "cell": cell.name,
               "set": table["set_id"], "group": group, "stage": cm.STAGE, "support": cm.SUPPORT,
               "chain": cm.REFERENCE_CHAIN if role == cm.REFERENCE_LABEL else cm.CHAIN,
               "model": cm.REFERENCE_MODEL if role == cm.REFERENCE_LABEL else cm.MODEL,
               "conditioning": None if role == cm.REFERENCE_LABEL else arm,
               "patterns": {"scope": scope, "names": names, "digests": {name: plan["patterns"][name] for name in names},
                            "held_out": False},
               "history": history, "inputs": inputs, "budget": {"sha256": budget}, "operating_point": operating,
               "producer": producer, "predictor": dm.predictor_record(cm.STAGE, cm.STAGE, fields, deployed=True),
               "seeds": seeds, "summary": dm.summary_of(seeds), "floor": None,
               "cells": cm.cell_ids(cell.name, arm, scope), "runs": runs, "labels": labels}
        if note:
            row["note"] = note
        row["floor"] = cm.floor_record(row, study["floor"])
        return row

    # ---- both arms: every fit on the histories of every seen pattern ----
    scored, registry, rows = {}, [], []
    for fit in fits["fits"]:
        model = causal.Model(causal.open_artifact(out / fit["directory"] / "artifact", fit["artifact_sha256"]), device)
        logits = {name: evaluator.score_arm(model, held[name]) for name in cm.SEEN}
        logits[cm.SEEN_SCOPE] = [value for name in cm.SEEN for value in logits[name]]
        labels = [line["label"] for line in lines[cm.SEEN_SCOPE]]
        threshold = sc.threshold_at(logits[cm.SEEN_SCOPE], labels, point["allowed"], point["target"])
        scored[fit["id"]] = {"fit": fit, "logits": logits, "threshold": threshold}
        write_once(out / "scores" / fit["conditioning"] / f"{fit['label']}.json",
                   {"schema": evaluator.SCORES_SCHEMA, "cell": cell.name, "id": fit["id"], "role": fit["role"],
                    "conditioning": fit["conditioning"], "seed": fit["seed"], "artifact_sha256": fit["artifact_sha256"],
                    "group": group, "threshold": threshold, "frozen_logit": fit["threshold"]["logit"],
                    "patterns": {name: {"windows": [line["window"] for line in lines[name]], "logits": logits[name]}
                                 for name in cm.SEEN}})
        item = {key: fit[key] for key in ("id", "cell", "chain", "model", "conditioning", "role", "trained_on", "support",
                                          "seed", "artifact_sha256", "weights_sha256", "threshold", "budget_sha256",
                                          "samples",
                                          "settings_sha256", "directory", "spec_sha256", "conditioning_sha256", "patterns",
                                          "frozen_utc")}
        exported = export["arms"].get(fit["conditioning"]) or {}
        if exported.get("artifact_sha256") == fit["artifact_sha256"]:
            item["export"] = {key: exported.get(key) for key in ("onnx", "onnx_runtime", "native_core", "tensorrt",
                                                                 "alone", "accuracy_alone", "directory")}
            built = exported.get("tensorrt") or {}
            if built.get("built"):
                item["engine"] = {"sha256": built["sha256"], "onnx_sha256": exported["onnx"]["sha256"],
                                  "library": built["library"], "device": platform.node(), "precision": built["precision"],
                                  "artifact_sha256": fit["artifact_sha256"], "bytes": built["bytes"],
                                  "directory": f"{exported['directory']}/python",
                                  "route": "the TensorRT binding: the native core has no unit for this model"}
        registry.append(item)
    by_episode = {}
    for entry in cm.ENTRIES:
        chosen = sorted((item for item in scored.values() if item["fit"]["conditioning"] == entry
                         and item["fit"]["role"] == "arm"), key=lambda item: item["fit"]["seed"])
        for scope in scopes:
            seeds = []
            for item in chosen:
                fit = item["fit"]
                made, tally = evaluator.seed_entry(fit["seed"], fit["artifact_sha256"], item["threshold"],
                                                   item["logits"][scope], lines[scope], expected[scope], conditions,
                                                   frozen=fit["threshold"]["logit"])
                by_episode[(entry, scope, fit["seed"])] = tally
                seeds.append(made)
            rows.append(row_of(entry, scope, seeds, cm.FAMILY, plan["budget_sha256"], shown_point, []))

    # ---- the reference entry: the CNN of I-06 as it was fitted, on the mean of the records of the same windows ----
    reference_point = {key: source_fits["operating_point"][key] for key in ("group", "target", "negatives", "needed",
                                                                            "ranked_at_target")}
    against, reference_seeds = {}, {scope: [] for scope in scopes}
    for fit in reference:
        model = cusense.Model(cusense.open_artifact(source_dir / fit["directory"] / "artifact", fit["artifact_sha256"]),
                              device)
        logits = {name: evaluator.score_reference(model, held[name]) for name in cm.SEEN}
        logits[cm.SEEN_SCOPE] = [value for name in cm.SEEN for value in logits[name]]
        frozen = evaluator.frozen_threshold(fit["threshold"])
        for scope in scopes:
            made, _ = evaluator.seed_entry(fit["seed"], fit["artifact_sha256"], frozen, logits[scope], lines[scope],
                                           expected[scope], conditions)
            made["accepted_stream"] = evaluator.accepted_stream(logits[scope], lines[scope], frozen["logit"],
                                                                expected[scope])
            reference_seeds[scope].append(made)
        write_once(out / "scores" / cm.REFERENCE_LABEL / f"seed-{fit['seed']}.json",
                   {"schema": evaluator.SCORES_SCHEMA, "cell": cell.name, "id": fit["id"], "role": cm.REFERENCE_LABEL,
                    "seed": fit["seed"], "artifact_sha256": fit["artifact_sha256"], "group": group, "threshold": frozen,
                    "patterns": {name: {"windows": [line["window"] for line in lines[name]], "logits": logits[name]}
                                 for name in cm.SEEN}})
        # Beside it, what the job of I-06 scored on the same windows of the allocation full: recorded, never graded.
        kept = source_dir / "scores" / cm.REFERENCE_CHAIN / cm.REFERENCE_ARM / f"seed-{fit['seed']}.json"
        if kept.is_file():
            theirs = read_json(kept)["tested"].get(cm.REFERENCE_ARM) or {}
            known = dict(zip(theirs.get("windows") or [], theirs.get("logits") or []))
            gaps = [abs(value - known[line["window"].split("/", 1)[1]]) for value, line in
                    zip(logits[cm.SET_RANGE], lines[cm.SET_RANGE])
                    if line["accepted"] == "ok" and line["window"].split("/", 1)[1] in known]
            against[str(fit["seed"])] = {"windows": len(gaps), "largest_logit_difference": max(gaps) if gaps else None}
    for scope in scopes:
        rows.append(row_of(cm.REFERENCE_LABEL, scope, reference_seeds[scope], cm.REFERENCE_LABEL,
                           reference[0]["budget_sha256"], reference_point, [cm.REFERENCE_LABEL],
                           note="the cuSense-like CNN of I-06 as it was fitted, at its frozen threshold, on the coherent "
                                "mean of the records that each window holds: what a model fitted on one allocation does "
                                "when the scheduler changes it. It is an arm of no pair"))

    # ---- the floors, the pairs and the spread of a fit ----
    blocked = cm.blocked_of(rows)
    barred = [item["row"] for item in blocked]
    sampling = plan["protocol"]["resampling"]
    spread_arm = plan["spread"]["arm"]
    again = [item for item in scored.values() if item["fit"]["role"] == "spread"]
    first = [item for item in scored.values() if item["fit"]["role"] == "arm" and item["fit"]["conditioning"] == spread_arm
             and item["fit"]["seed"] == plan["spread"]["seed"]]
    spread = {}
    if len(again) == 1 and len(first) == 1:
        for scope in scopes:
            spread[scope] = sc.spread_of_two(
                {"logits": first[0]["logits"][scope], "threshold": first[0]["threshold"]["logit"]},
                {"logits": again[0]["logits"][scope], "threshold": again[0]["threshold"]["logit"]},
                [line["episode"] for line in lines[scope]], [line["label"] for line in lines[scope]], sampling["seed"],
                sampling["count"])
            # Two fits of one seed on one CPU are one fit. A CUDA device does not promise the last bit.
            spread[scope]["weights_equal"] = first[0]["fit"]["weights_sha256"] == again[0]["fit"]["weights_sha256"]
    by_id = {row["id"]: row for row in rows}

    def coverage_of(scope):
        # A window is named by its entry, its member and its period, so the patterns are joined one by one.
        parts = [dm.coverage(lines[name], lines[name], wanted[name])
                 for name in (cm.SEEN if scope == cm.SEEN_SCOPE else (scope,))]
        made = {key: sum(part[key] for part in parts) for key in ("paired", "of", "first_only", "second_only", "neither")}
        return dict(made, fraction=made["paired"] / made["of"] if made["of"] else None)
    pairs = []
    for row, control, key in cm.pairs_of(rows, barred):
        scope = by_id[row]["patterns"]["scope"]
        differences = [dict(sc.paired_difference(by_episode[(by_id[row]["conditioning"], scope, seed)],
                                                 by_episode[(by_id[control]["conditioning"], scope, seed)],
                                                 sampling["seed"], sampling["count"]), fit_seed=seed)
                       for seed in plan["seeds"]]
        value = (spread.get(scope) or {}).get("paired", {}).get("difference")
        pairs.append({"family": cm.FAMILY, "row": row, "control": control, "varies": key, "scope": scope,
                      "cells": by_id[row]["cells"], "coverage": coverage_of(scope),
                      "differences": differences,
                      "spread_of_a_fit": None if value is None else abs(value),
                      "exceeds_spread": cm.exceeds_spread(differences, None if value is None else abs(value))})
    pairs_of_group = cell.item["pairs"]
    matrix_record = {
        "schema": cm.MATRIX_SCHEMA, "index": cm.INDEX, "selector": cm.SELECTOR, "cell": cell.name, "mode": plan["mode"],
        "plan_sha256": plan["sha256"], "set": replay["set"], "group": group, "graded": False, "quick": quick,
        "operating_point": point,
        "patterns": {name: {"record": record, "sha256": record["sha256"],
                            "eligible": {where: cm.eligible_counts(record, pairs_of_group[where]) for where in ws.GROUPS},
                            "replayed": {role: replay["samples"][role][name] for role in ROLES} if name in cm.SEEN else
                            {cm.FIXTURE_GROUP: {key: function["patterns"][name][key]
                                                for key in ("records", "histories", "eligible", "by_records", "accepted",
                                                            "decodes", "placement", "gaps_ms")}}}
                     for name, record in cell.patterns.items()},
        "inputs": {replay["inputs"][role]["sha256"]: replay["inputs"][role] for role in ROLES},
        "decodes": {"seen": replay["decodes"], "held_out_on_the_fixture": function["decodes"]},
        "placement": {"seen": replay["placement"], "held_out_on_the_fixture": function["placement"]},
        "held_out_entries_read": 0, "rows": rows, "blocked": blocked, "pairs": pairs, "spread": spread,
        "floor": dict(study["floor"]), "background_alone": alone,
        "reference": {"index": cm.SOURCE_INDEX, "job": shown(cell.source[0]), "plan_sha256": cell.source[1]["sha256"],
                      "artifacts": {str(fit["seed"]): fit["artifact_sha256"] for fit in reference},
                      "against_its_own_scores_on_full": against},
        "export": {entry: {key: found.get(key) for key in ("accuracy_alone", "engine_built", "native_core", "tensorrt",
                                                           "alone")} for entry, found in export["arms"].items()},
        "service_us": replay["service_us"],
        "seconds": {"score": time.monotonic() - begun, "replay": replay["seconds"]["stage"]},
        "note": "every count is that of the validation windows on which the thresholds of this matrix were frozen, "
                "under the seen patterns: the matrix describes the build and is no result. The held-out patterns were "
                "replayed on the reference pair of I-02 alone, and the held-out entries are read under the frozen "
                "protocol"}
    matrix_record["counts"] = cm.check_matrix(matrix_record)
    listing = {"schema": dm.REGISTRY_SCHEMA, "index": cm.INDEX, "cell": cell.name, "mode": plan["mode"],
               "plan_sha256": plan["sha256"], "seed_of_record": plan["seed_of_record"], "artifacts": registry}
    listing["counts"] = cm.check_registry(listing)
    write_once(out / REGISTRY_FILE, listing)
    write_once(cell.record("score"), matrix_record)
    return matrix_record


RUNNERS = {"grants": stage_grants, "replay": stage_replay, "function": stage_function, "fit": stage_fit,
           "export": stage_export, "score": stage_score}


def run(plan, study, protocol, job, host_held=False, references=None, only_cells=None, only_stages=None, say=print,
        source=None, controls=None, runners=None):
    """Run or resume a job. Returns 0 when every stage of every cell asked for has its record.

    A stage of the job itself is launched under the recorded approval of its cost (rule 8 of the
    testing page), read before anything is written. A quick job measures the cost and asks for
    none, and a job whose every stage asked for has its record launches nothing and asks for none.
    runners replaces the runner of a stage, for a test that holds no receiver.
    """
    job = Path(job)
    stages = [stage for stage in STAGES if only_stages is None or stage in only_stages]
    names = [name for name in plan["cells"] if only_cells is None or name in only_cells]
    if plan["mode"] == "context" and any(not (job / name / RECORDS[stage]).is_file() for name in names for stage in stages):
        approval = check_approval(plan)
        say(f"context_matrix: the cost of this job was approved by {approval['approved_by']} at {approval['utc']}: about "
            f"{approval['cost']['hours']:.1f} h ({APPROVAL})")
    kept = source_of(study, source)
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
    chosen = dict(RUNNERS, **(runners or {}))
    with Host(job.name, host_held, job / f"lock-{utc_now().replace(':', '')}.log"):
        for name in names:
            cell = Cell(plan, study, protocol, name, job, references, say, kept, controls_dir(study, controls))
            for stage in stages:
                if cell.record(stage).is_file():
                    say(f"context_matrix: {name} {stage}: done ({shown(cell.record(stage))})")
                    continue
                earlier = [before for before in STAGES[:STAGES.index(stage)] if not cell.record(before).is_file()]
                if earlier:
                    raise JobError(f"{name}: the stage {stage} needs the record of the stage {earlier[0]} first")
                say(f"context_matrix: {name} {stage}: started {utc_now()}")
                begun = time.monotonic()
                chosen[stage](cell)
                say(f"context_matrix: {name} {stage}: finished in {time.monotonic() - begun:.0f} s")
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
    parser.add_argument("command", choices=("plan", "patterns", "approve", "run", "status"))
    parser.add_argument("--study", type=Path, help=f"the declared study (default: {STUDY})")
    parser.add_argument("--job", type=Path, help="the job directory (default: results/runs/i14-context-<plan hash>)")
    parser.add_argument("--probe", action="store_true", help="the smallest instance: a few entries, a few epochs, one seed")
    parser.add_argument("--cell", action="append", choices=tuple(cm.CELL_SHORT), help="only this cell (repeatable)")
    parser.add_argument("--stage", action="append", choices=STAGES, help="only this stage (repeatable)")
    parser.add_argument("--reference-entry", action="append", default=[], metavar="CELL=DIR",
                        help="the accepted reference entry of I-02 that binds the transmit grids of a cell")
    parser.add_argument("--source", type=Path, help=f"the directory of the accepted job of {cm.SOURCE_INDEX}")
    parser.add_argument("--controls", type=Path, help=f"the directory of the accepted job of {cm.CONTROLS_INDEX}")
    parser.add_argument("--host-held", action="store_true", help="the caller holds the host by rule G5 already")
    parser.add_argument("--check", action="store_true", help="patterns: compare the files with the study, write nothing")
    parser.add_argument("--cost", type=Path, help="approve: cost.json of make check-i14, written on this host")
    parser.add_argument("--by", help="approve: who approves")
    parser.add_argument("--note", help="approve: a note to keep with the approval")
    args = parser.parse_args(argv)
    try:
        if args.command == "patterns":
            study = cm.check_study(read_json(args.study or ROOT / STUDY))
            made = write_patterns(study, check=args.check)
            for name, found in made:
                print(f"  {PATTERNS_DIR}/{name}.json: {found}")
            wrong = [name for name, found in made if found in ("differs", "missing")]
            print("context_matrix: " + (f"{len(wrong)} pattern record(s) are not those of the study: a changed pattern is "
                                        "another record, and its file is removed by hand first" if wrong else
                                        f"the {len(made)} pattern records of the study are in the tree"))
            return 1 if wrong else 0
        references = dict(item.split("=", 1) for item in args.reference_entry)
        plan, study, protocol = resolve(args.study, args.probe)
        job = args.job or default_job(plan)
        if args.command == "plan":
            absent = describe(plan, job)
            directory, kept = source_of(study, args.source)
            print(f"  job of {cm.SOURCE_INDEX}: " + ("on this host" if kept else "not on this host") + f" ({shown(directory)})")
            half = controls_dir(study, args.controls)
            print(f"  job of {cm.CONTROLS_INDEX}: " + ("on this host" if (half / "job.json").is_file() else
                                                       "not on this host") + f" ({shown(half)})")
            approval = read_approval()
            bound = approval is not None and approval.get("binding_sha256") == binding_of(plan)
            print("  approval: " + ("a quick job asks for none" if args.probe else
                                    f"by {approval['approved_by']} at {approval['utc']}" if bound else
                                    f"none that binds this study ({APPROVAL}): run needs one unless every stage has its "
                                    "record"))
            print(f"context_matrix: the plan resolves; {absent} set(s) are not traced on this host; nothing was launched "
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
            print("context_matrix: the job is " + ("complete" if complete(plan, job) else "not complete"))
            return 0 if complete(plan, job) else 1
        status = run(plan, study, protocol, job, args.host_held, references, args.cell, args.stage, source=args.source,
                     controls=args.controls)
        print(f"context_matrix: the job in {shown(job)} is " + ("complete" if status == 0 else "not complete: stages remain"))
        return status
    except (JobError, dm.DomainError, ws.WorkshopError, ValueError, OSError) as error:
        print(f"context_matrix: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
