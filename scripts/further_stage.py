#!/usr/bin/env python3
"""The job of workshop step I-09: the six further sensing sources, staged and offline (selector channel_sources).

A lean pass of Sprint 6.9 behind the source srs of I-07. The sources ssb, pdsch_dmrs, pdcch_dmrs,
pucch_dmrs, csi_rs and prs are written by the generators of the pinned source, through the native
tool source_fixture of the adapter, and replayed offline and in Python on the training and the
validation entries of the sets ws_sources_20 and ws_sources_100. The job launches no receiver and
no work on a device.

One stage for each cell, then three for each source at each cell, each of which ends with one
record, is never run twice and overwrites nothing:

  fixture   source_fixture writes the transmit grid of every occasion of a source with the
            generator of the pin; for pucch_dmrs the receiver of the pin proves the reference on
            the unity channel. Each grid is bound by hash: its mask against the source module
            and the cell profile, its values against the second implementation. A source that
            the pin or the default entry cannot supply is blocked here, with its reason
                                                                           <cell>/fixture.json
  replay    for every occasion of both open groups: the received elements, the stored channel
            times the reference plus the noise of the set, stored as complex bf16, and the least
            squares on the reference                             <cell>/<source>/replay.json
  chain     the delay-Doppler chain with the window mean removed over eight occasions, fitted on
            the training windows and thresholded on the validation negatives, and the oracle on
            the stored channel                                    <cell>/<source>/chain.json
  row       the row of the source, the row of the chain and the oracle row
                                                                    <cell>/<source>/row.json

The sources are built in the order of the card, each at demo_20mhz and then at ota_100mhz, so
that a day that is lost costs the last source at the second cell and no source whole. When every
source has its row at both cells the job writes source_matrix.json, source_chains.json and
registry.json.

    python scripts/further_stage.py plan                      what the job would run; launches nothing
    python scripts/further_stage.py run --cost FILE           run or resume the job
    python scripts/further_stage.py status

The quick check of the step, make check-i09, runs the smallest instance of this job with --probe
inside its run directory and writes cost.json. The job starts with that record. It reads training
and validation entries only, holds the host by rule G5 of the guard while it runs, and it is in
no gate: make accept-i09 reads what it left.
"""

import argparse
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ocudu_cuda_isac.evaluation import domain_matrix as dm  # noqa: E402
from ocudu_cuda_isac.evaluation import further_sources as fs  # noqa: E402
from ocudu_cuda_isac.evaluation import stage_controls as sc  # noqa: E402
from ocudu_cuda_isac.evaluation import workshop as ws  # noqa: E402
import source_stage as base  # noqa: E402
from source_stage import Host, JobError, digest, printable, read_json, set_aside, shown, utc_now, write_once  # noqa: E402

STUDY = "experiments/infocom_ws/sources/further.json"
JOB_SCHEMA = "ws-further-sources-job/v1"
COST_SCHEMA = "further-sources-cost/v1"
FIXTURE_FILE = "fixture.json"
SOURCE_STAGES = ("replay", "chain", "row")
RECORDS = {"replay": "replay.json", "chain": "chain.json", "row": "row.json"}
MATRIX_FILE, CHAINS_FILE, REGISTRY_FILE, ENTRIES_FILE = "source_matrix.json", "source_chains.json", "registry.json", "entries.json"
ROLES = ws.OPEN_GROUPS
TOOL = "sources/source_fixture"
# The statuses with which source_fixture refuses an entry or fails in a generator: a blocked source, with its reason.
TOOL_REFUSED = (1, 2, 3)

launch = base.launch


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_tool(build):
    """source_fixture of a verified adapter build: (path, facts of the build)."""
    import native_adapter

    build = Path(build)
    try:
        receipt = native_adapter.verified_receipt(build)
    except native_adapter.AdapterError as error:
        raise JobError(f"the adapter build {shown(build)} is not usable: {error} Rebuild it: make adapter-build") from None
    tool = build / TOOL
    if not tool.is_file():
        raise JobError(f"the adapter build holds no {TOOL}: it was built before the step added "
                       "native/ocudu_adapter/sources. Rebuild it: make adapter-build")
    return tool, {"build": shown(build), "receipt_completed_utc": receipt.get("completed_utc"),
                  "ocudu_build": receipt.get("ocudu_build"), "tests_run": receipt.get("tests_run"),
                  "sources": {name: value for name, value in sorted(receipt["sources"].items())
                              if name.startswith("native/ocudu_adapter/sources/")}}


# ---------------------------------------------------------------- the plan
def resolve(study_path=None, probe=False):
    """Everything the job is made of, resolved and hashed, before anything is launched. Returns (plan, study, protocol)."""
    from ocudu_cuda_isac.episodes import cell as cells
    from ocudu_cuda_isac.episodes import further_sources as evaluator
    from ocudu_cuda_isac.sensing import features
    from ocudu_cuda_isac.sensing.sources import further

    study_path = Path(study_path or ROOT / STUDY)
    study = fs.check_study(read_json(study_path))
    replay = study["replay"]
    protocol = ws.load_json(ROOT / replay["records"] / ws.PROTOCOL_FILE)
    budget_of = study["chain"]["budget_of"]
    budget = dict(read_json(ROOT / budget_of["study"])["budget"][budget_of["chain"]])
    if probe:
        budget["min_per_class"] = study["probe"]["min_per_class"]
    occasions = study["window"]["occasions"]
    made = {}
    for cell, chosen in study["cells"].items():
        profile = cells.load(cell)
        config = read_json(ROOT / chosen["config"])
        if config["set_id"] != chosen["set"] or config["cell"] != cell or config["kind"] != "sources" \
                or sorted(config["sources"]) != sorted(fs.SOURCES):
            raise JobError(f"{chosen['config']} is not the set {chosen['set']} of the six further sources of the cell {cell}")
        if config["windows"]["periods"] != occasions or config["windows"]["stride_periods"] != occasions:
            raise JobError(f"the set {chosen['set']} cuts windows of {config['windows']['periods']} occasions, and the "
                           f"study declares {occasions} without overlap")
        directory = ROOT / replay["data_root"] / chosen["set"]
        traced = (directory / "manifest.json").is_file()
        sources = {}
        for source in fs.SOURCES:
            entry = profile["sources"][source]
            if entry["slot"] not in config["trace"]["slots"]:
                raise JobError(f"the set {chosen['set']} is traced on the slots {config['trace']['slots']}, and the "
                               f"occasion of {source} at {cell} lies in slot {entry['slot']}")
            try:
                elements = further.mask(source, entry["configuration"], profile["carrier"]["grid_size_rb"])
                found = fs.facts_of(profile, source, elements)
                view = fs.view_of(profile, source, study)
                planes = fs.planes_of(profile, source, study)
                specs = {stage: evaluator.spec_of(cell, source, profile, view, study["chain"], occasions, stage)
                         for stage in (fs.READ_STAGE, fs.ORACLE_STAGE)}
                slots = evaluator.occasion_slots(profile, source)
            except (further.SourceError, fs.FurtherSourcesError, evaluator.SourceStageError) as error:
                raise JobError(f"{source} at {cell}: {error}") from None
            sources[source] = {
                "source": source, "link_direction": entry["link_direction"], "observed_at": entry["observed_at"],
                "slot": entry["slot"], "slots_of_a_frame": slots, "planes": planes,
                "mask_sha256": cells.mask_sha256(entry), "mask_of_the_source_module": further.mask_sha256(elements),
                "segments": entry["segments"], "band": fs.band_of(profile, source, found),
                "cadence": fs.cadence_of(profile, source, found, occasions),
                "resolution": fs.resolution_of(found, occasions), "view": view,
                "evidence": fs.evidence_of(planes, found["pilots_per_occasion"]), "specs": specs,
                "spec_sha256": {stage: features.spec_sha256(spec) for stage, spec in specs.items()}}
        made[cell] = {"cell": cell, "short": fs.CELL_SHORT[cell], "set": chosen["set"], "set_dir": shown(directory),
                      "set_manifest_sha256": digest(directory / "manifest.json") if traced else None,
                      "set_config_sha256": digest(ROOT / chosen["config"]), "profile_sha256": cells.profile_sha256(profile),
                      "periods": config["trace"]["periods"], "tdd_period_slots": len(profile["tdd"]["pattern"]),
                      "sources": sources}
    plan = {"schema": JOB_SCHEMA, "index": fs.INDEX, "mode": "probe" if probe else "job", "family": fs.FAMILY,
            "sources": list(fs.SOURCES),
            "study": {"path": shown(study_path), "sha256": digest(study_path)},
            "protocol": {"protocol": protocol["protocol"], "version": protocol["version"], "status": protocol["status"]},
            "group": dm.THRESHOLD_GROUP, "take": study["probe"]["entries"] if probe else None,
            "entries_per_part": replay["entries_per_part"], "quantization": replay["quantization"],
            "window": {"occasions": occasions}, "targets": study["targets"], "budget": budget,
            "budget_sha256": fs.sha256_of({"chain": budget_of["chain"], "budget": budget, "window": study["window"],
                                           "static": study["chain"]["static"]}),
            "cells": made}
    plan["sha256"] = fs.sha256_of(plan)
    return plan, study, protocol


def default_job(plan):
    return ROOT / "results" / "runs" / f"i09-sources-{plan['sha256'][:16]}"


def binding_of(plan):
    """What a cost binds of a plan: the study and its sets by their configurations, and nothing of a host."""
    return fs.sha256_of({"index": plan["index"], "study_sha256": plan["study"]["sha256"],
                         "cells": {name: {key: item[key] for key in ("set", "set_config_sha256", "profile_sha256")}
                                   for name, item in plan["cells"].items()}})


def describe(plan, job, say=print):
    """What the job would run, as lines. Returns the number of sets that are not traced on this host."""
    say(f"further_stage: plan {plan['sha256'][:16]}, mode {plan['mode']}, study {plan['study']['path']} "
        f"{plan['study']['sha256'][:16]}, protocol {plan['protocol']['protocol']} version {plan['protocol']['version']} "
        f"({plan['protocol']['status']})")
    absent = 0
    for cell, item in plan["cells"].items():
        absent += item["set_manifest_sha256"] is None
        say(f"  {cell}: set {item['set']} "
            + (f"{item['set_manifest_sha256'][:16]} at {item['set_dir']}" if item["set_manifest_sha256"] else
               f"is not traced on this host ({item['set_dir']})"))
        for source in plan["sources"]:
            found = item["sources"][source]
            band, view, resolution = found["band"], found["view"], found["resolution"]
            say(f"    {source}: slot {found['slot']} of a period, {band['pilots_per_occasion']} pilots on symbols "
                f"{band['symbols']}, {band['blocks']} of {band['grid_blocks']} blocks, {band['occupied_hz'] / 1e6:.2f} MHz, "
                f"delay bin {resolution['delay_bin_ns']:.1f} ns, unambiguous delay "
                f"{resolution['unambiguous_delay_us']:.2f} us, {len(found['planes'])} plane(s), mask "
                f"{found['mask_sha256'][:16]}; the chain reads {view['signal']} on symbols {view['symbols']}, "
                f"{view['count']} pilots at step {view['step']} ({view['elements']} of {view['of']} elements)")
    window = plan["window"]["occasions"]
    first = plan["cells"][next(iter(plan["cells"]))]["sources"][plan["sources"][0]]["cadence"]
    say(f"  one occasion per {1e3 * first['occasion_period_s']:g} ms; a window of {window} occasions spans "
        f"{1e3 * first['window']['span_s']:g} ms; parts of {plan['entries_per_part']} entries; the received grid is "
        f"stored as {plan['quantization']}"
        + ("" if plan["take"] is None else f"; a quick job on {plan['take']['training']} training and "
                                           f"{plan['take']['validation']} validation entries of each set"))
    say("  order: " + ", ".join(plan["sources"]) + ", each at " + " and then at ".join(plan["cells"]))
    say(f"  job directory: {shown(job)}" + (" (exists)" if Path(job).exists() else " (new)"))
    return absent


# ---------------------------------------------------------------- the cost
def check_cost(plan, cost):
    if not isinstance(cost, dict) or cost.get("schema") != COST_SCHEMA:
        raise JobError(f"the cost is no {COST_SCHEMA} record: it is cost.json of make check-i09")
    if (cost.get("job") or {}).get("binding_sha256") != binding_of(plan):
        raise JobError(f"the cost was written for the study {str((cost.get('job') or {}).get('binding_sha256'))[:16]}, and "
                       f"the tree holds {binding_of(plan)[:16]}: write the cost of this tree first, with make check-i09")
    return cost


def check_start(plan, study, cost, approved_by=None, say=print):
    """May the job start? It names the cost of the quick check, and above the bound of the study who approved it."""
    check_cost(plan, cost)
    bound = study["cost"]["approval_above"]
    say(f"further_stage: the quick check wrote about {60 * cost['hours']:.1f} min and {cost['bytes'] / 1e9:.2f} GB for this "
        f"job on {cost.get('host')} ({cost['rule']})")
    if cost["hours"] <= bound["hours"] and cost["bytes"] <= bound["bytes"]:
        say(f"  below {bound['hours']:g} h and {bound['bytes'] / 1e9:g} GB: the job asks for no approval")
        return None
    if not isinstance(approved_by, str) or not approved_by.strip() or not approved_by.isascii():
        raise JobError(f"the cost of this job lies above {bound['hours']:g} h or {bound['bytes'] / 1e9:g} GB: review it, "
                       "then start the job with --approved-by NAME")
    say(f"  above the bound of the study: approved by {approved_by.strip()}")
    return approved_by.strip()


def cost_of(probe_plan, probe_job, plan, protocol, study):
    """What the job costs on this host, from a finished quick job: the further-sources-cost/v1 record.

    The job launches no receiver. Its replay grows with the occasions of a source and its chain
    with the windows; both rates are those of the quick job of this tree, as one process. The
    entries of the job are counted from the sets, of which no array is opened.
    """
    from ocudu_cuda_isac.episodes import further_sources as evaluator

    cells, hours, total = {}, 0.0, 0
    for name, item in plan["cells"].items():
        if item["set_manifest_sha256"] is None:
            raise JobError(f"the set {item['set']} is not traced on this host: its entries cannot be counted")
        rows, _ = evaluator.table_of(ROOT / item["set_dir"], protocol)
        occasions = 2 * sum(row["periods"] for row in rows)
        sources, seconds, size = {}, 0.0, 0
        for source in plan["sources"]:
            replay = read_json(Path(probe_job) / name / source / RECORDS["replay"])
            chain = read_json(Path(probe_job) / name / source / RECORDS["chain"])
            if replay["state"] != "replayed":
                sources[source] = {"state": replay["state"], "seconds": 0.0, "bytes": 0}
                continue
            measured = max(sum(replay["occasions"][role]["replayed"] for role in ROLES), 1)
            per_occasion = replay["seconds"] / measured
            per_window = chain["seconds"]["windows"] / max(chain["seconds"]["occasions"], 1)
            per_byte = sum(replay["bytes"].values()) / measured
            here = occasions * (per_occasion + per_window) + chain["seconds"]["fit"]
            sources[source] = {"state": "replayed", "seconds": here, "bytes": int(per_byte * occasions),
                               "measured": {"occasions": measured, "replay_seconds_per_occasion": per_occasion,
                                            "window_seconds_per_occasion": per_window,
                                            "fit_seconds": chain["seconds"]["fit"], "bytes_per_occasion": per_byte}}
            seconds += here
            size += sources[source]["bytes"]
        cells[name] = {"entries": len(rows), "occasions_per_source": occasions, "hours": seconds / 3600.0, "bytes": size,
                       "sources": sources}
        hours += seconds / 3600.0
        total += size
    bound = study["cost"]["approval_above"]
    return {"schema": COST_SCHEMA, "index": plan["index"], "host": platform.node(), "utc": utc_now(),
            "job": {"plan_sha256": plan["sha256"], "binding_sha256": binding_of(plan)},
            "measured_by": {"plan_sha256": probe_plan["sha256"], "job": shown(probe_job), "processes": 1},
            "hours": hours, "bytes": total, "cells": cells, "approval_above": dict(bound),
            "needs_approval": hours > bound["hours"] or total > bound["bytes"],
            "rule": "for each source at each cell: its occasions times the time of an occasion in the replay and in the "
                    "windows of the chain, plus the time of one fit, each measured by the quick job of this tree as one "
                    "process on this host; the first read of a set from a disk is slower than the quick job saw. An "
                    "estimate, and no expectation of a gate"}


# ---------------------------------------------------------------- one cell of a job
class Cell:
    """What the stages of one cell share."""

    def __init__(self, plan, study, protocol, name, job, say):
        from ocudu_cuda_isac.episodes import cell as cells

        self.plan, self.study, self.protocol, self.name = plan, study, protocol, name
        self.item, self.directory, self.say = plan["cells"][name], Path(job) / name, say
        self.short, self.quick = self.item["short"], plan["mode"] == "probe"
        self.profile = cells.load(name)
        self._rows = None

    def record(self, source, stage):
        return self.directory / source / RECORDS[stage]

    def fixture(self, source):
        return read_json(self.directory / FIXTURE_FILE)["sources"][source]

    def rows(self):
        """The entries of both open groups, as an earlier start of this job wrote them or as the set gives them."""
        from ocudu_cuda_isac.episodes import further_sources as evaluator

        if self._rows is None:
            if self.item["set_manifest_sha256"] is None:
                raise JobError(f"the set {self.item['set']} is not traced on this host ({self.item['set_dir']})")
            try:
                rows, manifest = evaluator.table_of(ROOT / self.item["set_dir"], self.protocol, self.plan["take"])
            except evaluator.SourceStageError as error:
                raise JobError(f"{self.name}: {error}") from None
            path = self.directory / ENTRIES_FILE
            if not path.exists():
                write_once(path, {"set_id": manifest["set_id"], "set_manifest_sha256": self.item["set_manifest_sha256"],
                                  "take": self.plan["take"], "entries": rows})
            elif read_json(path)["entries"] != rows:
                raise JobError(f"{self.name}: the set gives other entries than an earlier start of this job wrote to "
                               f"{shown(path)}")
            self._rows = rows
        return self._rows


def stage_fixture(cell):
    """The transmit grids of the six sources at one cell. A source that cannot be supplied is blocked, with its reason."""
    from ocudu_cuda_isac.episodes import further_sources as evaluator

    tool, build = find_tool(ROOT / cell.study["replay"]["adapter_build"])
    moved = set_aside(cell.directory / "fixture")
    if moved:
        cell.say(f"  {cell.name} fixture: an interrupted attempt was set aside as {moved.name}")
    sources = {}
    for source in cell.plan["sources"]:
        where = cell.directory / "fixture" / source
        where.mkdir(parents=True)
        try:
            evaluator.write_json(where / "config.json", evaluator.fixture_config(cell.profile, source))
        except evaluator.SourceStageError as error:
            sources[source] = {"state": "blocked", "reason": f"the default entry of {cell.name} cannot supply it: {error}"}
            continue
        status, last = launch([tool, "--config", where / "config.json", "--output-dir", where], where / "tool.log",
                              cell.study["replay"]["timeout_s"])
        if status != 0 and (status not in TOOL_REFUSED or not last):
            raise JobError(f"{cell.name} {source}: source_fixture ended with status {status}: {last} "
                           f"({shown(where / 'tool.log')})")
        if status != 0 and not (where / evaluator.NATIVE_REPORT).is_file():
            sources[source] = {"state": "blocked", "tool_status": status,
                               "reason": f"the generator of the pin did not supply it: {printable(last)}"}
            cell.say(f"  {cell.name} fixture {source}: blocked: {sources[source]['reason']}")
            continue
        try:
            fixture = evaluator.bind_fixture(where, cell.profile, source)
        except evaluator.SourceStageError as error:
            sources[source] = {"state": "blocked", "tool_status": status,
                               "reason": f"the fixture is refused before anything is replayed: {printable(str(error))}"}
            cell.say(f"  {cell.name} fixture {source}: blocked: {sources[source]['reason']}")
            continue
        sources[source] = {"state": "bound", "reason": None, "tool_status": status, "fixture": fixture}
        cell.say(f"  {cell.name} fixture {source}: {fixture['mask']['elements']} elements, mask "
                 f"{fixture['mask']['sha256'][:16]}, {len(fixture['x'])} occasion(s) of a frame, 0 values differ from "
                 "the source module" + ("" if fixture["proof"] is None else
                                        "; the receiver of the pin returns one on the unity channel within "
                                        f"{fixture['proof']['largest_difference_to_one']:.2g}"))
    write_once(cell.directory / FIXTURE_FILE, {"schema": "further-sources-fixture-stage/v1", "cell": cell.name,
                                               "sources": sources, "tool": {"path": shown(tool), "sha256": digest(tool)},
                                               "adapter": build, "utc": utc_now()})


def reference_of(cell, source):
    from ocudu_cuda_isac.episodes import further_sources as evaluator

    try:
        return evaluator.Reference(cell.fixture(source)["fixture"], cell.profile)
    except evaluator.SourceStageError as error:
        raise JobError(f"{cell.name} {source}: {error}") from None


def chunks(rows, role, size):
    listed = [row for row in rows if row["group"] == role]
    return [listed[first:first + size] for first in range(0, len(listed), size)]


def stage_replay(cell, source):
    from ocudu_cuda_isac.episodes import further_sources as evaluator

    out, found = cell.directory / source, cell.fixture(source)
    if found["state"] != "bound":
        write_once(cell.record(source, "replay"), {"schema": "further-source-replay/v1", "index": fs.INDEX,
                                                   "cell": cell.name, "source": source, "state": "blocked",
                                                   "reason": found["reason"], "utc": utc_now()})
        cell.say(f"  {cell.name} {source} replay: blocked: {found['reason']}")
        return
    rows, item = cell.rows(), cell.item["sources"][source]
    reference, planes = reference_of(cell, source), item["planes"]
    started, parts = time.monotonic(), []
    for role in ROLES:
        for index, chunk in enumerate(chunks(rows, role, cell.plan["entries_per_part"])):
            name = f"{role}-{index:03d}"
            where = out / "replay" / name
            if (where / evaluator.PART_FILE).is_file():
                parts.append(read_json(where / evaluator.PART_FILE))
                continue
            moved = set_aside(where)
            if moved:
                cell.say(f"  {cell.name} {source} {name}: an interrupted attempt was set aside as {moved.name}")
            begun = time.monotonic()
            try:
                part = evaluator.replay_part(chunk, reference, planes, cell.item["tdd_period_slots"], where)
            except (evaluator.SourceStageError, OSError, ValueError) as error:
                raise JobError(f"{cell.name} {source} {name}: {error}") from None
            part.update(name=name, role=role, seconds=time.monotonic() - begun)
            write_once(where / evaluator.PART_FILE, part)
            parts.append(part)
    occasions = {role: {"of": 2 * sum(row["periods"] for row in rows if row["group"] == role),
                        "replayed": sum(part["occasions"] for part in parts if part["role"] == role)} for role in ROLES}
    try:
        flat = evaluator.flat_recovery(reference, planes, [complex(0.5, -0.25), complex(-0.125, 0.75), complex(1.0, 0.5),
                                                           complex(0.25, 0.25)][:max(planes) + 1])
    except evaluator.SourceStageError as error:
        raise JobError(f"{cell.name} {source}: {error}") from None
    record = {
        "schema": "further-source-replay/v1", "index": fs.INDEX, "cell": cell.name, "source": source, "state": "replayed",
        "reason": None, "set": cell.item["set"], "set_manifest_sha256": cell.item["set_manifest_sha256"],
        "mode": cell.plan["mode"], "protocol": cell.plan["protocol"], "groups": list(ROLES),
        "entries": {role: sum(row["group"] == role for row in rows) for role in ROLES},
        "conditions": {role: sorted({row["condition"]["index"] for row in rows if row["group"] == role}) for role in ROLES},
        "occasions": occasions, "planes": planes, "pilots": len(reference.elements),
        "quantization": cell.plan["quantization"],
        "rule": "Y = bf16(single(g (H X + W))) on the reference elements, with H the stored channel of the plane, X the "
                "transmit grid that the generator of the pin wrote, W the noise of the set and g the grid gain of the "
                "entry; then H = Y conj(X) / |X|^2: the array forms of the accepted channel application and of the "
                "accepted pilot least squares",
        "parts": [{key: part[key] for key in ("name", "role", "episodes", "occasions", "shape", "files", "seconds")}
                  for part in parts],
        "fidelity": evaluator.merge_fidelity([part["fidelity"] for part in parts]),
        "flat_channel": {"largest_relative_error": flat,
                         "what": "least squares on a known flat channel, one complex gain for each plane, without noise "
                                 "at a grid gain of one: the rounding of the stored grid and nothing else"},
        "fixture_sha256": digest(cell.directory / FIXTURE_FILE), "mask_sha256": found["fixture"]["mask"]["sha256"],
        "bytes": {key: sum(part["files"][key]["bytes"] for part in parts) for key in evaluator.OUTPUTS},
        "seconds": sum(part["seconds"] for part in parts), "this_start_seconds": time.monotonic() - started,
        "host": platform.node(), "utc": utc_now()}
    write_once(cell.record(source, "replay"), record)
    cell.say(f"  {cell.name} {source} replay: " + ", ".join(
        f"{occasions[role]['replayed']} of {occasions[role]['of']} occasions of {role}" for role in ROLES)
        + f" in {len(parts)} part(s), {sum(record['bytes'].values()) / 1e6:.1f} MB; a flat channel is recovered within "
          f"{flat:.2g}")


def open_parts(cell, source, replay, role):
    from ocudu_cuda_isac.episodes import further_sources as evaluator

    made = []
    for part in replay["parts"]:
        if part["role"] != role:
            continue
        try:
            opened = evaluator.Part(cell.directory / source / "replay" / part["name"], verify=True)
        except evaluator.SourceStageError as error:
            raise JobError(f"{cell.name} {source}: {error}") from None
        if any(opened.record["files"][key]["sha256"] != part["files"][key]["sha256"] for key in evaluator.OUTPUTS):
            raise JobError(f"{cell.name} {source} {part['name']}: the part is not the one that the record of the replay binds")
        made.append(opened)
    return made


def stage_chain(cell, source):
    from ocudu_cuda_isac.episodes import domain_matrix as dmx
    from ocudu_cuda_isac.episodes import further_sources as evaluator
    from ocudu_cuda_isac.sensing import features, presence

    out, plan, study = cell.directory / source, cell.plan, cell.study
    replay = read_json(cell.record(source, "replay"))
    if replay["state"] != "replayed":
        write_once(cell.record(source, "chain"), {"schema": "further-source-chain/v1", "index": fs.INDEX,
                                                  "cell": cell.name, "source": source, "state": "blocked",
                                                  "reason": replay["reason"], "utc": utc_now()})
        return
    moved = set_aside(out / "chain")
    if moved:
        cell.say(f"  {cell.name} {source} chain: an interrupted attempt was set aside as {moved.name}")
    where, item = out / "chain", cell.item["sources"][source]
    rows = cell.rows()
    by_episode = {row["episode_id"]: row for row in rows}
    reference, planes, view = reference_of(cell, source), item["planes"], item["view"]
    spec, oracle_spec = item["specs"][fs.READ_STAGE], item["specs"][fs.ORACLE_STAGE]
    begun, accounts, occasions = time.monotonic(), {}, 0
    try:
        for role in ROLES:
            parts = open_parts(cell, source, replay, role)
            samples, accounts[role], _ = evaluator.windows(parts, by_episode, spec, reference, view, planes, cell.profile,
                                                          cell.item["set"], fs.READ_STAGE)
            presence.write_samples(where / "samples" / f"{role}.jsonl", samples)
            occasions += sum(part.count for part in parts)
            if role == plan["group"]:
                _, oracle_account, answers = evaluator.windows(parts, by_episode, oracle_spec, reference, view, planes,
                                                               cell.profile, cell.item["set"], fs.ORACLE_STAGE)
                occasions += sum(part.count for part in parts)
            for part in parts:
                part.close()
    except (evaluator.SourceStageError, presence.PresenceError, features.FeaturesError) as error:
        raise JobError(f"{cell.name} {source}: the windows of the chain were not formed: {error}") from None
    seconds_windows = time.monotonic() - begun
    width = plan["window"]["occasions"]
    members = sum(row["group"] == plan["group"] for row in rows)
    per_member = min(row["periods"] for row in rows) // width
    expected = {"present": sum(row["periods"] // width for row in rows if row["group"] == plan["group"]),
                "absent": sum(row["periods"] // width for row in rows if row["group"] == plan["group"])}
    negatives = accounts[plan["group"]]["target_absent"]
    try:
        point = sc.operating_point(negatives, study["targets"]["common"], cell.quick)
    except dm.DomainError as error:
        raise JobError(f"{cell.name} {source}: {error}") from None
    least = 1 if not point["resolved"] else min(point["negatives"], point["needed"] if point["ranked_at_target"]
                                                else ws.EXPECTED_ALERTS)
    directory, config = where / "fit" / "head", where / "fit" / "head.settings.json"
    settings = dict(plan["budget"], schema=presence.SETTINGS_SCHEMA,
                    head_id=f"ws-{cell.short}-dd-{source}-w{width}-o2",
                    threshold={"target_false_alarm": point["target"], "min_negatives": least})
    write_once(config, settings)
    paths = {role: where / "samples" / f"{role}.jsonl" for role in ROLES}
    trainer = load_script("i09_train_presence", ROOT / "scripts" / "train_presence.py")
    begun = time.monotonic()
    try:
        trainer.train(paths["training"], paths["validation"], spec, settings, directory)
        freeze = read_json(directory / "freeze.json")
        head = presence.open_artifact(directory / "artifact", freeze["artifact"]["sha256"])
        samples = presence.read_samples(paths[plan["group"]])
        logits = dmx.score_dd(head, samples)
    except (presence.PresenceError, features.FeaturesError, dmx.DomainMatrixError) as error:
        raise JobError(f"{cell.name} {source}: the head of the chain was not fitted: {error}") from None
    seconds_fit = time.monotonic() - begun
    scores = write_once(where / "scores.json", {
        "schema": dmx.SCORES_SCHEMA, "cell": cell.name, "chain": fs.CHAIN, "source": source, "trained_on": fs.READ_STAGE,
        "artifact_sha256": freeze["artifact"]["sha256"], "group": plan["group"],
        "windows": [row["window"] for row in samples], "labels": [row["label"] for row in samples],
        "pairs": [row["pair"] for row in samples], "logits": logits})
    write_once(where / "oracle.json", answers)
    record = {
        "schema": "further-source-chain/v1", "index": fs.INDEX, "cell": cell.name, "source": source, "state": "fitted",
        "reason": None, "mode": plan["mode"], "plan_sha256": plan["sha256"], "budget": plan["budget"],
        "budget_sha256": plan["budget_sha256"],
        "head": {"id": settings["head_id"], "directory": str(directory.relative_to(out)),
                 "artifact_sha256": freeze["artifact"]["sha256"], "weights_sha256": freeze["artifact"]["weights_sha256"],
                 "normalizer_sha256": freeze["artifact"]["normalizer_sha256"], "threshold": freeze["threshold"],
                 "settings_sha256": freeze["settings_sha256"], "spec_sha256": freeze["input"]["spec_sha256"],
                 "columns": freeze["input"]["columns"],
                 "samples": {role: freeze["manifests"][role]["samples_sha256"] for role in ROLES},
                 "fit": freeze["fit"], "reload": freeze["reload"], "frozen_utc": freeze["frozen_utc"]},
        "operating_point": point, "expected": expected, "members": members, "windows_per_member": per_member,
        "scores": {"file": str(scores.relative_to(out)), "sha256": digest(scores)},
        "oracle": {"file": "chain/oracle.json", "sha256": digest(where / "oracle.json"),
                   "account": {key: oracle_account[key] for key in ("members", "windows", "counts")}},
        "account": accounts,
        "reads": "the least squares on the reference of the occasion, on the comb that the study names, as the replay of "
                 "this job kept it",
        "tool": "the function train of scripts/train_presence.py, the tool that Sprint 3.4 accepted, called in this "
                "process",
        "seconds": {"windows": seconds_windows, "fit": seconds_fit, "occasions": occasions},
        "utc": utc_now(), "graded": False}
    write_once(cell.record(source, "chain"), record)
    cell.say(f"  {cell.name} {source} chain: {accounts['training']['windows']} training and "
             f"{accounts[plan['group']]['windows']} validation windows of {width} occasions, threshold at "
             f"{freeze['threshold']['allowed']} of {freeze['threshold']['negatives']} negatives")


def window_counts(accounts, rows, width):
    made = {}
    for role in ROLES:
        planned = 2 * sum(row["periods"] // width for row in rows if row["group"] == role)
        found = accounts[role]
        made[role] = {"complete": found["windows"], "incomplete": planned - found["windows"],
                      "target_absent": found["target_absent"], "target_present": found["target_present"]}
    return made


def stage_row(cell, source):
    from ocudu_cuda_isac.episodes import further_sources as evaluator

    out, plan, study, item = cell.directory / source, cell.plan, cell.study, cell.item["sources"][source]
    found = cell.fixture(source)
    replay, chain = read_json(cell.record(source, "replay")), read_json(cell.record(source, "chain"))
    labels = [] if item["link_direction"] == "uplink" else [fs.DOWNLINK_LABEL]
    identifier = fs.row_id(cell.name, source)

    def chain_row(oracle, state, reason, **fields):
        made = {"schema": fs.CHAIN_ROW_SCHEMA, "index": fs.INDEX, "id": fs.row_id(cell.name, source, oracle),
                "role": "oracle" if oracle else fs.FAMILY, "family": fs.FAMILY, "cells": [] if oracle else [identifier],
                "source": source, "cell": cell.name, "set": cell.item["set"], "group": plan["group"], "state": state,
                "reason": reason, "link_direction": item["link_direction"], "labels": labels, "chain": fs.CHAIN,
                "stage": fs.ORACLE_STAGE if oracle else fs.READ_STAGE, "reads": None, "window": None, "view": item["view"],
                "band": item["band"], "operating_point": None, "detection": None, "common": None, "by_condition": None,
                "area_under_curve": None, "floor": None, "under_floor": None, "made_of": None, "label": fs.LABEL,
                "graded": False}
        made.update(fields)
        return fs.check_chain_row(made)

    if found["state"] != "bound":
        try:
            row = fs.blocked_row(source, cell.name, cell.item["set"], cell.profile, found["reason"])
            rows = [chain_row(oracle, "blocked", found["reason"]) for oracle in (False, True)]
        except fs.FurtherSourcesError as error:
            raise JobError(f"{cell.name} {source}: the row is refused: {error}") from None
        write_once(cell.record(source, "row"), {"schema": "further-source-rows/v1", "index": fs.INDEX, "cell": cell.name,
                                                "source": source, "source_row": row, "chain_rows": rows,
                                                "utc": utc_now()})
        cell.say(f"  {cell.name} {source} row: blocked: {found['reason']}")
        return
    fixture, rows_of_set = found["fixture"], cell.rows()
    width = plan["window"]["occasions"]
    row = {
        "schema": fs.ROW_SCHEMA, "index": fs.INDEX, "source": source, "cell": cell.name, "set": cell.item["set"],
        "entry": "default", "state": "staged", "reason": None, "link_direction": item["link_direction"],
        "observed_at": item["observed_at"], "labels": labels,
        "mask": {"sha256": fixture["mask"]["sha256"], "elements": fixture["mask"]["elements"],
                 "symbols": fixture["mask"]["symbols"], "segments": item["segments"],
                 "written_by": fixture["mask"]["written_by"],
                 "agree": {"pin": replay["mask_sha256"], "source_module": item["mask_of_the_source_module"],
                           "cell_profile": item["mask_sha256"]}},
        "band": item["band"], "cadence": item["cadence"], "resolution": item["resolution"],
        "processor": {"name": cell.profile["sources"][source]["processor"],
                      "role": "the estimator of the pin's receiver, which proved the reference" if fixture["proof"]
                              else "the generator of the pin, which wrote the reference",
                      "backend": "host", "written_by": fixture["values"]["generator"],
                      "replay": "offline and in Python, NumPy on the CPU: no processor of the pin executed on a received "
                                "occasion", "planes": item["planes"], "proof": fixture["proof"]},
        "evidence": item["evidence"],
        "eligible": fs.eligible_of(replay["occasions"], window_counts(chain["account"], rows_of_set, width)),
        "view": item["view"],
        "controls": {"values_against_the_source_module": fixture["values"],
                     "slots_of_a_frame": fixture["slots_of_a_frame"], "slot_dependent": fixture["slot_dependent"],
                     "flat_channel": replay["flat_channel"], "o2_against_the_stored_channel": replay["fidelity"],
                     "quantization": replay["quantization"], "rule": replay["rule"]},
        "inputs": {"set_manifest_sha256": cell.item["set_manifest_sha256"], "profile_sha256": cell.item["profile_sha256"],
                   "protocol": plan["protocol"], "mode": plan["mode"], "entries": replay["entries"],
                   "conditions": replay["conditions"], "fixture_sha256": replay["fixture_sha256"],
                   "replay_sha256": digest(cell.record(source, "replay")),
                   "x_sha256": {key: value["sha256"] for key, value in sorted(fixture["x"].items())},
                   "source_record_sha256": fixture["source_record"]["sha256"],
                   "tool": read_json(cell.directory / FIXTURE_FILE)["tool"]},
        "label": fs.LABEL}
    scores = read_json(out / chain["scores"]["file"])
    logits, labels_of = scores["logits"], scores["labels"]
    head, point, expected = chain["head"], chain["operating_point"], chain["expected"]
    # The threshold of the row is that of its operating point in exact arithmetic. The head froze its own with the
    # rule of Sprint 3.4, a product of a float: the row states both, and they are one where the product is exact.
    level = sc.threshold_at(logits, labels_of, point["allowed"], point["target"])["logit"]
    conditions = sc.conditions_of({"episodes": [entry for entry in rows_of_set if entry["group"] == plan["group"]]})
    area = dm.area_under_curve(logits, labels_of)
    floor = fs.floor_of(area, study["floor"])
    target = Fraction(point["common"]["alerts"], point["common"]["of"])
    common = sc.threshold_at(logits, labels_of, point["common"]["allowed"], target)
    taken = chain["account"][plan["group"]]["acquisition_us"]
    window = {"occasions": width, "windows_per_member": chain["windows_per_member"],
              "acquisition_ms": None if taken is None else taken / 1000.0,
              "what": "from the first sample of the window to the end of its last, by the times of its occasions: the "
                      "cadence of the source sets it"}
    try:
        fs.check_row(row)
        chain_rows = [
            chain_row(False, "decided", None, reads=chain["reads"], window=window,
                      operating_point=dict(point, threshold_logit=level, frozen_logit=head["threshold"]["logit"],
                                           frozen_minus_recomputed=head["threshold"]["logit"] - level, met=True),
                      detection=evaluator.tally_of(logits, labels_of, level, expected),
                      common={"threshold": common, "detection": evaluator.tally_of(logits, labels_of, common["logit"],
                                                                                    expected)},
                      by_condition=sc.by_condition(logits, labels_of, scores["pairs"], conditions, level),
                      area_under_curve=area, floor=floor, under_floor=not floor["holds"],
                      made_of={"artifact_sha256": head["artifact_sha256"], "head_id": head["id"],
                               "spec_sha256": head["spec_sha256"], "settings_sha256": head["settings_sha256"],
                               "budget_sha256": chain["budget_sha256"], "columns": head["columns"],
                               "trained_on": fs.READ_STAGE, "frozen_utc": head["frozen_utc"]}),
            chain_row(True, "decided", None,
                      reads="the stored channel g H on the comb of the view: nothing is fitted, and a window with moving "
                            "power is an alert", window=window,
                      detection=evaluator.oracle_counts(read_json(out / chain["oracle"]["file"]), expected),
                      made_of={"oracle": True, "answers_sha256": chain["oracle"]["sha256"]})]
    except (fs.FurtherSourcesError, dm.DomainError, evaluator.SourceStageError) as error:
        raise JobError(f"{cell.name} {source}: the row is refused: {error}") from None
    write_once(cell.record(source, "row"), {"schema": "further-source-rows/v1", "index": fs.INDEX, "cell": cell.name,
                                            "source": source, "source_row": row, "chain_rows": chain_rows,
                                            "utc": utc_now()})
    decided = chain_rows[0]
    cell.say(f"  {cell.name} {source} row: windows: {fs.finest_target(row)}; the chain detects "
             f"{decided['detection']['target_present']['detected']} of {decided['detection']['target_present']['of']} "
             f"with {decided['detection']['target_absent']['alerts']} alert(s) of "
             f"{decided['detection']['target_absent']['of']}; area under the curve "
             f"{area if area is None else round(area, 4)}"
             + ("" if floor["holds"] else f", under the floor {floor['floor']} of {floor['of']}: reported as that"))


RUNNERS = {"replay": stage_replay, "chain": stage_chain, "row": stage_row}


# ---------------------------------------------------------------- the records of the step
def write_records(plan, job):
    """source_matrix.json, source_chains.json and registry.json of a job whose sources all have their row."""
    job = Path(job)
    if (job / MATRIX_FILE).is_file():
        return read_json(job / MATRIX_FILE)
    kept = {(source, name): read_json(job / name / source / RECORDS["row"])
            for source in plan["sources"] for name in plan["cells"]}
    matrix = {"schema": fs.MATRIX_SCHEMA, "index": fs.INDEX, "selector": fs.SELECTOR, "study": dict(plan["study"]),
              "job": {"plan_sha256": plan["sha256"], "mode": plan["mode"]}, "protocol": plan["protocol"],
              "rows": [found["source_row"] for found in kept.values()], "label": fs.LABEL}
    rows = [row for found in kept.values() for row in found["chain_rows"]]
    chains = {"schema": fs.CHAINS_SCHEMA, "index": fs.INDEX, "family": fs.FAMILY, "study": dict(plan["study"]),
              "job": {"plan_sha256": plan["sha256"], "mode": plan["mode"]}, "protocol": plan["protocol"], "rows": rows,
              "floors": {row["id"]: row["floor"] for row in rows if row["role"] == fs.FAMILY and row["state"] == "decided"},
              "label": fs.LABEL, "graded": False}
    artifacts = []
    for (source, name), found in kept.items():
        row = found["chain_rows"][0]
        if row["state"] != "decided":
            continue
        chain = read_json(job / name / source / RECORDS["chain"])
        artifacts.append({"id": chain["head"]["id"], "cell_profile": name, "set": plan["cells"][name]["set"],
                          "chain": fs.CHAIN, "source": source, "family": fs.FAMILY, "trained_on": fs.READ_STAGE,
                          "built_in": fs.INDEX, "sha256": chain["head"]["artifact_sha256"],
                          "budget_sha256": chain["budget_sha256"],
                          "threshold": {key: chain["head"]["threshold"][key]
                                        for key in ("logit", "target_false_alarm", "negatives", "allowed")}})
    try:
        fs.check_matrix(matrix)
        fs.check_chains(chains)
    except fs.FurtherSourcesError as error:
        raise JobError(f"the records of the step are refused: {error}") from None
    write_once(job / REGISTRY_FILE, {"schema": "further-sources-registry/v1", "index": fs.INDEX,
                                     "plan_sha256": plan["sha256"], "artifacts": artifacts, "utc": utc_now()})
    write_once(job / CHAINS_FILE, chains)
    write_once(job / MATRIX_FILE, matrix)
    return matrix


def state(plan, job):
    """What a job directory holds: {cell: {"fixture": file or None, source: {stage: file or None}}}."""
    job = Path(job)
    made = {}
    for name in plan["cells"]:
        made[name] = {"fixture": shown(job / name / FIXTURE_FILE) if (job / name / FIXTURE_FILE).is_file() else None}
        for source in plan["sources"]:
            made[name][source] = {stage: (shown(job / name / source / RECORDS[stage])
                                          if (job / name / source / RECORDS[stage]).is_file() else None)
                                  for stage in SOURCE_STAGES}
    return made


def stages_done(plan, job):
    found = state(plan, job)
    return all(item["fixture"] and all(all(item[source].values()) for source in plan["sources"]) for item in found.values())


def complete(plan, job):
    return stages_done(plan, job) and all((Path(job) / name).is_file() for name in (MATRIX_FILE, CHAINS_FILE, REGISTRY_FILE))


def run(plan, study, protocol, job, host_held=False, only_cells=None, only_sources=None, cost=None, approved_by=None,
        say=print):
    """Run or resume a job. Returns 0 when every stage has its record and the records of the step are written."""
    job = Path(job)
    names = [name for name in plan["cells"] if only_cells is None or name in only_cells]
    sources = [source for source in plan["sources"] if only_sources is None or source in only_sources]
    approved = None
    if plan["mode"] == "job" and not stages_done(plan, job):
        if cost is None:
            raise JobError("the job starts with the cost that the quick check of this tree wrote: run --cost FILE, with "
                           "cost.json of make check-i09")
        approved = check_start(plan, study, cost, approved_by, say=say)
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
                                      "cost": cost, "approved_by": approved})
    with Host(job.name, host_held, job / f"lock-{utc_now().replace(':', '')}.log"):
        cells = {name: Cell(plan, study, protocol, name, job, say) for name in names}
        for name, cell in cells.items():
            if (cell.directory / FIXTURE_FILE).is_file():
                say(f"further_stage: {name} fixture: done ({shown(cell.directory / FIXTURE_FILE)})")
                continue
            say(f"further_stage: {name} fixture: started {utc_now()}")
            cell.directory.mkdir(parents=True, exist_ok=True)
            stage_fixture(cell)
        # The order of the card: each source at the first cell and then at the second.
        for source in sources:
            for name, cell in cells.items():
                for stage in SOURCE_STAGES:
                    if cell.record(source, stage).is_file():
                        say(f"further_stage: {name} {source} {stage}: done")
                        continue
                    begun = time.monotonic()
                    RUNNERS[stage](cell, source)
                    say(f"further_stage: {name} {source} {stage}: finished in {time.monotonic() - begun:.0f} s")
    if stages_done(plan, job):
        write_records(plan, job)
    return 0 if complete(plan, job) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("plan", "run", "status"))
    parser.add_argument("--study", type=Path, help=f"the declared study (default: {STUDY})")
    parser.add_argument("--job", type=Path, help="the job directory (default: results/runs/i09-sources-<plan hash>)")
    parser.add_argument("--probe", action="store_true", help="the smallest instance: a few entries of each set")
    parser.add_argument("--cell", action="append", choices=tuple(fs.CELL_SHORT), help="only this cell (repeatable)")
    parser.add_argument("--source", action="append", choices=fs.SOURCES, help="only this source (repeatable)")
    parser.add_argument("--host-held", action="store_true", help="the caller holds the host by rule G5 already")
    parser.add_argument("--cost", type=Path, help="run: cost.json of make check-i09, written on this host")
    parser.add_argument("--approved-by", help="run: who approved a cost above the bound of the study")
    args = parser.parse_args(argv)
    try:
        plan, study, protocol = resolve(args.study, args.probe)
        job = args.job or default_job(plan)
        if args.command == "plan":
            absent = describe(plan, job)
            print(f"further_stage: the plan resolves; {absent} set(s) are not traced on this host; nothing was launched "
                  "or written")
            return 0
        if args.command == "status":
            describe(plan, job)
            for name, found in state(plan, job).items():
                print(f"  {name}: fixture {'done' if found['fixture'] else 'open'}; " + "; ".join(
                    f"{source} " + ", ".join(f"{stage} {'done' if found[source][stage] else 'open'}"
                                             for stage in SOURCE_STAGES) for source in plan["sources"]))
            print("further_stage: the job is " + ("complete" if complete(plan, job) else "not complete"))
            return 0 if complete(plan, job) else 1
        cost = read_json(args.cost) if args.cost else None
        status = run(plan, study, protocol, job, args.host_held, args.cell, args.source, cost, args.approved_by)
        print(f"further_stage: the job in {shown(job)} is " + ("complete" if status == 0 else
                                                              "not complete: stages remain"))
        return status
    except (JobError, fs.FurtherSourcesError, ws.WorkshopError, ValueError, OSError) as error:
        print(f"further_stage: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
